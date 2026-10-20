//! Times of interest, and metrics per interval.
//!
//! A time of interest (TOI) picks stretches of a recording: a fixed span,
//! or intervals that start and end at **markers** — the recording's events
//! (posted through the API, or a Glasses 2's logged events) and changes on
//! the sync port's TTL input and output:
//!
//! * Each start marker (time plus the start offset) opens an interval that
//!   the first end marker after it (plus the end offset) closes; start
//!   markers inside an interval already made are skipped.
//! * When the start and end markers are the same kind and the end offset
//!   is the larger, every start marker makes an interval of fixed length:
//!   from start offset to end offset.
//!
//! Intervals can be cut into **bins** of equal length (the last one
//! shorter). [`interval_metrics`] then measures each: fixations, saccades,
//! blinks, pupil, and every AOI's metrics within it — eye movements
//! overlapping an interval's edges are cut at them.

use super::aoi::{aoi_metrics, Aoi, AoiMetrics};
use super::fixations::{EyeMovement, MovementKind};
use super::saccades::{saccades, Saccade};
use crate::types::{SyncPortSample, UserEvent};

/// Something that happened at a moment: an event or a sync-port change.
#[derive(Debug, Clone, PartialEq)]
pub struct Marker {
    /// Seconds, on the recording's clock.
    pub time: f64,
    pub kind: MarkerKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MarkerKind {
    /// An event: its tag, and the type it was posted with when it has one.
    Event { tag: String, event_type: Option<String> },
    /// The sync port's input changed to this level.
    SyncIn(i64),
    /// The sync port's output changed to this level.
    SyncOut(i64),
}

impl Marker {
    pub fn label(&self) -> String {
        match &self.kind {
            MarkerKind::Event { tag, .. } => tag.clone(),
            MarkerKind::SyncIn(v) => format!("sync-in:{v}"),
            MarkerKind::SyncOut(v) => format!("sync-out:{v}"),
        }
    }
}

/// A recording's events and sync-port changes as markers, in time order.
pub fn markers(events: &[UserEvent], sync: &[SyncPortSample]) -> Vec<Marker> {
    let mut out: Vec<Marker> = events
        .iter()
        .filter_map(|e| {
            let event_type = e.object.get("type").and_then(|v| v.as_str()).map(str::to_owned);
            Some(Marker { time: e.timestamp?, kind: MarkerKind::Event { tag: e.tag.clone(), event_type } })
        })
        .collect();
    out.extend(sync.iter().filter_map(|s| {
        let kind = if s.direction == "out" { MarkerKind::SyncOut(s.value) } else { MarkerKind::SyncIn(s.value) };
        Some(Marker { time: s.timestamp?, kind })
    }));
    out.sort_by(|a, b| a.time.total_cmp(&b.time));
    out
}

/// Which markers an interval edge is made from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MarkerFilter {
    /// Events with this tag.
    Tag(String),
    /// Events posted with this type.
    Type(String),
    /// Sync input changes, to this level or either.
    SyncIn(Option<i64>),
    SyncOut(Option<i64>),
}

impl MarkerFilter {
    pub fn matches(&self, m: &Marker) -> bool {
        match (self, &m.kind) {
            (Self::Tag(t), MarkerKind::Event { tag, .. }) => t == tag,
            (Self::Type(t), MarkerKind::Event { event_type, .. }) => event_type.as_deref() == Some(t),
            (Self::SyncIn(v), MarkerKind::SyncIn(x)) | (Self::SyncOut(v), MarkerKind::SyncOut(x)) => v.is_none_or(|v| v == *x),
            _ => false,
        }
    }

    /// `tag:NAME`, `type:NAME`, `sync-in`, `sync-in:1`, `sync-out:0`; a bare
    /// word is a tag.
    pub fn parse(s: &str) -> Result<Self, super::SpecError> {
        let level = |v: &str| v.parse::<i64>().map_err(|_| format!("{s:?}: a level is 0 or 1"));
        Ok(match s.split_once(':') {
            Some(("tag", t)) => Self::Tag(t.to_owned()),
            Some(("type", t)) => Self::Type(t.to_owned()),
            Some(("sync-in", v)) => Self::SyncIn(Some(level(v)?)),
            Some(("sync-out", v)) => Self::SyncOut(Some(level(v)?)),
            None if s == "sync-in" => Self::SyncIn(None),
            None if s == "sync-out" => Self::SyncOut(None),
            _ if !s.is_empty() => Self::Tag(s.to_owned()),
            _ => return Err("an empty marker".into()),
        })
    }
}

/// A time of interest.
#[derive(Debug, Clone, PartialEq)]
pub struct Toi {
    pub name: String,
    pub kind: ToiKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ToiKind {
    /// One interval, seconds; `end` past the recording is its end.
    Span { start: f64, end: f64 },
    /// Intervals between markers: any of `start` opens one, any of `end`
    /// closes it, each moved by its offset (seconds).
    Markers { start: Vec<MarkerFilter>, end: Vec<MarkerFilter>, start_offset: f64, end_offset: f64 },
}

/// One interval of a TOI.
#[derive(Debug, Clone, PartialEq)]
pub struct Interval {
    pub toi: String,
    /// From 1, within the TOI.
    pub index: usize,
    /// From 1 when the interval is a bin of one.
    pub bin: Option<usize>,
    pub start: f64,
    pub end: f64,
}

impl Interval {
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }
}

impl Toi {
    /// The whole recording.
    pub fn whole(duration: f64) -> Self {
        Self { name: "Entire recording".into(), kind: ToiKind::Span { start: 0.0, end: duration } }
    }

    /// Parse `NAME:START..END`. Each side is seconds, or markers (`|` for
    /// any of several) with an optional `@±seconds` offset; an `END` of
    /// `+SECONDS` is a fixed length after each start; an empty `END` is the
    /// recording's end. `trial:tag:go..tag:stop`, `first:0..10`,
    /// `after-beep:sync-in:1..+2`, `pre:tag:go@-1..tag:go`.
    pub fn parse(spec: &str) -> Result<Self, super::SpecError> {
        let (name, rest) = spec.split_once(':').ok_or("NAME:START..END")?;
        let (a, b) = rest.split_once("..").ok_or("START..END")?;
        let num = |s: &str| s.trim().parse::<f64>().ok();
        if let Some(start) = num(a) {
            let end = if b.trim().is_empty() { f64::INFINITY } else { num(b).ok_or("a span of seconds ends in seconds")? };
            return Ok(Self { name: name.into(), kind: ToiKind::Span { start, end } });
        }
        let side = |s: &str| -> Result<(Vec<MarkerFilter>, f64), super::SpecError> {
            let (m, off) = match s.rsplit_once('@') {
                Some((m, o)) => (m, o.parse::<f64>().map_err(|_| format!("offset {o:?}"))?),
                None => (s, 0.0),
            };
            Ok((m.split('|').map(MarkerFilter::parse).collect::<Result<_, _>>()?, off))
        };
        let (start, start_offset) = side(a.trim())?;
        let (end, end_offset) = match b.trim() {
            l if l.starts_with('+') => (start.clone(), start_offset + l[1..].parse::<f64>().map_err(|_| format!("length {l:?}"))?),
            l => side(l)?,
        };
        Ok(Self { name: name.into(), kind: ToiKind::Markers { start, end, start_offset, end_offset } })
    }

    /// The TOI's intervals in a recording `duration` seconds long.
    pub fn intervals(&self, markers: &[Marker], duration: f64) -> Vec<Interval> {
        let mk = |index: usize, start: f64, end: f64| Interval { toi: self.name.clone(), index, bin: None, start, end };
        match &self.kind {
            ToiKind::Span { start, end } => {
                let (s, e) = (start.max(0.0), end.min(duration));
                if e > s {
                    vec![mk(1, s, e)]
                } else {
                    vec![]
                }
            }
            ToiKind::Markers { start, end, start_offset, end_offset } => {
                let any = |fs: &[MarkerFilter], m: &Marker| fs.iter().any(|f| f.matches(m));
                let starts: Vec<f64> = markers.iter().filter(|m| any(start, m)).map(|m| m.time + start_offset).collect();
                let mut out = Vec::new();
                let same = start.iter().all(|f| end.contains(f)) && end.iter().all(|f| start.contains(f));
                let mut after = f64::NEG_INFINITY;
                if same && start_offset < end_offset {
                    for s in starts {
                        if s >= after {
                            let e = s + (end_offset - start_offset);
                            out.push(mk(out.len() + 1, s, e));
                            after = e;
                        }
                    }
                } else {
                    let ends: Vec<f64> = markers.iter().filter(|m| any(end, m)).map(|m| m.time + end_offset).collect();
                    let mut ei = 0;
                    for s in starts {
                        if s < after {
                            continue;
                        }
                        while ei < ends.len() && ends[ei] <= s {
                            ei += 1;
                        }
                        let Some(&e) = ends.get(ei) else { break };
                        out.push(mk(out.len() + 1, s, e));
                        after = e;
                    }
                }
                out
            }
        }
    }
}

/// Each interval cut into bins `size` seconds long.
pub fn bins(intervals: &[Interval], size: f64) -> Vec<Interval> {
    let mut out = Vec::new();
    for iv in intervals {
        if size.is_nan() || size <= 0.0 || !iv.duration().is_finite() {
            out.push(iv.clone());
            continue;
        }
        let n = (iv.duration() / size - 1e-9).ceil().max(1.0) as usize;
        for b in 0..n {
            let start = iv.start + b as f64 * size;
            out.push(Interval { bin: Some(b + 1), start, end: (start + size).min(iv.end), ..iv.clone() });
        }
    }
    out
}

/// The movements overlapping `[start, end)`, cut at its edges.
pub fn clip(movements: &[EyeMovement], start: f64, end: f64) -> Vec<EyeMovement> {
    movements.iter().filter(|m| m.end > start && m.start < end).map(|m| EyeMovement { start: m.start.max(start), end: m.end.min(end), ..m.clone() }).collect()
}

/// The metrics for one interval.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalMetrics {
    pub interval: Interval,
    pub fixation_count: usize,
    pub total_fixation_duration: f64,
    /// Mean filtered pupil diameter over the fixations, mm.
    pub fixation_pupil_diameter: Option<f64>,
    /// The saccades (between two fixations) starting in the interval.
    pub saccades: Vec<Saccade>,
    /// From the interval's start to the first saccade's.
    pub time_to_first_saccade: Option<f64>,
    pub blink_count: usize,
    pub total_blink_duration: f64,
    pub aois: Vec<AoiMetrics>,
}

impl IntervalMetrics {
    pub fn average_fixation_duration(&self) -> Option<f64> {
        (self.fixation_count > 0).then(|| self.total_fixation_duration / self.fixation_count as f64)
    }

    fn of(&self, f: impl Fn(&Saccade) -> f64) -> Vec<f64> {
        self.saccades.iter().map(f).collect()
    }

    /// Mean, minimum, maximum and total saccade amplitude, degrees.
    pub fn amplitude(&self) -> Option<Stats> {
        Stats::of(&self.of(|s| s.amplitude))
    }

    /// Mean, minimum, maximum and sample standard deviation of saccade
    /// peak velocity, °/s.
    pub fn peak_velocity(&self) -> Option<Stats> {
        Stats::of(&self.of(|s| s.peak_velocity))
    }

    pub fn first_saccade(&self) -> Option<&Saccade> {
        self.saccades.first()
    }
}

/// Summary statistics of a list of values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    pub total: f64,
    /// Sample standard deviation; `None` for one value.
    pub sd: Option<f64>,
}

impl Stats {
    pub fn of(v: &[f64]) -> Option<Self> {
        if v.is_empty() {
            return None;
        }
        let total: f64 = v.iter().sum();
        let mean = total / v.len() as f64;
        let sd = (v.len() > 1).then(|| (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt());
        Some(Self { mean, min: v.iter().copied().fold(f64::INFINITY, f64::min), max: v.iter().copied().fold(f64::NEG_INFINITY, f64::max), total, sd })
    }
}

/// Metrics for each interval. `movements` are the whole recording's (blinks
/// added if wanted); `aspect` is the video's width over its height, for
/// saccade directions. `pupil` is the filtered pupil series
/// ([`super::SignalFilter::pupil`]): with it, an interval's fixation pupil
/// is over the samples inside it; without, each fixation's own mean counts
/// whole, even where the fixation runs past the interval's edge.
pub fn interval_metrics(
    intervals: &[Interval],
    movements: &[EyeMovement],
    aois: &[Aoi],
    aspect: f64,
    pupil: Option<&[(f64, Option<f64>)]>,
) -> Vec<IntervalMetrics> {
    let all_saccades = saccades(movements, aspect);
    intervals
        .iter()
        .map(|iv| {
            let inside = clip(movements, iv.start, iv.end);
            let fix: Vec<&EyeMovement> = inside.iter().filter(|m| m.is_fixation()).collect();
            let (mut pupil_sum, mut pupil_n) = (0.0, 0usize);
            for f in &fix {
                let (mean, n) = match pupil {
                    Some(series) => super::filters::mean_between(series, f.start, f.end),
                    None => (f.pupil_diameter, f.pupil_samples),
                };
                if let Some(p) = mean {
                    pupil_sum += p * n as f64;
                    pupil_n += n;
                }
            }
            let sacc: Vec<Saccade> = all_saccades.iter().filter(|s| s.start >= iv.start && s.start < iv.end).cloned().collect();
            let blinks: Vec<&EyeMovement> = inside.iter().filter(|m| m.kind == MovementKind::Blink).collect();
            IntervalMetrics {
                interval: iv.clone(),
                fixation_count: fix.len(),
                total_fixation_duration: fix.iter().map(|m| m.duration()).sum::<f64>() + 0.0,
                fixation_pupil_diameter: (pupil_n > 0).then(|| pupil_sum / pupil_n as f64),
                time_to_first_saccade: sacc.first().map(|s| s.start - iv.start),
                saccades: sacc,
                blink_count: blinks.len(),
                total_blink_duration: blinks.iter().map(|m| m.duration()).sum::<f64>() + 0.0,
                aois: aoi_metrics(aois, &inside, iv.start),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(t: f64, tag: &str) -> Marker {
        Marker { time: t, kind: MarkerKind::Event { tag: tag.into(), event_type: None } }
    }

    #[test]
    fn intervals_from_markers() {
        let m = vec![ev(1.0, "go"), ev(1.5, "go"), ev(3.0, "stop"), ev(4.0, "go"), ev(6.0, "stop"), ev(7.0, "go")];
        let toi = Toi::parse("trial:tag:go..tag:stop").unwrap();
        let iv = toi.intervals(&m, 10.0);
        assert_eq!(
            iv.iter().map(|i| (i.start, i.end)).collect::<Vec<_>>(),
            [(1.0, 3.0), (4.0, 6.0)],
            "the go at 1.5 is inside the first; the last has no stop"
        );
        assert_eq!(iv[1].index, 2);
        // Fixed length: the same marker both ends.
        let iv = Toi::parse("after:go..+1").unwrap().intervals(&m, 10.0);
        assert_eq!(iv.iter().map(|i| (i.start, i.end)).collect::<Vec<_>>(), [(1.0, 2.0), (4.0, 5.0), (7.0, 8.0)]);
        let iv = Toi::parse("pre:go@-0.5..go").unwrap().intervals(&m, 10.0);
        assert_eq!(iv[0].start, 0.5);
        assert_eq!(iv[0].end, 1.0);
        // Spans clip to the recording.
        assert_eq!(Toi::parse("all:0..").unwrap().intervals(&[], 5.0)[0].end, 5.0);
        let sync = markers(&[], &[SyncPortSample { timestamp: Some(2.0), direction: "in".into(), value: 1 }]);
        assert_eq!(Toi::parse("ttl:sync-in:1..+0.5").unwrap().intervals(&sync, 5.0).len(), 1);
        assert!(Toi::parse("x").is_err());
    }

    #[test]
    fn bins_cut_intervals() {
        let iv = Toi::parse("a:0..2.5").unwrap().intervals(&[], 10.0);
        let b = bins(&iv, 1.0);
        assert_eq!(b.iter().map(|i| (i.bin, i.start, i.end)).collect::<Vec<_>>(), [(Some(1), 0.0, 1.0), (Some(2), 1.0, 2.0), (Some(3), 2.0, 2.5)]);
    }

    #[test]
    fn metrics_per_interval() {
        let mv = |kind, start: f64, end: f64, deg: f64, x: f64| EyeMovement {
            kind,
            start,
            end,
            point: Some([x, 0.5]),
            direction: Some([deg.to_radians().sin(), 0.0, deg.to_radians().cos()]),
            mean_velocity: 50.0,
            peak_velocity: 200.0 + deg,
            valid_samples: 5,
            pupil_diameter: Some(3.0),
            pupil_samples: 5,
        };
        let moves = vec![
            mv(MovementKind::Fixation, 0.0, 0.5, 0.0, 0.3),
            mv(MovementKind::Saccade, 0.5, 0.55, 0.0, 0.4),
            mv(MovementKind::Fixation, 0.55, 1.2, 8.0, 0.6),
            mv(MovementKind::Blink, 1.2, 1.35, 0.0, 0.6),
            mv(MovementKind::Fixation, 1.35, 2.0, 8.0, 0.6),
        ];
        let iv = Toi::parse("a:0..1").unwrap().intervals(&[], 2.0);
        let m = &interval_metrics(&iv, &moves, &[Aoi::rect("right", [0.5, 0.0, 1.0, 1.0])], 1.0, None)[0];
        assert_eq!(m.fixation_count, 2);
        assert!((m.total_fixation_duration - 0.95).abs() < 1e-9, "the second fixation cut at 1 s");
        assert_eq!(m.saccades.len(), 1);
        assert!((m.amplitude().unwrap().mean - 8.0).abs() < 1e-9);
        assert!((m.time_to_first_saccade.unwrap() - 0.5).abs() < 1e-9);
        assert_eq!(m.blink_count, 0);
        assert_eq!(m.aois[0].fixation_count, 1);
        assert!((m.aois[0].time_to_first_fixation.unwrap() - 0.55).abs() < 1e-9);
        let all = &interval_metrics(&Toi::whole(2.0).intervals(&[], 2.0), &moves, &[], 1.0, None)[0];
        assert_eq!((all.blink_count, all.fixation_count), (1, 3));
        assert_eq!(all.fixation_pupil_diameter, Some(3.0));
    }
}
