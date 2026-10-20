//! Fixations and saccades: the Tobii I-VT filter (Olsen, 2012).
//!
//! I-VT ("velocity threshold identification") classifies each gaze sample
//! by how fast the eye is turning: below the threshold it is part of a
//! fixation, above it a saccade. The chain, step by step:
//!
//! 1. **Eye selection** — the gaze direction of both eyes combined when both
//!    were found, of the one that was otherwise. For glasses the combined
//!    direction is the direction of the 3D gaze point from the scene camera.
//! 2. **Gap fill-in** (off by default) — invalid stretches up to 75 ms
//!    after a valid sample are filled by linear interpolation.
//! 3. **Noise reduction** (off by default) — a moving median or average
//!    over 3 samples.
//! 4. **Velocity** — the angle between the first and last directions in a
//!    20 ms window centred on the sample, over the time between them, in °/s.
//! 5. **Classification** — under 30 °/s fixation, else saccade (100 °/s for
//!    the *Attention* preset); samples without a gaze direction are
//!    *eyes not found*, ones too near a gap to have a velocity *unclassified*.
//!    Consecutive samples of a kind make one eye movement; a gap longer than
//!    75 ms ends it. Each starts and ends halfway to the neighbouring samples.
//! 6. **Merging** — fixations less than 75 ms and 0.5° apart become one.
//! 7. **Discarding** — fixations shorter than 60 ms become unclassified.
//! 8. **Reclassifying** (off by default) — saccades separated only by
//!    unclassified stretches become one saccade.
//!
//! Each movement also gets the mean pupil diameter over it, through the
//! default pupil filter ([`SignalFilter::default`]).
//!
//! The defaults are the "Tobii I-VT (Fixation)" settings.

use super::filters::{mean_between, Series, SignalFilter};
use crate::types::GazeSample;

/// What kind of eye movement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MovementKind {
    Fixation,
    Saccade,
    /// Valid gaze, but no velocity (too close to a gap), or a fixation too
    /// short to count.
    Unclassified,
    /// No gaze direction: eyes closed, looking away, not tracked.
    EyesNotFound,
    /// A blink, from [`super::blinks::add_blinks`].
    Blink,
}

impl MovementKind {
    /// The name exported in tables.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fixation => "Fixation",
            Self::Saccade => "Saccade",
            Self::Unclassified => "Unclassified",
            Self::EyesNotFound => "EyesNotFound",
            Self::Blink => "Blink",
        }
    }
}

/// One fixation, saccade, or other stretch of gaze.
#[derive(Debug, Clone, PartialEq)]
pub struct EyeMovement {
    pub kind: MovementKind,
    /// Seconds, on the gaze samples' clock.
    pub start: f64,
    pub end: f64,
    /// The mean gaze point of its valid samples, normalised to the video
    /// (for a fixation, the fixation point).
    pub point: Option<[f64; 2]>,
    /// The mean gaze direction, a unit vector.
    pub direction: Option<[f64; 3]>,
    /// Mean and peak angular velocity, °/s.
    pub mean_velocity: f64,
    pub peak_velocity: f64,
    /// Samples with a gaze direction.
    pub valid_samples: usize,
    /// Mean filtered pupil diameter over the movement, mm, and how many
    /// samples had one.
    pub pupil_diameter: Option<f64>,
    pub pupil_samples: usize,
}

impl EyeMovement {
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }

    pub fn is_fixation(&self) -> bool {
        self.kind == MovementKind::Fixation
    }

    pub fn is_saccade(&self) -> bool {
        self.kind == MovementKind::Saccade
    }
}

/// Noise reduction for gaze, before velocities are computed. The window
/// shrinks symmetrically near gaps and the ends of a recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GazeNoiseReduction {
    /// Moving median over this many samples (odd).
    MovingMedian(usize),
    /// Moving average over this many samples (odd).
    MovingAverage(usize),
}

/// The I-VT filter's settings. [`Default`] is "Tobii I-VT (Fixation)";
/// [`IvtFilter::attention`] is "Tobii I-VT (Attention)".
#[derive(Debug, Clone, PartialEq)]
pub struct IvtFilter {
    /// °/s.
    pub velocity_threshold: f64,
    /// Seconds.
    pub velocity_window: f64,
    /// Fill invalid gaps up to this long (seconds) by interpolation.
    pub gap_fill: Option<f64>,
    pub noise_reduction: Option<GazeNoiseReduction>,
    /// Merge fixations closer than `(seconds, degrees)`.
    pub merge: Option<(f64, f64)>,
    /// Fixations shorter than this (seconds) become unclassified.
    pub min_fixation: Option<f64>,
    /// Join saccades separated only by unclassified stretches.
    pub reclassify_as_saccade: bool,
    /// The nominal time between samples, seconds; from the data when `None`.
    pub sample_interval: Option<f64>,
    /// The filter for each movement's pupil diameter; none to skip it.
    pub pupil_filter: Option<SignalFilter>,
}

impl Default for IvtFilter {
    fn default() -> Self {
        Self {
            velocity_threshold: 30.0,
            velocity_window: 0.020,
            gap_fill: None,
            noise_reduction: None,
            merge: Some((0.075, 0.5)),
            min_fixation: Some(0.060),
            reclassify_as_saccade: false,
            sample_interval: None,
            pupil_filter: Some(SignalFilter::default()),
        }
    }
}

/// One sample as the filters see it.
#[derive(Clone, Copy)]
pub(super) struct Sample {
    /// µs.
    pub t: i64,
    pub point: Option<[f64; 2]>,
    pub dir: Option<[f64; 3]>,
    pub velocity: Option<f64>,
}

pub(super) fn normalize(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (n > 1e-12 && n.is_finite()).then(|| [v[0] / n, v[1] / n, v[2] / n])
}

/// Degrees between two unit vectors.
pub fn angle_between(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).acos().to_degrees()
}

/// The gaze direction the filter uses for one sample: the 3D gaze point's
/// direction from the scene camera; failing that, the eyes' directions
/// averaged (or the one eye found).
pub fn gaze_direction(g: &GazeSample) -> Option<[f64; 3]> {
    if let Some(d) = g.gaze3d.and_then(normalize) {
        return Some(d);
    }
    match (g.left.gaze_direction.and_then(normalize), g.right.gaze_direction.and_then(normalize)) {
        (Some(l), Some(r)) => normalize([l[0] + r[0], l[1] + r[1], l[2] + r[2]]),
        (Some(d), None) | (None, Some(d)) => Some(d),
        (None, None) => None,
    }
}

impl IvtFilter {
    /// "Tobii I-VT (Attention)": a 100 °/s threshold, for
    /// following attention through head and body movement.
    pub fn attention() -> Self {
        Self { velocity_threshold: 100.0, ..Self::default() }
    }

    /// The filter's name: the preset's, or the threshold.
    pub fn name(&self) -> String {
        if *self == Self::default() {
            "Tobii I-VT (Fixation)".into()
        } else if *self == Self::attention() {
            "Tobii I-VT (Attention)".into()
        } else {
            format!("I-VT ({} °/s)", self.velocity_threshold)
        }
    }

    /// Classify `gaze` (in time order, timestamps in seconds) into eye
    /// movements covering the whole stretch.
    pub fn classify(&self, gaze: &[GazeSample]) -> Vec<EyeMovement> {
        let Some((mut samples, interval)) = prepare(gaze, self.sample_interval, self.gap_fill, self.noise_reduction) else {
            return vec![];
        };
        velocities(&mut samples, (self.velocity_window * 1e6) as i64, interval);
        let break_gap = match self.merge {
            Some((gap, _)) => (gap * 1e6) as i64,
            None => interval * 2,
        };
        let kinds: Vec<MovementKind> = samples.iter().map(|s| kind_of(s, self.velocity_threshold)).collect();
        let moves = movements(&samples, &kinds, interval, break_gap);
        let mut moves = finish(moves, self.merge, self.min_fixation, self.reclassify_as_saccade);
        if let Some(f) = &self.pupil_filter {
            attach_pupil(&mut moves, &f.pupil(gaze));
        }
        moves
    }

    /// Just the fixations.
    pub fn fixations(&self, gaze: &[GazeSample]) -> Vec<EyeMovement> {
        self.classify(gaze).into_iter().filter(EyeMovement::is_fixation).collect()
    }
}

/// Merging, discarding and reclassifying, in that order.
pub(super) fn finish(mut moves: Vec<EyeMovement>, merge_within: Option<(f64, f64)>, min_fixation: Option<f64>, reclassify: bool) -> Vec<EyeMovement> {
    if let Some((gap, angle)) = merge_within {
        moves = merge(moves, gap, angle);
    }
    if let Some(min) = min_fixation {
        for m in &mut moves {
            if m.kind == MovementKind::Fixation && m.duration() < min - 1e-9 {
                m.kind = MovementKind::Unclassified;
            }
        }
    }
    if reclassify {
        moves = reclassify_as_saccade(moves);
    }
    moves
}

/// Each movement's mean filtered pupil diameter.
pub fn attach_pupil(moves: &mut [EyeMovement], pupil: &Series) {
    for m in moves {
        let (mean, n) = mean_between(pupil, m.start, m.end);
        m.pupil_diameter = mean;
        m.pupil_samples = n;
    }
}

/// Gaze in, samples out — the steps every filter shares: eye selection,
/// gap fill-in, noise reduction. Also the nominal sample interval, µs.
pub(super) fn prepare(
    gaze: &[GazeSample],
    sample_interval: Option<f64>,
    gap_fill: Option<f64>,
    noise: Option<GazeNoiseReduction>,
) -> Option<(Vec<Sample>, i64)> {
    let mut samples: Vec<Sample> = gaze
        .iter()
        .filter_map(|g| {
            let t = (g.timestamp? * 1e6).round() as i64;
            let dir = gaze_direction(g);
            let point = g.gaze2d.filter(|_| dir.is_some());
            Some(Sample { t, point, dir: dir.filter(|_| point.is_some()), velocity: None })
        })
        .collect();
    samples.sort_by_key(|s| s.t);
    if samples.is_empty() {
        return None;
    }
    let interval = sample_interval.map(|s| (s * 1e6).round() as i64).unwrap_or_else(|| median_interval(&samples)).max(1);
    if let Some(max) = gap_fill {
        fill_gaps(&mut samples, (max * 1e6) as i64);
    }
    match noise {
        Some(GazeNoiseReduction::MovingMedian(n)) if n >= 3 => smooth(&mut samples, n | 1, true),
        Some(GazeNoiseReduction::MovingAverage(n)) if n >= 3 => smooth(&mut samples, n | 1, false),
        _ => {}
    }
    Some((samples, interval))
}

fn median_interval(s: &[Sample]) -> i64 {
    let mut d: Vec<i64> = s.windows(2).map(|w| w[1].t - w[0].t).filter(|&d| d > 0).collect();
    if d.is_empty() {
        return 20_000;
    }
    d.sort_unstable();
    d[d.len() / 2]
}

/// Gap fill-in: a run of
/// invalid samples after a valid one is interpolated, by sample count, when
/// the next valid sample comes — unless one of them lies more than `max` µs
/// after the last valid sample.
fn fill_gaps(s: &mut [Sample], max: i64) {
    let mut i = 0;
    while i < s.len() {
        if s[i].dir.is_some() {
            i += 1;
            continue;
        }
        let start = i;
        while i < s.len() && s[i].dir.is_none() {
            i += 1;
        }
        if start == 0 || i == s.len() {
            continue;
        }
        let (a, b) = (s[start - 1], s[i]);
        if s[i - 1].t - a.t > max {
            continue;
        }
        let (pa, pb, da, db) = (a.point.unwrap(), b.point.unwrap(), a.dir.unwrap(), b.dir.unwrap());
        let n = (i - start + 1) as f64;
        for (k, x) in s[start..i].iter_mut().enumerate() {
            let f = (k + 1) as f64 / n;
            x.point = Some([pa[0] + (pb[0] - pa[0]) * f, pa[1] + (pb[1] - pa[1]) * f]);
            x.dir = normalize([da[0] + (db[0] - da[0]) * f, da[1] + (db[1] - da[1]) * f, da[2] + (db[2] - da[2]) * f]);
        }
    }
}

/// A moving median or average of `n` samples over each run of valid
/// samples.
fn smooth(s: &mut [Sample], n: usize, median: bool) {
    let orig: Vec<Sample> = s.to_vec();
    let half = n / 2;
    let reduce = |mut v: Vec<f64>| {
        if median {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    for i in 0..s.len() {
        if orig[i].dir.is_none() {
            continue;
        }
        let (mut lo, mut hi) = (i, i);
        while lo > 0 && i - lo < half && orig[lo - 1].dir.is_some() {
            lo -= 1;
        }
        while hi + 1 < s.len() && hi - i < half && orig[hi + 1].dir.is_some() {
            hi += 1;
        }
        // Symmetric around the sample, smaller near the ends of a run.
        let r = (i - lo).min(hi - i);
        let w = &orig[i - r..=i + r];
        let p = |c: usize| reduce(w.iter().map(|x| x.point.unwrap()[c]).collect());
        let d = |c: usize| reduce(w.iter().map(|x| x.dir.unwrap()[c]).collect());
        s[i].point = Some([p(0), p(1)]);
        s[i].dir = normalize([d(0), d(1), d(2)]);
    }
}

/// Angular velocity: over each run of samples with a
/// direction, a window of `size` samples; each sample gets the velocity of
/// the window centred on it, the first and last few that of the first and
/// last window. Runs shorter than the window get none.
fn velocities(s: &mut [Sample], window_us: i64, interval: i64) {
    // The window in samples, rounded down, with a little slack.
    let size = ((window_us as f64 / interval as f64 * 1.01).trunc().max(1.0) + 1.0) as usize;
    let mut i = 0;
    while i < s.len() {
        if s[i].dir.is_none() {
            i += 1;
            continue;
        }
        let start = i;
        while i < s.len() && s[i].dir.is_some() {
            i += 1;
        }
        let run = &mut s[start..i];
        let len = run.len();
        if len < size || size < 2 {
            continue;
        }
        let v = |k: usize| {
            let (a, b) = (run[k], run[k + size - 1]);
            let dt = (b.t - a.t) as f64 / 1e6;
            (dt > 0.0).then(|| angle_between(a.dir.unwrap(), b.dir.unwrap()) / dt)
        };
        let mid = size / 2;
        let windows: Vec<Option<f64>> = (0..=len - size).map(v).collect();
        for (k, sample) in run.iter_mut().enumerate() {
            sample.velocity = windows[k.saturating_sub(mid).min(len - size)];
        }
    }
}

fn kind_of(s: &Sample, threshold: f64) -> MovementKind {
    match (s.dir.is_some(), s.velocity) {
        (true, Some(v)) if v < threshold => MovementKind::Fixation,
        (true, Some(_)) => MovementKind::Saccade,
        (true, None) => MovementKind::Unclassified,
        (false, _) => MovementKind::EyesNotFound,
    }
}

/// Runs of one kind become eye movements; a gap over `break_gap` µs also ends one.
pub(super) fn movements(s: &[Sample], kinds: &[MovementKind], nominal: i64, break_gap: i64) -> Vec<EyeMovement> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut last_of_previous: Option<i64> = None;
    while i < s.len() {
        let kind = kinds[i];
        let start = i;
        i += 1;
        while i < s.len() && kinds[i] == kind && s[i].t - s[i - 1].t <= break_gap {
            i += 1;
        }
        let run = &s[start..i];
        let (first, last) = (run[0].t, run[run.len() - 1].t);
        let begin = match last_of_previous {
            Some(p) if first - p <= nominal * 2 => (p + first) / 2,
            _ => first - nominal / 2,
        };
        let end = match s.get(i) {
            Some(next) if next.t - last <= nominal * 2 => (last + next.t) / 2,
            _ => last + nominal / 2,
        };
        last_of_previous = Some(last);
        let valid: Vec<&Sample> = run.iter().filter(|x| x.dir.is_some()).collect();
        let n = valid.len();
        let point = (n > 0).then(|| {
            let (sx, sy) = valid.iter().fold((0.0, 0.0), |(a, b), x| (a + x.point.unwrap()[0], b + x.point.unwrap()[1]));
            [sx / n as f64, sy / n as f64]
        });
        let direction = (n > 0)
            .then(|| {
                let d = valid.iter().fold([0.0; 3], |a, x| {
                    let d = x.dir.unwrap();
                    [a[0] + d[0], a[1] + d[1], a[2] + d[2]]
                });
                normalize(d)
            })
            .flatten();
        let vels: Vec<f64> = valid.iter().filter_map(|x| x.velocity).collect();
        out.push(EyeMovement {
            kind,
            start: begin as f64 / 1e6,
            end: end as f64 / 1e6,
            point,
            direction,
            mean_velocity: if vels.is_empty() { 0.0 } else { vels.iter().sum::<f64>() / vels.len() as f64 },
            peak_velocity: vels.iter().copied().fold(0.0, f64::max),
            valid_samples: n,
            pupil_diameter: None,
            pupil_samples: 0,
        });
    }
    out
}

/// Merging: from each fixation, look ahead for fixations
/// starting within `gap` of the last one taken and within `angle` of it;
/// everything up to the last such becomes one fixation, its point and
/// direction the valid-sample-weighted mean of what it swallowed.
fn merge(moves: Vec<EyeMovement>, gap: f64, angle: f64) -> Vec<EyeMovement> {
    let mut out: Vec<EyeMovement> = Vec::with_capacity(moves.len());
    let mut i = 0;
    while i < moves.len() {
        if moves[i].kind != MovementKind::Fixation {
            out.push(moves[i].clone());
            i += 1;
            continue;
        }
        let mut last = i;
        for (j, m) in moves.iter().enumerate().skip(i + 1) {
            if m.start > moves[last].end + gap + 1e-9 {
                break;
            }
            if m.kind == MovementKind::Fixation {
                match (m.direction, moves[last].direction) {
                    (Some(a), Some(b)) if angle_between(a, b) <= angle => last = j,
                    _ => break,
                }
            }
        }
        if last == i {
            out.push(moves[i].clone());
            i += 1;
            continue;
        }
        let span = &moves[i..=last];
        let n: usize = span.iter().map(|m| m.valid_samples).sum();
        let mut p = [0.0; 2];
        let mut d = [0.0; 3];
        for m in span.iter().filter(|m| m.valid_samples > 0) {
            let w = m.valid_samples as f64;
            if let Some(q) = m.point {
                p = [p[0] + q[0] * w, p[1] + q[1] * w];
            }
            if let Some(q) = m.direction {
                d = [d[0] + q[0] * w, d[1] + q[1] * w, d[2] + q[2] * w];
            }
        }
        let fixations: Vec<&EyeMovement> = span.iter().filter(|m| m.is_fixation()).collect();
        out.push(EyeMovement {
            kind: MovementKind::Fixation,
            start: moves[i].start,
            end: moves[last].end,
            point: (n > 0).then(|| [p[0] / n as f64, p[1] / n as f64]),
            direction: normalize(d),
            mean_velocity: fixations.iter().map(|m| m.mean_velocity).sum::<f64>() / fixations.len() as f64,
            peak_velocity: fixations.iter().map(|m| m.peak_velocity).fold(0.0, f64::max),
            valid_samples: n,
            pupil_diameter: None,
            pupil_samples: 0,
        });
        i = last + 1;
    }
    out
}

/// Reclassifying: a run of saccades and
/// unclassified movements, starting with a saccade, with one more saccade
/// than unclassified stretches, becomes one saccade — mean velocity
/// weighted by duration, the peak the highest.
pub fn reclassify_as_saccade(moves: Vec<EyeMovement>) -> Vec<EyeMovement> {
    let mut out = Vec::with_capacity(moves.len());
    let mut run: Vec<EyeMovement> = Vec::new();
    let flush = |run: &mut Vec<EyeMovement>, out: &mut Vec<EyeMovement>| {
        let saccades = run.iter().filter(|m| m.is_saccade()).count();
        let unknowns = run.len() - saccades;
        if saccades > 1 && saccades == unknowns + 1 {
            let total: f64 = run.iter().map(EyeMovement::duration).sum();
            let mean = if total > 0.0 { run.iter().map(|m| m.mean_velocity * m.duration()).sum::<f64>() / total } else { 0.0 };
            let peak = run.iter().filter(|m| m.is_saccade()).map(|m| m.peak_velocity).fold(0.0, f64::max);
            out.push(EyeMovement {
                kind: MovementKind::Saccade,
                start: run[0].start,
                end: run[run.len() - 1].end,
                point: None,
                direction: None,
                mean_velocity: mean,
                peak_velocity: peak,
                valid_samples: run.iter().map(|m| m.valid_samples).sum(),
                pupil_diameter: None,
                pupil_samples: 0,
            });
        } else {
            out.append(run);
        }
        run.clear();
    };
    for m in moves {
        match m.kind {
            MovementKind::Saccade => run.push(m),
            MovementKind::Unclassified if !run.is_empty() => run.push(m),
            _ => {
                flush(&mut run, &mut out);
                out.push(m);
            }
        }
    }
    flush(&mut run, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gaze at 50 Hz: a direction `deg` degrees right of straight ahead.
    fn at(t: f64, deg: f64) -> GazeSample {
        let r = deg.to_radians();
        GazeSample { timestamp: Some(t), gaze2d: Some([0.5 + deg / 100.0, 0.5]), gaze3d: Some([r.sin() * 1000.0, 0.0, r.cos() * 1000.0]), ..Default::default() }
    }

    /// Fixate at 0° for 0.5 s, saccade to 10° in 40 ms, fixate 0.5 s.
    fn two_fixations() -> Vec<GazeSample> {
        let mut g = vec![];
        let mut t = 0.0;
        for _ in 0..25 {
            g.push(at(t, 0.0));
            t += 0.02;
        }
        g.push(at(t, 5.0));
        t += 0.02;
        for _ in 0..25 {
            g.push(at(t, 10.0));
            t += 0.02;
        }
        g
    }

    #[test]
    fn a_saccade_separates_two_fixations() {
        let moves = IvtFilter::default().classify(&two_fixations());
        let kinds: Vec<MovementKind> = moves.iter().map(|m| m.kind).collect();
        assert_eq!(kinds, [MovementKind::Fixation, MovementKind::Saccade, MovementKind::Fixation], "{moves:#?}");
        let (a, b) = (&moves[0], &moves[2]);
        assert!((a.point.unwrap()[0] - 0.5).abs() < 1e-9);
        assert!((b.point.unwrap()[0] - 0.6).abs() < 1e-9);
        // Halfway between samples at the joins, half an interval at the ends.
        assert!((a.start + 0.01).abs() < 1e-9, "{}", a.start);
        assert!((moves[1].start - a.end).abs() < 1e-9 && (moves[1].end - b.start).abs() < 1e-9);
        assert!(moves[1].peak_velocity > 200.0, "5° in 20 ms is 250 °/s: {}", moves[1].peak_velocity);
    }

    #[test]
    fn small_drift_merges_and_short_fixations_are_dropped() {
        // Two fixations 0.3° apart, a one-sample spike between: one
        // fixation. (A two-sample spike leaves a one-sample "fixation" 3°
        // away between them, which stops the merge.)
        let mut g = vec![];
        let mut t = 0.0;
        for k in 0..60 {
            let deg = if k < 30 { 0.0 } else { 0.3 };
            g.push(at(t, if k == 30 { 3.0 } else { deg }));
            t += 0.02;
        }
        let fix = IvtFilter::default().fixations(&g);
        assert_eq!(fix.len(), 1, "{fix:#?}");
        assert!(fix[0].duration() > 1.1);

        // A 40 ms fixation between saccades is under 60 ms: unclassified.
        let g: Vec<GazeSample> = [0.0, 8.0, 16.0, 16.0, 24.0, 32.0].iter().enumerate().map(|(i, &d)| at(i as f64 * 0.02, d)).collect();
        assert!(IvtFilter::default().fixations(&g).is_empty());
    }

    #[test]
    fn gaps_are_eyes_not_found_and_attention_is_laxer() {
        let mut g = two_fixations();
        // Two samples missing: 60 ms between the valid ones, under the
        // 75 ms fill-in limit.
        for s in &mut g[5..7] {
            s.gaze2d = None;
            s.gaze3d = None;
        }
        let no_merge = IvtFilter { merge: None, ..IvtFilter::default() };
        assert!(no_merge.classify(&g).iter().any(|m| m.kind == MovementKind::EyesNotFound));
        // Merging bridges the gap (the fixations either side are within
        // 75 ms and 0.5°), and so does filling it in.
        assert_eq!(IvtFilter::default().fixations(&g[..25]).len(), 1);
        let filled = IvtFilter { gap_fill: Some(0.075), ..no_merge }.classify(&g);
        assert!(!filled.iter().any(|m| m.kind == MovementKind::EyesNotFound), "{filled:#?}");

        // 250 °/s is a saccade either way; a 60 °/s drift only to I-VT (Fixation).
        let slow: Vec<GazeSample> = (0..40).map(|i| at(f64::from(i) * 0.02, f64::from(i) * 1.2)).collect();
        assert!(IvtFilter::default().fixations(&slow).is_empty());
        assert_eq!(IvtFilter::attention().fixations(&slow).len(), 1);
    }

    #[test]
    fn saccades_rejoin_across_unclassified_and_pupil_is_attached() {
        let mv = |kind, start: f64| EyeMovement {
            kind,
            start,
            end: start + 0.02,
            point: None,
            direction: None,
            mean_velocity: 100.0,
            peak_velocity: 100.0 + start * 1000.0,
            valid_samples: 1,
            pupil_diameter: None,
            pupil_samples: 0,
        };
        use MovementKind::*;
        let moves = vec![mv(Fixation, 0.0), mv(Saccade, 0.02), mv(Unclassified, 0.04), mv(Saccade, 0.06), mv(Fixation, 0.08), mv(Unclassified, 0.1)];
        let out = reclassify_as_saccade(moves);
        assert_eq!(out.iter().map(|m| m.kind).collect::<Vec<_>>(), [Fixation, Saccade, Fixation, Unclassified]);
        assert!((out[1].start - 0.02).abs() < 1e-12 && (out[1].end - 0.08).abs() < 1e-12 && out[1].peak_velocity == 160.0);
        // Two unclassified between: not one saccade.
        let kept = reclassify_as_saccade(vec![mv(Saccade, 0.0), mv(Unclassified, 0.02), mv(Unclassified, 0.04), mv(Saccade, 0.06)]);
        assert_eq!(kept.len(), 4);

        let mut g = two_fixations();
        for (i, s) in g.iter_mut().enumerate() {
            s.left.pupil_diameter = Some(if i < 25 { 3.0 } else { 4.0 });
        }
        let moves = IvtFilter::default().classify(&g);
        assert_eq!(moves[0].pupil_diameter, Some(3.0));
        assert_eq!(moves[2].pupil_diameter, Some(4.0));
        assert_eq!(moves[0].pupil_samples, 25);
    }

    #[test]
    fn noise_reduction_smooths_a_spike() {
        let mut g: Vec<GazeSample> = (0..30).map(|i| at(f64::from(i) * 0.02, 0.0)).collect();
        g[15] = at(0.30, 1.5);
        let raw = IvtFilter { merge: None, min_fixation: None, ..IvtFilter::default() };
        assert!(raw.classify(&g).iter().any(super::EyeMovement::is_saccade));
        let median = IvtFilter { noise_reduction: Some(GazeNoiseReduction::MovingMedian(3)), ..raw };
        assert_eq!(median.classify(&g).len(), 1, "the median removes a one-sample spike");
    }

    #[test]
    fn window_size_follows_pro_lab() {
        // 20 ms at 50 Hz: 2 samples; at 100 Hz: 3.
        let mut s: Vec<Sample> = (0..10).map(|i| Sample { t: i * 10_000, point: Some([0.0; 2]), dir: Some([0.0, 0.0, 1.0]), velocity: None }).collect();
        velocities(&mut s, 20_000, 10_000);
        assert!(s.iter().all(|x| x.velocity == Some(0.0)));
        let mut short: Vec<Sample> = s[..2].to_vec();
        short.iter_mut().for_each(|x| x.velocity = None);
        velocities(&mut short, 20_000, 10_000);
        assert!(short.iter().all(|x| x.velocity.is_none()), "a run shorter than the window has no velocity");
    }
}
