//! Blinks.
//!
//! Blinks are detected from an **eye-openness** signal — the distance
//! between the eyelids, in millimetres — with one of two algorithms:
//!
//! * **Nyström et al.** (the default): eye openness is gap-filled (40 ms)
//!   and smoothed (Savitzky–Golay, 25 ms); valleys in it deeper than a
//!   tenth of the median openness and wider than 15 ms are candidates. Each
//!   candidate is confirmed by the lid's speed — the Savitzky–Golay
//!   derivative of the gap-filled signal: a closing phase before the
//!   valley's bottom faster than 3 median absolute deviations, an opening
//!   phase after it, both fast enough. Blinks less than 100 ms apart are
//!   merged, ones shorter than 30 ms dropped.
//! * **Threshold**: wherever the filtered openness is under 2 mm.
//!
//! [`BlinkDetector`] is both, for any eye-openness series — from a
//! screen-based tracker, say. Tobii glasses do not record eye openness,
//! so for their recordings there are two more sources:
//!
//! * [`blinks_from_flags`]: Glasses X mark each eye's samples as blinking.
//! * [`blinks_from_gaps`]: both eyes lost for a blink's length of time
//!   (60–500 ms by default). An estimate: a look away or the glasses
//!   slipping can look the same.
//!
//! [`add_blinks`] puts blinks among the eye movements: whatever overlaps a
//! blink is cut back to either side of it.

use super::filters::{median_interval, savitzky_golay_derivative, savitzky_golay_window, NoiseReduction, Series, SignalFilter};
use super::fixations::{EyeMovement, MovementKind};
use crate::types::GazeSample;

/// One blink.
#[derive(Debug, Clone, PartialEq)]
pub struct Blink {
    /// Seconds, on the gaze samples' clock.
    pub start: f64,
    pub end: f64,
    /// When the lids were most closed, and how open they were then (mm);
    /// from eye-openness detection only.
    pub valley: Option<(f64, f64)>,
    /// Peak lid speed closing (negative) and opening, mm/s.
    pub closing_peak_velocity: Option<f64>,
    pub opening_peak_velocity: Option<f64>,
    /// How far the lids moved closing and opening, mm.
    pub closing_amplitude: Option<f64>,
    pub opening_amplitude: Option<f64>,
}

impl Blink {
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }

    fn timed(start: f64, end: f64) -> Self {
        Self { start, end, valley: None, closing_peak_velocity: None, opening_peak_velocity: None, closing_amplitude: None, opening_amplitude: None }
    }
}

/// Which algorithm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BlinkAlgorithm {
    /// Valleys confirmed by lid velocity (Nyström et al.); the default.
    Valleys,
    /// Filtered openness under this many millimetres (usually 2).
    Threshold(f64),
}

/// Blink detection from eye openness.
#[derive(Debug, Clone, PartialEq)]
pub struct BlinkDetector {
    pub algorithm: BlinkAlgorithm,
    /// How the openness is filtered first.
    pub filter: SignalFilter,
    /// Blinks closer than this (seconds) become one.
    pub merge: f64,
    /// Blinks shorter than this (seconds) are dropped.
    pub min_duration: f64,
}

impl Default for BlinkDetector {
    fn default() -> Self {
        Self { algorithm: BlinkAlgorithm::Valleys, filter: SignalFilter::nystrom(), merge: 0.100, min_duration: 0.030 }
    }
}

/// One eye-openness sample: seconds, each eye in millimetres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpennessSample {
    pub timestamp: f64,
    pub left: Option<f64>,
    pub right: Option<f64>,
}

impl BlinkDetector {
    pub fn threshold() -> Self {
        Self { algorithm: BlinkAlgorithm::Threshold(2.0), ..Self::default() }
    }

    /// Blinks in an eye-openness series, in time order.
    pub fn detect(&self, openness: &[OpennessSample]) -> Vec<Blink> {
        let left: Series = openness.iter().map(|s| (s.timestamp, s.left)).collect();
        let right: Series = openness.iter().map(|s| (s.timestamp, s.right)).collect();
        let interval = median_interval(&left);
        let filtered = self.filter.apply(&left, &right, interval);
        match self.algorithm {
            BlinkAlgorithm::Threshold(mm) => threshold_blinks(&filtered, mm),
            BlinkAlgorithm::Valleys => {
                let window = match self.filter.noise_reduction {
                    Some(NoiseReduction::SavitzkyGolay(w)) => w,
                    _ => 0.025,
                };
                let gap_filled = self.filter.gap_filled(&left, &right);
                let blinks = valley_blinks(&filtered, &gap_filled, interval, window);
                let merged = merge_blinks(blinks, self.merge);
                merged.into_iter().filter(|b| b.duration() >= self.min_duration - 1e-9).collect()
            }
        }
    }
}

/// Runs under the threshold, each from
/// halfway after the previous sample to halfway before the next.
fn threshold_blinks(s: &[(f64, Option<f64>)], mm: f64) -> Vec<Blink> {
    let closed = |v: Option<f64>| v.is_some_and(|v| v < mm);
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if !closed(s[i].1) {
            i += 1;
            continue;
        }
        let first = i;
        while i < s.len() && closed(s[i].1) {
            i += 1;
        }
        let last = i - 1;
        let start = if first > 0 { (s[first - 1].0 + s[first].0) / 2.0 } else { s[first].0 };
        let end = if i < s.len() { (s[last].0 + s[i].0) / 2.0 } else { s[last].0 };
        let mut b = Blink::timed(start, end);
        b.valley = s[first].1.map(|v| ((start + end) / 2.0, v));
        out.push(b);
    }
    out
}

/// A valley in the smoothed openness.
#[derive(Debug, Clone)]
struct Valley {
    plateau: f64,
    plateau_start: usize,
    plateau_end: usize,
    prominence: f64,
}

impl Valley {
    fn new(i: usize, v: f64) -> Self {
        Self { plateau: v, plateau_start: i, plateau_end: i, prominence: f64::MAX }
    }

    fn add(&mut self, i: usize, v: f64) {
        if v < self.plateau {
            self.plateau = v;
            self.plateau_start = i;
            self.plateau_end = i;
        } else if (v - self.plateau).abs() < 0.0001 {
            self.plateau_end = i;
        }
    }

    fn index(&self) -> usize {
        (self.plateau_start + self.plateau_end) / 2
    }

    /// The width at half the prominence, in samples.
    fn width(&self, s: &[(f64, Option<f64>)]) -> f64 {
        let depth = self.plateau + self.prominence / 2.0;
        let side = |dir: isize| -> f64 {
            let start = self.index();
            if start == 0 || start == s.len() - 1 {
                return 0.0;
            }
            let mut i = start as isize;
            let n = s.len() as isize;
            while i > 0 && i < n - 1 && s[(i + dir) as usize].1.is_some_and(|v| v < depth) {
                i += dir;
            }
            let dist = (i - start as isize).unsigned_abs() as f64;
            if i == 0 || i == n - 1 {
                return dist;
            }
            let (Some(a), Some(b)) = (s[i as usize].1, s[(i + dir) as usize].1) else { return dist };
            if a == b {
                return dist;
            }
            dist + (depth - a) / (b - a)
        };
        side(-1) + side(1)
    }
}

/// A valley runs from where the
/// signal starts falling to where, having risen, it falls again.
fn detect_valleys(s: &[(f64, Option<f64>)]) -> Vec<Valley> {
    let mut out = Vec::new();
    let mut cur: Option<Valley> = None;
    let mut decreasing = true;
    let mut prev = -1.0;
    for (i, x) in s.iter().enumerate() {
        let Some(v) = x.1 else {
            if let Some(c) = cur.take() {
                out.push(c);
            }
            continue;
        };
        match cur.as_mut() {
            None => {
                cur = Some(Valley::new(i, v));
                decreasing = true;
            }
            Some(c) if decreasing => {
                c.add(i, v);
                if v > prev {
                    decreasing = false;
                }
            }
            Some(_) if v < prev => {
                out.push(cur.take().unwrap());
                cur = Some(Valley::new(i, v));
                decreasing = true;
            }
            Some(c) => c.add(i, v),
        }
        prev = v;
    }
    out.extend(cur);
    out
}

/// Prominences, one direction at a time: each
/// valley's prominence is the least, over both directions, of the highest
/// signal since a lower plateau, less its own plateau.
fn find_prominences(valleys: &mut [Valley], s: &[(f64, Option<f64>)], order: &[usize], reverse: bool) {
    // (plateau, max since)
    let mut stack: Vec<(f64, f64)> = vec![(f64::MIN, f64::MIN)];
    let mut vi = 0;
    let idx = |k: usize| if reverse { s.len() - 1 - k } else { k };
    for k in 0..s.len() {
        let i = idx(k);
        if vi < order.len() && valleys[order[vi]].index() == i {
            let v = &mut valleys[order[vi]];
            while stack.len() > 1 && stack[stack.len() - 1].0 >= v.plateau {
                let top = stack.pop().unwrap();
                let below = stack.last_mut().unwrap();
                below.1 = below.1.max(top.1);
            }
            v.prominence = v.prominence.min(stack[stack.len() - 1].1 - v.plateau);
            stack.push((v.plateau, f64::MIN));
            vi += 1;
        }
        match s[i].1 {
            Some(x) => {
                let top = stack.last_mut().unwrap();
                top.1 = top.1.max(x);
            }
            None => {
                stack.clear();
                stack.push((f64::MIN, f64::MIN));
            }
        }
    }
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

/// Valleys confirmed by lid velocity.
fn valley_blinks(smoothed: &[(f64, Option<f64>)], gap_filled: &[(f64, Option<f64>)], interval: f64, window: f64) -> Vec<Blink> {
    if smoothed.len() < 3 {
        return vec![];
    }
    // Valleys.
    let min_amplitude = median(smoothed.iter().filter_map(|x| x.1).collect()).map_or(0.0, |m| m * 0.1);
    let min_width = 0.015 / interval;
    let mut valleys = detect_valleys(smoothed);
    let mut order: Vec<usize> = (0..valleys.len()).collect();
    order.sort_by_key(|&i| valleys[i].index());
    find_prominences(&mut valleys, smoothed, &order, false);
    let rev: Vec<usize> = order.iter().rev().copied().collect();
    find_prominences(&mut valleys, smoothed, &rev, true);
    let candidates: Vec<(Valley, f64)> = valleys
        .into_iter()
        .filter(|v| v.prominence > min_amplitude && v.prominence < f64::MAX)
        .map(|v| {
            let w = v.width(smoothed);
            (v, w)
        })
        .filter(|(_, w)| *w >= min_width)
        .collect();

    // Lid velocity: the derivative of the gap-filled signal, per second;
    // "original" is the smoothed openness.
    let frequency = (1.0 / interval).round();
    let n = savitzky_golay_window(window, interval);
    let deriv = savitzky_golay_derivative(gap_filled, n);
    let vel: Vec<(f64, Option<f64>, Option<f64>)> = deriv.iter().zip(smoothed).map(|(d, s)| (d.0, d.1.map(|v| v * frequency), s.1)).collect();
    let mad = {
        let vs: Vec<f64> = vel.iter().filter_map(|v| v.1).collect();
        match median(vs.clone()) {
            Some(m) => median(vs.iter().map(|v| (v - m).abs()).collect()).unwrap_or(0.0),
            None => return vec![],
        }
    };
    let (offset_threshold, onset_threshold) = (mad, -mad * 3.0);

    // The fastest sample between `start` and `end` (inclusive, either
    // direction), then outward from it while still faster than the edge
    // threshold: (peak, edge).
    let peak_and_edge = |threshold: f64, start: isize, end: isize| -> Option<(usize, usize)> {
        if start == end {
            return None;
        }
        let dir = if start < end { 1 } else { -1 };
        let faster = |x: f64, y: f64| if threshold > 0.0 { x > y } else { x <= y };
        let len = vel.len() as isize;
        if start < 0 || start >= len {
            return None;
        }
        let mut best = start as usize;
        let mut i = start + dir;
        while (if dir > 0 { i <= end } else { i >= end }) && i < len && i >= 0 {
            let c = vel[i as usize].1;
            if let Some(c) = c {
                if vel[best].1.is_none_or(|b| faster(c, b)) {
                    best = i as usize;
                }
            }
            i += dir;
        }
        vel[best].1?;
        let mut j = best as isize;
        while j + dir >= 0 && j + dir < len && vel[(j + dir) as usize].1.is_some_and(|v| faster(v, threshold)) {
            j += dir;
        }
        let edge = j as usize;
        (vel[edge].1.is_some() && vel[best].2.is_some() && vel[edge].2.is_some()).then_some((best, edge))
    };

    let mut out = Vec::new();
    for (v, width) in candidates {
        let peak = v.index() as isize;
        let Some((close_peak, close_edge)) = peak_and_edge(onset_threshold, peak, peak - width.ceil() as isize) else { continue };
        let Some((open_peak, open_edge)) = peak_and_edge(offset_threshold, peak, peak + width.floor() as isize - 1) else { continue };
        // Onset and peak too close together.
        let (onset, cpk) = (&vel[close_edge], &vel[close_peak]);
        if (onset.2.unwrap() - cpk.2.unwrap()).abs() < 0.1 || (onset.0 - cpk.0).abs() < 0.010 {
            continue;
        }
        // Peak velocities too low.
        let (open_v, close_v) = (vel[open_peak].1.unwrap(), vel[close_peak].1.unwrap());
        if open_v.min(close_v.abs()) < onset_threshold.abs() * 2.0 {
            continue;
        }
        let Some(bottom) = vel[peak as usize].2 else { continue };
        out.push(Blink {
            start: vel[close_edge].0,
            end: vel[open_edge].0,
            valley: Some((vel[peak as usize].0, bottom.max(0.0))),
            closing_peak_velocity: Some(close_v),
            opening_peak_velocity: Some(open_v),
            closing_amplitude: Some(vel[close_edge].2.unwrap() - bottom),
            opening_amplitude: Some(vel[open_edge].2.unwrap() - bottom),
        });
    }
    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    out
}

/// Blinks starting less than `gap` after the
/// previous one ends join it; the merged blink keeps the last one's details.
pub fn merge_blinks(blinks: Vec<Blink>, gap: f64) -> Vec<Blink> {
    let mut out: Vec<Blink> = Vec::new();
    for b in blinks {
        match out.last_mut() {
            Some(prev) if b.start - prev.end < gap - 1e-9 => {
                let start = prev.start;
                *prev = Blink { start, ..b };
            }
            _ => out.push(b),
        }
    }
    out
}

/// Glasses X's blink flags: a blink wherever every eye with a flag says
/// blinking, from halfway after the previous sample to halfway before the
/// next.
pub fn blinks_from_flags(gaze: &[GazeSample]) -> Vec<Blink> {
    let flag = |g: &GazeSample| -> Option<bool> {
        match (g.left.blink, g.right.blink) {
            (None, None) => None,
            (l, r) => Some(l.unwrap_or(true) && r.unwrap_or(true)),
        }
    };
    let s: Series = gaze.iter().filter_map(|g| Some((g.timestamp?, flag(g).map(|b| if b { 0.0 } else { 1.0 })))).collect();
    threshold_blinks(&s, 0.5).into_iter().map(|b| Blink { valley: None, ..b }).collect()
}

/// Settings for [`blinks_from_gaps`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GapBlinks {
    /// The shortest and longest loss of both eyes counted as a blink, s.
    pub min: f64,
    pub max: f64,
}

impl Default for GapBlinks {
    fn default() -> Self {
        Self { min: 0.060, max: 0.500 }
    }
}

/// Both eyes lost — no pupil and no gaze direction for either — between
/// `min` and `max` seconds, measured halfway to the samples either side,
/// with tracked samples both before and after. A heuristic for glasses
/// without eye openness; see the module documentation.
pub fn blinks_from_gaps(gaze: &[GazeSample], settings: GapBlinks) -> Vec<Blink> {
    let lost = |g: &GazeSample| !g.left.is_tracked() && !g.right.is_tracked() && g.gaze2d.is_none();
    let s: Vec<(f64, bool)> = gaze.iter().filter_map(|g| Some((g.timestamp?, lost(g)))).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if !s[i].1 {
            i += 1;
            continue;
        }
        let first = i;
        while i < s.len() && s[i].1 {
            i += 1;
        }
        if first == 0 || i == s.len() {
            continue;
        }
        let start = (s[first - 1].0 + s[first].0) / 2.0;
        let end = (s[i - 1].0 + s[i].0) / 2.0;
        let d = end - start;
        if d >= settings.min - 1e-9 && d <= settings.max + 1e-9 {
            out.push(Blink::timed(start, end));
        }
    }
    out
}

/// Blinks for a recording from glasses: Glasses X's flags when the samples
/// carry them, both eyes lost otherwise.
pub fn blinks(gaze: &[GazeSample]) -> Vec<Blink> {
    if gaze.iter().any(|g| g.left.blink.is_some() || g.right.blink.is_some()) {
        blinks_from_flags(gaze)
    } else {
        blinks_from_gaps(gaze, GapBlinks::default())
    }
}

/// Blinks among `movements`, everything
/// overlapping one cut back to either side of it (and dropped if wholly
/// inside, or if less than a microsecond is left of it).
pub fn add_blinks(movements: &[EyeMovement], blinks: &[Blink]) -> Vec<EyeMovement> {
    let mut out = Vec::with_capacity(movements.len() + blinks.len());
    let mut bi = 0;
    let mut mi = 0;
    let mut em: Option<EyeMovement> = movements.first().cloned();
    let as_movement = |b: &Blink| EyeMovement {
        kind: MovementKind::Blink,
        start: b.start,
        end: b.end,
        point: None,
        direction: None,
        mean_velocity: 0.0,
        peak_velocity: 0.0,
        valid_samples: 0,
        pupil_diameter: None,
        pupil_samples: 0,
    };
    loop {
        let blink = blinks.get(bi);
        match (&mut em, blink) {
            (None, None) => break,
            (None, Some(b)) => {
                out.push(as_movement(b));
                bi += 1;
            }
            (Some(m), None) => {
                out.push(m.clone());
                mi += 1;
                em = movements.get(mi).cloned();
            }
            (Some(m), Some(b)) => {
                if b.end <= m.start {
                    out.push(as_movement(b));
                    bi += 1;
                } else if m.end <= b.start {
                    out.push(m.clone());
                    mi += 1;
                    em = movements.get(mi).cloned();
                } else if m.start >= b.start && m.end <= b.end {
                    mi += 1;
                    em = movements.get(mi).cloned();
                } else if m.start < b.start {
                    out.push(EyeMovement { end: b.start, ..m.clone() });
                    if m.end > b.end {
                        m.start = b.end;
                    } else {
                        mi += 1;
                        em = movements.get(mi).cloned();
                    }
                } else {
                    m.start = b.end;
                }
            }
        }
    }
    // Movement edges are whole microseconds, blink edges need not be.
    out.retain(|m| m.kind == MovementKind::Blink || m.duration() >= 1e-6);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eye openness at 100 Hz, 11 mm open with ±0.1 mm of noise, closing
    /// fully for ~150 ms at each of `at` (seconds).
    fn openness(at: &[f64], secs: f64) -> Vec<OpennessSample> {
        let mut seed = 12345u64;
        (0..(secs * 100.0) as usize)
            .map(|i| {
                let t = i as f64 * 0.01;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let mut v: f64 = 11.0 + 0.2 * ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5);
                for &c in at {
                    let d = (t - c).abs();
                    if d < 0.075 {
                        v = v.min(11.0 * (d / 0.075).powi(2));
                    }
                }
                OpennessSample { timestamp: t, left: Some(v), right: Some(v) }
            })
            .collect()
    }

    #[test]
    fn valleys_find_each_blink() {
        let at = [1.0, 2.5, 4.0];
        let blinks = BlinkDetector::default().detect(&openness(&at, 5.0));
        assert_eq!(blinks.len(), 3, "{blinks:#?}");
        for (b, c) in blinks.iter().zip(at) {
            let (t, v) = b.valley.unwrap();
            assert!((t - c).abs() < 0.015, "valley at {t}, blink at {c}");
            assert!(v < 1.0);
            assert!(b.start < c && b.end > c && b.duration() > 0.05 && b.duration() < 0.2, "{b:?}");
            assert!(b.closing_peak_velocity.unwrap() < 0.0 && b.opening_peak_velocity.unwrap() > 0.0);
        }
        // Threshold: the same blinks, the part under 2 mm.
        let t = BlinkDetector::threshold().detect(&openness(&at, 5.0));
        assert_eq!(t.len(), 3);
        // Under 2 mm for 2 × 0.075 × √(2/11) ≈ 64 ms of each.
        assert!(t.iter().all(|b| (b.duration() - 0.064).abs() < 0.011), "{t:#?}");
    }

    #[test]
    fn close_blinks_merge_and_noise_is_not_a_blink() {
        let blinks = BlinkDetector::default().detect(&openness(&[1.0, 1.17], 2.0));
        assert_eq!(blinks.len(), 1, "17 ms apart at the edges: {blinks:#?}");
        assert!(BlinkDetector::default().detect(&openness(&[], 3.0)).is_empty());
    }

    fn sample(t: f64, tracked: bool) -> GazeSample {
        let eye = crate::types::EyeData { pupil_diameter: tracked.then_some(3.0), ..Default::default() };
        GazeSample { timestamp: Some(t), gaze2d: tracked.then_some([0.5, 0.5]), left: eye.clone(), right: eye, ..Default::default() }
    }

    #[test]
    fn gaps_and_flags() {
        // 50 Hz; lost for 5 samples (100 ms), then for 1 (20 ms), then 40 (800 ms).
        let lost = |i: usize| (10..15).contains(&i) || i == 30 || (50..90).contains(&i);
        let g: Vec<GazeSample> = (0..100).map(|i| sample(i as f64 * 0.02, !lost(i))).collect();
        let b = blinks_from_gaps(&g, GapBlinks::default());
        assert_eq!(b.len(), 1);
        assert!((b[0].start - 0.19).abs() < 1e-9 && (b[0].end - 0.29).abs() < 1e-9, "{b:?}");

        let mut x = g;
        for (i, s) in x.iter_mut().enumerate() {
            s.left.blink = Some(lost(i));
            s.right.blink = Some(lost(i));
        }
        assert_eq!(blinks(&x).len(), 3, "flags say all three");
    }

    #[test]
    fn blinks_cut_what_they_overlap() {
        let m = |kind, start, end| EyeMovement {
            kind,
            start,
            end,
            point: None,
            direction: None,
            mean_velocity: 0.0,
            peak_velocity: 0.0,
            valid_samples: 1,
            pupil_diameter: None,
            pupil_samples: 0,
        };
        let moves = vec![m(MovementKind::Fixation, 0.0, 1.0), m(MovementKind::EyesNotFound, 1.0, 1.2), m(MovementKind::Fixation, 1.2, 2.0)];
        let out = add_blinks(&moves, &[Blink::timed(0.95, 1.25)]);
        let spans: Vec<(MovementKind, f64, f64)> = out.iter().map(|m| (m.kind, m.start, m.end)).collect();
        assert_eq!(spans, [(MovementKind::Fixation, 0.0, 0.95), (MovementKind::Blink, 0.95, 1.25), (MovementKind::Fixation, 1.25, 2.0)]);
    }
}
