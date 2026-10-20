//! Signal filters: gap fill-in, moving median and average, Savitzky–Golay
//! smoothing and differentiation, and the pupil and eye-openness filter
//! presets built from them.
//!
//! Every filter works on one series of `(seconds, Option<value>)` samples
//! in time order, a `None` being a sample with nothing measured:
//!
//! * **Gap fill-in** — a run of missing samples after a valid one is filled
//!   by linear interpolation (by sample count) when the next valid sample
//!   arrives, unless a missing sample lies more than the maximum gap after
//!   the last valid one.
//! * **Moving median / average** — over each run of valid samples, the
//!   median or mean of `n` samples centred on each one, the window shrinking
//!   symmetrically at the ends of a run.
//! * **Savitzky–Golay** — a second-order polynomial fit over an odd window;
//!   the window is padded with the first and last samples, and is `None`
//!   wherever a sample in it is.

/// One sample of a scalar signal: seconds, and the value if there was one.
pub type Series = Vec<(f64, Option<f64>)>;

/// How to smooth a series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NoiseReduction {
    /// Moving median over this many samples (odd).
    MovingMedian(usize),
    /// Moving average over this many samples (odd).
    MovingAverage(usize),
    /// Savitzky–Golay, second order, over a window this many seconds long.
    SavitzkyGolay(f64),
}

/// Which eyes make the combined value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EyeSelection {
    Left,
    Right,
    /// Both eyes' mean when both were measured, else the one that was.
    Average,
    /// Both eyes' mean, and nothing unless both were measured.
    StrictAverage,
}

impl EyeSelection {
    pub fn combine(self, left: Option<f64>, right: Option<f64>) -> Option<f64> {
        match (self, left, right) {
            (Self::Left, l, _) => l,
            (Self::Right, _, r) => r,
            (_, Some(l), Some(r)) => Some((l + r) / 2.0),
            (Self::Average, Some(v), None) | (Self::Average, None, Some(v)) => Some(v),
            _ => None,
        }
    }
}

/// Gap fill-in over a series, in place: missing runs whose
/// samples all lie within `max_gap` seconds of the last valid sample are
/// interpolated linearly between the valid samples either side.
pub fn fill_gaps(s: &mut [(f64, Option<f64>)], max_gap: f64) {
    if max_gap <= 0.0 {
        return;
    }
    let mut last_valid: Option<usize> = None;
    let mut missing: Vec<usize> = Vec::new();
    for i in 0..s.len() {
        match s[i].1 {
            Some(v) => {
                if let Some(a) = last_valid.filter(|_| !missing.is_empty()) {
                    let (va, n) = (s[a].1.unwrap(), missing.len() + 1);
                    let step = (v - va) / n as f64;
                    for (k, &m) in missing.iter().enumerate() {
                        s[m].1 = Some(va + (k + 1) as f64 * step);
                    }
                }
                missing.clear();
                last_valid = Some(i);
            }
            None => {
                if let Some(a) = last_valid {
                    missing.push(i);
                    if s[i].0 - s[a].0 > max_gap + 1e-9 {
                        missing.clear();
                        last_valid = None;
                    }
                }
            }
        }
    }
}

/// The median or mean of a symmetric window around each valid sample,
/// within its run of valid samples.
fn sliding(s: &[(f64, Option<f64>)], n: usize, median: bool) -> Series {
    let n = n.max(1) | 1;
    let half = n / 2;
    let mut out: Series = s.to_vec();
    let mut i = 0;
    while i < s.len() {
        if s[i].1.is_none() {
            i += 1;
            continue;
        }
        let start = i;
        while i < s.len() && s[i].1.is_some() {
            i += 1;
        }
        let run: Vec<f64> = s[start..i].iter().map(|x| x.1.unwrap()).collect();
        for k in 0..run.len() {
            let r = k.min(run.len() - 1 - k).min(half);
            let w = &run[k - r..=k + r];
            let v = if median {
                let mut w = w.to_vec();
                w.sort_by(f64::total_cmp);
                w[w.len() / 2]
            } else {
                w.iter().sum::<f64>() / w.len() as f64
            };
            out[start + k].1 = Some(v);
        }
    }
    out
}

pub fn moving_median(s: &[(f64, Option<f64>)], n: usize) -> Series {
    sliding(s, n, true)
}

pub fn moving_average(s: &[(f64, Option<f64>)], n: usize) -> Series {
    sliding(s, n, false)
}

/// The Savitzky–Golay window in samples: the largest odd count that fits the window, at least 3.
pub fn savitzky_golay_window(window: f64, interval: f64) -> usize {
    let n = (2.0 * (window / interval / 2.0).floor() + 1.0) as usize;
    n.max(3)
}

/// The Savitzky–Golay coefficients for position (`deriv` 0) or first
/// derivative per sample (`deriv` 1), second order — column `deriv` of
/// `A (AᵀA)⁻¹`, `A` the window's Vandermonde matrix.
fn savitzky_golay_coefficients(n: usize, deriv: usize) -> Vec<f64> {
    let half = (n as i64 - 1) / 2;
    let a: Vec<[f64; 3]> = (0..n as i64)
        .map(|i| {
            let x = (i - half) as f64;
            [1.0, x, x * x]
        })
        .collect();
    let mut ata = [[0.0; 3]; 3];
    for row in &a {
        for r in 0..3 {
            for c in 0..3 {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    let inv = invert3(ata);
    a.iter().map(|row| (0..3).map(|k| row[k] * inv[k][deriv]).sum()).collect()
}

fn invert3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let [[a, b, c], [d, e, f], [g, h, i]] = m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
}

fn savitzky_golay(s: &[(f64, Option<f64>)], n: usize, deriv: usize) -> Series {
    let n = n.max(3) | 1;
    let c = savitzky_golay_coefficients(n, deriv);
    let half = n / 2;
    let last = s.len().saturating_sub(1);
    (0..s.len())
        .map(|k| {
            let mut acc = 0.0;
            for (j, cj) in c.iter().enumerate() {
                let idx = (k + j).saturating_sub(half).min(last);
                match s[idx].1 {
                    Some(v) => acc += cj * v,
                    None => return (s[k].0, None),
                }
            }
            (s[k].0, Some(acc))
        })
        .collect()
}

/// Savitzky–Golay smoothing over `n` samples (odd, at least 3).
pub fn savitzky_golay_smooth(s: &[(f64, Option<f64>)], n: usize) -> Series {
    savitzky_golay(s, n, 0)
}

/// Savitzky–Golay first derivative over `n` samples, per sample — multiply
/// by the sampling frequency for per second.
pub fn savitzky_golay_derivative(s: &[(f64, Option<f64>)], n: usize) -> Series {
    savitzky_golay(s, n, 1)
}

/// The filter for a two-eyed scalar — pupil diameter or eye
/// openness — each eye
/// gap-filled and smoothed on its own, then combined.
#[derive(Debug, Clone, PartialEq)]
pub struct SignalFilter {
    /// Fill gaps up to this many seconds.
    pub gap_fill: Option<f64>,
    pub noise_reduction: Option<NoiseReduction>,
    pub eyes: EyeSelection,
}

impl Default for SignalFilter {
    /// The "noise reduction" preset: gap fill-in up to 80 ms, a
    /// 5-sample moving median, the eyes averaged.
    fn default() -> Self {
        Self { gap_fill: Some(0.080), noise_reduction: Some(NoiseReduction::MovingMedian(5)), eyes: EyeSelection::Average }
    }
}

impl SignalFilter {
    /// "Raw": no fill-in, no smoothing.
    pub fn raw() -> Self {
        Self { gap_fill: None, noise_reduction: None, eyes: EyeSelection::Average }
    }

    /// The eye-openness preset for blink detection (Nyström et al.): fill-in up to 40 ms, Savitzky–Golay over
    /// 25 ms.
    pub fn nystrom() -> Self {
        Self { gap_fill: Some(0.040), noise_reduction: Some(NoiseReduction::SavitzkyGolay(0.025)), eyes: EyeSelection::Average }
    }

    /// Filter `left` and `right` (same timestamps) into one series;
    /// `interval` is the nominal time between samples, for Savitzky–Golay.
    pub fn apply(&self, left: &[(f64, Option<f64>)], right: &[(f64, Option<f64>)], interval: f64) -> Series {
        let one = |s: &[(f64, Option<f64>)]| {
            let mut s = s.to_vec();
            if let Some(g) = self.gap_fill {
                fill_gaps(&mut s, g);
            }
            match self.noise_reduction {
                Some(NoiseReduction::MovingMedian(n)) => moving_median(&s, n),
                Some(NoiseReduction::MovingAverage(n)) => moving_average(&s, n),
                Some(NoiseReduction::SavitzkyGolay(w)) => savitzky_golay_smooth(&s, savitzky_golay_window(w, interval)),
                None => s,
            }
        };
        let (l, r) = (one(left), one(right));
        l.iter().zip(&r).map(|(a, b)| (a.0, self.eyes.combine(a.1, b.1))).collect()
    }

    /// Gap fill-in and the eyes combined, without smoothing — the input
    /// blink detection differentiates.
    pub fn gap_filled(&self, left: &[(f64, Option<f64>)], right: &[(f64, Option<f64>)]) -> Series {
        let f = Self { noise_reduction: None, ..self.clone() };
        f.apply(left, right, 1.0)
    }

    /// Filtered pupil diameter (mm) over gaze samples.
    pub fn pupil(&self, gaze: &[crate::types::GazeSample]) -> Series {
        let t: Vec<(f64, &crate::types::GazeSample)> = gaze.iter().filter_map(|g| Some((g.timestamp?, g))).collect();
        let left: Series = t.iter().map(|(t, g)| (*t, g.left.pupil_diameter)).collect();
        let right: Series = t.iter().map(|(t, g)| (*t, g.right.pupil_diameter)).collect();
        self.apply(&left, &right, median_interval(&left))
    }
}

/// The median time between consecutive samples, seconds (20 ms when there
/// are too few to tell).
pub fn median_interval(s: &[(f64, Option<f64>)]) -> f64 {
    let mut d: Vec<f64> = s.windows(2).map(|w| w[1].0 - w[0].0).filter(|d| *d > 0.0).collect();
    if d.is_empty() {
        return 0.020;
    }
    d.sort_by(f64::total_cmp);
    d[d.len() / 2]
}

/// The mean of a series' values in `[start, end)`, and how many there were.
pub fn mean_between(s: &[(f64, Option<f64>)], start: f64, end: f64) -> (Option<f64>, usize) {
    let from = s.partition_point(|x| x.0 < start);
    let (mut sum, mut n) = (0.0, 0);
    for x in &s[from..] {
        if x.0 >= end {
            break;
        }
        if let Some(v) = x.1 {
            sum += v;
            n += 1;
        }
    }
    ((n > 0).then(|| sum / n as f64), n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(v: &[Option<f64>]) -> Series {
        v.iter().enumerate().map(|(i, &x)| (i as f64 * 0.02, x)).collect()
    }

    #[test]
    fn gap_fill_follows_pro_lab() {
        // Two missing samples: the last is 40 ms after the valid one, within 75 ms.
        let mut s = series(&[Some(1.0), None, None, Some(4.0)]);
        fill_gaps(&mut s, 0.075);
        assert_eq!(s.iter().map(|x| x.1).collect::<Vec<_>>(), [Some(1.0), Some(2.0), Some(3.0), Some(4.0)]);
        // Four missing: the fourth is 80 ms on — left as it was.
        let mut s = series(&[Some(1.0), None, None, None, None, Some(6.0)]);
        fill_gaps(&mut s, 0.075);
        assert!(s[1..5].iter().all(|x| x.1.is_none()));
        // Nothing before the gap: nothing to fill from.
        let mut s = series(&[None, Some(1.0)]);
        fill_gaps(&mut s, 0.075);
        assert_eq!(s[0].1, None);
    }

    #[test]
    fn windows_shrink_at_run_ends() {
        let s = series(&[Some(1.0), Some(9.0), Some(2.0), Some(3.0), None, Some(5.0)]);
        let m = moving_median(&s, 3);
        assert_eq!(m.iter().map(|x| x.1).collect::<Vec<_>>(), [Some(1.0), Some(2.0), Some(3.0), Some(3.0), None, Some(5.0)]);
        let a = moving_average(&s, 3);
        assert_eq!(a[1].1, Some(4.0));
        assert_eq!(a[0].1, Some(1.0), "a one-sample window at the run's start");
    }

    #[test]
    fn savitzky_golay_is_exact_on_quadratics() {
        let s: Series = (0..20).map(|i| (f64::from(i), Some(0.5 * f64::from(i * i) - 3.0 * f64::from(i) + 2.0))).collect();
        let n = 5;
        let smooth = savitzky_golay_smooth(&s, n);
        let d = savitzky_golay_derivative(&s, n);
        for k in 2..18 {
            let x = k as f64;
            assert!((smooth[k].1.unwrap() - s[k].1.unwrap()).abs() < 1e-9);
            assert!((d[k].1.unwrap() - (x - 3.0)).abs() < 1e-9, "{k}: {:?}", d[k].1);
        }
        assert_eq!(savitzky_golay_window(0.025, 0.02), 3);
        assert_eq!(savitzky_golay_window(0.1, 0.01), 11);
        // A gap anywhere in the window: no value.
        let mut g = s;
        g[10].1 = None;
        assert!(savitzky_golay_smooth(&g, 5)[9].1.is_none() && savitzky_golay_smooth(&g, 5)[13].1.is_some());
    }

    #[test]
    fn eyes_combine() {
        assert_eq!(EyeSelection::Average.combine(Some(3.0), None), Some(3.0));
        assert_eq!(EyeSelection::StrictAverage.combine(Some(3.0), None), None);
        assert_eq!(EyeSelection::Average.combine(Some(3.0), Some(4.0)), Some(3.5));
        let f = SignalFilter::raw();
        let l = series(&[Some(3.0), None]);
        let r = series(&[Some(4.0), Some(5.0)]);
        assert_eq!(f.apply(&l, &r, 0.02).iter().map(|x| x.1).collect::<Vec<_>>(), [Some(3.5), Some(5.0)]);
    }
}
