//! I2MC — "identification by two-means clustering" (Hessels et al., 2017),
//! a fixation filter for noisy data.
//!
//! A window slides along the gaze (200 ms, 20 ms steps). In each, the gaze
//! points are split into two clusters by k-means — at full rate and
//! downsampled 2×, 5× (and 10× above 50 Hz) — and every sample where the
//! cluster changes gets a weight: one over the number of changes at that
//! rate. A sample's weight is the mean over every window it was in. A
//! fixation is wherever the weight stays under the mean plus two standard
//! deviations; saccades are the rest. Windows skip around stretches of
//! missing data. K-means starts from a fixed pseudo-random assignment, so
//! the result is the same every run. Then the I-VT filter's merging and
//! discarding apply, with the same defaults.

use super::filters::SignalFilter;
use super::fixations::{attach_pupil, finish, movements, prepare, EyeMovement, GazeNoiseReduction, MovementKind, Sample};
use crate::types::GazeSample;

/// The I2MC filter's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct I2mcFilter {
    /// Seconds.
    pub window: f64,
    pub step: f64,
    /// The weight cutoff: mean plus this many standard deviations.
    pub deviations: f64,
    pub gap_fill: Option<f64>,
    pub noise_reduction: Option<GazeNoiseReduction>,
    pub merge: Option<(f64, f64)>,
    pub min_fixation: Option<f64>,
    pub reclassify_as_saccade: bool,
    pub sample_interval: Option<f64>,
    pub pupil_filter: Option<SignalFilter>,
}

impl Default for I2mcFilter {
    /// 200 ms windows in 20 ms steps, 2 deviations; gap fill-in up to 75 ms and a
    /// 3-sample moving average on (the I-VT filter has both off); merging
    /// and discarding as I-VT.
    fn default() -> Self {
        Self {
            window: 0.200,
            step: 0.020,
            deviations: 2.0,
            gap_fill: Some(0.075),
            noise_reduction: Some(GazeNoiseReduction::MovingAverage(3)),
            merge: Some((0.075, 0.5)),
            min_fixation: Some(0.060),
            reclassify_as_saccade: false,
            sample_interval: None,
            pupil_filter: Some(SignalFilter::default()),
        }
    }
}

impl I2mcFilter {
    pub fn name(&self) -> String {
        if *self == Self::default() {
            "I2MC".into()
        } else {
            format!("I2MC ({} ms, {} SD)", (self.window * 1000.0).round(), self.deviations)
        }
    }

    /// Classify `gaze` into eye movements, like [`super::IvtFilter::classify`].
    pub fn classify(&self, gaze: &[GazeSample]) -> Vec<EyeMovement> {
        let Some((samples, interval)) = prepare(gaze, self.sample_interval, self.gap_fill, self.noise_reduction) else {
            return vec![];
        };
        let frequency = (1e6 / interval as f64) as i32;
        let weights = gaze_weights(&samples, self.window, self.step, frequency).unwrap_or_else(|| vec![None; samples.len()]);
        let cutoff = cutoff(&weights, self.deviations);
        let kinds: Vec<MovementKind> = samples
            .iter()
            .zip(&weights)
            .map(|(s, w)| match (s.dir.is_some(), w) {
                (true, Some(w)) if *w < cutoff => MovementKind::Fixation,
                (true, Some(_)) => MovementKind::Saccade,
                (true, None) => MovementKind::Unclassified,
                (false, _) => MovementKind::EyesNotFound,
            })
            .collect();
        // The I2MC classifier ends a movement only where the kind changes.
        let moves = movements(&samples, &kinds, interval, i64::MAX);
        let mut moves = finish(moves, self.merge, self.min_fixation, self.reclassify_as_saccade);
        if let Some(f) = &self.pupil_filter {
            attach_pupil(&mut moves, &f.pupil(gaze));
        }
        moves
    }
}

/// The weight cutoff: mean plus `k` population
/// standard deviations.
fn cutoff(weights: &[Option<f64>], k: f64) -> f64 {
    let w: Vec<f64> = weights.iter().flatten().copied().collect();
    if w.is_empty() {
        return 0.0;
    }
    let mean = w.iter().sum::<f64>() / w.len() as f64;
    let sd = (w.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / w.len() as f64).sqrt();
    mean + k * sd
}

/// Knuth's subtractive pseudo-random generator, seeded — the start of
/// k-means' assignment.
struct SubtractiveRandom {
    seeds: [i32; 56],
    inext: usize,
    inextp: usize,
}

impl SubtractiveRandom {
    fn new(seed: i32) -> Self {
        const MSEED: i32 = 161_803_398;
        let mut seeds = [0i32; 56];
        let subtraction = if seed == i32::MIN { i32::MAX } else { seed.abs() };
        let mut mj = MSEED - subtraction;
        seeds[55] = mj;
        let mut mk = 1i32;
        for i in 1..55 {
            let ii = (21 * i) % 55;
            seeds[ii] = mk;
            mk = mj - mk;
            if mk < 0 {
                mk += i32::MAX;
            }
            mj = seeds[ii];
        }
        for _ in 1..5 {
            for i in 1..56 {
                seeds[i] = seeds[i].wrapping_sub(seeds[1 + (i + 30) % 55]);
                if seeds[i] < 0 {
                    seeds[i] += i32::MAX;
                }
            }
        }
        Self { seeds, inext: 0, inextp: 21 }
    }

    fn sample(&mut self) -> f64 {
        self.inext = if self.inext + 1 >= 56 { 1 } else { self.inext + 1 };
        self.inextp = if self.inextp + 1 >= 56 { 1 } else { self.inextp + 1 };
        let mut v = self.seeds[self.inext].wrapping_sub(self.seeds[self.inextp]);
        if v == i32::MAX {
            v -= 1;
        }
        if v < 0 {
            v += i32::MAX;
        }
        self.seeds[self.inext] = v;
        f64::from(v) * (1.0 / f64::from(i32::MAX))
    }

    /// An integer in `min..max`.
    fn next(&mut self, min: i32, max: i32) -> i32 {
        (self.sample() * f64::from(max - min)) as i32 + min
    }
}

/// K-means with two clusters: `None` when one ends up empty.
fn kmeans2(data: &[[f32; 2]]) -> Option<Vec<usize>> {
    if data.len() < 2 {
        return None;
    }
    // The first two points start one in each cluster, the rest at random.
    let mut rng = SubtractiveRandom::new(0);
    let mut clustering: Vec<usize> = (0..data.len()).map(|i| if i < 2 { i } else { rng.next(0, 2) as usize }).collect();
    let mut means = [[0f32; 2]; 2];
    let mut changed = true;
    let mut ok = true;
    let mut iterations = 0;
    while changed && ok && iterations < 100 {
        iterations += 1;
        // `UpdateMeans`.
        let mut counts = [0usize; 2];
        for &c in &clustering {
            counts[c] += 1;
        }
        if counts.contains(&0) {
            ok = false;
        } else {
            means = [[0.0; 2]; 2];
            for (p, &c) in data.iter().zip(&clustering) {
                means[c][0] += p[0];
                means[c][1] += p[1];
            }
            for (m, &n) in means.iter_mut().zip(&counts) {
                m[0] /= n as f32;
                m[1] /= n as f32;
            }
        }
        // `UpdateClustering`.
        let dist = |p: &[f32; 2], m: &[f32; 2]| (f64::from(p[0] - m[0]).powi(2) + f64::from(p[1] - m[1]).powi(2)).sqrt() as f32;
        let next: Vec<usize> = data.iter().map(|p| if dist(p, &means[1]) < dist(p, &means[0]) { 1 } else { 0 }).collect();
        changed = next != clustering;
        if changed {
            let mut counts = [0usize; 2];
            for &c in &next {
                counts[c] += 1;
            }
            if counts.contains(&0) {
                changed = false;
            } else {
                clustering = next;
            }
        }
    }
    let both = clustering.contains(&0) && clustering.contains(&1);
    both.then_some(clustering)
}

/// Each sample's two-cluster weight. `None` when the frequency is not a
/// multiple of every downsampling level, or k-means fails on a window (it
/// is deterministic: trying again fails the same way).
fn gaze_weights(samples: &[Sample], window: f64, step: f64, frequency: i32) -> Option<Vec<Option<f64>>> {
    let n = samples.len();
    let downsamples: &[usize] = if frequency <= 50 { &[2, 5] } else { &[2, 5, 10] };
    if frequency <= 0 || downsamples.iter().any(|&d| frequency as usize % d != 0) {
        return None;
    }
    let ns = (window * f64::from(frequency)).round_ties_even() as usize;
    let step = ((step * f64::from(frequency)).round_ties_even() as usize).max(1);
    if ns < 2 {
        return None;
    }
    // Indices into the window for each downsampling level, ending at the
    // window's last sample, every `ds`.
    let levels: Vec<Vec<usize>> = downsamples
        .iter()
        .map(|&d| {
            let count = (ns as isize - 1) / d as isize;
            (0..=count).rev().map(|i| ns - 1 - (i as usize) * d).filter(|&i| i < ns).collect::<Vec<_>>()
        })
        .collect();
    let missing: Vec<bool> = samples.iter().map(|s| s.dir.is_none()).collect();
    // Where each stretch of missing data starts and ends.
    let (mut starts, mut ends) = (Vec::new(), Vec::new());
    let mut flag = true;
    for i in 0..n {
        if missing[i] && flag {
            starts.push(i as isize);
            flag = false;
        }
        if i + 1 < n && !missing[i + 1] && !flag {
            ends.push(i as isize);
            flag = true;
        }
    }
    if ends.len() < starts.len() {
        ends.push(n as isize - 1);
    }
    let ns_i = ns as isize;
    let mut from: isize;
    if !starts.is_empty() {
        // Valid stretches shorter than a window between two gaps join the gaps.
        let short: Vec<usize> = (1..starts.len()).filter(|&k| starts[k] - ends[k - 1] < ns_i).map(|k| k - 1).collect();
        for &k in short.iter().rev() {
            ends[k] = ends[k + 1];
            ends.remove(k + 1);
            starts.remove(k + 1);
        }
        if starts[0] < ns_i + 1 {
            starts[0] = 0;
        }
        let last = ends.len() - 1;
        if ends[last] > n as isize - ns_i {
            ends[last] = n as isize;
        }
        from = if starts[0] == 0 { ends[0] + 1 } else { 0 };
    } else {
        from = 0;
    }
    let mut to = from + ns_i - 1;
    let mut sums: Vec<Option<f64>> = vec![None; n];
    let mut counts = vec![0usize; n];
    let point = |i: usize| samples[i].point.map_or([0.0, 0.0], |p| [p[0] as f32, p[1] as f32]);
    while to < n as isize {
        let full: Vec<[f32; 2]> = (from..=to).map(|i| point(i as usize)).collect();
        let mut sets = vec![full.clone()];
        sets.extend(levels.iter().map(|idx| idx.iter().map(|&i| full[i]).collect::<Vec<_>>()));
        let clusters: Option<Vec<Vec<usize>>> = sets.iter().map(|d| kmeans2(d)).collect();
        let clusters = clusters?;
        let switches: Vec<Vec<usize>> = clusters.iter().map(|c| c.windows(2).map(|w| w[0].abs_diff(w[1])).collect()).collect();
        let inv: Vec<f64> = switches.iter().map(|s| 1.0 / s.iter().sum::<usize>() as f64).collect();
        let mut w = vec![0.0f64; ns];
        for (i, &s) in switches[0].iter().enumerate() {
            w[i] = s as f64 * inv[0];
        }
        for (l, &d) in downsamples.iter().enumerate() {
            for (k, &s) in switches[l + 1].iter().enumerate() {
                if s == 1 {
                    let at = (k + 1) * d - 1;
                    for x in w.iter_mut().skip(at).take(d) {
                        *x += inv[l + 1];
                    }
                }
            }
        }
        for (k, i) in (from..=to).enumerate() {
            let i = i as usize;
            sums[i] = Some(sums[i].unwrap_or(0.0) + w[k]);
            counts[i] += 1;
        }
        from += step as isize;
        to += step as isize;
        if let Some(f) = (0..starts.len()).find(|&k| (starts[k] >= from && starts[k] <= to) || (ends[k] >= from && ends[k] <= to)) {
            from = if starts[f] != to - step as isize + 1 { starts[f] - ns_i } else { ends[f] + 1 };
            to = from + ns_i - 1;
        }
        if to > n as isize && to - (step as isize) < n as isize {
            let over = to - n as isize;
            to -= over;
            from -= over;
        }
    }
    Some(sums.iter().zip(&counts).map(|(s, &c)| s.map(|s| s / c as f64)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subtractive_random_from_zero() {
        // The generator's first value from seed 0.
        let mut r = SubtractiveRandom::new(0);
        assert!((r.sample() - 0.7262432699679598).abs() < 1e-15);
        let v: Vec<i32> = (0..1000).map(|_| r.next(0, 2)).collect();
        assert!(v.iter().all(|&x| x == 0 || x == 1) && v.iter().filter(|&&x| x == 1).count().abs_diff(500) < 60);
    }

    fn at(t: f64, x: f64, y: f64, noise: f64) -> GazeSample {
        let (x, y) = (x + noise, y - noise * 0.7);
        GazeSample { timestamp: Some(t), gaze2d: Some([x, y]), gaze3d: Some([(x - 0.5) * 1000.0, (y - 0.5) * 1000.0, 1000.0]), ..Default::default() }
    }

    #[test]
    fn noisy_fixations_and_a_saccade() {
        // 50 Hz, two 1 s fixations 0.3 apart with ±0.004 noise, a 40 ms saccade.
        let mut g = vec![];
        let mut t = 0.0;
        let noise = |i: usize| (((i * 7919) % 17) as f64 / 17.0 - 0.5) * 0.008;
        for i in 0..50 {
            g.push(at(t, 0.3, 0.5, noise(i)));
            t += 0.02;
        }
        g.push(at(t, 0.4, 0.5, 0.0));
        t += 0.02;
        g.push(at(t, 0.5, 0.5, 0.0));
        t += 0.02;
        for i in 0..50 {
            g.push(at(t, 0.6, 0.5, noise(i + 50)));
            t += 0.02;
        }
        let moves = I2mcFilter::default().classify(&g);
        let fix: Vec<&EyeMovement> = moves.iter().filter(|m| m.is_fixation()).collect();
        assert_eq!(fix.len(), 2, "{moves:#?}");
        assert!((fix[0].point.unwrap()[0] - 0.3).abs() < 0.01 && (fix[1].point.unwrap()[0] - 0.6).abs() < 0.01);
        assert!(moves.iter().any(super::super::fixations::EyeMovement::is_saccade));
        assert!(fix[0].duration() > 0.7 && fix[1].duration() > 0.7, "{fix:#?}");
    }
}
