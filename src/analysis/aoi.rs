//! Areas of interest on the scene video, and their metrics.
//!
//! An AOI here is a shape in the video's normalised coordinates — `(0, 0)`
//! top left, `(1, 1)` bottom right — optionally active only for part of the
//! recording. On wearable video that suits what stays put in the picture:
//! a screen or dashboard in front of a seated wearer, or a stretch of the
//! recording where the scene holds still. (For the rest, map gaze
//! onto a reference image first: [`crate::mapping`].)
//!
//! Metrics are over the fixations from
//! [`super::IvtFilter`]:
//!
//! * **Time to first fixation** — from the AOI becoming active to the start
//!   of the first fixation in it.
//! * **Duration of first fixation**, **number of fixations**, **total and
//!   average fixation duration**.
//! * **Visits** — from a fixation entering the AOI to the end of the last
//!   fixation before one outside it: their number and total duration.
//! * **Glances** — a visit, and the saccade into it (one ending where the
//!   visit starts, within a millisecond). A glance is
//!   *partial* when no saccade leads into it or none leads out.
//! * **Average pupil diameter** — over every filtered pupil sample in the
//!   AOI's fixations.

use super::fixations::EyeMovement;

/// An AOI's outline.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// `[x0, y0, x1, y1]`.
    Rect([f64; 4]),
    /// Vertices in order.
    Polygon(Vec<[f64; 2]>),
    /// Centre and radius (in the video's width units, so a circle on screen
    /// only for square video — an ellipse otherwise).
    Circle([f64; 2], f64),
}

impl Shape {
    pub fn contains(&self, p: [f64; 2]) -> bool {
        match self {
            Self::Rect([x0, y0, x1, y1]) => p[0] >= x0.min(*x1) && p[0] <= x0.max(*x1) && p[1] >= y0.min(*y1) && p[1] <= y0.max(*y1),
            Self::Circle(c, r) => (p[0] - c[0]).hypot(p[1] - c[1]) <= *r,
            Self::Polygon(v) => {
                // Ray casting.
                let mut inside = false;
                let n = v.len();
                for i in 0..n {
                    let (a, b) = (v[i], v[(i + n - 1) % n]);
                    if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
                        inside = !inside;
                    }
                }
                inside
            }
        }
    }
}

/// An area of interest.
#[derive(Debug, Clone, PartialEq)]
pub struct Aoi {
    pub name: String,
    pub shape: Shape,
    /// Seconds; the whole recording when `None`.
    pub active: Option<(f64, f64)>,
}

impl Aoi {
    pub fn rect(name: impl Into<String>, rect: [f64; 4]) -> Self {
        Self { name: name.into(), shape: Shape::Rect(rect), active: None }
    }

    /// Parse `name:x0,y0,x1,y1` (a rectangle), `name:circle:x,y,r`, or
    /// `name:poly:x,y,x,y,…`, with an optional `@start-end` (seconds).
    pub fn parse(spec: &str) -> Result<Self, super::SpecError> {
        let (spec, active) = match spec.rsplit_once('@') {
            Some((s, range)) => {
                let (a, b) = range.split_once('-').ok_or("@start-end")?;
                (s, Some((a.trim().parse::<f64>().map_err(|e| e.to_string())?, b.trim().parse::<f64>().map_err(|e| e.to_string())?)))
            }
            None => (spec, None),
        };
        let (name, rest) = spec.split_once(':').ok_or("name:shape")?;
        let nums = |s: &str| s.split(',').map(|x| x.trim().parse::<f64>().map_err(|e| format!("{x:?}: {e}"))).collect::<Result<Vec<_>, _>>();
        let shape = if let Some(c) = rest.strip_prefix("circle:") {
            match nums(c)?[..] {
                [x, y, r] => Shape::Circle([x, y], r),
                _ => return Err("circle:x,y,r".into()),
            }
        } else if let Some(p) = rest.strip_prefix("poly:") {
            let n = nums(p)?;
            if n.len() < 6 || n.len() % 2 != 0 {
                return Err("poly: three or more x,y pairs".into());
            }
            Shape::Polygon(n.chunks(2).map(|c| [c[0], c[1]]).collect())
        } else {
            match nums(rest)?[..] {
                [x0, y0, x1, y1] => Shape::Rect([x0, y0, x1, y1]),
                _ => return Err("x0,y0,x1,y1".into()),
            }
        };
        Ok(Self { name: name.to_owned(), shape, active })
    }

    fn active_at(&self, t: f64) -> bool {
        self.active.is_none_or(|(a, b)| t >= a && t < b)
    }

    fn hit(&self, f: &EyeMovement) -> bool {
        f.is_fixation() && self.active_at(f.start) && f.point.is_some_and(|p| self.shape.contains(p))
    }
}

/// The metrics for one AOI.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AoiMetrics {
    pub name: String,
    /// Seconds from the AOI becoming active (or the first sample) to its
    /// first fixation; `None` when never fixated.
    pub time_to_first_fixation: Option<f64>,
    pub first_fixation_duration: Option<f64>,
    pub fixation_count: usize,
    pub total_fixation_duration: f64,
    pub visit_count: usize,
    pub total_visit_duration: f64,
    /// Each visit, `(start, end)` in seconds.
    pub visits: Vec<(f64, f64)>,
    pub glances: Vec<Glance>,
    /// Mean filtered pupil diameter over the AOI's fixations, mm.
    pub average_pupil_diameter: Option<f64>,
}

/// A visit and the saccade leading into it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glance {
    pub start: f64,
    pub end: f64,
    /// No saccade into it, or none out of it.
    pub partial: bool,
}

impl Glance {
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }
}

impl AoiMetrics {
    pub fn average_fixation_duration(&self) -> Option<f64> {
        (self.fixation_count > 0).then(|| self.total_fixation_duration / self.fixation_count as f64)
    }

    pub fn average_visit_duration(&self) -> Option<f64> {
        (self.visit_count > 0).then(|| self.total_visit_duration / self.visit_count as f64)
    }

    pub fn glance_count(&self) -> usize {
        self.glances.len()
    }

    pub fn total_glance_duration(&self) -> f64 {
        self.glances.iter().map(Glance::duration).sum::<f64>() + 0.0
    }

    pub fn average_glance_duration(&self) -> Option<f64> {
        (!self.glances.is_empty()).then(|| self.total_glance_duration() / self.glances.len() as f64)
    }

    pub fn min_glance_duration(&self) -> Option<f64> {
        self.glances.iter().map(Glance::duration).reduce(f64::min)
    }

    pub fn max_glance_duration(&self) -> Option<f64> {
        self.glances.iter().map(Glance::duration).reduce(f64::max)
    }

    pub fn first_glance_duration(&self) -> Option<f64> {
        self.glances.first().map(Glance::duration)
    }
}

/// Metrics for each AOI over `movements` (the output of
/// [`super::IvtFilter::classify`]; non-fixations are ignored except that
/// they do not end a visit, and saccades start glances). `start` is when
/// the recording — or the interval measured — starts, for time to first
/// fixation.
pub fn aoi_metrics(aois: &[Aoi], movements: &[EyeMovement], start: f64) -> Vec<AoiMetrics> {
    let fixations: Vec<&EyeMovement> = movements.iter().filter(|m| m.is_fixation()).collect();
    let saccades: Vec<&EyeMovement> = movements.iter().filter(|m| m.is_saccade()).collect();
    aois.iter()
        .map(|aoi| {
            let mut m = AoiMetrics { name: aoi.name.clone(), ..Default::default() };
            let from = aoi.active.map_or(start, |(a, _)| a.max(start));
            let mut visit: Option<(f64, f64)> = None;
            let (mut pupil_sum, mut pupil_n) = (0.0, 0usize);
            for f in &fixations {
                if aoi.hit(f) {
                    if m.fixation_count == 0 {
                        m.time_to_first_fixation = Some((f.start - from).max(0.0));
                        m.first_fixation_duration = Some(f.duration());
                    }
                    m.fixation_count += 1;
                    m.total_fixation_duration += f.duration();
                    if let Some(p) = f.pupil_diameter {
                        pupil_sum += p * f.pupil_samples as f64;
                        pupil_n += f.pupil_samples;
                    }
                    visit = Some(match visit {
                        Some((s, _)) => (s, f.end),
                        None => (f.start, f.end),
                    });
                } else if let Some(v) = visit.take() {
                    m.visits.push(v);
                }
            }
            m.visits.extend(visit);
            m.visit_count = m.visits.len();
            m.total_visit_duration = m.visits.iter().map(|(s, e)| e - s).sum::<f64>() + 0.0;
            m.average_pupil_diameter = (pupil_n > 0).then(|| pupil_sum / pupil_n as f64);
            m.glances = m
                .visits
                .iter()
                .map(|&(vs, ve)| {
                    let into = saccades.iter().find(|s| (s.end - vs).abs() <= 0.001);
                    let out_of = saccades.iter().any(|s| s.start >= vs && s.end >= ve);
                    Glance { start: into.map_or(vs, |s| s.start), end: ve, partial: into.is_none() || !out_of }
                })
                .collect();
            m
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::fixations::MovementKind;
    use super::*;

    fn fix(start: f64, end: f64, p: [f64; 2]) -> EyeMovement {
        EyeMovement {
            kind: MovementKind::Fixation,
            start,
            end,
            point: Some(p),
            direction: None,
            mean_velocity: 0.0,
            peak_velocity: 0.0,
            valid_samples: 10,
            pupil_diameter: Some(3.0 + start),
            pupil_samples: 10,
        }
    }

    #[test]
    fn glances_take_in_the_saccade_before() {
        let sac = |start: f64, end: f64| EyeMovement { kind: MovementKind::Saccade, point: None, ..fix(start, end, [0.0, 0.0]) };
        let moves = vec![fix(0.0, 0.2, [0.1, 0.1]), sac(0.2, 0.3), fix(0.3, 0.5, [0.6, 0.6]), sac(0.5, 0.6), fix(0.6, 0.9, [0.1, 0.1])];
        let m = &aoi_metrics(&[Aoi::rect("a", [0.5, 0.5, 0.9, 0.9])], &moves, 0.0)[0];
        assert_eq!(m.glances, [Glance { start: 0.2, end: 0.5, partial: false }]);
        assert!((m.average_pupil_diameter.unwrap() - 3.3).abs() < 1e-9);
        // A visit with nothing leading in is partial and starts with the fixation.
        let m = &aoi_metrics(&[Aoi::rect("b", [0.0, 0.0, 0.2, 0.2])], &moves, 0.0)[0];
        assert_eq!(m.glance_count(), 2);
        assert!(m.glances[0].partial && m.glances[0].start == 0.0);
        assert_eq!(m.glances[1].start, 0.5);
    }

    #[test]
    fn metrics_count_fixations_and_visits() {
        let moves = vec![fix(0.0, 0.2, [0.1, 0.1]), fix(0.3, 0.5, [0.6, 0.6]), fix(0.6, 0.9, [0.7, 0.6]), fix(1.0, 1.1, [0.1, 0.1]), fix(1.2, 1.5, [0.6, 0.7])];
        let aoi = Aoi::rect("screen", [0.5, 0.5, 0.9, 0.9]);
        let m = &aoi_metrics(&[aoi], &moves, 0.0)[0];
        assert_eq!(m.time_to_first_fixation, Some(0.3));
        assert_eq!(m.first_fixation_duration.map(|d| (d * 1e9).round() / 1e9), Some(0.2));
        assert_eq!(m.fixation_count, 3);
        assert!((m.total_fixation_duration - 0.8).abs() < 1e-9);
        assert_eq!(m.visit_count, 2);
        assert!((m.total_visit_duration - 0.9).abs() < 1e-9, "0.3–0.9 and 1.2–1.5: {}", m.total_visit_duration);
    }

    #[test]
    fn shapes_and_specs() {
        let a = Aoi::parse("door:poly:0,0,1,0,0,1@2-5").unwrap();
        assert!(a.shape.contains([0.2, 0.2]) && !a.shape.contains([0.8, 0.8]));
        assert_eq!(a.active, Some((2.0, 5.0)));
        assert!(Aoi::parse("c:circle:0.5,0.5,0.1").unwrap().shape.contains([0.55, 0.5]));
        assert!(Aoi::parse("bad").is_err() && Aoi::parse("x:1,2").is_err());
        // Inactive at the time: not a hit.
        let m = aoi_metrics(&[a], &[fix(0.0, 0.5, [0.2, 0.2])], 0.0);
        assert_eq!(m[0].fixation_count, 0);
    }
}
