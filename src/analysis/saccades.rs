//! Saccade amplitude, direction and end points.
//!
//! Only a saccade with a fixation directly before and after it has them:
//!
//! * **Amplitude** — the angle between the two fixations' gaze directions,
//!   degrees.
//! * **Direction** — of the line from the first fixation's point to the
//!   second's, in the picture: 0° to the right, 90° up, counterclockwise
//!   to 360°.

use super::fixations::{angle_between, EyeMovement};

/// One saccade between two fixations.
#[derive(Debug, Clone, PartialEq)]
pub struct Saccade {
    /// Its position in the movements it came from.
    pub index: usize,
    pub start: f64,
    pub end: f64,
    /// Degrees.
    pub amplitude: f64,
    /// Degrees, 0–360, counterclockwise from the right.
    pub direction: f64,
    /// The fixation points either side, normalised to the video.
    pub from: [f64; 2],
    pub to: [f64; 2],
    /// °/s.
    pub peak_velocity: f64,
    pub mean_velocity: f64,
}

impl Saccade {
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }
}

/// The saccades in `movements` that sit between two fixations. `aspect`
/// is the video's width over its height, for the direction in the picture
/// (16/9 for Glasses 3's 1920×1080).
pub fn saccades(movements: &[EyeMovement], aspect: f64) -> Vec<Saccade> {
    let mut out = Vec::new();
    for (i, w) in movements.windows(3).enumerate() {
        let (before, s, after) = (&w[0], &w[1], &w[2]);
        if !(s.is_saccade() && before.is_fixation() && after.is_fixation()) {
            continue;
        }
        let (Some(a), Some(b), Some(p), Some(q)) = (before.direction, after.direction, before.point, after.point) else { continue };
        let dx = (q[0] - p[0]) * aspect;
        let dy = q[1] - p[1];
        out.push(Saccade {
            index: i + 1,
            start: s.start,
            end: s.end,
            amplitude: angle_between(a, b),
            direction: ((-dy).atan2(dx).to_degrees() + 360.0) % 360.0,
            from: p,
            to: q,
            peak_velocity: s.peak_velocity,
            mean_velocity: s.mean_velocity,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::fixations::MovementKind;
    use super::*;

    fn mv(kind: MovementKind, start: f64, deg: f64, point: [f64; 2]) -> EyeMovement {
        let r: f64 = deg.to_radians();
        EyeMovement {
            kind,
            start,
            end: start + 0.1,
            point: Some(point),
            direction: Some([r.sin(), 0.0, r.cos()]),
            mean_velocity: 100.0,
            peak_velocity: 300.0,
            valid_samples: 5,
            pupil_diameter: None,
            pupil_samples: 0,
        }
    }

    #[test]
    fn amplitude_and_direction() {
        let m = vec![
            mv(MovementKind::Fixation, 0.0, 0.0, [0.5, 0.5]),
            mv(MovementKind::Saccade, 0.1, 5.0, [0.55, 0.5]),
            mv(MovementKind::Fixation, 0.2, 10.0, [0.6, 0.4]),
            mv(MovementKind::Saccade, 0.3, 5.0, [0.6, 0.4]),
            mv(MovementKind::EyesNotFound, 0.4, 0.0, [0.6, 0.4]),
        ];
        let s = saccades(&m, 1.0);
        assert_eq!(s.len(), 1, "the second saccade has no fixation after it");
        assert!((s[0].amplitude - 10.0).abs() < 1e-9);
        // Right and up by the same amount: 45°.
        assert!((s[0].direction - 45.0).abs() < 1e-9, "{}", s[0].direction);
        assert_eq!(s[0].index, 1);
        // Straight down is 270°; with 16:9 the same step is flatter.
        let down = saccades(
            &[
                mv(MovementKind::Fixation, 0.0, 0.0, [0.5, 0.2]),
                mv(MovementKind::Saccade, 0.1, 0.0, [0.0; 2]),
                mv(MovementKind::Fixation, 0.2, 0.0, [0.5, 0.8]),
            ],
            1.0,
        );
        assert!((down[0].direction - 270.0).abs() < 1e-9);
        let wide = saccades(&m, 16.0 / 9.0);
        assert!(wide[0].direction < 45.0);
    }
}
