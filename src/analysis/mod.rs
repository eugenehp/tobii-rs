//! Analysis of recorded gaze: fixations, saccades, blinks, areas and times
//! of interest, and TSV export.
//!
//! * [`IvtFilter`] — the Tobii I-VT fixation filter with its standard defaults,
//!   gaze samples in, [`EyeMovement`]s out.
//! * [`Aoi`] and [`aoi_metrics`] — time to first fixation, fixation and
//!   visit counts and durations per area.
//! * [`I2mcFilter`] — two-means clustering (I2MC), for noisy data.
//! * [`blinks()`] — blinks from eye openness (two algorithms), from
//!   Glasses X's blink flags, or from both eyes being lost; [`add_blinks`]
//!   puts them among the eye movements.
//! * [`saccades()`] — amplitude and direction of each saccade between two
//!   fixations.
//! * [`filters`] — gap fill-in, moving median and average, Savitzky–Golay,
//!   and the pupil and eye-openness filters built from them.
//! * [`Toi`], [`interval_metrics`] — times of interest from events and the
//!   sync port, bins, and fixation, saccade, blink, pupil and AOI metrics
//!   per interval.
//! * [`write_tsv`] — gaze, IMU, events and eye movements, one row per
//!   sample; [`write_events_tsv`] one row per eye movement.
//!
//! ```no_run
//! use tobii::analysis::{aoi_metrics, Aoi, IvtFilter};
//! use tobii::formats::Recording;
//!
//! let rec = Recording::open("some/recording")?;
//! let gaze = rec.parts[0].gaze()?;
//! let movements = IvtFilter::default().classify(&gaze);
//! let screen = Aoi::rect("screen", [0.3, 0.2, 0.7, 0.6]);
//! for m in aoi_metrics(&[screen], &movements, 0.0) {
//!     println!("{}: first fixated after {:?} s, {} fixations", m.name, m.time_to_first_fixation, m.fixation_count);
//! }
//! # anyhow::Ok(())
//! ```

pub mod aoi;
pub mod blinks;
pub mod export;
pub mod filters;
pub mod fixations;
pub mod i2mc;
pub mod intervals;
pub mod saccades;

pub use aoi::{aoi_metrics, Aoi, AoiMetrics, Glance, Shape};
pub use blinks::{add_blinks, blinks, Blink, BlinkDetector};
pub use export::{write_events_tsv, write_tsv, ExportInfo};
pub use filters::{EyeSelection, NoiseReduction, SignalFilter};
pub use fixations::{EyeMovement, GazeNoiseReduction, IvtFilter, MovementKind};
pub use i2mc::I2mcFilter;
pub use intervals::{bins, interval_metrics, markers, Interval, IntervalMetrics, Marker, Toi};
pub use saccades::{saccades, Saccade};

/// A spec that does not parse: an [`Aoi`], a [`Toi`] or a marker filter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecError(pub String);

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SpecError {}

impl From<String> for SpecError {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for SpecError {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

/// Either fixation filter, chosen at run time.
#[derive(Debug, Clone, PartialEq)]
pub enum FixationFilter {
    Ivt(IvtFilter),
    I2mc(I2mcFilter),
}

impl Default for FixationFilter {
    fn default() -> Self {
        Self::Ivt(IvtFilter::default())
    }
}

impl FixationFilter {
    pub fn classify(&self, gaze: &[crate::types::GazeSample]) -> Vec<EyeMovement> {
        match self {
            Self::Ivt(f) => f.classify(gaze),
            Self::I2mc(f) => f.classify(gaze),
        }
    }

    pub fn name(&self) -> String {
        match self {
            Self::Ivt(f) => f.name(),
            Self::I2mc(f) => f.name(),
        }
    }
}

impl From<IvtFilter> for FixationFilter {
    fn from(f: IvtFilter) -> Self {
        Self::Ivt(f)
    }
}

impl From<I2mcFilter> for FixationFilter {
    fn from(f: I2mcFilter) -> Self {
        Self::I2mc(f)
    }
}
