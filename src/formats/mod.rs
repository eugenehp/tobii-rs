//! Recordings from every Tobii glasses model — Glasses 2, 3 and X — read
//! the same way.
//!
//! | Model | Folder | Data |
//! |---|---|---|
//! | Glasses 2 | `projects/…/recordings/<rec>/segments/<n>/` | TSLV — [`glasses2`] |
//! | Glasses 3 | `<rec>/recording.g3` | gzipped JSON lines — [`crate::files`] |
//! | Glasses X | `<rec>/recording*.json` | gzipped protobuf — [`glassesx`] |
//!
//! [`Recording::open`] tells them apart from the files in the folder. A
//! recording is one or more [`Part`]s, each a scene video with the gaze, IMU
//! and events timed in seconds from that video's start: Glasses 2 cut a
//! recording into segments at every pause, each with its own video; the
//! others have one part.
//!
//! ```no_run
//! use tobii::formats::Recording;
//!
//! let rec = Recording::open("some/recording")?;
//! for part in &rec.parts {
//!     let gaze = part.gaze()?;
//!     println!("{:?} part: {} gaze samples, video {:?}", rec.model, gaze.len(), part.video);
//! }
//! # anyhow::Ok(())
//! ```

pub mod glasses2;
pub mod glassesx;
pub mod protobuf;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Result};

use crate::files::{LocalRecording, INDEX_FILE};
use crate::types::{GazeSample, ImuSample, SyncPortSample, UserEvent};

/// Which glasses made a recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    Glasses2,
    Glasses3,
    GlassesX,
}

impl Model {
    pub fn name(self) -> &'static str {
        match self {
            Self::Glasses2 => "Tobii Pro Glasses 2",
            Self::Glasses3 => "Tobii Pro Glasses 3",
            Self::GlassesX => "Tobii Glasses X",
        }
    }
}

/// A recording on disk, of any model.
#[derive(Clone)]
pub struct Recording {
    pub model: Model,
    pub dir: PathBuf,
    pub name: Option<String>,
    pub created: Option<String>,
    /// Seconds.
    pub duration: Option<f64>,
    /// Whether the gaze point is already drawn into the video (Glasses 3's
    /// "video only" mode).
    pub gaze_overlay: bool,
    pub parts: Vec<Part>,
}

/// One scene video and the data timed to it.
#[derive(Clone)]
pub struct Part {
    pub video: Option<PathBuf>,
    source: Source,
    /// The recording's creation time, the fallback for [`Part::start_unix`].
    created: Option<String>,
}

#[derive(Clone)]
enum Source {
    Glasses2(glasses2::Segment),
    Glasses3(Arc<LocalRecording>),
    GlassesX(Arc<glassesx::GlassesXRecording>),
}

impl Part {
    /// When [`Part::video`] starts, in unix seconds — so sample `t` happened
    /// at `start_unix + t`. Glasses 2 segments have it from the unit's
    /// wall-clock records; otherwise it is the recording's creation time,
    /// which the glasses stamp as recording begins.
    pub fn start_unix(&self) -> Option<f64> {
        if let Source::Glasses2(s) = &self.source {
            if let Ok(Some(t)) = s.wall_clock_start() {
                return Some(t);
            }
        }
        self.created.as_deref().and_then(crate::system::parse_rfc3339)
    }

    /// Gaze, timestamps in seconds from the start of [`Part::video`].
    pub fn gaze(&self) -> Result<Vec<GazeSample>> {
        match &self.source {
            Source::Glasses2(s) => s.gaze(),
            Source::Glasses3(r) => r.gaze(),
            Source::GlassesX(r) => r.gaze(),
        }
    }

    /// IMU, on the same clock. Gyroscope in °/s, accelerometer in m/s².
    pub fn imu(&self) -> Result<Vec<ImuSample>> {
        match &self.source {
            Source::Glasses2(s) => s.imu(),
            Source::Glasses3(r) => r.imu(),
            Source::GlassesX(r) => r.imu(),
        }
    }

    /// Events and sync-port changes, on the same clock. Glasses X
    /// recordings carry none.
    pub fn events(&self) -> Result<(Vec<UserEvent>, Vec<SyncPortSample>)> {
        match &self.source {
            Source::Glasses2(s) => s.events(),
            Source::Glasses3(r) => r.events(),
            Source::GlassesX(_) => Ok((vec![], vec![])),
        }
    }
}

impl Recording {
    /// Which model's recording `path` is, if any.
    pub fn detect(path: impl AsRef<Path>) -> Option<Model> {
        let path = path.as_ref();
        let dir = if path.is_file() { path.parent()? } else { path };
        if dir.join(INDEX_FILE).is_file() {
            Some(Model::Glasses3)
        } else if glassesx::is_recording(dir) {
            Some(Model::GlassesX)
        } else if glasses2::is_recording(dir) {
            Some(Model::Glasses2)
        } else {
            None
        }
    }

    /// Open a recording folder (or a file in one) of any model.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let dir = if path.is_file() { path.parent().unwrap_or(Path::new(".")).to_path_buf() } else { path.to_path_buf() };
        match Self::detect(&dir) {
            Some(Model::Glasses3) => Ok(Self::from_glasses3(LocalRecording::open(&dir)?)),
            Some(Model::GlassesX) => Ok(Self::from_glassesx(glassesx::GlassesXRecording::open(&dir)?)),
            Some(Model::Glasses2) => Ok(Self::from_glasses2(glasses2::Glasses2Recording::open(&dir)?)),
            None => bail!(
                "{}: not a recording — expected {INDEX_FILE} (Glasses 3), recording*.json with {} (Glasses X), \
                 or segments/ with {} (Glasses 2)",
                dir.display(),
                glassesx::GAZE2D_FILE,
                glasses2::EYE_TRACKER_FILE
            ),
        }
    }

    pub fn from_glasses3(r: LocalRecording) -> Self {
        let video = r.index.scene_video.as_ref().map(|v| r.path(v));
        Self {
            model: Model::Glasses3,
            dir: r.dir.clone(),
            name: r.index.name.clone(),
            created: r.index.created.clone(),
            duration: r.index.duration,
            gaze_overlay: r.index.gaze_overlay,
            parts: vec![Part { video, created: r.index.created.clone(), source: Source::Glasses3(Arc::new(r)) }],
        }
    }

    pub fn from_glassesx(r: glassesx::GlassesXRecording) -> Self {
        Self {
            model: Model::GlassesX,
            dir: r.dir.clone(),
            name: r.name.clone(),
            created: r.created.clone(),
            duration: r.duration,
            gaze_overlay: false,
            parts: vec![Part { video: r.scene_video(), created: r.created.clone(), source: Source::GlassesX(Arc::new(r)) }],
        }
    }

    pub fn from_glasses2(r: glasses2::Glasses2Recording) -> Self {
        Self {
            model: Model::Glasses2,
            dir: r.dir.clone(),
            name: r.name(),
            created: r.created(),
            duration: r.duration(),
            gaze_overlay: false,
            parts: r.segments.iter().map(|s| Part { video: s.video(), created: r.created(), source: Source::Glasses2(s.clone()) }).collect(),
        }
    }
}
