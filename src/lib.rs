//! # tobii
//!
//! Tobii Pro Glasses wearable eye trackers in pure Rust: control a
//! [Glasses 3](https://www.tobii.com/products/eye-trackers/wearables/tobii-pro-glasses-3)
//! or Glasses 2 unit, stream live gaze, IMU and scene video, manage and
//! download recordings, read recordings of Glasses 2, 3 and X, and analyse
//! them ([`analysis`]), with synthetic recordings to validate against
//! ([`synth`]).
//!
//! A Glasses 3 unit is a network device: it announces itself over mDNS and
//! serves a JSON API — the `g3api` — on a WebSocket. [`g3_client`] finds
//! units, connects, and turns the API's signals into typed
//! [`types::G3Event`]s; [`g2_client`] does the same for Glasses 2 over REST
//! and UDP.
//!
//! ## Quick start
//!
//! ```no_run
//! use tobii::prelude::*;
//!
//! #[tokio::main]
//! async fn main() -> anyhow::Result<()> {
//!     let client = G3Client::new(G3ClientConfig::default());
//!     let (mut rx, handle) = client.connect().await?;
//!     handle.start().await?;
//!
//!     while let Some(event) = rx.recv().await {
//!         match event {
//!             G3Event::Gaze(g) => println!("gaze: {:?}", g.gaze2d),
//!             G3Event::Disconnected => break,
//!             _ => {}
//!         }
//!     }
//!     Ok(())
//! }
//! ```
//!
//! [`G3Client::connect`](g3_client::G3Client::connect) scans for the first
//! unit, or connects to `TOBII_HOST` when that is set — so the
//! examples run against the mock unit with no hardware:
//!
//! ```text
//! cargo run --example mock_g3                                  # one terminal
//! TOBII_HOST=127.0.0.1:8080 cargo run --example gaze         # another
//! ```
//!
//! ## Module overview
//!
//! | Module | Purpose |
//! |---|---|
//! | [`prelude`] | One-line glob import of the most commonly needed types |
//! | [`g3_client`] | Discovery, connecting, and the [`g3_client::G3Handle`] command API |
//! | [`types`] | All event and data types produced by the client |
//! | [`protocol`] | The `g3api` wire format, paths, and constants |
//! | [`parse`] | Signal bodies (and recording lines) → typed samples |
//! | [`mdns`] | The mDNS query and the minimal DNS codec behind discovery |
//! | [`control`] | Recording settings, recorder, calibration, scene camera |
//! | [`recordings`] | Recordings on the SD card: list, delete, metadata, files, downloads |
//! | [`files`] | The recording file formats, and reading a downloaded recording |
//! | [`analysis`] | Fixations (Tobii I-VT), I2MC, blinks, saccades, areas and times of interest, TSV export |
//! | [`formats`] | Recordings of every model — Glasses 2 (TSLV), 3, and X (protobuf) — read alike |
//! | [`g2_client`] | Tobii Pro Glasses 2: discovery, status, live data, calibration, recording |
//! | [`mp4`] | MP4 container metadata, without decoding |
//! | [`http`] | Plain HTTP to a unit, for its files |
//! | [`user_events`] | Event markers stored as recording metadata, and event templates |
//! | [`network`] | Wi-Fi, Ethernet, access point, direct cable |
//! | [`system`] | Clock and time sync, power and storage, self-test, firmware, calibration markers |
//! | [`webrtc`] | WebRTC signalling for the unit's live stream |
//! | [`video`] | Gaze drawn into the scene video, frame-by-frame reading, export (codecs from threers) |
//! | `mapping` | Gaze mapped onto a reference image: ORB features, RANSAC homographies, AOIs and heatmaps on it (feature `mapping`) |
//! | `lsl` | Lab Streaming Layer outlets for gaze, IMU and events (feature `lsl`) |
//! | [`live`] | Live scene video over RTSP: client, H.264 depacketiser, decoding |
//! | [`synth`] | Synthetic recordings with a known answer, in every model's format, and scoring analysis against them |
//! | [`alerts`] | Battery, storage and head-unit warnings |

pub mod alerts;
pub mod analysis;
pub mod control;
pub mod files;
pub mod formats;
pub mod g2_client;
pub mod g3_client;
pub mod http;
pub mod live;
#[cfg(feature = "lsl")]
pub mod lsl;
#[cfg(feature = "mapping")]
pub mod mapping;
pub mod mdns;
pub mod mp4;
pub mod mpegts;
pub mod network;
pub mod parse;
pub mod protocol;
pub mod recordings;
pub mod synth;
pub mod system;
pub mod types;
pub mod user_events;
pub mod video;
pub mod webrtc;

// ── Prelude ───────────────────────────────────────────────────────────────────

/// Convenience re-exports for downstream crates.
pub mod prelude {
    // ── Client ────────────────────────────────────────────────────────────────
    pub use crate::control::{ExposureMode, ExposureSettings, RecordingMode, RecordingSettings};
    pub use crate::g3_client::{G3Client, G3ClientConfig, G3Device, G3Handle};
    pub use crate::network::{InterfaceStatus, NetworkConfiguration, WifiNetwork};
    pub use crate::recordings::{DownloadProgress, Downloaded, RemoteFile};
    pub use crate::system::{CalibrationMarker, ClockStatus, FirmwareRelease, SystemStatus};
    pub use crate::user_events::{EventTemplate, EventTemplates, RecordingEvent};

    // ── Recording files ───────────────────────────────────────────────────────
    pub use crate::analysis::{Aoi, EyeMovement, IvtFilter, MovementKind};
    pub use crate::files::{DataRecord, LocalRecording, Meta, RecordingIndex};
    pub use crate::formats::{Model, Part, Recording};
    pub use crate::mp4::Mp4Info;

    // ── Events and data types ─────────────────────────────────────────────────
    pub use crate::types::{BatteryStatus, DeviceInfo, EyeData, G3Event, GazeSample, ImuSample, RecordingInfo, SyncPortSample, UserEvent};

    // ── Video ─────────────────────────────────────────────────────────────────
    #[cfg(feature = "video")]
    pub use crate::live::LiveVideo;
    pub use crate::video::{ExportOptions, ExportPhase, ExportStats, Frame, GazeTrack, OverlayStyle, PixelOrder, VideoReader};

    // ── Protocol constants ────────────────────────────────────────────────────
    pub use crate::protocol::{GAZE_FREQUENCY, IMU_FREQUENCY};
}
