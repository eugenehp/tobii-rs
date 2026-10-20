//! Event and data types produced by [`crate::g3_client::G3Client`].
//!
//! Every type here is a direct mapping of a JSON object the glasses send. Field
//! names follow the Glasses 3 data format (`gaze2d`, `eyeleft`,
//! `pupildiameter`, …), and every field the firmware may leave out is an
//! `Option`: an eye that is closed or not tracked produces a sample with the
//! fields missing, not a sample with zeros in them.

use serde_json::Value;

/// One eye's part of a [`GazeSample`].
///
/// All three fields are absent when the eye is not tracked in this sample.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EyeData {
    /// Position of the eye's cornea centre, in millimetres, in the glasses'
    /// coordinate system (origin at the scene camera).
    pub gaze_origin: Option<[f64; 3]>,
    /// Unit vector of the eye's gaze direction, in the same coordinate system.
    pub gaze_direction: Option<[f64; 3]>,
    /// Pupil diameter in millimetres.
    pub pupil_diameter: Option<f64>,
    /// Whether the eye tracker judged the eye closed in a blink — only
    /// Glasses X report it; `None` from the others.
    pub blink: Option<bool>,
}

impl EyeData {
    /// Whether anything at all was tracked for this eye.
    pub fn is_tracked(&self) -> bool {
        self.gaze_origin.is_some() || self.gaze_direction.is_some() || self.pupil_diameter.is_some()
    }
}

/// One gaze sample — 50 Hz by default, 100 Hz on units licensed for it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GazeSample {
    /// Device timestamp in seconds, when the glasses supplied one.
    ///
    /// Live samples are stamped on the glasses' own clock; it is not wall
    /// time and is only meaningful relative to other samples from the same
    /// unit.
    pub timestamp: Option<f64>,
    /// Gaze point in the scene camera image, normalised: `(0, 0)` is the top
    /// left corner of the video and `(1, 1)` the bottom right.
    ///
    /// Absent when neither eye was tracked.
    pub gaze2d: Option<[f64; 2]>,
    /// Binocular gaze point in millimetres, in the glasses' coordinate system.
    pub gaze3d: Option<[f64; 3]>,
    /// The left eye.
    pub left: EyeData,
    /// The right eye.
    pub right: EyeData,
}

impl GazeSample {
    /// Whether the glasses produced a gaze point for this sample.
    pub fn is_valid(&self) -> bool {
        self.gaze2d.is_some()
    }
}

/// One inertial sample.
///
/// The accelerometer and gyroscope report together at about 100 Hz; the
/// magnetometer reports separately at about 10 Hz. A sample carries whichever
/// of the three the glasses sent in that message.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImuSample {
    /// Device timestamp in seconds, when supplied.
    pub timestamp: Option<f64>,
    /// Acceleration in m/s² (gravity included).
    pub accelerometer: Option<[f64; 3]>,
    /// Angular velocity in °/s.
    pub gyroscope: Option<[f64; 3]>,
    /// Magnetic field in µT.
    pub magnetometer: Option<[f64; 3]>,
}

/// A user event — a marker injected through
/// [`crate::g3_client::G3Handle::send_event`] by this or any other client.
#[derive(Debug, Clone, PartialEq)]
pub struct UserEvent {
    /// Device timestamp in seconds, when supplied.
    pub timestamp: Option<f64>,
    /// The event's tag, a free-form string chosen by whoever sent it.
    pub tag: String,
    /// The event's payload, any JSON value.
    pub object: Value,
}

/// A change on the sync port (the 3.5 mm TTL connector on the recording unit).
#[derive(Debug, Clone, PartialEq)]
pub struct SyncPortSample {
    /// Device timestamp in seconds, when supplied.
    pub timestamp: Option<f64>,
    /// `"in"` or `"out"` — which way the port is configured.
    pub direction: String,
    /// The level the port changed to: `0` or `1`.
    pub value: i64,
}

/// Battery state, polled from `system/battery`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatteryStatus {
    /// State of charge, `0.0`–`1.0`.
    pub level: f64,
    /// Estimated seconds of recording left, when the glasses report it.
    pub remaining_time: Option<f64>,
}

/// What [`crate::g3_client::G3Handle::info`] reports about a unit.
#[derive(Debug, Clone, Default)]
pub struct DeviceInfo {
    /// Recording unit serial, e.g. `TG03B-080200005381`.
    pub recording_unit_serial: Option<String>,
    /// Head unit (the glasses themselves) serial.
    pub head_unit_serial: Option<String>,
    /// Firmware version string.
    pub firmware_version: Option<String>,
    /// Battery state of charge, `0.0`–`1.0`.
    pub battery_level: Option<f64>,
    /// Estimated seconds of battery left.
    pub battery_remaining_time: Option<f64>,
    /// SD card free space, in bytes.
    pub storage_free: Option<u64>,
    /// Estimated seconds of recording the SD card has room for.
    pub storage_remaining_time: Option<f64>,
    /// Gaze sample rate the unit is set to, in Hz.
    pub gaze_frequency: Option<f64>,
    /// Whether a head unit is plugged in, as the firmware words it
    /// (`"connected"`, `"disconnected"`, …).
    pub head_unit_state: Option<String>,
    /// UUID of the recording in progress, when there is one.
    pub recording: Option<String>,
}

/// A recording stored on the SD card, as the API describes it.
///
/// For what the recording's own index says — its files, snapshots, sample
/// counts — see [`crate::files::RecordingIndex`], from
/// [`crate::g3_client::G3Handle::recording_index`].
#[derive(Debug, Clone)]
pub struct RecordingInfo {
    /// The recording's UUID.
    pub uuid: String,
    /// Its visible name, or the folder name when it was given none.
    pub name: Option<String>,
    /// The folder it is stored in on the SD card.
    pub folder: Option<String>,
    /// When it was made, as the RFC 3339 timestamp the glasses report.
    pub created: Option<String>,
    /// Its length in seconds.
    pub duration: Option<f64>,
    /// The path its files are served under over HTTP, e.g.
    /// `/recordings/<folder>`.
    pub http_path: Option<String>,
    /// Whether the gaze point is burned into its video ("Video only").
    pub gaze_overlay: Option<bool>,
    /// Gaze samples recorded, and how many had a gaze point.
    pub gaze_samples: Option<u64>,
    pub valid_gaze_samples: Option<u64>,
}

impl RecordingInfo {
    /// The share of gaze samples with a gaze point.
    pub fn gaze_coverage(&self) -> Option<f64> {
        match (self.gaze_samples, self.valid_gaze_samples) {
            (Some(0), _) => Some(0.0),
            (Some(n), Some(v)) => Some(v as f64 / n as f64),
            _ => None,
        }
    }
}

/// All events emitted by [`crate::g3_client::G3Client`].
///
/// Consumers receive these through the `mpsc::Receiver` returned by
/// [`crate::g3_client::G3Client::connect`] or
/// [`crate::g3_client::G3Client::connect_to`].
#[derive(Debug, Clone)]
pub enum G3Event {
    /// A gaze sample (`rudimentary:gaze`).
    Gaze(GazeSample),
    /// An IMU sample (`rudimentary:imu`).
    Imu(ImuSample),
    /// A user event (`rudimentary:event`).
    Event(UserEvent),
    /// A sync-port change (`rudimentary:sync-port`).
    SyncPort(SyncPortSample),
    /// Battery state, every few seconds while connected — it doubles as the
    /// liveness check, so its arrival is also proof the link is up.
    Battery(BatteryStatus),
    /// The recorder started; carries the new recording's UUID.
    RecordingStarted(String),
    /// The recorder stopped; carries the folder name the glasses report.
    RecordingStopped(String),
    /// A recording appeared on the SD card (a recording finished, or a card
    /// was inserted). Carries its UUID.
    RecordingAdded(String),
    /// A recording was deleted, or its card removed. Carries its UUID.
    RecordingRemoved(String),
    /// A setting changed — by this client or any other. `node` is
    /// `"settings"` or `"scenecamera"`; read the property to see its value.
    SettingChanged { node: String, property: String },
    /// Where the calibration card is (`calibrate:marker`), while
    /// [`crate::g3_client::G3Handle::calibration_markers`] runs — or, from
    /// a Glasses 2 unit, while it calibrates.
    CalibrationMarker(crate::system::CalibrationMarker),
    /// Glasses 2: a scene-video time paired with the unit's clock — `pts`,
    /// the live MPEG-TS stream's 90 kHz presentation time, or `vts`, µs
    /// into the recorded video file. See [`crate::g2_client::VideoClock`].
    VideoSync { timestamp: f64, pts: Option<i64>, vts: Option<i64> },
    /// A network interface changed state (`network/wifi:state-change`,
    /// `network/ethernet:state-change`).
    NetworkStateChanged {
        /// `"wifi"` or `"ethernet"`.
        interface: String,
        state: String,
        reason: Option<String>,
    },
    /// Firmware upgrade progress, each `0`–`1`: the upload, then the
    /// installation.
    FirmwareProgress { upload: f64, upgrade: f64 },
    /// The firmware upgrade finished — successfully or not. The unit reboots.
    FirmwareCompleted(bool),
    /// The unit's ICE candidate for a WebRTC session.
    WebRtcIceCandidate { session: String, sdp_mline_index: u32, candidate: String },
    /// A WebRTC session expired for want of keepalives.
    WebRtcTimedOut(String),
    /// A signal this crate has no typed decoder for — anything subscribed to
    /// with [`crate::g3_client::G3Handle::subscribe`].
    Signal {
        /// The signal's path, e.g. `/system/battery:state-changed`.
        path: String,
        /// The signal's body, as sent.
        body: Value,
    },
    /// The WebSocket is open and the unit has identified itself.
    /// Carries the recording unit serial.
    Connected(String),
    /// The link was lost, or [`crate::g3_client::G3Handle::disconnect`] was
    /// called. No further events arrive after this one.
    Disconnected,
}
