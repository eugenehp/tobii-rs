//! Lab Streaming Layer: gaze, IMU and events as LSL streams, for recording
//! alongside EEG and other sensors in `LabRecorder` or anything else that
//! reads LSL.
//!
//! Built on [rlsl](https://github.com/eugenehp/rlsl), LSL in pure Rust and
//! wire-compatible with liblsl — nothing native to install.
//!
//! Three outlets, named after the unit:
//!
//! | Stream | Type | Channels |
//! |---|---|---|
//! | `<name> Gaze` | `Gaze` | gaze point x, y (normalised video); gaze point 3D x, y, z (mm); left and right gaze direction x, y, z; left and right pupil diameter (mm); valid (1/0) — 14, `NaN` where untracked |
//! | `<name> IMU` | `IMU` | accelerometer x, y, z (m/s²); gyroscope x, y, z (°/s); magnetometer x, y, z (µT) — `NaN` where a sample has none |
//! | `<name> Events` | `Markers` | the event's tag, then its value as JSON; sync-port changes as `sync-in` / `sync-out` and the level |
//!
//! Timestamps are the glasses' own, moved onto LSL's clock by the offset
//! between the two at the first sample — so samples keep the device's
//! spacing, and LSL's clock synchronisation lines them up with other
//! streams.

use std::sync::Mutex;

use anyhow::Result;
use rlsl::prelude::{local_clock, ChannelFormat, StreamInfo, StreamOutlet};

use crate::types::{G3Event, GazeSample, ImuSample, SyncPortSample, UserEvent};

const GAZE_CHANNELS: [(&str, &str); 14] = [
    ("gaze2d_x", "normalized"),
    ("gaze2d_y", "normalized"),
    ("gaze3d_x", "mm"),
    ("gaze3d_y", "mm"),
    ("gaze3d_z", "mm"),
    ("left_direction_x", "unit"),
    ("left_direction_y", "unit"),
    ("left_direction_z", "unit"),
    ("right_direction_x", "unit"),
    ("right_direction_y", "unit"),
    ("right_direction_z", "unit"),
    ("left_pupil_diameter", "mm"),
    ("right_pupil_diameter", "mm"),
    ("valid", "boolean"),
];

const IMU_CHANNELS: [(&str, &str); 9] = [
    ("accelerometer_x", "m/s^2"),
    ("accelerometer_y", "m/s^2"),
    ("accelerometer_z", "m/s^2"),
    ("gyroscope_x", "deg/s"),
    ("gyroscope_y", "deg/s"),
    ("gyroscope_z", "deg/s"),
    ("magnetometer_x", "uT"),
    ("magnetometer_y", "uT"),
    ("magnetometer_z", "uT"),
];

/// LSL's "irregular" sampling rate, for event streams.
const IRREGULAR: f64 = 0.0;

/// The three outlets. Push events into it with [`LslOutlets::push_event_of`].
pub struct LslOutlets {
    gaze: StreamOutlet,
    imu: StreamOutlet,
    events: StreamOutlet,
    /// LSL clock − device clock, fixed at the first timestamped sample.
    offset: Mutex<Option<f64>>,
}

fn outlet(name: &str, kind: &str, suffix: &str, source_id: &str, channels: &[(&str, &str)], rate: f64, format: ChannelFormat) -> StreamOutlet {
    let info = StreamInfo::new(&format!("{name} {suffix}"), kind, channels.len() as u32, rate, format, &format!("{source_id}-{suffix}"));
    let desc = info.desc();
    let acq = desc.append_child("acquisition");
    acq.append_child_value("manufacturer", "Tobii");
    acq.append_child_value("software", concat!("tobii ", env!("CARGO_PKG_VERSION")));
    let chs = desc.append_child("channels");
    for (label, unit) in channels {
        let ch = chs.append_child("channel");
        ch.append_child_value("label", label);
        ch.append_child_value("unit", unit);
        ch.append_child_value("type", kind);
    }
    StreamOutlet::new(&info, 0, 360)
}

impl LslOutlets {
    /// Create the outlets, named `"{name} Gaze"` and so on, with
    /// `source_id` (the unit's serial is a good one: recorders use it to
    /// recognise a stream that comes back after a dropout).
    pub fn new(name: &str, source_id: &str, gaze_rate: f64) -> Result<Self> {
        Ok(Self {
            gaze: outlet(name, "Gaze", "Gaze", source_id, &GAZE_CHANNELS, gaze_rate, ChannelFormat::Double64),
            imu: outlet(name, "IMU", "IMU", source_id, &IMU_CHANNELS, 100.0, ChannelFormat::Double64),
            events: outlet(name, "Markers", "Events", source_id, &[("tag", "text"), ("value", "json")], IRREGULAR, ChannelFormat::String),
            offset: Mutex::new(None),
        })
    }

    /// LSL's clock now, seconds.
    pub fn local_clock(&self) -> f64 {
        local_clock()
    }

    /// Whether anything is receiving the gaze stream.
    pub fn have_consumers(&self) -> bool {
        self.gaze.have_consumers()
    }

    fn stamp(&self, device: Option<f64>) -> f64 {
        let now = local_clock();
        let Some(t) = device else { return now };
        let mut off = self.offset.lock().unwrap();
        t + *off.get_or_insert(now - t)
    }

    pub fn push_gaze(&self, g: &GazeSample) {
        let n = f64::NAN;
        let v3 = |v: Option<[f64; 3]>| v.unwrap_or([n; 3]);
        let mut values = Vec::with_capacity(14);
        values.extend(g.gaze2d.unwrap_or([n; 2]));
        values.extend(v3(g.gaze3d));
        values.extend(v3(g.left.gaze_direction));
        values.extend(v3(g.right.gaze_direction));
        values.push(g.left.pupil_diameter.unwrap_or(n));
        values.push(g.right.pupil_diameter.unwrap_or(n));
        values.push(if g.is_valid() { 1.0 } else { 0.0 });
        self.gaze.push_sample_d(&values, self.stamp(g.timestamp), true);
    }

    pub fn push_imu(&self, s: &ImuSample) {
        let n = [f64::NAN; 3];
        let mut values = Vec::with_capacity(9);
        values.extend(s.accelerometer.unwrap_or(n));
        values.extend(s.gyroscope.unwrap_or(n));
        values.extend(s.magnetometer.unwrap_or(n));
        self.imu.push_sample_d(&values, self.stamp(s.timestamp), true);
    }

    pub fn push_event(&self, e: &UserEvent) {
        self.events.push_sample_str(&[e.tag.clone(), e.object.to_string()], self.stamp(e.timestamp), true);
    }

    /// A sync-port change, on the marker stream: tag `sync-in` or
    /// `sync-out`, the level as the value.
    pub fn push_sync_port(&self, s: &SyncPortSample) {
        self.events.push_sample_str(&[format!("sync-{}", s.direction), s.value.to_string()], self.stamp(s.timestamp), true);
    }

    /// Push whatever `event` carries: gaze, IMU, a user event, a sync-port
    /// change. Others are ignored.
    pub fn push_event_of(&self, event: &G3Event) {
        match event {
            G3Event::Gaze(g) => self.push_gaze(g),
            G3Event::Imu(s) => self.push_imu(s),
            G3Event::Event(e) => self.push_event(e),
            G3Event::SyncPort(s) => self.push_sync_port(s),
            _ => {}
        }
    }
}
