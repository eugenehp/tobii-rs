//! Glasses X recordings.
//!
//! Glasses X record through a phone app. A recording folder holds:
//!
//! | File | What |
//! |---|---|
//! | `recording*.json` | The descriptor: name, start, duration, the glasses and their calibration, the phone |
//! | `scenevideo.mp4` | The scene camera |
//! | `gaze2d.pb.gz` | `Gaze2D` messages: the gaze point in the video, normalised |
//! | `gaze3d.pb.gz` | `Gaze3D` messages: per-eye origin, direction, pupil, blink; the binocular convergence point |
//! | `accelerometergyro.pb.gz` | `AccelerometerGyro`: m/s² and rad/s |
//! | `magnetometer.pb.gz` | `Magnetometer`: µT |
//!
//! Each `.pb.gz` is gzip over a run of protobuf messages, each preceded by
//! its length as a base-128 varint. Every message starts with
//! `timestamp_us`, on one microsecond clock shared with the descriptor's
//! start time — which is where the video starts.
//!
//! This reader has not been checked against a recording from real glasses;
//! `tests/formats.rs` writes recordings in the format it reads.

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use super::protobuf::{varint, Message};
use crate::types::{EyeData, GazeSample, ImuSample};

pub const GAZE2D_FILE: &str = "gaze2d.pb.gz";
pub const GAZE3D_FILE: &str = "gaze3d.pb.gz";
pub const ACCELEROMETER_GYRO_FILE: &str = "accelerometergyro.pb.gz";
pub const MAGNETOMETER_FILE: &str = "magnetometer.pb.gz";
pub const SCENE_VIDEO_FILE: &str = "scenevideo.mp4";

/// The ceiling on one message: anything longer is corruption.
const MAX_MESSAGE: usize = 64 << 20;

/// A Glasses X recording folder.
#[derive(Debug, Clone)]
pub struct GlassesXRecording {
    pub dir: PathBuf,
    pub descriptor_file: PathBuf,
    /// The descriptor as written.
    pub descriptor: Value,
    pub uuid: Option<String>,
    pub name: Option<String>,
    pub created: Option<String>,
    /// Seconds.
    pub duration: Option<f64>,
    /// Descriptor format version, e.g. `"5.0"`.
    pub version: Option<String>,
    /// Device time (µs) at which the scene video starts.
    pub start_us: i64,
    pub serial: Option<String>,
    pub product_model: Option<String>,
    pub firmware: Option<String>,
}

/// Whether `dir` looks like a Glasses X recording.
pub fn is_recording(dir: &Path) -> bool {
    descriptor_in(dir).is_some() && dir.join(GAZE2D_FILE).is_file()
}

fn descriptor_in(dir: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("recording") && n.ends_with(".json")))
        .collect();
    found.sort();
    found.into_iter().next()
}

impl GlassesXRecording {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let descriptor_file = descriptor_in(&dir).ok_or_else(|| anyhow!("{}: no recording*.json", dir.display()))?;
        let bytes = std::fs::read(&descriptor_file).with_context(|| format!("reading {}", descriptor_file.display()))?;
        let descriptor: Value = serde_json::from_slice(&bytes).with_context(|| format!("{} is not JSON", descriptor_file.display()))?;
        let s = |v: Option<&Value>| v.and_then(Value::as_str).map(str::to_owned);
        let version = s(descriptor.get("version"));
        let glasses = descriptor.get("glasses");
        Ok(Self {
            uuid: s(descriptor.get("uuid")),
            name: s(descriptor.get("name")),
            created: s(descriptor.get("created")),
            duration: descriptor.get("duration").and_then(Value::as_f64),
            start_us: start_time(&descriptor, version.as_deref()),
            serial: s(glasses.and_then(|g| g.get("serialNumber"))),
            product_model: s(glasses.and_then(|g| g.get("productModel"))),
            firmware: s(glasses.and_then(|g| g.get("firmware"))),
            version,
            descriptor,
            descriptor_file,
            dir,
        })
    }

    pub fn scene_video(&self) -> Option<PathBuf> {
        Some(self.dir.join(SCENE_VIDEO_FILE)).filter(|p| p.is_file())
    }

    fn seconds(&self, timestamp_us: i64) -> f64 {
        (timestamp_us - self.start_us) as f64 / 1e6
    }

    /// Gaze, timed in seconds from the start of the scene video. `gaze3d`
    /// is joined to `gaze2d` by timestamp when present.
    pub fn gaze(&self) -> Result<Vec<GazeSample>> {
        let gaze2d = read_messages(&self.dir.join(GAZE2D_FILE))?;
        let mut eyes = std::collections::HashMap::new();
        let gaze3d_path = self.dir.join(GAZE3D_FILE);
        if gaze3d_path.is_file() {
            for m in read_messages(&gaze3d_path)? {
                let g = Message(&m);
                if let Some(ts) = g.i64(1) {
                    eyes.insert(ts, gaze3d(g));
                }
            }
        }
        let mut out = Vec::with_capacity(gaze2d.len());
        for m in gaze2d {
            let g = Message(&m);
            let Some(ts) = g.i64(1) else { continue };
            let point = g.message(2).and_then(point2);
            let mut sample = eyes.remove(&ts).unwrap_or_default();
            sample.timestamp = Some(self.seconds(ts));
            sample.gaze2d = point;
            out.push(sample);
        }
        Ok(out)
    }

    /// Accelerometer and gyroscope together, the magnetometer separately —
    /// as Glasses 3 report them. Gyroscope in °/s like Glasses 3's (the
    /// files hold rad/s).
    pub fn imu(&self) -> Result<Vec<ImuSample>> {
        let mut out = Vec::new();
        let ag = self.dir.join(ACCELEROMETER_GYRO_FILE);
        if ag.is_file() {
            for m in read_messages(&ag)? {
                let m = Message(&m);
                let Some(ts) = m.i64(1) else { continue };
                out.push(ImuSample {
                    timestamp: Some(self.seconds(ts)),
                    accelerometer: m.message(2).and_then(vec3),
                    gyroscope: m.message(3).and_then(vec3).map(|v| v.map(f64::to_degrees)),
                    magnetometer: None,
                });
            }
        }
        let mag = self.dir.join(MAGNETOMETER_FILE);
        if mag.is_file() {
            for m in read_messages(&mag)? {
                let m = Message(&m);
                let Some(ts) = m.i64(1) else { continue };
                out.push(ImuSample { timestamp: Some(self.seconds(ts)), magnetometer: m.message(2).and_then(vec3), ..Default::default() });
            }
        }
        out.sort_by(|a, b| a.timestamp.partial_cmp(&b.timestamp).unwrap_or(std::cmp::Ordering::Equal));
        Ok(out)
    }
}

/// Where the video starts on the device clock: version 3 descriptors give
/// the first collection's start, version 5 a `videoStartTime`.
fn start_time(descriptor: &Value, version: Option<&str>) -> i64 {
    let major = version.and_then(|v| v.split('.').next()?.trim().parse::<u32>().ok()).unwrap_or(0);
    match major {
        3 => descriptor.pointer("/collections/0/started").and_then(Value::as_i64).unwrap_or(0),
        5 => descriptor.get("videoStartTime").and_then(Value::as_i64).unwrap_or(0),
        // A newer version: take whichever is there.
        _ => descriptor
            .get("videoStartTime")
            .and_then(Value::as_i64)
            .or_else(|| descriptor.pointer("/collections/0/started").and_then(Value::as_i64))
            .unwrap_or(0),
    }
}

fn point2(m: Message) -> Option<[f64; 2]> {
    let (x, y) = (f64::from(m.f32(1).unwrap_or(0.0)), f64::from(m.f32(2).unwrap_or(0.0)));
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

fn vec3(m: Message) -> Option<[f64; 3]> {
    let v = [m.f32(1).unwrap_or(0.0), m.f32(2).unwrap_or(0.0), m.f32(3).unwrap_or(0.0)].map(f64::from);
    v.iter().all(|c| c.is_finite()).then_some(v)
}

/// The `Gaze3D` message: eyes 2 and 3, the convergence point 11. An eye is
/// `Eye`: origin 1–2, direction 3–4, pupil 5–6, blink 9–10 (each a validity
/// flag, then the value).
fn gaze3d(g: Message) -> GazeSample {
    let eye = |m: Option<Message>| {
        let Some(e) = m else { return EyeData::default() };
        EyeData {
            gaze_origin: e.bool(1).then(|| e.message(2).and_then(vec3)).flatten(),
            gaze_direction: e.bool(3).then(|| e.message(4).and_then(vec3)).flatten(),
            pupil_diameter: e.bool(5).then(|| e.f32(6).map(f64::from)).flatten(),
            // 7 and 8 are the position guide; 9 says whether 10 is meaningful.
            blink: e.bool(9).then(|| e.bool(10)),
        }
    };
    GazeSample { left: eye(g.message(2)), right: eye(g.message(3)), gaze3d: g.bool(10).then(|| g.message(11).and_then(vec3)).flatten(), ..Default::default() }
}

/// The messages of one `.pb.gz` file.
pub fn read_messages(path: &Path) -> Result<Vec<Vec<u8>>> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut bytes = Vec::new();
    flate2::read::MultiGzDecoder::new(std::io::BufReader::new(file)).read_to_end(&mut bytes).with_context(|| format!("decompressing {}", path.display()))?;
    split_messages(&bytes).with_context(|| path.display().to_string())
}

/// Length-delimited messages: a truncated last
/// message ends the stream (a recording cut off by a flat battery), a
/// length past 64 MB is corruption.
pub fn split_messages(bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let len = match varint(bytes, &mut at) {
            Ok(n) => n as usize,
            Err(_) => break,
        };
        if len > MAX_MESSAGE {
            bail!("message length {len} at byte {at}: corrupt");
        }
        let Some(m) = bytes.get(at..at + len) else {
            log::debug!("stream ends inside a message; {} kept", out.len());
            break;
        };
        out.push(m.to_vec());
        at += len;
    }
    Ok(out)
}
