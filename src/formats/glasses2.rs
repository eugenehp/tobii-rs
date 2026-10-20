//! Glasses 2 recordings: the SD card layout and the TSLV data format.
//!
//! A Glasses 2 card holds `projects/<project>/recordings/<recording>/`, and
//! each recording is cut into segments — a new one at every pause:
//!
//! ```text
//! <recording>/recording.json  participant.json  sysinfo.json
//! <recording>/segments/1/segment.json
//!                       et.tslv.gz      eye tracker: gaze, pupils, video sync, events
//!                       mems.tslv.gz    gyroscope and accelerometer
//!                       fullstream.mp4  scene camera
//! ```
//!
//! TSLV is "type, status, length, value": a gzipped run of records, each an
//! 8-byte little-endian header — `i16` type, `i16` status (0 is valid),
//! `i32` payload length — then the payload, padded to 4 bytes. A record
//! with type 5 ends the stream. Records come in frames, each opened by a
//! frame id or a system timestamp (microseconds on the unit's clock).
//!
//! This reader has not been checked against a card from real glasses;
//! `tests/formats.rs` writes cards in the format it reads.

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::types::{EyeData, GazeSample, ImuSample, SyncPortSample, UserEvent};

pub const EYE_TRACKER_FILE: &str = "et.tslv.gz";
pub const MEMS_FILE: &str = "mems.tslv.gz";
pub const VIDEO_FILE: &str = "fullstream.mp4";

/// Which eye a per-eye record is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eye {
    Left,
    Right,
}

/// One TSLV record's payload.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    /// Type 21332: `"TSLV1"`.
    FormatId(String),
    /// 2
    StreamType(String),
    /// 3, Hz.
    Frequency(i32),
    /// 4
    VideoInfo { video: u8, width: i16, height: i16, fps: i16, name: String },
    /// 5: the end of the stream, and why.
    End(String),
    /// 10: opens a frame.
    FrameId { frame: i64, session: i32 },
    /// 50: µs on the unit's clock; opens a frame.
    SystemTimestamp(i64),
    /// 51
    WallClock { unix_us: i64, text: String },
    /// 53
    VideoClock { video: u8, time_us: i64 },
    /// 54: where in the video file this frame falls, µs.
    VideoFile { video: u8, time_us: i64 },
    /// 57
    GazeFrameCounter(i64),
    /// 100
    TrackerState,
    /// 103, mm.
    PupilCenter(Eye, [f32; 3]),
    /// 104, unit vector.
    GazeDirection(Eye, [f32; 3]),
    /// 105, mm.
    PupilDiameter(Eye, f32),
    /// 110, mm.
    GazePoint3D([f32; 3]),
    /// 112, normalised to the scene video.
    GazePoint2D([f32; 2]),
    /// 200, °/s.
    Gyro([f32; 3]),
    /// 201, m/s².
    Accelerometer([f32; 3]),
    /// 250: an event posted to `/api/events` during the recording.
    LoggedEvent { external_time: i64, category: String, tag: String },
    /// 251: the sync port. Direction 0 is in, 1 out.
    SyncSignal { signal: u8, direction: u8 },
    /// Any other type (cameras, illuminators, glints, markers…).
    Other(i16),
}

/// A record: its status (0 is valid) and payload.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub status: i16,
    pub item: Item,
}

struct Payload<'a>(&'a [u8], usize);

impl Payload<'_> {
    fn bytes(&mut self, n: usize) -> Result<&[u8]> {
        let s = self.0.get(self.1..self.1 + n).ok_or_else(|| anyhow!("TSLV payload too short"))?;
        self.1 += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.bytes(2)?.try_into()?))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes(4)?.try_into()?))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.bytes(8)?.try_into()?))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into()?))
    }
    fn v3(&mut self) -> Result<[f32; 3]> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }
    fn eye(&mut self) -> Result<Eye> {
        let e = if self.u8()? == 0 { Eye::Left } else { Eye::Right };
        self.bytes(3)?;
        Ok(e)
    }
    fn rest(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.0[self.1.min(self.0.len())..]).trim_matches(['\0', ' ']).to_owned();
        self.1 = self.0.len();
        s
    }
    /// A NUL-terminated string, or the rest.
    fn cstr(&mut self) -> String {
        let rest = &self.0[self.1.min(self.0.len())..];
        let n = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        let s = String::from_utf8_lossy(&rest[..n]).into_owned();
        self.1 = (self.1 + n + 1).min(self.0.len());
        s
    }
}

fn parse_item(kind: i16, data: &[u8]) -> Result<Item> {
    let mut p = Payload(data, 0);
    Ok(match kind {
        21332 => Item::FormatId(p.rest()),
        2 => Item::StreamType(p.rest()),
        3 => Item::Frequency(p.i32()?),
        4 => {
            let video = p.u8()?;
            p.u8()?;
            let (width, height, fps) = (p.i16()?, p.i16()?, p.i16()?);
            Item::VideoInfo { video, width, height, fps, name: p.rest() }
        }
        5 => Item::End(p.rest()),
        10 => Item::FrameId { frame: p.i64()?, session: p.i32()? },
        50 => Item::SystemTimestamp(p.i64()?),
        51 => Item::WallClock { unix_us: p.i64()?, text: p.rest() },
        53 | 54 => {
            let video = p.u8()?;
            p.bytes(3)?;
            let time_us = p.i64()?;
            if kind == 53 {
                Item::VideoClock { video, time_us }
            } else {
                Item::VideoFile { video, time_us }
            }
        }
        57 => Item::GazeFrameCounter(p.i64()?),
        100 => Item::TrackerState,
        103 => Item::PupilCenter(p.eye()?, p.v3()?),
        104 => Item::GazeDirection(p.eye()?, p.v3()?),
        105 => {
            let eye = p.eye()?;
            Item::PupilDiameter(eye, p.f32()?)
        }
        110 => Item::GazePoint3D(p.v3()?),
        112 => Item::GazePoint2D([p.f32()?, p.f32()?]),
        200 => Item::Gyro(p.v3()?),
        201 => Item::Accelerometer(p.v3()?),
        250 => Item::LoggedEvent { external_time: p.i64()?, category: p.cstr(), tag: p.cstr() },
        251 => Item::SyncSignal { signal: p.u8()?, direction: p.u8()? },
        other => Item::Other(other),
    })
}

/// Read TSLV records from decompressed bytes. A record cut off at the end
/// (a card pulled mid-write) ends the read rather than failing it.
pub fn parse_tslv(bytes: &[u8]) -> Result<Vec<Record>> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let kind = i16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let status = i16::from_le_bytes([bytes[at + 2], bytes[at + 3]]);
        let len = i32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
        if len < 0 {
            bail!("TSLV record at byte {at}: negative length");
        }
        let len = len as usize;
        let start = at + 8;
        let Some(data) = bytes.get(start..start + len) else {
            log::debug!("TSLV ends inside a record at byte {at}");
            break;
        };
        let item = parse_item(kind, data).with_context(|| format!("TSLV record type {kind} at byte {at}"))?;
        let end = matches!(item, Item::End(_));
        out.push(Record { status, item });
        at = start + len + (4 - len % 4) % 4;
        if end {
            break;
        }
    }
    Ok(out)
}

/// Read a `.tslv.gz` (or plain `.tslv`) file.
pub fn read_tslv(path: &Path) -> Result<Vec<Record>> {
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let bytes = if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        flate2::read::MultiGzDecoder::new(&raw[..]).read_to_end(&mut out).with_context(|| format!("decompressing {}", path.display()))?;
        out
    } else {
        raw
    };
    parse_tslv(&bytes).with_context(|| path.display().to_string())
}

/// Records grouped into frames, each with its system timestamp: a frame id starts a new frame, and so does a
/// second timestamp.
pub fn frames(records: &[Record]) -> Vec<(Option<i64>, Vec<&Record>)> {
    let mut out = Vec::new();
    let mut ts: Option<i64> = None;
    let mut items: Vec<&Record> = Vec::new();
    for r in records {
        match r.item {
            Item::FrameId { .. } => {
                if !items.is_empty() || ts.is_some() {
                    out.push((ts.take(), std::mem::take(&mut items)));
                }
            }
            Item::SystemTimestamp(t) => {
                if ts.is_some() {
                    out.push((ts.take(), std::mem::take(&mut items)));
                }
                ts = Some(t);
            }
            _ => items.push(r),
        }
    }
    if !items.is_empty() || ts.is_some() {
        out.push((ts, items));
    }
    out
}

/// One segment: a stretch of recording between pauses, with its own video.
#[derive(Debug, Clone)]
pub struct Segment {
    pub dir: PathBuf,
    /// `segment.json`, when there is one.
    pub info: Value,
}

impl Segment {
    pub fn video(&self) -> Option<PathBuf> {
        Some(self.dir.join(VIDEO_FILE)).filter(|p| p.is_file())
    }

    fn eye_tracker(&self) -> Result<Vec<Record>> {
        read_tslv(&self.dir.join(EYE_TRACKER_FILE))
    }

    /// The device time (µs) at which the video starts: from the first
    /// video-file timestamp,
    /// or the first frame when there is none.
    fn video_start(frames: &[(Option<i64>, Vec<&Record>)]) -> Option<i64> {
        for (ts, items) in frames {
            let Some(ts) = ts else { continue };
            for r in items {
                if let Item::VideoFile { time_us, .. } = r.item {
                    return Some(ts - time_us);
                }
            }
        }
        frames.iter().find_map(|(ts, _)| *ts)
    }

    /// When this segment's video starts, in unix seconds: from the first
    /// wall-clock record, which pins a unix time to the unit's clock.
    pub fn wall_clock_start(&self) -> Result<Option<f64>> {
        let records = self.eye_tracker()?;
        let frames = frames(&records);
        let start = Self::video_start(&frames).unwrap_or(0);
        for (ts, items) in &frames {
            let Some(ts) = ts else { continue };
            for r in items {
                if let Item::WallClock { unix_us, .. } = r.item {
                    return Ok(Some((unix_us - (ts - start)) as f64 / 1e6));
                }
            }
        }
        Ok(None)
    }

    /// Gaze, in seconds from the start of this segment's video.
    ///
    /// A sample collects the records of consecutive frames stamped within
    /// 0.5 ms of each other, or sharing a gaze frame counter. Records with a non-zero
    /// status are left out.
    pub fn gaze(&self) -> Result<Vec<GazeSample>> {
        let records = self.eye_tracker()?;
        let frames = frames(&records);
        let start = Self::video_start(&frames).unwrap_or(0);
        let mut out = Vec::new();
        let mut cur: Option<(i64, GazeSample, i64, bool)> = None; // (ts, sample, frame counter, has data)
        for (ts, items) in &frames {
            let Some(ts) = *ts else { continue };
            let gaze_items: Vec<&&Record> = items
                .iter()
                .filter(|r| {
                    matches!(
                        r.item,
                        Item::GazePoint2D(_)
                            | Item::GazePoint3D(_)
                            | Item::PupilCenter(..)
                            | Item::PupilDiameter(..)
                            | Item::GazeDirection(..)
                            | Item::GazeFrameCounter(_)
                    )
                })
                .collect();
            if gaze_items.is_empty() {
                continue;
            }
            let counter = gaze_items.iter().find_map(|r| match r.item {
                Item::GazeFrameCounter(c) => Some(c),
                _ => None,
            });
            let new_package = match &cur {
                None => true,
                Some((cts, sample, ccounter, has)) => {
                    *cts != ts && {
                        let near = (cts - ts).abs() < 500;
                        let same_counter = counter.is_some_and(|c| c == *ccounter);
                        !has || complete(sample) || !(near || same_counter)
                    }
                }
            };
            if new_package {
                if let Some((_, s, _, true)) = cur.take() {
                    out.push(s);
                }
                cur = Some((ts, GazeSample { timestamp: Some((ts - start) as f64 / 1e6), ..Default::default() }, -1, false));
            }
            let (_, sample, ccounter, has) = cur.as_mut().unwrap();
            for r in gaze_items {
                let valid = r.status == 0;
                let f = |v: [f32; 3]| v.map(f64::from);
                match r.item {
                    Item::GazePoint2D([x, y]) => {
                        *has = true;
                        sample.gaze2d = valid.then_some([f64::from(x), f64::from(y)]);
                    }
                    Item::GazePoint3D(p) => {
                        *has = true;
                        sample.gaze3d = valid.then(|| f(p));
                    }
                    Item::PupilCenter(e, p) => {
                        *has = true;
                        eye(sample, e).gaze_origin = valid.then(|| f(p));
                    }
                    Item::GazeDirection(e, d) => {
                        *has = true;
                        eye(sample, e).gaze_direction = valid.then(|| f(d));
                    }
                    Item::PupilDiameter(e, d) => {
                        *has = true;
                        eye(sample, e).pupil_diameter = valid.then_some(f64::from(d));
                    }
                    Item::GazeFrameCounter(c) => *ccounter = c,
                    _ => {}
                }
            }
        }
        if let Some((_, s, _, true)) = cur {
            out.push(s);
        }
        Ok(out)
    }

    /// Gyroscope and accelerometer, one sample per frame, on the video's
    /// clock (the eye tracker file's video sync applies: both files are
    /// stamped by the same unit clock).
    pub fn imu(&self) -> Result<Vec<ImuSample>> {
        let path = self.dir.join(MEMS_FILE);
        if !path.is_file() {
            return Ok(vec![]);
        }
        let et = self.eye_tracker()?;
        let start = Self::video_start(&frames(&et)).unwrap_or(0);
        let mems = read_tslv(&path)?;
        let mut out = Vec::new();
        for (ts, items) in frames(&mems) {
            let Some(ts) = ts else { continue };
            let mut s = ImuSample { timestamp: Some((ts - start) as f64 / 1e6), ..Default::default() };
            for r in items.iter().filter(|r| r.status == 0) {
                match r.item {
                    Item::Gyro(v) => s.gyroscope = Some(v.map(f64::from)),
                    Item::Accelerometer(v) => s.accelerometer = Some(v.map(f64::from)),
                    _ => {}
                }
            }
            if s.gyroscope.is_some() || s.accelerometer.is_some() {
                out.push(s);
            }
        }
        Ok(out)
    }

    /// Logged events (the API's `/api/events`) and sync-port changes, on
    /// the video's clock. An event's `object` is `{"type": …}`, the type it
    /// was posted with.
    pub fn events(&self) -> Result<(Vec<UserEvent>, Vec<SyncPortSample>)> {
        let records = self.eye_tracker()?;
        let frames = frames(&records);
        let start = Self::video_start(&frames).unwrap_or(0);
        let (mut events, mut sync) = (vec![], vec![]);
        for (ts, items) in &frames {
            let Some(ts) = *ts else { continue };
            let t = Some((ts - start) as f64 / 1e6);
            for r in items {
                match &r.item {
                    Item::LoggedEvent { category, tag, .. } => events.push(UserEvent { timestamp: t, tag: tag.clone(), object: json!({ "type": category }) }),
                    Item::SyncSignal { signal, direction } => {
                        sync.push(SyncPortSample {
                            timestamp: t,
                            direction: if *direction == 0 { "in" } else { "out" }.into(),
                            value: i64::from(*signal != 0),
                        });
                    }
                    _ => {}
                }
            }
        }
        Ok((events, sync))
    }
}

fn complete(s: &GazeSample) -> bool {
    s.gaze2d.is_some()
        && s.gaze3d.is_some()
        && [&s.left, &s.right].iter().all(|e| e.gaze_origin.is_some() && e.gaze_direction.is_some() && e.pupil_diameter.is_some())
}

fn eye(s: &mut GazeSample, e: Eye) -> &mut EyeData {
    match e {
        Eye::Left => &mut s.left,
        Eye::Right => &mut s.right,
    }
}

/// A Glasses 2 recording folder.
#[derive(Debug, Clone)]
pub struct Glasses2Recording {
    pub dir: PathBuf,
    /// `recording.json`, `participant.json`, `sysinfo.json` — `Null` when absent.
    pub recording: Value,
    pub participant: Value,
    pub sysinfo: Value,
    pub segments: Vec<Segment>,
}

/// Whether `dir` is a Glasses 2 recording (with `segments/`) or one segment
/// of one.
pub fn is_recording(dir: &Path) -> bool {
    dir.join("segments").is_dir() && dir.join("recording.json").is_file() || dir.join(EYE_TRACKER_FILE).is_file()
}

fn json_file(path: &Path) -> Value {
    std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null)
}

impl Glasses2Recording {
    /// Open a recording folder — or a single segment folder, as one
    /// recording of one segment.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        if dir.join(EYE_TRACKER_FILE).is_file() && !dir.join("segments").is_dir() {
            let parent = dir.parent().and_then(Path::parent).map(Path::to_path_buf);
            let meta = |name: &str| parent.as_ref().map(|p| json_file(&p.join(name))).unwrap_or(Value::Null);
            return Ok(Self {
                recording: meta("recording.json"),
                participant: meta("participant.json"),
                sysinfo: meta("sysinfo.json"),
                segments: vec![Segment { info: json_file(&dir.join("segment.json")), dir: dir.clone() }],
                dir,
            });
        }
        let seg_root = dir.join("segments");
        let mut names: Vec<PathBuf> = std::fs::read_dir(&seg_root)
            .with_context(|| format!("{}: not a Glasses 2 recording (no segments/)", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join(EYE_TRACKER_FILE).is_file())
            .collect();
        // Natural order: 2 before 10.
        names.sort_by_key(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            (n.parse::<u64>().unwrap_or(u64::MAX), n.to_owned())
        });
        if names.is_empty() {
            bail!("{}: no segments with {EYE_TRACKER_FILE}", dir.display());
        }
        Ok(Self {
            recording: json_file(&dir.join("recording.json")),
            participant: json_file(&dir.join("participant.json")),
            sysinfo: json_file(&dir.join("sysinfo.json")),
            segments: names.into_iter().map(|d| Segment { info: json_file(&d.join("segment.json")), dir: d }).collect(),
            dir,
        })
    }

    pub fn id(&self) -> Option<String> {
        self.recording.get("rec_id").and_then(Value::as_str).map(str::to_owned)
    }

    /// The recording's name, from `rec_info`.
    pub fn name(&self) -> Option<String> {
        let info = self.recording.get("rec_info")?;
        ["Name", "name"].iter().find_map(|k| info.get(*k).and_then(Value::as_str)).map(str::to_owned)
    }

    pub fn created(&self) -> Option<String> {
        self.recording.get("rec_created").and_then(Value::as_str).map(str::to_owned)
    }

    /// Seconds, from `rec_length`.
    pub fn duration(&self) -> Option<f64> {
        self.recording.get("rec_length").and_then(Value::as_f64)
    }
}

/// Every recording on a Glasses 2 card (or a copy of one):
/// `projects/*/recordings/*`.
pub fn find_recordings(card: impl AsRef<Path>) -> Result<Vec<Glasses2Recording>> {
    let projects = card.as_ref().join("projects");
    let mut out = Vec::new();
    for project in std::fs::read_dir(&projects).with_context(|| format!("reading {}", projects.display()))? {
        let recordings = project?.path().join("recordings");
        let Ok(entries) = std::fs::read_dir(&recordings) else { continue };
        for r in entries.filter_map(std::result::Result::ok) {
            if let Ok(rec) = Glasses2Recording::open(r.path()) {
                out.push(rec);
            }
        }
    }
    out.sort_by_key(Glasses2Recording::created);
    Ok(out)
}
