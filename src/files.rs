//! The files of a recording, and reading them.
//!
//! A recording on the SD card is a folder:
//!
//! | File | Format | Read with |
//! |---|---|---|
//! | `recording.g3` | JSON — the index: name, times, and which file is which | [`RecordingIndex`] |
//! | `gazedata.gz` | gzipped JSON lines, one gaze sample each | [`parse_gaze_data`] |
//! | `imudata.gz` | gzipped JSON lines, IMU samples | [`parse_imu_data`] |
//! | `eventdata.gz` | gzipped JSON lines, user events and sync-port changes | [`parse_event_data`] |
//! | `scenevideo.mp4` | H.264 MP4 from the scene camera | [`crate::mp4::Mp4Info`] |
//! | `meta/<key>` | one metadata entry, base64 (participant data is base64 JSON) | [`Meta`] |
//!
//! The file *names* are not fixed by this crate: the index says which file is
//! the video and which the gaze, and everything here goes through it. The
//! names above are what current firmware writes.
//!
//! Each data line is `{"type": …, "timestamp": <seconds from recording start>,
//! "data": {…}}`, with `data` in the same shape as the live signals —
//! so the decoders are [`crate::parse`]'s, and a recorded gaze sample is the
//! same [`GazeSample`] a live one is.
//!
//! [`LocalRecording`] reads a recording folder already on disk — one
//! downloaded with [`crate::g3_client::G3Handle::download_recording`], or
//! copied off the SD card by hand.

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use base64::Engine as _;
use serde_json::Value;

use crate::mp4::Mp4Info;
use crate::parse::{parse_event, parse_gaze, parse_imu, parse_sync_port};
use crate::types::{GazeSample, ImuSample, SyncPortSample, UserEvent};

/// Name of the index file every recording folder has.
pub const INDEX_FILE: &str = "recording.g3";

/// The metadata folder, when the index does not name one.
pub const DEFAULT_META_FOLDER: &str = "meta";

/// Metadata key participant data is stored under.
pub const PARTICIPANT_KEY: &str = "participant";

// ── recording.g3 ──────────────────────────────────────────────────────────────

/// A recording's index, `recording.g3`.
///
/// The commonly used fields are typed; [`RecordingIndex::raw`] keeps all of
/// it, for anything the firmware adds.
#[derive(Debug, Clone)]
pub struct RecordingIndex {
    /// The recording's UUID.
    pub uuid: Option<String>,
    /// The name it was given, or the folder name the unit generated.
    pub name: Option<String>,
    /// When it started, as RFC 3339.
    pub created: Option<String>,
    /// Length in seconds.
    pub duration: Option<f64>,
    /// The scene video.
    pub scene_video: Option<String>,
    /// Whether the gaze point is burned into the scene video ("Video only"
    /// mode). Such a recording has no separate gaze to analyse against a
    /// clean video.
    pub gaze_overlay: bool,
    /// Snapshot images of the scene, with the time each was taken.
    pub snapshots: Vec<Snapshot>,
    /// The gaze data file, and its sample counts.
    pub gaze_file: Option<String>,
    pub gaze_samples: Option<u64>,
    pub gaze_valid_samples: Option<u64>,
    /// The IMU data file.
    pub imu_file: Option<String>,
    /// The event data file (user events and sync-port changes).
    pub events_file: Option<String>,
    /// Where metadata entries are kept, relative to the recording folder.
    pub meta_folder: String,
    /// The whole index, as parsed.
    pub raw: Value,
}

/// A still from the scene camera.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    pub file: String,
    /// Seconds from the start of the recording.
    pub time: Option<f64>,
}

impl RecordingIndex {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let raw: Value = serde_json::from_slice(bytes).context("recording.g3 is not JSON")?;
        if !raw.is_object() {
            return Err(anyhow!("recording.g3 is not a JSON object"));
        }
        let s = |v: &Value| v.as_str().map(str::to_owned);
        let file = |section: &str| raw.get(section).and_then(|o| o.get("file")).and_then(s);
        let scene = raw.get("scenecamera");

        Ok(Self {
            uuid: raw.get("uuid").and_then(s),
            name: raw.get("name").and_then(s),
            created: raw.get("created").and_then(s),
            duration: raw.get("duration").and_then(Value::as_f64),
            scene_video: file("scenecamera"),
            gaze_overlay: scene.and_then(|c| c.get("gaze-overlay")).map(|v| v.as_bool().unwrap_or(v.as_i64() == Some(1))).unwrap_or(false),
            snapshots: scene
                .and_then(|c| c.get("snapshots"))
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter().filter_map(|e| Some(Snapshot { file: e.get("file").and_then(s)?, time: e.get("time").and_then(Value::as_f64) })).collect()
                })
                .unwrap_or_default(),
            gaze_file: file("gaze"),
            gaze_samples: raw.get("gaze").and_then(|g| g.get("samples")).and_then(Value::as_u64),
            gaze_valid_samples: raw.get("gaze").and_then(|g| g.get("valid-samples")).and_then(Value::as_u64),
            imu_file: file("imu"),
            events_file: file("events"),
            meta_folder: raw.get("meta-folder").and_then(s).unwrap_or_else(|| DEFAULT_META_FOLDER.to_owned()),
            raw,
        })
    }

    /// Every file the index names, wherever it names one — every `"file"`
    /// value in the document. Without the
    /// index itself and without metadata entries, which it does not list.
    pub fn files(&self) -> Vec<String> {
        fn collect(v: &Value, out: &mut Vec<String>) {
            match v {
                Value::Object(map) => {
                    for (k, v) in map {
                        match (k.as_str(), v) {
                            ("file", Value::String(f)) => out.push(f.clone()),
                            _ => collect(v, out),
                        }
                    }
                }
                Value::Array(items) => items.iter().for_each(|i| collect(i, out)),
                _ => {}
            }
        }
        let mut out = vec![];
        collect(&self.raw, &mut out);
        out.dedup();
        out
    }

    /// The share of gaze samples that had a gaze point
    pub fn gaze_coverage(&self) -> Option<f64> {
        match (self.gaze_samples, self.gaze_valid_samples) {
            (Some(0), _) => Some(0.0),
            (Some(n), Some(v)) => Some(v as f64 / n as f64),
            _ => None,
        }
    }
}

// ── Data files ────────────────────────────────────────────────────────────────

/// Undo gzip if the bytes are gzipped; return them as they are if not.
///
/// The unit stores data files gzipped, but serves them decompressed when
/// asked to (`?use-content-encoding=true`), and a file copied off the card
/// may have been unpacked by hand — so the magic number decides, not the
/// name.
pub fn decompress(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::with_capacity(bytes.len() * 6);
        flate2::read::MultiGzDecoder::new(bytes).read_to_end(&mut out).context("corrupt gzip data")?;
        Ok(out)
    } else {
        Ok(bytes.to_vec())
    }
}

/// One line of a data file.
#[derive(Debug, Clone, PartialEq)]
pub enum DataRecord {
    Gaze(GazeSample),
    Imu(ImuSample),
    Event(UserEvent),
    SyncPort(SyncPortSample),
    /// A line of a type this crate does not decode, kept as it was.
    Other {
        kind: String,
        line: Value,
    },
}

/// Decode one data line.
pub fn parse_data_line(line: &str) -> Result<DataRecord> {
    let value: Value = serde_json::from_str(line).context("data line is not JSON")?;
    let kind = value.get("type").and_then(Value::as_str).unwrap_or("").to_owned();
    let record = match kind.as_str() {
        "gaze" => parse_gaze(&value).map(DataRecord::Gaze),
        "imu" => parse_imu(&value).map(DataRecord::Imu),
        "event" => parse_event(&value).map(DataRecord::Event),
        "syncport" | "sync-port" => parse_sync_port(&value).map(DataRecord::SyncPort),
        _ => None,
    };
    Ok(record.unwrap_or(DataRecord::Other { kind, line: value }))
}

/// Decode a whole data file — gzipped or not — line by line.
///
/// A line that does not parse fails the whole file, with its line number:
/// a recording with a corrupt line is worth knowing about, not silently
/// shortening.
pub fn parse_data(bytes: &[u8]) -> Result<Vec<DataRecord>> {
    let text = decompress(bytes)?;
    let text = std::str::from_utf8(&text).context("data file is not UTF-8")?;
    text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()).map(|(i, l)| parse_data_line(l).with_context(|| format!("line {}", i + 1))).collect()
}

/// The gaze samples of a `gazedata` file, timestamped from recording start.
pub fn parse_gaze_data(bytes: &[u8]) -> Result<Vec<GazeSample>> {
    Ok(parse_data(bytes)?
        .into_iter()
        .filter_map(|r| match r {
            DataRecord::Gaze(g) => Some(g),
            _ => None,
        })
        .collect())
}

/// The samples of an `imudata` file.
pub fn parse_imu_data(bytes: &[u8]) -> Result<Vec<ImuSample>> {
    Ok(parse_data(bytes)?
        .into_iter()
        .filter_map(|r| match r {
            DataRecord::Imu(s) => Some(s),
            _ => None,
        })
        .collect())
}

/// The user events and sync-port changes of an `eventdata` file.
pub fn parse_event_data(bytes: &[u8]) -> Result<(Vec<UserEvent>, Vec<SyncPortSample>)> {
    let mut events = vec![];
    let mut sync = vec![];
    for r in parse_data(bytes)? {
        match r {
            DataRecord::Event(e) => events.push(e),
            DataRecord::SyncPort(s) => sync.push(s),
            _ => {}
        }
    }
    Ok((events, sync))
}

// ── Metadata ──────────────────────────────────────────────────────────────────

/// A metadata entry, decoded.
///
/// The unit stores each entry as base64 of whatever bytes were inserted. The
/// usual content is base64 of JSON, so that is tried first; anything else
/// is kept as text or bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Meta {
    Json(Value),
    Text(String),
    Bytes(Vec<u8>),
}

impl Meta {
    /// Decode the base64 form the API and the `meta/` files hold.
    pub fn decode(base64_text: &str) -> Result<Self> {
        let bytes = base64::engine::general_purpose::STANDARD.decode(base64_text.trim()).context("metadata is not base64")?;
        Ok(Self::from_bytes(bytes))
    }

    /// Classify bytes already decoded.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        match String::from_utf8(bytes) {
            Ok(text) => match serde_json::from_str(&text) {
                Ok(json) => Self::Json(json),
                Err(_) => Self::Text(text),
            },
            Err(e) => Self::Bytes(e.into_bytes()),
        }
    }

    /// Encode JSON as base64, for `meta-insert`.
    pub fn encode_json(value: &Value) -> String {
        base64::engine::general_purpose::STANDARD.encode(value.to_string())
    }

    /// Encode raw bytes for `meta-insert`.
    pub fn encode_bytes(bytes: &[u8]) -> String {
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    /// The bytes this entry holds.
    pub fn into_bytes(self) -> Vec<u8> {
        match self {
            Self::Json(v) => v.to_string().into_bytes(),
            Self::Text(t) => t.into_bytes(),
            Self::Bytes(b) => b,
        }
    }
}

// ── A recording on disk ───────────────────────────────────────────────────────

/// A recording folder on local disk.
pub struct LocalRecording {
    pub dir: PathBuf,
    pub index: RecordingIndex,
}

impl LocalRecording {
    /// Open a recording folder, or the `recording.g3` inside one.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let dir = if path.is_file() { path.parent().unwrap_or(Path::new(".")).to_path_buf() } else { path.to_path_buf() };
        let index_path = dir.join(INDEX_FILE);
        let bytes = std::fs::read(&index_path).with_context(|| format!("reading {}", index_path.display()))?;
        Ok(Self { index: RecordingIndex::parse(&bytes)?, dir })
    }

    /// Path of a file the index names.
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    fn read(&self, name: Option<&String>, what: &str) -> Result<Vec<u8>> {
        let name = name.ok_or_else(|| anyhow!("the index names no {what} file"))?;
        let path = self.path(name);
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
    }

    pub fn gaze(&self) -> Result<Vec<GazeSample>> {
        parse_gaze_data(&self.read(self.index.gaze_file.as_ref(), "gaze")?)
    }

    pub fn imu(&self) -> Result<Vec<ImuSample>> {
        parse_imu_data(&self.read(self.index.imu_file.as_ref(), "IMU")?)
    }

    pub fn events(&self) -> Result<(Vec<UserEvent>, Vec<SyncPortSample>)> {
        parse_event_data(&self.read(self.index.events_file.as_ref(), "event")?)
    }

    /// The scene video's container metadata.
    pub fn scene_video(&self) -> Result<Mp4Info> {
        let name = self.index.scene_video.as_ref().ok_or_else(|| anyhow!("the index names no scene video"))?;
        let path = self.path(name);
        Mp4Info::open(&path).with_context(|| format!("reading {}", path.display()))
    }

    /// The metadata entries present, by key.
    pub fn meta_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = std::fs::read_dir(self.dir.join(&self.index.meta_folder))
            .map(|entries| {
                entries.filter_map(std::result::Result::ok).filter(|e| e.path().is_file()).map(|e| e.file_name().to_string_lossy().into_owned()).collect()
            })
            .unwrap_or_default();
        keys.sort();
        keys
    }

    /// One metadata entry. Files written by the unit hold the raw bytes;
    /// ones saved from the API hold base64 — both are accepted.
    pub fn meta(&self, key: &str) -> Result<Meta> {
        let path = self.dir.join(&self.index.meta_folder).join(key);
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let as_base64 = std::str::from_utf8(&bytes).ok().and_then(|text| Meta::decode(text).ok());
        Ok(as_base64.unwrap_or_else(|| Meta::from_bytes(bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    fn gz(text: &str) -> Vec<u8> {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(text.as_bytes()).unwrap();
        e.finish().unwrap()
    }

    const INDEX: &str = r#"{
        "uuid": "u-1", "name": "pilot", "created": "2026-10-19T12:00:00Z", "duration": 12.5,
        "meta-folder": "meta",
        "scenecamera": {"file": "scenevideo.mp4", "gaze-overlay": false,
                        "snapshots": [{"file": "snap-0001.jpeg", "time": 0.5}],
                        "camera-calibration": {"focal-length": [1.0, 1.0]}},
        "gaze": {"file": "gazedata.gz", "samples": 625, "valid-samples": 600},
        "imu": {"file": "imudata.gz"},
        "events": {"file": "eventdata.gz"}
    }"#;

    #[test]
    fn index_fields_and_files() {
        let idx = RecordingIndex::parse(INDEX.as_bytes()).unwrap();
        assert_eq!(idx.name.as_deref(), Some("pilot"));
        assert_eq!(idx.duration, Some(12.5));
        assert_eq!(idx.scene_video.as_deref(), Some("scenevideo.mp4"));
        assert_eq!(idx.snapshots, vec![Snapshot { file: "snap-0001.jpeg".into(), time: Some(0.5) }]);
        assert_eq!(idx.gaze_coverage(), Some(0.96));
        let mut files = idx.files();
        files.sort();
        assert_eq!(files, ["eventdata.gz", "gazedata.gz", "imudata.gz", "scenevideo.mp4", "snap-0001.jpeg"]);
        assert!(RecordingIndex::parse(b"[1,2]").is_err());
    }

    #[test]
    fn data_lines_gzipped_or_not() {
        let text = concat!(
            r#"{"type":"gaze","timestamp":0.02,"data":{"gaze2d":[0.5,0.4],"eyeleft":{"pupildiameter":3.1}}}"#,
            "\n",
            r#"{"type":"gaze","timestamp":0.04,"data":{}}"#,
            "\n",
            "\n",
            r#"{"type":"imu","timestamp":0.01,"data":{"accelerometer":[0.1,-9.8,0.2],"gyroscope":[1,2,3]}}"#,
            "\n",
            r#"{"type":"event","timestamp":1.5,"data":{"tag":"stim","object":{"id":3}}}"#,
            "\n",
            r#"{"type":"syncport","timestamp":2.0,"data":{"direction":"in","value":1}}"#,
            "\n",
            r#"{"type":"future-thing","timestamp":3.0,"data":{}}"#,
            "\n",
        );
        for bytes in [text.as_bytes().to_vec(), gz(text)] {
            let records = parse_data(&bytes).unwrap();
            assert_eq!(records.len(), 6);
            let gaze = parse_gaze_data(&bytes).unwrap();
            assert_eq!(gaze.len(), 2);
            assert_eq!(gaze[0].timestamp, Some(0.02));
            assert!(!gaze[1].is_valid());
            assert_eq!(parse_imu_data(&bytes).unwrap()[0].gyroscope, Some([1.0, 2.0, 3.0]));
            let (events, sync) = parse_event_data(&bytes).unwrap();
            assert_eq!(events[0].tag, "stim");
            assert_eq!(sync[0].value, 1);
            assert!(matches!(&records[5], DataRecord::Other { kind, .. } if kind == "future-thing"));
        }
    }

    #[test]
    fn a_bad_line_names_itself() {
        let err = parse_data(b"{\"type\":\"gaze\",\"data\":{}}\nnot json\n").unwrap_err();
        assert!(format!("{err:#}").contains("line 2"), "{err:#}");
    }

    #[test]
    fn meta_round_trip() {
        let participant = json!({"name": "Ölga", "age": 31});
        let encoded = Meta::encode_json(&participant);
        assert_eq!(Meta::decode(&encoded).unwrap(), Meta::Json(participant));
        assert_eq!(Meta::decode(&Meta::encode_bytes(b"plain")).unwrap(), Meta::Text("plain".into()));
        assert_eq!(Meta::decode(&Meta::encode_bytes(&[0xff, 0x00])).unwrap(), Meta::Bytes(vec![0xff, 0x00]));
        assert!(Meta::decode("not base64 !!").is_err());
    }
}
