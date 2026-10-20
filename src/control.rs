//! Controlling a unit: recording settings, the recorder, calibration, and the
//! scene camera.
//!
//! These are more methods on [`G3Handle`], kept here so the connection
//! machinery in `g3_client.rs` stays about connections. Every one is a thin,
//! typed wrapper over one of the unit's properties or actions — the path is
//! named in each method's doc, so the raw [`G3Handle::get`] /
//! [`G3Handle::post`] / [`G3Handle::call`] equivalent is always at hand.
//!
//! Settings that shape a recording — the mode, audio, exposure — are refused
//! by the unit while one is in progress; the error comes back from the call.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use crate::files::{Meta, PARTICIPANT_KEY};
use crate::g3_client::G3Handle;
use crate::protocol::paths;

// ── Types ─────────────────────────────────────────────────────────────────────

/// What kind of video a recording produces — the `settings.gaze-overlay`
/// property.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordingMode {
    /// "Full analysis": a clean scene video, and gaze data alongside it, for
    /// analysis. The default.
    Analysis,
    /// "Video only": the gaze point burned into the scene video. Plays in any
    /// player; cannot be analysed, and cannot be converted back.
    Video,
}

impl RecordingMode {
    pub fn from_gaze_overlay(overlay: bool) -> Self {
        if overlay {
            Self::Video
        } else {
            Self::Analysis
        }
    }

    pub fn gaze_overlay(self) -> bool {
        self == Self::Video
    }
}

impl std::str::FromStr for RecordingMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "analysis" | "full" | "full-analysis" => Ok(Self::Analysis),
            "video" | "video-only" | "overlay" => Ok(Self::Video),
            other => Err(anyhow!("recording mode is `analysis` or `video`, not {other:?}")),
        }
    }
}

/// The scene camera's three auto-exposure presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExposureMode {
    /// Brightness optimised evenly across the whole image.
    Scene,
    /// Optimised only around where the wearer is looking.
    Gaze,
    /// The whole scene, with extra weight where the wearer is looking.
    Combined,
}

impl std::str::FromStr for ExposureMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "scene" => Ok(Self::Scene),
            "gaze" => Ok(Self::Gaze),
            "combined" => Ok(Self::Combined),
            other => Err(anyhow!("exposure is `scene`, `gaze` or `combined`, not {other:?}")),
        }
    }
}

/// The scene camera's auto-exposure parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExposureSettings {
    /// How quickly exposure follows a change in light, `0`–`1`.
    pub change_speed: f64,
    /// Size of the area around the gaze point that is metered, `5`–`15`.
    pub gaze_spot_size: f64,
    /// How much that area counts against the whole image, `0`–`1`.
    pub gaze_spot_weight: f64,
}

impl ExposureSettings {
    /// A preset's values: change speed 0.7 and spot size
    /// 10 throughout, spot weight 0, 1 or 0.5.
    pub fn preset(mode: ExposureMode) -> Self {
        let gaze_spot_weight = match mode {
            ExposureMode::Scene => 0.0,
            ExposureMode::Gaze => 1.0,
            ExposureMode::Combined => 0.5,
        };
        Self { change_speed: 0.7, gaze_spot_size: 10.0, gaze_spot_weight }
    }

    /// Which preset these settings are, if any — `None` for custom values.
    pub fn mode(&self) -> Option<ExposureMode> {
        [ExposureMode::Scene, ExposureMode::Gaze, ExposureMode::Combined].into_iter().find(|&m| {
            let p = Self::preset(m);
            (p.change_speed - self.change_speed).abs() < 1e-6
                && (p.gaze_spot_size - self.gaze_spot_size).abs() < 1e-6
                && (p.gaze_spot_weight - self.gaze_spot_weight).abs() < 1e-6
        })
    }

    fn check(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.change_speed) {
            bail!("change speed is 0–1, not {}", self.change_speed);
        }
        if !(5.0..=15.0).contains(&self.gaze_spot_size) {
            bail!("gaze spot size is 5–15, not {}", self.gaze_spot_size);
        }
        if !(0.0..=1.0).contains(&self.gaze_spot_weight) {
            bail!("gaze spot weight is 0–1, not {}", self.gaze_spot_weight);
        }
        Ok(())
    }
}

/// Every setting that shapes a recording, read at once.
#[derive(Debug, Clone)]
pub struct RecordingSettings {
    pub mode: Option<RecordingMode>,
    /// `None` when the firmware has no `mute-audio` setting.
    pub record_audio: Option<bool>,
    pub exposure: Option<ExposureSettings>,
    pub zoomed: Option<bool>,
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn as_bool(path: &str, v: Value) -> Result<bool> {
    v.as_bool().ok_or_else(|| anyhow!("{path}: expected true/false, got {v}"))
}

fn as_f64(path: &str, v: Value) -> Result<f64> {
    v.as_f64().ok_or_else(|| anyhow!("{path}: expected a number, got {v}"))
}

/// A property set or action that answers `true` on success.
fn expect_true(what: &str, v: Value) -> Result<()> {
    if v == Value::Bool(true) {
        Ok(())
    } else {
        bail!("{what}: the unit refused ({v}) — is a recording in progress?")
    }
}

fn meta_from(v: Value) -> Result<Option<Meta>> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) if s.is_empty() => Ok(None),
        Value::String(s) => Meta::decode(&s).map(Some),
        other => bail!("metadata lookup: expected base64 text, got {other}"),
    }
}

fn keys_from(v: Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|k| k.as_str().map(str::to_owned)).collect()).unwrap_or_default()
}

// ── Settings ──────────────────────────────────────────────────────────────────

impl G3Handle {
    /// Whether the gaze point is burned into recorded video
    /// (`settings.gaze-overlay`).
    pub async fn gaze_overlay(&self) -> Result<bool> {
        as_bool(paths::SETTINGS_GAZE_OVERLAY, self.get(paths::SETTINGS_GAZE_OVERLAY).await?)
    }

    pub async fn set_gaze_overlay(&self, enabled: bool) -> Result<()> {
        expect_true("set gaze overlay", self.post(paths::SETTINGS_GAZE_OVERLAY, json!(enabled)).await?)
    }

    /// The recording mode — [`RecordingMode`] over `settings.gaze-overlay`.
    pub async fn recording_mode(&self) -> Result<RecordingMode> {
        Ok(RecordingMode::from_gaze_overlay(self.gaze_overlay().await?))
    }

    pub async fn set_recording_mode(&self, mode: RecordingMode) -> Result<()> {
        self.set_gaze_overlay(mode.gaze_overlay()).await
    }

    /// Whether recordings capture sound — the inverse of
    /// `settings.mute-audio`.
    pub async fn record_audio(&self) -> Result<bool> {
        Ok(!as_bool(paths::SETTINGS_MUTE_AUDIO, self.get(paths::SETTINGS_MUTE_AUDIO).await?)?)
    }

    pub async fn set_record_audio(&self, record: bool) -> Result<()> {
        expect_true("set record audio", self.post(paths::SETTINGS_MUTE_AUDIO, json!(!record)).await?)
    }

    /// The scene camera's auto-exposure parameters
    /// (`system/scenecamera.autoexposure-*`).
    pub async fn exposure(&self) -> Result<ExposureSettings> {
        let (speed, size, weight) =
            tokio::join!(self.get(paths::EXPOSURE_CHANGE_SPEED), self.get(paths::EXPOSURE_GAZE_SPOT_SIZE), self.get(paths::EXPOSURE_GAZE_SPOT_WEIGHT),);
        Ok(ExposureSettings {
            change_speed: as_f64(paths::EXPOSURE_CHANGE_SPEED, speed?)?,
            gaze_spot_size: as_f64(paths::EXPOSURE_GAZE_SPOT_SIZE, size?)?,
            gaze_spot_weight: as_f64(paths::EXPOSURE_GAZE_SPOT_WEIGHT, weight?)?,
        })
    }

    /// Set all three auto-exposure parameters. Checked against their ranges
    /// first, so a bad value fails here rather than as a vague refusal.
    pub async fn set_exposure(&self, settings: ExposureSettings) -> Result<()> {
        settings.check()?;
        for (path, value) in [
            (paths::EXPOSURE_CHANGE_SPEED, settings.change_speed),
            (paths::EXPOSURE_GAZE_SPOT_WEIGHT, settings.gaze_spot_weight),
            (paths::EXPOSURE_GAZE_SPOT_SIZE, settings.gaze_spot_size),
        ] {
            expect_true(path, self.post(path, json!(value)).await?)?;
        }
        Ok(())
    }

    /// Set one of the exposure presets.
    pub async fn set_exposure_mode(&self, mode: ExposureMode) -> Result<()> {
        self.set_exposure(ExposureSettings::preset(mode)).await
    }

    /// Zoom the scene camera in on a point, normalised like `gaze2d`
    /// (`system/scenecamera!zoom-on`). Not every firmware supports zoom.
    pub async fn zoom_on(&self, x: f64, y: f64) -> Result<Value> {
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            bail!("zoom point is normalised, 0–1 on each axis");
        }
        self.call(paths::ZOOM_ON, vec![json!(x), json!(y)]).await
    }

    pub async fn zoom_off(&self) -> Result<Value> {
        self.call(paths::ZOOM_OFF, vec![]).await
    }

    pub async fn zoomed(&self) -> Result<bool> {
        as_bool(paths::ZOOMED, self.get(paths::ZOOMED).await?)
    }

    /// Every recording setting at once. A setting the firmware lacks is
    /// `None` rather than an error.
    pub async fn recording_settings(&self) -> Result<RecordingSettings> {
        let (mode, audio, exposure, zoomed) = tokio::join!(self.recording_mode(), self.record_audio(), self.exposure(), self.zoomed());
        Ok(RecordingSettings { mode: mode.ok(), record_audio: audio.ok(), exposure: exposure.ok(), zoomed: zoomed.ok() })
    }

    // ── Recorder ──────────────────────────────────────────────────────────────

    /// UUID of the recording in progress, or `None` (`recorder.uuid`).
    pub async fn current_recording(&self) -> Result<Option<String>> {
        Ok(self.get(paths::RECORDER_UUID).await?.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
    }

    /// How long the recording in progress has run, in seconds
    /// (`recorder.duration`); `None` when not recording.
    pub async fn recording_duration(&self) -> Result<Option<f64>> {
        Ok(self.get(paths::RECORDER_DURATION).await?.as_f64().filter(|d| *d >= 0.0))
    }

    /// The name the next (or current) recording will be saved under
    /// (`recorder.visible-name`).
    pub async fn recorder_name(&self) -> Result<Option<String>> {
        Ok(self.get(paths::RECORDER_VISIBLE_NAME).await?.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
    }

    pub async fn set_recorder_name(&self, name: &str) -> Result<()> {
        expect_true("set recording name", self.post(paths::RECORDER_VISIBLE_NAME, json!(name)).await?)
    }

    /// Start a recording, then name it and attach participant data — in
    /// that order, since both apply to the recording in progress.
    pub async fn start_recording_with(&self, name: Option<&str>, participant: Option<&Value>) -> Result<String> {
        self.start_recording().await?;
        if let Some(name) = name {
            self.set_recorder_name(name).await?;
        }
        if let Some(participant) = participant {
            self.set_participant(participant).await?;
        }
        self.current_recording().await?.ok_or_else(|| anyhow!("the recorder started but reports no recording"))
    }

    /// Metadata keys on the recording in progress (`recorder!meta-keys`).
    pub async fn recorder_meta_keys(&self) -> Result<Vec<String>> {
        Ok(keys_from(self.call(&format!("{}!meta-keys", paths::RECORDER), vec![]).await?))
    }

    /// One metadata entry of the recording in progress
    /// (`recorder!meta-lookup`); `None` when absent.
    pub async fn recorder_meta(&self, key: &str) -> Result<Option<Meta>> {
        meta_from(self.call(&format!("{}!meta-lookup", paths::RECORDER), vec![json!(key)]).await?)
    }

    /// Store bytes under a key on the recording in progress
    /// (`recorder!meta-insert`). Saved into the recording's `meta/` folder.
    pub async fn set_recorder_meta(&self, key: &str, bytes: &[u8]) -> Result<()> {
        let encoded = Meta::encode_bytes(bytes);
        expect_true("meta-insert", self.call(&format!("{}!meta-insert", paths::RECORDER), vec![json!(key), json!(encoded)]).await?)
    }

    /// Participant data on the recording in progress
    /// JSON under the `participant` key.
    pub async fn set_participant(&self, participant: &Value) -> Result<()> {
        self.set_recorder_meta(PARTICIPANT_KEY, participant.to_string().as_bytes()).await
    }

    pub async fn participant(&self) -> Result<Option<Value>> {
        Ok(match self.recorder_meta(PARTICIPANT_KEY).await? {
            Some(Meta::Json(v)) => Some(v),
            Some(other) => Some(Value::String(String::from_utf8_lossy(&other.into_bytes()).into_owned())),
            None => None,
        })
    }

    // ── Calibration ───────────────────────────────────────────────────────────

    /// Calibrate with or without a calibration card in view
    /// (`calibrate!calibrate`) — "target" and "auto" calibration. Not on every firmware; [`G3Handle::calibrate`] is the
    /// one-point calibration that is. Returns what the unit reports.
    pub async fn calibrate_with_marker(&self, use_marker: bool) -> Result<Value> {
        self.call(paths::CALIBRATE_CALIBRATE, vec![json!(use_marker)]).await
    }

    /// Ask the unit to report where it sees the calibration card, on the
    /// `calibrate:marker` signal — for showing the wearer whether it is in
    /// view before calibrating. Subscribe to that signal to receive them.
    pub async fn emit_calibration_markers(&self) -> Result<()> {
        expect_true("emit-markers", self.call(paths::CALIBRATE_EMIT_MARKERS, vec![]).await?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_round_trip() {
        for m in [ExposureMode::Scene, ExposureMode::Gaze, ExposureMode::Combined] {
            assert_eq!(ExposureSettings::preset(m).mode(), Some(m));
        }
        let custom = ExposureSettings { change_speed: 0.2, ..ExposureSettings::preset(ExposureMode::Gaze) };
        assert_eq!(custom.mode(), None);
    }

    #[test]
    fn ranges_are_checked() {
        let mut s = ExposureSettings::preset(ExposureMode::Scene);
        assert!(s.check().is_ok());
        s.gaze_spot_size = 20.0;
        assert!(s.check().is_err());
    }

    #[test]
    fn modes_parse() {
        assert_eq!("video".parse::<RecordingMode>().unwrap(), RecordingMode::Video);
        assert_eq!("Analysis".parse::<RecordingMode>().unwrap(), RecordingMode::Analysis);
        assert!("raw".parse::<RecordingMode>().is_err());
        assert_eq!("combined".parse::<ExposureMode>().unwrap(), ExposureMode::Combined);
    }
}
