//! User events stored as recording metadata.
//!
//! Event buttons, event templates, and the events list of a recording all
//! deal in one thing — a small JSON document stored as a
//! metadata entry named `user-event-<id>.json`, on the recording in progress
//! (`recorder!meta-insert`) or on a finished one
//! (`recordings/<uuid>!meta-insert`). Writing the same id again updates it;
//! writing `null` deletes it. Analysis software imports them as events.
//!
//! This is a different thing from `rudimentary!send-event`
//! ([`G3Handle::send_event`]), which puts a line into the recording's
//! `eventdata` and onto every client's live event signal. Both are
//! available here.
//!
//! [`EventTemplates`] is the other half of this: a list of
//! named, coloured events with optional keyboard shortcuts, kept on the
//! computer rather than the unit, for marking events with one key press.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::files::Meta;
use crate::g3_client::G3Handle;
use crate::protocol::{paths, recording_member};

/// Metadata key prefix and suffix that mark an entry as a user event.
pub const USER_EVENT_PREFIX: &str = "user-event";
pub const USER_EVENT_SUFFIX: &str = ".json";

/// What these events say made them.
pub const APPLICATION: &str = "tobii";

/// One user event on a recording.
///
/// Field names on the wire are camelCase (`applicationVersion`,
/// `audioClip`, …); anything else in the document is kept in `extra` and
/// written back unchanged, so an event made by another program survives an
/// edit here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordingEvent {
    /// The metadata key it is stored under: `user-event-<id>.json`.
    pub id: String,
    /// Seconds from the start of the recording.
    pub timestamp: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// A CSS colour.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    pub application: String,
    pub application_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotation: Option<String>,
    /// Seconds, for an event that spans time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// Metadata key of an image attached to the event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Metadata key of an audio clip attached to the event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_clip: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A fresh event id: `user-event-<12 hex digits>.json` (the last group of
/// a v4 UUID).
pub fn new_event_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    // RandomState is seeded randomly per process; mixing in the time and a
    // counter makes ids from one process distinct as well.
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    format!("{USER_EVENT_PREFIX}-{:012x}{USER_EVENT_SUFFIX}", h.finish() & 0xffff_ffff_ffff)
}

/// Whether a metadata key holds a user event.
pub fn is_user_event_key(key: &str) -> bool {
    key.contains(USER_EVENT_PREFIX) && key.contains(USER_EVENT_SUFFIX)
}

impl RecordingEvent {
    /// A new event at `timestamp` seconds into the recording.
    pub fn new(label: impl Into<String>, timestamp: f64) -> Self {
        Self {
            id: new_event_id(),
            timestamp,
            label: Some(label.into()),
            color: None,
            application: APPLICATION.to_owned(),
            application_version: env!("CARGO_PKG_VERSION").to_owned(),
            annotation: None,
            duration: None,
            image: None,
            audio_clip: None,
            extra: Map::new(),
        }
    }

    pub fn with_color(mut self, color: impl Into<String>) -> Self {
        self.color = Some(color.into());
        self
    }

    pub fn with_annotation(mut self, annotation: impl Into<String>) -> Self {
        self.annotation = Some(annotation.into());
        self
    }

    /// From a template: its label and colour, at `timestamp`.
    pub fn from_template(template: &EventTemplate, timestamp: f64) -> Self {
        let mut e = Self::new(template.label.clone(), timestamp);
        e.color = template.color.clone();
        e
    }

    fn from_meta(key: &str, meta: Meta) -> Result<Self> {
        match meta {
            Meta::Json(v) => serde_json::from_value(v).with_context(|| format!("{key} is not a user event")),
            _ => bail!("{key} is not JSON"),
        }
    }

    fn encoded(&self) -> Result<String> {
        Ok(Meta::encode_json(&serde_json::to_value(self)?))
    }
}

// ── On the unit ───────────────────────────────────────────────────────────────

impl G3Handle {
    async fn user_events_at(&self, keys_path: &str, lookup_path: &str) -> Result<Vec<RecordingEvent>> {
        let keys: Vec<String> =
            self.call(keys_path, vec![]).await?.as_array().map(|a| a.iter().filter_map(|k| k.as_str().map(str::to_owned)).collect()).unwrap_or_default();
        let mut out = vec![];
        for key in keys.into_iter().filter(|k| is_user_event_key(k)) {
            match self.call(lookup_path, vec![json!(key)]).await? {
                Value::String(s) if !s.is_empty() => match RecordingEvent::from_meta(&key, Meta::decode(&s)?) {
                    Ok(e) => out.push(e),
                    Err(e) => log::warn!("{e:#}"),
                },
                // Deleted: the key lingers with no value.
                _ => {}
            }
        }
        out.sort_by(|a, b| a.timestamp.total_cmp(&b.timestamp));
        Ok(out)
    }

    async fn put_user_event_at(&self, insert_path: &str, event: &RecordingEvent) -> Result<()> {
        if !is_user_event_key(&event.id) {
            bail!("{:?} is not a user event id (user-event-….json)", event.id);
        }
        let ok = self.call(insert_path, vec![json!(event.id), json!(event.encoded()?)]).await?;
        if ok != Value::Bool(true) {
            bail!("the unit did not store event {} ({ok})", event.id);
        }
        Ok(())
    }

    async fn delete_user_event_at(&self, insert_path: &str, id: &str) -> Result<()> {
        let ok = self.call(insert_path, vec![json!(id), Value::Null]).await?;
        if ok != Value::Bool(true) {
            bail!("the unit did not delete event {id} ({ok})");
        }
        Ok(())
    }

    /// The user events on the recording in progress, in time order.
    pub async fn recorder_user_events(&self) -> Result<Vec<RecordingEvent>> {
        let r = paths::RECORDER;
        self.user_events_at(&format!("{r}!meta-keys"), &format!("{r}!meta-lookup")).await
    }

    /// Store an event on the recording in progress — new, or an update of
    /// one with the same id.
    pub async fn put_recorder_user_event(&self, event: &RecordingEvent) -> Result<()> {
        self.put_user_event_at(&format!("{}!meta-insert", paths::RECORDER), event).await
    }

    pub async fn delete_recorder_user_event(&self, id: &str) -> Result<()> {
        self.delete_user_event_at(&format!("{}!meta-insert", paths::RECORDER), id).await
    }

    /// Mark an event *now* on the recording in progress. The timestamp is the recorder's running time.
    pub async fn mark_event(&self, label: &str, color: Option<&str>) -> Result<RecordingEvent> {
        let at = self.recording_duration().await?.ok_or_else(|| anyhow!("not recording — events are marked on a recording in progress"))?;
        let mut event = RecordingEvent::new(label, at);
        event.color = color.map(str::to_owned);
        self.put_recorder_user_event(&event).await?;
        Ok(event)
    }

    /// Mark an event from a template, now.
    pub async fn mark_template(&self, template: &EventTemplate) -> Result<RecordingEvent> {
        self.mark_event(&template.label, template.color.as_deref()).await
    }

    /// The user events on a finished recording, in time order.
    pub async fn recording_user_events(&self, uuid: &str) -> Result<Vec<RecordingEvent>> {
        self.user_events_at(&recording_member(uuid, "!meta-keys"), &recording_member(uuid, "!meta-lookup")).await
    }

    /// Add or update an event on a finished recording, after the fact.
    pub async fn put_recording_user_event(&self, uuid: &str, event: &RecordingEvent) -> Result<()> {
        self.put_user_event_at(&recording_member(uuid, "!meta-insert"), event).await
    }

    pub async fn delete_recording_user_event(&self, uuid: &str, id: &str) -> Result<()> {
        self.delete_user_event_at(&recording_member(uuid, "!meta-insert"), id).await
    }
}

// ── Templates, kept on this computer ─────────────────────────────────────────

/// A reusable event: a label, a colour, and optionally a key to mark it with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventTemplate {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shortcut: Option<String>,
}

/// The event templates, stored as JSON in a file.
#[derive(Debug, Clone, Default)]
pub struct EventTemplates {
    pub path: PathBuf,
    pub templates: Vec<EventTemplate>,
}

impl EventTemplates {
    /// Where templates live by default: `tobii/event-templates.json` in
    /// the platform's configuration directory.
    pub fn default_path() -> PathBuf {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
        let base = if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
            PathBuf::from(xdg)
        } else if cfg!(target_os = "macos") {
            home.join("Library/Application Support")
        } else if let Some(appdata) = std::env::var_os("APPDATA") {
            PathBuf::from(appdata)
        } else {
            home.join(".config")
        };
        base.join("tobii").join("event-templates.json")
    }

    /// Load from `path`; a file that does not exist yet is an empty list.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let templates = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).with_context(|| format!("{} is not a template list", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => vec![],
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        Ok(Self { path, templates })
    }

    pub fn load_default() -> Result<Self> {
        Self::load(Self::default_path())
    }

    pub fn save(&self) -> Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&self.templates)?)?;
        std::fs::rename(&tmp, &self.path).with_context(|| format!("writing {}", self.path.display()))
    }

    /// Add a template. A shortcut already taken by another is refused.
    pub fn add(&mut self, label: &str, color: Option<&str>, shortcut: Option<&str>) -> Result<&EventTemplate> {
        if let Some(key) = shortcut {
            if let Some(other) = self.by_shortcut(key) {
                bail!("shortcut {key:?} is already {:?}", other.label);
            }
        }
        let id = new_event_id().trim_start_matches(USER_EVENT_PREFIX).trim_start_matches('-').trim_end_matches(USER_EVENT_SUFFIX).to_owned();
        self.templates.push(EventTemplate { id, label: label.to_owned(), color: color.map(str::to_owned), shortcut: shortcut.map(str::to_owned) });
        Ok(self.templates.last().unwrap())
    }

    /// Remove by id or label; returns whether one was removed.
    pub fn remove(&mut self, id_or_label: &str) -> bool {
        let before = self.templates.len();
        self.templates.retain(|t| t.id != id_or_label && t.label != id_or_label);
        self.templates.len() < before
    }

    pub fn by_shortcut(&self, key: &str) -> Option<&EventTemplate> {
        self.templates.iter().find(|t| t.shortcut.as_deref() == Some(key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_look_like_the_apps() {
        let a = new_event_id();
        let b = new_event_id();
        assert_ne!(a, b);
        assert!(a.starts_with("user-event-") && a.ends_with(".json"), "{a}");
        assert_eq!(a.len(), "user-event-".len() + 12 + ".json".len());
        assert!(is_user_event_key(&a));
        assert!(!is_user_event_key("participant"));
    }

    #[test]
    fn wire_format_is_the_apps_and_keeps_unknown_fields() {
        let from_lab = json!({
            "id": "user-event-0123456789ab.json", "timestamp": 15.73, "label": "bought something",
            "color": "#ff7d00", "application": "lab", "applicationVersion": "1.200",
            "audioClip": "clip-1.mp3", "category": "purchase"
        });
        let e: RecordingEvent = serde_json::from_value(from_lab.clone()).unwrap();
        assert_eq!(e.audio_clip.as_deref(), Some("clip-1.mp3"));
        assert_eq!(e.extra.get("category"), Some(&json!("purchase")));
        assert_eq!(serde_json::to_value(&e).unwrap(), from_lab);
    }

    #[test]
    fn templates_persist() {
        let path = std::env::temp_dir().join(format!("tobii-templates-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut t = EventTemplates::load(&path).unwrap();
        assert!(t.templates.is_empty());
        t.add("stimulus", Some("#00ff00"), Some("1")).unwrap();
        assert!(t.add("other", None, Some("1")).is_err(), "shortcut clash");
        t.add("break", None, None).unwrap();
        t.save().unwrap();
        let mut back = EventTemplates::load(&path).unwrap();
        assert_eq!(back.templates.len(), 2);
        assert_eq!(back.by_shortcut("1").unwrap().label, "stimulus");
        assert!(back.remove("break"));
        assert!(!back.remove("break"));
        let _ = std::fs::remove_file(&path);
    }
}
