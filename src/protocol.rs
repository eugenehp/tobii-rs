//! The `g3api` wire protocol: addresses, paths, and message framing.
//!
//! The paths are the unit's own; none are guessed.
//!
//! # Transport
//!
//! One WebSocket per unit, at `ws://<address>/websocket`, subprotocol
//! `g3api`. Messages in both directions are JSON text frames.
//!
//! # The API tree
//!
//! The glasses expose a tree of nodes — `/system`, `/system/battery`,
//! `/recorder`, `/rudimentary`, … — and a path names one member of one node,
//! told apart by the character that joins them:
//!
//! | Joiner | Member | Example | Methods |
//! |---|---|---|---|
//! | `.` | property | `/system/battery.level` | `GET` reads, `POST` sets |
//! | `!` | action | `/recorder!start` | `POST`, body is the argument array |
//! | `:` | signal | `/rudimentary:gaze` | `POST null` subscribes |
//! | — | node | `/system` | `GET` lists properties, actions, children |
//!
//! The same tree is served over HTTP under `/rest`, e.g.
//! `GET http://<address>/rest/system.version`.
//!
//! # Messages
//!
//! A request carries an `id` the response echoes:
//!
//! ```text
//! → {"path":"/system.version","id":7,"method":"GET"}
//! ← {"id":7,"body":"1.23.0-citronkola"}
//! ```
//!
//! Errors come back on the same `id`, with `error` set (e.g. `404` for a path
//! that does not exist) and sometimes `error-info` and `message` alongside.
//!
//! Subscribing to a signal is a `POST` of `null` to the signal's path. The
//! response body is a *signal number*, and every emission after that arrives
//! as `{"signal": <number>, "body": [...]}`. Unsubscribing is a `POST` of the
//! signal number back to the same path.

use serde_json::{json, Value};

/// mDNS service type the glasses advertise.
pub const MDNS_SERVICE: &str = "_tobii-g3api._tcp.local";

/// IPv4 mDNS group.
pub const MDNS_IPV4_GROUP: std::net::Ipv4Addr = std::net::Ipv4Addr::new(224, 0, 0, 251);

/// IPv6 link-local mDNS group.
pub const MDNS_IPV6_GROUP: std::net::Ipv6Addr = std::net::Ipv6Addr::new(0xff02, 0, 0, 0, 0, 0, 0, 0xfb);

/// mDNS port.
pub const MDNS_PORT: u16 = 5353;

/// Port the WebSocket and the REST API are served on.
pub const HTTP_PORT: u16 = 80;

/// Path of the WebSocket endpoint.
pub const WEBSOCKET_PATH: &str = "/websocket";

/// WebSocket subprotocol the glasses require.
pub const WEBSOCKET_PROTOCOL: &str = "g3api";

/// Gaze sample rates a unit may run at, in Hz.
pub const GAZE_FREQUENCIES: [f64; 2] = [50.0, 100.0];

/// Default gaze sample rate, in Hz.
pub const GAZE_FREQUENCY: f64 = 50.0;

/// Accelerometer / gyroscope rate, in Hz (approximate).
pub const IMU_FREQUENCY: f64 = 100.0;

// ── Paths ─────────────────────────────────────────────────────────────────────

/// Paths this crate uses, by name.
///
/// The `rudimentary` node is the glasses' low-latency live-data interface:
/// signals for gaze, IMU, events and the sync port, kept flowing by calling
/// `keepalive` every few seconds. It is the interface Tobii documents for
/// third-party clients; the other route, WebRTC, needs a media stack this
/// crate does not carry.
pub mod paths {
    pub const RUDIMENTARY_GAZE: &str = "/rudimentary:gaze";
    pub const RUDIMENTARY_IMU: &str = "/rudimentary:imu";
    pub const RUDIMENTARY_EVENT: &str = "/rudimentary:event";
    pub const RUDIMENTARY_SYNC_PORT: &str = "/rudimentary:sync-port";
    pub const RUDIMENTARY_KEEPALIVE: &str = "/rudimentary!keepalive";
    pub const RUDIMENTARY_SEND_EVENT: &str = "/rudimentary!send-event";

    pub const RECORDER: &str = "/recorder";
    pub const RECORDER_START: &str = "/recorder!start";
    pub const RECORDER_STOP: &str = "/recorder!stop";
    pub const RECORDER_STARTED: &str = "/recorder:started";
    pub const RECORDER_STOPPED: &str = "/recorder:stopped";
    pub const RECORDER_UUID: &str = "/recorder.uuid";
    pub const RECORDER_DURATION: &str = "/recorder.duration";
    pub const RECORDER_VISIBLE_NAME: &str = "/recorder.visible-name";

    pub const RECORDINGS: &str = "/recordings";
    pub const RECORDINGS_DELETE: &str = "/recordings!delete";
    pub const RECORDINGS_CHILD_ADDED: &str = "/recordings:child-added";
    pub const RECORDINGS_CHILD_REMOVED: &str = "/recordings:child-removed";

    pub const CALIBRATE_RUN: &str = "/calibrate!run";
    pub const CALIBRATE_CALIBRATE: &str = "/calibrate!calibrate";
    pub const CALIBRATE_EMIT_MARKERS: &str = "/calibrate!emit-markers";
    pub const CALIBRATE_MARKER: &str = "/calibrate:marker";

    /// "Video only" recording mode: the gaze point burned into the video.
    pub const SETTINGS_GAZE_OVERLAY: &str = "/settings.gaze-overlay";
    /// The inverse of "record audio".
    pub const SETTINGS_MUTE_AUDIO: &str = "/settings.mute-audio";
    pub const SETTINGS_CHANGED: &str = "/settings:changed";

    pub const SCENECAMERA: &str = "/system/scenecamera";
    pub const EXPOSURE_CHANGE_SPEED: &str = "/system/scenecamera.autoexposure-change-speed";
    pub const EXPOSURE_GAZE_SPOT_SIZE: &str = "/system/scenecamera.autoexposure-gaze-spot-size";
    pub const EXPOSURE_GAZE_SPOT_WEIGHT: &str = "/system/scenecamera.autoexposure-gaze-spot-weight";
    pub const ZOOM_ON: &str = "/system/scenecamera!zoom-on";
    pub const ZOOM_OFF: &str = "/system/scenecamera!zoom-off";
    pub const ZOOMED: &str = "/system/scenecamera.zoomed";
    pub const SCENECAMERA_CHANGED: &str = "/system/scenecamera:changed";

    pub const STORAGE_CARD_STATE: &str = "/system/storage.card-state";
    pub const STORAGE_SPACE_STATE: &str = "/system/storage.space-state";
    pub const BATTERY_CHARGING: &str = "/system/battery.charging";

    pub const SYSTEM_SERIAL: &str = "/system.recording-unit-serial";
    pub const SYSTEM_HEAD_UNIT_SERIAL: &str = "/system.head-unit-serial";
    pub const SYSTEM_VERSION: &str = "/system.version";
    pub const BATTERY_LEVEL: &str = "/system/battery.level";
    pub const BATTERY_REMAINING_TIME: &str = "/system/battery.remaining-time";
    pub const STORAGE_FREE: &str = "/system/storage.free";
    pub const STORAGE_REMAINING_TIME: &str = "/system/storage.remaining-time";
    pub const HEADUNIT_STATE: &str = "/system/headunit.connection-state";
    pub const GAZE_FREQUENCY: &str = "/settings.gaze-frequency";
}

/// The signals [`crate::g3_client::G3Handle::start`] subscribes to.
pub const STREAM_SIGNALS: [&str; 4] = [paths::RUDIMENTARY_GAZE, paths::RUDIMENTARY_IMU, paths::RUDIMENTARY_EVENT, paths::RUDIMENTARY_SYNC_PORT];

/// Signals subscribed for the life of every connection, streaming or not.
pub const CONTROL_SIGNALS: [&str; 8] = [
    paths::RECORDER_STARTED,
    paths::RECORDER_STOPPED,
    paths::RECORDINGS_CHILD_ADDED,
    paths::RECORDINGS_CHILD_REMOVED,
    paths::SETTINGS_CHANGED,
    paths::SCENECAMERA_CHANGED,
    "/network/wifi:state-change",
    "/network/ethernet:state-change",
];

/// Path of one recording's node.
pub fn recording_path(uuid: &str) -> String {
    format!("{}/{uuid}", paths::RECORDINGS)
}

/// Path of a member of one recording's node, e.g. `.http-path` or
/// `!meta-keys`.
pub fn recording_member(uuid: &str, member: &str) -> String {
    format!("{}/{uuid}{member}", paths::RECORDINGS)
}

/// Normalise a path as a user might type it into the form the API expects:
/// with exactly one leading `/`.
///
/// `system.version`, `/system.version` and `//system.version` all become
/// `/system.version`.
pub fn normalize_path(path: &str) -> String {
    format!("/{}", path.trim_start_matches('/'))
}

// ── Messages ──────────────────────────────────────────────────────────────────

/// HTTP-style method of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
}

impl Method {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
        }
    }
}

/// Encode a request.
///
/// `body` is left out of `GET`s entirely, and sent as given — `null`
/// included, which is what a subscription is — for `POST`s.
pub fn encode_request(id: u64, method: Method, path: &str, body: Option<&Value>) -> String {
    let mut msg = json!({ "path": path, "id": id, "method": method.as_str() });
    if method == Method::Post {
        msg["body"] = body.cloned().unwrap_or(Value::Null);
    }
    msg.to_string()
}

/// An error the glasses returned for a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// The `error` code, when one was given — `404` for a missing path.
    pub code: Option<i64>,
    /// `error-info`, when given — e.g. why `recorder!start` refused.
    pub info: Option<Value>,
    /// `message`, when given.
    pub message: Option<String>,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts = vec![];
        if let Some(code) = self.code {
            parts.push(format!("error {code}"));
        }
        if let Some(message) = &self.message {
            parts.push(message.clone());
        }
        if let Some(info) = &self.info {
            parts.push(info.to_string());
        }
        if parts.is_empty() {
            parts.push("error".into());
        }
        f.write_str(&parts.join(": "))
    }
}

impl std::error::Error for ApiError {}

/// A message from the glasses, classified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Incoming {
    /// The response to the request with this `id`.
    Response { id: u64, result: Result<Value, ApiError> },
    /// An emission of a subscribed signal.
    Signal { signal: i64, body: Value },
    /// Valid JSON that is neither — kept for logging.
    Other(Value),
}

/// Classify one text frame from the glasses.
pub fn decode_incoming(text: &str) -> serde_json::Result<Incoming> {
    let value: Value = serde_json::from_str(text)?;

    if let Some(signal) = value.get("signal").and_then(Value::as_i64) {
        let body = value.get("body").cloned().unwrap_or(Value::Null);
        return Ok(Incoming::Signal { signal, body });
    }

    if let Some(id) = value.get("id").and_then(Value::as_u64) {
        let code = value.get("error").and_then(Value::as_i64);
        let info = value.get("error-info").filter(|v| !v.is_null()).cloned();
        let result = if code.is_some() || info.is_some() {
            Err(ApiError { code, info, message: value.get("message").and_then(Value::as_str).map(str::to_owned) })
        } else {
            Ok(value.get("body").cloned().unwrap_or(Value::Null))
        };
        return Ok(Incoming::Response { id, result });
    }

    Ok(Incoming::Other(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_has_no_body() {
        let msg: Value = serde_json::from_str(&encode_request(3, Method::Get, "/system.version", None)).unwrap();
        assert_eq!(msg, json!({"path": "/system.version", "id": 3, "method": "GET"}));
    }

    #[test]
    fn subscription_posts_null() {
        let msg: Value = serde_json::from_str(&encode_request(4, Method::Post, paths::RUDIMENTARY_GAZE, None)).unwrap();
        assert_eq!(msg["body"], Value::Null);
        assert!(msg.as_object().unwrap().contains_key("body"));
    }

    #[test]
    fn classifies_signal_response_error() {
        assert_eq!(decode_incoming(r#"{"signal":12,"body":[1]}"#).unwrap(), Incoming::Signal { signal: 12, body: json!([1]) });
        assert_eq!(decode_incoming(r#"{"id":5,"body":true}"#).unwrap(), Incoming::Response { id: 5, result: Ok(json!(true)) });
        let Incoming::Response { result: Err(e), .. } = decode_incoming(r#"{"id":6,"error":404,"message":"not found"}"#).unwrap() else {
            panic!("expected an error response")
        };
        assert_eq!(e.code, Some(404));
        assert_eq!(e.to_string(), "error 404: not found");
    }

    #[test]
    fn normalises_paths() {
        assert_eq!(normalize_path("system.version"), "/system.version");
        assert_eq!(normalize_path("//system.recording-unit-serial"), "/system.recording-unit-serial");
    }
}
