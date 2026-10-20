//! Signal bodies → typed samples.
//!
//! Signal bodies are JSON arrays. Data signals carry the sample object in
//! them, and in most firmware a device timestamp ahead of it:
//! `[timestamp, {gaze2d, …}]`. Recordings on the SD
//! card store the same objects one per line, wrapped as
//! `{"type":"gaze","timestamp":t,"data":{…}}`.
//!
//! Rather than bet on a single framing, [`split_body`] accepts all of them —
//! `[t, {…}]`, `[{…}]`, `{…}`, and the `{timestamp, data}` wrapper — and the
//! decoders below run on whatever object it finds. The same decoders therefore
//! read live signals and recorded `gazedata` lines alike.

use serde_json::Value;

use crate::types::{EyeData, GazeSample, ImuSample, SyncPortSample, UserEvent};

/// Find the sample object and the timestamp in a signal body or a recording
/// line.
///
/// Returns `None` when there is no object anywhere to decode.
pub fn split_body(body: &Value) -> Option<(Option<f64>, &serde_json::Map<String, Value>)> {
    match body {
        Value::Array(items) => {
            let timestamp = items.iter().find_map(Value::as_f64);
            let object = items.iter().rev().find_map(Value::as_object)?;
            // A wrapper inside an array is still a wrapper.
            match unwrap_recording_line(object) {
                Some((inner_ts, inner)) => Some((inner_ts.or(timestamp), inner)),
                None => Some((timestamp, object)),
            }
        }
        Value::Object(object) => match unwrap_recording_line(object) {
            Some(found) => Some(found),
            None => Some((object.get("timestamp").and_then(Value::as_f64), object)),
        },
        _ => None,
    }
}

/// `{"type":…, "timestamp":t, "data":{…}}` → `(t, data)`.
fn unwrap_recording_line(object: &serde_json::Map<String, Value>) -> Option<(Option<f64>, &serde_json::Map<String, Value>)> {
    let data = object.get("data")?.as_object()?;
    Some((object.get("timestamp").and_then(Value::as_f64), data))
}

/// An array of exactly `N` numbers.
fn vector<const N: usize>(value: Option<&Value>) -> Option<[f64; N]> {
    let items = value?.as_array()?;
    if items.len() != N {
        return None;
    }
    let mut out = [0.0; N];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = item.as_f64()?;
    }
    Some(out)
}

fn eye(value: Option<&Value>) -> EyeData {
    let Some(object) = value.and_then(Value::as_object) else {
        return EyeData::default();
    };
    EyeData {
        gaze_origin: vector(object.get("gazeorigin")),
        gaze_direction: vector(object.get("gazedirection")),
        pupil_diameter: object.get("pupildiameter").and_then(Value::as_f64),
        blink: None,
    }
}

/// Decode a `rudimentary:gaze` body, or a line of a recording's `gazedata`.
///
/// A sample in which nothing was tracked is an empty object, and decodes to a
/// [`GazeSample`] with every field `None` — not to `None`, because "the
/// glasses looked and saw no eyes" is information a consumer may want.
pub fn parse_gaze(body: &Value) -> Option<GazeSample> {
    let (timestamp, data) = split_body(body)?;
    Some(GazeSample {
        timestamp,
        gaze2d: vector(data.get("gaze2d")),
        gaze3d: vector(data.get("gaze3d")),
        left: eye(data.get("eyeleft")),
        right: eye(data.get("eyeright")),
    })
}

/// Decode a `rudimentary:imu` body, or a line of a recording's `imudata`.
pub fn parse_imu(body: &Value) -> Option<ImuSample> {
    let (timestamp, data) = split_body(body)?;
    let sample = ImuSample {
        timestamp,
        accelerometer: vector(data.get("accelerometer")),
        gyroscope: vector(data.get("gyroscope")),
        magnetometer: vector(data.get("magnetometer")),
    };
    let empty = sample.accelerometer.is_none() && sample.gyroscope.is_none() && sample.magnetometer.is_none();
    (!empty).then_some(sample)
}

/// Decode a `rudimentary:event` body, or a line of a recording's `eventdata`.
pub fn parse_event(body: &Value) -> Option<UserEvent> {
    let (timestamp, data) = split_body(body)?;
    Some(UserEvent { timestamp, tag: data.get("tag")?.as_str()?.to_owned(), object: data.get("object").cloned().unwrap_or(Value::Null) })
}

/// Decode a `rudimentary:sync-port` body.
pub fn parse_sync_port(body: &Value) -> Option<SyncPortSample> {
    let (timestamp, data) = split_body(body)?;
    Some(SyncPortSample { timestamp, direction: data.get("direction").and_then(Value::as_str).unwrap_or("in").to_owned(), value: data.get("value")?.as_i64()? })
}

/// The single value of a one-value signal, e.g. `recorder:started` → `[uuid]`.
pub fn single_value(body: &Value) -> Value {
    match body {
        Value::Array(items) if items.len() == 1 => items[0].clone(),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_object() -> Value {
        json!({
            "gaze2d": [0.468, 0.483],
            "gaze3d": [37.7, -12.3, 400.2],
            "eyeleft":  {"gazeorigin": [30.1, -6.0, -24.9], "gazedirection": [0.1, -0.05, 0.99], "pupildiameter": 3.21},
            "eyeright": {"gazeorigin": [-30.6, -6.2, -25.6], "gazedirection": [0.14, -0.05, 0.98], "pupildiameter": 3.05}
        })
    }

    #[test]
    fn gaze_every_framing() {
        let framings = [json!([12.5, sample_object()]), json!([sample_object()]), json!({"type": "gaze", "timestamp": 12.5, "data": sample_object()})];
        for body in &framings {
            let g = parse_gaze(body).unwrap();
            assert_eq!(g.gaze2d, Some([0.468, 0.483]));
            assert_eq!(g.left.pupil_diameter, Some(3.21));
            assert_eq!(g.right.gaze_origin, Some([-30.6, -6.2, -25.6]));
        }
        assert_eq!(parse_gaze(&framings[0]).unwrap().timestamp, Some(12.5));
        assert_eq!(parse_gaze(&framings[1]).unwrap().timestamp, None);
        assert_eq!(parse_gaze(&framings[2]).unwrap().timestamp, Some(12.5));
    }

    #[test]
    fn untracked_gaze_is_a_sample_with_nothing_in_it() {
        let g = parse_gaze(&json!([3.0, {}])).unwrap();
        assert!(!g.is_valid());
        assert!(!g.left.is_tracked() && !g.right.is_tracked());
    }

    #[test]
    fn one_eye_only() {
        let g = parse_gaze(&json!([{ "gaze2d": [0.5, 0.5], "eyeleft": {"pupildiameter": 2.9}, "eyeright": {} }])).unwrap();
        assert!(g.left.is_tracked());
        assert!(!g.right.is_tracked());
    }

    #[test]
    fn imu_magnetometer_alone() {
        let s = parse_imu(&json!([1.0, {"magnetometer": [12.0, -3.0, 40.0]}])).unwrap();
        assert!(s.accelerometer.is_none());
        assert_eq!(s.magnetometer, Some([12.0, -3.0, 40.0]));
        assert!(parse_imu(&json!([1.0, {}])).is_none());
    }

    #[test]
    fn event_and_sync_port() {
        let e = parse_event(&json!([2.0, {"tag": "stimulus", "object": {"id": 4}}])).unwrap();
        assert_eq!(e.tag, "stimulus");
        assert_eq!(e.object, json!({"id": 4}));
        let s = parse_sync_port(&json!([2.0, {"direction": "in", "value": 1}])).unwrap();
        assert_eq!((s.direction.as_str(), s.value), ("in", 1));
    }

    #[test]
    fn wrong_length_vectors_are_dropped() {
        let g = parse_gaze(&json!([{ "gaze2d": [0.5] }])).unwrap();
        assert_eq!(g.gaze2d, None);
    }
}
