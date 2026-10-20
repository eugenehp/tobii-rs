//! The rest of the unit's surface: user events and templates,
//! networking, clock, self-test, firmware, calibration markers, and WebRTC
//! signalling — against the mock unit.

mod common;

use std::time::Duration;

use serde_json::json;
use tobii::prelude::*;
use tokio::sync::mpsc::Receiver;

use common::mock;

const PILOT: &str = "5a5c3d2e-0000-4000-8000-000000000001";

async fn connect() -> (Receiver<G3Event>, G3Handle) {
    let addr = mock::spawn().await;
    let client = G3Client::new(G3ClientConfig { request_timeout_secs: 2, ..Default::default() });
    client.connect_host(&addr.to_string()).await.expect("connect to mock")
}

async fn next_matching(rx: &mut Receiver<G3Event>, pred: impl Fn(&G3Event) -> bool) -> G3Event {
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let event = rx.recv().await.expect("channel closed");
            if pred(&event) {
                return event;
            }
        }
    })
    .await
    .expect("no matching event in time")
}

// ── User events ───────────────────────────────────────────────────────────────

#[tokio::test]
async fn live_user_events() {
    let (_rx, h) = connect().await;
    assert!(h.mark_event("too early", None).await.is_err(), "no recording, no event");

    let uuid = h.start_recording_with(Some("events"), None).await.unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    let first = h.mark_event("stimulus on", Some("#ff7d00")).await.unwrap();
    assert!(first.timestamp > 0.0);
    assert!(first.id.starts_with("user-event-"));

    let template = EventTemplate { id: "t1".into(), label: "break".into(), color: Some("blue".into()), shortcut: Some("b".into()) };
    let second = h.mark_template(&template).await.unwrap();
    assert_eq!(second.color.as_deref(), Some("blue"));

    let mut edited = first.clone();
    edited.annotation = Some("participant blinked".into());
    h.put_recorder_user_event(&edited).await.unwrap();

    let on_recorder = h.recorder_user_events().await.unwrap();
    assert_eq!(on_recorder.len(), 2);
    assert_eq!(on_recorder[0].annotation.as_deref(), Some("participant blinked"));
    // Participant data and other metadata are not events.
    h.set_participant(&json!({"name": "P"})).await.unwrap();
    assert_eq!(h.recorder_user_events().await.unwrap().len(), 2);

    h.delete_recorder_user_event(&second.id).await.unwrap();
    h.stop_recording().await.unwrap();

    // They were saved with the recording.
    let saved = h.recording_user_events(&uuid).await.unwrap();
    assert_eq!(saved, vec![edited]);
}

#[tokio::test]
async fn events_on_a_finished_recording() {
    let (_rx, h) = connect().await;
    assert!(h.recording_user_events(PILOT).await.unwrap().is_empty());

    let e = RecordingEvent::new("added later", 2.5).with_annotation("from the events list");
    h.put_recording_user_event(PILOT, &e).await.unwrap();
    let mut moved = e.clone();
    moved.timestamp = 3.0;
    h.put_recording_user_event(PILOT, &moved).await.unwrap();
    assert_eq!(h.recording_user_events(PILOT).await.unwrap(), vec![moved.clone()]);

    let bad = RecordingEvent { id: "participant".into(), ..moved.clone() };
    assert!(h.put_recording_user_event(PILOT, &bad).await.is_err(), "must not overwrite non-event metadata");

    h.delete_recording_user_event(PILOT, &moved.id).await.unwrap();
    assert!(h.recording_user_events(PILOT).await.unwrap().is_empty());
    // Participant data is untouched.
    assert!(h.recording_participant(PILOT).await.unwrap().is_some());
}

// ── Network ───────────────────────────────────────────────────────────────────

#[tokio::test]
async fn wifi_and_ethernet() {
    let (mut rx, h) = connect().await;

    let wifi = h.wifi_status().await.unwrap();
    assert_eq!(wifi.state.as_deref(), Some("connected"));
    assert_eq!(wifi.ipv4.as_deref(), Some("192.168.75.51"));
    assert!(h.is_access_point().await.unwrap());

    let networks = h.wifi_networks().await.unwrap();
    assert_eq!(networks[0].ssid_name.as_deref(), Some("lab-wifi"));
    assert!(networks[0].strength > networks[1].strength, "strongest first");

    assert!(h.join_wifi("lab-wifi", "short").await.is_err(), "WPA needs a real passphrase");
    assert!(h.join_wifi("nowhere", "password123").await.is_err());
    h.join_wifi("lab-wifi", "password123").await.unwrap();
    let G3Event::NetworkStateChanged { interface, state, .. } = next_matching(&mut rx, |e| matches!(e, G3Event::NetworkStateChanged { .. })).await else {
        unreachable!()
    };
    assert_eq!((interface.as_str(), state.as_str()), ("wifi", "connected"));
    assert!(!h.is_access_point().await.unwrap());
    assert_eq!(h.wifi_configurations().await.unwrap().len(), 2);

    h.use_access_point().await.unwrap();
    assert!(h.is_access_point().await.unwrap());

    let ethernet = h.ethernet_configurations().await.unwrap();
    assert!(ethernet.iter().any(|c| c.id.as_deref() == Some("default-link-local")));
    h.use_direct_cable().await.unwrap();
    let active = h.ethernet_status().await.unwrap().active_configuration.unwrap();
    assert_eq!(h.find_ethernet_configuration("default-link-local").await.unwrap(), active);

    h.reset_network().await.unwrap();
    assert_eq!(h.wifi_configurations().await.unwrap().len(), 1);
}

// ── System ────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn status_clock_and_selftest() {
    let (_rx, h) = connect().await;
    let s = h.system_status().await.unwrap();
    assert_eq!(s.card_state.as_deref(), Some("available"));
    assert_eq!(s.charging, Some(false));
    assert_eq!(s.head_unit.as_deref(), Some("connected"));

    // The mock refuses set-time while NTP is on; sync_time turns it off first and back on after.
    assert!(h.clock().await.unwrap().ntp_enabled.unwrap());
    assert!(h.set_time("2026-01-01T00:00:00.000Z").await.is_err());
    let (sent, zone) = h.sync_time().await.unwrap();
    let clock = h.clock().await.unwrap();
    assert_eq!(clock.time.as_deref(), Some(sent.as_str()));
    assert!(clock.ntp_enabled.unwrap(), "NTP restored");
    assert!(!zone.is_empty());

    let result = h.run_hardware_test(Duration::from_secs(5)).await.unwrap();
    assert_eq!(result["imu"], json!("ok"));
}

#[tokio::test]
async fn firmware_upload() {
    let addr = mock::spawn().await;
    let (_rx, h) = G3Client::new(G3ClientConfig::default()).connect_host(&addr.to_string()).await.unwrap();
    assert_eq!(h.firmware_version().await.unwrap(), "1.23.0-mock");
    assert!(!h.upgrade_in_progress().await.unwrap());

    let image = std::env::temp_dir().join(format!("tobii-fw-{}.bin", std::process::id()));
    std::fs::write(&image, vec![0x5a; 3 * 256 * 1024 + 17]).unwrap();
    let last = std::sync::Arc::new(std::sync::Mutex::new((0, 0)));
    let seen = std::sync::Arc::clone(&last);
    h.upgrade_firmware(&image, move |sent, total| *seen.lock().unwrap() = (sent, total)).await.unwrap();
    let (sent, total) = *last.lock().unwrap();
    assert_eq!((sent, total), (3 * 256 * 1024 + 17, 3 * 256 * 1024 + 17));
    let _ = std::fs::remove_file(&image);
}

#[tokio::test]
async fn calibration_marker_stream() {
    let (mut rx, h) = connect().await;
    let markers = h.calibration_markers().await.unwrap();
    let G3Event::CalibrationMarker(m) = next_matching(&mut rx, |e| matches!(e, G3Event::CalibrationMarker(_))).await else { unreachable!() };
    assert_eq!(m.position2d, Some([0.5, 0.5]));
    assert!(m.position3d.is_some());

    // The stream is kept alive: another arrives after the first keepalive.
    tokio::time::timeout(Duration::from_secs(4), async { while !matches!(rx.recv().await, Some(G3Event::CalibrationMarker(_))) {} })
        .await
        .expect("markers stopped without a keepalive");
    drop(markers);
}

// ── WebRTC ────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn webrtc_signalling() {
    let (mut rx, h) = connect().await;
    let id = h.webrtc_create().await.unwrap();
    h.webrtc_watch(&id).await.unwrap();
    h.webrtc_set_stun_server(&id, "stun://stun.example.org:3478").await.unwrap();

    let offer = h.webrtc_setup(&id).await.unwrap();
    let G3Event::WebRtcIceCandidate { session, sdp_mline_index, candidate } = next_matching(&mut rx, |e| matches!(e, G3Event::WebRtcIceCandidate { .. })).await
    else {
        unreachable!()
    };
    assert_eq!((session.as_str(), sdp_mline_index), (id.as_str(), 0));
    assert!(candidate.starts_with("candidate:"));

    let trimmed = tobii::webrtc::suspend_stream(&offer, "eyesvideo");
    assert!(trimmed.contains("m=video 0 "));
    assert!(h.webrtc_start(&id, "v=0\r\n(answer)").await.unwrap());
    h.webrtc_add_ice_candidate(&id, 0, "candidate:2 1 UDP 1 10.0.0.2 5000 typ host").await.unwrap();
    h.webrtc_keepalive(&id).await.unwrap();
    h.webrtc_delete(&id).await.unwrap();
    assert!(h.webrtc_keepalive(&id).await.is_err(), "deleted session");
}
