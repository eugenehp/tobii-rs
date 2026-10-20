//! The client against a mock unit (`tests/common/mock.rs`): connecting,
//! requests, errors, streaming, pause/resume, the recorder, and events.

mod common;

use std::time::Duration;

use serde_json::json;
use tobii::prelude::*;
use tokio::sync::mpsc::Receiver;

use common::mock;

async fn connect() -> (Receiver<G3Event>, G3Handle) {
    let addr = mock::spawn().await;
    let client = G3Client::new(G3ClientConfig { request_timeout_secs: 2, ..Default::default() });
    client.connect_host(&addr.to_string()).await.expect("connect to mock")
}

/// The next event matching `pred`, within two seconds.
async fn next_matching(rx: &mut Receiver<G3Event>, pred: impl Fn(&G3Event) -> bool) -> G3Event {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let event = rx.recv().await.expect("channel closed");
            if pred(&event) {
                return event;
            }
        }
    })
    .await
    .expect("no matching event within 2 s")
}

#[tokio::test]
async fn connects_and_identifies() {
    let (mut rx, handle) = connect().await;
    let G3Event::Connected(name) = next_matching(&mut rx, |e| matches!(e, G3Event::Connected(_))).await else { unreachable!() };
    assert_eq!(name, mock::SERIAL);
    assert_eq!(handle.name(), mock::SERIAL);
}

#[tokio::test]
async fn info_and_errors() {
    let (_rx, handle) = connect().await;
    let info = handle.info().await.unwrap();
    assert_eq!(info.firmware_version.as_deref(), Some("1.23.0-mock"));
    assert_eq!(info.battery_level, Some(0.87));
    assert_eq!(info.gaze_frequency, Some(50.0));
    assert_eq!(info.recording, None);

    let err = handle.get("/no/such.thing").await.unwrap_err();
    assert!(format!("{err:#}").contains("error 404"), "{err:#}");

    // Paths are normalised the way a person might type them.
    assert_eq!(handle.get("system.version").await.unwrap(), json!("1.23.0-mock"));
}

#[tokio::test]
async fn streams_gaze_and_imu_then_pauses() {
    let (mut rx, handle) = connect().await;
    handle.start().await.unwrap();

    let G3Event::Gaze(g) = next_matching(&mut rx, |e| matches!(e, G3Event::Gaze(_))).await else { unreachable!() };
    assert!(g.timestamp.is_some());
    let G3Event::Imu(_) = next_matching(&mut rx, |e| matches!(e, G3Event::Imu(_))).await else { unreachable!() };

    handle.pause().await.unwrap();
    // Drain what was already in flight, then expect silence.
    tokio::time::sleep(Duration::from_millis(100)).await;
    while rx.try_recv().is_ok() {}
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut data = 0;
    while let Ok(e) = rx.try_recv() {
        if matches!(e, G3Event::Gaze(_) | G3Event::Imu(_)) {
            data += 1;
        }
    }
    assert_eq!(data, 0, "data kept arriving after pause");

    handle.resume().await.unwrap();
    next_matching(&mut rx, |e| matches!(e, G3Event::Gaze(_))).await;
}

#[tokio::test]
async fn gaze_rate_is_about_50_hz() {
    let (mut rx, handle) = connect().await;
    handle.start().await.unwrap();
    next_matching(&mut rx, |e| matches!(e, G3Event::Gaze(_))).await;
    let start = std::time::Instant::now();
    let mut n = 0;
    while start.elapsed() < Duration::from_secs(1) {
        if let Ok(Some(G3Event::Gaze(_))) = tokio::time::timeout(Duration::from_millis(100), rx.recv()).await {
            n += 1;
        }
    }
    assert!((35..=60).contains(&n), "{n} gaze samples in 1 s");
}

#[tokio::test]
async fn recorder_and_events() {
    let (mut rx, handle) = connect().await;
    handle.start().await.unwrap();

    handle.start_recording().await.unwrap();
    let G3Event::RecordingStarted(uuid) = next_matching(&mut rx, |e| matches!(e, G3Event::RecordingStarted(_))).await else { unreachable!() };
    assert_eq!(handle.current_recording().await.unwrap().as_deref(), Some(uuid.as_str()));
    assert!(handle.start_recording().await.is_err(), "second start should be refused");

    handle.send_event("stimulus", json!({"id": 7})).await.unwrap();
    let G3Event::Event(e) = next_matching(&mut rx, |e| matches!(e, G3Event::Event(_))).await else { unreachable!() };
    assert_eq!(e.tag, "stimulus");
    assert_eq!(e.object, json!({"id": 7}));

    handle.stop_recording().await.unwrap();
    next_matching(&mut rx, |e| matches!(e, G3Event::RecordingStopped(_))).await;

    let recordings = handle.recordings().await.unwrap();
    assert_eq!(recordings.len(), 3);
    assert_eq!(recordings[0].name.as_deref(), Some("pilot"));
    // No visible name: falls back to the folder name.
    assert!(recordings[1].name.as_deref().unwrap().starts_with("20261019T1"));
}

#[tokio::test]
async fn untyped_signal_arrives_raw() {
    let (mut rx, handle) = connect().await;
    // No typed decoder for this one, so it arrives as `G3Event::Signal`.
    handle.subscribe("system/hwtests:done").await.unwrap();
    handle.start_hardware_test().await.unwrap();
    let G3Event::Signal { path, body } = next_matching(&mut rx, |e| matches!(e, G3Event::Signal { .. })).await else { unreachable!() };
    assert_eq!(path, "/system/hwtests:done");
    assert_eq!(body, json!([0]));

    // Subscribing twice is a no-op, and unsubscribing stops it.
    handle.subscribe("/system/hwtests:done").await.unwrap();
    handle.unsubscribe("/system/hwtests:done").await.unwrap();
    handle.start_hardware_test().await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    while let Ok(e) = rx.try_recv() {
        assert!(!matches!(e, G3Event::Signal { .. }), "signal after unsubscribe");
    }
}

#[tokio::test]
async fn disconnect_is_reported_once() {
    let (mut rx, handle) = connect().await;
    handle.disconnect().await.unwrap();
    handle.disconnect().await.unwrap();
    next_matching(&mut rx, |e| matches!(e, G3Event::Disconnected)).await;
    assert!(handle.is_closed());
    assert!(handle.get("/system.version").await.is_err());
    tokio::time::sleep(Duration::from_millis(100)).await;
    while let Ok(e) = rx.try_recv() {
        assert!(!matches!(e, G3Event::Disconnected), "second Disconnected");
    }
}

#[tokio::test]
#[allow(clippy::result_large_err)] // tungstenite's handshake callback signature
async fn unit_going_away_is_noticed() {
    // A listener that completes the handshake, answers the serial, and then
    // drops the connection.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        use futures_util::{SinkExt, StreamExt};
        use tokio_tungstenite::tungstenite::{http::HeaderValue, Message};
        let (stream, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_hdr_async(stream, |_: &_, mut resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
            resp.headers_mut().insert("Sec-WebSocket-Protocol", HeaderValue::from_static("g3api"));
            Ok(resp)
        })
        .await
        .unwrap();
        let Some(Ok(Message::Text(req))) = ws.next().await else { return };
        let req: serde_json::Value = serde_json::from_str(req.as_str()).unwrap();
        let reply = json!({"id": req["id"], "body": "TG03B-GONE"}).to_string();
        ws.send(Message::text(reply)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        // Dropped without a close frame, as a pulled cable would.
    });

    let client = G3Client::new(G3ClientConfig::default());
    let (mut rx, _handle) = client.connect_host(&addr.to_string()).await.unwrap();
    next_matching(&mut rx, |e| matches!(e, G3Event::Disconnected)).await;
}
