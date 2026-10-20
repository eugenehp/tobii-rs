//! The Glasses 2 client against a pretend unit: REST over HTTP, and live
//! data over UDP that flows only while keepalives arrive.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, UdpSocket};

mod common;

use tobii::g2_client::G2Client;
use tobii::types::G3Event;

#[derive(Default)]
struct Unit {
    next_id: u32,
    recordings: HashMap<String, String>, // id → state
    calibration_polls: u32,
    events: Vec<Value>,
    keepalives: u32,
}

/// Serve the REST API; returns (http address, live UDP address).
async fn spawn_unit(unit: Arc<Mutex<Unit>>) -> (SocketAddr, SocketAddr) {
    let live = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let live_addr = live.local_addr().unwrap();
    let http = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = http.local_addr().unwrap();

    // Live: start streaming to whoever sends "start", stop on "stop".
    let u = Arc::clone(&unit);
    tokio::spawn(async move {
        let live = Arc::new(live);
        let peer: Arc<Mutex<Option<SocketAddr>>> = Arc::default();
        let video_peer: Arc<Mutex<Option<SocketAddr>>> = Arc::default();
        // Video: MPEG-TS, seven packets a datagram, 25 fps, looping.
        let (l, vp) = (Arc::clone(&live), Arc::clone(&video_peer));
        tokio::spawn(async move {
            let ts = scene_ts();
            let mut frame = 0usize;
            loop {
                tokio::time::sleep(Duration::from_millis(40)).await;
                let Some(to) = *vp.lock().unwrap() else { continue };
                for d in ts[frame % ts.len()].chunks(188 * 7) {
                    let _ = l.send_to(d, to).await;
                }
                frame += 1;
            }
        });
        let (l, p) = (Arc::clone(&live), Arc::clone(&peer));
        tokio::spawn(async move {
            let mut ts: i64 = 3_000_000;
            loop {
                tokio::time::sleep(Duration::from_millis(5)).await;
                let Some(to) = *p.lock().unwrap() else { continue };
                ts += 20_000;
                for d in [
                    json!({"ts": ts, "s": 0, "gp": [0.5, 0.25]}),
                    json!({"ts": ts, "s": 0, "gp3": [1.0, 2.0, 600.0]}),
                    json!({"ts": ts, "s": 0, "eye": "left", "pd": 3.1}),
                    json!({"ts": ts, "s": 0, "eye": "right", "gd": [0.0, 0.0, 1.0]}),
                    json!({"ts": ts + 100, "s": 0, "gy": [0.1, 0.2, 0.3]}),
                    json!({"ts": ts + 200, "s": 0, "pts": 1234, "pv": 7}),
                    json!({"ts": ts + 300, "s": 0, "marker2d": [0.4, 0.6], "marker3d": [10.0, 20.0, 700.0]}),
                ] {
                    let _ = l.send_to(d.to_string().as_bytes(), to).await;
                }
            }
        });
        let mut buf = [0u8; 2048];
        while let Ok((n, from)) = live.recv_from(&mut buf).await {
            let msg: Value = serde_json::from_slice(&buf[..n]).unwrap_or_default();
            // Data and video share the port; the type says which.
            let target = match msg["type"].as_str() {
                Some("live.data.unicast") => &peer,
                Some("live.video.unicast") => &video_peer,
                other => panic!("unexpected stream type {other:?}"),
            };
            match msg["op"].as_str() {
                Some("start") => {
                    u.lock().unwrap().keepalives += 1;
                    *target.lock().unwrap() = Some(from);
                }
                Some("stop") => *target.lock().unwrap() = None,
                other => panic!("unexpected op {other:?}"),
            }
        }
    });

    // HTTP: one request per connection is all the client makes.
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = http.accept().await {
            let unit = Arc::clone(&unit);
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let (head, body) = loop {
                    let n = stream.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                    let head = String::from_utf8_lossy(&buf[..end]).into_owned();
                    let len = head
                        .lines()
                        .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap()))
                        .unwrap_or(0);
                    while buf.len() < end + 4 + len {
                        let n = stream.read(&mut chunk).await.unwrap();
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    break (head, buf[end + 4..end + 4 + len].to_vec());
                };
                let mut words = head.split_whitespace();
                let (method, path) = (words.next().unwrap().to_owned(), words.next().unwrap().to_owned());
                let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let reply = route(&mut unit.lock().unwrap(), &method, &path, body, live_addr.port());
                let (status, text) = match reply {
                    Some(v) => ("200 OK", v.to_string()),
                    None => ("404 Not Found", String::new()),
                };
                let response =
                    format!("HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}", text.len());
                let _ = stream.write_all(response.as_bytes()).await;
            });
        }
    });
    (http_addr, live_addr)
}

fn route(unit: &mut Unit, method: &str, path: &str, body: Value, live_port: u16) -> Option<Value> {
    let mut id = |prefix: &str| {
        unit.next_id += 1;
        format!("{prefix}{}", unit.next_id)
    };
    let parts: Vec<&str> = path.trim_start_matches("/api/").split('/').collect();
    Some(match (method, &parts[..]) {
        ("GET", ["system", "status"]) => json!({
            "sys_serial": "TG02B-080104922041", "sys_name": "lab", "sys_version": "1.25.6",
            "sys_battery": {"level": 64, "remaining_time": "02:00:00"}, "sys_storage": {"remaining": 9_000_000_000u64}
        }),
        ("GET", ["system", "conf"]) => json!({"sys_livectrl_port": live_port, "sys_livectrl_ka": 300, "sys_et_freq": 50}),
        ("POST", ["projects"]) => json!({"pr_id": id("pr")}),
        ("POST", ["participants"]) => {
            assert!(body["pa_project"].is_string());
            json!({"pa_id": id("pa")})
        }
        ("POST", ["calibrations"]) => {
            assert_eq!(body["ca_type"], "default");
            json!({"ca_id": id("ca"), "ca_state": "uncalibrated"})
        }
        ("POST", ["calibrations", _, "start"]) => json!({}),
        ("GET", ["calibrations", _, "status"]) => {
            unit.calibration_polls += 1;
            json!({"ca_state": if unit.calibration_polls < 2 { "calibrating" } else { "calibrated" }})
        }
        ("POST", ["recordings"]) => {
            assert_eq!(body["rec_info"]["Name"], "trial 1");
            let rid = id("rec");
            unit.recordings.insert(rid.clone(), "init".into());
            json!({"rec_id": rid})
        }
        ("POST", ["recordings", rid, op @ ("start" | "stop" | "pause")]) => {
            let state = match *op {
                "start" => "recording",
                "stop" => "done",
                _ => "paused",
            };
            *unit.recordings.get_mut(*rid)? = state.into();
            Value::Null
        }
        ("GET", ["recordings", rid, "status"]) => json!({"rec_state": unit.recordings.get(*rid)?}),
        ("POST", ["events"]) => {
            unit.events.push(body);
            Value::Null
        }
        _ => return None,
    })
}

#[tokio::test]
async fn calibrate_record_and_log_an_event() {
    let unit = Arc::new(Mutex::new(Unit::default()));
    let (http, _) = spawn_unit(Arc::clone(&unit)).await;
    let g2 = G2Client::connect_host(&http.to_string()).await.unwrap();

    let status = g2.status().await.unwrap();
    assert_eq!(status.serial.as_deref(), Some("TG02B-080104922041"));
    assert_eq!(status.battery_level, Some(0.64));
    assert_eq!(status.battery_remaining, Some(7200.0));

    let project = g2.create_project(Some("study")).await.unwrap();
    let participant = g2.create_participant(&project, Some("P07")).await.unwrap();
    assert_eq!(g2.calibrate(&participant, Duration::from_secs(5)).await.unwrap(), "calibrated");

    let rec = g2.create_recording(&participant, Some("trial 1")).await.unwrap();
    g2.start_recording(&rec).await.unwrap();
    assert_eq!(g2.recording_status(&rec).await.unwrap()["rec_state"], "recording");
    g2.send_event("marker", "door opened", 42).await.unwrap();
    g2.stop_recording(&rec).await.unwrap();
    assert_eq!(g2.recording_status(&rec).await.unwrap()["rec_state"], "done");

    // Cloned: holding the lock would block the unit's next request.
    let ev = unit.lock().unwrap().events[0].clone();
    assert_eq!((ev["type"].as_str(), ev["tag"].as_str(), ev["ets"].as_i64()), (Some("marker"), Some("door opened"), Some(42)));
    assert!(g2.recording_status("nope").await.is_err(), "a 404 is an error");
}

#[tokio::test]
async fn live_data_flows_while_kept_alive() {
    let unit = Arc::new(Mutex::new(Unit::default()));
    let (http, _) = spawn_unit(Arc::clone(&unit)).await;
    let g2 = G2Client::connect_host(&http.to_string()).await.unwrap();
    let (mut rx, handle) = g2.live().await.unwrap();

    let (mut gaze, mut imu) = (vec![], 0);
    let (mut clock, mut markers) = (tobii::g2_client::VideoClock::default(), 0);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while gaze.len() < 20 {
        match tokio::time::timeout_at(deadline, rx.recv()).await.expect("live data within 5 s") {
            Some(G3Event::Gaze(g)) => gaze.push(g),
            Some(G3Event::Imu(_)) => imu += 1,
            Some(e @ G3Event::VideoSync { .. }) => clock.observe(&e),
            Some(G3Event::CalibrationMarker(m)) => {
                assert_eq!((m.position2d, m.position3d), (Some([0.4, 0.6]), Some([10.0, 20.0, 700.0])));
                markers += 1;
            }
            Some(_) => {}
            None => panic!("stream ended"),
        }
    }
    let g = &gaze[2];
    assert_eq!(g.gaze2d, Some([0.5, 0.25]));
    assert_eq!(g.gaze3d, Some([1.0, 2.0, 600.0]));
    assert_eq!(g.left.pupil_diameter, Some(3.1));
    assert_eq!(g.right.gaze_direction, Some([0.0, 0.0, 1.0]));
    assert!(gaze.windows(2).all(|w| (w[1].timestamp.unwrap() - w[0].timestamp.unwrap() - 0.02).abs() < 1e-9), "one sample per 20 ms");
    assert!(imu > 10);
    assert!(markers > 10, "calibration markers from the live data");
    // The latest pairing of PTS 1234 with the unit's clock.
    let at = clock.device_time(1234).expect("video sync from the live data");
    assert!((at - gaze.last().unwrap().timestamp.unwrap()).abs() < 0.1, "{at}");

    // Keepalives at the configured 300 ms: a second's wait sees several.
    tokio::time::sleep(Duration::from_millis(1000)).await;
    let keepalives = unit.lock().unwrap().keepalives;
    assert!(keepalives >= 3, "{keepalives} keepalives");
    drop(handle);
    let mut ended = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while let Ok(Some(e)) = tokio::time::timeout_at(deadline, rx.recv()).await {
        if matches!(e, G3Event::Disconnected) {
            ended = true;
            break;
        }
    }
    assert!(ended, "dropping the handle ends the stream");
}

/// The mock unit's scene, 2 s of it, encoded and muxed as a Glasses 2 unit
/// sends live video: one TS chunk per frame, parameter sets before keyframes.
#[cfg(feature = "video")]
fn scene_ts() -> Vec<Vec<u8>> {
    use threers::codec::h264::{InterEncoder, Yuv420Frame};
    use tobii::mpegts::write::TsMuxer;
    let (w, h) = (common::mock::video::WIDTH, common::mock::video::HEIGHT);
    let mut enc = InterEncoder::new(w, h, 26).keyframe_interval(25);
    let mut mux = TsMuxer::default();
    let annexb = |nal: &[u8], out: &mut Vec<u8>| {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    };
    (0..50)
        .map(|i| {
            let t = f64::from(i) / 25.0;
            let pic = enc.encode(&Yuv420Frame::from_rgba(w, h, &common::mock::video::scene(t, w, h)));
            let mut au = Vec::new();
            if pic.keyframe {
                annexb(enc.sps(), &mut au);
                for pps in enc.pps() {
                    annexb(pps, &mut au);
                }
            }
            let mut at = 0;
            while at < pic.sample.len() {
                let len = u32::from_be_bytes(pic.sample[at..at + 4].try_into().unwrap()) as usize;
                annexb(&pic.sample[at + 4..at + 4 + len], &mut au);
                at += 4 + len;
            }
            mux.access_unit(&au, 90_000 + i as u64 * 3600)
        })
        .collect()
}

#[cfg(not(feature = "video"))]
fn scene_ts() -> Vec<Vec<u8>> {
    vec![vec![]]
}

#[cfg(feature = "video")]
#[tokio::test]
async fn live_video_is_mpeg_ts_over_the_live_port() {
    let unit = Arc::new(Mutex::new(Unit::default()));
    let (http, _) = spawn_unit(Arc::clone(&unit)).await;
    let g2 = G2Client::connect_host(&http.to_string()).await.unwrap();
    let live = g2.live_video().await.unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while live.frames() < 20 {
        assert!(std::time::Instant::now() < deadline, "{} frames in 10 s: {:?}", live.frames(), live.error());
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let f = live.latest().unwrap();
    assert_eq!((f.width, f.height), (common::mock::video::WIDTH, common::mock::video::HEIGHT));
    let white = f.bgra.chunks_exact(4).filter(|p| p[0] > 200 && p[1] > 200 && p[2] > 200).count();
    assert!(white > 300, "the scene's white square: {white} white pixels");
    assert!(live.error().is_none());
}
