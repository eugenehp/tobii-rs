//! A pretend Glasses 3 recording unit.
//!
//! Like the real one it serves two things on one port: the `g3api`
//! WebSocket at `/websocket`, and the recordings' files over plain HTTP. It
//! implements the slice of the API this crate uses — requests, subscriptions,
//! keepalive-gated `rudimentary` streams, the recorder with metadata,
//! recording settings, the scene camera, calibration, and recordings that can
//! be listed, renamed, deleted and downloaded — with the message shapes and
//! file formats the real unit uses. Its recordings have real files: a
//! `recording.g3` index, gzipped gaze, IMU and event data, a structurally
//! valid MP4, a snapshot, and metadata entries.
//!
//! The integration tests run against it, `examples/mock_g3.rs` serves it, and
//! the TUI's `--simulate` runs it in-process:
//!
//! ```text
//! cargo run --example mock_g3            # listens on 127.0.0.1:8080
//! cargo run -- --host 127.0.0.1:8080
//! ```

#![allow(dead_code)]
// tungstenite fixes the handshake callback's error type; it is not ours to shrink.
#![allow(clippy::result_large_err)]

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::io::Write as _;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;

pub const SERIAL: &str = "TG03B-080200000042";

/// Seconds without a keepalive after which `rudimentary` stops streaming.
const KEEPALIVE_GRACE: f64 = 6.0;

// ── The unit ──────────────────────────────────────────────────────────────────

/// How the mock behaves where real servers differ.
#[derive(Clone, Copy)]
pub struct Options {
    /// Honour HTTP `Range` requests. Off, to exercise the fallback.
    pub ranges: bool,
    /// Give recordings a real, decodable scene video (320×180, made with
    /// threers' encoder) instead of a container with nothing playable in it.
    pub real_video: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { ranges: true, real_video: false }
    }
}

/// A recording on the pretend SD card.
pub struct Rec {
    pub uuid: String,
    pub folder: String,
    pub visible_name: String,
    pub duration: f64,
    pub gaze_overlay: bool,
    pub gaze_samples: u64,
    pub valid_gaze_samples: u64,
    pub meta: BTreeMap<String, Vec<u8>>,
    pub files: BTreeMap<String, Vec<u8>>,
}

struct Active {
    uuid: String,
    started: Instant,
    name: String,
    meta: BTreeMap<String, Vec<u8>>,
}

/// State shared by every connection to the unit.
pub struct Unit {
    started: Instant,
    options: Options,
    recording: Option<Active>,
    pub recordings: Vec<Rec>,
    next_recording: u32,
    gaze_overlay: bool,
    mute_audio: bool,
    /// change speed, gaze spot size, gaze spot weight
    exposure: [f64; 3],
    zoomed: bool,
    // ── network: (uuid, id, ssid-name, access-point)
    wifi_configs: Vec<(String, String, String, bool)>,
    wifi_active: Option<String>,
    wifi_state: String,
    /// (uuid, ssid, strength, security)
    wifi_networks: Vec<(String, String, u64, String)>,
    ethernet_configs: Vec<(String, String)>,
    ethernet_active: Option<String>,
    // ── system
    ntp: bool,
    time_set: Option<String>,
    timezone: String,
    hwtest_until: Option<Instant>,
    pub firmware_uploaded: Option<usize>,
    webrtc_sessions: Vec<String>,
}

impl Unit {
    fn new(options: Options) -> Self {
        REAL_VIDEO.store(options.real_video, std::sync::atomic::Ordering::SeqCst);
        let participant = br#"{"name":"P01","age":31}"#.to_vec();
        Self {
            started: Instant::now(),
            options,
            recording: None,
            recordings: vec![
                make_recording(
                    "5a5c3d2e-0000-4000-8000-000000000001",
                    "20261019T101500Z",
                    "pilot",
                    6.0,
                    false,
                    [("participant".to_owned(), participant)].into(),
                ),
                make_recording("5a5c3d2e-0000-4000-8000-000000000002", "20261019T102000Z", "", 4.0, true, BTreeMap::new()),
            ],
            next_recording: 3,
            gaze_overlay: false,
            mute_audio: false,
            exposure: [0.7, 10.0, 0.5],
            zoomed: false,
            wifi_configs: vec![("c0000000-0000-4000-8000-0000000000a1".into(), "default-ap".into(), SERIAL.into(), true)],
            wifi_active: Some("c0000000-0000-4000-8000-0000000000a1".into()),
            wifi_state: "connected".into(),
            wifi_networks: vec![
                ("n0000000-0000-4000-8000-000000000001".into(), "lab-wifi".into(), 82, "wpa-psk".into()),
                ("n0000000-0000-4000-8000-000000000002".into(), "guest".into(), 40, "open".into()),
            ],
            ethernet_configs: vec![
                ("e0000000-0000-4000-8000-0000000000d1".into(), "default-dhcp".into()),
                ("e0000000-0000-4000-8000-0000000000d2".into(), "default-link-local".into()),
            ],
            ethernet_active: Some("e0000000-0000-4000-8000-0000000000d1".into()),
            ntp: true,
            time_set: None,
            timezone: "UTC".into(),
            hwtest_until: None,
            firmware_uploaded: None,
            webrtc_sessions: vec![],
        }
    }

    fn t(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn find(&self, uuid: &str) -> Option<&Rec> {
        self.recordings.iter().find(|r| r.uuid == uuid)
    }
}

/// Listen on an ephemeral localhost port; returns where.
pub async fn spawn() -> SocketAddr {
    spawn_with(Options::default()).await
}

pub async fn spawn_with(options: Options) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve_with(listener, options));
    addr
}

/// Accept connections forever.
pub async fn serve(listener: TcpListener) {
    serve_with(listener, Options::default()).await;
}

pub async fn serve_with(listener: TcpListener, options: Options) {
    let unit = Arc::new(Mutex::new(Unit::new(options)));
    // Real video takes a moment to encode; have it ready before anyone asks.
    if options.real_video {
        let durations: Vec<f64> = unit.lock().unwrap().recordings.iter().map(|r| r.duration).collect();
        std::thread::spawn(move || {
            for d in durations {
                scene_video(d);
            }
        });
    }
    while let Ok((stream, _)) = listener.accept().await {
        tokio::spawn(connection(stream, Arc::clone(&unit)));
    }
}

/// One TCP connection: a WebSocket upgrade, or a plain HTTP request.
async fn connection(stream: TcpStream, unit: Arc<Mutex<Unit>>) {
    // Peek at the request head without consuming it, so the WebSocket
    // handshake can still read it.
    let mut buf = vec![0u8; 8192];
    let head = loop {
        let Ok(n) = stream.peek(&mut buf).await else { return };
        if n == 0 {
            return;
        }
        let text = String::from_utf8_lossy(&buf[..n]).to_string();
        if text.contains("\r\n\r\n") || n == buf.len() {
            break text;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    };
    if head.to_ascii_lowercase().contains("upgrade: websocket") {
        websocket(stream, unit).await;
    } else {
        http(stream, unit).await;
    }
}

// ── Recording contents ────────────────────────────────────────────────────────

/// Where the mock wearer is looking at time `t`: fixations joined by
/// saccades, as eyes actually move, not a smooth sweep.
pub fn gaze_at(t: f64) -> (f64, f64) {
    const FIXATIONS: [(f64, f64); 6] = [(0.5, 0.5), (0.25, 0.3), (0.72, 0.28), (0.8, 0.7), (0.3, 0.75), (0.55, 0.45)];
    let dwell = 0.6;
    let i = (t / dwell) as usize;
    let (x0, y0) = FIXATIONS[i % FIXATIONS.len()];
    let (x1, y1) = FIXATIONS[(i + 1) % FIXATIONS.len()];
    let phase = (t % dwell) / dwell;
    // The last 8 % of each dwell is the saccade to the next fixation.
    let s = ((phase - 0.92) / 0.08).clamp(0.0, 1.0);
    let s = s * s * (3.0 - 2.0 * s);
    // Fixational drift and tremor.
    let jitter = 0.004 * ((t * 37.0).sin() + (t * 53.0).cos());
    (x0 + (x1 - x0) * s + jitter, y0 + (y1 - y0) * s - jitter)
}

/// The gaze object at `t` — empty during the blink every four seconds.
fn gaze_object(t: f64) -> Value {
    if t % 4.0 > 3.85 {
        return json!({});
    }
    let (x, y) = gaze_at(t);
    let pupil = 3.2 + 0.25 * (2.0 * PI * t / 9.0).sin();
    json!({
        "gaze2d": [x, y],
        "gaze3d": [(x - 0.5) * 800.0, (y - 0.5) * 450.0, 600.0],
        "eyeleft":  {"gazeorigin": [31.0, -6.0, -25.0], "gazedirection": [x - 0.55, y - 0.5, 0.95], "pupildiameter": pupil},
        "eyeright": {"gazeorigin": [-31.0, -6.0, -25.0], "gazedirection": [x - 0.45, y - 0.5, 0.95], "pupildiameter": pupil - 0.12}
    })
}

fn imu_object(t: f64, magnetometer: bool) -> Value {
    let sway = (2.0 * PI * t / 3.0).sin();
    if magnetometer {
        return json!({ "magnetometer": [21.0 + sway, -4.0, 43.0] });
    }
    json!({
        "accelerometer": [0.3 * sway, -9.78 + 0.05 * (t * 7.0).sin(), 0.4],
        "gyroscope": [4.0 * (2.0 * PI * t / 3.0).cos(), 1.5 * sway, 0.2 * (t * 11.0).sin()]
    })
}

fn gzip(lines: &[Value]) -> Vec<u8> {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    for l in lines {
        writeln!(e, "{l}").unwrap();
    }
    e.finish().unwrap()
}

fn line(kind: &str, t: f64, data: Value) -> Value {
    json!({ "type": kind, "timestamp": (t * 1e6).round() / 1e6, "data": data })
}

/// A recording with every file the real unit writes.
pub fn make_recording(uuid: &str, folder: &str, name: &str, duration: f64, overlay: bool, meta: BTreeMap<String, Vec<u8>>) -> Rec {
    let gaze: Vec<Value> = (0..(duration * 50.0) as usize).map(|i| line("gaze", i as f64 / 50.0, gaze_object(i as f64 / 50.0))).collect();
    let valid = gaze.iter().filter(|l| l["data"].get("gaze2d").is_some()).count() as u64;
    let mut imu = vec![];
    for i in 0..(duration * 100.0) as usize {
        let t = i as f64 / 100.0;
        imu.push(line("imu", t, imu_object(t, false)));
        if i % 10 == 0 {
            imu.push(line("imu", t, imu_object(t, true)));
        }
    }
    let events = vec![
        line("syncport", 0.5, json!({"direction": "in", "value": 1})),
        line("event", 1.0, json!({"tag": "stimulus", "object": {"id": 1}})),
        line("syncport", 1.5, json!({"direction": "in", "value": 0})),
    ];

    let index = json!({
        "uuid": uuid,
        "name": if name.is_empty() { folder } else { name },
        "version": 2,
        "created": "2026-10-19T10:15:00.000Z",
        "duration": duration,
        "meta-folder": "meta",
        "scenecamera": {
            "file": "scenevideo.mp4",
            "gaze-overlay": overlay,
            "snapshots": [{"file": "scenevideo-snapshot-0001.jpeg", "time": 0.0}]
        },
        "gaze": {"file": "gazedata.gz", "samples": gaze.len(), "valid-samples": valid},
        "imu": {"file": "imudata.gz"},
        "events": {"file": "eventdata.gz"}
    });

    let mut files = BTreeMap::new();
    files.insert("recording.g3".to_owned(), serde_json::to_vec_pretty(&index).unwrap());
    files.insert("gazedata.gz".to_owned(), gzip(&gaze));
    files.insert("imudata.gz".to_owned(), gzip(&imu));
    files.insert("eventdata.gz".to_owned(), gzip(&events));
    // The scene video is made when first asked for (see `http`): real video
    // takes a moment to encode, and a unit should answer before that.
    files.insert("scenevideo-snapshot-0001.jpeg".to_owned(), b"\xff\xd8\xff\xe0mock jpeg\xff\xd9".to_vec());

    Rec {
        uuid: uuid.to_owned(),
        folder: folder.to_owned(),
        visible_name: name.to_owned(),
        duration,
        gaze_overlay: overlay,
        gaze_samples: gaze.len() as u64,
        valid_gaze_samples: valid,
        meta,
        files,
    }
}

static REAL_VIDEO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The scene video for a recording of `duration` seconds.
fn scene_video(duration: f64) -> Vec<u8> {
    #[cfg(feature = "video")]
    if REAL_VIDEO.load(std::sync::atomic::Ordering::SeqCst) {
        return video::scene_mp4(duration);
    }
    tobii::mp4::build_test_mp4(1920, 1080, 25, duration.ceil() as u32, true)
}

/// Real video for the mock: recordings and the RTSP live stream.
#[cfg(feature = "video")]
pub mod video {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use base64::Engine as _;
    use threers::codec::h264::{build_avcc, split_annexb, H264Encoder};
    use threers::codec::hevc::encoder::Yuv420Frame;
    use threers::codec::mp4_stream::{Mp4StreamWriter, VideoConfig};

    pub const WIDTH: u32 = 320;
    pub const HEIGHT: u32 = 180;
    pub const FPS: u32 = 25;

    /// The scene at time `t`: a blue–green gradient with a white square
    /// sweeping across — no red anywhere, so a drawn gaze ring is
    /// unmistakable. RGBA.
    pub fn scene(t: f64, w: u32, h: u32) -> Vec<u8> {
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let sq = i64::from(w / 8);
        let sx = ((t * 0.25).fract() * (f64::from(w) - sq as f64)) as i64;
        let sy = (i64::from(h) - sq) / 2;
        for y in 0..i64::from(h) {
            for x in 0..i64::from(w) {
                let i = ((y * i64::from(w) + x) * 4) as usize;
                let inside = x >= sx && x < sx + sq && y >= sy && y < sy + sq;
                let px = if inside { [235, 235, 235] } else { [16, (40 + 120 * x / i64::from(w)) as u8, (60 + 140 * y / i64::from(h)) as u8] };
                rgba[i..i + 4].copy_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        rgba
    }

    /// An MP4 of the scene, `duration` seconds at 25 fps. `I_PCM` coding:
    /// large, but instant to make, and every decoder reads it.
    pub fn scene_mp4(duration: f64) -> Vec<u8> {
        static CACHE: OnceLock<Mutex<HashMap<u64, Vec<u8>>>> = OnceLock::new();
        let key = (duration * 1000.0) as u64;
        let cache = CACHE.get_or_init(Default::default);
        if let Some(v) = cache.lock().unwrap().get(&key) {
            return v.clone();
        }
        let mut enc = H264Encoder::new(WIDTH, HEIGHT);
        let avcc = build_avcc(enc.sps(), enc.pps());
        let mut out = std::io::Cursor::new(Vec::new());
        let mut mux = Mp4StreamWriter::new(&mut out, VideoConfig { width: WIDTH, height: HEIGHT, timescale: 90_000, avcc }, None).unwrap();
        for i in 0..(duration * f64::from(FPS)).round() as u32 {
            let rgba = scene(f64::from(i) / f64::from(FPS), WIDTH, HEIGHT);
            let au = enc.encode_frame(&Yuv420Frame::from_rgba(WIDTH, HEIGHT, &rgba));
            mux.write_video_sample(&H264Encoder::sample_from_au(&au), 90_000 / FPS, true).unwrap();
        }
        mux.finish().unwrap();
        let bytes = out.into_inner();
        cache.lock().unwrap().insert(key, bytes.clone());
        bytes
    }

    /// An RTSP server streaming the scene live, like the unit's `/live/all`.
    /// Its description also lists a smaller eye-camera track, never sent,
    /// so a client has to choose the scene track to get pictures.
    pub fn spawn_rtsp() -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                std::thread::spawn(move || {
                    let _ = rtsp_session(stream);
                });
            }
        });
        addr
    }

    fn sdp() -> String {
        let engine = base64::engine::general_purpose::STANDARD;
        let scene = H264Encoder::new(WIDTH, HEIGHT);
        let eyes = H264Encoder::new(WIDTH / 2, HEIGHT / 2);
        let sets = |e: &H264Encoder| format!("{},{}", engine.encode(e.sps()), engine.encode(e.pps()));
        format!(
            "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=Glasses 3 live\r\nt=0 0\r\n\
             m=video 0 RTP/AVP 97\r\na=rtpmap:97 H264/90000\r\na=fmtp:97 packetization-mode=1;sprop-parameter-sets={}\r\na=control:eyes\r\n\
             m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1;sprop-parameter-sets={}\r\na=control:scene\r\n\
             m=application 0 RTP/AVP 98\r\na=rtpmap:98 x-tobii-gaze/90000\r\na=control:gaze\r\n",
            sets(&eyes),
            sets(&scene)
        )
    }

    fn rtsp_session(stream: TcpStream) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut writer = stream;
        let mut setup_scene = false;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 {
                return Ok(());
            }
            let mut parts = line.split_whitespace();
            let method = parts.next().unwrap_or("").to_owned();
            let url = parts.next().unwrap_or("").to_owned();
            let mut cseq = String::new();
            loop {
                let mut h = String::new();
                reader.read_line(&mut h)?;
                if h.trim().is_empty() {
                    break;
                }
                if let Some(v) = h.strip_prefix("CSeq:") {
                    cseq = v.trim().to_owned();
                }
            }
            let reply = |w: &mut TcpStream, extra: &str, body: &str| {
                write!(w, "RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\n{extra}Content-Length: {}\r\n\r\n{body}", body.len())
            };
            match method.as_str() {
                "OPTIONS" => reply(&mut writer, "Public: OPTIONS, DESCRIBE, SETUP, PLAY, GET_PARAMETER, TEARDOWN\r\n", "")?,
                "DESCRIBE" => {
                    let base = format!("Content-Base: {url}/\r\nContent-Type: application/sdp\r\n");
                    reply(&mut writer, &base, &sdp())?;
                }
                "SETUP" => {
                    setup_scene = url.ends_with("/scene");
                    reply(&mut writer, "Session: 12345678;timeout=60\r\nTransport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n", "")?;
                }
                "PLAY" => {
                    reply(&mut writer, "Session: 12345678\r\n", "")?;
                    if setup_scene {
                        let w = writer.try_clone()?;
                        std::thread::spawn(move || stream_scene(w));
                    }
                }
                "GET_PARAMETER" => reply(&mut writer, "Session: 12345678\r\n", "")?,
                _ => {
                    reply(&mut writer, "", "")?;
                    if method == "TEARDOWN" {
                        return Ok(());
                    }
                }
            }
            // Drain anything else; the client only sends requests.
            let _ = reader.fill_buf();
            let _ = Read::by_ref(&mut reader);
        }
    }

    /// 25 fps of the scene as RTP over the RTSP connection, FU-A fragmented.
    fn stream_scene(mut out: TcpStream) {
        let mut enc = H264Encoder::new(WIDTH, HEIGHT);
        let started = Instant::now();
        let mut seq: u16 = 0;
        for i in 0u32.. {
            let t = f64::from(i) / f64::from(FPS);
            let au = enc.encode_frame(&Yuv420Frame::from_rgba(WIDTH, HEIGHT, &scene(t, WIDTH, HEIGHT)));
            let ts = 1_000_000u32.wrapping_add(i * (90_000 / FPS));
            let nals: Vec<Vec<u8>> = split_annexb(&au);
            for (n, nal) in nals.iter().enumerate() {
                let last_nal = n + 1 == nals.len();
                let mut packets: Vec<Vec<u8>> = vec![];
                if nal.len() <= 1400 {
                    packets.push(nal.clone());
                } else {
                    let (header, body) = (nal[0], &nal[1..]);
                    let chunks: Vec<&[u8]> = body.chunks(1400).collect();
                    for (c, chunk) in chunks.iter().enumerate() {
                        let mut p = vec![(header & 0xe0) | 28, header & 0x1f];
                        if c == 0 {
                            p[1] |= 0x80;
                        }
                        if c + 1 == chunks.len() {
                            p[1] |= 0x40;
                        }
                        p.extend_from_slice(chunk);
                        packets.push(p);
                    }
                }
                for (k, payload) in packets.iter().enumerate() {
                    let marker = last_nal && k + 1 == packets.len();
                    let mut rtp = vec![0x80, 96 | if marker { 0x80 } else { 0 }];
                    rtp.extend_from_slice(&seq.to_be_bytes());
                    rtp.extend_from_slice(&ts.to_be_bytes());
                    rtp.extend_from_slice(&0x1234_5678u32.to_be_bytes());
                    rtp.extend_from_slice(payload);
                    seq = seq.wrapping_add(1);
                    let mut frame = vec![b'$', 0];
                    frame.extend_from_slice(&(rtp.len() as u16).to_be_bytes());
                    frame.extend_from_slice(&rtp);
                    if out.write_all(&frame).is_err() {
                        return;
                    }
                }
            }
            let due = started + Duration::from_secs_f64(f64::from(i + 1) / f64::from(FPS));
            if let Some(wait) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
        }
    }
}

// ── HTTP ──────────────────────────────────────────────────────────────────────

async fn http(mut stream: TcpStream, unit: Arc<Mutex<Unit>>) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    }
    let head = String::from_utf8_lossy(&buf).to_string();
    let mut lines = head.lines();
    let mut request = lines.next().unwrap_or("").split_whitespace();
    let method = request.next().unwrap_or("").to_owned();
    let target = request.next().unwrap_or("/").to_owned();
    let path = target.split('?').next().unwrap_or("/").replace("%20", " ");
    let range = lines
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case("range"))
        .and_then(|(_, v)| v.trim().strip_prefix("bytes=").map(str::to_owned));

    if method == "POST" && path == "/rest/upgradefile" {
        let length: usize = head
            .lines()
            .filter_map(|l| l.split_once(':'))
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, v)| v.trim().parse().ok())
            .unwrap_or(0);
        let start = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let mut got = buf.len() - start;
        while got < length {
            match stream.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => got += n,
            }
        }
        unit.lock().unwrap().firmware_uploaded = Some(got);
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ntrue").await;
        return;
    }

    enum Found {
        Bytes(Vec<u8>),
        Video(f64),
    }
    let (found, ranges) = {
        let u = unit.lock().unwrap();
        let found = path.strip_prefix("/recordings/").and_then(|rest| {
            let (folder, file) = rest.split_once('/')?;
            let rec = u.recordings.iter().find(|r| r.folder == folder)?;
            match file.strip_prefix("meta/") {
                Some(key) => rec.meta.get(key).cloned().map(Found::Bytes),
                None if file == "scenevideo.mp4" => Some(Found::Video(rec.duration)),
                None => rec.files.get(file).cloned().map(Found::Bytes),
            }
        });
        (found, u.options.ranges)
    };
    // Made outside the lock, and off the async threads: it takes a moment.
    let body = match found {
        Some(Found::Bytes(b)) => Some(b),
        Some(Found::Video(d)) => tokio::task::spawn_blocking(move || scene_video(d)).await.ok(),
        None => None,
    };

    let Some(body) = body else {
        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        return;
    };

    let (status, slice, extra) = match range.filter(|_| ranges).and_then(|r| {
        let (a, b) = r.split_once('-')?;
        let a: usize = a.parse().ok()?;
        let b: usize = b.parse::<usize>().ok().unwrap_or(body.len() - 1).min(body.len() - 1);
        (a <= b).then_some((a, b))
    }) {
        Some((a, b)) => ("206 Partial Content", &body[a..=b], format!("Content-Range: bytes {a}-{b}/{}\r\n", body.len())),
        None => ("200 OK", &body[..], String::new()),
    };
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\n{extra}Accept-Ranges: {}\r\nConnection: close\r\n\r\n",
        slice.len(),
        if ranges { "bytes" } else { "none" }
    );
    if stream.write_all(header.as_bytes()).await.is_err() {
        return;
    }
    if method != "HEAD" {
        let _ = stream.write_all(slice).await;
    }
    let _ = stream.shutdown().await;
}

// ── WebSocket ─────────────────────────────────────────────────────────────────

/// One client's view of the unit: its subscriptions and keepalive.
struct Session {
    next_signal: i64,
    subscribed: HashMap<String, i64>,
    last_keepalive: Option<Instant>,
}

impl Session {
    fn streaming(&self) -> bool {
        self.last_keepalive.map(|k| k.elapsed().as_secs_f64() < KEEPALIVE_GRACE).unwrap_or(false)
    }

    fn emission(&self, path: &str, body: Value) -> Option<String> {
        let path = path.trim_start_matches('/');
        let path = &format!("/{path}");
        let signal = *self.subscribed.get(path)?;
        Some(json!({ "signal": signal, "body": body }).to_string())
    }
}

async fn websocket(stream: TcpStream, unit: Arc<Mutex<Unit>>) {
    let ws = tokio_tungstenite::accept_hdr_async(stream, |req: &Request, mut resp: Response| {
        let asked = req.headers().get("Sec-WebSocket-Protocol").and_then(|v| v.to_str().ok()).unwrap_or("");
        if asked.split(',').any(|p| p.trim() == "g3api") {
            resp.headers_mut().insert("Sec-WebSocket-Protocol", HeaderValue::from_static("g3api"));
        }
        Ok(resp)
    })
    .await;
    let Ok(ws) = ws else { return };
    let (mut sink, mut stream) = ws.split();

    let session = Arc::new(Mutex::new(Session { next_signal: 100, subscribed: HashMap::new(), last_keepalive: None }));

    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let writer = tokio::spawn(async move {
        while let Some(text) = out_rx.recv().await {
            if sink.send(Message::text(text)).await.is_err() {
                break;
            }
        }
    });

    // Streams: gaze at 50 Hz, IMU at 100 Hz, magnetometer at 10 Hz.
    let streamer = {
        let session = Arc::clone(&session);
        let unit = Arc::clone(&unit);
        let out = out_tx.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_millis(10));
            let mut n: u64 = 0;
            loop {
                tick.tick().await;
                n += 1;
                let t = unit.lock().unwrap().t();
                let s = session.lock().unwrap();
                if !s.streaming() {
                    continue;
                }
                let mut msgs = vec![];
                if n % 2 == 0 {
                    msgs.extend(s.emission("/rudimentary:gaze", json!([t, gaze_object(t)])));
                }
                msgs.extend(s.emission("/rudimentary:imu", json!([t, imu_object(t, false)])));
                if n % 10 == 0 {
                    msgs.extend(s.emission("/rudimentary:imu", json!([t, imu_object(t, true)])));
                }
                drop(s);
                for m in msgs {
                    if out.send(m).is_err() {
                        return;
                    }
                }
            }
        })
    };

    while let Some(Ok(frame)) = stream.next().await {
        let Message::Text(text) = frame else { continue };
        let Ok(req) = serde_json::from_str::<Value>(text.as_str()) else { continue };
        let id = req["id"].clone();
        let path = req["path"].as_str().unwrap_or("").to_owned();
        let method = req["method"].as_str().unwrap_or("GET");
        let body = req.get("body").cloned().unwrap_or(Value::Null);

        let mut emit: Vec<(&'static str, Value)> = vec![];
        let reply = {
            let mut u = unit.lock().unwrap();
            let mut s = session.lock().unwrap();
            handle(&mut u, &mut s, method, &path, &body, &mut emit)
        };
        let msg = match reply {
            Ok(body) => json!({ "id": id, "body": body }),
            Err(code) => json!({ "id": id, "error": code, "message": format!("{path}: not found") }),
        };
        let _ = out_tx.send(msg.to_string());
        let s = session.lock().unwrap();
        for (signal, body) in emit {
            if let Some(e) = s.emission(signal, body) {
                let _ = out_tx.send(e);
            }
        }
        // After a WebRTC setup, the unit trickles its ICE candidates.
        if let Some(id) = path.strip_prefix("/webrtc/").and_then(|p| p.strip_suffix("!setup")) {
            if let Some(e) = s.emission(&format!("/webrtc/{id}:new-ice-candidate"), json!([0, "candidate:1 1 UDP 2122252543 192.168.75.51 50000 typ host"])) {
                let _ = out_tx.send(e);
            }
        }
    }
    streamer.abort();
    writer.abort();
}

/// Answer one request. Signals to emit after the response go in `emit`.
fn handle(u: &mut Unit, s: &mut Session, method: &str, path: &str, body: &Value, emit: &mut Vec<(&'static str, Value)>) -> Result<Value, i64> {
    // Signals: subscribe with null, unsubscribe with the number.
    if path.contains(':') && method == "POST" {
        if body.is_null() {
            let n = s.next_signal;
            s.next_signal += 1;
            s.subscribed.insert(path.to_owned(), n);
            return Ok(json!(n));
        }
        s.subscribed.remove(path);
        return Ok(json!(true));
    }

    // ── One recording: /recordings/<uuid>.member or !action ─────────────────
    if let Some(rest) = path.strip_prefix("/recordings/") {
        let split = rest.find(['.', '!']).ok_or(404)?;
        let (uuid, member) = rest.split_at(split);
        let index = u.recordings.iter().position(|r| r.uuid == uuid).ok_or(404)?;
        let rec = &mut u.recordings[index];
        return match (method, member) {
            ("GET", ".visible-name") => Ok(json!(rec.visible_name)),
            ("POST", ".visible-name") => {
                rec.visible_name = body.as_str().unwrap_or("").to_owned();
                Ok(json!(true))
            }
            ("GET", ".name" | ".folder") => Ok(json!(rec.folder)),
            ("GET", ".created") => Ok(json!("2026-10-19T10:15:00.000Z")),
            ("GET", ".duration") => Ok(json!(rec.duration)),
            ("GET", ".http-path") => Ok(json!(format!("/recordings/{}", rec.folder))),
            ("GET", ".gaze-overlay") => Ok(json!(rec.gaze_overlay)),
            ("GET", ".gaze-samples") => Ok(json!(rec.gaze_samples)),
            ("GET", ".valid-gaze-samples") => Ok(json!(rec.valid_gaze_samples)),
            ("POST", "!meta-keys") => Ok(json!(rec.meta.keys().collect::<Vec<_>>())),
            ("POST", "!meta-lookup") => {
                let key = body[0].as_str().unwrap_or("");
                Ok(rec.meta.get(key).map(|b| json!(tobii::files::Meta::encode_bytes(b))).unwrap_or(Value::Null))
            }
            ("POST", "!meta-insert") => {
                let key = body[0].as_str().ok_or(400)?.to_owned();
                if body[1].is_null() {
                    rec.meta.remove(&key);
                    return Ok(json!(true));
                }
                let bytes = tobii::files::Meta::decode(body[1].as_str().ok_or(400)?).map_err(|_| 400)?.into_bytes();
                rec.meta.insert(key, bytes);
                Ok(json!(true))
            }
            _ => Err(404),
        };
    }

    let recording = u.recording.is_some();
    let set_setting = |ok: bool, prop: &'static str, node: &'static str, emit: &mut Vec<(&'static str, Value)>| {
        if ok {
            emit.push((node, json!([prop])));
        }
        Ok(json!(ok))
    };

    match (method, path) {
        ("GET", "/system.recording-unit-serial") => Ok(json!(SERIAL)),
        ("GET", "/system.head-unit-serial") => Ok(json!("TG03H-080200000042")),
        ("GET", "/system.version") => Ok(json!("1.23.0-mock")),
        ("GET", "/system/battery.level") => Ok(json!(0.87)),
        ("GET", "/system/battery.remaining-time") => Ok(json!(5400)),
        ("GET", "/system/storage.free") => Ok(json!(28_400_000_000u64)),
        ("GET", "/system/storage.remaining-time") => Ok(json!(36000)),
        ("GET", "/system/headunit.connection-state") => Ok(json!("connected")),
        ("GET", "/settings.gaze-frequency") => Ok(json!(50)),

        // ── Settings ────────────────────────────────────────────────────────
        ("GET", "/settings.gaze-overlay") => Ok(json!(u.gaze_overlay)),
        ("POST", "/settings.gaze-overlay") => {
            if !recording {
                u.gaze_overlay = body.as_bool().ok_or(400)?;
            }
            set_setting(!recording, "gaze-overlay", "/settings:changed", emit)
        }
        ("GET", "/settings.mute-audio") => Ok(json!(u.mute_audio)),
        ("POST", "/settings.mute-audio") => {
            if !recording {
                u.mute_audio = body.as_bool().ok_or(400)?;
            }
            set_setting(!recording, "mute-audio", "/settings:changed", emit)
        }
        ("GET", "/system/scenecamera.autoexposure-change-speed") => Ok(json!(u.exposure[0])),
        ("GET", "/system/scenecamera.autoexposure-gaze-spot-size") => Ok(json!(u.exposure[1])),
        ("GET", "/system/scenecamera.autoexposure-gaze-spot-weight") => Ok(json!(u.exposure[2])),
        ("POST", p) if p.starts_with("/system/scenecamera.autoexposure-") => {
            let v = body.as_f64().ok_or(400)?;
            let (i, prop) = match p {
                "/system/scenecamera.autoexposure-change-speed" => (0, "autoexposure-change-speed"),
                "/system/scenecamera.autoexposure-gaze-spot-size" => (1, "autoexposure-gaze-spot-size"),
                "/system/scenecamera.autoexposure-gaze-spot-weight" => (2, "autoexposure-gaze-spot-weight"),
                _ => return Err(404),
            };
            u.exposure[i] = v;
            set_setting(true, prop, "/system/scenecamera:changed", emit)
        }
        ("GET", "/system/scenecamera.zoomed") => Ok(json!(u.zoomed)),
        ("POST", "/system/scenecamera!zoom-on") => {
            u.zoomed = true;
            emit.push(("/system/scenecamera:changed", json!(["zoomed"])));
            Ok(json!("zoomed"))
        }
        ("POST", "/system/scenecamera!zoom-off") => {
            u.zoomed = false;
            emit.push(("/system/scenecamera:changed", json!(["zoomed"])));
            Ok(json!("unzoomed"))
        }

        // ── Recorder ────────────────────────────────────────────────────────
        ("GET", "/recorder.uuid") => Ok(u.recording.as_ref().map(|a| json!(a.uuid)).unwrap_or(Value::Null)),
        ("GET", "/recorder.duration") => Ok(u.recording.as_ref().map(|a| json!(a.started.elapsed().as_secs_f64())).unwrap_or(json!(-1))),
        ("GET", "/recorder.visible-name") => Ok(json!(u.recording.as_ref().map(|a| a.name.clone()).unwrap_or_default())),
        ("POST", "/recorder.visible-name") => {
            let Some(active) = u.recording.as_mut() else { return Ok(json!(false)) };
            active.name = body.as_str().unwrap_or("").to_owned();
            Ok(json!(true))
        }
        ("POST", "/recorder!meta-keys") => Ok(json!(u.recording.as_ref().map(|a| a.meta.keys().cloned().collect::<Vec<_>>()).unwrap_or_default())),
        ("POST", "/recorder!meta-lookup") => {
            let key = body[0].as_str().unwrap_or("");
            Ok(u.recording.as_ref().and_then(|a| a.meta.get(key)).map(|b| json!(tobii::files::Meta::encode_bytes(b))).unwrap_or(Value::Null))
        }
        ("POST", "/recorder!meta-insert") => {
            let Some(active) = u.recording.as_mut() else { return Ok(json!(false)) };
            let key = body[0].as_str().ok_or(400)?.to_owned();
            if body[1].is_null() {
                active.meta.remove(&key);
                return Ok(json!(true));
            }
            let bytes = tobii::files::Meta::decode(body[1].as_str().ok_or(400)?).map_err(|_| 400)?.into_bytes();
            active.meta.insert(key, bytes);
            Ok(json!(true))
        }
        ("POST", "/recorder!start") => {
            if recording {
                return Ok(json!(false));
            }
            let uuid = format!("5a5c3d2e-0000-4000-8000-{:012}", u.next_recording);
            u.next_recording += 1;
            u.recording = Some(Active { uuid: uuid.clone(), started: Instant::now(), name: String::new(), meta: BTreeMap::new() });
            emit.push(("/recorder:started", json!([uuid])));
            Ok(json!(true))
        }
        ("POST", "/recorder!stop") => {
            let Some(active) = u.recording.take() else { return Ok(json!(false)) };
            let folder = format!("20261019T12{:04}Z", u.next_recording);
            let duration = active.started.elapsed().as_secs_f64().max(1.0);
            let rec = make_recording(&active.uuid, &folder, &active.name, duration, u.gaze_overlay, active.meta);
            u.recordings.push(rec);
            emit.push(("/recorder:stopped", json!([folder])));
            emit.push(("/recordings:child-added", json!([active.uuid])));
            Ok(json!(true))
        }

        // ── Recordings ──────────────────────────────────────────────────────
        ("GET", "/recordings") => Ok(json!({
            "name": "recordings",
            "children": u.recordings.iter().map(|r| r.uuid.clone()).collect::<Vec<_>>(),
        })),
        ("POST", "/recordings!delete") => {
            let uuid = body[0].as_str().unwrap_or("");
            let before = u.recordings.len();
            u.recordings.retain(|r| r.uuid != uuid);
            let deleted = u.recordings.len() < before;
            if deleted {
                emit.push(("/recordings:child-removed", json!([uuid])));
            }
            Ok(json!(deleted))
        }

        // ── Live data, events, calibration ──────────────────────────────────
        ("POST", "/rudimentary!keepalive") => {
            s.last_keepalive = Some(Instant::now());
            Ok(json!(true))
        }
        ("POST", "/rudimentary!send-event") => {
            emit.push(("/rudimentary:event", json!([u.t(), {"tag": body[0], "object": body[1]}])));
            Ok(json!(true))
        }
        ("POST", "/calibrate!run") => {
            // Where the unit saw the calibration marker, as the real one
            // reports it on `calibrate:marker` while calibrating.
            emit.push(("/calibrate:marker", json!([u.t(), [8.0, -4.0, 600.0], [0.51, 0.49]])));
            Ok(json!(true))
        }
        // ── Network ─────────────────────────────────────────────────────────
        ("GET", "/network/wifi.state") => Ok(json!(u.wifi_state)),
        ("GET", "/network/wifi.state-reason") => Ok(json!("none")),
        ("GET", "/network/wifi.ipv4-address") => Ok(json!("192.168.75.51")),
        ("GET", "/network/wifi.ipv6-address") => Ok(json!("fe80::76fe:48ff:fe47:6988")),
        ("GET", "/network/wifi.active-configuration") => Ok(u.wifi_active.clone().map(Value::from).unwrap_or(Value::Null)),
        ("GET", "/network/wifi/configurations") => Ok(json!({"children": u.wifi_configs.iter().map(|c| c.0.clone()).collect::<Vec<_>>()})),
        ("GET", "/network/wifi/networks") => Ok(json!({"children": u.wifi_networks.iter().map(|n| n.0.clone()).collect::<Vec<_>>()})),
        ("POST", "/network/wifi!connect-network") => {
            let uuid = body[0].as_str().unwrap_or("");
            let Some(net) = u.wifi_networks.iter().find(|n| n.0 == uuid).cloned() else { return Ok(json!(false)) };
            if net.3 == "wpa-psk" && body[1].as_str().unwrap_or("").len() < 8 {
                return Ok(json!(false));
            }
            let config = format!("c0000000-0000-4000-8000-{:012}", u.wifi_configs.len() + 1);
            u.wifi_configs.push((config.clone(), net.1.clone(), net.1, false));
            u.wifi_active = Some(config);
            emit.push(("/network/wifi:state-change", json!(["connected", "none"])));
            Ok(json!(true))
        }
        ("POST", "/network/wifi!connect") => {
            let uuid = body[0].as_str().unwrap_or("").to_owned();
            if !u.wifi_configs.iter().any(|c| c.0 == uuid) {
                return Ok(json!(false));
            }
            u.wifi_active = Some(uuid);
            emit.push(("/network/wifi:state-change", json!(["connected", "none"])));
            Ok(json!(true))
        }
        ("POST", "/network/wifi!disconnect") => {
            u.wifi_active = None;
            u.wifi_state = "disconnected".into();
            emit.push(("/network/wifi:state-change", json!(["disconnected", "user-request"])));
            Ok(Value::Null)
        }
        ("GET", "/network/ethernet.state") => Ok(json!("connected")),
        ("GET", "/network/ethernet.state-reason") => Ok(json!("none")),
        ("GET", "/network/ethernet.ipv4-address") => Ok(json!("10.0.0.42")),
        ("GET", "/network/ethernet.ipv6-address") => Ok(json!("")),
        ("GET", "/network/ethernet.active-configuration") => Ok(u.ethernet_active.clone().map(Value::from).unwrap_or(Value::Null)),
        ("GET", "/network/ethernet/configurations") => Ok(json!({"children": u.ethernet_configs.iter().map(|c| c.0.clone()).collect::<Vec<_>>()})),
        ("POST", "/network/ethernet/configurations!find-by-id") => {
            let id = body[0].as_str().unwrap_or("");
            Ok(u.ethernet_configs.iter().find(|c| c.1 == id).map(|c| json!(c.0)).unwrap_or(Value::Null))
        }
        ("POST", "/network/ethernet!connect") => {
            let uuid = body[0].as_str().unwrap_or("").to_owned();
            if !u.ethernet_configs.iter().any(|c| c.0 == uuid) {
                return Ok(json!(false));
            }
            u.ethernet_active = Some(uuid);
            emit.push(("/network/ethernet:state-change", json!(["connected", "none"])));
            Ok(json!(true))
        }
        ("POST", "/network/ethernet!disconnect") => {
            u.ethernet_active = None;
            Ok(json!([]))
        }
        ("POST", "/network!reset") => {
            u.wifi_active = Some(u.wifi_configs[0].0.clone());
            u.wifi_configs.truncate(1);
            u.ethernet_active = Some(u.ethernet_configs[0].0.clone());
            Ok(Value::Null)
        }
        (m, p)
            if m == "GET"
                && (p.starts_with("/network/wifi/configurations/")
                    || p.starts_with("/network/wifi/networks/")
                    || p.starts_with("/network/ethernet/configurations/")) =>
        {
            let (node, member) = p.rsplit_once('.').ok_or(404)?;
            let uuid = node.rsplit('/').next().unwrap_or("");
            if let Some(c) = u.wifi_configs.iter().find(|c| c.0 == uuid) {
                return match member {
                    "id" => Ok(json!(c.1)),
                    "ssid-name" => Ok(json!(c.2)),
                    "access-point" => Ok(json!(c.3)),
                    _ => Err(404),
                };
            }
            if let Some(n) = u.wifi_networks.iter().find(|n| n.0 == uuid) {
                return match member {
                    "name" | "ssid-name" => Ok(json!(n.1)),
                    "ssid" => Ok(json!(n.1.as_bytes())),
                    "strength" => Ok(json!(n.2)),
                    "security" => Ok(json!(n.3)),
                    _ => Err(404),
                };
            }
            if let Some(c) = u.ethernet_configs.iter().find(|c| c.0 == uuid) {
                return match member {
                    "id" => Ok(json!(c.1)),
                    _ => Err(404),
                };
            }
            Err(404)
        }

        // ── System ──────────────────────────────────────────────────────────
        ("GET", "/system/battery.charging") => Ok(json!(false)),
        ("GET", "/system/battery.state") => Ok(json!("good")),
        ("GET", "/system/storage.card-state") => Ok(json!("available")),
        ("GET", "/system/storage.space-state") => Ok(json!("good")),
        ("GET", "/system.time") => Ok(json!(u.time_set.clone().unwrap_or_else(|| "2026-10-19T12:00:00.000Z".into()))),
        ("GET", "/system.ntp-is-enabled") => Ok(json!(u.ntp)),
        ("GET", "/system.ntp-is-synchronized") => Ok(json!(false)),
        ("POST", "/system!use-ntp") => {
            u.ntp = body[0].as_bool().ok_or(400)?;
            Ok(json!(true))
        }
        ("POST", "/system!set-time") => {
            if u.ntp {
                return Ok(json!(false)); // the clock is NTP's while NTP is on
            }
            u.time_set = Some(body[0].as_str().ok_or(400)?.to_owned());
            Ok(json!(true))
        }
        ("POST", "/system!set-timezone") => {
            u.timezone = body[0].as_str().ok_or(400)?.to_owned();
            Ok(json!(true))
        }
        ("POST", "/system/hwtests!run") => {
            u.hwtest_until = Some(Instant::now() + Duration::from_millis(600));
            // The real unit signals when the test ends; the mock says so at
            // once, which is all a subscriber can tell apart.
            emit.push(("/system/hwtests:done", json!([0])));
            Ok(json!(true))
        }
        ("GET", "/system/hwtests.running") => Ok(json!(u.hwtest_until.is_some_and(|t| Instant::now() < t))),
        ("GET", "/system/hwtests.result") => Ok(json!({"scenecamera": "ok", "eyecameras": "ok", "imu": "ok", "illuminators": "ok"})),
        ("GET", "/upgrade.in-progress") => Ok(json!(false)),

        // ── WebRTC signalling ───────────────────────────────────────────────
        ("POST", "/webrtc!create") => {
            let id = format!("w{:07}", u.webrtc_sessions.len() + 1);
            u.webrtc_sessions.push(id.clone());
            Ok(json!(id))
        }
        ("POST", "/webrtc!delete") => {
            let id = body[0].as_str().unwrap_or("");
            u.webrtc_sessions.retain(|s| s != id);
            Ok(json!(true))
        }
        (m, p) if p.starts_with("/webrtc/") => {
            let rest = &p["/webrtc/".len()..];
            let split = rest.find(['!', '.']).ok_or(404)?;
            let (id, member) = rest.split_at(split);
            if !u.webrtc_sessions.iter().any(|s| s == id) {
                return Err(404);
            }
            match (m, member) {
                ("POST", "!setup") => Ok(json!("v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\na=mid:scenevideo\r\nm=video 9 UDP/TLS/RTP/SAVPF 97\r\na=mid:eyesvideo\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\na=mid:gaze\r\n")),
                ("POST", "!start") => Ok(json!(body[0].as_str().is_some_and(|sdp| sdp.starts_with("v=0")))),
                ("POST", "!add-ice-candidate" | "!keepalive") => Ok(json!(true)),
                ("POST", ".stun-server" | ".iframe-stream") => Ok(json!(true)),
                _ => Err(404),
            }
        }

        ("POST", "/calibrate!calibrate") => Ok(json!(if body[0].as_bool() == Some(true) { "calibrated-with-marker" } else { "calibrated" })),
        ("POST", "/calibrate!emit-markers") => {
            emit.push(("/calibrate:marker", json!([u.t(), [0.0, 0.0, 600.0], [0.5, 0.5]])));
            Ok(json!(true))
        }
        _ => Err(404),
    }
}
