//! Tobii Pro Glasses 2: finding units, their REST API, and live data.
//!
//! Glasses 2 predate the Glasses 3 `g3api`. A recording unit serves a REST
//! API under `/api/` and streams live data over UDP:
//!
//! * **Discovery** — `{"type":"discover", …}` sent to `[ff02::1]:13006`
//!   on every interface; units answer with an `"identity"` message
//!   naming their id, name, version and address.
//! * **REST** — JSON over HTTP: `/api/system/status`, `/api/system/conf`,
//!   and the entities `projects`, `participants`, `calibrations`,
//!   `recordings` with their `start`, `stop`, `pause` and `status`
//!   operations; `/api/events` to log an event into the recording.
//! * **Live data** — UDP to the unit's live-control port (49152 by
//!   default, `sys_livectrl_port`): a `{"op":"start","type":"live.data.unicast","key":…}`
//!   message, repeated as a keepalive, is answered by one JSON datagram per
//!   value — `{"ts":…,"s":0,"gp":[x,y]}` for the gaze point, `gp3`, `gd`,
//!   `pc`, `pd` per eye, `gy`, `ac`, `ets`/`type`/`tag` for events.
//!
//! [`G2Client::live`] merges those datagrams into the same
//! [`G3Event::Gaze`] / [`G3Event::Imu`] / [`G3Event::Event`] values the
//! Glasses 3 client produces, so code reading one reads the other.
//!
//! None of this has been run against a real unit yet: try it with
//! `RUST_LOG=tobii=debug` first.

use std::net::{IpAddr, Ipv6Addr, SocketAddr, SocketAddrV6};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use hyper::Method;
use log::{debug, info};
use serde_json::{json, Value};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use crate::types::{EyeData, G3Event, GazeSample, ImuSample, SyncPortSample, UserEvent};

/// Where units listen for discovery, and answer from.
pub const DISCOVERY_PORT: u16 = 13006;
/// The live-control port when the unit's configuration does not say.
pub const DEFAULT_LIVE_PORT: u16 = 49152;
const DISCOVERY_GROUP: Ipv6Addr = Ipv6Addr::new(0xff02, 0, 0, 0, 0, 0, 0, 1);

/// A unit that answered discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct G2Device {
    /// The unit's id, e.g. `TG02B-080104922041`.
    pub id: String,
    pub name: Option<String>,
    /// Firmware version.
    pub version: Option<String>,
    /// Where its HTTP API is.
    pub address: SocketAddr,
    /// Its IPv4 address as it reports it, when it has one.
    pub ipv4: Option<String>,
    /// The interface it answered on, as it names it.
    pub interface: Option<String>,
}

/// Read one discovery datagram: `None` unless it is an `"identity"` reply.
/// `from` is where it came from — the API is at that address (on `port`,
/// 80 by default), with its interface scope kept for link-local IPv6.
pub fn parse_identity(datagram: &[u8], from: SocketAddr) -> Option<G2Device> {
    let v: Value = serde_json::from_slice(datagram).ok()?;
    if v.get("type")?.as_str()? != "identity" {
        return None;
    }
    let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_owned);
    let port = v.get("port").and_then(Value::as_u64).filter(|&p| p > 0 && p < 65536).unwrap_or(80) as u16;
    let mut address = from;
    address.set_port(port);
    Some(G2Device { id: s("id")?, name: s("name"), version: s("version"), address, ipv4: s("ipv4"), interface: s("interface") })
}

/// The discovery request, as the controller words it.
pub fn discovery_message(counter: u64) -> String {
    let host = std::env::var("HOSTNAME").or_else(|_| std::env::var("COMPUTERNAME")).unwrap_or_else(|_| "tobii".into());
    json!({
        "type": "discover",
        "date": crate::system::now_rfc3339(),
        "origin": "tobii",
        "host": host,
        "counter": counter,
    })
    .to_string()
}

/// Ask every interface for Glasses 2 units for `window`, re-asking every
/// second as the controller does. Units are listed once each, by id.
pub async fn discover(window: Duration) -> Result<Vec<G2Device>> {
    let socket = discovery_socket()?;
    let interfaces = crate::mdns::interfaces();
    let mut found: Vec<G2Device> = Vec::new();
    let deadline = tokio::time::Instant::now() + window;
    let mut counter = 0u64;
    let mut buf = vec![0u8; 4096];
    while tokio::time::Instant::now() < deadline {
        let msg = discovery_message(counter);
        counter += 1;
        for (name, index) in &interfaces {
            let to = SocketAddr::V6(SocketAddrV6::new(DISCOVERY_GROUP, DISCOVERY_PORT, 0, *index));
            if let Err(e) = socket.send_to(msg.as_bytes(), to).await {
                debug!("g2 discovery on {name}: {e}");
            }
        }
        let round = (tokio::time::Instant::now() + Duration::from_secs(1)).min(deadline);
        while let Ok(Ok((n, from))) = tokio::time::timeout_at(round, socket.recv_from(&mut buf)).await {
            if let Some(d) = parse_identity(&buf[..n], from) {
                if !found.iter().any(|f| f.id == d.id) {
                    info!("g2 discovery: {} at {}", d.id, d.address);
                    found.push(d);
                }
            }
        }
    }
    Ok(found)
}

fn discovery_socket() -> Result<UdpSocket> {
    use socket2::{Domain, Protocol, Socket, Type};
    let s = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP))?;
    s.set_reuse_address(true)?;
    #[cfg(unix)]
    let _ = s.set_reuse_port(true);
    s.set_only_v6(true)?;
    // Replies go to the discovery port, as the controller listens there;
    // when something else holds it, an ephemeral port still gets the
    // replies units send back to the sender.
    let bound = s.bind(&SocketAddr::from((Ipv6Addr::UNSPECIFIED, DISCOVERY_PORT)).into());
    if let Err(e) = bound {
        debug!("g2 discovery: port {DISCOVERY_PORT} taken ({e}); using an ephemeral port");
        s.bind(&SocketAddr::from((Ipv6Addr::UNSPECIFIED, 0)).into())?;
    }
    for (_, index) in crate::mdns::interfaces() {
        let _ = s.join_multicast_v6(&DISCOVERY_GROUP, index);
    }
    s.set_nonblocking(true)?;
    Ok(UdpSocket::from_std(s.into())?)
}

/// Resolve `192.168.71.50`, `[fe80::1%en0]:80`, `host.local`, …
pub async fn resolve(host: &str) -> Result<SocketAddr> {
    if let Ok(a) = host.parse::<SocketAddr>() {
        return Ok(a);
    }
    if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
        return Ok(SocketAddr::new(ip, 80));
    }
    let with_port = if host.contains(':') { host.to_owned() } else { format!("{host}:80") };
    let mut found = tokio::net::lookup_host(with_port.as_str()).await.with_context(|| format!("resolving {host}"))?;
    found.next().ok_or_else(|| anyhow!("{host}: no address"))
}

/// What `/api/system/status` says, the parts most programs want, with the
/// whole reply in `raw`.
#[derive(Debug, Clone)]
pub struct G2Status {
    pub serial: Option<String>,
    pub name: Option<String>,
    pub version: Option<String>,
    /// `0.0`–`1.0`.
    pub battery_level: Option<f64>,
    /// Seconds.
    pub battery_remaining: Option<f64>,
    /// Bytes free on the SD card.
    pub storage_free: Option<u64>,
    /// `recording`, `paused`, `stopped`, … when a recording is open.
    pub recording_state: Option<String>,
    pub raw: Value,
}

fn seconds(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64(),
        // "hh:mm:ss[.fff]".
        Value::String(s) => {
            let parts: Vec<f64> = s.split(':').filter_map(|p| p.parse().ok()).collect();
            (parts.len() == 3).then(|| parts[0] * 3600.0 + parts[1] * 60.0 + parts[2])
        }
        _ => None,
    }
}

impl G2Status {
    pub fn from_json(raw: Value) -> Self {
        let s = |p: &str| raw.pointer(p).and_then(Value::as_str).map(str::to_owned);
        let level = raw.pointer("/sys_battery/level").and_then(Value::as_f64);
        Self {
            serial: s("/sys_serial"),
            name: s("/sys_name"),
            version: s("/sys_version"),
            // Percent on the wire.
            battery_level: level.map(|l| if l > 1.0 { l / 100.0 } else { l }),
            battery_remaining: seconds(raw.pointer("/sys_battery/remaining_time")),
            storage_free: raw.pointer("/sys_storage/remaining").and_then(Value::as_u64),
            recording_state: s("/sys_recording/rec_state"),
            raw,
        }
    }
}

/// Which way a recording or calibration is going — the `*_state` strings.
pub fn state_of(entity: &Value, key: &str) -> Option<String> {
    entity.get(key).and_then(Value::as_str).map(str::to_ascii_lowercase)
}

/// A Glasses 2 unit's REST API.
#[derive(Debug, Clone)]
pub struct G2Client {
    pub address: SocketAddr,
}

impl G2Client {
    pub fn new(address: SocketAddr) -> Self {
        Self { address }
    }

    /// By address or host name; port 80 unless given.
    pub async fn connect_host(host: &str) -> Result<Self> {
        let c = Self::new(resolve(host).await?);
        c.status().await.with_context(|| format!("{host} does not answer as a Glasses 2 unit"))?;
        Ok(c)
    }

    /// The first unit discovery finds within `window`.
    pub async fn discover_first(window: Duration) -> Result<Self> {
        let found = discover(window).await?;
        let d = found.into_iter().next().ok_or_else(|| anyhow!("no Glasses 2 unit answered within {} s", window.as_secs()))?;
        Ok(Self::new(d.address))
    }

    pub async fn get(&self, path: &str) -> Result<Value> {
        crate::http::json(self.address, Method::GET, path, None).await
    }

    pub async fn post(&self, path: &str, body: Option<Value>) -> Result<Value> {
        crate::http::json(self.address, Method::POST, path, body.as_ref()).await
    }

    pub async fn delete(&self, path: &str) -> Result<Value> {
        crate::http::json(self.address, Method::DELETE, path, None).await
    }

    pub async fn status(&self) -> Result<G2Status> {
        Ok(G2Status::from_json(self.get("/api/system/status").await?))
    }

    /// `/api/system/conf`: frequencies, presets, network, the live port.
    pub async fn configuration(&self) -> Result<Value> {
        self.get("/api/system/conf").await
    }

    /// Change configuration keys, e.g. `{"sys_et_freq": 100}`.
    pub async fn configure(&self, changes: Value) -> Result<Value> {
        self.post("/api/system/conf", Some(changes)).await
    }

    /// Make the unit blink its lights.
    pub async fn identify(&self) -> Result<()> {
        self.get("/api/identify").await.map(drop)
    }

    // ── Projects, participants, calibration, recording ───────────────────────

    pub async fn projects(&self) -> Result<Vec<Value>> {
        array(self.get("/api/projects").await?)
    }

    /// A new project, named when `name` is given. Returns its id.
    pub async fn create_project(&self, name: Option<&str>) -> Result<String> {
        let body = name.map(|n| json!({ "pr_info": { "Name": n } }));
        id_of(&self.post("/api/projects", body).await?, "pr_id")
    }

    pub async fn participants(&self, project: &str) -> Result<Vec<Value>> {
        array(self.get(&format!("/api/projects/{project}/participants")).await?)
    }

    pub async fn create_participant(&self, project: &str, name: Option<&str>) -> Result<String> {
        let mut body = json!({ "pa_project": project });
        if let Some(n) = name {
            body["pa_info"] = json!({ "Name": n });
        }
        id_of(&self.post("/api/participants", Some(body)).await?, "pa_id")
    }

    /// Calibrate: create a calibration for `participant`, start it, and
    /// wait for it to finish, up to `timeout`. The wearer looks at the
    /// calibration card's centre meanwhile. Returns the final state —
    /// `calibrated` or `failed`.
    pub async fn calibrate(&self, participant: &str, timeout: Duration) -> Result<String> {
        let id = id_of(&self.post("/api/calibrations", Some(json!({ "ca_participant": participant, "ca_type": "default" }))).await?, "ca_id")?;
        self.post(&format!("/api/calibrations/{id}/start"), None).await?;
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let status = self.get(&format!("/api/calibrations/{id}/status")).await?;
            match state_of(&status, "ca_state").as_deref() {
                Some(s @ ("calibrated" | "failed" | "stale")) => return Ok(s.to_owned()),
                _ if tokio::time::Instant::now() >= deadline => bail!("calibration {id} did not finish within {} s", timeout.as_secs()),
                _ => tokio::time::sleep(Duration::from_millis(500)).await,
            }
        }
    }

    pub async fn recordings(&self, project: &str) -> Result<Vec<Value>> {
        array(self.get(&format!("/api/projects/{project}/recordings")).await?)
    }

    /// A new recording for `participant` (not started). Returns its id.
    pub async fn create_recording(&self, participant: &str, name: Option<&str>) -> Result<String> {
        let mut body = json!({ "rec_participant": participant });
        if let Some(n) = name {
            body["rec_info"] = json!({ "Name": n });
        }
        id_of(&self.post("/api/recordings", Some(body)).await?, "rec_id")
    }

    pub async fn start_recording(&self, recording: &str) -> Result<()> {
        self.post(&format!("/api/recordings/{recording}/start"), None).await.map(drop)
    }

    pub async fn pause_recording(&self, recording: &str) -> Result<()> {
        self.post(&format!("/api/recordings/{recording}/pause"), None).await.map(drop)
    }

    pub async fn stop_recording(&self, recording: &str) -> Result<()> {
        self.post(&format!("/api/recordings/{recording}/stop"), None).await.map(drop)
    }

    /// `rec_state` and length of a recording.
    pub async fn recording_status(&self, recording: &str) -> Result<Value> {
        self.get(&format!("/api/recordings/{recording}/status")).await
    }

    pub async fn delete_recording(&self, recording: &str) -> Result<()> {
        self.delete(&format!("/api/recordings/{recording}")).await.map(drop)
    }

    /// Log an event into the recording in progress (it lands in
    /// `et.tslv.gz` as a logged event). `ets` is the event's own time, in
    /// microseconds on any clock you like.
    pub async fn send_event(&self, kind: &str, tag: &str, ets: i64) -> Result<()> {
        self.post("/api/events", Some(json!({ "ets": ets, "type": kind, "tag": tag }))).await.map(drop)
    }

    // ── Live data ─────────────────────────────────────────────────────────────

    /// Where live data and video come from — the live-control port — and
    /// how often to keep them alive, from the unit's configuration.
    pub async fn live_address(&self) -> Result<(SocketAddr, Duration)> {
        let conf = self.configuration().await.unwrap_or(Value::Null);
        let port = conf.get("sys_livectrl_port").and_then(Value::as_u64).filter(|&p| p > 0 && p < 65536).unwrap_or(u64::from(DEFAULT_LIVE_PORT)) as u16;
        let keepalive = keepalive_interval(conf.get("sys_livectrl_ka").and_then(Value::as_f64));
        let mut to = self.address;
        to.set_port(port);
        Ok((to, keepalive))
    }

    /// Stream live gaze, IMU and events until the handle is dropped.
    pub async fn live(&self) -> Result<(mpsc::Receiver<G3Event>, LiveHandle)> {
        let (to, keepalive) = self.live_address().await?;
        live_stream(to, keepalive).await
    }

    /// The live scene video, decoded on a background thread — the same
    /// [`crate::live::LiveVideo`] the Glasses 3 RTSP stream uses.
    #[cfg(feature = "video")]
    pub async fn live_video(&self) -> Result<crate::live::LiveVideo> {
        let (to, keepalive) = self.live_address().await?;
        let stream = tokio::task::spawn_blocking(move || crate::live::G2VideoStream::connect(to, keepalive)).await??;
        crate::live::LiveVideo::from_source(stream)
    }
}

fn array(v: Value) -> Result<Vec<Value>> {
    match v {
        Value::Array(a) => Ok(a),
        Value::Null => Ok(vec![]),
        other => bail!("expected a list, got {other}"),
    }
}

fn id_of(v: &Value, key: &str) -> Result<String> {
    v.get(key).and_then(Value::as_str).map(str::to_owned).ok_or_else(|| anyhow!("the unit's reply has no {key}: {v}"))
}

/// The configuration's keepalive interval. The controller reads it as
/// milliseconds; very small values are taken as seconds (a unit would not
/// ask for keepalives every 5 ms), and the result is kept between a quarter
/// of a second and five seconds.
fn keepalive_interval(conf: Option<f64>) -> Duration {
    let Some(v) = conf.filter(|v| v.is_finite() && *v > 0.0) else { return Duration::from_secs(1) };
    let ms = if v < 50.0 { v * 1000.0 } else { v };
    Duration::from_millis(ms.clamp(250.0, 5000.0) as u64)
}

/// The live stream's handle: dropping it stops the stream.
pub struct LiveHandle {
    stop: Arc<AtomicBool>,
}

impl LiveHandle {
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

impl Drop for LiveHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The live-data session to a unit's live-control address.
pub async fn live_stream(to: SocketAddr, keepalive: Duration) -> Result<(mpsc::Receiver<G3Event>, LiveHandle)> {
    let local: SocketAddr = if to.is_ipv6() { (Ipv6Addr::UNSPECIFIED, 0).into() } else { ([0, 0, 0, 0], 0).into() };
    let socket = Arc::new(UdpSocket::bind(local).await?);
    socket.connect(to).await.with_context(|| format!("live data to {to}"))?;
    let key = crate::user_events::new_event_id();
    let start = json!({ "op": "start", "type": "live.data.unicast", "key": key }).to_string();
    let stop_msg = json!({ "op": "stop", "type": "live.data.unicast", "key": key }).to_string();
    socket.send(start.as_bytes()).await?;
    let (tx, rx) = mpsc::channel(1024);
    let stop = Arc::new(AtomicBool::new(false));

    // Keepalive, and the stop message at the end.
    {
        let (socket, stop) = (Arc::clone(&socket), Arc::clone(&stop));
        tokio::spawn(async move {
            while !stop.load(Ordering::SeqCst) {
                tokio::time::sleep(keepalive).await;
                if socket.send(start.as_bytes()).await.is_err() {
                    break;
                }
            }
            let _ = socket.send(stop_msg.as_bytes()).await;
        });
    }
    // Datagrams → events.
    {
        let stop = Arc::clone(&stop);
        tokio::spawn(async move {
            let mut buf = vec![0u8; 8192];
            let mut merger = LiveMerger::default();
            let _ = tx.send(G3Event::Connected(to.to_string())).await;
            while !stop.load(Ordering::SeqCst) {
                let n = match tokio::time::timeout(Duration::from_millis(500), socket.recv(&mut buf)).await {
                    Ok(Ok(n)) => n,
                    Ok(Err(e)) => {
                        debug!("g2 live: {e}");
                        break;
                    }
                    Err(_) => continue,
                };
                let Ok(v) = serde_json::from_slice::<Value>(&buf[..n]) else {
                    debug!("g2 live: not JSON: {}", String::from_utf8_lossy(&buf[..n]));
                    continue;
                };
                for event in merger.push(&v) {
                    if tx.send(event).await.is_err() {
                        return;
                    }
                }
            }
            if let Some(e) = merger.flush() {
                let _ = tx.send(e).await;
            }
            let _ = tx.send(G3Event::Disconnected).await;
        });
    }
    Ok((rx, LiveHandle { stop }))
}

/// Glasses 2's live video clock: maps a frame's 90 kHz presentation time
/// to the unit's clock (seconds, as gaze `timestamp`s), from the `pts`
/// datagrams the unit sends alongside the video. PTS wrap at 2³³; a frame
/// is placed against the nearest pairing at or before it.
#[derive(Debug, Clone, Default)]
pub struct VideoClock {
    /// (pts, device seconds), in arrival order; a few seconds' worth.
    pairs: std::collections::VecDeque<(i64, f64)>,
}

const PTS_WRAP: i64 = 1 << 33;

impl VideoClock {
    /// Feed a [`G3Event::VideoSync`]; other events are ignored.
    pub fn observe(&mut self, event: &G3Event) {
        if let G3Event::VideoSync { timestamp, pts: Some(pts), .. } = event {
            self.push(*pts, *timestamp);
        }
    }

    pub fn push(&mut self, pts: i64, timestamp: f64) {
        self.pairs.push_back((pts.rem_euclid(PTS_WRAP), timestamp));
        while self.pairs.len() > 256 {
            self.pairs.pop_front();
        }
    }

    /// The unit's time for a frame with presentation time `pts` (unwrapped
    /// or not), or `None` before any pairing has arrived.
    pub fn device_time(&self, pts: i64) -> Option<f64> {
        let p = pts.rem_euclid(PTS_WRAP);
        // Signed distance on the 33-bit circle.
        let diff = |a: i64, b: i64| {
            let d = (a - b).rem_euclid(PTS_WRAP);
            if d > PTS_WRAP / 2 {
                d - PTS_WRAP
            } else {
                d
            }
        };
        // Newest first, so of equally near pairings the latest wins.
        let best = self.pairs.iter().rev().min_by_key(|(q, _)| {
            let d = diff(p, *q);
            // At or before the frame first, then the nearest after.
            if d >= 0 {
                d
            } else {
                PTS_WRAP + -d
            }
        })?;
        Some(best.1 + diff(p, best.0) as f64 / 90_000.0)
    }
}

/// Merges Glasses 2 live datagrams — one value each — into samples: the
/// gaze values sharing a `ts` make one [`GazeSample`].
#[derive(Default)]
pub struct LiveMerger {
    current: Option<(i64, GazeSample)>,
}

fn arr<const N: usize>(v: &Value, key: &str) -> Option<[f64; N]> {
    let a = v.get(key)?.as_array()?;
    if a.len() != N {
        return None;
    }
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64()?;
    }
    Some(out)
}

impl LiveMerger {
    /// Feed one datagram; returns the events it completes.
    pub fn push(&mut self, v: &Value) -> Vec<G3Event> {
        let mut out = Vec::new();
        let Some(ts) = v.get("ts").and_then(Value::as_i64) else { return out };
        let t = Some(ts as f64 / 1e6);
        let valid = v.get("s").and_then(Value::as_i64).unwrap_or(0) == 0;
        let gaze_key = ["gp", "gp3", "gd", "pc", "pd"].iter().find(|k| v.get(**k).is_some());
        if let Some(key) = gaze_key {
            if self.current.as_ref().is_some_and(|(cts, _)| *cts != ts) {
                out.extend(self.flush());
            }
            let (_, s) = self.current.get_or_insert_with(|| (ts, GazeSample { timestamp: t, ..Default::default() }));
            match *key {
                "gp" => s.gaze2d = arr::<2>(v, "gp").filter(|_| valid),
                "gp3" => s.gaze3d = arr::<3>(v, "gp3").filter(|_| valid),
                k => {
                    let eye: Option<&mut EyeData> = match v.get("eye").and_then(Value::as_str) {
                        Some("left") => Some(&mut s.left),
                        Some("right") => Some(&mut s.right),
                        _ => None,
                    };
                    if let Some(e) = eye {
                        match k {
                            "gd" => e.gaze_direction = arr::<3>(v, "gd").filter(|_| valid),
                            "pc" => e.gaze_origin = arr::<3>(v, "pc").filter(|_| valid),
                            _ => e.pupil_diameter = v.get("pd").and_then(Value::as_f64).filter(|_| valid),
                        }
                    }
                }
            }
            return out;
        }
        if v.get("gy").is_some() || v.get("ac").is_some() {
            out.push(G3Event::Imu(ImuSample {
                timestamp: t,
                gyroscope: arr::<3>(v, "gy").filter(|_| valid),
                accelerometer: arr::<3>(v, "ac").filter(|_| valid),
                magnetometer: None,
            }));
        } else if v.get("ets").is_some() || v.get("tag").is_some() {
            out.push(G3Event::Event(UserEvent {
                timestamp: t,
                tag: v.get("tag").and_then(Value::as_str).unwrap_or_default().to_owned(),
                object: json!({ "type": v.get("type").cloned().unwrap_or(Value::Null), "ets": v.get("ets").cloned().unwrap_or(Value::Null) }),
            }));
        } else if v.get("marker2d").is_some() || v.get("marker3d").is_some() {
            // The calibration card, seen by the scene camera while the unit
            // calibrates.
            out.push(G3Event::CalibrationMarker(crate::system::CalibrationMarker {
                timestamp: t,
                position2d: arr::<2>(v, "marker2d").filter(|_| valid),
                position3d: arr::<3>(v, "marker3d").filter(|_| valid),
            }));
        } else if v.get("pts").is_some() || v.get("vts").is_some() {
            if valid {
                out.push(G3Event::VideoSync {
                    timestamp: ts as f64 / 1e6,
                    pts: v.get("pts").and_then(Value::as_i64),
                    vts: v.get("vts").and_then(Value::as_i64),
                });
            }
        } else if let Some(sig) = v.get("sig").and_then(Value::as_i64) {
            out.push(G3Event::SyncPort(SyncPortSample {
                timestamp: t,
                direction: v.get("dir").and_then(Value::as_str).unwrap_or("in").to_owned(),
                value: i64::from(sig != 0),
            }));
        }
        out
    }

    /// The gaze sample being collected, if any.
    pub fn flush(&mut self) -> Option<G3Event> {
        self.current.take().map(|(_, s)| G3Event::Gaze(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_replies_are_read_and_others_ignored() {
        let from: SocketAddr = "[fe80::1%4]:13006".parse().unwrap();
        let d = parse_identity(
            br#"{"type":"identity","id":"TG02B-080104922041","name":"lab","version":"1.25.6","ipv4":"192.168.71.50","port":80,"interface":"eth0"}"#,
            from,
        )
        .unwrap();
        assert_eq!(d.id, "TG02B-080104922041");
        assert_eq!(d.address.to_string(), "[fe80::1%4]:80", "scope kept, API port");
        assert!(parse_identity(br#"{"type":"discover","id":"x"}"#, from).is_none());
        assert!(parse_identity(b"not json", from).is_none());
    }

    #[test]
    fn live_datagrams_merge_by_timestamp() {
        let mut m = LiveMerger::default();
        let feed = |m: &mut LiveMerger, s: &str| m.push(&serde_json::from_str(s).unwrap());
        assert!(feed(&mut m, r#"{"ts":1000000,"s":0,"gp":[0.25,0.75]}"#).is_empty());
        assert!(feed(&mut m, r#"{"ts":1000000,"s":0,"eye":"left","pd":3.5}"#).is_empty());
        assert!(feed(&mut m, r#"{"ts":1000000,"s":1,"eye":"right","pd":9.9}"#).is_empty());
        // The next timestamp completes the sample.
        let out = feed(&mut m, r#"{"ts":1020000,"s":0,"gp":[0.5,0.5]}"#);
        let [G3Event::Gaze(g)] = &out[..] else { panic!("{out:?}") };
        assert_eq!(g.timestamp, Some(1.0));
        assert_eq!(g.gaze2d, Some([0.25, 0.75]));
        assert_eq!(g.left.pupil_diameter, Some(3.5));
        assert_eq!(g.right.pupil_diameter, None, "status 1 is invalid");
        // IMU and events pass straight through.
        let out = feed(&mut m, r#"{"ts":1020500,"s":0,"gy":[1.0,2.0,3.0]}"#);
        assert!(matches!(&out[..], [G3Event::Imu(ImuSample { gyroscope: Some([1.0, 2.0, 3.0]), .. })]));
        let marker = feed(&mut m, r#"{"ts":1015000,"s":0,"marker2d":[0.5,0.4],"marker3d":[1.0,2.0,600.0]}"#);
        assert!(matches!(&marker[..], [G3Event::CalibrationMarker(c)] if c.position2d == Some([0.5, 0.4]) && c.position3d == Some([1.0, 2.0, 600.0])));
        let sync = feed(&mut m, r#"{"ts":1016000,"s":0,"pts":90000}"#);
        let mut clock = VideoClock::default();
        clock.observe(&sync[0]);
        assert_eq!(clock.device_time(90_000 + 4500), Some(1.016 + 0.05));
        let out = feed(&mut m, r#"{"ts":1021000,"s":0,"ets":5,"type":"marker","tag":"door"}"#);
        assert!(matches!(&out[..], [G3Event::Event(UserEvent { tag, .. })] if tag == "door"));
        assert!(matches!(m.flush(), Some(G3Event::Gaze(_))));
    }

    #[test]
    fn keepalive_interval_is_sane() {
        assert_eq!(keepalive_interval(None), Duration::from_secs(1));
        assert_eq!(keepalive_interval(Some(2000.0)), Duration::from_secs(2));
        assert_eq!(keepalive_interval(Some(5.0)), Duration::from_secs(5), "small values are seconds");
        assert_eq!(keepalive_interval(Some(10.0)), Duration::from_secs(5), "clamped");
    }

    #[test]
    fn status_reads_battery_and_storage() {
        let s = G2Status::from_json(json!({
            "sys_serial": "TG02B-1", "sys_battery": {"level": 80, "remaining_time": "01:30:00"},
            "sys_storage": {"remaining": 12345}, "sys_recording": {"rec_state": "recording"}
        }));
        assert_eq!(s.battery_level, Some(0.8));
        assert_eq!(s.battery_remaining, Some(5400.0));
        assert_eq!(s.storage_free, Some(12345));
        assert_eq!(s.recording_state.as_deref(), Some("recording"));
    }
}
