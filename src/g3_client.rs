//! Discovering, connecting to, and talking to Glasses 3 units.
//!
//! [`G3Client`] finds units ([`G3Client::scan_all`]) and connects to one
//! ([`G3Client::connect_to`]), returning an event receiver and a
//! [`G3Handle`]. The handle is the command side — start streaming, read and
//! set properties, start a recording — and is cheap to clone.
//!
//! # What a connection runs
//!
//! * A **reader** task that routes responses to the request waiting for them,
//!   and turns signal emissions into [`G3Event`]s.
//! * A **writer** task that owns the socket's write half, so any number of
//!   handles can send concurrently.
//! * A **liveness** task that reads the battery level every few seconds. A
//!   unit that stops answering is treated as gone, which notices a pulled
//!   cable long before TCP would.
//! * Once [`G3Handle::start`] is called, a **keepalive** task. The
//!   `rudimentary` signals stop flowing a few seconds after the last
//!   `rudimentary!keepalive`, so the call is repeated for as long as
//!   streaming is wanted.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv6Addr, SocketAddr, SocketAddrV6};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use futures_util::{SinkExt, StreamExt};
use log::{debug, info, warn};
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;

use crate::mdns;
use crate::parse::{parse_event, parse_gaze, parse_imu, parse_sync_port, single_value};
use crate::protocol::{
    decode_incoming, encode_request, normalize_path, paths, ApiError, Incoming, Method, CONTROL_SIGNALS, HTTP_PORT, STREAM_SIGNALS, WEBSOCKET_PATH,
    WEBSOCKET_PROTOCOL,
};
use crate::types::{BatteryStatus, DeviceInfo, G3Event};

/// How often the liveness task polls the battery.
const LIVENESS_INTERVAL: Duration = Duration::from_secs(3);

/// Missed liveness polls in a row before the unit counts as gone.
const LIVENESS_MISSES: u32 = 2;

/// How often `rudimentary!keepalive` is sent while streaming.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(3);

/// Capacity of the event channel. Gaze and IMU together are ~150 events a
/// second, so this is several seconds of slack for a consumer that stalls.
const EVENT_CHANNEL_CAPACITY: usize = 1024;

// ── G3Device ──────────────────────────────────────────────────────────────────

/// A Glasses 3 recording unit, found by [`G3Client::scan_all`] or named by
/// [`G3Device::from_host`].
#[derive(Clone, Debug)]
pub struct G3Device {
    /// The unit's name — its recording unit serial, e.g.
    /// `TG03B-080200005381`, when found by a scan; the host as given, when
    /// named directly.
    pub name: String,
    /// Every address the unit was heard on, best first: routable IPv4, then
    /// link-local IPv4, then IPv6. A connection tries them in order.
    pub addresses: Vec<SocketAddr>,
    /// The local interface each address was heard on (parallel to
    /// `addresses`). Empty for a device named by host.
    pub interfaces: Vec<String>,
}

impl G3Device {
    /// A device named by address or host name rather than found by a scan.
    ///
    /// Accepts what a person would type:
    ///
    /// * `192.168.75.51`, or `192.168.75.51:8080` for a non-default port
    /// * `TG03B-080200005381.local` — the operating system's own mDNS
    ///   resolver is used
    /// * `fe80::76fe:48ff:fe47:6988%en0`, or `[fe80::…%en0]:80` — the
    ///   interface may be named or numbered
    pub async fn from_host(host: &str) -> Result<Self> {
        let host = host.trim();
        let addresses = resolve_host(host).await?;
        Ok(Self { name: host.to_owned(), addresses, interfaces: vec![] })
    }

    /// The address a connection tries first, for display.
    pub fn primary_address(&self) -> Option<SocketAddr> {
        self.addresses.first().copied()
    }

    fn from_sightings(name: String, mut sightings: Vec<mdns::Sighting>) -> Self {
        sightings.sort_by_key(|s| address_rank(&s.addr));
        Self { name, addresses: sightings.iter().map(|s| s.addr).collect(), interfaces: sightings.into_iter().map(|s| s.interface).collect() }
    }
}

/// Lower is tried first.
fn address_rank(addr: &SocketAddr) -> u8 {
    match addr.ip() {
        IpAddr::V4(ip) if !ip.is_link_local() => 0,
        IpAddr::V4(_) => 1,
        IpAddr::V6(ip) if (ip.segments()[0] & 0xffc0) != 0xfe80 => 2,
        IpAddr::V6(_) => 3,
    }
}

/// Look up an interface's index by name, for `fe80::…%en0`.
fn interface_index(name: &str) -> Option<u32> {
    if let Ok(n) = name.parse() {
        return Some(n);
    }
    mdns::interfaces().into_iter().find(|(n, _)| n == name).map(|(_, index)| index)
}

async fn resolve_host(host: &str) -> Result<Vec<SocketAddr>> {
    if let Ok(addr) = host.parse::<SocketAddr>() {
        return Ok(vec![addr]);
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(vec![SocketAddr::new(ip, HTTP_PORT)]);
    }

    // `fe80::1%en0`, bare or bracketed with a port. The standard parser takes
    // numeric scopes only.
    let (bare, port) = match host.strip_prefix('[').and_then(|h| h.split_once(']')) {
        Some((inside, rest)) => {
            let port = match rest.strip_prefix(':') {
                Some(p) => p.parse().with_context(|| format!("bad port in {host:?}"))?,
                None => HTTP_PORT,
            };
            (inside, port)
        }
        None => (host, HTTP_PORT),
    };
    if let Some((ip, scope)) = bare.split_once('%') {
        if let Ok(ip) = ip.parse::<Ipv6Addr>() {
            let scope_id = interface_index(scope).ok_or_else(|| anyhow!("no network interface named {scope:?}"))?;
            return Ok(vec![SocketAddr::V6(SocketAddrV6::new(ip, port, 0, scope_id))]);
        }
    }

    // A name. `host:port` is tried as given first, then with the default port.
    let lookup = match tokio::net::lookup_host(host).await {
        Ok(found) => found.collect::<Vec<_>>(),
        Err(_) => tokio::net::lookup_host((host, HTTP_PORT)).await.with_context(|| format!("could not resolve {host:?}"))?.collect(),
    };
    if lookup.is_empty() {
        bail!("{host:?} resolved to no addresses");
    }
    let mut lookup = lookup;
    lookup.sort_by_key(address_rank);
    Ok(lookup)
}

// ── G3ClientConfig ────────────────────────────────────────────────────────────

/// Configuration for [`G3Client`].
#[derive(Debug, Clone)]
pub struct G3ClientConfig {
    /// How long a scan listens for answers, in seconds. Units answer within
    /// milliseconds, so this is mostly time for the slowest interface.
    /// Default: `3`.
    pub scan_timeout_secs: u64,
    /// Only report units whose name starts with this. Every Glasses 3 unit is
    /// named `TG03B-<serial>`, so the default, empty, matches all of them.
    pub name_prefix: String,
    /// Deadline for opening the WebSocket, per address tried. Default: `5`.
    pub connect_timeout_secs: u64,
    /// Deadline for one request's response. Default: `10`.
    pub request_timeout_secs: u64,
}

impl Default for G3ClientConfig {
    fn default() -> Self {
        Self { scan_timeout_secs: 3, name_prefix: String::new(), connect_timeout_secs: 5, request_timeout_secs: 10 }
    }
}

// ── G3Client ──────────────────────────────────────────────────────────────────

/// The environment variable [`G3Client::connect`] takes a unit's address
/// from, instead of scanning for one.
pub const HOST_ENV: &str = "TOBII_HOST";

/// Client for Tobii Pro Glasses 3.
pub struct G3Client {
    config: G3ClientConfig,
}

impl G3Client {
    pub fn new(config: G3ClientConfig) -> Self {
        Self { config }
    }

    /// Scan the local network for every Glasses 3 unit, for
    /// `config.scan_timeout_secs`.
    pub async fn scan_all(&self) -> Result<Vec<G3Device>> {
        self.scan(false).await
    }

    async fn scan(&self, first_only: bool) -> Result<Vec<G3Device>> {
        let window = Duration::from_secs(self.config.scan_timeout_secs);
        let found = mdns::browse(window, first_only).await.context("mDNS scan failed")?;
        let devices: Vec<G3Device> = found
            .into_iter()
            .filter(|(name, _)| name.starts_with(&self.config.name_prefix))
            .map(|(name, sightings)| G3Device::from_sightings(name, sightings))
            .collect();
        info!("scan: {} unit(s) found", devices.len());
        Ok(devices)
    }

    /// Connect to a unit returned by [`G3Client::scan_all`] or
    /// [`G3Device::from_host`].
    ///
    /// Streaming does not start until [`G3Handle::start`]; until then the
    /// receiver carries [`G3Event::Connected`], battery updates, and recorder
    /// signals.
    pub async fn connect_to(&self, device: G3Device) -> Result<(mpsc::Receiver<G3Event>, G3Handle)> {
        self.setup(device).await
    }

    /// Connect to a unit by address or host name — see
    /// [`G3Device::from_host`] for what is accepted.
    pub async fn connect_host(&self, host: &str) -> Result<(mpsc::Receiver<G3Event>, G3Handle)> {
        self.setup(G3Device::from_host(host).await?).await
    }

    /// Scan until the first unit answers, and connect to it — or, when the
    /// environment sets [`HOST_ENV`] (`TOBII_HOST=192.168.75.51`), connect
    /// to that address without scanning. That makes any program written
    /// against `connect` runnable on networks without multicast, and against
    /// the mock unit (`cargo run --example mock_g3`).
    pub async fn connect(&self) -> Result<(mpsc::Receiver<G3Event>, G3Handle)> {
        if let Some(host) = std::env::var(HOST_ENV).ok().filter(|h| !h.trim().is_empty()) {
            return self.connect_host(host.trim()).await.with_context(|| format!("connecting to {HOST_ENV}={host}"));
        }
        let device = self.scan(true).await?.into_iter().next().ok_or_else(|| anyhow!("no Glasses 3 unit found within {} s", self.config.scan_timeout_secs))?;
        self.setup(device).await
    }

    async fn setup(&self, device: G3Device) -> Result<(mpsc::Receiver<G3Event>, G3Handle)> {
        let connect_timeout = Duration::from_secs(self.config.connect_timeout_secs);
        let (ws, address) = open_websocket(&device.addresses, connect_timeout).await?;
        info!("WebSocket open to {address}");

        let (mut sink, mut stream) = ws.split();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Message>();
        let (tx, rx) = mpsc::channel::<G3Event>(EVENT_CHANNEL_CAPACITY);

        let inner = Arc::new(Inner {
            out: out_tx,
            events: tx,
            next_id: AtomicU64::new(2), // 0 means "no id", 1 is the ping
            pending: Mutex::new(HashMap::new()),
            signals: Mutex::new(Signals::default()),
            closed: AtomicBool::new(false),
            disconnect_sent: AtomicBool::new(false),
            streaming: AtomicBool::new(false),
            keepalive_running: AtomicBool::new(false),
            request_timeout: Duration::from_secs(self.config.request_timeout_secs),
            address,
            name: Mutex::new(device.name.clone()),
        });

        // ── Writer ────────────────────────────────────────────────────────────
        tokio::spawn(async move {
            while let Some(msg) = out_rx.recv().await {
                let closing = matches!(msg, Message::Close(_));
                if let Err(e) = sink.send(msg).await {
                    debug!("writer: send failed: {e}");
                    break;
                }
                if closing {
                    break;
                }
            }
            let _ = sink.close().await;
        });

        // ── Reader ────────────────────────────────────────────────────────────
        let reader = Arc::clone(&inner);
        tokio::spawn(async move {
            while let Some(frame) = stream.next().await {
                match frame {
                    Ok(Message::Text(text)) => reader.dispatch(text.as_str()).await,
                    Ok(Message::Close(frame)) => {
                        info!("reader: closed by unit: {frame:?}");
                        break;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        warn!("reader: {e}");
                        break;
                    }
                }
            }
            reader.shut_down().await;
        });

        let handle = G3Handle { inner: Arc::clone(&inner) };

        // ── Identify ──────────────────────────────────────────────────────────
        // The serial is how to be sure we reached the unit we meant to; it
        // is also the name for a unit given by address.
        let serial = handle.get(paths::SYSTEM_SERIAL).await.context("unit did not answer its first request")?;
        let name = match serial.as_str() {
            Some(serial) => {
                if device.name != serial && device.name.starts_with("TG03") {
                    warn!("expected {} but {address} is {serial}", device.name);
                }
                serial.to_owned()
            }
            None => device.name.clone(),
        };
        *inner.name.lock().unwrap() = name.clone();
        let _ = inner.events.send(G3Event::Connected(name)).await;

        for path in CONTROL_SIGNALS {
            if let Err(e) = handle.subscribe(path).await {
                warn!("could not subscribe to {path}: {e}");
            }
        }

        // ── Liveness ──────────────────────────────────────────────────────────
        let live = handle.clone();
        tokio::spawn(async move {
            let mut misses = 0;
            let mut tick = tokio::time::interval(LIVENESS_INTERVAL);
            loop {
                tick.tick().await;
                if live.inner.closed.load(Ordering::SeqCst) {
                    break;
                }
                let deadline = LIVENESS_INTERVAL * 2;
                match tokio::time::timeout(deadline, live.get(paths::BATTERY_LEVEL)).await {
                    Ok(Ok(level)) => {
                        misses = 0;
                        if let Some(level) = level.as_f64() {
                            let remaining_time = live.get(paths::BATTERY_REMAINING_TIME).await.ok().and_then(|v| v.as_f64());
                            let status = BatteryStatus { level, remaining_time };
                            let _ = live.inner.events.try_send(G3Event::Battery(status));
                        }
                    }
                    other => {
                        misses += 1;
                        warn!("liveness: no answer ({misses}/{LIVENESS_MISSES}): {other:?}");
                        if misses >= LIVENESS_MISSES {
                            live.inner.shut_down().await;
                            break;
                        }
                    }
                }
            }
        });

        Ok((rx, handle))
    }
}

/// Open the WebSocket on the first address that answers.
async fn open_websocket(addresses: &[SocketAddr], timeout: Duration) -> Result<(tokio_tungstenite::WebSocketStream<TcpStream>, SocketAddr)> {
    if addresses.is_empty() {
        bail!("no address to connect to");
    }
    let mut last_error = None;
    for &addr in addresses {
        debug!("connecting to {addr}");
        match tokio::time::timeout(timeout, handshake(addr)).await {
            Ok(Ok(ws)) => return Ok((ws, addr)),
            Ok(Err(e)) => {
                debug!("{addr}: {e:#}");
                last_error = Some(e);
            }
            Err(_) => {
                debug!("{addr}: timed out");
                last_error = Some(anyhow!("{addr}: timed out after {} s", timeout.as_secs()));
            }
        }
    }
    Err(last_error.unwrap().context(format!("could not connect to any of {addresses:?}")))
}

/// TCP connect and WebSocket handshake.
///
/// The socket is opened here rather than by tungstenite from a URL, because a
/// URL cannot carry the interface scope a link-local IPv6 address needs —
/// `http::Uri` rejects `[fe80::1%en0]`. The `Host` header goes without it.
async fn handshake(addr: SocketAddr) -> Result<tokio_tungstenite::WebSocketStream<TcpStream>> {
    let stream = TcpStream::connect(addr).await?;
    stream.set_nodelay(true)?;

    let host = match addr.ip() {
        IpAddr::V4(ip) => ip.to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
    };
    let host = if addr.port() == HTTP_PORT { host } else { format!("{host}:{}", addr.port()) };

    let mut request = format!("ws://{host}{WEBSOCKET_PATH}").into_client_request()?;
    request.headers_mut().insert("Sec-WebSocket-Protocol", HeaderValue::from_static(WEBSOCKET_PROTOCOL));
    let (ws, _response) = tokio_tungstenite::client_async(request, stream).await?;
    Ok(ws)
}

// ── Connection state ──────────────────────────────────────────────────────────

/// A request waiting for its response.
struct Pending {
    reply: oneshot::Sender<Result<Value, ApiError>>,
    /// Set for a subscription: the reader records the signal number before
    /// handing back the response, so an emission that arrives right behind
    /// it is not dropped as unknown.
    subscribes: Option<String>,
}

#[derive(Default)]
struct Signals {
    by_number: HashMap<i64, String>,
    by_path: HashMap<String, i64>,
}

struct Inner {
    out: mpsc::UnboundedSender<Message>,
    events: mpsc::Sender<G3Event>,
    next_id: AtomicU64,
    pending: Mutex<HashMap<u64, Pending>>,
    signals: Mutex<Signals>,
    closed: AtomicBool,
    disconnect_sent: AtomicBool,
    streaming: AtomicBool,
    keepalive_running: AtomicBool,
    request_timeout: Duration,
    address: SocketAddr,
    name: Mutex<String>,
}

impl Inner {
    async fn dispatch(&self, text: &str) {
        let incoming = match decode_incoming(text) {
            Ok(incoming) => incoming,
            Err(e) => {
                warn!("undecodable message ({e}): {text}");
                return;
            }
        };
        match incoming {
            Incoming::Response { id, result } => {
                let Some(pending) = self.pending.lock().unwrap().remove(&id) else {
                    debug!("response to unknown or expired request {id}");
                    return;
                };
                if let (Some(path), Ok(body)) = (&pending.subscribes, &result) {
                    if let Some(number) = body.as_i64() {
                        let mut signals = self.signals.lock().unwrap();
                        signals.by_number.insert(number, path.clone());
                        signals.by_path.insert(path.clone(), number);
                    }
                }
                let _ = pending.reply.send(result);
            }
            Incoming::Signal { signal, body } => {
                let path = self.signals.lock().unwrap().by_number.get(&signal).cloned();
                let Some(path) = path else {
                    debug!("emission of unknown signal {signal}");
                    return;
                };
                self.emit_signal(&path, body).await;
            }
            Incoming::Other(value) => debug!("unclassified message: {value}"),
        }
    }

    async fn emit_signal(&self, path: &str, body: Value) {
        let event = match path {
            paths::RUDIMENTARY_GAZE => parse_gaze(&body).map(G3Event::Gaze),
            paths::RUDIMENTARY_IMU => parse_imu(&body).map(G3Event::Imu),
            paths::RUDIMENTARY_EVENT => parse_event(&body).map(G3Event::Event),
            paths::RUDIMENTARY_SYNC_PORT => parse_sync_port(&body).map(G3Event::SyncPort),
            paths::RECORDER_STARTED => Some(G3Event::RecordingStarted(value_string(single_value(&body)))),
            paths::RECORDER_STOPPED => Some(G3Event::RecordingStopped(value_string(single_value(&body)))),
            paths::RECORDINGS_CHILD_ADDED => Some(G3Event::RecordingAdded(value_string(single_value(&body)))),
            paths::RECORDINGS_CHILD_REMOVED => Some(G3Event::RecordingRemoved(value_string(single_value(&body)))),
            paths::SETTINGS_CHANGED => Some(G3Event::SettingChanged { node: "settings".into(), property: value_string(single_value(&body)) }),
            paths::SCENECAMERA_CHANGED => Some(G3Event::SettingChanged { node: "scenecamera".into(), property: value_string(single_value(&body)) }),
            paths::CALIBRATE_MARKER => crate::system::parse_calibration_marker(&body).map(G3Event::CalibrationMarker),
            "/network/wifi:state-change" | "/network/ethernet:state-change" => {
                let interface = if path.contains("wifi") { "wifi" } else { "ethernet" };
                body.as_array().and_then(|b| {
                    Some(G3Event::NetworkStateChanged {
                        interface: interface.into(),
                        state: b.first()?.as_str()?.to_owned(),
                        reason: b.get(1).and_then(Value::as_str).map(str::to_owned),
                    })
                })
            }
            "/upgrade:progress" => body.as_array().and_then(|b| Some(G3Event::FirmwareProgress { upload: b.first()?.as_f64()?, upgrade: b.get(1)?.as_f64()? })),
            "/upgrade:completed" => single_value(&body).as_bool().map(G3Event::FirmwareCompleted),
            p if p.starts_with("/webrtc/") && p.ends_with(":new-ice-candidate") => {
                let session = p.trim_start_matches("/webrtc/").trim_end_matches(":new-ice-candidate").to_owned();
                body.as_array().and_then(|b| {
                    Some(G3Event::WebRtcIceCandidate { session, sdp_mline_index: b.first()?.as_u64()? as u32, candidate: b.get(1)?.as_str()?.to_owned() })
                })
            }
            p if p.starts_with("/webrtc/") && p.ends_with(":timed-out") => {
                Some(G3Event::WebRtcTimedOut(p.trim_start_matches("/webrtc/").trim_end_matches(":timed-out").to_owned()))
            }
            _ => None,
        };
        let event = event.unwrap_or_else(|| {
            if path.starts_with("/rudimentary:") {
                debug!("{path}: body not in the expected shape: {body}");
            }
            G3Event::Signal { path: path.to_owned(), body }
        });

        // Data drops rather than waits when the consumer falls behind: a
        // reader blocked on a full channel would also stop delivering the
        // responses every request is waiting on.
        match event {
            G3Event::Gaze(_) | G3Event::Imu(_) => {
                if self.events.try_send(event).is_err() {
                    debug!("event channel full; sample dropped");
                }
            }
            other => {
                let _ = self.events.send(other).await;
            }
        }
    }

    /// Close the socket, fail every waiting request, and say so — once.
    async fn shut_down(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.streaming.store(false, Ordering::SeqCst);
        let _ = self.out.send(Message::Close(None));
        // Dropping the senders fails every waiter with "connection closed".
        self.pending.lock().unwrap().clear();
        if !self.disconnect_sent.swap(true, Ordering::SeqCst) {
            let _ = self.events.send(G3Event::Disconnected).await;
        }
    }
}

fn value_string(value: Value) -> String {
    match value {
        Value::String(s) => s,
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

// ── G3Handle ──────────────────────────────────────────────────────────────────

/// Command side of a connection to one unit. Cheap to clone; every clone
/// drives the same connection.
#[derive(Clone)]
pub struct G3Handle {
    inner: Arc<Inner>,
}

impl G3Handle {
    /// The unit's recording unit serial (or the host it was reached by, when
    /// it did not report one).
    pub fn name(&self) -> String {
        self.inner.name.lock().unwrap().clone()
    }

    /// The address the connection is open on.
    pub fn address(&self) -> SocketAddr {
        self.inner.address
    }

    /// Whether the connection has ended.
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::SeqCst)
    }

    /// Whether [`G3Handle::start`] is in effect.
    pub fn is_streaming(&self) -> bool {
        self.inner.streaming.load(Ordering::SeqCst)
    }

    // ── Raw requests ──────────────────────────────────────────────────────────

    async fn request(&self, method: Method, path: &str, body: Option<Value>, subscribes: bool) -> Result<Value> {
        if self.is_closed() {
            bail!("connection is closed");
        }
        let path = normalize_path(path);
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        let (reply, response) = oneshot::channel();
        self.inner.pending.lock().unwrap().insert(id, Pending { reply, subscribes: subscribes.then(|| path.clone()) });

        let text = encode_request(id, method, &path, body.as_ref());
        debug!("→ {text}");
        if self.inner.out.send(Message::text(text)).is_err() {
            self.inner.pending.lock().unwrap().remove(&id);
            bail!("connection is closed");
        }

        match tokio::time::timeout(self.inner.request_timeout, response).await {
            Ok(Ok(Ok(body))) => Ok(body),
            Ok(Ok(Err(api))) => Err(anyhow!(api).context(format!("{} {path}", method.as_str()))),
            Ok(Err(_)) => bail!("{} {path}: connection closed before the response", method.as_str()),
            Err(_) => {
                self.inner.pending.lock().unwrap().remove(&id);
                bail!("{} {path}: no response within {} s", method.as_str(), self.inner.request_timeout.as_secs())
            }
        }
    }

    /// `GET` a property or a node. A node answers with its own description:
    /// its properties, actions, signals and children.
    pub async fn get(&self, path: &str) -> Result<Value> {
        self.request(Method::Get, path, None, false).await
    }

    /// `POST` a body to a path — set a property, or call an action with an
    /// argument array.
    pub async fn post(&self, path: &str, body: Value) -> Result<Value> {
        self.request(Method::Post, path, Some(body), false).await
    }

    /// Call an action, e.g. `call("/recorder!start", vec![])`.
    pub async fn call(&self, action: &str, args: Vec<Value>) -> Result<Value> {
        self.post(action, Value::Array(args)).await
    }

    /// Subscribe to a signal. Its emissions arrive on the event receiver —
    /// typed, for the signals this crate decodes, and as
    /// [`G3Event::Signal`] for the rest.
    ///
    /// Subscribing to a signal already subscribed to does nothing.
    pub async fn subscribe(&self, path: &str) -> Result<()> {
        let path = normalize_path(path);
        if self.inner.signals.lock().unwrap().by_path.contains_key(&path) {
            return Ok(());
        }
        let number = self.request(Method::Post, &path, Some(Value::Null), true).await?;
        if number.as_i64().is_none() {
            bail!("POST {path}: expected a signal number, got {number}");
        }
        debug!("subscribed to {path} as signal {number}");
        Ok(())
    }

    /// Unsubscribe from a signal. Not subscribed is not an error.
    pub async fn unsubscribe(&self, path: &str) -> Result<()> {
        let path = normalize_path(path);
        let number = {
            let mut signals = self.inner.signals.lock().unwrap();
            let Some(number) = signals.by_path.remove(&path) else {
                return Ok(());
            };
            signals.by_number.remove(&number);
            number
        };
        self.post(&path, json!(number)).await?;
        Ok(())
    }

    // ── Streaming ─────────────────────────────────────────────────────────────

    /// Start live data: subscribe to the `rudimentary` gaze, IMU, event and
    /// sync-port signals, and keep them flowing with periodic keepalives.
    pub async fn start(&self) -> Result<()> {
        for path in STREAM_SIGNALS {
            self.subscribe(path).await?;
        }
        self.inner.streaming.store(true, Ordering::SeqCst);
        self.call(paths::RUDIMENTARY_KEEPALIVE, vec![]).await?;

        if !self.inner.keepalive_running.swap(true, Ordering::SeqCst) {
            let handle = self.clone();
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(KEEPALIVE_INTERVAL);
                tick.tick().await; // the first keepalive was sent above
                while !handle.is_closed() {
                    tick.tick().await;
                    if handle.is_streaming() {
                        if let Err(e) = handle.call(paths::RUDIMENTARY_KEEPALIVE, vec![]).await {
                            debug!("keepalive: {e:#}");
                        }
                    }
                }
            });
        }
        Ok(())
    }

    /// Stop live data. The connection stays open; [`G3Handle::resume`]
    /// restarts it.
    pub async fn pause(&self) -> Result<()> {
        self.inner.streaming.store(false, Ordering::SeqCst);
        for path in STREAM_SIGNALS {
            self.unsubscribe(path).await?;
        }
        Ok(())
    }

    /// Restart live data after [`G3Handle::pause`].
    pub async fn resume(&self) -> Result<()> {
        self.start().await
    }

    /// Close the connection. [`G3Event::Disconnected`] follows on the
    /// receiver.
    pub async fn disconnect(&self) -> Result<()> {
        self.inner.shut_down().await;
        Ok(())
    }

    // ── Unit ──────────────────────────────────────────────────────────────────

    /// What the unit is: serials, firmware, battery, storage, and whether it
    /// is recording. Fields the unit does not answer for are `None`.
    pub async fn info(&self) -> Result<DeviceInfo> {
        let get = |path: &'static str| async move { self.get(path).await.ok() };
        let (serial, head, version, level, remaining, free, storage_time, frequency, head_state, recording) = tokio::join!(
            get(paths::SYSTEM_SERIAL),
            get(paths::SYSTEM_HEAD_UNIT_SERIAL),
            get(paths::SYSTEM_VERSION),
            get(paths::BATTERY_LEVEL),
            get(paths::BATTERY_REMAINING_TIME),
            get(paths::STORAGE_FREE),
            get(paths::STORAGE_REMAINING_TIME),
            get(paths::GAZE_FREQUENCY),
            get(paths::HEADUNIT_STATE),
            get(paths::RECORDER_UUID),
        );
        let string = |v: Option<Value>| v.and_then(|v| v.as_str().map(str::to_owned)).filter(|s| !s.is_empty());
        let number = |v: Option<Value>| v.and_then(|v| v.as_f64());
        Ok(DeviceInfo {
            recording_unit_serial: string(serial),
            head_unit_serial: string(head),
            firmware_version: string(version),
            battery_level: number(level),
            battery_remaining_time: number(remaining),
            storage_free: free.and_then(|v| v.as_u64()),
            storage_remaining_time: number(storage_time),
            gaze_frequency: number(frequency),
            head_unit_state: string(head_state),
            recording: string(recording),
        })
    }

    /// Start a recording on the SD card. The unit refuses without a card or
    /// head unit; the error says why when it does.
    pub async fn start_recording(&self) -> Result<()> {
        let ok = self.call(paths::RECORDER_START, vec![]).await?;
        if ok != Value::Bool(true) {
            bail!("the recorder refused to start (is there an SD card?)");
        }
        Ok(())
    }

    /// Stop the recording in progress.
    pub async fn stop_recording(&self) -> Result<()> {
        let ok = self.call(paths::RECORDER_STOP, vec![]).await?;
        if ok != Value::Bool(true) {
            bail!("the recorder refused to stop (was it recording?)");
        }
        Ok(())
    }

    /// Run a one-point calibration. The wearer should be looking at a
    /// Tobii calibration marker; returns whether calibration succeeded.
    pub async fn calibrate(&self) -> Result<bool> {
        Ok(self.call(paths::CALIBRATE_RUN, vec![]).await? == Value::Bool(true))
    }

    /// Inject a user event: into the recording in progress, if there is one,
    /// and onto the `rudimentary:event` signal of every connected client.
    pub async fn send_event(&self, tag: &str, object: Value) -> Result<()> {
        let ok = self.call(paths::RUDIMENTARY_SEND_EVENT, vec![json!(tag), object]).await?;
        if ok != Value::Bool(true) {
            bail!("the unit did not accept the event");
        }
        Ok(())
    }
}
