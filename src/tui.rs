//! Real-time gaze and IMU viewer for Tobii Pro Glasses 3.
//!
//! Usage:
//!   cargo run --bin tobii-tui                          # scan until a unit is found, then stream
//!   cargo run --bin tobii-tui -- --host 192.168.75.51  # connect by address, no scan
//!   cargo run --bin tobii-tui -- --simulate            # a built-in mock unit (no hardware needed)
//!
//! `--simulate` runs the same mock unit the integration tests use, in-process,
//! and connects to it over a real WebSocket — so what it shows is the whole
//! client path, not a stand-in for it.
//!
//! Keys (streaming view)
//! ---------------------
//!   Tab      open device picker
//!   1 / 2 / 3 / 4  gaze / eyes / IMU / live video view
//!   o        open a recording to replay, with its gaze (video view)
//!   Space    start / stop a recording on the SD card (pause, in a replay)
//!   ← / →    seek 5 s, in a replay;  Esc  close the replay
//!   m        mark a user event on the recording in progress; a template's
//!            key marks that template
//!   k        calibrate, showing the calibration card's position
//!   p / r    pause / resume streaming
//!   c        clear the charts
//!   s        rescan now
//!   d        disconnect current unit
//!   q / Esc  quit
//!
//! Keys (device picker overlay)
//! ----------------------------
//!   ↑ / ↓   navigate list
//!   Enter    connect to highlighted unit
//!   s        rescan while picker is open
//!   Esc      close picker

#[path = "../tests/common/mock.rs"]
mod mock;

#[path = "tui_video.rs"]
mod tui_video;

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use crossterm::{
    event::{self, Event, KeyCode, KeyModifiers},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Layout, Margin, Rect},
    style::{Color, Modifier, Style},
    symbols,
    text::{Line, Span},
    widgets::{
        canvas::{Canvas, Line as CanvasLine, Points},
        Axis, Block, Borders, Chart, Clear, Dataset, GraphType, List, ListItem, ListState, Paragraph,
    },
    Frame, Terminal,
};
use serde_json::json;
use tokio::sync::{mpsc, oneshot};

use tobii::g3_client::{G3Client, G3ClientConfig, G3Device, G3Handle};
use tobii::types::{G3Event, GazeSample};

// ── Constants ─────────────────────────────────────────────────────────────────

/// Span of the gaze x/y and IMU charts, in seconds.
const WINDOW_SECS: f64 = 5.0;

/// Span of the pupil chart. Pupil size changes slowly; a longer window shows
/// the trend rather than the noise.
const PUPIL_WINDOW_SECS: f64 = 15.0;

/// How much gaze history the scene map draws as a trail.
const TRAIL_SECS: f64 = 1.0;

/// Width : height of the scene camera image.
const SCENE_ASPECT: f64 = 16.0 / 9.0;

/// Terminal cells are about twice as tall as they are wide.
const CELL_ASPECT: f64 = 2.0;

const AXIS_COLORS: [Color; 3] = [Color::LightRed, Color::LightGreen, Color::LightBlue];
const LEFT_EYE: Color = Color::Cyan;
const RIGHT_EYE: Color = Color::Magenta;

/// Braille spinner frames for "busy" states.
const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Seconds between scans while no unit is found.
const RETRY_SECS: u64 = 4;

/// Seconds to wait after a disconnect before scanning again — long enough for
/// a unit that is rebooting to come back onto the network.
const RECONNECT_DELAY_SECS: u64 = 2;

/// How long a status message stays in the footer.
const STATUS_SECS: f64 = 4.0;

// ── App mode ──────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub enum AppMode {
    /// Scan (or host lookup) is running.
    Scanning,
    /// Actively establishing a connection.
    Connecting(String),
    /// Streaming. Carries the unit's serial and the address in use.
    Connected { name: String, address: String },
    /// Last scan found no units. Will retry automatically.
    NoDevices,
    /// Was connected; link was lost. Will retry automatically.
    Disconnected,
}

/// Which signals the main area shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Gaze,
    Eyes,
    Imu,
    Video,
}

/// The list of recordings, opened with `o` to choose one to replay.
pub struct RecordingPicker {
    pub entries: Vec<tobii::types::RecordingInfo>,
    pub cursor: usize,
    pub loading: bool,
}

// ── App state (shared with the event task via Arc<Mutex<_>>) ──────────────────

pub struct App {
    epoch: Instant,

    // ── Signals, stamped with arrival time (seconds since `epoch`)
    gaze: VecDeque<(f64, GazeSample)>,
    accel: VecDeque<(f64, [f64; 3])>,
    gyro: VecDeque<(f64, [f64; 3])>,
    imu_arrivals: VecDeque<f64>,

    // ── Status
    pub view: ViewMode,
    pub mode: AppMode,
    pub simulated: bool,
    pub battery: Option<f64>,
    pub recording: Option<String>,
    pub paused: bool,
    pub markers_sent: u64,
    status: Option<(String, Color, Instant)>,
    /// The calibration card, while markers are streaming, and when it was seen.
    marker: Option<(Instant, tobii::system::CalibrationMarker)>,

    // ── Device picker
    pub show_picker: bool,
    pub picker_cursor: usize,
    pub picker_entries: Vec<String>,
    pub picker_connected_idx: Option<usize>,
    pub picker_scanning: bool,

    /// Last connection / setup error, shown in the Disconnected status line.
    pub last_error: Option<String>,

    // ── Video
    video_frame: Option<Arc<tobii::video::Frame>>,
    /// The live frame's presentation time, and Glasses 2's map from it to
    /// the gaze clock — to draw the gaze of the frame's moment.
    video_pts: Option<i64>,
    video_clock: tobii::g2_client::VideoClock,
    /// What the video view says when it has no picture.
    video_note: Option<String>,
    replay: Option<tui_video::ReplayState>,
    recording_picker: Option<RecordingPicker>,
    templates: Vec<tobii::user_events::EventTemplate>,
}

impl App {
    fn new() -> Self {
        Self {
            epoch: Instant::now(),
            gaze: VecDeque::with_capacity(1024),
            accel: VecDeque::with_capacity(1024),
            gyro: VecDeque::with_capacity(1024),
            imu_arrivals: VecDeque::with_capacity(512),
            view: ViewMode::Gaze,
            mode: AppMode::Scanning,
            simulated: false,
            battery: None,
            recording: None,
            paused: false,
            markers_sent: 0,
            status: None,
            marker: None,
            show_picker: false,
            picker_cursor: 0,
            picker_entries: vec![],
            picker_connected_idx: None,
            picker_scanning: false,
            last_error: None,
            video_frame: None,
            video_pts: None,
            video_clock: Default::default(),
            video_note: None,
            replay: None,
            recording_picker: None,
            templates: vec![],
        }
    }

    fn now(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64()
    }

    fn push_gaze(&mut self, g: GazeSample) {
        if self.paused {
            return;
        }
        let now = self.now();
        self.gaze.push_back((now, g));
        trim(&mut self.gaze, now - PUPIL_WINDOW_SECS);
    }

    fn push_imu(&mut self, accel: Option<[f64; 3]>, gyro: Option<[f64; 3]>) {
        if self.paused {
            return;
        }
        let now = self.now();
        if let Some(a) = accel {
            self.accel.push_back((now, a));
            trim(&mut self.accel, now - WINDOW_SECS);
        }
        if let Some(g) = gyro {
            self.gyro.push_back((now, g));
            trim(&mut self.gyro, now - WINDOW_SECS);
        }
        if accel.is_some() || gyro.is_some() {
            self.imu_arrivals.push_back(now);
            while self.imu_arrivals.front().is_some_and(|&t| t < now - 2.0) {
                self.imu_arrivals.pop_front();
            }
        }
    }

    /// Wipe all signal data and transient readings.
    pub fn clear(&mut self) {
        self.gaze.clear();
        self.accel.clear();
        self.gyro.clear();
        self.imu_arrivals.clear();
        self.battery = None;
        self.recording = None;
        self.last_error = None;
    }

    fn set_status(&mut self, text: impl Into<String>, color: Color) {
        self.status = Some((text.into(), color, Instant::now()));
    }

    /// The unit's warnings in the footer, the most serious first.
    fn show_alerts(&mut self, alerts: &[tobii::alerts::Alert]) {
        if let Some(first) = alerts.first() {
            let all: Vec<String> = alerts.iter().map(tobii::alerts::Alert::message).collect();
            self.set_status(format!("⚠ {}", all.join(" · ")), if first.is_critical() { Color::LightRed } else { Color::LightYellow });
        }
    }

    /// Gaze samples per second over the last two seconds.
    fn gaze_rate(&self) -> f64 {
        let now = self.now();
        self.gaze.iter().rev().take_while(|(t, _)| *t >= now - 2.0).count() as f64 / 2.0
    }

    fn imu_rate(&self) -> f64 {
        self.imu_arrivals.len() as f64 / 2.0
    }

    /// Gaze samples within the last `secs`.
    fn recent_gaze(&self, secs: f64) -> impl Iterator<Item = &(f64, GazeSample)> {
        let since = self.now() - secs;
        self.gaze.iter().filter(move |(t, _)| *t >= since)
    }

    fn latest_gaze(&self) -> Option<&GazeSample> {
        self.gaze.back().map(|(_, g)| g)
    }

    /// The gaze sample nearest the live frame's moment, when the unit says
    /// when that was (Glasses 2's video sync); the newest otherwise.
    fn gaze_for_frame(&self) -> Option<&GazeSample> {
        let at = self.video_pts.and_then(|p| self.video_clock.device_time(p));
        let Some(at) = at else { return self.latest_gaze() };
        self.gaze
            .iter()
            .filter_map(|(_, g)| Some((g.timestamp?, g)))
            .min_by(|a, b| (a.0 - at).abs().total_cmp(&(b.0 - at).abs()))
            .filter(|(t, _)| (t - at).abs() < 0.5)
            .map(|(_, g)| g)
            .or_else(|| self.latest_gaze())
    }
}

/// Drop entries older than `since` from the front of a time-ordered buffer.
fn trim<T>(buf: &mut VecDeque<(f64, T)>, since: f64) {
    while buf.front().is_some_and(|(t, _)| *t < since) {
        buf.pop_front();
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Display string for the picker list.
fn device_entry(d: &G3Device) -> String {
    match d.primary_address() {
        Some(addr) if addr.to_string() != d.name => {
            let iface = d.interfaces.first().map(|i| format!(" on {i}")).unwrap_or_default();
            format!("{}  [{}{iface}]", d.name, addr.ip())
        }
        _ => d.name.clone(),
    }
}

/// Split a series with gaps into runs, so a line is not drawn across a blink.
fn segments(points: impl Iterator<Item = (f64, Option<f64>)>) -> Vec<Vec<(f64, f64)>> {
    let mut out: Vec<Vec<(f64, f64)>> = vec![];
    let mut run: Vec<(f64, f64)> = vec![];
    for (x, y) in points {
        match y {
            Some(y) => run.push((x, y)),
            None if !run.is_empty() => out.push(std::mem::take(&mut run)),
            None => {}
        }
    }
    if !run.is_empty() {
        out.push(run);
    }
    out
}

/// Y bounds that fit `values` with a margin, never narrower than `min_span`.
fn fit_bounds(values: impl Iterator<Item = f64>, min_span: f64) -> [f64; 2] {
    let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    if !lo.is_finite() {
        return [-min_span / 2.0, min_span / 2.0];
    }
    let mid = (lo + hi) / 2.0;
    let half = ((hi - lo) * 1.1).max(min_span) / 2.0;
    [mid - half, mid + half]
}

// ── Background tasks ──────────────────────────────────────────────────────────

struct ScanResult {
    devices: Vec<G3Device>,
    /// `Some(msg)` when the scan failed.
    error: Option<String>,
}

/// Scan for units — or, with a fixed host, resolve it — in the background.
fn start_scan(config: G3ClientConfig, host: Option<String>) -> oneshot::Receiver<ScanResult> {
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let result = match host {
            Some(host) => G3Device::from_host(&host).await.map(|d| vec![d]),
            None => G3Client::new(config).scan_all().await,
        };
        let result = match result {
            Ok(devices) => ScanResult { devices, error: None },
            Err(e) => {
                log::error!("scan failed: {e:#}");
                ScanResult { devices: vec![], error: Some(format!("{e:#}")) }
            }
        };
        let _ = tx.send(result);
    });
    rx
}

/// Wipe live state and schedule a fresh scan after `delay_secs`.
fn restart_scan(app: &Arc<Mutex<App>>, pending_scan: &mut Option<oneshot::Receiver<ScanResult>>, retry_at: &mut Option<tokio::time::Instant>, delay_secs: u64) {
    {
        let mut s = app.lock().unwrap();
        s.clear();
        s.picker_connected_idx = None;
        s.picker_entries.clear();
        s.show_picker = false;
        s.mode = AppMode::Scanning;
        s.picker_scanning = true;
    }
    if pending_scan.is_none() {
        *retry_at = Some(tokio::time::Instant::now() + Duration::from_secs(delay_secs));
    }
}

/// Forward client events into `app` until the unit disconnects.
fn spawn_event_task(mut rx: mpsc::Receiver<G3Event>, app: Arc<Mutex<App>>) {
    tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            let mut s = app.lock().unwrap();
            match ev {
                G3Event::Gaze(g) => s.push_gaze(g),
                G3Event::Imu(i) => s.push_imu(i.accelerometer, i.gyroscope),
                G3Event::Battery(b) => s.battery = Some(b.level),
                G3Event::RecordingStarted(uuid) => {
                    s.set_status(format!("● recording {uuid}"), Color::Red);
                    s.recording = Some(uuid);
                }
                G3Event::RecordingStopped(folder) => {
                    s.recording = None;
                    s.set_status(format!("■ recording saved as {folder}"), Color::Green);
                }
                G3Event::Event(e) => s.set_status(format!("event: {} {}", e.tag, e.object), Color::LightYellow),
                G3Event::SyncPort(p) => s.set_status(format!("sync port ({}) → {}", p.direction, p.value), Color::LightYellow),
                G3Event::Disconnected => {
                    s.mode = AppMode::Disconnected;
                    s.picker_connected_idx = None;
                    break;
                }
                G3Event::RecordingAdded(_) | G3Event::RecordingRemoved(_) => {}
                G3Event::CalibrationMarker(m) => s.marker = Some((Instant::now(), m)),
                ref e @ G3Event::VideoSync { .. } => s.video_clock.observe(e),
                G3Event::NetworkStateChanged { interface, state, .. } => s.set_status(format!("{interface}: {state}"), Color::LightYellow),
                G3Event::FirmwareProgress { upload, upgrade } => {
                    s.set_status(format!("firmware: upload {:.0}% · install {:.0}%", upload * 100.0, upgrade * 100.0), Color::LightYellow);
                }
                G3Event::FirmwareCompleted(ok) => s.set_status(
                    if ok { "firmware installed — the unit restarts" } else { "firmware upgrade failed" },
                    if ok { Color::Green } else { Color::Red },
                ),
                G3Event::WebRtcIceCandidate { .. } | G3Event::WebRtcTimedOut(_) => {}
                G3Event::SettingChanged { node, property } => s.set_status(format!("{node} changed: {property}"), Color::LightYellow),
                G3Event::Connected(_) | G3Event::Signal { .. } => {}
            }
        }
    });
}

/// Payload delivered on a successful connection.
struct ConnectOutcome {
    rx: mpsc::Receiver<G3Event>,
    handle: G3Handle,
    device_idx: usize,
}

/// Connect and start streaming in the background.
///
/// Resolves to `None` on failure, with `app.mode` already set to
/// `Disconnected` and the reason in `last_error`.
fn start_connect(idx: usize, device: G3Device, app: Arc<Mutex<App>>, config: G3ClientConfig) -> oneshot::Receiver<Option<ConnectOutcome>> {
    let (tx, rx) = oneshot::channel();
    {
        let mut s = app.lock().unwrap();
        s.clear();
        s.mode = AppMode::Connecting(device.name.clone());
        s.picker_connected_idx = None;
        s.show_picker = false;
    }

    tokio::spawn(async move {
        let fail = |e: anyhow::Error| {
            log::warn!("connect failed: {e:#}");
            let mut s = app.lock().unwrap();
            s.mode = AppMode::Disconnected;
            s.last_error = Some(format!("{e:#}"));
        };
        let (evt_rx, h) = match G3Client::new(config).connect_to(device).await {
            Ok(connected) => connected,
            Err(e) => {
                fail(e);
                let _ = tx.send(None);
                return;
            }
        };
        if let Err(e) = h.start().await {
            let _ = h.disconnect().await;
            fail(e.context("start streaming"));
            let _ = tx.send(None);
            return;
        }
        // Whether a recording is already running, so Space does the right
        // thing first time.
        if let Ok(info) = h.info().await {
            let health = match h.system_status().await {
                Ok(st) => tobii::alerts::UnitHealth::from(&st),
                Err(_) => tobii::alerts::UnitHealth::from(&info),
            };
            let mut s = app.lock().unwrap();
            s.recording = info.recording;
            s.battery = info.battery_level;
            s.show_alerts(&tobii::alerts::alerts(&health, &Default::default()));
        }
        let _ = tx.send(Some(ConnectOutcome { rx: evt_rx, handle: h, device_idx: idx }));
    });

    rx
}

/// Run a command against the unit in the background, reporting failure in the
/// footer.
fn spawn_command<F, Fut>(app: &Arc<Mutex<App>>, handle: &Option<G3Handle>, what: &'static str, f: F)
where
    F: FnOnce(G3Handle) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<Option<String>>> + Send,
{
    let Some(h) = handle.clone() else {
        app.lock().unwrap().set_status(format!("{what}: not connected"), Color::Yellow);
        return;
    };
    let app = Arc::clone(app);
    tokio::spawn(async move {
        let result = f(h).await;
        let mut s = app.lock().unwrap();
        match result {
            Ok(Some(msg)) => s.set_status(msg, Color::Green),
            Ok(None) => {}
            Err(e) => s.set_status(format!("{what} failed: {e:#}"), Color::Red),
        }
    });
}

// ── Rendering ─────────────────────────────────────────────────────────────────

fn draw(frame: &mut Frame, app: &App) {
    let area = frame.area();
    let root = Layout::vertical([Constraint::Length(3), Constraint::Min(0), Constraint::Length(4)]).split(area);

    draw_header(frame, root[0], app);
    match app.view {
        ViewMode::Gaze => draw_gaze_view(frame, root[1], app),
        ViewMode::Eyes => draw_eyes_view(frame, root[1], app),
        ViewMode::Imu => draw_imu_view(frame, root[1], app),
        ViewMode::Video => draw_video_view(frame, root[1], app),
    }
    draw_footer(frame, root[2], app);

    if app.show_picker {
        draw_device_picker(frame, area, app);
    }
    if app.recording_picker.is_some() {
        draw_recording_picker(frame, area, app);
    }
}

/// The calibration card's position, if seen in the last half second.
fn recent_marker(app: &App) -> Option<[f64; 2]> {
    app.marker.as_ref().filter(|(at, _)| at.elapsed() < Duration::from_millis(500)).and_then(|(_, m)| m.position2d)
}

fn draw_video_view(frame: &mut Frame, area: Rect, app: &App) {
    let title = match &app.replay {
        Some(r) => format!(" Replay  {}  {} / {}{} ", r.name, clock(r.position), clock(r.duration), if r.paused { "  ⏸" } else { "" }),
        None => " Live scene camera ".to_owned(),
    };
    let block = Block::default().title(Span::styled(title, Style::default().fg(Color::White).add_modifier(Modifier::BOLD))).borders(Borders::ALL);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    match &app.video_frame {
        Some(f) => {
            // Replays have their gaze drawn from the recording; live video
            // gets the live gaze.
            let gaze = if app.replay.is_none() { app.gaze_for_frame().and_then(|g| g.gaze2d) } else { None };
            let lines = tui_video::render(f, inner.width, inner.height, gaze, recent_marker(app));
            frame.render_widget(Paragraph::new(lines), inner);
        }
        None => {
            let note = app.video_note.clone().unwrap_or_else(|| "no video".into());
            frame.render_widget(Paragraph::new(Line::styled(format!(" {note}"), Style::default().fg(Color::DarkGray))), inner);
        }
    }
}

fn clock(secs: f64) -> String {
    format!("{}:{:04.1}", (secs / 60.0) as u64, secs % 60.0)
}

fn draw_recording_picker(frame: &mut Frame, area: Rect, app: &App) {
    let Some(picker) = &app.recording_picker else { return };
    let n = picker.entries.len().clamp(1, 20);
    let box_h = n as u16 + 6;
    let box_w = (area.width * 70 / 100).max(60).min(area.width);
    let popup = Rect::new(area.x + area.width.saturating_sub(box_w) / 2, area.y + area.height.saturating_sub(box_h) / 2, box_w, box_h.min(area.height));
    frame.render_widget(Clear, popup);
    let title = if picker.loading { format!(" {} Loading recordings… ", spinner_str()) } else { format!(" Replay a recording  ({}) ", picker.entries.len()) };
    frame.render_widget(
        Block::default().title(Span::styled(title, Style::default().fg(Color::White).add_modifier(Modifier::BOLD))).borders(Borders::ALL),
        popup,
    );
    let inner = popup.inner(Margin { horizontal: 1, vertical: 1 });
    let [list_area, _, hint_area] =
        Layout::vertical([Constraint::Length(inner.height.saturating_sub(2)), Constraint::Length(1), Constraint::Length(1)]).areas(inner);
    let items: Vec<ListItem> = if picker.entries.is_empty() {
        vec![ListItem::new(Span::styled(if picker.loading { "" } else { "  No recordings on the SD card" }, Style::default().fg(Color::DarkGray)))]
    } else {
        picker
            .entries
            .iter()
            .map(|r| {
                ListItem::new(format!(
                    "  {:<24} {:>7}  {:<8} {}",
                    r.name.as_deref().unwrap_or(&r.uuid),
                    r.duration.map(clock).unwrap_or_default(),
                    if r.gaze_overlay == Some(true) { "video" } else { "analysis" },
                    r.created.as_deref().unwrap_or("")
                ))
            })
            .collect()
    };
    let mut state = ListState::default();
    if !picker.entries.is_empty() {
        state.select(Some(picker.cursor));
    }
    frame.render_stateful_widget(
        List::new(items).highlight_style(Style::default().fg(Color::Black).bg(Color::White).add_modifier(Modifier::BOLD)).highlight_symbol("▶ "),
        list_area,
        &mut state,
    );
    frame.render_widget(
        Paragraph::new(Line::from(vec![key(" [↑↓]"), Span::raw(" Navigate  "), key("[↵]"), Span::raw(" Replay  "), key("[Esc]"), Span::raw(" Close")])),
        hint_area,
    );
}

fn spinner_str() -> &'static str {
    let ms = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
    SPINNER[(ms / 100) as usize % SPINNER.len()]
}

#[inline]
fn sep<'a>() -> Span<'a> {
    Span::styled(" │ ", Style::default().fg(Color::DarkGray))
}

fn draw_header(frame: &mut Frame, area: Rect, app: &App) {
    let (label, color) = match &app.mode {
        AppMode::Scanning => (format!("{} Scanning…", spinner_str()), Color::Yellow),
        AppMode::Connecting(name) => (format!("{} Connecting to {name}…", spinner_str()), Color::Yellow),
        AppMode::Connected { name, address } => {
            let tag = if app.simulated { "◆ simulated" } else { address.as_str() };
            (format!("● {name}  [{tag}]"), Color::Green)
        }
        AppMode::NoDevices => (format!("{} No units found — retrying…", spinner_str()), Color::Yellow),
        AppMode::Disconnected => (format!("{} Disconnected — retrying…", spinner_str()), Color::Red),
    };

    let view = match app.view {
        ViewMode::Gaze => "GAZE",
        ViewMode::Eyes => "EYES",
        ViewMode::Imu => "IMU",
        ViewMode::Video if app.replay.is_some() => "REPLAY",
        ViewMode::Video => "VIDEO",
    };
    let bat = app.battery.map(|b| format!("Bat {:.0}%", b * 100.0)).unwrap_or_else(|| "Bat N/A".into());

    let mut spans = vec![
        Span::styled(" TOBII G3 Monitor ", Style::default().fg(Color::White).add_modifier(Modifier::BOLD)),
        sep(),
        Span::styled(label, Style::default().fg(color).add_modifier(Modifier::BOLD)),
        sep(),
        Span::styled(view, Style::default().fg(Color::LightYellow).add_modifier(Modifier::BOLD)),
        sep(),
        Span::styled(bat, Style::default().fg(Color::White)),
        sep(),
        Span::styled(format!("gaze {:.0} Hz", app.gaze_rate()), Style::default().fg(Color::White)),
        sep(),
        Span::styled(format!("imu {:.0} Hz", app.imu_rate()), Style::default().fg(Color::White)),
    ];
    if app.recording.is_some() {
        spans.push(sep());
        spans.push(Span::styled("● REC", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)));
    }
    spans.push(Span::raw(" "));

    frame.render_widget(Paragraph::new(Line::from(spans)).block(Block::default().borders(Borders::ALL)), area);
}

// ── Gaze view ─────────────────────────────────────────────────────────────────

fn draw_gaze_view(frame: &mut Frame, area: Rect, app: &App) {
    // The scene map keeps the camera's 16:9 shape; the x/y charts take the rest.
    let fit_w = (f64::from(area.height.saturating_sub(2)) * SCENE_ASPECT * CELL_ASPECT) as u16 + 2;
    let map_w = fit_w.min(area.width * 65 / 100).max(20.min(area.width));
    let [map, charts] = Layout::horizontal([Constraint::Length(map_w), Constraint::Min(0)]).areas(area);
    draw_scene(frame, map, app);

    let [x_area, y_area] = Layout::vertical([Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)]).areas(charts);
    draw_gaze_axis(frame, x_area, app, 0, "x", AXIS_COLORS[0]);
    draw_gaze_axis(frame, y_area, app, 1, "y", AXIS_COLORS[1]);
}

fn draw_scene(frame: &mut Frame, area: Rect, app: &App) {
    // The trail is drawn as a scanpath — lines between successive samples —
    // broken wherever the eyes were lost, so a blink is not drawn as a jump.
    let trail: Vec<Option<(f64, f64)>> = app.recent_gaze(TRAIL_SECS).map(|(_, g)| g.gaze2d.map(|[x, y]| (x, 1.0 - y))).collect();
    let current = app.latest_gaze().and_then(|g| g.gaze2d);
    let marker = recent_marker(app);

    let title = match current {
        Some([x, y]) => format!(" Scene camera  x {x:.3}  y {y:.3} "),
        None if app.gaze.is_empty() => " Scene camera ".to_owned(),
        None => " Scene camera  — no gaze — ".to_owned(),
    };
    let border = if current.is_some() || app.gaze.is_empty() { Color::White } else { Color::Red };

    let canvas = Canvas::default()
        .block(
            Block::default()
                .title(Span::styled(title, Style::default().fg(Color::White).add_modifier(Modifier::BOLD)))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(border)),
        )
        .marker(symbols::Marker::Braille)
        .x_bounds([0.0, 1.0])
        .y_bounds([0.0, 1.0])
        .paint(move |ctx| {
            // Rule-of-thirds grid, as a viewfinder draws it.
            for f in [1.0 / 3.0, 2.0 / 3.0] {
                ctx.draw(&CanvasLine { x1: f, y1: 0.0, x2: f, y2: 1.0, color: Color::DarkGray });
                ctx.draw(&CanvasLine { x1: 0.0, y1: f, x2: 1.0, y2: f, color: Color::DarkGray });
            }
            ctx.layer();
            for pair in trail.windows(2) {
                if let [Some((x1, y1)), Some((x2, y2))] = *pair {
                    ctx.draw(&CanvasLine { x1, y1, x2, y2, color: Color::Cyan });
                }
            }
            let fixed: Vec<(f64, f64)> = trail.iter().flatten().copied().collect();
            ctx.draw(&Points { coords: &fixed, color: Color::LightCyan });
            if let Some([mx, my]) = marker {
                ctx.layer();
                let my = 1.0 - my;
                let (dx, dy) = (0.04, 0.04 * SCENE_ASPECT);
                ctx.draw(&CanvasLine { x1: mx - dx, y1: my - dy, x2: mx + dx, y2: my + dy, color: Color::LightGreen });
                ctx.draw(&CanvasLine { x1: mx - dx, y1: my + dy, x2: mx + dx, y2: my - dy, color: Color::LightGreen });
            }
            if let Some([x, y]) = current {
                ctx.layer();
                let y = 1.0 - y;
                let (dx, dy) = (0.025, 0.025 * SCENE_ASPECT);
                ctx.draw(&CanvasLine { x1: x - dx, y1: y, x2: x + dx, y2: y, color: Color::Yellow });
                ctx.draw(&CanvasLine { x1: x, y1: y - dy, x2: x, y2: y + dy, color: Color::Yellow });
            }
        });
    frame.render_widget(canvas, area);
}

fn draw_gaze_axis(frame: &mut Frame, area: Rect, app: &App, axis: usize, name: &str, color: Color) {
    let now = app.now();
    let start = now - WINDOW_SECS;
    let runs = segments(app.recent_gaze(WINDOW_SECS).map(|(t, g)| (t - start, g.gaze2d.map(|p| p[axis]))));
    let datasets: Vec<Dataset> = runs
        .iter()
        .map(|run| Dataset::default().marker(symbols::Marker::Braille).graph_type(GraphType::Line).style(Style::default().fg(color)).data(run))
        .collect();

    let latest = app.latest_gaze().and_then(|g| g.gaze2d).map(|p| format!("{:.3}", p[axis]));
    let title = format!(" gaze {name}  {} ", latest.unwrap_or_else(|| "—".into()));
    let chart = Chart::new(datasets)
        .block(
            Block::default()
                .title(Span::styled(title, Style::default().fg(color).add_modifier(Modifier::BOLD)))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(color)),
        )
        .x_axis(time_axis(WINDOW_SECS))
        .y_axis(Axis::default().bounds([0.0, 1.0]).labels(["0", "0.5", "1"]).style(Style::default().fg(Color::DarkGray)));
    frame.render_widget(chart, area);
}

fn time_axis(window: f64) -> Axis<'static> {
    Axis::default()
        .bounds([0.0, window])
        .labels([format!("-{window:.0}s"), format!("-{:.1}s", window / 2.0), "now".to_owned()])
        .style(Style::default().fg(Color::DarkGray))
}

// ── Eyes view ─────────────────────────────────────────────────────────────────

fn draw_eyes_view(frame: &mut Frame, area: Rect, app: &App) {
    let [pupil_area, detail_area] = Layout::vertical([Constraint::Min(8), Constraint::Length(9)]).areas(area);

    let now = app.now();
    let start = now - PUPIL_WINDOW_SECS;
    let left = segments(app.gaze.iter().map(|(t, g)| (t - start, g.left.pupil_diameter)));
    let right = segments(app.gaze.iter().map(|(t, g)| (t - start, g.right.pupil_diameter)));
    let values = app.gaze.iter().flat_map(|(_, g)| [g.left.pupil_diameter, g.right.pupil_diameter]).flatten();
    let bounds = fit_bounds(values, 1.0);

    let mut datasets: Vec<Dataset> = vec![];
    for (runs, color) in [(&left, LEFT_EYE), (&right, RIGHT_EYE)] {
        for run in runs {
            datasets.push(Dataset::default().marker(symbols::Marker::Braille).graph_type(GraphType::Line).style(Style::default().fg(color)).data(run));
        }
    }
    let latest = app.latest_gaze();
    let mm = |d: Option<f64>| d.map(|d| format!("{d:.2} mm")).unwrap_or_else(|| "—".into());
    let title = Line::from(vec![
        Span::styled(" Pupil diameter   ", Style::default().fg(Color::White).add_modifier(Modifier::BOLD)),
        Span::styled(format!("left {}", mm(latest.and_then(|g| g.left.pupil_diameter))), Style::default().fg(LEFT_EYE)),
        Span::raw("   "),
        Span::styled(format!("right {} ", mm(latest.and_then(|g| g.right.pupil_diameter))), Style::default().fg(RIGHT_EYE)),
    ]);
    let chart = Chart::new(datasets).block(Block::default().title(title).borders(Borders::ALL)).x_axis(time_axis(PUPIL_WINDOW_SECS)).y_axis(
        Axis::default()
            .bounds(bounds)
            .labels([format!("{:.1}", bounds[0]), format!("{:.1}", (bounds[0] + bounds[1]) / 2.0), format!("{:.1}", bounds[1])])
            .style(Style::default().fg(Color::DarkGray)),
    );
    frame.render_widget(chart, pupil_area);

    // Tracking quality over the chart window, and the latest geometry.
    let recent: Vec<&GazeSample> = app.recent_gaze(WINDOW_SECS).map(|(_, g)| g).collect();
    let pct = |f: &dyn Fn(&GazeSample) -> bool| {
        if recent.is_empty() {
            "  —".to_owned()
        } else {
            format!("{:3.0}%", 100.0 * recent.iter().filter(|g| f(g)).count() as f64 / recent.len() as f64)
        }
    };
    let v3 = |v: Option<[f64; 3]>, digits: usize| match v {
        Some([x, y, z]) => format!("({x:+.digits$}, {y:+.digits$}, {z:+.digits$})"),
        None => "—".to_owned(),
    };
    let dim = Style::default().fg(Color::DarkGray);
    let lines = vec![
        Line::from(vec![
            Span::styled(" gaze valid ", dim),
            Span::raw(pct(&|g| g.is_valid())),
            Span::styled("    left eye ", dim),
            Span::styled(pct(&|g| g.left.is_tracked()), Style::default().fg(LEFT_EYE)),
            Span::styled("    right eye ", dim),
            Span::styled(pct(&|g| g.right.is_tracked()), Style::default().fg(RIGHT_EYE)),
            Span::styled(format!("    over the last {WINDOW_SECS:.0} s"), dim),
        ]),
        Line::raw(""),
        Line::from(vec![Span::styled(" gaze 3D        ", dim), Span::raw(format!("{} mm", v3(latest.and_then(|g| g.gaze3d), 1)))]),
        Line::from(vec![
            Span::styled(" left  origin   ", dim),
            Span::styled(format!("{} mm", v3(latest.and_then(|g| g.left.gaze_origin), 1)), Style::default().fg(LEFT_EYE)),
            Span::styled("   direction ", dim),
            Span::styled(v3(latest.and_then(|g| g.left.gaze_direction), 3), Style::default().fg(LEFT_EYE)),
        ]),
        Line::from(vec![
            Span::styled(" right origin   ", dim),
            Span::styled(format!("{} mm", v3(latest.and_then(|g| g.right.gaze_origin), 1)), Style::default().fg(RIGHT_EYE)),
            Span::styled("   direction ", dim),
            Span::styled(v3(latest.and_then(|g| g.right.gaze_direction), 3), Style::default().fg(RIGHT_EYE)),
        ]),
        Line::raw(""),
        Line::styled(" origins are the cornea centres, in the glasses' frame (scene camera at 0)", dim),
    ];
    frame.render_widget(Paragraph::new(lines).block(Block::default().title(" Tracking ").borders(Borders::ALL)), detail_area);
}

// ── IMU view ──────────────────────────────────────────────────────────────────

fn draw_imu_view(frame: &mut Frame, area: Rect, app: &App) {
    let [a, g] = Layout::vertical([Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)]).areas(area);
    draw_xyz(frame, a, app, &app.accel, "Accelerometer", "m/s²", 2.0);
    draw_xyz(frame, g, app, &app.gyro, "Gyroscope", "°/s", 10.0);
}

fn draw_xyz(frame: &mut Frame, area: Rect, app: &App, buf: &VecDeque<(f64, [f64; 3])>, name: &str, unit: &str, min_span: f64) {
    let start = app.now() - WINDOW_SECS;
    let series: Vec<Vec<(f64, f64)>> = (0..3).map(|axis| buf.iter().map(|(t, v)| (t - start, v[axis])).collect()).collect();
    let bounds = fit_bounds(buf.iter().flat_map(|(_, v)| *v), min_span);

    let datasets: Vec<Dataset> = series
        .iter()
        .zip(AXIS_COLORS)
        .map(|(data, color)| Dataset::default().marker(symbols::Marker::Braille).graph_type(GraphType::Line).style(Style::default().fg(color)).data(data))
        .collect();

    let mut title = vec![Span::styled(format!(" {name}  "), Style::default().fg(Color::White).add_modifier(Modifier::BOLD))];
    if let Some((_, v)) = buf.back() {
        for ((label, value), color) in ["x", "y", "z"].iter().zip(v).zip(AXIS_COLORS) {
            title.push(Span::styled(format!("{label} {value:+7.2}  "), Style::default().fg(color)));
        }
        title.push(Span::styled(format!("{unit} "), Style::default().fg(Color::DarkGray)));
    }
    let chart = Chart::new(datasets).block(Block::default().title(Line::from(title)).borders(Borders::ALL)).x_axis(time_axis(WINDOW_SECS)).y_axis(
        Axis::default()
            .bounds(bounds)
            .labels([format!("{:+.1}", bounds[0]), format!("{:+.1}", (bounds[0] + bounds[1]) / 2.0), format!("{:+.1}", bounds[1])])
            .style(Style::default().fg(Color::DarkGray)),
    );
    frame.render_widget(chart, area);
}

// ── Footer ────────────────────────────────────────────────────────────────────

fn key_owned(s: String) -> Span<'static> {
    Span::styled(s, Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD))
}

#[inline]
fn key(s: &str) -> Span<'_> {
    Span::styled(s, Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD))
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &App) {
    let keys = Line::from(vec![
        Span::raw(" "),
        key("[Tab]"),
        Span::raw("Units  "),
        key("[1]"),
        Span::raw("Gaze  "),
        key("[2]"),
        Span::raw("Eyes  "),
        key("[3]"),
        Span::raw("IMU  "),
        key("[4]"),
        Span::raw("Video  "),
        key("[o]"),
        Span::raw("Replay  "),
        key("[Space]"),
        Span::raw(if app.replay.is_some() && app.view == ViewMode::Video {
            "Play/pause  "
        } else if app.recording.is_some() {
            "Stop rec  "
        } else {
            "Record  "
        }),
        key("[m]"),
        Span::raw("Mark  "),
        key("[k]"),
        Span::raw("Calibrate  "),
    ]);
    let mut templates: Vec<Span> = vec![];
    for t in app.templates.iter().filter(|t| t.shortcut.is_some()) {
        templates.push(key_owned(format!("[{}]", t.shortcut.as_deref().unwrap())));
        templates.push(Span::raw(format!("{}  ", t.label)));
    }
    let replay_keys: Vec<Span> = if app.replay.is_some() && app.view == ViewMode::Video {
        vec![key("[←→]"), Span::raw("Seek  "), key("[Esc]"), Span::raw("Close replay  ")]
    } else {
        vec![]
    };
    let keys2 = Line::from(
        [
            vec![Span::raw(" ")],
            replay_keys,
            templates,
            vec![
                key("[p]"),
                Span::raw("Pause  "),
                key("[r]"),
                Span::raw("Resume  "),
                key("[c]"),
                Span::raw("Clear  "),
                key("[s]"),
                Span::raw("Rescan  "),
                key("[d]"),
                Span::raw("Disconnect  "),
                key("[q]"),
                Span::raw("Quit"),
                if app.paused { Span::styled("   ⏸ PAUSED", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)) } else { Span::raw("") },
            ],
        ]
        .concat(),
    );

    let status = match (&app.status, &app.mode) {
        (Some((text, color, at)), _) if at.elapsed().as_secs_f64() < STATUS_SECS => Line::styled(format!(" {text}"), Style::default().fg(*color)),
        (_, AppMode::NoDevices | AppMode::Disconnected) => {
            let hint = if cfg!(target_os = "macos") {
                " No unit found. Same network as the glasses? On macOS, allow the terminal under System Settings → Privacy & Security → Local Network."
            } else {
                " No unit found. Is it on, and on this network? Multicast blocked? Try --host <address>."
            };
            let detail = app.last_error.as_deref().map(|e| format!(" ({e})")).unwrap_or_default();
            Line::styled(format!("{hint}{detail}"), Style::default().fg(Color::Yellow))
        }
        _ => Line::raw(""),
    };

    frame.render_widget(Paragraph::new(vec![keys, keys2, status]).block(Block::default().borders(Borders::TOP)), area);
}

// ── Device picker overlay ─────────────────────────────────────────────────────

fn draw_device_picker(frame: &mut Frame, area: Rect, app: &App) {
    let n = app.picker_entries.len().max(1);
    let box_h = n as u16 + 6;
    let box_w = (area.width * 60 / 100).max(56).min(area.width);
    let x = area.x + (area.width.saturating_sub(box_w)) / 2;
    let y = area.y + (area.height.saturating_sub(box_h)) / 2;
    let popup = Rect::new(x, y, box_w, box_h.min(area.height));

    frame.render_widget(Clear, popup);
    let title = if app.picker_scanning {
        format!(" {} Scanning…  ({} found) ", spinner_str(), app.picker_entries.len())
    } else {
        format!(" Select Unit  ({} found) ", app.picker_entries.len())
    };
    frame.render_widget(
        Block::default().title(Span::styled(title, Style::default().fg(Color::White).add_modifier(Modifier::BOLD))).borders(Borders::ALL),
        popup,
    );

    let inner = popup.inner(Margin { horizontal: 1, vertical: 1 });
    let [list_area, _, hint_area] =
        Layout::vertical([Constraint::Length(inner.height.saturating_sub(3)), Constraint::Length(1), Constraint::Length(2)]).areas(inner);

    let items: Vec<ListItem> = if app.picker_entries.is_empty() {
        vec![ListItem::new(Span::styled("  No units found — press [s] to scan", Style::default().fg(Color::DarkGray)))]
    } else {
        app.picker_entries
            .iter()
            .enumerate()
            .map(|(i, entry)| {
                let connected = app.picker_connected_idx == Some(i);
                let (bullet, color, suffix) = if connected { ("● ", Color::Green, "  ← connected") } else { ("  ", Color::White, "") };
                ListItem::new(Span::styled(format!("{bullet}{entry}{suffix}"), Style::default().fg(color)))
            })
            .collect()
    };
    let mut list_state = ListState::default();
    if !app.picker_entries.is_empty() {
        list_state.select(Some(app.picker_cursor));
    }
    frame.render_stateful_widget(
        List::new(items).highlight_style(Style::default().fg(Color::Black).bg(Color::White).add_modifier(Modifier::BOLD)).highlight_symbol("▶ "),
        list_area,
        &mut list_state,
    );
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(vec![
                key(" [↑↓]"),
                Span::raw(" Navigate  "),
                key("[↵]"),
                Span::raw(" Connect  "),
                key("[s]"),
                Span::raw(" Rescan  "),
                key("[Esc]"),
                Span::raw(" Close"),
            ]),
            Line::styled(" Units answering on the network, refreshed after every scan", Style::default().fg(Color::DarkGray)),
        ]),
        hint_area,
    );
}

// ── Video sources ─────────────────────────────────────────────────────────────

type PendingVideo = oneshot::Receiver<std::result::Result<tui_video::VideoSource, String>>;

/// Start live video from the unit's RTSP stream, in the background.
fn start_live(addr: std::net::SocketAddr) -> PendingVideo {
    let (tx, rx) = oneshot::channel();
    tokio::task::spawn_blocking(move || {
        #[cfg(feature = "video")]
        let result = tobii::live::LiveVideo::start(addr, tobii::live::LIVE_ALL)
            .map(tui_video::VideoSource::Live)
            .map_err(|e| format!("live video from rtsp://{addr}{}: {e:#}", tobii::live::LIVE_ALL));
        #[cfg(not(feature = "video"))]
        let result = {
            let _ = addr;
            Err("live video needs the `video` feature".to_owned())
        };
        let _ = tx.send(result);
    });
    rx
}

/// Replay a recording folder of any model (Glasses 2, 3 or X).
fn start_local_replay(path: String, part: usize) -> PendingVideo {
    let (tx, rx) = oneshot::channel();
    tokio::task::spawn_blocking(move || {
        let result = (|| {
            #[cfg(feature = "video")]
            {
                let rec = tobii::formats::Recording::open(&path)?;
                let n = rec.parts.len();
                let p = rec.parts.get(part).ok_or_else(|| anyhow::anyhow!("the recording has {n} segment(s)"))?;
                let video = p.video.clone().ok_or_else(|| anyhow::anyhow!("no scene video"))?;
                let gaze = if rec.gaze_overlay { vec![] } else { p.gaze()? };
                let mut name = format!("{} · {}", rec.name.clone().unwrap_or_else(|| "recording".into()), rec.model.name());
                if n > 1 {
                    name.push_str(&format!(" · segment {}/{n}", part + 1));
                }
                anyhow::Ok(tui_video::VideoSource::Replay(tui_video::Player::open(name, &video, gaze, false)?))
            }
            #[cfg(not(feature = "video"))]
            {
                let _ = (&path, part);
                anyhow::bail!("replay needs the `video` feature")
            }
        })();
        let _ = tx.send(result.map_err(|e| format!("{e:#}")));
    });
    rx
}

/// Connect to a Glasses 2 unit: its live data into the views, and its
/// live video when it comes.
fn start_g2(host: String, app: Arc<Mutex<App>>) -> PendingVideo {
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let result = async {
            let g2 = tobii::g2_client::G2Client::connect_host(&host).await?;
            let st = g2.status().await?;
            {
                let mut s = app.lock().unwrap();
                s.mode = AppMode::Connected { name: st.serial.clone().unwrap_or_else(|| "Glasses 2".into()), address: g2.address.to_string() };
                s.battery = st.battery_level;
            }
            let thresholds = g2.configuration().await.ok().map(|c| tobii::alerts::Thresholds::from_g2_configuration(&c)).unwrap_or_default();
            app.lock().unwrap().show_alerts(&tobii::alerts::alerts(&tobii::alerts::UnitHealth::from(&st), &thresholds));
            let (events, live) = g2.live().await?;
            spawn_event_task(events, Arc::clone(&app));
            // The live data runs as long as its handle lives: for the session.
            tokio::spawn(async move {
                let _live = live;
                std::future::pending::<()>().await;
            });
            #[cfg(feature = "video")]
            {
                anyhow::Ok(tui_video::VideoSource::Live(g2.live_video().await?))
            }
            #[cfg(not(feature = "video"))]
            {
                anyhow::bail!("live video needs the `video` feature")
            }
        }
        .await;
        let _ = tx.send(result.map_err(|e| format!("{e:#}")));
    });
    rx
}

/// Fetch a recording's video and gaze, and start replaying it.
fn start_replay(h: G3Handle, recording: tobii::types::RecordingInfo, app: Arc<Mutex<App>>) -> PendingVideo {
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let result = async {
            #[cfg(feature = "video")]
            {
                let uuid = recording.uuid.clone();
                let name = recording.name.clone().unwrap_or_else(|| uuid.clone());
                let index = h.recording_index(&uuid).await?;
                let video = index.scene_video.clone().ok_or_else(|| anyhow::anyhow!("no scene video"))?;
                let tmp = std::env::temp_dir().join(format!("tobii-replay-{}-{uuid}.mp4", std::process::id()));
                let progress_app = Arc::clone(&app);
                h.download_recording_file(&uuid, &video, &tmp, move |done, total| {
                    let pct = total.map(|t| format!(" {:.0}%", 100.0 * done as f64 / t.max(1) as f64)).unwrap_or_default();
                    progress_app.lock().unwrap().video_note = Some(format!("fetching the scene video{pct}"));
                })
                .await?;
                let gaze = if index.gaze_overlay { vec![] } else { h.recording_gaze(&uuid).await? };
                let player = tokio::task::spawn_blocking(move || tui_video::Player::open(name, &tmp, gaze, true)).await??;
                anyhow::Ok(tui_video::VideoSource::Replay(player))
            }
            #[cfg(not(feature = "video"))]
            {
                let _ = (&h, &recording, &app);
                anyhow::bail!("replay needs the `video` feature")
            }
        }
        .await;
        let _ = tx.send(result.map_err(|e| format!("{e:#}")));
    });
    rx
}

// ── Entry point ───────────────────────────────────────────────────────────────

const HELP: &str = "\
tui — live gaze and IMU from Tobii Pro Glasses 3

USAGE
    tui [--host <ADDR>] [--rtsp <ADDR:PORT>] [--simulate]
    tui --open <DIR> [--segment N]
    tui --g2 <ADDR>

    --host <ADDR>   connect to this address or host name rather than scanning
                    (default: $TOBII_HOST, when set)
    --rtsp <ADDR>   take live video from here (default: the unit, port 8554)
    --simulate      run a mock unit in-process and connect to it
    --open <DIR>    replay a recording folder of any model — Glasses 3, Glasses 2
                    (--segment N for a later segment) or Glasses X — no unit needed
    --g2 <ADDR>     a Tobii Pro Glasses 2 unit: live gaze, IMU and scene video
    -h, --help      this
";

/// Called from `bin/tui.rs`, which is the binary's entry point; this is the body.
#[tokio::main]
pub async fn run() -> Result<()> {
    use std::io::IsTerminal as _;

    let mut host: Option<String> = std::env::var(tobii::g3_client::HOST_ENV).ok().filter(|h| !h.trim().is_empty());
    let mut rtsp: Option<std::net::SocketAddr> = None;
    let mut simulate = false;
    let mut open: Option<String> = None;
    let mut segment = 1usize;
    let mut g2_host: Option<String> = None;
    let mut argv = std::env::args().skip(1);
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "--host" => host = Some(argv.next().ok_or_else(|| anyhow::anyhow!("--host needs an address"))?),
            "--simulate" => simulate = true,
            "--open" => open = Some(argv.next().ok_or_else(|| anyhow::anyhow!("--open needs a recording folder"))?),
            "--segment" => {
                let given = argv.next().ok_or_else(|| anyhow::anyhow!("--segment needs a number"))?;
                segment = given.parse::<usize>().map_err(|_| anyhow::anyhow!("--segment wants a number, got {given:?}"))?.max(1);
            }
            "--g2" => g2_host = Some(argv.next().ok_or_else(|| anyhow::anyhow!("--g2 needs a Glasses 2 unit's address"))?),
            "--rtsp" => {
                let given = argv.next().ok_or_else(|| anyhow::anyhow!("--rtsp needs an address:port"))?;
                rtsp = Some(given.parse().map_err(|_| anyhow::anyhow!("--rtsp wants an address:port, got {given:?}"))?);
            }
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            other => anyhow::bail!("unknown argument {other:?} — see --help"),
        }
    }

    if !io::stdout().is_terminal() {
        eprintln!("Error: the tobii tui requires a real terminal (TTY).");
        eprintln!("Run it directly in a terminal emulator, not piped or redirected.");
        std::process::exit(1);
    }

    // ── Logging ─────────────────────────────────────────────────────────────
    // To a file, so it never draws over the display. RUST_LOG=debug for the
    // whole conversation with the unit.
    if let Ok(file) = std::fs::File::create("tobii-tui.log") {
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).target(env_logger::Target::Pipe(Box::new(file))).init();
    }

    let app = Arc::new(Mutex::new(App::new()));

    if simulate {
        let addr = mock::spawn_with(mock::Options { real_video: true, ..Default::default() }).await;
        host = Some(addr.to_string());
        #[cfg(feature = "video")]
        {
            rtsp = Some(mock::video::spawn_rtsp());
        }
        app.lock().unwrap().simulated = true;
    }
    match tobii::user_events::EventTemplates::load_default() {
        Ok(t) => app.lock().unwrap().templates = t.templates,
        Err(e) => log::warn!("event templates: {e:#}"),
    }

    // ── Session state (owned by the main task) ────────────────────────────────
    let mut devices: Vec<G3Device> = vec![];
    let mut connected_idx: Option<usize> = None;
    let mut handle: Option<G3Handle> = None;
    let mut pending_scan: Option<oneshot::Receiver<ScanResult>> = None;
    let mut pending_connect: Option<oneshot::Receiver<Option<ConnectOutcome>>> = None;
    let mut retry_at: Option<tokio::time::Instant> = None;
    let config = G3ClientConfig::default();
    let mut video: Option<tui_video::VideoSource> = None;
    let mut pending_video: Option<PendingVideo> = None;
    type PendingRecordings = oneshot::Receiver<std::result::Result<Vec<tobii::types::RecordingInfo>, String>>;
    let mut pending_recordings: Option<PendingRecordings> = None;

    if let Some(path) = open.clone() {
        // A recording on disk, of any model: replay, no unit.
        let mut s = app.lock().unwrap();
        s.mode = AppMode::Connected { name: "recording".into(), address: path.clone() };
        s.view = ViewMode::Video;
        s.video_note = Some(format!("opening {path} …"));
        drop(s);
        pending_video = Some(start_local_replay(path, segment - 1));
    } else if let Some(h) = g2_host.clone() {
        // A Glasses 2 unit: live gaze, IMU and video, no recording controls.
        {
            let mut s = app.lock().unwrap();
            s.mode = AppMode::Connecting(h.clone());
            s.view = ViewMode::Video;
        }
        pending_video = Some(start_g2(h, Arc::clone(&app)));
    } else {
        app.lock().unwrap().picker_scanning = true;
        pending_scan = pending_scan.or(Some(start_scan(config.clone(), host.clone())));
    }

    // ── Terminal setup ────────────────────────────────────────────────────────
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;
    let tick = Duration::from_millis(33); // ~30 FPS

    'main: loop {
        // ── 1. Collect finished scan results ─────────────────────────────────
        if let Some(ref mut rx) = pending_scan {
            if let Ok(scan) = rx.try_recv() {
                pending_scan = None;
                devices = scan.devices;
                {
                    let mut s = app.lock().unwrap();
                    s.picker_entries = devices.iter().map(device_entry).collect();
                    s.picker_scanning = false;
                    if devices.is_empty() {
                        s.mode = AppMode::NoDevices;
                        if let Some(err) = scan.error {
                            s.last_error = Some(err);
                        }
                    }
                }
                if devices.is_empty() {
                    retry_at = Some(tokio::time::Instant::now() + Duration::from_secs(RETRY_SECS));
                } else if handle.is_none() && pending_connect.is_none() {
                    pending_connect = Some(start_connect(0, devices[0].clone(), Arc::clone(&app), config.clone()));
                }
            }
        }

        // ── 1b. Collect finished connection attempt ───────────────────────────
        if let Some(ref mut rx) = pending_connect {
            if let Ok(result) = rx.try_recv() {
                pending_connect = None;
                if let Some(outcome) = result {
                    {
                        let mut s = app.lock().unwrap();
                        s.mode = AppMode::Connected { name: outcome.handle.name(), address: outcome.handle.address().to_string() };
                        s.last_error = None;
                        s.paused = false;
                        s.picker_connected_idx = Some(outcome.device_idx);
                    }
                    connected_idx = Some(outcome.device_idx);
                    handle = Some(outcome.handle);
                    spawn_event_task(outcome.rx, Arc::clone(&app));
                } else {
                    connected_idx = None;
                    devices.clear();
                    restart_scan(&app, &mut pending_scan, &mut retry_at, RECONNECT_DELAY_SECS);
                }
            }
        }

        // ── 2. Detect unexpected disconnection ───────────────────────────────
        {
            let is_disconnected = matches!(app.lock().unwrap().mode, AppMode::Disconnected);
            if is_disconnected && handle.is_some() {
                handle = None;
                if matches!(video.as_ref().map(|v| v.replay().is_none()), Some(true)) {
                    video = None; // live video went with the unit; a replay stays
                }
                connected_idx = None;
                devices.clear();
                restart_scan(&app, &mut pending_scan, &mut retry_at, RECONNECT_DELAY_SECS);
            }
        }

        // ── 3. Fire pending retry scan ────────────────────────────────────────
        if let Some(t) = retry_at {
            if tokio::time::Instant::now() >= t && pending_scan.is_none() && pending_connect.is_none() {
                retry_at = None;
                let mut s = app.lock().unwrap();
                s.mode = AppMode::Scanning;
                s.picker_scanning = true;
                drop(s);
                pending_scan = Some(start_scan(config.clone(), host.clone()));
            }
        }

        // ── 3b. Video ─────────────────────────────────────────────────────────
        if let Some(rx) = pending_video.as_mut() {
            if let Ok(result) = rx.try_recv() {
                pending_video = None;
                match result {
                    Ok(source) => {
                        video = Some(source);
                        app.lock().unwrap().video_note = None;
                    }
                    Err(e) => app.lock().unwrap().video_note = Some(e),
                }
            }
        }
        if let Some(rx) = pending_recordings.as_mut() {
            if let Ok(result) = rx.try_recv() {
                pending_recordings = None;
                let mut s = app.lock().unwrap();
                match result {
                    Ok(list) => {
                        if let Some(p) = s.recording_picker.as_mut() {
                            p.entries = list;
                            p.loading = false;
                        }
                    }
                    Err(e) => {
                        s.recording_picker = None;
                        s.set_status(format!("recordings: {e}"), Color::Red);
                    }
                }
            }
        }
        {
            let mut s = app.lock().unwrap();
            match &video {
                Some(v) => {
                    s.video_frame = v.latest();
                    s.video_pts = v.latest_pts();
                    s.replay = v.replay();
                    if let Some(e) = v.error() {
                        s.video_note = Some(e);
                    }
                }
                None => {
                    s.video_frame = None;
                    s.replay = None;
                }
            }
        }

        // ── 4. Render ─────────────────────────────────────────────────────────
        {
            let s = app.lock().unwrap();
            terminal.draw(|f| draw(f, &s))?;
        }

        // ── 5. Handle keyboard ────────────────────────────────────────────────
        if !event::poll(tick)? {
            continue;
        }
        let Event::Key(key) = event::read()? else {
            continue;
        };

        // In raw mode Ctrl+C is a key event, not SIGINT.
        let ctrl_c = key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c');
        if key.code == KeyCode::Char('q') || ctrl_c {
            break 'main;
        }

        let rescan = |app: &Arc<Mutex<App>>, pending_scan: &mut Option<_>, retry_at: &mut Option<_>| {
            if pending_scan.is_none() {
                *retry_at = None;
                let mut s = app.lock().unwrap();
                s.mode = if handle.is_some() { s.mode.clone() } else { AppMode::Scanning };
                s.picker_scanning = true;
                drop(s);
                *pending_scan = Some(start_scan(config.clone(), host.clone()));
            }
        };

        // ── Recording picker keys ─────────────────────────────────────────────
        if app.lock().unwrap().recording_picker.is_some() {
            let mut s = app.lock().unwrap();
            let picker = s.recording_picker.as_mut().unwrap();
            match key.code {
                KeyCode::Esc => s.recording_picker = None,
                KeyCode::Up => picker.cursor = picker.cursor.saturating_sub(1),
                KeyCode::Down => picker.cursor = (picker.cursor + 1).min(picker.entries.len().saturating_sub(1)),
                KeyCode::Enter => {
                    if let (Some(r), Some(h)) = (picker.entries.get(picker.cursor).cloned(), handle.clone()) {
                        s.recording_picker = None;
                        s.view = ViewMode::Video;
                        s.video_note = Some(format!("opening {}…", r.name.as_deref().unwrap_or(&r.uuid)));
                        drop(s);
                        video = None;
                        pending_video = Some(start_replay(h, r, Arc::clone(&app)));
                    }
                }
                _ => {}
            }
            continue;
        }

        // ── Replay keys, in the video view ────────────────────────────────────
        #[cfg(feature = "video")]
        if app.lock().unwrap().view == ViewMode::Video {
            if let Some(tui_video::VideoSource::Replay(player)) = &video {
                match key.code {
                    KeyCode::Char(' ') => {
                        player.toggle_pause();
                        continue;
                    }
                    KeyCode::Left => {
                        player.seek_by(-5.0);
                        continue;
                    }
                    KeyCode::Right => {
                        player.seek_by(5.0);
                        continue;
                    }
                    KeyCode::Esc => {
                        video = None;
                        app.lock().unwrap().video_note = Some("replay closed — [4] for live video, [o] for another recording".into());
                        continue;
                    }
                    _ => {}
                }
            }
        }

        // ── Picker overlay keys ───────────────────────────────────────────────
        if app.lock().unwrap().show_picker {
            match key.code {
                KeyCode::Esc => app.lock().unwrap().show_picker = false,
                KeyCode::Char('s') => rescan(&app, &mut pending_scan, &mut retry_at),
                KeyCode::Up => {
                    let mut s = app.lock().unwrap();
                    s.picker_cursor = s.picker_cursor.saturating_sub(1);
                }
                KeyCode::Down => {
                    let mut s = app.lock().unwrap();
                    let max = s.picker_entries.len().saturating_sub(1);
                    s.picker_cursor = (s.picker_cursor + 1).min(max);
                }
                KeyCode::Enter => {
                    let cursor = app.lock().unwrap().picker_cursor;
                    if cursor < devices.len() && Some(cursor) != connected_idx {
                        retry_at = None;
                        if let Some(h) = handle.take() {
                            tokio::spawn(async move {
                                let _ = h.disconnect().await;
                            });
                        }
                        connected_idx = None;
                        pending_connect = Some(start_connect(cursor, devices[cursor].clone(), Arc::clone(&app), config.clone()));
                    } else {
                        app.lock().unwrap().show_picker = false;
                    }
                }
                _ => {}
            }
            continue;
        }

        // ── Normal-view keys ──────────────────────────────────────────────────
        match key.code {
            KeyCode::Esc => break 'main,
            KeyCode::Tab => {
                let mut s = app.lock().unwrap();
                s.show_picker = true;
                if let Some(ci) = connected_idx {
                    s.picker_cursor = ci;
                }
            }
            KeyCode::Char('1') => app.lock().unwrap().view = ViewMode::Gaze,
            KeyCode::Char('2') => app.lock().unwrap().view = ViewMode::Eyes,
            KeyCode::Char('3') => app.lock().unwrap().view = ViewMode::Imu,
            KeyCode::Char('4') => {
                app.lock().unwrap().view = ViewMode::Video;
                let live_running = matches!(video.as_ref().map(|v| v.replay().is_none()), Some(true));
                if !live_running && pending_video.is_none() {
                    let addr = rtsp.or_else(|| handle.as_ref().map(|h| std::net::SocketAddr::new(h.address().ip(), tobii::live::RTSP_PORT)));
                    match addr {
                        Some(a) => {
                            video = None;
                            app.lock().unwrap().video_note = Some(format!("connecting to rtsp://{a}{}…", tobii::live::LIVE_ALL));
                            pending_video = Some(start_live(a));
                        }
                        None => app.lock().unwrap().video_note = Some("not connected".into()),
                    }
                }
            }
            KeyCode::Char('o') => {
                if let Some(h) = handle.clone() {
                    app.lock().unwrap().recording_picker = Some(RecordingPicker { entries: vec![], cursor: 0, loading: true });
                    let (tx, rx) = oneshot::channel();
                    tokio::spawn(async move {
                        let _ = tx.send(h.recordings().await.map_err(|e| format!("{e:#}")));
                    });
                    pending_recordings = Some(rx);
                }
            }
            KeyCode::Char('s') => rescan(&app, &mut pending_scan, &mut retry_at),
            KeyCode::Char('d') => {
                if let Some(h) = handle.take() {
                    // The event task sees Disconnected and the loop rescans.
                    tokio::spawn(async move {
                        let _ = h.disconnect().await;
                    });
                }
            }
            KeyCode::Char('c') => {
                let mut s = app.lock().unwrap();
                s.gaze.clear();
                s.accel.clear();
                s.gyro.clear();
            }
            KeyCode::Char('p') => {
                app.lock().unwrap().paused = true;
                spawn_command(&app, &handle, "pause", |h| async move { h.pause().await.map(|_| None) });
            }
            KeyCode::Char('r') => {
                app.lock().unwrap().paused = false;
                spawn_command(&app, &handle, "resume", |h| async move { h.resume().await.map(|_| None) });
            }
            KeyCode::Char(' ') => {
                let recording = app.lock().unwrap().recording.is_some();
                if recording {
                    spawn_command(&app, &handle, "stop recording", |h| async move { h.stop_recording().await.map(|_| None) });
                } else {
                    spawn_command(&app, &handle, "start recording", |h| async move { h.start_recording().await.map(|_| None) });
                }
            }
            KeyCode::Char('m') => {
                // A user event on the recording, at the recorder's running
                // time.
                app.lock().unwrap().markers_sent += 1;
                spawn_command(&app, &handle, "mark event", |h| async move {
                    let e = h.mark_event("Untitled", None).await?;
                    // Also on the live event signal, for other clients.
                    let _ = h.send_event("marker", json!({ "id": e.id })).await;
                    Ok(Some(format!("marked an event at {}", clock(e.timestamp))))
                });
            }
            KeyCode::Char('k') => {
                app.lock().unwrap().set_status("calibrating — look at the calibration card…", Color::LightYellow);
                spawn_command(&app, &handle, "calibrate", |h| async move {
                    // Show where the card is while calibrating.
                    let markers = h.calibration_markers().await.ok();
                    tokio::time::sleep(Duration::from_millis(600)).await;
                    let ok = h.calibrate().await?;
                    tokio::time::sleep(Duration::from_millis(600)).await;
                    drop(markers);
                    Ok(Some(if ok { "calibration succeeded".to_owned() } else { "calibration failed — is the card in view?".to_owned() }))
                });
            }
            KeyCode::Char(c) => {
                let template = app.lock().unwrap().templates.iter().find(|t| t.shortcut.as_deref() == Some(c.encode_utf8(&mut [0; 4]))).cloned();
                if let Some(t) = template {
                    spawn_command(&app, &handle, "mark event", move |h| async move {
                        let e = h.mark_template(&t).await?;
                        Ok(Some(format!("marked {:?} at {}", t.label, clock(e.timestamp))))
                    });
                }
            }
            _ => {}
        }
    }

    // ── Teardown ──────────────────────────────────────────────────────────────
    if let Some(h) = handle {
        let _ = h.disconnect().await;
    }
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use tobii::types::EyeData;

    /// An app holding a few seconds of the mock wearer's gaze and motion.
    fn filled_app() -> App {
        let mut app = App::new();
        app.mode = AppMode::Connected { name: mock::SERIAL.into(), address: "192.168.75.51:80".into() };
        app.battery = Some(0.87);
        app.recording = Some("abc".into());
        // Back-date the epoch so samples can be stamped over the past 6 s.
        app.epoch = Instant::now() - Duration::from_secs(6);
        for i in 0..300 {
            let t = f64::from(i) * 0.02;
            let blink = t % 4.0 > 3.85;
            let (x, y) = mock::gaze_at(t);
            let eye = |p: f64| EyeData {
                gaze_origin: Some([31.0, -6.0, -25.0]),
                gaze_direction: Some([0.1, -0.05, 0.99]),
                pupil_diameter: Some(p + 0.2 * (t / 2.0).sin()),
                blink: None,
            };
            let g = GazeSample {
                timestamp: Some(t),
                gaze2d: (!blink).then_some([x, y]),
                gaze3d: (!blink).then_some([10.0, -5.0, 600.0]),
                left: if blink { EyeData::default() } else { eye(3.2) },
                right: if blink { EyeData::default() } else { eye(3.05) },
            };
            app.gaze.push_back((t, g));
        }
        // A frame of video: the mock's scene, at 320×180.
        let (w, h) = (320u32, 180u32);
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        for (i, px) in bgra.chunks_exact_mut(4).enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            let white = (140..180).contains(&x) && (70..110).contains(&y);
            px.copy_from_slice(&if white { [235, 235, 235, 255] } else { [(60 + y / 2) as u8, (40 + x / 3) as u8, 16, 255] });
        }
        app.video_frame = Some(Arc::new(tobii::video::Frame { time: 1.0, duration: 0.04, width: w, height: h, bgra }));
        app.marker = Some((Instant::now(), tobii::system::CalibrationMarker { timestamp: None, position2d: Some([0.2, 0.3]), position3d: None }));
        for i in 0..500 {
            let t = 1.0 + f64::from(i) * 0.01;
            app.accel.push_back((t, [0.3 * (t * 2.0).sin(), -9.78, 0.4]));
            app.gyro.push_back((t, [4.0 * (t * 2.0).cos(), 1.5 * (t * 2.0).sin(), 0.2]));
        }
        app
    }

    fn render(app: &App, w: u16, h: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        terminal.draw(|f| draw(f, app)).unwrap();
        let buf = terminal.backend().buffer().clone();
        (0..h).map(|y| (0..w).map(|x| buf[(x, y)].symbol().to_owned()).collect::<String>()).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn every_view_renders_at_every_size() {
        let mut app = filled_app();
        for view in [ViewMode::Gaze, ViewMode::Eyes, ViewMode::Imu, ViewMode::Video] {
            app.view = view;
            for (w, h) in [(120, 36), (80, 24), (40, 12), (10, 5), (3, 2)] {
                let _ = render(&app, w, h);
            }
        }
        app.show_picker = true;
        app.picker_entries = vec!["TG03B-080200000042  [192.168.75.51 on en0]".into()];
        let _ = render(&app, 100, 30);
        app.show_picker = false;
        app.recording_picker = Some(RecordingPicker { entries: vec![], cursor: 0, loading: true });
        let _ = render(&app, 100, 30);
        let empty = App::new();
        let _ = render(&empty, 100, 30);
    }

    /// `cargo test --bin tobii-tui -- --ignored --nocapture show` prints each view.
    #[test]
    #[ignore = "prints screens for a person to look at"]
    fn show() {
        let mut app = filled_app();
        for view in [ViewMode::Gaze, ViewMode::Eyes, ViewMode::Imu, ViewMode::Video] {
            app.view = view;
            println!("{}\n", render(&app, 120, 34));
        }
        app.show_picker = true;
        app.picker_entries = vec!["TG03B-080200000042  [192.168.75.51 on en0]".into(), "TG03B-080200005381  [169.254.12.7 on en7]".into()];
        app.picker_connected_idx = Some(0);
        println!("{}", render(&app, 120, 34));
    }

    #[test]
    fn video_view_shows_the_picture_gaze_and_marker() {
        let mut app = filled_app();
        app.view = ViewMode::Video;
        let mut terminal = Terminal::new(TestBackend::new(120, 34)).unwrap();
        terminal.draw(|f| draw(f, &app)).unwrap();
        let buf = terminal.backend().buffer().clone();
        let (mut white, mut red, mut green) = (vec![], 0, vec![]);
        for y in 0..34 {
            for x in 0..120 {
                let cell = &buf[(x, y)];
                for c in [cell.fg, cell.bg] {
                    if let Color::Rgb(r, g, b) = c {
                        if r > 220 && g > 220 && b > 220 {
                            white.push((x, y));
                        }
                        if r > 180 && g < 90 && b < 90 {
                            red += 1;
                        }
                        if g > 200 && r < 80 {
                            green.push((x, y));
                        }
                    }
                }
            }
        }
        assert!(!white.is_empty(), "the white square is drawn");
        let cx = white.iter().map(|p| f64::from(p.0)).sum::<f64>() / white.len() as f64;
        assert!((cx - 60.0).abs() < 6.0, "white square centred, at column {cx}");
        assert!(red > 10, "the live gaze ring is drawn ({red} red cells)");
        assert!(!green.is_empty(), "the calibration marker is drawn");
        let gx = green.iter().map(|p| f64::from(p.0)).sum::<f64>() / green.len() as f64;
        assert!(gx < 50.0, "marker on the left, where 0.2 is ({gx})");
    }

    #[test]
    fn segments_break_at_gaps() {
        let runs = segments([(0.0, Some(1.0)), (1.0, None), (2.0, Some(2.0)), (3.0, Some(3.0))].into_iter());
        assert_eq!(runs, vec![vec![(0.0, 1.0)], vec![(2.0, 2.0), (3.0, 3.0)]]);
    }
}
