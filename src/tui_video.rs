//! Video in the TUI: the live scene camera, and replay of a recording.
//!
//! Frames are drawn with half-block characters — each cell is two pixels,
//! the top as the foreground colour of `▀` and the bottom as its background —
//! so a 160-column terminal shows a 160×90 picture of the scene, in true
//! colour. The gaze ring and the calibration marker are drawn at that
//! resolution, on top.
//!
//! Live video is [`tobii::live::LiveVideo`]; replay is a [`Player`] thread
//! over [`tobii::video::VideoReader`], drawing the recording's own gaze.
//! Both need the `video` feature.

use std::sync::Arc;

use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};

use tobii::video::{draw_gaze, Frame, OverlayStyle, PixelOrder};

/// What the replay is doing.
#[derive(Clone, Debug)]
pub struct ReplayState {
    pub name: String,
    pub position: f64,
    pub duration: f64,
    pub paused: bool,
}

/// Draw `frame` into `cols × rows` cells, with the live gaze ring and the
/// calibration marker when given.
pub fn render(frame: &Frame, cols: u16, rows: u16, gaze: Option<[f64; 2]>, marker: Option<[f64; 2]>) -> Vec<Line<'static>> {
    if cols == 0 || rows == 0 || frame.width == 0 || frame.height == 0 {
        return vec![];
    }
    // Fit the picture's aspect: a cell is one pixel wide and two tall.
    let aspect = f64::from(frame.width) / f64::from(frame.height);
    let (mut w, mut h) = (u32::from(cols), u32::from(rows) * 2);
    if (f64::from(w) / f64::from(h)) > aspect {
        w = (f64::from(h) * aspect).round().max(1.0) as u32;
    } else {
        h = ((f64::from(w) / aspect).round().max(2.0) as u32) & !1;
    }
    let h = h.max(2);

    // Sample the frame down into a small RGBA picture.
    let mut small = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let sy = ((f64::from(y) + 0.5) * f64::from(frame.height) / f64::from(h)) as u32;
        for x in 0..w {
            let sx = ((f64::from(x) + 0.5) * f64::from(frame.width) / f64::from(w)) as u32;
            let i = ((sy.min(frame.height - 1) * frame.width + sx.min(frame.width - 1)) * 4) as usize;
            let o = ((y * w + x) * 4) as usize;
            small[o] = frame.bgra[i + 2];
            small[o + 1] = frame.bgra[i + 1];
            small[o + 2] = frame.bgra[i];
            small[o + 3] = 255;
        }
    }
    if let Some(p) = gaze {
        // Thicker than an export's: at this resolution a thin ring vanishes.
        let style = OverlayStyle { radius: 0.035, thickness: 0.012, ..Default::default() };
        draw_gaze(&mut small, w, h, PixelOrder::Rgba, p, &style);
    }
    if let Some([mx, my]) = marker {
        // A green cross where the calibration card is.
        let (cx, cy) = ((mx * f64::from(w)) as i64, (my * f64::from(h)) as i64);
        for d in -3i64..=3 {
            for (x, y) in [(cx + d, cy), (cx, cy + d)] {
                if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    let o = ((y as u32 * w + x as u32) * 4) as usize;
                    small[o..o + 3].copy_from_slice(&[40, 230, 90]);
                }
            }
        }
    }

    let pad = u32::from(cols).saturating_sub(w) / 2;
    let mut lines = Vec::with_capacity((h / 2) as usize);
    for row in 0..h / 2 {
        let mut spans = Vec::with_capacity(w as usize + 1);
        if pad > 0 {
            spans.push(Span::raw(" ".repeat(pad as usize)));
        }
        for x in 0..w {
            let top = ((row * 2 * w + x) * 4) as usize;
            let bottom = (((row * 2 + 1) * w + x) * 4) as usize;
            spans.push(Span::styled(
                "▀",
                Style::default().fg(Color::Rgb(small[top], small[top + 1], small[top + 2])).bg(Color::Rgb(small[bottom], small[bottom + 1], small[bottom + 2])),
            ));
        }
        lines.push(Line::from(spans));
    }
    lines
}

#[cfg(feature = "video")]
pub use imp::{Player, VideoSource};

#[cfg(feature = "video")]
mod imp {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::mpsc;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use tobii::live::LiveVideo;
    use tobii::types::GazeSample;
    use tobii::video::{GazeTrack, VideoReader};

    enum Command {
        TogglePause,
        SeekBy(f64),
        Stop,
    }

    #[derive(Default)]
    struct Shared {
        latest: Option<Arc<Frame>>,
        state: Option<ReplayState>,
        error: Option<String>,
    }

    /// A recording's scene video played back in real time, with its gaze.
    pub struct Player {
        shared: Arc<Mutex<Shared>>,
        commands: mpsc::Sender<Command>,
        /// The downloaded video, removed when the player goes.
        temp: Option<PathBuf>,
    }

    impl Player {
        /// Play `video`, drawing `gaze` (empty when it is already in the
        /// picture).
        pub fn open(name: String, video: &Path, gaze: Vec<GazeSample>, temp: bool) -> anyhow::Result<Self> {
            // Opened here to report a bad file at once (and for its length),
            // and again on the thread: a decoder may hold a hardware
            // accelerator that cannot move between threads.
            let duration = VideoReader::open(video)?.duration();
            let path = video.to_path_buf();
            let track = GazeTrack::new(&gaze);
            let shared = Arc::new(Mutex::new(Shared { state: Some(ReplayState { name, position: 0.0, duration, paused: false }), ..Default::default() }));
            let (tx, rx) = mpsc::channel();
            let s = Arc::clone(&shared);
            std::thread::Builder::new().name("tobii replay".into()).spawn(move || {
                let mut reader = match VideoReader::open(&path) {
                    Ok(r) => r,
                    Err(e) => {
                        s.lock().unwrap().error = Some(format!("{e:#}"));
                        return;
                    }
                };
                let style = OverlayStyle::default();
                let mut paused = false;
                // Wall-clock instant at which video time `origin` plays.
                let (mut clock, mut origin) = (Instant::now(), 0.0f64);
                let mut position = 0.0;
                loop {
                    let wait = if paused { Duration::from_millis(50) } else { Duration::ZERO };
                    match rx.recv_timeout(wait) {
                        Ok(Command::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Ok(Command::TogglePause) => {
                            paused = !paused;
                            (clock, origin) = (Instant::now(), position);
                        }
                        Ok(Command::SeekBy(d)) => {
                            position = (position + d).clamp(0.0, (duration - 0.1).max(0.0));
                            if let Err(e) = reader.seek(position) {
                                s.lock().unwrap().error = Some(format!("{e:#}"));
                            }
                            (clock, origin) = (Instant::now(), position);
                            // Show the frame at the new place even when paused.
                            if paused {
                                if let Ok(Some(mut f)) = reader.next_frame() {
                                    if let Some(p) = track.at(f.time) {
                                        draw_gaze(&mut f.bgra, f.width, f.height, PixelOrder::Bgra, p, &style);
                                    }
                                    position = f.time;
                                    s.lock().unwrap().latest = Some(Arc::new(f));
                                }
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    if let Some(st) = s.lock().unwrap().state.as_mut() {
                        st.paused = paused;
                        st.position = position;
                    }
                    if paused {
                        continue;
                    }
                    match reader.next_frame() {
                        Ok(Some(mut f)) => {
                            // Hold until the frame is due.
                            let due = clock + Duration::from_secs_f64((f.time - origin).max(0.0));
                            if let Some(d) = due.checked_duration_since(Instant::now()) {
                                std::thread::sleep(d.min(Duration::from_millis(500)));
                            }
                            if let Some(p) = track.at(f.time) {
                                draw_gaze(&mut f.bgra, f.width, f.height, PixelOrder::Bgra, p, &style);
                            }
                            position = f.time;
                            s.lock().unwrap().latest = Some(Arc::new(f));
                        }
                        Ok(None) => {
                            // The end: pause on the last frame.
                            paused = true;
                        }
                        Err(e) => {
                            s.lock().unwrap().error = Some(format!("{e:#}"));
                            paused = true;
                        }
                    }
                }
            })?;
            Ok(Self { shared, commands: tx, temp: temp.then(|| video.to_path_buf()) })
        }

        pub fn toggle_pause(&self) {
            let _ = self.commands.send(Command::TogglePause);
        }

        pub fn seek_by(&self, secs: f64) {
            let _ = self.commands.send(Command::SeekBy(secs));
        }
    }

    impl Drop for Player {
        fn drop(&mut self) {
            let _ = self.commands.send(Command::Stop);
            if let Some(t) = &self.temp {
                let _ = std::fs::remove_file(t);
            }
        }
    }

    /// Where the video view's pictures come from.
    pub enum VideoSource {
        Live(LiveVideo),
        Replay(Player),
    }

    impl VideoSource {
        pub fn latest(&self) -> Option<Arc<Frame>> {
            match self {
                Self::Live(l) => l.latest(),
                Self::Replay(p) => p.shared.lock().unwrap().latest.clone(),
            }
        }

        /// A live frame's 90 kHz presentation time.
        pub fn latest_pts(&self) -> Option<i64> {
            match self {
                Self::Live(l) => l.latest_pts(),
                Self::Replay(_) => None,
            }
        }

        pub fn error(&self) -> Option<String> {
            match self {
                Self::Live(l) => l.error(),
                Self::Replay(p) => p.shared.lock().unwrap().error.clone(),
            }
        }

        pub fn replay(&self) -> Option<ReplayState> {
            match self {
                Self::Live(_) => None,
                Self::Replay(p) => p.shared.lock().unwrap().state.clone(),
            }
        }
    }
}

/// Without the `video` feature there is nothing to decode with; the view
/// says so.
#[cfg(not(feature = "video"))]
pub enum VideoSource {}

#[cfg(not(feature = "video"))]
impl VideoSource {
    pub fn latest(&self) -> Option<Arc<Frame>> {
        match *self {}
    }
    pub fn latest_pts(&self) -> Option<i64> {
        match *self {}
    }
    pub fn error(&self) -> Option<String> {
        match *self {}
    }
    pub fn replay(&self) -> Option<ReplayState> {
        match *self {}
    }
}
