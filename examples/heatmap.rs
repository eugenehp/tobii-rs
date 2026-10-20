//! A gaze heatmap over a recording's scene video, written to MP4: where the
//! wearer has been looking over the last few seconds, green for a glance to
//! red for a long dwell, with the gaze point itself on top.
//!
//! ```text
//! TOBII_HOST=127.0.0.1:8080 cargo run --release --example heatmap
//! cargo run --release --example heatmap -- recordings/20261019T101500Z heat.mp4
//! cargo run --release --example heatmap -- latest heat.mp4 --window 0   # whole recording
//! cargo run --release --example heatmap -- latest heat.mp4 --fixations   # fixations only (I-VT)
//! cargo run --release --example heatmap -- card/projects/p/recordings/r --segment 2   # Glasses 2
//! ```
//!
//! The source is a recording folder of any model — Glasses 3, Glasses 2
//! (`--segment N` for a segment after the first) or Glasses X — or a
//! recording on a Glasses 3 unit
//! (a name, a UUID prefix, or `latest`; by default the newest one with gaze
//! data to draw), which is downloaded first. `--window SECS` is how long a
//! look stays on the map (default 3); `0` accumulates over the whole
//! recording instead.
//!
//! The drawing is [`tobii::video::export_with`]'s callback: decoding,
//! encoding and the audio are the library's, the picture is this file's.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use tobii::prelude::*;
use tobii::video::{draw_gaze, export_with};

/// The heatmap grid is this much coarser than the video: smooth anyway, and
/// cheap enough to splat 50 samples a second into.
const CELL: u32 = 8;

struct Heatmap {
    cols: usize,
    rows: usize,
    density: Vec<f32>,
    /// One sample's Gaussian, (2r+1)², in grid cells.
    kernel: Vec<f32>,
    radius: usize,
    /// Seconds a look takes to fade to 1/e; `None` keeps everything.
    tau: Option<f64>,
    /// Density that reads as full red.
    full: f32,
    /// Samples, time-ordered, and how many have been added.
    samples: Vec<(f64, [f64; 2])>,
    next: usize,
    time: f64,
}

impl Heatmap {
    fn new(width: u32, height: u32, gaze: &[GazeSample], window: f64) -> Self {
        let (cols, rows) = (width.div_ceil(CELL) as usize, height.div_ceil(CELL) as usize);
        // A splat about as wide as foveal vision on the scene camera:
        // roughly 2–3 % of the frame width.
        let sigma = (0.025 * f64::from(width) / f64::from(CELL)).max(1.0);
        let radius = (3.0 * sigma).ceil() as usize;
        let d = 2 * radius + 1;
        let kernel = (0..d * d)
            .map(|i| {
                let (x, y) = ((i % d) as f64 - radius as f64, (i / d) as f64 - radius as f64);
                (-(x * x + y * y) / (2.0 * sigma * sigma)).exp() as f32
            })
            .collect();
        let mut samples: Vec<(f64, [f64; 2])> = gaze.iter().filter_map(|g| Some((g.timestamp?, g.gaze2d?))).collect();
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Samples a second, from the data: 50 or 100 Hz depending on the unit.
        let span = samples.last().map_or(0.0, |l| l.0) - samples.first().map_or(0.0, |f| f.0);
        let rate = if span > 0.0 { samples.len() as f64 / span } else { 50.0 };
        let tau = (window > 0.0).then_some(window / 3.0);
        // Red is about half a second of looking at one place — a long
        // fixation, or a few short ones. (Over the whole recording, this is
        // only the floor; see `draw`.)
        let full = (rate * (window / 6.0).clamp(0.1, 0.5)) as f32;
        let full = if tau.is_some() { full } else { (rate * 0.5) as f32 };
        Self { cols, rows, density: vec![0.0; cols * rows], kernel, radius, tau, full, samples, next: 0, time: f64::NEG_INFINITY }
    }

    /// Bring the map to video time `t`: fade what is there, add the samples
    /// since the last frame (each faded by its own age).
    fn advance(&mut self, t: f64) {
        if let (Some(tau), true) = (self.tau, self.time.is_finite()) {
            let fade = (-(t - self.time).max(0.0) / tau).exp() as f32;
            self.density.iter_mut().for_each(|d| *d *= fade);
        }
        self.time = t;
        while let Some(&(ts, [x, y])) = self.samples.get(self.next) {
            if ts > t {
                break;
            }
            self.next += 1;
            let weight = match self.tau {
                Some(tau) => (-(t - ts) / tau).exp() as f32,
                None => 1.0,
            };
            if weight < 1e-3 || !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
                continue;
            }
            self.splat(x * self.cols as f64, y * self.rows as f64, weight);
        }
    }

    fn splat(&mut self, cx: f64, cy: f64, weight: f32) {
        let (r, d) = (self.radius as isize, 2 * self.radius + 1);
        let (cx, cy) = (cx as isize, cy as isize);
        for ky in 0..d as isize {
            let y = cy + ky - r;
            if y < 0 || y >= self.rows as isize {
                continue;
            }
            for kx in 0..d as isize {
                let x = cx + kx - r;
                if x < 0 || x >= self.cols as isize {
                    continue;
                }
                self.density[y as usize * self.cols + x as usize] += weight * self.kernel[ky as usize * d + kx as usize];
            }
        }
    }

    /// The map at grid position `(gx, gy)`, bilinearly between cells,
    /// as 0 (nothing) to 1 (`full`, red).
    fn level(&self, gx: f32, gy: f32, full: f32) -> f32 {
        let (x0, y0) = (gx.floor().max(0.0) as usize, gy.floor().max(0.0) as usize);
        let (x0, y0) = (x0.min(self.cols - 1), y0.min(self.rows - 1));
        let (x1, y1) = ((x0 + 1).min(self.cols - 1), (y0 + 1).min(self.rows - 1));
        let (fx, fy) = ((gx - x0 as f32).clamp(0.0, 1.0), (gy - y0 as f32).clamp(0.0, 1.0));
        let at = |x: usize, y: usize| self.density[y * self.cols + x];
        let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
        let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
        ((top * (1.0 - fy) + bottom * fy) / full).min(1.0)
    }

    /// Blend the map over a BGRA frame. Returns whether any of it showed.
    fn draw(&self, frame: &mut Frame) -> bool {
        let (w, h) = (frame.width as usize, frame.height as usize);
        // Over the whole recording, red is the hottest place so far, as a
        // still heatmap is scaled; with a window, a fixed amount of looking,
        // so a brief glance never flares red just for being the only one.
        let full = match self.tau {
            Some(_) => self.full,
            None => self.density.iter().copied().fold(self.full, f32::max),
        };
        let mut any = false;
        for y in 0..h {
            let gy = (y as f32 + 0.5) / CELL as f32 - 0.5;
            for x in 0..w {
                let v = self.level((x as f32 + 0.5) / CELL as f32 - 0.5, gy, full);
                if v < 0.05 {
                    continue;
                }
                any = true;
                let [r, g, b] = colour(v);
                // Visible from the first glance, never hiding the scene, and
                // feathered at the edge rather than cut off.
                let a = (0.3 + 0.45 * v).min(0.75) * ((v - 0.05) / 0.1).min(1.0);
                let px = &mut frame.bgra[(y * w + x) * 4..][..3];
                for (c, want) in px.iter_mut().zip([b, g, r]) {
                    *c = (f32::from(*c) * (1.0 - a) + want * a) as u8;
                }
            }
        }
        any
    }
}

/// Green → yellow → red for 0..1, as Tobii's analysis software draws them:
/// warm colours stand out against most scenes, where blue would vanish into
/// sky and screens.
fn colour(v: f32) -> [f32; 3] {
    const STOPS: [[f32; 3]; 4] = [[0.0, 200.0, 70.0], [190.0, 230.0, 0.0], [255.0, 170.0, 0.0], [255.0, 0.0, 0.0]];
    let p = v.clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let (i, f) = ((p as usize).min(STOPS.len() - 2), p.fract());
    let (a, b) = (STOPS[i], STOPS[i + 1]);
    let f = if p >= (STOPS.len() - 1) as f32 { 1.0 } else { f };
    [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * f)
}

/// A downloaded folder as it is, or a recording on the unit, downloaded.
async fn source(wanted: Option<&str>) -> Result<Recording> {
    if let Some(dir) = wanted.filter(|w| Path::new(w).is_dir()) {
        return Recording::open(dir);
    }
    let (_events, unit) = G3Client::new(G3ClientConfig::default()).connect().await?;
    let rec = match wanted {
        Some(w) => unit.find_recording(w).await?,
        // Newest first; prefer one whose gaze is not already burned in.
        None => {
            let mut all = unit.recordings().await?;
            all.sort_by(|a, b| b.created.cmp(&a.created));
            let Some(first) = all.first().cloned() else { bail!("the unit has no recordings") };
            all.into_iter().find(|r| r.gaze_overlay == Some(false)).unwrap_or(first)
        }
    };
    let dir = std::env::temp_dir().join("tobii-heatmap");
    eprintln!("downloading {} …", rec.name.as_deref().unwrap_or(&rec.uuid));
    let done = unit.download_recording(&rec.uuid, &dir, |_| {}).await?;
    Recording::open(done.dir)
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut window = 3.0;
    if let Some(i) = args.iter().position(|a| a == "--window") {
        window = args.get(i + 1).context("--window needs seconds")?.parse().context("--window needs seconds")?;
        args.drain(i..i + 2);
    }
    // Fixations instead of raw gaze: each fixation spread over its
    // duration at its point, as Tobii's heatmaps weight them.
    let fixations_only = args.iter().any(|a| a == "--fixations");
    args.retain(|a| a != "--fixations");
    let mut part_index = 0;
    if let Some(i) = args.iter().position(|a| a == "--segment") {
        part_index = args.get(i + 1).context("--segment needs a number")?.parse::<usize>().context("--segment needs a number")?.max(1) - 1;
        args.drain(i..i + 2);
    }
    let out = PathBuf::from(args.get(1).map_or("heatmap.mp4", String::as_str));
    let recording = source(args.first().map(String::as_str)).await?;

    let part = recording.parts.get(part_index).with_context(|| format!("the recording has {} part(s)", recording.parts.len()))?;
    let video = part.video.clone().context("the recording has no scene video")?;
    let raw_gaze = part.gaze()?;
    let gaze = if fixations_only {
        let fixations = tobii::analysis::IvtFilter::default().fixations(&raw_gaze);
        eprintln!("{} fixations (Tobii I-VT)", fixations.len());
        fixations
            .iter()
            .flat_map(|f| {
                let n = ((f.duration() / 0.02).round() as usize).max(1);
                (0..n).map(move |k| GazeSample { timestamp: Some(f.start + k as f64 * f.duration() / n as f64), gaze2d: f.point, ..Default::default() })
            })
            .collect()
    } else {
        raw_gaze.clone()
    };
    eprintln!(
        "{} recording{}",
        recording.model.name(),
        if recording.parts.len() > 1 { format!(", segment {} of {}", part_index + 1, recording.parts.len()) } else { String::new() }
    );
    let reader = VideoReader::open(&video)?;
    let (width, height) = (reader.width(), reader.height());
    drop(reader);
    let mut heat = Heatmap::new(width, height, &gaze, window);
    let point = GazeTrack::new(&raw_gaze);
    let ring = OverlayStyle { radius: 0.02, thickness: 0.004, color: [255, 255, 255], opacity: 0.9 };
    eprintln!(
        "{} gaze samples over {width}×{height} video; {}",
        heat.samples.len(),
        if window > 0.0 { format!("looks fade over {window} s") } else { "accumulating the whole recording".into() }
    );

    let stats = export_with(
        &video,
        &out,
        &ExportOptions::default(),
        |frame| {
            heat.advance(frame.time);
            let drew = heat.draw(frame);
            // The gaze point itself, when there is one — unless it is already
            // in the picture.
            if !recording.gaze_overlay {
                if let Some(p) = point.at(frame.time) {
                    draw_gaze(&mut frame.bgra, frame.width, frame.height, PixelOrder::Bgra, p, &ring);
                }
            }
            drew
        },
        |p| {
            if p.frames_done % 50 == 0 {
                eprint!("\r  {:.0}%", p.fraction() * 100.0);
            }
        },
    )?;
    eprintln!("\r       ");
    println!("{}: {} frames, the heatmap on {}, {} bytes", out.display(), stats.frames, stats.frames_with_gaze, stats.bytes);
    Ok(())
}
