//! Gaze mapped onto a reference image: where on a poster, a shelf, a page or
//! a screen the wearer was looking, however their head moved.
//!
//! The scene camera moves with the head, so a gaze point in the video says
//! where in the *picture* the wearer looked, not where on the thing. Given a
//! reference image of the thing (a Glasses 3 snapshot, a photo, a frame of
//! the video), each video frame is matched against it and the homography
//! between them carries gaze from the frame onto the reference, with
//! classic features:
//!
//! 1. **Features** — ORB keypoints and binary descriptors
//!    ([opencv-no-c](https://crates.io/crates/opencv-no-c), OpenCV in pure Rust), on the
//!    reference at several scales (the thing looks smaller from across the
//!    room) and on each frame at a working width.
//! 2. **Matching** — each frame descriptor's two nearest reference
//!    descriptors by Hamming distance; kept when the nearest is clearly
//!    nearer (Lowe's ratio test).
//! 3. **Homography** — RANSAC over the matches; a frame maps when enough of
//!    them agree, and does not otherwise (the thing out of view, too
//!    blurred, too oblique).
//!
//! Frames are matched in parallel. Then [`map_gaze`] maps each gaze sample
//! through its frame's homography, [`map_movements`] maps fixations (the
//! mean of their mapped samples), and [`aoi_metrics`](crate::analysis::aoi_metrics)
//! and [`heatmap_png`] work on the result in the reference's coordinates.
//!
//! The mapping assumes the reference is flat (or far away): a homography is
//! exact for a plane.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use cv_core::{Mat, MatLike};

use crate::analysis::EyeMovement;
use crate::types::GazeSample;
use crate::video::{Frame, VideoReader};

/// A 3×3 homography, row-major.
pub type Homography = [[f64; 3]; 3];

fn apply(h: &Homography, p: [f64; 2]) -> Option<[f64; 2]> {
    let w = h[2][0] * p[0] + h[2][1] * p[1] + h[2][2];
    (w.abs() > 1e-12).then(|| [(h[0][0] * p[0] + h[0][1] * p[1] + h[0][2]) / w, (h[1][0] * p[0] + h[1][1] * p[1] + h[1][2]) / w])
}

fn mul(a: &Homography, b: &Homography) -> Homography {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn scale(sx: f64, sy: f64) -> Homography {
    [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]]
}

/// A 256-bit ORB descriptor as four words, for fast Hamming distance.
type Desc = [u64; 4];

fn words(d: &[u8; 32]) -> Desc {
    let mut w = [0u64; 4];
    for (i, c) in d.chunks_exact(8).enumerate() {
        w[i] = u64::from_le_bytes(c.try_into().unwrap());
    }
    w
}

fn hamming(a: &Desc, b: &Desc) -> u32 {
    (a[0] ^ b[0]).count_ones() + (a[1] ^ b[1]).count_ones() + (a[2] ^ b[2]).count_ones() + (a[3] ^ b[3]).count_ones()
}

/// Greyscale `bgra`, scaled down by box filtering to `w × h`.
fn gray_scaled(bgra: &[u8], sw: u32, sh: u32, w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h) as usize];
    let (fx, fy) = (f64::from(sw) / f64::from(w), f64::from(sh) / f64::from(h));
    for y in 0..h {
        let (y0, y1) = ((f64::from(y) * fy) as u32, ((f64::from(y + 1) * fy).ceil() as u32).min(sh).max((f64::from(y) * fy) as u32 + 1));
        for x in 0..w {
            let (x0, x1) = ((f64::from(x) * fx) as u32, ((f64::from(x + 1) * fx).ceil() as u32).min(sw).max((f64::from(x) * fx) as u32 + 1));
            let (mut sum, mut n) = (0u32, 0u32);
            for yy in y0..y1 {
                let row = &bgra[(yy * sw * 4) as usize..];
                for xx in x0..x1 {
                    let p = &row[(xx * 4) as usize..][..3];
                    // BT.601 luma, in integers.
                    sum += (29 * u32::from(p[0]) + 150 * u32::from(p[1]) + 77 * u32::from(p[2])) >> 8;
                    n += 1;
                }
            }
            out[(y * w + x) as usize] = (sum / n.max(1)) as u8;
        }
    }
    out
}

/// ORB features of a greyscale image: positions in its own pixels.
fn features(gray: &[u8], w: u32, h: u32, max: usize) -> Result<Vec<(Desc, [f64; 2])>> {
    let mat = Mat::from_vec(h as i32, w as i32, 1, gray).map_err(|e| anyhow!("{e:?}"))?;
    let (kps, descs) = cv_features2d::orb_detect_and_compute(&mat, 20, max).map_err(|e| anyhow!("ORB: {e:?}"))?;
    Ok(kps.iter().zip(&descs).map(|(k, d)| (words(d), [f64::from(k.pt.0), f64::from(k.pt.1)])).collect())
}

/// The image gaze is mapped onto, with its features.
pub struct Reference {
    pub width: u32,
    pub height: u32,
    /// The picture, BGRA, for drawing results on.
    pub bgra: Vec<u8>,
    /// Descriptors and their positions in reference pixels.
    features: Vec<(Desc, [f64; 2])>,
}

impl Reference {
    /// From a PNG or JPEG file (a Glasses 3 snapshot is a JPEG).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let img = cv_imgcodecs::imread(path, cv_imgcodecs::ImreadMode::Color).map_err(|e| anyhow!("reading {}: {e:?}", path.display()))?;
        if img.is_empty() {
            bail!("{}: not an image this can read (PNG or JPEG)", path.display());
        }
        let (w, h) = (img.cols() as u32, img.rows() as u32);
        let mut bgra = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h as i32 {
            for px in img.row_as::<u8>(y).map_err(|e| anyhow!("{e:?}"))?.chunks_exact(3) {
                bgra.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        Self::from_bgra(w, h, bgra)
    }

    /// The video's frame at `time` seconds.
    pub fn from_video(video: impl AsRef<Path>, time: f64) -> Result<Self> {
        let mut r = VideoReader::open(video)?;
        r.seek(time)?;
        let f = r.next_frame()?.ok_or_else(|| anyhow!("no frame at {time:.2} s"))?;
        Self::from_bgra(f.width, f.height, f.bgra)
    }

    /// From BGRA pixels. Features are found at several scales — 1, ½, ¼ of a
    /// working size of at most 1280 pixels across — so the reference still
    /// matches when it appears small in the scene video.
    pub fn from_bgra(width: u32, height: u32, bgra: Vec<u8>) -> Result<Self> {
        if width < 32 || height < 32 {
            bail!("the reference image is too small ({width}×{height})");
        }
        let base = (1280.0 / f64::from(width.max(height))).min(1.0);
        let mut feats = Vec::new();
        for level in [1.0, 0.7, 0.5, 0.35, 0.25] {
            let s = base * level;
            let (w, h) = (((f64::from(width) * s).round() as u32).max(1), ((f64::from(height) * s).round() as u32).max(1));
            if w.min(h) < 80 {
                break;
            }
            let gray = gray_scaled(&bgra, width, height, w, h);
            for (d, p) in features(&gray, w, h, 2500)? {
                feats.push((d, [p[0] / s, p[1] / s]));
            }
        }
        if feats.len() < 20 {
            bail!("the reference image has too little texture to match ({} features)", feats.len());
        }
        Ok(Self { width, height, bgra, features: feats })
    }

    pub fn feature_count(&self) -> usize {
        self.features.len()
    }
}

/// How hard [`map_video`] tries.
#[derive(Debug, Clone)]
pub struct MapperOptions {
    /// Frames are matched at this width (default 960).
    pub work_width: u32,
    /// Lowe's ratio: the nearest match must be this much nearer than the
    /// second (default 0.8).
    pub ratio: f64,
    /// RANSAC inliers a frame needs to count as mapped (default 15).
    pub min_inliers: usize,
    /// Threads (default: the machine's cores, up to 16).
    pub threads: usize,
    /// Map only `start..end` seconds.
    pub start: f64,
    pub end: Option<f64>,
}

impl Default for MapperOptions {
    fn default() -> Self {
        Self {
            work_width: 960,
            ratio: 0.8,
            min_inliers: 15,
            threads: std::thread::available_parallelism().map_or(4, std::num::NonZero::get).min(16),
            start: 0.0,
            end: None,
        }
    }
}

/// One frame's mapping.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameMapping {
    /// Seconds, and until the next frame.
    pub time: f64,
    pub duration: f64,
    /// From the frame's normalised coordinates to the reference's
    /// (`(0, 0)` top left, `(1, 1)` bottom right of each), when it mapped.
    pub homography: Option<Homography>,
    /// Matches that passed the ratio test, and how many of them RANSAC kept.
    pub matches: usize,
    pub inliers: usize,
}

impl FrameMapping {
    /// A point in the frame (normalised) on the reference (normalised).
    pub fn map(&self, p: [f64; 2]) -> Option<[f64; 2]> {
        apply(self.homography.as_ref()?, p)
    }
}

fn match_frame(reference: &Reference, frame: &Frame, opts: &MapperOptions, rng_seed: u64) -> Result<(Option<Homography>, usize, usize)> {
    let w = opts.work_width.min(frame.width).max(64);
    let h = ((f64::from(frame.height) * f64::from(w) / f64::from(frame.width)).round() as u32).max(16);
    let gray = gray_scaled(&frame.bgra, frame.width, frame.height, w, h);
    let feats = features(&gray, w, h, 3000)?;
    let mut src = vec![];
    let mut dst = vec![];
    for (d, p) in &feats {
        let (mut best, mut second, mut at) = (u32::MAX, u32::MAX, 0usize);
        for (i, (rd, _)) in reference.features.iter().enumerate() {
            let dist = hamming(d, rd);
            if dist < best {
                (second, best, at) = (best, dist, i);
            } else if dist < second {
                second = dist;
            }
        }
        if best <= 64 && f64::from(best) < opts.ratio * f64::from(second) {
            src.push((p[0], p[1]));
            dst.push((reference.features[at].1[0], reference.features[at].1[1]));
        }
    }
    let matches = src.len();
    if matches < opts.min_inliers.max(8) {
        return Ok((None, matches, 0));
    }
    let threshold = 0.006 * f64::from(reference.width.max(reference.height));
    let mut rng = cv_core::rng::Rng::new(rng_seed);
    let (hpx, mask) = cv_calib3d::find_homography_ransac(&src, &dst, threshold.max(2.0), 2000, &mut rng).map_err(|e| anyhow!("RANSAC: {e:?}"))?;
    let inliers = mask.iter().filter(|&&m| m).count();
    // Refit on the inliers alone, as findHomography does.
    let hpx = if inliers >= 8 {
        let (s, d): (Vec<_>, Vec<_>) = src.iter().zip(&dst).zip(&mask).filter(|(_, &m)| m).map(|((a, b), _)| (*a, *b)).unzip();
        cv_calib3d::find_homography(&s, &d).unwrap_or(hpx)
    } else {
        hpx
    };
    // A mapping that flips or collapses the picture is not a view of a plane.
    let det = hpx[0][0] * hpx[1][1] - hpx[0][1] * hpx[1][0];
    if inliers < opts.min_inliers || inliers * 5 < matches || det <= 0.0 || !det.is_finite() {
        return Ok((None, matches, inliers));
    }
    // Frame normalised → frame work pixels → reference pixels → reference normalised.
    let h = mul(&scale(1.0 / f64::from(reference.width), 1.0 / f64::from(reference.height)), &mul(&hpx, &scale(f64::from(w), f64::from(h))));
    Ok((Some(h), matches, inliers))
}

/// Match every frame of `video` against `reference`. `progress` gets
/// `(frames done, frames in all)`.
pub fn map_video(video: impl AsRef<Path>, reference: &Reference, opts: &MapperOptions, mut progress: impl FnMut(usize, usize)) -> Result<Vec<FrameMapping>> {
    let mut reader = VideoReader::open(video.as_ref())?;
    let end = opts.end.unwrap_or(f64::INFINITY).min(reader.duration());
    let total = ((end - opts.start).max(0.0) * reader.frame_rate()).round() as usize;
    reader.seek(opts.start)?;
    let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Frame)>(opts.threads * 2);
    let rx = std::sync::Mutex::new(rx);
    let results = std::sync::Mutex::new(Vec::<(usize, FrameMapping)>::new());
    let failure = std::sync::Mutex::new(None::<anyhow::Error>);
    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..opts.threads.max(1) {
            scope.spawn(|| loop {
                let Ok((i, frame)) = rx.lock().unwrap().recv() else { return };
                match match_frame(reference, &frame, opts, 0x5eed + i as u64) {
                    Ok((homography, matches, inliers)) => {
                        results.lock().unwrap().push((i, FrameMapping { time: frame.time, duration: frame.duration, homography, matches, inliers }));
                    }
                    Err(e) => *failure.lock().unwrap() = Some(e),
                }
            });
        }
        let mut i = 0;
        while let Some(frame) = reader.next_frame()? {
            if frame.time >= end {
                break;
            }
            if tx.send((i, frame)).is_err() {
                break;
            }
            i += 1;
            progress(i, total.max(i));
        }
        drop(tx);
        Ok(())
    })?;
    if let Some(e) = failure.into_inner().unwrap() {
        return Err(e);
    }
    let mut out = results.into_inner().unwrap();
    out.sort_by_key(|(i, _)| *i);
    Ok(out.into_iter().map(|(_, f)| f).collect())
}

/// The frame showing time `t`.
fn frame_at(frames: &[FrameMapping], t: f64) -> Option<&FrameMapping> {
    let i = frames.partition_point(|f| f.time <= t);
    let f = frames.get(i.checked_sub(1)?)?;
    (t < f.time + f.duration.max(1e-3) * 1.5).then_some(f)
}

/// Each gaze sample on the reference (normalised), or `None` where its
/// frame did not map or it had no gaze point. Points off the reference's
/// edges are kept: the wearer looked beside it.
pub fn map_gaze(frames: &[FrameMapping], gaze: &[GazeSample]) -> Vec<Option<[f64; 2]>> {
    gaze.iter().map(|g| frame_at(frames, g.timestamp?)?.map(g.gaze2d?)).collect()
}

/// Whether a mapped point is on the reference.
pub fn on_reference(p: [f64; 2]) -> bool {
    (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1])
}

/// Eye movements with their points on the reference: a fixation's is the
/// mean of its gaze samples' mapped points (`None` when none of them
/// mapped). The output lines up with `movements`.
pub fn map_movements(frames: &[FrameMapping], movements: &[EyeMovement], gaze: &[GazeSample]) -> Vec<EyeMovement> {
    let mapped = map_gaze(frames, gaze);
    let mut times: Vec<(f64, [f64; 2])> = gaze.iter().zip(&mapped).filter_map(|(g, m)| Some((g.timestamp?, (*m)?))).collect();
    times.sort_by(|a, b| a.0.total_cmp(&b.0));
    movements
        .iter()
        .map(|m| {
            let from = times.partition_point(|(t, _)| *t < m.start);
            let to = times.partition_point(|(t, _)| *t < m.end);
            let pts = &times[from..to];
            let point = (!pts.is_empty()).then(|| {
                let (sx, sy) = pts.iter().fold((0.0, 0.0), |(a, b), (_, p)| (a + p[0], b + p[1]));
                [sx / pts.len() as f64, sy / pts.len() as f64]
            });
            EyeMovement { point, ..m.clone() }
        })
        .collect()
}

/// Share of frames that mapped.
pub fn coverage(frames: &[FrameMapping]) -> f64 {
    if frames.is_empty() {
        return 0.0;
    }
    frames.iter().filter(|f| f.homography.is_some()).count() as f64 / frames.len() as f64
}

/// A heatmap of `fixations` (their mapped points, weighted by duration)
/// over the reference, written as a PNG. Green for a glance to red for the
/// most looked-at place.
pub fn heatmap_png(reference: &Reference, fixations: &[EyeMovement], out: impl AsRef<Path>) -> Result<()> {
    let (w, h) = (reference.width, reference.height);
    let cell = (w.max(h) / 320).max(1);
    let (cols, rows) = (w.div_ceil(cell) as usize, h.div_ceil(cell) as usize);
    let sigma = (0.03 * f64::from(w.max(h)) / f64::from(cell)).max(1.0);
    let r = (3.0 * sigma).ceil() as isize;
    let mut grid = vec![0f64; cols * rows];
    for f in fixations.iter().filter(|f| f.is_fixation()) {
        let Some(p) = f.point.filter(|p| on_reference(*p)) else { continue };
        let (cx, cy) = ((p[0] * cols as f64) as isize, (p[1] * rows as f64) as isize);
        for dy in -r..=r {
            for dx in -r..=r {
                let (x, y) = (cx + dx, cy + dy);
                if x >= 0 && y >= 0 && (x as usize) < cols && (y as usize) < rows {
                    grid[y as usize * cols + x as usize] += f.duration() * (-((dx * dx + dy * dy) as f64) / (2.0 * sigma * sigma)).exp();
                }
            }
        }
    }
    let peak = grid.iter().copied().fold(0.0, f64::max);
    let mut bgr = Vec::with_capacity((w * h * 3) as usize);
    const STOPS: [[f64; 3]; 4] = [[0.0, 200.0, 70.0], [190.0, 230.0, 0.0], [255.0, 170.0, 0.0], [255.0, 0.0, 0.0]];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let px = &reference.bgra[i..i + 3];
            let v = if peak > 0.0 { grid[(y / cell) as usize * cols + (x / cell) as usize] / peak } else { 0.0 };
            if v < 0.05 {
                bgr.extend_from_slice(px);
                continue;
            }
            let pos = v * 3.0;
            let (k, f) = ((pos as usize).min(2), (pos - (pos as usize).min(2) as f64).min(1.0));
            let rgb: Vec<f64> = (0..3).map(|c| STOPS[k][c] + (STOPS[k + 1][c] - STOPS[k][c]) * f).collect();
            let a = (0.3 + 0.45 * v).min(0.75) * ((v - 0.05) / 0.1).min(1.0);
            for (c, want) in [rgb[2], rgb[1], rgb[0]].iter().enumerate() {
                bgr.push((f64::from(px[c]) * (1.0 - a) + want * a) as u8);
            }
        }
    }
    let img = Mat::from_vec(h as i32, w as i32, 3, &bgr).map_err(|e| anyhow!("{e:?}"))?;
    let out = out.as_ref();
    cv_imgcodecs::imwrite(out, &img).map_err(|e| anyhow!("{e:?}")).with_context(|| format!("writing {}", out.display()))
}
