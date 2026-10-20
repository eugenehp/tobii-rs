//! Video: the gaze point drawn into the scene video, and reading video frame
//! by frame for replay.
//!
//! Codecs are [threers](https://crates.io/crates/threers)': the scene video
//! is decoded (`VideoToolbox` on macOS, threers' pure-Rust decoder
//! elsewhere), each frame gets the gaze ring drawn at that moment's gaze
//! point, and the result is encoded with threers' pure-Rust H.264 encoder
//! into an MP4 that keeps the recording's AAC audio, copied across
//! untouched.
//!
//! * [`GazeTrack`] — gaze samples indexed by time, for "where was the wearer
//!   looking at 12.48 s".
//! * [`draw_gaze`] — the ring, on a BGRA or RGBA frame.
//! * [`VideoReader`] — an MP4 read sample by sample from disk (never whole
//!   into memory), decoded, frames in presentation order, with seeking.
//! * [`export_with_gaze`] — a whole recording or a clip of it, to MP4.
//!
//! Decoding works on every platform with the `video` feature; see
//! [`preferred_backend`] for which decoder is used where. Gaze and video share one clock —
//! seconds from the start of the recording — once the video's edit list is
//! applied, which [`crate::mp4`] does.

use crate::types::GazeSample;

// ── Gaze by time ──────────────────────────────────────────────────────────────

/// Gaze samples, sorted by time, for looking up the gaze point at any moment.
#[derive(Debug, Clone, Default)]
pub struct GazeTrack {
    times: Vec<f64>,
    points: Vec<Option<[f64; 2]>>,
    /// A sample further than this from the asked time does not count — so a
    /// gap in tracking shows as no ring, not a ring frozen in place.
    pub max_gap: f64,
}

impl GazeTrack {
    pub fn new(samples: &[GazeSample]) -> Self {
        let mut pairs: Vec<(f64, Option<[f64; 2]>)> = samples.iter().filter_map(|g| Some((g.timestamp?, g.gaze2d))).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { times: pairs.iter().map(|p| p.0).collect(), points: pairs.iter().map(|p| p.1).collect(), max_gap: 0.06 }
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// The gaze point nearest `t` seconds, if one is close enough and was
    /// tracked.
    pub fn at(&self, t: f64) -> Option<[f64; 2]> {
        let i = self.times.partition_point(|&x| x < t);
        let candidates = [i.checked_sub(1), (i < self.times.len()).then_some(i)];
        let nearest = candidates.into_iter().flatten().min_by(|&a, &b| (self.times[a] - t).abs().total_cmp(&(self.times[b] - t).abs()))?;
        if (self.times[nearest] - t).abs() > self.max_gap {
            return None;
        }
        self.points[nearest]
    }
}

// ── Drawing ───────────────────────────────────────────────────────────────────

/// How the gaze point is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayStyle {
    /// Ring radius, as a fraction of the frame width.
    pub radius: f32,
    /// Ring thickness, as a fraction of the frame width.
    pub thickness: f32,
    /// RGB.
    pub color: [u8; 3],
    /// `0`–`1`.
    pub opacity: f32,
}

impl Default for OverlayStyle {
    /// A red ring, 2.5 % of the width across — about 48 px on the scene
    /// camera's 1920.
    fn default() -> Self {
        Self { radius: 0.025, thickness: 0.004, color: [230, 30, 40], opacity: 0.9 }
    }
}

/// Pixel channel order of a frame buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelOrder {
    Bgra,
    Rgba,
}

/// Draw the gaze ring at normalised `point` (as `gaze2d`) onto a 4-byte
/// per pixel frame. Points outside the frame draw what part of the ring is
/// inside, as the eye can look past the camera's edge.
pub fn draw_gaze(frame: &mut [u8], width: u32, height: u32, order: PixelOrder, point: [f64; 2], style: &OverlayStyle) {
    let (w, h) = (width as f32, height as f32);
    let cx = point[0] as f32 * w;
    let cy = point[1] as f32 * h;
    let r = (style.radius * w).max(2.0);
    let half = (style.thickness * w).max(1.0) / 2.0;
    let (outer, inner) = (r + half + 1.0, (r - half - 1.0).max(0.0));
    let x0 = ((cx - outer).floor().max(0.0)) as u32;
    let x1 = ((cx + outer).ceil().min(w - 1.0)).max(0.0) as u32;
    let y0 = ((cy - outer).floor().max(0.0)) as u32;
    let y1 = ((cy + outer).ceil().min(h - 1.0)).max(0.0) as u32;
    if cx + outer < 0.0 || cy + outer < 0.0 || cx - outer > w || cy - outer > h {
        return;
    }
    let [cr, cg, cb] = style.color;
    let (c0, c2) = match order {
        PixelOrder::Bgra => (cb, cr),
        PixelOrder::Rgba => (cr, cb),
    };
    for y in y0..=y1 {
        for x in x0..=x1 {
            let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
            if d > outer || d < inner {
                continue;
            }
            // Anti-aliased edge: full inside the band, fading over a pixel.
            let edge = (half + 0.5 - (d - r).abs()).clamp(0.0, 1.0);
            let a = edge * style.opacity;
            if a <= 0.0 {
                continue;
            }
            let i = ((y * width + x) * 4) as usize;
            let blend = |dst: u8, src: u8| (f32::from(dst) + (f32::from(src) - f32::from(dst)) * a).round() as u8;
            frame[i] = blend(frame[i], c0);
            frame[i + 1] = blend(frame[i + 1], cg);
            frame[i + 2] = blend(frame[i + 2], c2);
        }
    }
}

// ── Decoding, exporting ───────────────────────────────────────────────────────

/// One decoded picture.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Presentation time, seconds from the start of the video.
    pub time: f64,
    /// Until the next frame, seconds.
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    /// `width × height × 4`, BGRA.
    pub bgra: Vec<u8>,
}

/// What [`export_with_gaze`] should make.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// Seconds from the start of the video.
    pub start: f64,
    /// `None` for the end of the video.
    pub end: Option<f64>,
    pub style: OverlayStyle,
    /// H.264 quantiser, 0 (best) – 51; the default 24 is visually clean.
    pub qp: i32,
    /// A keyframe at least every this many frames (default 50: two seconds
    /// at 25 fps); the frames between are P-frames, predicted from the one
    /// before. Seeking lands on keyframes. `1` makes every frame a keyframe,
    /// as large as intra-only video is.
    pub keyframe_interval: u32,
    /// Copy the audio track across.
    pub audio: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self { start: 0.0, end: None, style: OverlayStyle::default(), qp: 24, keyframe_interval: 50, audio: true }
    }
}

/// How far an export is.
#[derive(Debug, Clone, Copy)]
pub struct ExportProgress {
    pub frames_done: u64,
    pub frames_total: u64,
}

impl ExportProgress {
    pub fn fraction(&self) -> f64 {
        if self.frames_total == 0 {
            1.0
        } else {
            self.frames_done as f64 / self.frames_total as f64
        }
    }
}

/// What an export produced.
#[derive(Debug, Clone, Copy)]
pub struct ExportStats {
    pub frames: u64,
    pub audio_packets: u64,
    pub bytes: u64,
    /// Frames with a gaze point drawn — or, from [`export_with`], frames
    /// its `draw` drew on.
    pub frames_with_gaze: u64,
    /// The video was copied as it is, not rendered: a whole "video only"
    /// recording, whose gaze is already in the picture. `frames` is 0.
    pub copied: bool,
}

#[cfg(feature = "video")]
pub use decode::{export_with, export_with_gaze, VideoReader};
#[cfg(feature = "video")]
pub(crate) use decoder::{open as open_decoder, Decoder};
#[cfg(feature = "video")]
pub use decoder::{preferred_backend, Backend};

#[cfg(not(feature = "video"))]
pub use unsupported::{export_with, export_with_gaze, VideoReader};

#[cfg(not(feature = "video"))]
mod unsupported {
    use super::*;
    use anyhow::{bail, Result};
    use std::path::Path;

    const WHY: &str = "video decoding needs the `video` feature";

    /// Unavailable in this build — see [`super`].
    pub struct VideoReader;

    impl VideoReader {
        pub fn open(_: impl AsRef<Path>) -> Result<VideoReader> {
            bail!(WHY)
        }
        pub fn width(&self) -> u32 {
            0
        }
        pub fn height(&self) -> u32 {
            0
        }
        pub fn duration(&self) -> f64 {
            0.0
        }
        pub fn frame_rate(&self) -> f64 {
            0.0
        }
        pub fn seek(&mut self, _: f64) -> Result<()> {
            bail!(WHY)
        }
        pub fn next_frame(&mut self) -> Result<Option<Frame>> {
            bail!(WHY)
        }
    }

    pub fn export_with_gaze(
        _: impl AsRef<Path>,
        _: &[GazeSample],
        _: impl AsRef<Path>,
        _: &ExportOptions,
        _: impl FnMut(&ExportProgress),
    ) -> Result<ExportStats> {
        bail!(WHY)
    }

    pub fn export_with(
        _: impl AsRef<Path>,
        _: impl AsRef<Path>,
        _: &ExportOptions,
        _: impl FnMut(&mut Frame) -> bool,
        _: impl FnMut(&ExportProgress),
    ) -> Result<ExportStats> {
        bail!(WHY)
    }
}

/// Opening the H.264 / HEVC decoder behind [`VideoReader`] and
/// [`crate::live::LiveVideo`]: threers' [`threers::codec::decode::Decoder`],
/// which is `VideoToolbox` on macOS and threers' pure-Rust decoder elsewhere.
#[cfg(feature = "video")]
mod decoder {
    use anyhow::{anyhow, Result};
    pub use threers::codec::decode::{Backend, Decoder};
    use threers::codec::mp4_demux::VideoTrack;

    /// The backend video is decoded with: the platform's best, unless
    /// `TOBII_DECODER=native` asks for threers' software decoder.
    pub fn preferred_backend() -> Backend {
        match std::env::var("TOBII_DECODER").as_deref() {
            Ok("native") => Backend::Native,
            _ => Backend::preferred(),
        }
    }

    pub(crate) fn open(track: &VideoTrack) -> Result<Decoder> {
        let decoder = match preferred_backend() {
            Backend::Native => Decoder::with_backend(track, Backend::Native),
            _ => Decoder::new(track),
        };
        decoder.map_err(|e| anyhow!("video decoder: {e}"))
    }
}

#[cfg(feature = "video")]
mod decode {
    use super::*;
    use std::collections::VecDeque;
    use std::fs::File;
    use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom};
    use std::path::Path;

    use anyhow::{anyhow, bail, Context, Result};
    use threers::codec::h264::{CompressedEncoder, InterEncoder, Yuv420Frame};

    /// The H.264 encoder an export uses.
    enum Encoder {
        Intra(CompressedEncoder),
        Inter(Box<InterEncoder>),
    }

    impl Encoder {
        fn avcc(&self) -> Vec<u8> {
            match self {
                Self::Intra(e) => e.avcc(),
                Self::Inter(e) => e.avcc(),
            }
        }

        /// `(sample, keyframe)` per frame, in order.
        fn encode(&mut self, frames: &[(Yuv420Frame, f64)]) -> Vec<(Vec<u8>, bool)> {
            match self {
                Self::Inter(e) => frames
                    .iter()
                    .map(|(f, _)| {
                        let p = e.encode(f);
                        (p.sample, p.keyframe)
                    })
                    .collect(),
                Self::Intra(e) => std::thread::scope(|scope| {
                    let e = &*e;
                    let handles: Vec<_> = frames.iter().map(|(f, _)| scope.spawn(move || e.encode_sample(f))).collect();
                    handles.into_iter().map(|h| (h.join().expect("encoder thread panicked"), true)).collect()
                }),
            }
        }
    }
    use threers::codec::mp4_demux::{Sample, TrackCodec, VideoTrack};
    use threers::codec::mp4_stream::{AudioConfig, Mp4StreamWriter, VideoConfig};

    use crate::mp4::{Mp4Info, Track, TrackKind};

    /// When the frame at the head of the queue has not come out after this
    /// many more samples, it is given up on — a damaged sample must not stall
    /// the whole video.
    const MAX_PENDING: usize = 24;

    fn decoder_for(track: &Track) -> Result<Decoder> {
        let codec = match track.codec.as_str() {
            "avc1" | "avc3" => TrackCodec::H264,
            "hvc1" | "hev1" => TrackCodec::Hevc,
            other => bail!("cannot decode {other:?} video"),
        };
        let vt = VideoTrack {
            codec,
            width: track.width.unwrap_or(0),
            height: track.height.unwrap_or(0),
            config: track.config.clone().ok_or_else(|| anyhow!("the video track has no decoder configuration"))?,
            timescale: track.timescale,
            samples: Vec::<Sample>::new(),
        };
        open_decoder(&vt)
    }

    /// An MP4's video track, decoded frame by frame.
    pub struct VideoReader {
        file: BufReader<File>,
        track: Track,
        decoder: Decoder,
        /// Next sample to feed, in decode order.
        next: usize,
        /// Presentation times fed but not yet taken, ascending.
        pending: VecDeque<i64>,
        /// Frames before this (after a seek) are decoded but not returned.
        skip_before: i64,
        /// Every presentation time, sorted — for frame durations.
        pts_sorted: Vec<i64>,
        /// `min_pts_from[i]`: the earliest presentation time among samples
        /// `i..` in decode order. A decoded frame may only be returned once
        /// no sample still to be fed can show before it — otherwise a P-frame
        /// would come out ahead of the B-frames displayed before it.
        min_pts_from: Vec<i64>,
        buf: Vec<u8>,
    }

    impl VideoReader {
        pub fn open(path: impl AsRef<Path>) -> Result<Self> {
            let path = path.as_ref();
            let info = Mp4Info::open(path).with_context(|| format!("reading {}", path.display()))?;
            let track = info.tracks.into_iter().find(|t| t.kind == TrackKind::Video).ok_or_else(|| anyhow!("{} has no video track", path.display()))?;
            if track.samples.is_empty() {
                bail!("{}: the video track lists no samples (fragmented MP4?)", path.display());
            }
            let decoder = decoder_for(&track)?;
            let mut pts_sorted: Vec<i64> = track.samples.iter().map(|s| s.pts).collect();
            pts_sorted.sort_unstable();
            let mut min_pts_from = vec![i64::MAX; track.samples.len() + 1];
            for i in (0..track.samples.len()).rev() {
                min_pts_from[i] = min_pts_from[i + 1].min(track.samples[i].pts);
            }
            Ok(Self {
                file: BufReader::new(File::open(path)?),
                decoder,
                next: 0,
                pending: VecDeque::new(),
                skip_before: i64::MIN,
                pts_sorted,
                min_pts_from,
                buf: Vec::new(),
                track,
            })
        }

        pub fn width(&self) -> u32 {
            self.track.width.unwrap_or(0)
        }

        pub fn height(&self) -> u32 {
            self.track.height.unwrap_or(0)
        }

        /// Seconds.
        pub fn duration(&self) -> f64 {
            self.track.duration.unwrap_or_else(|| {
                let last = self.pts_sorted.last().copied().unwrap_or(0);
                self.track.seconds(last)
            })
        }

        /// From the typical spacing between frames — not frames ÷ duration,
        /// which an edit list or a long last frame throws off.
        pub fn frame_rate(&self) -> f64 {
            let mut deltas: Vec<i64> = self.pts_sorted.windows(2).map(|w| w[1] - w[0]).filter(|&d| d > 0).collect();
            if deltas.is_empty() {
                return self.track.frame_rate().unwrap_or(25.0);
            }
            deltas.sort_unstable();
            let median = deltas[deltas.len() / 2];
            f64::from(self.track.timescale) / median as f64
        }

        /// Which decoder is reading it.
        pub fn backend(&self) -> Backend {
            self.decoder.backend()
        }

        pub fn frame_count(&self) -> usize {
            self.track.samples.len()
        }

        /// Frames from `secs` on: decoding restarts at the keyframe before
        /// it, and the frames between are decoded and dropped.
        pub fn seek(&mut self, secs: f64) -> Result<()> {
            self.decoder = decoder_for(&self.track)?;
            self.next = self.track.sync_before(secs);
            self.pending.clear();
            self.skip_before = (secs * f64::from(self.track.timescale)) as i64;
            // A frame is wanted if any of it is at or after `secs`.
            if let Some(&p) = self.pts_sorted.iter().rev().find(|&&p| p <= self.skip_before) {
                self.skip_before = p;
            }
            Ok(())
        }

        fn frame_duration(&self, pts: i64) -> f64 {
            let i = self.pts_sorted.partition_point(|&p| p <= pts);
            match self.pts_sorted.get(i) {
                Some(&next) => self.track.seconds(next - pts),
                None => 1.0 / self.frame_rate(),
            }
        }

        /// The next frame in presentation order, or `None` at the end.
        pub fn next_frame(&mut self) -> Result<Option<Frame>> {
            loop {
                let settled = self.pending.front().is_some_and(|&want| want <= self.min_pts_from[self.next]);
                if let (true, Some(&want)) = (settled, self.pending.front()) {
                    if let Some(bgra) = self.decoder.take(want) {
                        self.pending.pop_front();
                        if want < self.skip_before {
                            continue;
                        }
                        let (width, height) = self.decoder.size();
                        return Ok(Some(Frame { time: self.track.seconds(want), duration: self.frame_duration(want), width, height, bgra }));
                    }
                    if self.pending.len() > MAX_PENDING || self.next >= self.track.samples.len() {
                        // Never coming: damaged, or held back past the end.
                        log::debug!("frame at {want} not produced; skipped");
                        self.pending.pop_front();
                        continue;
                    }
                }
                let Some(sample) = self.track.samples.get(self.next).copied() else {
                    return Ok(None);
                };
                self.next += 1;
                self.buf.resize(sample.size as usize, 0);
                self.file.seek(SeekFrom::Start(sample.offset))?;
                self.file.read_exact(&mut self.buf)?;
                self.decoder.push(&self.buf, sample.pts, sample.dts, i64::from(sample.duration)).map_err(|e| anyhow!("decoding: {e}"))?;
                let at = self.pending.partition_point(|&p| p < sample.pts);
                self.pending.insert(at, sample.pts);
            }
        }
    }

    /// Frames in presentation order: `for frame in reader { let frame = frame?; … }`.
    impl Iterator for VideoReader {
        type Item = Result<Frame>;

        fn next(&mut self) -> Option<Result<Frame>> {
            self.next_frame().transpose()
        }
    }

    /// Draw the gaze point into a video and write it to `out` as MP4.
    ///
    /// `gaze` empty re-encodes without drawing — trimming a "Video only"
    /// recording, whose gaze is already in the picture.
    pub fn export_with_gaze(
        video: impl AsRef<Path>,
        gaze: &[GazeSample],
        out: impl AsRef<Path>,
        opts: &ExportOptions,
        progress: impl FnMut(&ExportProgress),
    ) -> Result<ExportStats> {
        let track = GazeTrack::new(gaze);
        let draw = |frame: &mut Frame| match track.at(frame.time) {
            Some(p) => {
                draw_gaze(&mut frame.bgra, frame.width, frame.height, PixelOrder::Bgra, p, &opts.style);
                true
            }
            None => false,
        };
        export_with(video, out, opts, draw, progress)
    }

    /// Re-encode a video to MP4 with your own drawing on every frame — the
    /// pipeline under [`export_with_gaze`], for any overlay: heatmaps, scan
    /// paths, areas of interest, text.
    ///
    /// `draw` gets each frame of `opts.start..opts.end` in presentation order,
    /// BGRA, with [`Frame::time`] on the recording's clock (the clock gaze
    /// samples are stamped on). It returns whether it drew anything, which
    /// [`ExportStats::frames_with_gaze`] counts. Audio is copied across;
    /// `opts.style` is not used. See `examples/heatmap.rs`.
    pub fn export_with(
        video: impl AsRef<Path>,
        out: impl AsRef<Path>,
        opts: &ExportOptions,
        mut draw: impl FnMut(&mut Frame) -> bool,
        mut progress: impl FnMut(&ExportProgress),
    ) -> Result<ExportStats> {
        let video = video.as_ref();
        let out = out.as_ref();
        let info = Mp4Info::open(video).with_context(|| format!("reading {}", video.display()))?;
        let audio_track = info.tracks.iter().find(|t| t.kind == TrackKind::Audio && t.codec == "mp4a").cloned();

        let mut reader = VideoReader::open(video)?;
        let (w, h) = (reader.width() & !1, reader.height() & !1);
        if w == 0 || h == 0 {
            bail!("the video has no picture size");
        }
        let end = opts.end.unwrap_or(f64::INFINITY).min(reader.duration());
        if opts.start >= end || end.is_nan() {
            bail!("nothing to export between {:.3}s and {:.3}s", opts.start, end);
        }
        let fps = reader.frame_rate();
        let frames_total = ((end - opts.start) * fps).round().max(1.0) as u64;
        reader.seek(opts.start)?;

        // Every frame a keyframe: frames are independent, so they encode in
        // parallel batches. Otherwise P-frames, in order.
        let qp = opts.qp.clamp(0, 51);
        let mut encoder = if opts.keyframe_interval <= 1 {
            Encoder::Intra(CompressedEncoder::new(w, h, qp))
        } else {
            Encoder::Inter(Box::new(InterEncoder::new(w, h, qp).keyframe_interval(opts.keyframe_interval)))
        };
        let timescale = 90_000u32;
        let audio = match (&audio_track, opts.audio) {
            (Some(a), true) => match (&a.config, a.sample_rate, a.channels) {
                (Some(asc), Some(rate), Some(ch)) => Some((a.clone(), AudioConfig::aac(rate, ch, asc.clone(), 0))),
                _ => None,
            },
            _ => None,
        };
        let sink = BufWriter::new(File::create(out).with_context(|| format!("creating {}", out.display()))?);
        let mut mux =
            Mp4StreamWriter::new(sink, VideoConfig { width: w, height: h, timescale, avcc: encoder.avcc() }, audio.as_ref().map(|(_, cfg)| cfg.clone()))?;

        // Audio packets in the range, re-timed to start at the clip's start.
        let mut audio_src = File::open(video)?;
        let mut audio_queue: VecDeque<crate::mp4::SampleRef> = audio
            .as_ref()
            .map(|(t, _)| {
                t.samples
                    .iter()
                    .filter(|s| {
                        let (a, b) = (t.seconds(s.pts), t.seconds(s.pts + i64::from(s.duration)));
                        b > opts.start && a < end
                    })
                    .copied()
                    .collect()
            })
            .unwrap_or_default();
        let audio_scale = audio.as_ref().map(|(t, _)| f64::from(t.timescale)).unwrap_or(1.0);
        let mut audio_packets = 0u64;
        let mut write_audio_until = |mux: &mut Mp4StreamWriter<BufWriter<File>>, secs: f64| -> Result<()> {
            while let Some(s) = audio_queue.front().copied() {
                if s.pts as f64 / audio_scale - opts.start > secs {
                    break;
                }
                audio_queue.pop_front();
                let mut packet = vec![0u8; s.size as usize];
                audio_src.seek(SeekFrom::Start(s.offset))?;
                audio_src.read_exact(&mut packet)?;
                mux.write_audio_packet(&packet, s.duration)?;
                audio_packets += 1;
            }
            Ok(())
        };

        // This thread decodes and draws; a second encodes and writes, a few
        // frames behind. Encoding is in order — each P-frame is predicted
        // from the one before — and spreads its motion search over the
        // cores itself.
        let mut stats = ExportStats { frames: 0, audio_packets: 0, bytes: 0, frames_with_gaze: 0, copied: false };
        let (tx, rx) = std::sync::mpsc::sync_channel::<(Yuv420Frame, f64)>(3);
        let (decoded, written) = std::thread::scope(|scope| {
            let writer = scope.spawn(move || -> Result<u64> {
                let mut done_video_secs = 0.0;
                let mut frames = 0u64;
                let batch_size = match &encoder {
                    Encoder::Intra(_) => std::thread::available_parallelism().map_or(4, std::num::NonZero::get).clamp(1, 16),
                    Encoder::Inter(_) => 1,
                };
                let mut batch: Vec<(Yuv420Frame, f64)> = Vec::with_capacity(batch_size);
                let mut frames_in = rx.into_iter();
                loop {
                    batch.clear();
                    batch.extend(frames_in.by_ref().take(batch_size));
                    if batch.is_empty() {
                        break;
                    }
                    for ((sample, keyframe), (_, duration)) in encoder.encode(&batch).into_iter().zip(&batch) {
                        let ticks = (duration * f64::from(timescale)).round().max(1.0) as u32;
                        mux.write_video_sample(&sample, ticks, keyframe)?;
                        done_video_secs += duration;
                        frames += 1;
                    }
                    write_audio_until(&mut mux, done_video_secs)?;
                }
                write_audio_until(&mut mux, f64::INFINITY)?;
                mux.finish()?;
                Ok(frames)
            });
            let decoded = (|| -> Result<()> {
                while let Some(mut frame) = reader.next_frame()? {
                    if frame.time >= end {
                        break;
                    }
                    if draw(&mut frame) {
                        stats.frames_with_gaze += 1;
                    }
                    let yuv = if (frame.width, frame.height) == (w, h) {
                        Yuv420Frame::from_bgra(w, h, &frame.bgra)
                    } else {
                        Yuv420Frame::from_bgra(w, h, &crop(&frame, w, h))
                    };
                    if tx.send((yuv, frame.duration)).is_err() {
                        break; // the writer stopped; its error says why
                    }
                    stats.frames += 1;
                    progress(&ExportProgress { frames_done: stats.frames, frames_total: frames_total.max(stats.frames) });
                }
                Ok(())
            })();
            drop(tx);
            (decoded, writer.join().expect("export writer panicked"))
        });
        let written = written?;
        decoded?;
        stats.frames = written;
        stats.audio_packets = audio_packets;
        stats.bytes = std::fs::metadata(out)?.len();
        Ok(stats)
    }

    /// The top-left `w × h` of a frame — 4:2:0 needs even sizes.
    fn crop(frame: &Frame, w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            out.extend_from_slice(&frame.bgra[(y * frame.width * 4) as usize..][..(w * 4) as usize]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(t: f64, p: Option<[f64; 2]>) -> GazeSample {
        GazeSample { timestamp: Some(t), gaze2d: p, ..Default::default() }
    }

    #[test]
    fn gaze_lookup() {
        let track = GazeTrack::new(&[sample(0.02, Some([0.2, 0.2])), sample(0.0, Some([0.1, 0.1])), sample(0.04, None), sample(1.0, Some([0.9, 0.9]))]);
        assert_eq!(track.at(0.0), Some([0.1, 0.1]));
        assert_eq!(track.at(0.015), Some([0.2, 0.2]));
        assert_eq!(track.at(0.045), None, "nearest is untracked");
        assert_eq!(track.at(0.5), None, "too far from any sample");
        assert_eq!(track.at(0.99), Some([0.9, 0.9]));
    }

    #[test]
    fn ring_is_drawn_where_asked_and_clipped_at_edges() {
        let (w, h) = (200u32, 100u32);
        let mut f = vec![0u8; (w * h * 4) as usize];
        let style = OverlayStyle { radius: 0.1, thickness: 0.02, color: [255, 0, 0], opacity: 1.0 };
        draw_gaze(&mut f, w, h, PixelOrder::Rgba, [0.5, 0.5], &style);
        let px = |x: u32, y: u32| &f[((y * w + x) * 4) as usize..][..3];
        assert_eq!(px(120, 50), &[255, 0, 0], "on the ring");
        assert_eq!(px(100, 50), &[0, 0, 0], "centre is clear");
        assert_eq!(px(5, 5), &[0, 0, 0], "far away untouched");

        let mut b = vec![0u8; (w * h * 4) as usize];
        draw_gaze(&mut b, w, h, PixelOrder::Bgra, [0.5, 0.5], &style);
        assert_eq!(&b[((50 * w + 120) * 4) as usize..][..3], &[0, 0, 255], "BGRA order");

        // Off the frame entirely, and half off: no panic, partial ring.
        draw_gaze(&mut f, w, h, PixelOrder::Rgba, [3.0, -2.0], &style);
        draw_gaze(&mut f, w, h, PixelOrder::Rgba, [1.0, 0.5], &style);
        draw_gaze(&mut f, w, h, PixelOrder::Rgba, [0.0, 0.0], &style);
    }
}

// ── Recordings ────────────────────────────────────────────────────────────────

/// Where a recording export is.
#[derive(Debug, Clone, Copy)]
pub enum ExportPhase {
    /// Fetching the scene video from the unit.
    Downloading { bytes: u64, total: Option<u64> },
    /// Drawing and encoding.
    Rendering(ExportProgress),
}

/// Export a recording folder on disk — see [`crate::g3_client::G3Handle::export_recording_video`].
pub fn export_local_recording(
    recording: &crate::files::LocalRecording,
    out: impl AsRef<std::path::Path>,
    opts: &ExportOptions,
    progress: impl FnMut(&ExportProgress),
) -> anyhow::Result<ExportStats> {
    let index = &recording.index;
    let video = recording.path(index.scene_video.as_ref().ok_or_else(|| anyhow::anyhow!("the index names no scene video"))?);
    // Gaze already burned in ("Video only"): drawing it again would double it.
    let gaze = if index.gaze_overlay { vec![] } else { recording.gaze()? };
    export_with_gaze(video, &gaze, out, opts, progress)
}

impl crate::g3_client::G3Handle {
    /// Export a recording on the unit as video with gaze.
    ///
    /// * **Video only** recordings already have the gaze point in the
    ///   picture: the whole video is downloaded as it is, or for a clip, trimmed and re-encoded without drawing again.
    /// * **Full analysis** recordings have the gaze point drawn in from the
    ///   gaze data.
    ///
    /// The scene video is fetched to a temporary file first; it is removed
    /// afterwards.
    pub async fn export_recording_video(
        &self,
        uuid: &str,
        out: impl AsRef<std::path::Path>,
        opts: &ExportOptions,
        mut progress: impl FnMut(ExportPhase) + Send + 'static,
    ) -> anyhow::Result<ExportStats> {
        let out = out.as_ref().to_path_buf();
        let index = self.recording_index(uuid).await?;
        let video_name = index.scene_video.clone().ok_or_else(|| anyhow::anyhow!("recording {uuid} has no scene video"))?;
        let whole = opts.start <= 0.0 && opts.end.is_none();

        if index.gaze_overlay && whole {
            let bytes = self.download_recording_file(uuid, &video_name, &out, move |bytes, total| progress(ExportPhase::Downloading { bytes, total })).await?;
            return Ok(ExportStats { frames: 0, audio_packets: 0, bytes, frames_with_gaze: 0, copied: true });
        }

        let gaze = if index.gaze_overlay { vec![] } else { self.recording_gaze(uuid).await? };
        let tmp = std::env::temp_dir().join(format!("tobii-export-{}-{uuid}.mp4", std::process::id()));
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ExportPhase>();
        let tx_download = tx.clone();
        let result = async {
            let download = self.download_recording_file(uuid, &video_name, &tmp, move |bytes, total| {
                let _ = tx_download.send(ExportPhase::Downloading { bytes, total });
            });
            let mut download = std::pin::pin!(download);
            loop {
                tokio::select! {
                    done = &mut download => { done?; break; }
                    Some(p) = rx.recv() => progress(p),
                }
            }
            let (tmp2, opts2) = (tmp.clone(), opts.clone());
            let render = tokio::task::spawn_blocking(move || {
                export_with_gaze(&tmp2, &gaze, &out, &opts2, |p| {
                    let _ = tx.send(ExportPhase::Rendering(*p));
                })
            });
            let mut render = std::pin::pin!(render);
            loop {
                tokio::select! {
                    done = &mut render => return done?,
                    Some(p) = rx.recv() => progress(p),
                }
            }
        }
        .await;
        while let Ok(p) = rx.try_recv() {
            progress(p);
        }
        let _ = tokio::fs::remove_file(&tmp).await;
        result
    }
}
