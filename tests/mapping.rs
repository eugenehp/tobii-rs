//! Gaze mapped onto a reference image, against scene video with the answer
//! known: a textured reference rendered into each frame through a known,
//! moving homography, gaze at known points on it.

#![cfg(feature = "mapping")]

use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

use threers::codec::h264::{InterEncoder, Yuv420Frame};
use threers::codec::mp4_stream::{Mp4StreamWriter, VideoConfig};
use tobii::analysis::IvtFilter;
use tobii::mapping::{coverage, heatmap_png, map_gaze, map_movements, map_video, MapperOptions, Reference};
use tobii::types::GazeSample;

const RW: u32 = 640;
const RH: u32 = 480;
const FW: u32 = 640;
const FH: u32 = 360;
const FPS: f64 = 25.0;
const FRAMES: usize = 75;
/// Frames before the reference comes into view.
const ABSENT: usize = 5;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

/// A poster: rectangles of random sizes and colours over a gradient —
/// corners everywhere, none repeating.
fn reference_rgba() -> Vec<u8> {
    let mut img: Vec<u8> = (0..RW * RH).flat_map(|i| [((i % RW) * 255 / RW) as u8, ((i / RW) * 255 / RH) as u8, 128, 255]).collect();
    let mut r = Lcg(7);
    for _ in 0..260 {
        let (w, h) = (8 + r.next() % 60, 8 + r.next() % 60);
        let (x0, y0) = (r.next() % (RW - w), r.next() % (RH - h));
        let c = [(r.next() % 256) as u8, (r.next() % 256) as u8, (r.next() % 256) as u8];
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let i = ((y * RW + x) * 4) as usize;
                img[i..i + 3].copy_from_slice(&c);
            }
        }
    }
    img
}

/// Reference pixels → frame pixels at frame `i`: shrunk to about half, a
/// slow pan, a few degrees of roll, a little perspective.
fn h_at(i: usize) -> [[f64; 3]; 3] {
    let t = i as f64 / FRAMES as f64;
    let s = 0.55 + 0.15 * t;
    let a = (8.0 * (t * 6.0).sin()).to_radians();
    let (tx, ty) = (60.0 + 120.0 * t, 20.0 + 30.0 * (t * 4.0).sin());
    let p = 0.00025 * (t * 3.0).cos();
    [[s * a.cos(), -s * a.sin(), tx], [s * a.sin(), s * a.cos(), ty], [p, 0.0, 1.0]]
}

fn project(h: &[[f64; 3]; 3], x: f64, y: f64) -> (f64, f64) {
    let w = h[2][0] * x + h[2][1] * y + h[2][2];
    ((h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w)
}

fn invert(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
}

/// Frame `i`: grey noise, with the reference warped in from frame `ABSENT` on.
fn frame_rgba(reference: &[u8], i: usize) -> Vec<u8> {
    let mut r = Lcg(1000 + i as u64);
    let mut out: Vec<u8> = (0..FW * FH)
        .flat_map(|_| {
            let v = 60 + (r.next() % 40) as u8;
            [v, v, v, 255]
        })
        .collect();
    if i < ABSENT {
        return out;
    }
    let inv = invert(&h_at(i));
    for y in 0..FH {
        for x in 0..FW {
            let (u, v) = project(&inv, f64::from(x) + 0.5, f64::from(y) + 0.5);
            if u >= 0.0 && v >= 0.0 && u < f64::from(RW - 1) && v < f64::from(RH - 1) {
                let (ui, vi, fu, fv) = (u as u32, v as u32, u.fract(), v.fract());
                let o = ((y * FW + x) * 4) as usize;
                for c in 0..3 {
                    let at = |xx: u32, yy: u32| f64::from(reference[((yy * RW + xx) * 4) as usize + c]);
                    let val = at(ui, vi) * (1.0 - fu) * (1.0 - fv)
                        + at(ui + 1, vi) * fu * (1.0 - fv)
                        + at(ui, vi + 1) * (1.0 - fu) * fv
                        + at(ui + 1, vi + 1) * fu * fv;
                    out[o + c] = val.round() as u8;
                }
            }
        }
    }
    out
}

/// Where on the reference (normalised) the wearer looks at frame `i`.
fn gaze_on_reference(i: usize) -> [f64; 2] {
    let t = i as f64 / FRAMES as f64;
    // Three places, a third of the time each.
    match (t * 3.0) as usize {
        0 => [0.25, 0.3],
        1 => [0.7, 0.6],
        _ => [0.5, 0.8],
    }
}

fn scratch() -> PathBuf {
    let d = std::env::temp_dir().join(format!("tobii-mapping-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn gaze_lands_where_it_was_on_the_reference() {
    let dir = scratch();
    let reference_px = reference_rgba();
    let video = dir.join("scene.mp4");
    {
        let mut enc = InterEncoder::new(FW, FH, 22).keyframe_interval(25);
        let mut mux = Mp4StreamWriter::new(
            BufWriter::new(File::create(&video).unwrap()),
            VideoConfig { width: FW, height: FH, timescale: 90_000, avcc: enc.avcc() },
            None,
        )
        .unwrap();
        for i in 0..FRAMES {
            let p = enc.encode(&Yuv420Frame::from_rgba(FW, FH, &frame_rgba(&reference_px, i)));
            mux.write_video_sample(&p.sample, (90_000.0 / FPS) as u32, p.keyframe).unwrap();
        }
        mux.finish().unwrap();
    }

    // Gaze at 50 Hz: two samples a frame, at the known reference points
    // carried into the frame by that frame's homography.
    let gaze: Vec<GazeSample> = (0..FRAMES * 2)
        .map(|k| {
            let i = k / 2;
            let g = gaze_on_reference(i);
            let (x, y) = project(&h_at(i), g[0] * f64::from(RW), g[1] * f64::from(RH));
            GazeSample {
                timestamp: Some(k as f64 * 0.02),
                gaze2d: Some([x / f64::from(FW), y / f64::from(FH)]),
                gaze3d: Some([x - 320.0, y - 180.0, 600.0]),
                ..Default::default()
            }
        })
        .collect();

    let bgra: Vec<u8> = reference_px.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], 255]).collect();
    let reference = Reference::from_bgra(RW, RH, bgra).unwrap();
    assert!(reference.feature_count() > 500, "{} features", reference.feature_count());

    let frames = map_video(&video, &reference, &MapperOptions::default(), |_, _| {}).unwrap();
    assert_eq!(frames.len(), FRAMES);
    assert!(frames[..ABSENT].iter().all(|f| f.homography.is_none()), "nothing to map before it is in view");
    let present = &frames[ABSENT..];
    let mapped = present.iter().filter(|f| f.homography.is_some()).count();
    assert!(mapped * 100 >= present.len() * 95, "{mapped} of {} frames mapped", present.len());
    assert!(coverage(&frames) > 0.85);

    let on_ref = map_gaze(&frames, &gaze);
    let mut worst: f64 = 0.0;
    let mut n = 0;
    for (k, m) in on_ref.iter().enumerate() {
        let i = k / 2;
        if i < ABSENT {
            assert!(m.is_none(), "sample {k} mapped before the reference was in view");
            continue;
        }
        let Some(p) = m else { continue };
        let want = gaze_on_reference(i);
        worst = worst.max((p[0] - want[0]).abs()).max((p[1] - want[1]).abs());
        n += 1;
    }
    eprintln!("{mapped}/{} frames mapped, {n} samples, worst error {worst:.4}", present.len());
    assert!(n > 120, "{n} samples mapped");
    assert!(worst < 0.012, "worst error {worst:.4} of the reference's size");

    // Fixations, mapped, and their heatmap on the reference.
    let movements = IvtFilter::default().classify(&gaze);
    let fix: Vec<_> = map_movements(&frames, &movements, &gaze).into_iter().filter(|m| m.is_fixation() && m.point.is_some()).collect();
    assert!(fix.len() >= 2, "{fix:#?}");
    for f in &fix {
        let p = f.point.unwrap();
        let near = [[0.25, 0.3], [0.7, 0.6], [0.5, 0.8]].iter().any(|w| (p[0] - w[0]).abs() < 0.02 && (p[1] - w[1]).abs() < 0.02);
        assert!(near, "mapped fixation at {p:?}");
    }
    let png = dir.join("heat.png");
    heatmap_png(&reference, &fix, &png).unwrap();
    let back = Reference::open(&png).unwrap();
    assert_eq!((back.width, back.height), (RW, RH));
    let _ = std::fs::remove_dir_all(&dir);
}
