//! Video export with the gaze point drawn in, and live video over RTSP —
//! against the mock unit's real (threers-encoded) video, decoded by the
//! platform's preferred decoder (`TOBII_DECODER=native` for threers' own
//! on macOS).

#![cfg(feature = "video")]

mod common;

use std::path::PathBuf;
use std::time::Duration;

use tobii::prelude::*;
use tobii::video::{ExportOptions, ExportPhase, OverlayStyle, VideoReader};

use common::mock;

const PILOT: &str = "5a5c3d2e-0000-4000-8000-000000000001"; // analysis mode, 6 s
const OVERLAID: &str = "5a5c3d2e-0000-4000-8000-000000000002"; // video-only mode, 4 s

async fn connect() -> G3Handle {
    let addr = mock::spawn_with(mock::Options { real_video: true, ..Default::default() }).await;
    let (_rx, h) = G3Client::new(G3ClientConfig::default()).connect_host(&addr.to_string()).await.unwrap();
    h
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tobii-video-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Pixels in a BGRA frame that are ring-red — the mock scene has no red.
fn red_centroid(bgra: &[u8], w: u32) -> Option<(f64, f64, usize)> {
    let (mut sx, mut sy, mut n) = (0.0, 0.0, 0usize);
    for (i, px) in bgra.chunks_exact(4).enumerate() {
        let (b, g, r) = (i32::from(px[0]), i32::from(px[1]), i32::from(px[2]));
        if r > 150 && g < 100 && b < 120 {
            sx += f64::from(i as u32 % w);
            sy += f64::from(i as u32 / w);
            n += 1;
        }
    }
    (n > 0).then(|| (sx / n as f64, sy / n as f64, n))
}

#[tokio::test]
async fn export_draws_gaze_where_the_wearer_looked() {
    let h = connect().await;
    let dir = scratch("analysis");
    let out = dir.join("pilot.mp4");

    let phases = std::sync::Arc::new(std::sync::Mutex::new((0u32, 0u32)));
    let seen = std::sync::Arc::clone(&phases);
    let style = OverlayStyle { radius: 0.04, thickness: 0.01, ..Default::default() };
    let stats = h
        .export_recording_video(PILOT, &out, &ExportOptions { style, ..Default::default() }, move |p| {
            let mut s = seen.lock().unwrap();
            match p {
                ExportPhase::Downloading { .. } => s.0 += 1,
                ExportPhase::Rendering(_) => s.1 += 1,
            }
        })
        .await
        .unwrap();
    let (downloads, renders) = *phases.lock().unwrap();
    assert!(downloads > 0 && renders > 0, "both phases reported");
    assert_eq!(stats.frames, 150);
    assert!(!stats.copied);
    // The mock wearer blinks for 150 ms every 4 s: a few frames without gaze.
    assert!(stats.frames_with_gaze > 140 && stats.frames_with_gaze < 150, "{}", stats.frames_with_gaze);

    // Read it back: the ring is where the gaze data says, frame by frame.
    let mut reader = VideoReader::open(&out).unwrap();
    assert_eq!((reader.width(), reader.height()), (320, 180));
    let mut checked = 0;
    while let Some(frame) = reader.next_frame().unwrap() {
        if checked >= 40 {
            break;
        }
        let t = frame.time;
        let (gx, gy) = mock::gaze_at(t);
        // Skip blink frames and saccades, where the nearest sample moves fast.
        let phase = (t % 0.6) / 0.6;
        if t % 4.0 > 3.8 || phase > 0.88 {
            continue;
        }
        let (cx, cy, n) = red_centroid(&frame.bgra, frame.width).unwrap_or_else(|| panic!("no ring at {t:.2}s"));
        assert!(n > 30, "ring too faint at {t:.2}s");
        assert!(
            (cx / 320.0 - gx).abs() < 0.03 && (cy / 180.0 - gy).abs() < 0.04,
            "ring at ({:.3},{:.3}), gaze ({gx:.3},{gy:.3}) at {t:.2}s",
            cx / 320.0,
            cy / 180.0
        );
        checked += 1;
    }
    assert!(checked >= 20, "only {checked} frames checked");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn video_only_recordings_are_not_drawn_twice() {
    let h = connect().await;
    let dir = scratch("overlaid");

    // Whole: the file as it is.
    let whole = dir.join("whole.mp4");
    let stats = h.export_recording_video(OVERLAID, &whole, &ExportOptions::default(), |_| {}).await.unwrap();
    let original = h.fetch_recording_file(OVERLAID, "scenevideo.mp4").await.unwrap();
    assert_eq!(std::fs::read(&whole).unwrap(), original);
    assert_eq!(stats.frames, 0, "downloaded, not rendered");
    assert!(stats.copied);

    // A clip: re-encoded, still no ring added.
    let clip = dir.join("clip.mp4");
    let opts = ExportOptions { start: 1.0, end: Some(2.0), ..Default::default() };
    let stats = h.export_recording_video(OVERLAID, &clip, &opts, |_| {}).await.unwrap();
    assert_eq!(stats.frames, 25);
    assert_eq!(stats.frames_with_gaze, 0);
    let mut reader = VideoReader::open(&clip).unwrap();
    let first = reader.next_frame().unwrap().unwrap();
    assert!(red_centroid(&first.bgra, first.width).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn clip_from_a_downloaded_folder() {
    let h = connect().await;
    let dir = scratch("local");
    let done = h.download_recording(PILOT, &dir, |_| {}).await.unwrap();
    let local = LocalRecording::open(&done.dir).unwrap();
    let out = dir.join("clip.mp4");
    let opts = ExportOptions { start: 2.0, end: Some(3.0), ..Default::default() };
    let stats = tobii::video::export_local_recording(&local, &out, &opts, |_| {}).unwrap();
    assert_eq!(stats.frames, 25);
    let info = Mp4Info::open(&out).unwrap();
    assert!((info.duration.unwrap() - 1.0).abs() < 0.05, "{:?}", info.duration);
    // Seek and frame order on the exported file.
    let mut reader = VideoReader::open(&out).unwrap();
    reader.seek(0.5).unwrap();
    let f = reader.next_frame().unwrap().unwrap();
    assert!((f.time - 0.48).abs() < 0.05, "{}", f.time);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn export_with_draws_your_own_overlay() {
    let h = connect().await;
    let dir = scratch("custom");
    let done = h.download_recording(PILOT, &dir, |_| {}).await.unwrap();
    let local = LocalRecording::open(&done.dir).unwrap();
    let video = local.path(local.index.scene_video.as_deref().unwrap());
    let out = dir.join("custom.mp4");

    // A red block in the top-left corner from 2 s on; the times arrive in order.
    let mut last = f64::NEG_INFINITY;
    let opts = ExportOptions { start: 1.0, end: Some(3.0), ..Default::default() };
    let stats = tobii::video::export_with(
        &video,
        &out,
        &opts,
        |f| {
            assert!(f.time > last, "frames in presentation order");
            last = f.time;
            if f.time < 2.0 {
                return false;
            }
            for y in 0..40 {
                for x in 0..40 {
                    let i = ((y * f.width + x) * 4) as usize;
                    f.bgra[i..i + 3].copy_from_slice(&[0, 0, 255]);
                }
            }
            true
        },
        |_| {},
    )
    .unwrap();
    assert_eq!((stats.frames, stats.frames_with_gaze), (50, 25));

    let mut reader = VideoReader::open(&out).unwrap();
    let block = |f: &tobii::video::Frame| red_centroid(&f.bgra, f.width).is_some_and(|(x, y, n)| x < 40.0 && y < 40.0 && n > 1000);
    let first = reader.next_frame().unwrap().unwrap();
    assert!(!block(&first), "no block before 2 s");
    reader.seek(1.5).unwrap();
    assert!(block(&reader.next_frame().unwrap().unwrap()), "the block from 2 s (1 s into the clip)");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn live_video_over_rtsp() {
    let addr = mock::video::spawn_rtsp();

    // The access-unit level, portable part: the scene track is chosen.
    let mut stream = tobii::live::RtspStream::connect(addr, tobii::live::LIVE_ALL).unwrap();
    assert_eq!((stream.width, stream.height), (320, 180), "picked the scene camera, not the eyes");
    let au = stream.next_access_unit().unwrap();
    assert!(au.keyframe);
    let next = stream.next_access_unit().unwrap();
    assert!((next.time - au.time - 0.04).abs() < 1e-6, "40 ms apart: {} → {}", au.time, next.time);
    drop(stream);

    // Decoded.
    let live = tobii::live::LiveVideo::start(addr, tobii::live::LIVE_ALL).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while live.frames() < 10 {
        assert!(std::time::Instant::now() < deadline, "only {} frames in 5 s: {:?}", live.frames(), live.error());
        std::thread::sleep(Duration::from_millis(50));
    }
    let frame = live.latest().unwrap();
    assert_eq!((frame.width, frame.height), (320, 180));
    // The white square is in the picture.
    let whites = frame.bgra.chunks_exact(4).filter(|p| p[0] > 200 && p[1] > 200 && p[2] > 200).count();
    assert!(whites > 500, "{whites} white pixels");
    assert!(live.error().is_none());
}
