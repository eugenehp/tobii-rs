//! Glasses 2 and Glasses X recordings — written here in their formats,
//! then read back through `formats::Recording`,
//! alongside a Glasses 3 one.

mod common;

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::json;
use tobii::formats::protobuf::write as pb;
use tobii::formats::{glasses2, Model, Recording};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tobii-formats-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    e.write_all(bytes).unwrap();
    e.finish().unwrap()
}

// ── Glasses 2: TSLV ───────────────────────────────────────────────────────────

/// One TSLV record: header, payload, padding to 4 bytes.
fn tslv(out: &mut Vec<u8>, kind: i16, status: i16, payload: &[u8]) {
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&status.to_le_bytes());
    out.extend_from_slice(&(payload.len() as i32).to_le_bytes());
    out.extend_from_slice(payload);
    out.resize(out.len() + (4 - payload.len() % 4) % 4, 0);
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn eye_payload(eye: u8, v: &[f32]) -> Vec<u8> {
    let mut p = vec![eye, 0, 0, 0];
    p.extend(f32s(v));
    p
}

const G2_BASE_US: i64 = 7_000_000_000;
/// The video starts 120 ms before the first gaze frame.
const G2_VIDEO_LEAD_US: i64 = 120_000;

/// A segment's eye-tracker stream: 50 Hz gaze for `secs`, a video-file
/// timestamp in the first frame, an event and a sync change at 1 s, and
/// every 10th sample's gaze point flagged invalid.
fn g2_eye_tracker(secs: f64) -> Vec<u8> {
    let mut out = Vec::new();
    tslv(&mut out, 21332, 0, b"TSLV1");
    tslv(&mut out, 2, 0, b"et");
    tslv(&mut out, 3, 0, &50i32.to_le_bytes());
    let n = (secs * 50.0) as i64;
    for i in 0..n {
        let ts = G2_BASE_US + i * 20_000;
        tslv(&mut out, 10, 0, &[&i.to_le_bytes()[..], &1i32.to_le_bytes()].concat());
        tslv(&mut out, 50, 0, &ts.to_le_bytes());
        if i == 0 {
            tslv(&mut out, 54, 0, &[&[0u8, 0, 0, 0][..], &G2_VIDEO_LEAD_US.to_le_bytes()].concat());
        }
        if i == 10 {
            // Wall clock: 2019-04-01T10:00:00Z at this frame.
            let mut wc = 1_554_112_800_000_000i64.to_le_bytes().to_vec();
            wc.extend_from_slice(b"2019-04-01T10:00:00Z");
            tslv(&mut out, 51, 0, &wc);
        }
        tslv(&mut out, 57, 0, &i.to_le_bytes());
        let x = 0.2 + 0.6 * (i as f32 / n as f32);
        tslv(&mut out, 112, if i % 10 == 9 { 1 } else { 0 }, &f32s(&[x, 0.4]));
        tslv(&mut out, 110, 0, &f32s(&[10.0, -20.0, 800.0]));
        for eye in [0u8, 1] {
            tslv(&mut out, 103, 0, &eye_payload(eye, &[30.0 * (f32::from(eye) * 2.0 - 1.0), 0.0, -25.0]));
            tslv(&mut out, 104, 0, &eye_payload(eye, &[0.0, 0.0, 1.0]));
            tslv(&mut out, 105, 0, &eye_payload(eye, &[3.0 + f32::from(eye)]));
        }
        if i == 50 {
            let mut ev = 123i64.to_le_bytes().to_vec();
            ev.extend_from_slice(b"marker\0door opened\0");
            tslv(&mut out, 250, 0, &ev);
            tslv(&mut out, 251, 0, &[1, 0]);
        }
    }
    tslv(&mut out, 5, 0, b"stopped");
    out
}

fn g2_mems(secs: f64) -> Vec<u8> {
    let mut out = Vec::new();
    tslv(&mut out, 21332, 0, b"TSLV1");
    for i in 0..(secs * 100.0) as i64 {
        tslv(&mut out, 50, 0, &(G2_BASE_US + i * 10_000).to_le_bytes());
        tslv(&mut out, 200, 0, &f32s(&[1.0, 2.0, 3.0]));
        tslv(&mut out, 201, 0, &f32s(&[0.0, -9.81, 0.0]));
    }
    tslv(&mut out, 5, 0, b"");
    out
}

fn g2_card(root: &Path, video: Option<&[u8]>) -> PathBuf {
    let rec = root.join("projects/p1/recordings/r1");
    for (n, secs) in [(1, 2.0), (2, 1.0)] {
        let seg = rec.join(format!("segments/{n}"));
        std::fs::create_dir_all(&seg).unwrap();
        std::fs::write(seg.join("et.tslv.gz"), gzip(&g2_eye_tracker(secs))).unwrap();
        std::fs::write(seg.join("mems.tslv.gz"), gzip(&g2_mems(secs))).unwrap();
        std::fs::write(seg.join("segment.json"), json!({"seg_id": n}).to_string()).unwrap();
        if let Some(v) = video {
            std::fs::write(seg.join("fullstream.mp4"), v).unwrap();
        }
    }
    std::fs::write(
        rec.join("recording.json"),
        json!({"rec_id": "r1", "rec_info": {"Name": "kitchen"}, "rec_created": "2019-04-01T10:00:00Z", "rec_length": 3.0}).to_string(),
    )
    .unwrap();
    std::fs::write(root.join("projects/p1/project.json"), json!({"pr_id": "p1"}).to_string()).unwrap();
    rec
}

#[test]
fn glasses2_recordings_read_like_any_other() {
    let root = scratch("g2");
    let rec_dir = g2_card(&root, None);
    assert_eq!(Recording::detect(&rec_dir), Some(Model::Glasses2));

    let rec = Recording::open(&rec_dir).unwrap();
    assert_eq!(rec.name.as_deref(), Some("kitchen"));
    assert_eq!(rec.duration, Some(3.0));
    assert_eq!(rec.parts.len(), 2, "one part per segment");

    let gaze = rec.parts[0].gaze().unwrap();
    assert_eq!(gaze.len(), 100);
    // Video time: 120 ms of video before the first gaze frame.
    assert!((gaze[0].timestamp.unwrap() - 0.12).abs() < 1e-9, "{:?}", gaze[0].timestamp);
    assert!((gaze[1].timestamp.unwrap() - 0.14).abs() < 1e-9);
    let g = &gaze[0];
    assert!((g.gaze2d.unwrap()[1] - 0.4).abs() < 1e-6);
    assert_eq!(g.gaze3d, Some([10.0, -20.0, 800.0]));
    assert_eq!((g.left.pupil_diameter, g.right.pupil_diameter), (Some(3.0), Some(4.0)));
    assert_eq!(g.left.gaze_origin, Some([-30.0, 0.0, -25.0]), "pupil centre is the gaze origin");
    assert_eq!(g.right.gaze_direction, Some([0.0, 0.0, 1.0]));
    assert!(gaze[9].gaze2d.is_none() && gaze[9].left.pupil_diameter.is_some(), "status 1 drops just that value");
    assert_eq!(gaze.iter().filter(|g| g.is_valid()).count(), 90);

    let imu = rec.parts[0].imu().unwrap();
    assert_eq!(imu.len(), 200);
    assert_eq!(imu[0].gyroscope, Some([1.0, 2.0, 3.0]));
    assert!((imu[0].timestamp.unwrap() - 0.12).abs() < 1e-9, "on the eye tracker's video clock");

    let (events, sync) = rec.parts[0].events().unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].tag, "door opened");
    assert_eq!(events[0].object["type"], "marker");
    assert!((events[0].timestamp.unwrap() - 1.12).abs() < 1e-9);
    assert_eq!((sync[0].direction.as_str(), sync[0].value), ("in", 1));

    assert_eq!(rec.parts[1].gaze().unwrap().len(), 50, "the second segment is its own part");
    // Frame 10 is 0.32 s into the video and was 10:00:00 UTC.
    let start = rec.parts[0].start_unix().unwrap();
    assert!((start - (1_554_112_800.0 - 0.32)).abs() < 1e-6, "{start}");

    // The card root lists its recordings; a segment folder opens alone.
    let found = glasses2::find_recordings(&root).unwrap();
    assert_eq!(found.len(), 1);
    let seg = Recording::open(rec_dir.join("segments/2")).unwrap();
    assert_eq!((seg.parts.len(), seg.name.as_deref()), (1, Some("kitchen")));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn tslv_cut_off_mid_record_keeps_what_came_before() {
    let mut bytes = g2_eye_tracker(0.2);
    bytes.truncate(bytes.len() - 30);
    let records = glasses2::parse_tslv(&bytes).unwrap();
    assert!(records.len() > 20);
    assert!(!records.iter().any(|r| matches!(r.item, glasses2::Item::End(_))));
}

// ── Glasses X: protobuf ───────────────────────────────────────────────────────

const GX_START_US: i64 = 1_760_000_000_000_000;

fn delimited(messages: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for m in messages {
        pb::varint(&mut out, m.len() as u64);
        out.extend_from_slice(m);
    }
    out
}

fn point(xs: &[f32]) -> Vec<u8> {
    let mut m = Vec::new();
    for (i, x) in xs.iter().enumerate() {
        pb::float(&mut m, i as u32 + 1, *x);
    }
    m
}

fn gx_folder(dir: &Path, video: Option<&[u8]>) {
    std::fs::write(
        dir.join("recording.json"),
        json!({
            "uuid": "gx-1", "version": "5.0", "name": "street", "created": "2026-05-01T09:00:00Z",
            "duration": 2.0, "videoStartTime": GX_START_US,
            "glasses": {"serialNumber": "GX-0001", "productModel": "Glasses X", "firmware": "1.2.3"},
            "host": {"deviceModel": "Pixel"}
        })
        .to_string(),
    )
    .unwrap();
    let (mut g2d, mut g3d, mut ag, mut mag) = (vec![], vec![], vec![], vec![]);
    for i in 0..100i64 {
        let ts = GX_START_US + 50_000 + i * 20_000;
        let mut m = Vec::new();
        pb::int(&mut m, 1, ts);
        if i != 7 {
            pb::message(&mut m, 2, &point(&[0.5, 0.25 + i as f32 * 0.001]));
        }
        g2d.push(m);

        let mut eye = Vec::new();
        pb::boolean(&mut eye, 1, true);
        pb::message(&mut eye, 2, &point(&[31.0, 1.0, -20.0]));
        pb::boolean(&mut eye, 3, true);
        pb::message(&mut eye, 4, &point(&[0.0, 0.0, 1.0]));
        pb::boolean(&mut eye, 5, i % 2 == 0);
        pb::float(&mut eye, 6, 3.25);
        let mut m = Vec::new();
        pb::int(&mut m, 1, ts);
        pb::message(&mut m, 2, &eye);
        pb::message(&mut m, 3, &eye);
        pb::boolean(&mut m, 10, true);
        pb::message(&mut m, 11, &point(&[5.0, 6.0, 700.0]));
        g3d.push(m);
    }
    for i in 0..200i64 {
        let mut m = Vec::new();
        pb::int(&mut m, 1, GX_START_US + i * 10_000);
        pb::message(&mut m, 2, &point(&[0.0, -9.81, 0.0]));
        pb::message(&mut m, 3, &point(&[std::f32::consts::PI, 0.0, 0.0]));
        ag.push(m);
    }
    for i in 0..20i64 {
        let mut m = Vec::new();
        pb::int(&mut m, 1, GX_START_US + i * 100_000);
        pb::message(&mut m, 2, &point(&[20.0, 0.0, -40.0]));
        mag.push(m);
    }
    // A recording cut off mid-message: the last one is half there.
    let mut gaze2d = delimited(&g2d);
    gaze2d.extend_from_slice(&[40, 8, 1, 2]);
    std::fs::write(dir.join("gaze2d.pb.gz"), gzip(&gaze2d)).unwrap();
    std::fs::write(dir.join("gaze3d.pb.gz"), gzip(&delimited(&g3d))).unwrap();
    std::fs::write(dir.join("accelerometergyro.pb.gz"), gzip(&delimited(&ag))).unwrap();
    std::fs::write(dir.join("magnetometer.pb.gz"), gzip(&delimited(&mag))).unwrap();
    if let Some(v) = video {
        std::fs::write(dir.join("scenevideo.mp4"), v).unwrap();
    }
}

#[test]
fn glassesx_recordings_read_like_any_other() {
    let dir = scratch("gx");
    gx_folder(&dir, None);
    assert_eq!(Recording::detect(&dir), Some(Model::GlassesX));
    let rec = Recording::open(dir.join("recording.json")).unwrap();
    assert_eq!((rec.name.as_deref(), rec.duration, rec.parts.len()), (Some("street"), Some(2.0), 1));
    assert_eq!(rec.parts[0].start_unix(), tobii::system::parse_rfc3339("2026-05-01T09:00:00Z"));

    let gaze = rec.parts[0].gaze().unwrap();
    assert_eq!(gaze.len(), 100, "the half message at the end is dropped");
    assert!((gaze[0].timestamp.unwrap() - 0.05).abs() < 1e-9, "seconds from videoStartTime");
    assert!((gaze[0].gaze2d.unwrap()[0] - 0.5).abs() < 1e-6);
    assert!(gaze[7].gaze2d.is_none(), "no point, no gaze2d");
    assert_eq!(gaze[0].gaze3d, Some([5.0, 6.0, 700.0]), "the convergence point");
    assert_eq!(gaze[0].left.gaze_origin, Some([31.0, 1.0, -20.0]));
    assert_eq!(gaze[0].right.pupil_diameter, Some(3.25));
    assert_eq!(gaze[1].right.pupil_diameter, None, "pupil flagged invalid");

    let imu = rec.parts[0].imu().unwrap();
    assert_eq!(imu.len(), 220);
    let gyro = imu.iter().find_map(|s| s.gyroscope).unwrap();
    assert!((gyro[0] - 180.0).abs() < 1e-3, "rad/s become °/s: {gyro:?}");
    assert!(imu.iter().any(|s| s.magnetometer == Some([20.0, 0.0, -40.0])));
    assert!(imu.windows(2).all(|w| w[0].timestamp <= w[1].timestamp), "merged in time order");
    assert!(rec.parts[0].events().unwrap().0.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn glasses3_folders_open_through_the_same_door() {
    let dir = scratch("g3");
    std::fs::write(
        dir.join("recording.g3"),
        json!({"uuid": "u", "name": "lab", "duration": 1.0,
               "scenecamera": {"file": "scenevideo.mp4", "gaze-overlay": true},
               "gaze": {"file": "gazedata.gz", "samples": 1, "valid-samples": 1}})
        .to_string(),
    )
    .unwrap();
    let line = json!({"type": "gaze", "timestamp": 0.5, "data": {"gaze2d": [0.1, 0.9]}}).to_string();
    std::fs::write(dir.join("gazedata.gz"), gzip(line.as_bytes())).unwrap();
    let rec = Recording::open(&dir).unwrap();
    assert_eq!(rec.model, Model::Glasses3);
    assert!(rec.gaze_overlay);
    assert_eq!(rec.parts[0].gaze().unwrap()[0].gaze2d, Some([0.1, 0.9]));
    assert!(Recording::open(scratch("empty")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A heatmap-style overlay drawn over Glasses 2 and Glasses X video through
/// `export_with`, using the part's gaze.
#[cfg(feature = "video")]
#[test]
fn other_models_export_with_gaze() {
    let video = common::mock::video::scene_mp4(3.0);
    for (name, model) in [("g2-export", Model::Glasses2), ("gx-export", Model::GlassesX)] {
        let root = scratch(name);
        let dir = match model {
            Model::Glasses2 => g2_card(&root, Some(&video)).join("segments/1"),
            _ => {
                gx_folder(&root, Some(&video));
                root.clone()
            }
        };
        let rec = Recording::open(&dir).unwrap();
        let part = &rec.parts[0];
        let gaze = part.gaze().unwrap();
        let out = root.join("out.mp4");
        let opts = tobii::video::ExportOptions { end: Some(1.5), ..Default::default() };
        let stats = tobii::video::export_with_gaze(part.video.as_ref().unwrap(), &gaze, &out, &opts, |_| {}).unwrap();
        assert!(stats.frames > 30, "{model:?}: {} frames", stats.frames);
        assert!(stats.frames_with_gaze > stats.frames / 2, "{model:?}: gaze on {} of {}", stats.frames_with_gaze, stats.frames);
        let _ = std::fs::remove_dir_all(&root);
    }
}
