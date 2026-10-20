//! Recording settings, the recorder, recordings on the card, and their files
//! — against the mock unit, which serves real file formats over HTTP.

mod common;

use std::path::PathBuf;
use std::time::Duration;

use serde_json::json;
use tobii::prelude::*;
use tokio::sync::mpsc::Receiver;

use common::mock;

async fn connect_with(options: mock::Options) -> (Receiver<G3Event>, G3Handle) {
    let addr = mock::spawn_with(options).await;
    let client = G3Client::new(G3ClientConfig { request_timeout_secs: 2, ..Default::default() });
    client.connect_host(&addr.to_string()).await.expect("connect to mock")
}

async fn connect() -> (Receiver<G3Event>, G3Handle) {
    connect_with(mock::Options::default()).await
}

async fn next_matching(rx: &mut Receiver<G3Event>, pred: impl Fn(&G3Event) -> bool) -> G3Event {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let event = rx.recv().await.expect("channel closed");
            if pred(&event) {
                return event;
            }
        }
    })
    .await
    .expect("no matching event within 2 s")
}

/// A fresh, empty directory for one test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tobii-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const PILOT: &str = "5a5c3d2e-0000-4000-8000-000000000001";

// ── Settings ──────────────────────────────────────────────────────────────────

#[tokio::test]
async fn recording_settings() {
    let (mut rx, h) = connect().await;

    let s = h.recording_settings().await.unwrap();
    assert_eq!(s.mode, Some(RecordingMode::Analysis));
    assert_eq!(s.record_audio, Some(true));
    assert_eq!(s.exposure.unwrap().mode(), Some(ExposureMode::Combined));

    h.set_recording_mode(RecordingMode::Video).await.unwrap();
    assert_eq!(h.recording_mode().await.unwrap(), RecordingMode::Video);
    assert!(h.gaze_overlay().await.unwrap());
    let G3Event::SettingChanged { node, property } = next_matching(&mut rx, |e| matches!(e, G3Event::SettingChanged { .. })).await else { unreachable!() };
    assert_eq!((node.as_str(), property.as_str()), ("settings", "gaze-overlay"));

    h.set_record_audio(false).await.unwrap();
    assert!(!h.record_audio().await.unwrap());
    assert_eq!(h.get("settings.mute-audio").await.unwrap(), json!(true));

    h.set_exposure_mode(ExposureMode::Gaze).await.unwrap();
    assert_eq!(h.exposure().await.unwrap(), ExposureSettings::preset(ExposureMode::Gaze));
    let bad = ExposureSettings { gaze_spot_size: 40.0, ..ExposureSettings::preset(ExposureMode::Gaze) };
    assert!(h.set_exposure(bad).await.is_err());

    h.zoom_on(0.4, 0.6).await.unwrap();
    assert!(h.zoomed().await.unwrap());
    h.zoom_off().await.unwrap();
    assert!(!h.zoomed().await.unwrap());
    assert!(h.zoom_on(1.5, 0.5).await.is_err());
}

#[tokio::test]
async fn settings_are_locked_while_recording() {
    let (_rx, h) = connect().await;
    h.start_recording().await.unwrap();
    let err = h.set_recording_mode(RecordingMode::Video).await.unwrap_err();
    assert!(format!("{err:#}").contains("refused"), "{err:#}");
    assert_eq!(h.recording_mode().await.unwrap(), RecordingMode::Analysis);
    h.stop_recording().await.unwrap();
    h.set_recording_mode(RecordingMode::Video).await.unwrap();
}

// ── Recorder ──────────────────────────────────────────────────────────────────

#[tokio::test]
async fn record_with_name_and_participant() {
    let (mut rx, h) = connect().await;
    assert_eq!(h.current_recording().await.unwrap(), None);
    assert_eq!(h.recording_duration().await.unwrap(), None);

    let participant = json!({"name": "P07", "group": "control"});
    let uuid = h.start_recording_with(Some("session 7"), Some(&participant)).await.unwrap();
    assert_eq!(h.recorder_name().await.unwrap().as_deref(), Some("session 7"));
    assert_eq!(h.participant().await.unwrap(), Some(participant.clone()));
    assert_eq!(h.recorder_meta_keys().await.unwrap(), ["participant"]);
    h.set_recorder_meta("notes", b"bright room").await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(h.recording_duration().await.unwrap().unwrap() > 0.0);

    h.stop_recording().await.unwrap();
    let G3Event::RecordingAdded(added) = next_matching(&mut rx, |e| matches!(e, G3Event::RecordingAdded(_))).await else { unreachable!() };
    assert_eq!(added, uuid);

    let info = h.recording(&uuid).await.unwrap();
    assert_eq!(info.name.as_deref(), Some("session 7"));
    assert_eq!(h.recording_participant(&uuid).await.unwrap(), Some(participant));
    assert_eq!(h.recording_meta(&uuid, "notes").await.unwrap(), Some(Meta::Text("bright room".into())));
    assert_eq!(h.recording_meta(&uuid, "absent").await.unwrap(), None);
}

#[tokio::test]
async fn calibration_variants() {
    let (_rx, h) = connect().await;
    assert!(h.calibrate().await.unwrap());
    assert_eq!(h.calibrate_with_marker(true).await.unwrap(), json!("calibrated-with-marker"));
    h.emit_calibration_markers().await.unwrap();
}

// ── Recordings on the card ────────────────────────────────────────────────────

#[tokio::test]
async fn list_find_rename_delete() {
    let (mut rx, h) = connect().await;
    let all = h.recordings().await.unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].name.as_deref(), Some("pilot"));
    assert_eq!(all[0].folder.as_deref(), Some("20261019T101500Z"));
    assert_eq!(all[1].gaze_overlay, Some(true));
    let coverage = all[0].gaze_coverage().unwrap();
    assert!(coverage > 0.9 && coverage < 1.0, "{coverage}");

    assert_eq!(h.find_recording("5a5c3d2e-0000-4000-8000-000000000001").await.unwrap().uuid, PILOT);
    assert_eq!(h.find_recording("PILOT").await.unwrap().uuid, PILOT);
    assert!(h.find_recording("5a5c").await.is_err(), "ambiguous prefix should fail");
    assert!(h.find_recording("nope").await.is_err());

    h.rename_recording(PILOT, "pilot (final)").await.unwrap();
    assert_eq!(h.recording(PILOT).await.unwrap().name.as_deref(), Some("pilot (final)"));

    h.delete_recording(PILOT).await.unwrap();
    let G3Event::RecordingRemoved(removed) = next_matching(&mut rx, |e| matches!(e, G3Event::RecordingRemoved(_))).await else { unreachable!() };
    assert_eq!(removed, PILOT);
    assert!(h.recording(PILOT).await.is_err());
    assert!(h.delete_recording(PILOT).await.is_err(), "deleting twice should fail");
    assert_eq!(h.recordings().await.unwrap().len(), 1);
}

// ── Files ─────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn index_and_file_list() {
    let (_rx, h) = connect().await;
    let index = h.recording_index(PILOT).await.unwrap();
    assert_eq!(index.scene_video.as_deref(), Some("scenevideo.mp4"));
    assert_eq!(index.gaze_samples, Some(300));
    assert_eq!(index.snapshots.len(), 1);

    let names: Vec<String> = h.recording_files(PILOT).await.unwrap().into_iter().map(|f| f.name).collect();
    for want in ["recording.g3", "gazedata.gz", "imudata.gz", "eventdata.gz", "scenevideo.mp4", "meta/participant"] {
        assert!(names.contains(&want.to_owned()), "{want} missing from {names:?}");
    }
    let raw = h.fetch_recording_file(PILOT, "gazedata.gz").await.unwrap();
    assert_eq!(&raw[..2], &[0x1f, 0x8b], "data files are served gzipped, as stored");
    assert!(h.fetch_recording_file(PILOT, "../../etc/passwd").await.is_err());
}

#[tokio::test]
async fn parsed_data_files() {
    let (_rx, h) = connect().await;

    let gaze = h.recording_gaze(PILOT).await.unwrap();
    assert_eq!(gaze.len(), 300);
    assert_eq!(gaze[1].timestamp, Some(0.02));
    let valid = gaze.iter().filter(|g| g.is_valid()).count();
    assert!(valid > 280 && valid < 300, "{valid} valid — the blink should be missing");
    assert!(gaze[0].left.pupil_diameter.is_some());

    let imu = h.recording_imu(PILOT).await.unwrap();
    assert_eq!(imu.iter().filter(|s| s.accelerometer.is_some()).count(), 600);
    assert_eq!(imu.iter().filter(|s| s.magnetometer.is_some()).count(), 60);

    let (events, sync) = h.recording_events(PILOT).await.unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].tag, "stimulus");
    assert_eq!(sync.iter().map(|s| s.value).collect::<Vec<_>>(), [1, 0]);
}

#[tokio::test]
async fn video_info_by_range_and_without() {
    for ranges in [true, false] {
        let (_rx, h) = connect_with(mock::Options { ranges, ..Default::default() }).await;
        let info = h.recording_video_info(PILOT).await.unwrap();
        assert_eq!(info.duration, Some(6.0), "ranges={ranges}");
        let video = info.video().unwrap();
        assert_eq!((video.width, video.height), (Some(1920), Some(1080)));
        assert_eq!(video.codec, "avc1");
        assert!((video.frame_rate().unwrap() - 25.0).abs() < 1e-9);
        assert_eq!(info.audio().unwrap().sample_rate, Some(48_000));
    }
}

#[tokio::test]
async fn download_parse_and_resume() {
    let (_rx, h) = connect().await;
    let dir = scratch("download");

    let mut reports: Vec<DownloadProgress> = vec![];
    let done = h.download_recording(PILOT, &dir, |p| reports.push(p.clone())).await.unwrap();
    assert_eq!(done.dir, dir.join("20261019T101500Z"));
    assert!(done.files.iter().all(|f| f.exists()));
    assert!(!done.files.iter().any(|f| f.extension().is_some_and(|e| e == "part")));

    // Progress only moves forward, and ends at the total.
    let total = reports[0].total.unwrap();
    assert!(reports.windows(2).all(|w| w[0].bytes <= w[1].bytes));
    assert_eq!(reports.last().unwrap().bytes, total);
    assert_eq!(done.fetched, total);

    // What landed on disk reads back with the offline reader.
    let local = LocalRecording::open(&done.dir).unwrap();
    assert_eq!(local.index.name.as_deref(), Some("pilot"));
    assert_eq!(local.gaze().unwrap().len(), 300);
    assert_eq!(local.imu().unwrap().len(), 660);
    assert_eq!(local.events().unwrap().0.len(), 1);
    assert_eq!(local.scene_video().unwrap().video().unwrap().width, Some(1920));
    assert_eq!(local.meta_keys(), ["participant"]);
    assert_eq!(local.meta("participant").unwrap(), Meta::Json(json!({"name": "P01", "age": 31})));

    // Again: everything is already there, so nothing is fetched.
    let again = h.download_recording(PILOT, &dir, |_| {}).await.unwrap();
    assert_eq!(again.fetched, 0);

    // A file that was cut short is fetched again.
    std::fs::write(done.dir.join("gazedata.gz"), b"short").unwrap();
    let repaired = h.download_recording(PILOT, &dir, |_| {}).await.unwrap();
    assert!(repaired.fetched > 0);
    assert_eq!(LocalRecording::open(&done.dir).unwrap().gaze().unwrap().len(), 300);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn single_file_download() {
    let (_rx, h) = connect().await;
    let dir = scratch("single");
    let dest = dir.join("video.mp4");
    let mut last = (0, None);
    let n = h.download_recording_file(PILOT, "scenevideo.mp4", &dest, |done, size| last = (done, size)).await.unwrap();
    assert_eq!(last, (n, Some(n)));
    assert_eq!(Mp4Info::open(&dest).unwrap().duration, Some(6.0));
    assert!(h.download_recording_file(PILOT, "missing.bin", dir.join("x"), |_, _| {}).await.is_err());
    assert!(!dir.join("x.part").exists(), "a failed download leaves no partial file");
    let _ = std::fs::remove_dir_all(&dir);
}
