//! The LSL outlets against a real LSL consumer: pylsl, in a Python
//! subprocess, resolving the streams over the network and pulling samples.
//!
//! The outlets are rlsl (pure Rust); the consumer is pylsl over the reference
//! C++ liblsl — so this checks the two interoperate. Needs pylsl
//! (`TOBII_PYLSL`, a directory to put on Python's path, or an installed
//! one); skipped, with a note, when it is missing.

#![cfg(feature = "lsl")]

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use tobii::lsl::LslOutlets;
use tobii::types::{EyeData, GazeSample, ImuSample, UserEvent};

const CONSUMER: &str = r#"
import json, os, sys
if os.environ.get("TOBII_PYLSL"):
    sys.path.insert(0, os.environ["TOBII_PYLSL"])
import pylsl
found = {}
for kind in ["Gaze", "IMU", "Markers"]:
    s = [x for x in pylsl.resolve_byprop("type", kind, timeout=10) if x.name().startswith("tobii-test")]
    found[kind] = pylsl.StreamInlet(s[0], max_buflen=10)
info = found["Gaze"].info()
labels = []
ch = info.desc().child("channels").child("channel")
while not ch.empty():
    labels.append(ch.child_value("label")); ch = ch.next_sibling()
gaze = []
while len(gaze) < 20:
    sample, ts = found["Gaze"].pull_sample(timeout=10)
    if sample is None: break
    gaze.append([ts] + sample)
imu, _ = found["IMU"].pull_sample(timeout=10)
marker, _ = found["Markers"].pull_sample(timeout=10)
nan = lambda xs: [None if isinstance(x, float) and x != x else x for x in xs]  # JSON has no NaN
print(json.dumps({"rate": info.nominal_srate(), "channels": info.channel_count(), "labels": labels,
                  "gaze": [nan(g) for g in gaze], "imu": nan(imu), "marker": marker}))
"#;

#[test]
fn pylsl_receives_gaze_imu_and_markers() {
    let outlets = LslOutlets::new("tobii-test", "TG03B-TEST", 50.0).unwrap();
    let mut py = Command::new("python3");
    py.arg("-I").arg("-c").arg(CONSUMER).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Ok(p) = std::env::var("TOBII_PYLSL") {
        py.env("TOBII_PYLSL", p);
    }
    if let Ok(lib) = std::env::var("PYLSL_LIB") {
        py.env("PYLSL_LIB", lib);
    }
    let mut child = py.spawn().expect("python3");

    // Push at 50 Hz until the consumer is done: device time starts at 100 s.
    let start = Instant::now();
    let mut i = 0u64;
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        assert!(start.elapsed() < Duration::from_secs(30), "the consumer did not finish");
        let t = 100.0 + i as f64 * 0.02;
        outlets.push_gaze(&GazeSample {
            timestamp: Some(t),
            gaze2d: Some([0.25, 0.5 + (i % 10) as f64 * 0.01]),
            gaze3d: Some([1.0, 2.0, 700.0]),
            left: EyeData { pupil_diameter: Some(3.5), ..Default::default() },
            right: EyeData::default(),
        });
        if i % 2 == 0 {
            outlets.push_imu(&ImuSample { timestamp: Some(t), accelerometer: Some([0.0, -9.81, 0.0]), gyroscope: Some([1.0, 2.0, 3.0]), magnetometer: None });
        }
        if i % 25 == 0 {
            outlets.push_event(&UserEvent { timestamp: Some(t), tag: "door".into(), object: serde_json::json!({"open": true}) });
        }
        i += 1;
        std::thread::sleep(Duration::from_millis(20));
    };
    let (mut out, mut err) = (String::new(), String::new());
    child.stdout.take().unwrap().read_to_string(&mut out).unwrap();
    child.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    if !status.success() {
        if err.contains("No module named 'pylsl'") {
            eprintln!("skipped: pylsl not found (set TOBII_PYLSL)");
            return;
        }
        panic!("consumer failed: {err}");
    }
    let got: serde_json::Value = serde_json::from_str(out.trim()).unwrap_or_else(|e| panic!("{e}: {out}"));
    assert_eq!(got["rate"], 50.0);
    assert_eq!(got["channels"], 14);
    assert_eq!(got["labels"][0], "gaze2d_x");
    assert_eq!(got["labels"][13], "valid");
    let gaze = got["gaze"].as_array().unwrap();
    assert_eq!(gaze.len(), 20);
    let first = gaze[0].as_array().unwrap();
    assert_eq!(first[1], 0.25);
    assert_eq!(first[12], 3.5, "left pupil");
    assert!(first[13].is_null(), "the untracked right pupil is NaN: {:?}", first[13]);
    // Device spacing is kept: 20 ms between samples, on LSL's clock.
    let ts: Vec<f64> = gaze.iter().map(|s| s[0].as_f64().unwrap()).collect();
    assert!(ts.windows(2).all(|w| ((w[1] - w[0]) - 0.02).abs() < 1e-6), "{ts:?}");
    assert!((ts[0] - outlets.local_clock()).abs() < 30.0, "on LSL's clock, not the device's");
    assert_eq!(got["imu"][4], 2.0, "gyroscope y");
    assert_eq!(got["marker"][0], "door");
    assert_eq!(got["marker"][1], r#"{"open":true}"#);
}
