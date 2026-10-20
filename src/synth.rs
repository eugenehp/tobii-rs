//! Synthetic recordings with a known answer, for validating analysis.
//!
//! A [`Scenario`] describes a wearer: fixations at random targets across
//! the scene camera's field of view, saccades between them timed by the
//! main sequence (duration ≈ 2.2 ms per degree + 21 ms, a smooth velocity
//! profile), blinks at a given rate, angular noise on every sample, pupil
//! diameter that changes over the recording, trial events and TTL pulses on
//! the sync port. [`Scenario::generate`] makes the samples and the
//! [`Truth`] — what happened when — and [`Synthetic`] writes them as a
//! Glasses 3, Glasses 2 or Glasses X recording that [`crate::formats`]
//! reads like any other.
//!
//! [`compare`] scores an analysis against the truth: sample-by-sample
//! agreement (accuracy and Cohen's κ), fixations found and how close their
//! edges are, saccade amplitude and direction errors, and blinks found.
//!
//! ```no_run
//! use tobii::analysis::{blinks, saccades, IvtFilter};
//! use tobii::formats::Recording;
//! use tobii::synth::{compare, Scenario};
//!
//! let synth = Scenario::default().generate();
//! synth.write_glasses3("synthetic")?;
//! let gaze = Recording::open("synthetic")?.parts[0].gaze()?;
//! let moves = IvtFilter::default().classify(&gaze);
//! let report = compare(&synth.truth, &moves, &blinks(&gaze), &saccades(&moves, 16.0 / 9.0));
//! println!("κ = {:.3}, {} of {} fixations found", report.kappa, report.fixations_matched, report.fixations_true);
//! # anyhow::Ok(())
//! ```

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::analysis::{Blink, EyeMovement, MovementKind, Saccade};
use crate::types::{EyeData, GazeSample, ImuSample, SyncPortSample, UserEvent};

/// What to simulate. [`Default`] is 60 s of a seated wearer at 50 Hz.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scenario {
    /// Seconds.
    pub duration: f64,
    /// Gaze samples per second (50 or 100 on Glasses 3).
    pub rate: f64,
    pub seed: u64,
    /// Fixation durations, uniformly in this range, seconds.
    pub dwell: (f64, f64),
    /// How far from straight ahead targets go, degrees, horizontally and
    /// vertically.
    pub field: (f64, f64),
    /// The shortest saccade, degrees: targets closer than this to the last
    /// are drawn again.
    pub min_amplitude: f64,
    /// Gaze noise, standard deviation in degrees, independently on each axis.
    pub noise: f64,
    /// Blinks per minute.
    pub blink_rate: f64,
    /// Blink durations, uniformly in this range, seconds.
    pub blink_duration: (f64, f64),
    /// Pupil diameter, mm: the base, and how much it rises during every
    /// other trial.
    pub pupil: (f64, f64),
    /// A trial every this many seconds, with `trial-start` and `trial-end`
    /// events one second in and two seconds before the next.
    pub trial_every: f64,
    /// The scene camera's field of view, degrees, horizontally and
    /// vertically (Glasses 3: about 95 × 63).
    pub camera_fov: (f64, f64),
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            duration: 60.0,
            rate: 50.0,
            seed: 1,
            dwell: (0.18, 0.9),
            field: (20.0, 12.0),
            min_amplitude: 3.0,
            noise: 0.15,
            blink_rate: 15.0,
            blink_duration: (0.10, 0.30),
            pupil: (3.4, 0.5),
            trial_every: 10.0,
            camera_fov: (95.0, 63.0),
        }
    }
}

/// A fixation as it happened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrueFixation {
    pub start: f64,
    pub end: f64,
    /// Where on the scene video, normalised.
    pub point: [f64; 2],
}

/// A saccade as it happened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrueSaccade {
    pub start: f64,
    pub end: f64,
    /// Degrees.
    pub amplitude: f64,
    /// Degrees in the picture, counterclockwise from the right.
    pub direction: f64,
}

/// What happened, and when.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Truth {
    /// Fixations, split where a blink falls in one.
    pub fixations: Vec<TrueFixation>,
    pub saccades: Vec<TrueSaccade>,
    /// `(start, end)`, seconds: the samples within have no gaze.
    pub blinks: Vec<(f64, f64)>,
    /// `(start, end)` of each trial, seconds.
    pub trials: Vec<(f64, f64)>,
}

impl Truth {
    /// What the wearer was doing at `t`: a fixation, a saccade or a blink.
    pub fn kind_at(&self, t: f64) -> Option<MovementKind> {
        let inside = |s: f64, e: f64| t >= s && t < e;
        if self.blinks.iter().any(|&(s, e)| inside(s, e)) {
            Some(MovementKind::Blink)
        } else if self.saccades.iter().any(|s| inside(s.start, s.end)) {
            Some(MovementKind::Saccade)
        } else if self.fixations.iter().any(|f| inside(f.start, f.end)) {
            Some(MovementKind::Fixation)
        } else {
            None
        }
    }
}

/// A generated recording: its samples and what they show.
#[derive(Debug, Clone)]
pub struct Synthetic {
    pub scenario: Scenario,
    pub gaze: Vec<GazeSample>,
    pub imu: Vec<ImuSample>,
    pub events: Vec<UserEvent>,
    pub sync: Vec<SyncPortSample>,
    pub truth: Truth,
}

/// `SplitMix64` with Box–Muller: small, seeded, the same everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, (a, b): (f64, f64)) -> f64 {
        a + (b - a) * self.uniform()
    }

    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// A gaze direction (unit vector, z forward, x right, y down) for an
/// azimuth and elevation in degrees.
fn direction(az: f64, el: f64) -> [f64; 3] {
    let (a, e) = (az.to_radians(), el.to_radians());
    [a.sin() * e.cos(), e.sin(), a.cos() * e.cos()]
}

fn angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).acos().to_degrees()
}

impl Scenario {
    /// Where on the scene video a direction lands, normalised.
    fn project(&self, d: [f64; 3]) -> [f64; 2] {
        let (h, v) = ((self.camera_fov.0 / 2.0).to_radians().tan(), (self.camera_fov.1 / 2.0).to_radians().tan());
        [0.5 + d[0] / d[2] / (2.0 * h), 0.5 + d[1] / d[2] / (2.0 * v)]
    }

    fn aspect(&self) -> f64 {
        (self.camera_fov.0 / 2.0).to_radians().tan() / (self.camera_fov.1 / 2.0).to_radians().tan()
    }

    /// The samples and the truth.
    pub fn generate(&self) -> Synthetic {
        let mut rng = Rng(self.seed);
        let dt = 1.0 / self.rate;
        // The plan: fixation, saccade, fixation, … as (start, end, from, to).
        struct Leg {
            start: f64,
            end: f64,
            from: (f64, f64),
            to: (f64, f64),
        }
        let mut legs: Vec<Leg> = Vec::new();
        let mut at = (rng.range((-self.field.0, self.field.0)), rng.range((-self.field.1, self.field.1)));
        let mut t = 0.0;
        while t < self.duration {
            let dwell = rng.range(self.dwell);
            legs.push(Leg { start: t, end: t + dwell, from: at, to: at });
            t += dwell;
            let next = loop {
                let n = (rng.range((-self.field.0, self.field.0)), rng.range((-self.field.1, self.field.1)));
                if angle(direction(at.0, at.1), direction(n.0, n.1)) >= self.min_amplitude {
                    break n;
                }
            };
            let amp = angle(direction(at.0, at.1), direction(next.0, next.1));
            let dur = (2.2 * amp + 21.0) / 1000.0;
            legs.push(Leg { start: t, end: t + dur, from: at, to: next });
            t += dur;
            at = next;
        }

        // Blinks, within fixations, at the rate asked for.
        let mut blinks: Vec<(f64, f64)> = Vec::new();
        let count = (self.duration / 60.0 * self.blink_rate).round() as usize;
        let fixations: Vec<&Leg> = legs.iter().filter(|l| l.from == l.to && l.end < self.duration).collect();
        for _ in 0..count * 4 {
            if blinks.len() >= count || fixations.is_empty() {
                break;
            }
            let f = fixations[(rng.uniform() * fixations.len() as f64) as usize % fixations.len()];
            let d = rng.range(self.blink_duration);
            if f.end - f.start < d + 0.2 {
                continue;
            }
            let s = f.start + 0.1 + rng.uniform() * (f.end - f.start - d - 0.2);
            if blinks.iter().all(|&(a, b)| s + d + 0.3 < a || s > b + 0.3) {
                blinks.push((s, s + d));
            }
        }
        blinks.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Trials and the sync port.
        let mut events = Vec::new();
        let mut sync = Vec::new();
        let mut trials = Vec::new();
        let mut k = 0;
        while self.trial_every > 0.0 && (f64::from(k) + 1.0) * self.trial_every <= self.duration + 1e-9 {
            let (s, e) = (f64::from(k) * self.trial_every + 1.0, (f64::from(k) + 1.0) * self.trial_every - 2.0);
            trials.push((s, e));
            events.push(UserEvent { timestamp: Some(s), tag: "trial-start".into(), object: json!({ "type": "trial", "trial": k + 1 }) });
            events.push(UserEvent { timestamp: Some(e), tag: "trial-end".into(), object: json!({ "type": "trial", "trial": k + 1 }) });
            let pulse = s + (e - s) / 2.0;
            sync.push(SyncPortSample { timestamp: Some(pulse), direction: "in".into(), value: 1 });
            sync.push(SyncPortSample { timestamp: Some(pulse + 0.5), direction: "in".into(), value: 0 });
            k += 1;
        }
        let pupil_at = |t: f64| {
            let rise = trials.iter().enumerate().any(|(i, &(s, e))| i % 2 == 1 && t >= s && t < e);
            self.pupil.0 + if rise { self.pupil.1 } else { 0.0 }
        };

        // Samples.
        let mut gaze = Vec::new();
        let n = (self.duration * self.rate).round() as usize;
        let mut li = 0;
        for i in 0..n {
            let t = i as f64 * dt;
            while li + 1 < legs.len() && legs[li].end <= t {
                li += 1;
            }
            let leg = &legs[li];
            let blink = blinks.iter().any(|&(s, e)| t >= s && t < e);
            if blink {
                gaze.push(GazeSample { timestamp: Some(t), left: closed(), right: closed(), ..Default::default() });
                continue;
            }
            // Minimum-jerk position along the saccade.
            let f = if leg.from == leg.to { 0.0 } else { ((t - leg.start) / (leg.end - leg.start)).clamp(0.0, 1.0) };
            let s = f * f * f * (10.0 - 15.0 * f + 6.0 * f * f);
            let (az, el) = (leg.from.0 + (leg.to.0 - leg.from.0) * s, leg.from.1 + (leg.to.1 - leg.from.1) * s);
            let d = direction(az + rng.gauss() * self.noise, el + rng.gauss() * self.noise);
            let pupil = pupil_at(t);
            let eye = |side: f64, p: f64| EyeData {
                gaze_origin: Some([30.0 * side, 0.0, -25.0]),
                gaze_direction: Some(d),
                pupil_diameter: Some(p),
                blink: Some(false),
            };
            let p = self.project(d);
            gaze.push(GazeSample {
                timestamp: Some(t),
                gaze2d: Some(p),
                gaze3d: Some([d[0] * 600.0, d[1] * 600.0, d[2] * 600.0]),
                left: eye(-1.0, pupil + rng.gauss() * 0.02),
                right: eye(1.0, pupil - 0.05 + rng.gauss() * 0.02),
            });
        }

        // IMU at 100 Hz: gravity, a slow head sway, sensor noise.
        let imu = (0..(self.duration * 100.0) as usize)
            .map(|i| {
                let t = i as f64 / 100.0;
                let sway = (t * 0.7).sin() * 4.0;
                ImuSample {
                    timestamp: Some(t),
                    accelerometer: Some([rng.gauss() * 0.05, -9.81 + rng.gauss() * 0.05, rng.gauss() * 0.05]),
                    gyroscope: Some([rng.gauss() * 0.3, sway, rng.gauss() * 0.3]),
                    magnetometer: None,
                }
            })
            .collect();

        // The truth: fixations split by blinks, saccades between them.
        let mut truth = Truth { blinks: blinks.clone(), trials, ..Default::default() };
        let aspect = self.aspect();
        for leg in legs.iter().filter(|l| l.start < self.duration) {
            let end = leg.end.min(self.duration);
            if leg.from == leg.to {
                let mut s = leg.start;
                for &(bs, be) in blinks.iter().filter(|&&(bs, _)| bs >= leg.start && bs < end) {
                    truth.fixations.push(TrueFixation { start: s, end: bs, point: self.project(direction(leg.from.0, leg.from.1)) });
                    s = be;
                }
                truth.fixations.push(TrueFixation { start: s, end, point: self.project(direction(leg.from.0, leg.from.1)) });
            } else {
                let (a, b) = (self.project(direction(leg.from.0, leg.from.1)), self.project(direction(leg.to.0, leg.to.1)));
                truth.saccades.push(TrueSaccade {
                    start: leg.start,
                    end,
                    amplitude: angle(direction(leg.from.0, leg.from.1), direction(leg.to.0, leg.to.1)),
                    direction: ((-(b[1] - a[1])).atan2((b[0] - a[0]) * aspect).to_degrees() + 360.0) % 360.0,
                });
            }
        }
        Synthetic { scenario: self.clone(), gaze, imu, events, sync, truth }
    }
}

fn closed() -> EyeData {
    EyeData { blink: Some(true), ..Default::default() }
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    e.write_all(bytes).expect("writing to memory");
    e.finish().expect("writing to memory")
}

impl Synthetic {
    fn truth_json(&self, dir: &Path) -> Result<()> {
        let doc = json!({ "scenario": self.scenario, "truth": self.truth });
        std::fs::write(dir.join("truth.json"), serde_json::to_vec_pretty(&doc)?).context("writing truth.json")
    }

    /// A Glasses 3 recording folder: `recording.g3`, `gazedata.gz`,
    /// `imudata.gz`, `eventdata.gz` and `truth.json`. No scene video.
    pub fn write_glasses3(&self, dir: impl AsRef<Path>) -> Result<PathBuf> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let mut lines = String::new();
        for g in &self.gaze {
            let eye = |e: &EyeData| json!({ "gazeorigin": e.gaze_origin, "gazedirection": e.gaze_direction, "pupildiameter": e.pupil_diameter });
            let data =
                if g.is_valid() { json!({ "gaze2d": g.gaze2d, "gaze3d": g.gaze3d, "eyeleft": eye(&g.left), "eyeright": eye(&g.right) }) } else { json!({}) };
            lines.push_str(&json!({ "type": "gaze", "timestamp": g.timestamp, "data": data }).to_string());
            lines.push('\n');
        }
        std::fs::write(dir.join("gazedata.gz"), gzip(lines.as_bytes()))?;
        let mut lines = String::new();
        for s in &self.imu {
            lines.push_str(
                &json!({ "type": "imu", "timestamp": s.timestamp, "data": { "accelerometer": s.accelerometer, "gyroscope": s.gyroscope } }).to_string(),
            );
            lines.push('\n');
        }
        std::fs::write(dir.join("imudata.gz"), gzip(lines.as_bytes()))?;
        let mut lines = String::new();
        let mut rows: Vec<(f64, String)> = self
            .events
            .iter()
            .map(|e| {
                (e.timestamp.unwrap_or(0.0), json!({ "type": "event", "timestamp": e.timestamp, "data": { "tag": e.tag, "object": e.object } }).to_string())
            })
            .collect();
        rows.extend(self.sync.iter().map(|s| {
            (
                s.timestamp.unwrap_or(0.0),
                json!({ "type": "syncport", "timestamp": s.timestamp, "data": { "direction": s.direction, "value": s.value } }).to_string(),
            )
        }));
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, l) in rows {
            lines.push_str(&l);
            lines.push('\n');
        }
        std::fs::write(dir.join("eventdata.gz"), gzip(lines.as_bytes()))?;
        let valid = self.gaze.iter().filter(|g| g.is_valid()).count();
        let index = json!({
            "uuid": format!("synthetic-{}", self.scenario.seed),
            "name": "synthetic",
            "created": "2026-01-01T12:00:00.000Z",
            "duration": self.scenario.duration,
            "gaze": { "file": "gazedata.gz", "samples": self.gaze.len(), "valid-samples": valid },
            "imu": { "file": "imudata.gz" },
            "events": { "file": "eventdata.gz" },
        });
        std::fs::write(dir.join("recording.g3"), index.to_string())?;
        self.truth_json(dir)?;
        Ok(dir.to_path_buf())
    }

    /// A Glasses 2 card under `root`: `projects/p1/recordings/r1/` with one
    /// segment (`et.tslv.gz`, `mems.tslv.gz`); returns the recording folder.
    /// `truth.json` goes in the recording folder.
    pub fn write_glasses2(&self, root: impl AsRef<Path>) -> Result<PathBuf> {
        let rec = root.as_ref().join("projects/p1/recordings/r1");
        let seg = rec.join("segments/1");
        std::fs::create_dir_all(&seg).with_context(|| format!("creating {}", seg.display()))?;
        const BASE: i64 = 5_000_000_000;
        let us = |t: f64| BASE + (t * 1e6).round() as i64;
        let mut et = Vec::new();
        tslv(&mut et, 21332, 0, b"TSLV1");
        tslv(&mut et, 2, 0, b"et");
        tslv(&mut et, 3, 0, &(self.scenario.rate as i32).to_le_bytes());
        // Events and sync changes as frames of their own, in time order.
        let mut marks: Vec<(f64, Vec<u8>, i16)> = self
            .events
            .iter()
            .map(|e| {
                let mut p = 0i64.to_le_bytes().to_vec();
                p.extend_from_slice(e.object.get("type").and_then(|v| v.as_str()).unwrap_or("").as_bytes());
                p.push(0);
                p.extend_from_slice(e.tag.as_bytes());
                p.push(0);
                (e.timestamp.unwrap_or(0.0), p, 250)
            })
            .collect();
        marks.extend(self.sync.iter().map(|s| (s.timestamp.unwrap_or(0.0), vec![s.value as u8, u8::from(s.direction == "out")], 251)));
        marks.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut mi = 0;
        let mut frame = 0i64;
        for (i, g) in self.gaze.iter().enumerate() {
            let t = g.timestamp.unwrap_or(0.0);
            while mi < marks.len() && marks[mi].0 <= t {
                tslv(&mut et, 10, 0, &[&frame.to_le_bytes()[..], &1i32.to_le_bytes()].concat());
                tslv(&mut et, 50, 0, &us(marks[mi].0).to_le_bytes());
                tslv(&mut et, marks[mi].2, 0, &marks[mi].1);
                frame += 1;
                mi += 1;
            }
            tslv(&mut et, 10, 0, &[&frame.to_le_bytes()[..], &1i32.to_le_bytes()].concat());
            tslv(&mut et, 50, 0, &us(t).to_le_bytes());
            if i == 0 {
                // The video starts with the first sample.
                tslv(&mut et, 54, 0, &[&[0u8, 0, 0, 0][..], &(us(t) - BASE).to_le_bytes()].concat());
            }
            tslv(&mut et, 57, 0, &(i as i64).to_le_bytes());
            let status = if g.is_valid() { 0 } else { 1 };
            tslv(&mut et, 112, status, &f32s(&g.gaze2d.unwrap_or([0.0; 2])));
            tslv(&mut et, 110, status, &f32s(&g.gaze3d.unwrap_or([0.0; 3])));
            for (eye, e) in [(0u8, &g.left), (1u8, &g.right)] {
                tslv(&mut et, 103, status, &eye_payload(eye, &e.gaze_origin.unwrap_or([0.0; 3])));
                tslv(&mut et, 104, status, &eye_payload(eye, &e.gaze_direction.unwrap_or([0.0; 3])));
                tslv(&mut et, 105, status, &eye_payload(eye, &[e.pupil_diameter.unwrap_or(0.0)]));
            }
            frame += 1;
        }
        tslv(&mut et, 5, 0, b"stopped");
        let mut mems = Vec::new();
        tslv(&mut mems, 21332, 0, b"TSLV1");
        for s in &self.imu {
            tslv(&mut mems, 50, 0, &us(s.timestamp.unwrap_or(0.0)).to_le_bytes());
            tslv(&mut mems, 200, 0, &f32s(&s.gyroscope.unwrap_or([0.0; 3])));
            tslv(&mut mems, 201, 0, &f32s(&s.accelerometer.unwrap_or([0.0; 3])));
        }
        tslv(&mut mems, 5, 0, b"");
        std::fs::write(seg.join("et.tslv.gz"), gzip(&et))?;
        std::fs::write(seg.join("mems.tslv.gz"), gzip(&mems))?;
        std::fs::write(seg.join("segment.json"), json!({ "seg_id": 1 }).to_string())?;
        std::fs::write(
            rec.join("recording.json"),
            json!({ "rec_id": "r1", "rec_info": { "Name": "synthetic" }, "rec_created": "2026-01-01T12:00:00Z", "rec_length": self.scenario.duration })
                .to_string(),
        )?;
        std::fs::write(root.as_ref().join("projects/p1/project.json"), json!({ "pr_id": "p1" }).to_string())?;
        self.truth_json(&rec)?;
        Ok(rec)
    }

    /// A Glasses X recording folder: `recording.json`, `gaze2d.pb.gz`,
    /// `gaze3d.pb.gz` (with the eyes' blink flags), `accelerometergyro.pb.gz`
    /// and `truth.json`. Glasses X recordings carry no events.
    pub fn write_glassesx(&self, dir: impl AsRef<Path>) -> Result<PathBuf> {
        use crate::formats::protobuf::write as pb;
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        const START: i64 = 1_767_268_800_000_000;
        let us = |t: f64| START + (t * 1e6).round() as i64;
        let point = |xs: &[f64]| {
            let mut m = Vec::new();
            for (i, x) in xs.iter().enumerate() {
                pb::float(&mut m, i as u32 + 1, *x as f32);
            }
            m
        };
        let delimited = |ms: &[Vec<u8>]| {
            let mut out = Vec::new();
            for m in ms {
                pb::varint(&mut out, m.len() as u64);
                out.extend_from_slice(m);
            }
            out
        };
        let (mut g2d, mut g3d) = (Vec::new(), Vec::new());
        for g in &self.gaze {
            let ts = us(g.timestamp.unwrap_or(0.0));
            let mut m = Vec::new();
            pb::int(&mut m, 1, ts);
            if let Some(p) = g.gaze2d {
                pb::message(&mut m, 2, &point(&p));
            }
            g2d.push(m);
            let eye = |e: &EyeData| {
                let mut m = Vec::new();
                if let Some(o) = e.gaze_origin {
                    pb::boolean(&mut m, 1, true);
                    pb::message(&mut m, 2, &point(&o));
                }
                if let Some(d) = e.gaze_direction {
                    pb::boolean(&mut m, 3, true);
                    pb::message(&mut m, 4, &point(&d));
                }
                if let Some(p) = e.pupil_diameter {
                    pb::boolean(&mut m, 5, true);
                    pb::float(&mut m, 6, p as f32);
                }
                if let Some(b) = e.blink {
                    pb::boolean(&mut m, 9, true);
                    pb::boolean(&mut m, 10, b);
                }
                m
            };
            let mut m = Vec::new();
            pb::int(&mut m, 1, ts);
            pb::message(&mut m, 2, &eye(&g.left));
            pb::message(&mut m, 3, &eye(&g.right));
            if let Some(c) = g.gaze3d {
                pb::boolean(&mut m, 10, true);
                pb::message(&mut m, 11, &point(&c));
            }
            g3d.push(m);
        }
        let ag: Vec<Vec<u8>> = self
            .imu
            .iter()
            .map(|s| {
                let mut m = Vec::new();
                pb::int(&mut m, 1, us(s.timestamp.unwrap_or(0.0)));
                pb::message(&mut m, 2, &point(&s.accelerometer.unwrap_or([0.0; 3])));
                pb::message(&mut m, 3, &point(&s.gyroscope.unwrap_or([0.0; 3]).map(f64::to_radians)));
                m
            })
            .collect();
        std::fs::write(dir.join("gaze2d.pb.gz"), gzip(&delimited(&g2d)))?;
        std::fs::write(dir.join("gaze3d.pb.gz"), gzip(&delimited(&g3d)))?;
        std::fs::write(dir.join("accelerometergyro.pb.gz"), gzip(&delimited(&ag)))?;
        std::fs::write(
            dir.join("recording.json"),
            json!({
                "uuid": format!("synthetic-{}", self.scenario.seed), "version": "5.0", "name": "synthetic",
                "created": "2026-01-01T12:00:00Z", "duration": self.scenario.duration, "videoStartTime": START,
                "glasses": { "serialNumber": "SYNTH-0001", "productModel": "Glasses X" },
            })
            .to_string(),
        )?;
        self.truth_json(dir)?;
        Ok(dir.to_path_buf())
    }
}

/// Read a `truth.json` written with a synthetic recording.
pub fn read_truth(dir: impl AsRef<Path>) -> Result<(Scenario, Truth)> {
    let path = dir.as_ref().join("truth.json");
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?)?;
    Ok((serde_json::from_value(doc["scenario"].clone())?, serde_json::from_value(doc["truth"].clone())?))
}

/// One TSLV record: header, payload, padding to 4 bytes.
fn tslv(out: &mut Vec<u8>, kind: i16, status: i16, payload: &[u8]) {
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&status.to_le_bytes());
    out.extend_from_slice(&(payload.len() as i32).to_le_bytes());
    out.extend_from_slice(payload);
    out.resize(out.len() + (4 - payload.len() % 4) % 4, 0);
}

fn f32s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|f| (*f as f32).to_le_bytes()).collect()
}

fn eye_payload(eye: u8, v: &[f64]) -> Vec<u8> {
    let mut p = vec![eye, 0, 0, 0];
    p.extend(f32s(v));
    p
}

/// How an analysis compares with the truth.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Report {
    /// Samples labelled what they were (fixation, saccade, blink — or eyes
    /// not found for a blink, when blinks were not detected).
    pub accuracy: f64,
    /// Cohen's κ over those labels: agreement beyond chance.
    pub kappa: f64,
    pub fixations_true: usize,
    pub fixations_found: usize,
    /// True fixations covered more than half by one fixation found.
    pub fixations_matched: usize,
    /// Mean absolute error of matched fixations' starts and ends, seconds.
    pub onset_error: f64,
    pub offset_error: f64,
    /// Mean distance of matched fixations' points from the true ones,
    /// normalised video units.
    pub point_error: f64,
    pub saccades_true: usize,
    /// True saccades with a saccade found between two fixations over them.
    pub saccades_matched: usize,
    /// Mean absolute errors of the matched, degrees.
    pub amplitude_error: f64,
    pub direction_error: f64,
    pub blinks_true: usize,
    pub blinks_found: usize,
    /// True blinks overlapped by a blink found, and blinks found that
    /// overlap a true one.
    pub blink_recall: f64,
    pub blink_precision: f64,
}

/// Score `movements` (and the `blinks` and `saccades` found in them)
/// against `truth`.
pub fn compare(truth: &Truth, movements: &[EyeMovement], blinks: &[Blink], saccades: &[Saccade]) -> Report {
    let mut r = Report::default();
    // Sample by sample, every 10 ms.
    let end = movements.last().map_or(0.0, |m| m.end);
    let classes = [MovementKind::Fixation, MovementKind::Saccade, MovementKind::Blink, MovementKind::Unclassified];
    let class = |k: MovementKind| match k {
        MovementKind::EyesNotFound | MovementKind::Blink => 2,
        MovementKind::Fixation => 0,
        MovementKind::Saccade => 1,
        MovementKind::Unclassified => 3,
    };
    let mut confusion = [[0usize; 4]; 4];
    let mut mi = 0;
    let mut t = 0.005;
    while t < end {
        while mi + 1 < movements.len() && movements[mi].end <= t {
            mi += 1;
        }
        if let Some(want) = truth.kind_at(t) {
            let got = movements.get(mi).filter(|m| t >= m.start && t < m.end).map_or(MovementKind::Unclassified, |m| m.kind);
            confusion[class(want)][class(got)] += 1;
        }
        t += 0.01;
    }
    let total: usize = confusion.iter().flatten().sum();
    if total > 0 {
        let agree: usize = (0..classes.len()).map(|i| confusion[i][i]).sum();
        r.accuracy = agree as f64 / total as f64;
        let chance: f64 = (0..classes.len())
            .map(|i| {
                let row: usize = confusion[i].iter().sum();
                let col: usize = confusion.iter().map(|c| c[i]).sum();
                row as f64 * col as f64
            })
            .sum::<f64>()
            / (total as f64 * total as f64);
        r.kappa = if chance < 1.0 { (r.accuracy - chance) / (1.0 - chance) } else { 1.0 };
    }

    // Fixations.
    let found: Vec<&EyeMovement> = movements.iter().filter(|m| m.is_fixation()).collect();
    r.fixations_true = truth.fixations.len();
    r.fixations_found = found.len();
    let overlap = |a: (f64, f64), b: (f64, f64)| (a.1.min(b.1) - a.0.max(b.0)).max(0.0);
    let (mut on, mut off, mut pt) = (0.0, 0.0, 0.0);
    for f in &truth.fixations {
        let best = found.iter().max_by(|a, b| overlap((f.start, f.end), (a.start, a.end)).total_cmp(&overlap((f.start, f.end), (b.start, b.end))));
        if let Some(m) = best.filter(|m| overlap((f.start, f.end), (m.start, m.end)) > 0.5 * (f.end - f.start)) {
            r.fixations_matched += 1;
            on += (m.start - f.start).abs();
            off += (m.end - f.end).abs();
            if let Some(p) = m.point {
                pt += (p[0] - f.point[0]).hypot(p[1] - f.point[1]);
            }
        }
    }
    if r.fixations_matched > 0 {
        let n = r.fixations_matched as f64;
        (r.onset_error, r.offset_error, r.point_error) = (on / n, off / n, pt / n);
    }

    // Saccades.
    r.saccades_true = truth.saccades.len();
    let (mut amp, mut dir) = (0.0, 0.0);
    for s in &truth.saccades {
        let mid = (s.start + s.end) / 2.0;
        if let Some(d) = saccades.iter().find(|d| d.start <= mid + 0.02 && d.end >= mid - 0.02) {
            r.saccades_matched += 1;
            amp += (d.amplitude - s.amplitude).abs();
            let e = (d.direction - s.direction).rem_euclid(360.0);
            dir += e.min(360.0 - e);
        }
    }
    if r.saccades_matched > 0 {
        let n = r.saccades_matched as f64;
        (r.amplitude_error, r.direction_error) = (amp / n, dir / n);
    }

    // Blinks.
    r.blinks_true = truth.blinks.len();
    r.blinks_found = blinks.len();
    let hit = |a: (f64, f64), b: (f64, f64)| overlap(a, b) > 0.0;
    if !truth.blinks.is_empty() {
        r.blink_recall = truth.blinks.iter().filter(|&&t| blinks.iter().any(|b| hit(t, (b.start, b.end)))).count() as f64 / truth.blinks.len() as f64;
    }
    if !blinks.is_empty() {
        r.blink_precision = blinks.iter().filter(|b| truth.blinks.iter().any(|&t| hit(t, (b.start, b.end)))).count() as f64 / blinks.len() as f64;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_is_consistent() {
        let s = Scenario { duration: 30.0, ..Scenario::default() }.generate();
        assert_eq!(s.gaze.len(), 1500);
        let t = &s.truth;
        assert!(t.fixations.len() > 30 && t.saccades.len() > 30, "{} fixations", t.fixations.len());
        assert!(t.blinks.len() >= 6, "{} blinks", t.blinks.len());
        assert_eq!(t.trials.len(), 3);
        // Blinks are lost samples, and nothing else is.
        for g in &s.gaze {
            let tt = g.timestamp.unwrap();
            assert_eq!(g.is_valid(), t.kind_at(tt) != Some(MovementKind::Blink), "{tt}");
        }
        // Amplitudes follow the field and the minimum.
        assert!(t.saccades.iter().all(|x| x.amplitude >= 3.0 - 1e-9 && x.amplitude < 50.0));
        // The same seed, the same recording.
        let again = Scenario { duration: 30.0, ..Scenario::default() }.generate();
        assert_eq!(again.gaze, s.gaze);
    }
}
