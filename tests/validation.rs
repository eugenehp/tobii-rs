//! Analysis against synthetic recordings whose answer is known
//! (`tobii::synth`): written in each model's format, read back, and
//! scored.

use std::path::PathBuf;

use tobii::analysis::{add_blinks, blinks, interval_metrics, markers, saccades, FixationFilter, I2mcFilter, IvtFilter, Toi};
use tobii::formats::Recording;
use tobii::synth::{compare, read_truth, Report, Scenario, Synthetic};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tobii-validation-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn score(synth: &Synthetic, dir: PathBuf, filter: &FixationFilter) -> Report {
    let rec = Recording::open(&dir).unwrap();
    let gaze = rec.parts[0].gaze().unwrap();
    assert_eq!(gaze.len(), synth.gaze.len(), "every sample read back");
    let found = blinks(&gaze);
    let moves = add_blinks(&filter.classify(&gaze), &found);
    let r = compare(&synth.truth, &moves, &found, &saccades(&moves, 16.0 / 9.0));
    let _ = std::fs::remove_dir_all(&dir);
    r
}

#[test]
fn ivt_matches_the_truth_in_every_format() {
    let synth = Scenario::default().generate();
    let ivt = FixationFilter::from(IvtFilter::default());
    let reports = [
        score(&synth, synth.write_glasses3(scratch("g3")).unwrap(), &ivt),
        score(&synth, synth.write_glasses2(scratch("g2")).unwrap(), &ivt),
        score(&synth, synth.write_glassesx(scratch("gx")).unwrap(), &ivt),
    ];
    for r in &reports {
        assert!(r.kappa > 0.8 && r.accuracy > 0.94, "{r:#?}");
        assert!(r.fixations_matched * 100 >= r.fixations_true * 97, "{r:#?}");
        assert!((r.fixations_found as f64 - r.fixations_true as f64).abs() <= r.fixations_true as f64 * 0.05);
        assert!(r.onset_error < 0.02 && r.offset_error < 0.02, "edges within a sample: {r:#?}");
        assert!(r.saccades_matched * 100 >= r.saccades_true * 95 && r.amplitude_error < 0.3 && r.direction_error < 1.0, "{r:#?}");
        assert!(r.blink_recall > 0.95 && r.blink_precision > 0.95, "{r:#?}");
        assert!(r.point_error < 0.005);
    }
    // The formats carry the same data: the same answer from each (to
    // 32-bit float precision: Glasses 2 and X store floats).
    for r in &reports[1..] {
        assert_eq!(
            (r.fixations_found, r.fixations_matched, r.saccades_matched, r.blinks_found),
            (reports[0].fixations_found, reports[0].fixations_matched, reports[0].saccades_matched, reports[0].blinks_found)
        );
        assert!((r.kappa - reports[0].kappa).abs() < 1e-6 && (r.amplitude_error - reports[0].amplitude_error).abs() < 1e-4);
    }
}

#[test]
fn i2mc_holds_up_where_noise_breaks_ivt() {
    let synth = Scenario { noise: 0.6, duration: 40.0, seed: 7, ..Scenario::default() }.generate();
    let ivt = score(&synth, synth.write_glasses3(scratch("noisy-ivt")).unwrap(), &IvtFilter::default().into());
    let i2mc = score(&synth, synth.write_glasses3(scratch("noisy-i2mc")).unwrap(), &I2mcFilter::default().into());
    assert!(i2mc.kappa > 0.6 && i2mc.fixations_matched * 100 >= i2mc.fixations_true * 90, "{i2mc:#?}");
    assert!(i2mc.amplitude_error < 1.0, "{i2mc:#?}");
    assert!(ivt.kappa < i2mc.kappa - 0.3, "0.6° of noise is 40 °/s of velocity noise over 20 ms: I-VT {} vs I2MC {}", ivt.kappa, i2mc.kappa);
}

#[test]
fn hundred_hertz() {
    let synth = Scenario { rate: 100.0, duration: 30.0, seed: 3, ..Scenario::default() }.generate();
    for filter in [FixationFilter::from(IvtFilter::default()), I2mcFilter::default().into()] {
        let r = score(&synth, synth.write_glasses3(scratch(&format!("100hz-{}", filter.name()))).unwrap(), &filter);
        assert!(r.kappa > 0.7, "{} {r:#?}", filter.name());
        assert!(r.fixations_matched * 100 >= r.fixations_true * 95, "{} {r:#?}", filter.name());
    }
}

#[test]
fn trials_and_pupil_come_back_from_the_events() {
    let synth = Scenario { duration: 40.0, ..Scenario::default() }.generate();
    let dir = synth.write_glasses2(scratch("trials")).unwrap();
    let (scenario, truth) = read_truth(&dir).unwrap();
    assert_eq!(scenario.seed, synth.scenario.seed);
    assert_eq!(
        (truth.fixations.len(), truth.saccades.len(), truth.blinks.len()),
        (synth.truth.fixations.len(), synth.truth.saccades.len(), synth.truth.blinks.len())
    );
    assert!(truth.saccades.iter().zip(&synth.truth.saccades).all(|(a, b)| (a.amplitude - b.amplitude).abs() < 1e-9));

    let rec = Recording::open(&dir).unwrap();
    let part = &rec.parts[0];
    let (events, sync) = part.events().unwrap();
    assert_eq!(sync.len(), 8, "a TTL pulse in each trial");
    let marks = markers(&events, &sync);
    let trials = Toi::parse("trial:tag:trial-start..tag:trial-end").unwrap().intervals(&marks, 40.0);
    let spans: Vec<(f64, f64)> = trials.iter().map(|i| (i.start, i.end)).collect();
    for (got, want) in spans.iter().zip(&truth.trials) {
        assert!((got.0 - want.0).abs() < 1e-6 && (got.1 - want.1).abs() < 1e-6, "{got:?} vs {want:?}");
    }
    assert_eq!(spans.len(), truth.trials.len());
    let pulses = Toi::parse("ttl:sync-in:1..sync-in:0").unwrap().intervals(&marks, 40.0);
    assert!(pulses.iter().all(|p| (p.duration() - 0.5).abs() < 1e-3), "{pulses:#?}");

    // Every other trial the pupil is 0.5 mm wider.
    let gaze = part.gaze().unwrap();
    let moves = IvtFilter::default().classify(&gaze);
    let series = tobii::analysis::SignalFilter::default().pupil(&gaze);
    let m = interval_metrics(&trials, &moves, &[], 16.0 / 9.0, Some(&series));
    let pupil: Vec<f64> = m.iter().map(|t| t.fixation_pupil_diameter.unwrap()).collect();
    for k in [1, 3] {
        assert!((pupil[k] - pupil[k - 1] - 0.5).abs() < 0.05, "{pupil:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
