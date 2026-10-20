//! Gaze, IMU and events as a TSV table, in the column layout eye-tracking
//! analysis tools commonly exchange.
//!
//! One row per sample, in time order: eye tracker
//! rows (`Sensor` = `Eye Tracker`) with the eye movement each sample
//! belongs to, `Gyroscope`, `Accelerometer` and `Magnetometer` rows, and
//! event rows. Headers carry units as
//! `name [coordinate system unit]` — `Gaze point X [MCS px]`,
//! `Gyro X [°/s]`. Gaze points are in video pixels when the video size is
//! known, `[MCS norm]` otherwise.
//!
//! [`write_events_tsv`] is the other table: one row per eye movement, with
//! its pupil, saccade amplitude and direction, and the AOIs it hits.

use std::io::Write;

use super::aoi::Aoi;
use super::fixations::{EyeMovement, MovementKind};
use super::saccades::saccades;
use crate::types::{GazeSample, ImuSample, UserEvent};

/// What goes into an export besides the data.
#[derive(Debug, Clone, Default)]
pub struct ExportInfo {
    pub recording_name: String,
    pub participant_name: String,
    /// The scene video's size, for pixel coordinates.
    pub video_size: Option<(u32, u32)>,
    /// The fixation filter's name, for the `Recording Fixation filter name`
    /// column; the eye-movement columns are left out when there are no
    /// movements.
    pub filter_name: Option<String>,
}

const MOVEMENT_COLUMNS: [&str; 3] = ["Eye movement type", "Eye movement event duration [ms]", "Eye movement type index"];

/// Write the table. `movements` may be empty (no filter run).
pub fn write_tsv(
    out: &mut impl Write,
    info: &ExportInfo,
    gaze: &[GazeSample],
    imu: &[ImuSample],
    events: &[UserEvent],
    movements: &[EyeMovement],
) -> std::io::Result<()> {
    let px = if info.video_size.is_some() { "MCS px" } else { "MCS norm" };
    let (vw, vh) = info.video_size.map_or((1.0, 1.0), |(w, h)| (f64::from(w), f64::from(h)));
    let with_movements = !movements.is_empty();

    let mut header: Vec<String> = vec!["Recording timestamp [μs]".into(), "Recording name".into(), "Participant name".into()];
    if with_movements {
        header.push("Recording Fixation filter name".into());
    }
    header.push("Sensor".into());
    header.extend([format!("Gaze point X [{px}]"), format!("Gaze point Y [{px}]")]);
    header.extend(["X", "Y", "Z"].map(|c| format!("Gaze point 3D {c} [HUCS mm]")));
    for eye in ["left", "right"] {
        header.extend(["X", "Y", "Z"].map(|c| format!("Gaze direction {eye} {c} [HUCS norm]")));
    }
    for eye in ["left", "right"] {
        header.extend(["X", "Y", "Z"].map(|c| format!("Pupil position {eye} {c} [HUCS mm]")));
    }
    header.extend(["Pupil diameter left [mm]", "Pupil diameter right [mm]", "Validity left", "Validity right"].map(String::from));
    if with_movements {
        header.extend(MOVEMENT_COLUMNS.map(String::from));
        header.extend([format!("Fixation point X [{px}]"), format!("Fixation point Y [{px}]")]);
    }
    header.extend(["X", "Y", "Z"].map(|c| format!("Gyro {c} [°/s]")));
    header.extend(["X", "Y", "Z"].map(|c| format!("Accelerometer {c} [m/s²]")));
    header.extend(["X", "Y", "Z"].map(|c| format!("Magnetometer {c} [μT]")));
    header.extend(["Event", "Event value"].map(String::from));
    writeln!(out, "{}", header.join("\t"))?;
    let width = header.len();

    // Each movement's index among movements of its kind, from 1.
    let mut counts = std::collections::HashMap::new();
    let indexed: Vec<(usize, &EyeMovement)> = movements
        .iter()
        .map(|m| {
            let n = counts.entry(m.kind).or_insert(0);
            *n += 1;
            (*n, m)
        })
        .collect();

    enum Row<'a> {
        Gaze(&'a GazeSample),
        Gyro([f64; 3]),
        Accel([f64; 3]),
        Mag([f64; 3]),
        Event(&'a UserEvent),
    }
    let mut rows: Vec<(f64, Row)> = Vec::new();
    rows.extend(gaze.iter().filter_map(|g| Some((g.timestamp?, Row::Gaze(g)))));
    for s in imu {
        let Some(t) = s.timestamp else { continue };
        if let Some(v) = s.gyroscope {
            rows.push((t, Row::Gyro(v)));
        }
        if let Some(v) = s.accelerometer {
            rows.push((t, Row::Accel(v)));
        }
        if let Some(v) = s.magnetometer {
            rows.push((t, Row::Mag(v)));
        }
    }
    rows.extend(events.iter().filter_map(|e| Some((e.timestamp?, Row::Event(e)))));
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));

    let num = |v: f64| {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    };
    let opt = |v: Option<f64>| v.map(num).unwrap_or_default();
    let mut m_at = 0usize;
    for (t, row) in rows {
        let mut cells: Vec<String> = vec![format!("{}", (t * 1e6).round() as i64), info.recording_name.clone(), info.participant_name.clone()];
        if with_movements {
            cells.push(info.filter_name.clone().unwrap_or_default());
        }
        let blanks = |cells: &mut Vec<String>, upto: usize| cells.resize(upto, String::new());
        match row {
            Row::Gaze(g) => {
                cells.push("Eye Tracker".into());
                cells.extend([opt(g.gaze2d.map(|p| p[0] * vw)), opt(g.gaze2d.map(|p| p[1] * vh))]);
                cells.extend((0..3).map(|c| opt(g.gaze3d.map(|p| p[c]))));
                for e in [&g.left, &g.right] {
                    cells.extend((0..3).map(|c| opt(e.gaze_direction.map(|p| p[c]))));
                }
                for e in [&g.left, &g.right] {
                    cells.extend((0..3).map(|c| opt(e.gaze_origin.map(|p| p[c]))));
                }
                cells.extend([opt(g.left.pupil_diameter), opt(g.right.pupil_diameter)]);
                for e in [&g.left, &g.right] {
                    cells.push(if e.is_tracked() { "Valid" } else { "Invalid" }.into());
                }
                if with_movements {
                    while m_at + 1 < indexed.len() && indexed[m_at].1.end <= t {
                        m_at += 1;
                    }
                    match indexed.get(m_at).filter(|(_, m)| t >= m.start && t < m.end) {
                        Some((i, m)) => {
                            cells.extend([m.kind.name().to_owned(), format!("{}", (m.duration() * 1000.0).round() as i64), i.to_string()]);
                            let fixation = m.kind == MovementKind::Fixation;
                            cells.extend([opt(m.point.filter(|_| fixation).map(|p| p[0] * vw)), opt(m.point.filter(|_| fixation).map(|p| p[1] * vh))]);
                        }
                        None => cells.extend(std::iter::repeat_n(String::new(), 5)),
                    }
                }
                blanks(&mut cells, width);
            }
            Row::Gyro(v) | Row::Accel(v) | Row::Mag(v) => {
                let (sensor, first) = match row {
                    Row::Gyro(..) => ("Gyroscope", "Gyro X [°/s]"),
                    Row::Accel(..) => ("Accelerometer", "Accelerometer X [m/s²]"),
                    _ => ("Magnetometer", "Magnetometer X [μT]"),
                };
                cells.push(sensor.into());
                let at = header.iter().position(|h| h == first).unwrap();
                blanks(&mut cells, at);
                cells.extend(v.iter().map(|&x| num(x)));
                blanks(&mut cells, width);
            }
            Row::Event(e) => {
                cells.push(String::new());
                blanks(&mut cells, width - 2);
                let value = match &e.object {
                    serde_json::Value::Null => String::new(),
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                cells.extend([e.tag.replace(['\t', '\n'], " "), value.replace(['\t', '\n'], " ")]);
            }
        }
        writeln!(out, "{}", cells.join("\t"))?;
    }
    Ok(())
}

/// One row per eye movement: its type and index among its type, start and
/// duration (ms), point, pupil diameter, velocities; for a saccade between
/// two fixations its amplitude, direction and the AOIs it leaves and
/// enters; then, per AOI, whether a fixation is in it.
pub fn write_events_tsv(out: &mut impl Write, info: &ExportInfo, movements: &[EyeMovement], aois: &[Aoi]) -> std::io::Result<()> {
    let px = if info.video_size.is_some() { "MCS px" } else { "MCS norm" };
    let (vw, vh) = info.video_size.map_or((1.0, 1.0), |(w, h)| (f64::from(w), f64::from(h)));
    let aspect = info.video_size.map_or(16.0 / 9.0, |(w, h)| f64::from(w) / f64::from(h));
    let mut header: Vec<String> =
        ["Recording name", "Participant name", "Eye movement type", "Eye movement type index", "Start [ms]", "Duration [ms]"].map(String::from).to_vec();
    header.extend([format!("Point X [{px}]"), format!("Point Y [{px}]")]);
    header.extend(
        [
            "Average pupil diameter [mm]",
            "Average velocity [°/s]",
            "Peak velocity [°/s]",
            "Saccade amplitude [°]",
            "Saccade direction [°]",
            "Saccade start AOI",
            "Saccade end AOI",
        ]
        .map(String::from),
    );
    header.extend(aois.iter().map(|a| format!("AOI hit [{}]", a.name)));
    writeln!(out, "{}", header.join("\t"))?;

    let details: std::collections::HashMap<usize, super::saccades::Saccade> = saccades(movements, aspect).into_iter().map(|s| (s.index, s)).collect();
    let num = |v: f64, places: usize| {
        let s = format!("{v:.places$}");
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s
        }
    };
    let opt = |v: Option<f64>, places: usize| v.map(|v| num(v, places)).unwrap_or_default();
    let aoi_at = |p: [f64; 2], t: f64| -> String {
        aois.iter().filter(|a| a.active.is_none_or(|(s, e)| t >= s && t < e) && a.shape.contains(p)).map(|a| a.name.as_str()).collect::<Vec<_>>().join(",")
    };
    let mut counts = std::collections::HashMap::new();
    for (i, m) in movements.iter().enumerate() {
        let n = counts.entry(m.kind).or_insert(0usize);
        *n += 1;
        let fixation = m.is_fixation();
        let mut cells = vec![info.recording_name.clone(), info.participant_name.clone(), m.kind.name().to_owned(), n.to_string()];
        cells.extend([num(m.start * 1000.0, 1), num(m.duration() * 1000.0, 1)]);
        let point = m.point.filter(|_| fixation);
        cells.extend([opt(point.map(|p| p[0] * vw), 2), opt(point.map(|p| p[1] * vh), 2)]);
        cells.push(opt(m.pupil_diameter, 3));
        let moving = matches!(m.kind, MovementKind::Fixation | MovementKind::Saccade);
        cells.extend([opt(moving.then_some(m.mean_velocity), 2), opt(moving.then_some(m.peak_velocity), 2)]);
        match details.get(&i) {
            Some(s) => cells.extend([num(s.amplitude, 2), num(s.direction, 2), aoi_at(s.from, s.start), aoi_at(s.to, s.end)]),
            None => cells.extend(std::iter::repeat_n(String::new(), 4)),
        }
        for a in aois {
            let hit = fixation && a.active.is_none_or(|(s, e)| m.start >= s && m.start < e) && m.point.is_some_and(|p| a.shape.contains(p));
            cells.push(if fixation { u8::from(hit).to_string() } else { String::new() });
        }
        writeln!(out, "{}", cells.join("\t"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::IvtFilter;
    use super::*;
    use crate::types::EyeData;

    #[test]
    fn rows_and_columns_line_up() {
        let gaze: Vec<GazeSample> = (0..30)
            .map(|i| GazeSample {
                timestamp: Some(f64::from(i) * 0.02),
                gaze2d: Some([0.5, 0.25]),
                gaze3d: Some([0.0, 0.0, 1000.0]),
                left: EyeData { pupil_diameter: Some(3.5), gaze_direction: Some([0.0, 0.0, 1.0]), ..Default::default() },
                right: EyeData::default(),
            })
            .collect();
        let imu = vec![ImuSample { timestamp: Some(0.1), gyroscope: Some([1.0, 2.0, 3.0]), accelerometer: Some([0.0, -9.81, 0.0]), magnetometer: None }];
        let events = vec![UserEvent { timestamp: Some(0.3), tag: "door".into(), object: serde_json::json!("open") }];
        let moves = IvtFilter::default().classify(&gaze);
        let info = ExportInfo {
            recording_name: "r".into(),
            participant_name: "P07".into(),
            video_size: Some((1920, 1080)),
            filter_name: Some(IvtFilter::default().name()),
        };
        let mut buf = Vec::new();
        write_tsv(&mut buf, &info, &gaze, &imu, &events, &moves).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<Vec<&str>> = text.lines().map(|l| l.split('\t').collect()).collect();
        let header = &lines[0];
        assert!(lines.iter().all(|l| l.len() == header.len()), "every row has every column");
        assert_eq!(lines.len(), 1 + 30 + 2 + 1);
        let col = |name: &str| header.iter().position(|h| *h == name).unwrap_or_else(|| panic!("no {name}"));
        let first = &lines[1];
        assert_eq!(first[col("Sensor")], "Eye Tracker");
        assert_eq!((first[col("Gaze point X [MCS px]")], first[col("Gaze point Y [MCS px]")]), ("960", "270"));
        assert_eq!(first[col("Pupil diameter left [mm]")], "3.5");
        assert_eq!((first[col("Validity left")], first[col("Validity right")]), ("Valid", "Invalid"));
        assert_eq!(first[col("Eye movement type")], "Fixation");
        assert_eq!(first[col("Eye movement type index")], "1");
        assert_eq!(first[col("Recording Fixation filter name")], "Tobii I-VT (Fixation)");
        let gyro = lines.iter().find(|l| l[col("Sensor")] == "Gyroscope").unwrap();
        assert_eq!(gyro[col("Gyro Y [°/s]")], "2");
        assert_eq!(gyro[col("Recording timestamp [μs]")], "100000");
        let ev = lines.iter().find(|l| l[col("Event")] == "door").unwrap();
        assert_eq!(ev[col("Event value")], "open");
    }

    #[test]
    fn one_row_per_movement() {
        let at = |t: f64, deg: f64| GazeSample {
            timestamp: Some(t),
            gaze2d: Some([0.5 + deg / 100.0, 0.5]),
            gaze3d: Some([deg.to_radians().sin() * 1000.0, 0.0, deg.to_radians().cos() * 1000.0]),
            left: EyeData { pupil_diameter: Some(3.0), ..Default::default() },
            ..Default::default()
        };
        let mut gaze: Vec<GazeSample> = (0..25).map(|i| at(f64::from(i) * 0.02, 0.0)).collect();
        gaze.push(at(0.5, 5.0));
        gaze.extend((0..25).map(|i| at(0.52 + f64::from(i) * 0.02, 10.0)));
        let moves = IvtFilter::default().classify(&gaze);
        let aois = [Aoi::rect("right", [0.55, 0.0, 1.0, 1.0])];
        let info = ExportInfo { video_size: Some((1000, 1000)), ..Default::default() };
        let mut buf = Vec::new();
        write_events_tsv(&mut buf, &info, &moves, &aois).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let rows: Vec<Vec<&str>> = text.lines().map(|l| l.split('\t').collect()).collect();
        let col = |name: &str| rows[0].iter().position(|h| *h == name).unwrap();
        assert_eq!(rows.len(), 1 + moves.len());
        let sacc = rows.iter().find(|r| r[col("Eye movement type")] == "Saccade").unwrap();
        assert_eq!(sacc[col("Saccade amplitude [°]")], "10");
        assert_eq!(sacc[col("Saccade direction [°]")], "0");
        assert_eq!((sacc[col("Saccade start AOI")], sacc[col("Saccade end AOI")]), ("", "right"));
        let fix: Vec<&Vec<&str>> = rows.iter().filter(|r| r[col("Eye movement type")] == "Fixation").collect();
        assert_eq!((fix[0][col("AOI hit [right]")], fix[1][col("AOI hit [right]")]), ("0", "1"));
        assert_eq!(fix[0][col("Average pupil diameter [mm]")], "3");
    }
}
