//! Command-line client for Tobii Pro Glasses 3.
//!
//! The four things a person wants from a tool like this, in order: what is on
//! the network, what is it, give me the data, and what has it recorded. They
//! are `scan`, `info`, `stream` and `recordings`.
//!
//! `stream` summarises once a second by default rather than printing every
//! sample — 50 gaze and 110 IMU samples a second as a line each is not
//! readable, and the useful questions at that rate are "is it arriving, how
//! fast, and is it tracking", which is what the summary answers. `--raw`
//! prints every event as a line of JSON instead, for piping into something
//! that parses it.

use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use tobii::control::{ExposureMode, RecordingMode};
use tobii::files::{DataRecord, LocalRecording, Meta, RecordingIndex};
use tobii::g3_client::{G3Client, G3ClientConfig, G3Device, G3Handle};
use tobii::mp4::{Mp4Info, TrackKind};
use tobii::types::{DeviceInfo, G3Event, GazeSample, ImuSample};
use tokio::sync::mpsc::Receiver;

// ── Arguments ─────────────────────────────────────────────────────────────────

/// What the user asked for.
struct Args {
    command: Command,
    /// The command's operand: a recording for `recording` / `download` /
    /// `delete`, a path for `parse`.
    target: Option<String>,
    host: Option<String>,
    device: Option<String>,
    timeout: u64,
    raw: bool,
    out: Option<String>,
    yes: bool,
    mode: Option<String>,
    audio: Option<String>,
    exposure: Option<String>,
    name: Option<String>,
    participant: Option<String>,
    duration: Option<f64>,
    /// Positional words after the target, e.g. a label.
    extra: Vec<String>,
    start: Option<f64>,
    end: Option<f64>,
    at: Option<f64>,
    color: Option<String>,
    key: Option<String>,
    add: Option<String>,
    remove: Option<String>,
    join: Option<String>,
    psk: Option<String>,
    access_point: bool,
    direct_cable: bool,
    reset: bool,
    sync: bool,
    upgrade: Option<String>,
    aois: Vec<String>,
    tois: Vec<String>,
    bin: Option<f64>,
    i2mc: bool,
    blinks: bool,
    model: Option<String>,
    seed: Option<u64>,
    noise: Option<f64>,
    threshold: Option<f64>,
    attention: bool,
    lsl: bool,
    reference: Option<String>,
    heatmap: Option<String>,
    segment: Option<usize>,
}

#[derive(PartialEq)]
enum Command {
    Scan,
    Info,
    Stream,
    Recordings,
    Recording,
    Download,
    Delete,
    Settings,
    Record,
    Parse,
    Export,
    Events,
    Mark,
    Templates,
    Network,
    Time,
    Selftest,
    Firmware,
    G2,
    Fixations,
    DataExport,
    AoiMetrics,
    Saccades,
    Blinks,
    Metrics,
    EventExport,
    Synth,
    Validate,
    Map,
}

const HELP: &str = "\
tobii — stream from, and control, Tobii Pro Glasses 3

USAGE
    tobii [COMMAND] [OPTIONS]

COMMANDS
    scan                 list the Glasses 3 units on the network, then exit
    info                 connect, report what the unit is and what it streams, then exit
    stream               connect and stream gaze and IMU (the default)

    settings             show the recording settings; change them with
                           --mode analysis|video  --audio on|off  --exposure scene|gaze|combined
    record               record to the SD card until Enter (or --duration), with
                           --name <NAME>  --participant <JSON>

    recordings           list the recordings on the SD card
    recording <REC>      everything about one: settings, files, video, data, metadata
    download <REC>       copy it to --out <DIR> (default: here), resuming if interrupted
    delete <REC>         delete it from the card (asks first; --yes to skip asking)

    export <REC|DIR>     the scene video with the gaze point drawn in, to --out <FILE>;
                         --start / --end for a clip. <DIR> is a downloaded recording.
    events <REC>         the user events on a recording; --add <LABEL> --at <TIME>
                         [--color C], or --delete <ID>
    mark <LABEL>         mark a user event now, on the recording in progress
    templates            event templates (kept on this computer); --add <LABEL>
                         [--color C] [--key K], or --remove <LABEL>

    network              Wi-Fi and Ethernet status, networks in range, configurations;
                         --join <SSID> [--psk P], --access-point, --direct-cable, --reset
    time                 the unit's clock; --sync sets it to this computer's
    selftest             run the unit's hardware self-test
    firmware             installed and latest firmware; --upgrade <FILE> installs one

    g2 scan              Tobii Pro Glasses 2: list units (UDP discovery)
    g2 status            battery, storage, recording state, configuration
    g2 stream            live gaze and IMU (--raw for JSON lines, --duration S)
    g2 record            new project + participant (--participant NAME), calibrate
                         (wearer looks at the card), record until Enter or --duration;
                         --name <NAME>
    g2 event <TAG>       log an event into the recording in progress

ANALYSIS (a recording folder of any model)
    fixations <DIR>      fixations and saccades (Tobii I-VT, standard defaults);
                         --attention for the Attention preset, --threshold <°/s>,
                         --i2mc for the I2MC filter (noisy data), --blinks to
                         add blinks; --raw for one JSON line per eye movement
    saccades <DIR>       each saccade between two fixations: amplitude, direction,
                         peak velocity
    blinks <DIR>         blinks — Glasses X's blink flags, or both eyes lost for
                         60–500 ms on other glasses
    data-export <DIR>    gaze, IMU, events and eye movements as a data-export
                         TSV, to --out <FILE>; --participant <NAME>
    aoi <DIR>            AOI metrics: --aoi name:x0,y0,x1,y1 (normalised video
                         coordinates; also name:circle:x,y,r, name:poly:x,y,…, and
                         @start-end in seconds), repeated for more areas: fixations,
                         visits, glances, pupil
    metrics <DIR>        interval metrics — fixations, saccades, blinks,
                         pupil, every --aoi — per time of interest: --toi
                         NAME:START..END (seconds, or markers: tag:T, type:T,
                         sync-in[:1], sync-out[:0], `|` for any of, @±s offsets,
                         `..+S` a fixed length), repeated; the whole recording
                         without one; --bin <S> cuts intervals into bins; --out TSV
    event-export <DIR>   one row per eye movement — pupil, saccade amplitude and
                         direction, AOI hits — as TSV, to --out <FILE>

VALIDATION (synthetic recordings with a known answer)
    synth <DIR>          write a synthetic recording and its truth.json: --model
                         g3|g2|gx (default g3), --duration S, --seed N, --noise °
    validate             generate, write in every format, read back, and score
                         I-VT and I2MC against the truth: sample agreement (κ),
                         fixations, saccade amplitude and direction, blinks;
                         --duration, --seed, --noise
    map <DIR>            gaze mapped onto a reference image (a poster, a shelf, a
                         screen): --reference <PNG|JPEG> | snapshot | <SECONDS>s (a
                         video frame); --aoi areas on the reference, --heatmap <PNG>,
                         --out <TSV> for the mapped gaze; --segment N (Glasses 2).
                         Needs --features mapping.

    parse and export also read Glasses 2 recordings (a card's
    projects/…/recordings/<rec> or one of its segments) and Glasses X ones.

    parse <PATH>         read a downloaded recording folder, or one file from it —
                         recording.g3, gazedata.gz / imudata.gz / eventdata.gz, an
                         .mp4, a meta entry. --raw prints every data line as JSON.

    <REC> is a UUID, a UUID prefix, a recording's name, or `latest`.

OPTIONS
    --host <ADDR>        connect to this address or host name, skipping the scan
                         (192.168.75.51, TG03B-080200005381.local, fe80::1%en0, …;
                         default: $TOBII_HOST, when set)
    --device <NAME>      the scanned unit whose serial contains this (default: the first)
    --timeout <SECS>     how long to scan for (default: 3)
    --raw                print every event as a line of JSON instead of a summary
    --lsl                also send gaze, IMU and events out as Lab Streaming Layer
                         streams, via rlsl (stream, g2 stream; build with --features lsl)
    -h, --help           this

WHILE STREAMING  (type and press enter)
    q                  quit                   p / r            pause / resume
    i                  unit info              rec / stop       start / stop recording
    cal                calibrate              ev <tag> [json]  send a sync event (eventdata)
    mark [label]       mark a user event on the recording in progress
    get <path>         read a property        set <path> <json>          set one
    call <path> [json array]                  call an action

EXAMPLES
    tobii scan
    tobii info                                    what is this unit?
    tobii --host 192.168.75.51                    no mDNS on this network
    tobii --raw > session.jsonl                   every sample, for a parser
    tobii settings --mode video --audio off       gaze burned in, no sound
    tobii record --name P07 --participant '{\"group\":\"A\"}'
    tobii download latest --out ~/data
    tobii parse ~/data/20261019T101500Z
    tobii parse gazedata.gz --raw | head
    tobii export latest --out gaze.mp4 --start 0:30 --end 1:00
    tobii network --join lab-wifi --psk secret
";

fn parse_args() -> Result<Args> {
    let mut args = Args {
        command: Command::Stream,
        target: None,
        host: None,
        device: None,
        timeout: 3,
        raw: false,
        out: None,
        yes: false,
        mode: None,
        audio: None,
        exposure: None,
        name: None,
        participant: None,
        duration: None,
        extra: vec![],
        start: None,
        end: None,
        at: None,
        color: None,
        key: None,
        add: None,
        remove: None,
        join: None,
        psk: None,
        access_point: false,
        direct_cable: false,
        reset: false,
        sync: false,
        upgrade: None,
        aois: vec![],
        tois: vec![],
        bin: None,
        i2mc: false,
        blinks: false,
        model: None,
        seed: None,
        noise: None,
        threshold: None,
        attention: false,
        lsl: false,
        reference: None,
        heatmap: None,
        segment: None,
    };

    let mut argv = std::env::args().skip(1).peekable();
    // A bare first word that is not a flag is the command.
    if let Some(first) = argv.peek() {
        let command = match first.as_str() {
            "scan" => Some(Command::Scan),
            "info" => Some(Command::Info),
            "stream" => Some(Command::Stream),
            "recordings" => Some(Command::Recordings),
            "recording" => Some(Command::Recording),
            "download" => Some(Command::Download),
            "delete" => Some(Command::Delete),
            "settings" => Some(Command::Settings),
            "record" => Some(Command::Record),
            "parse" => Some(Command::Parse),
            "export" => Some(Command::Export),
            "events" => Some(Command::Events),
            "mark" => Some(Command::Mark),
            "templates" => Some(Command::Templates),
            "network" => Some(Command::Network),
            "time" => Some(Command::Time),
            "selftest" => Some(Command::Selftest),
            "firmware" => Some(Command::Firmware),
            "g2" => Some(Command::G2),
            "fixations" => Some(Command::Fixations),
            "data-export" => Some(Command::DataExport),
            "aoi" => Some(Command::AoiMetrics),
            "saccades" => Some(Command::Saccades),
            "blinks" => Some(Command::Blinks),
            "metrics" => Some(Command::Metrics),
            "event-export" => Some(Command::EventExport),
            "synth" => Some(Command::Synth),
            "validate" => Some(Command::Validate),
            "map" => Some(Command::Map),
            _ => None,
        };
        if let Some(command) = command {
            args.command = command;
            argv.next();
        }
    }

    while let Some(arg) = argv.next() {
        let mut value = || argv.next().ok_or_else(|| anyhow!("{arg} needs a value — see --help"));
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            "--host" => args.host = Some(value()?),
            "--device" => args.device = Some(value()?),
            "--timeout" => {
                let given = value()?;
                args.timeout = given.parse().map_err(|_| anyhow!("--timeout wants a number of seconds, got {given:?}"))?;
            }
            "--raw" => args.raw = true,
            "--out" => args.out = Some(value()?),
            "--yes" | "-y" => args.yes = true,
            "--mode" => args.mode = Some(value()?),
            "--audio" => args.audio = Some(value()?),
            "--exposure" => args.exposure = Some(value()?),
            "--name" => args.name = Some(value()?),
            "--participant" => args.participant = Some(value()?),
            "--start" | "--end" | "--at" => {
                let given = value()?;
                let secs = parse_time(&given).ok_or_else(|| anyhow!("{arg} wants seconds or m:ss, got {given:?}"))?;
                match arg.as_str() {
                    "--start" => args.start = Some(secs),
                    "--end" => args.end = Some(secs),
                    _ => args.at = Some(secs),
                }
            }
            "--color" => args.color = Some(value()?),
            "--key" => args.key = Some(value()?),
            "--add" => args.add = Some(value()?),
            "--remove" | "--delete" => args.remove = Some(value()?),
            "--join" => args.join = Some(value()?),
            "--psk" | "--password" => args.psk = Some(value()?),
            "--access-point" => args.access_point = true,
            "--direct-cable" => args.direct_cable = true,
            "--reset" => args.reset = true,
            "--sync" => args.sync = true,
            "--upgrade" => args.upgrade = Some(value()?),
            "--aoi" => args.aois.push(value()?),
            "--toi" => args.tois.push(value()?),
            "--bin" => {
                let given = value()?;
                args.bin = Some(given.parse().map_err(|_| anyhow!("--bin wants seconds, got {given:?}"))?);
            }
            "--i2mc" => args.i2mc = true,
            "--model" => args.model = Some(value()?),
            "--seed" => {
                let given = value()?;
                args.seed = Some(given.parse().map_err(|_| anyhow!("--seed wants a whole number, got {given:?}"))?);
            }
            "--noise" => {
                let given = value()?;
                args.noise = Some(given.parse().map_err(|_| anyhow!("--noise wants degrees, got {given:?}"))?);
            }
            "--blinks" => args.blinks = true,
            "--attention" => args.attention = true,
            "--lsl" => args.lsl = true,
            "--reference" => args.reference = Some(value()?),
            "--heatmap" => args.heatmap = Some(value()?),
            "--segment" => {
                let given = value()?;
                args.segment = Some(given.parse::<usize>().map_err(|_| anyhow!("--segment wants a number, got {given:?}"))?.max(1));
            }
            "--threshold" => {
                let given = value()?;
                args.threshold = Some(given.parse().map_err(|_| anyhow!("--threshold wants degrees per second, got {given:?}"))?);
            }
            "--duration" => {
                let given = value()?;
                args.duration = Some(given.parse().map_err(|_| anyhow!("--duration wants a number of seconds, got {given:?}"))?);
            }
            other if !other.starts_with('-') && args.target.is_none() => args.target = Some(other.to_owned()),
            other if !other.starts_with('-') => args.extra.push(other.to_owned()),
            other => {
                return Err(anyhow!("unknown argument {other:?} — see --help"));
            }
        }
    }

    let needs_target = matches!(
        args.command,
        Command::Recording
            | Command::Download
            | Command::Delete
            | Command::Parse
            | Command::Export
            | Command::Events
            | Command::Mark
            | Command::G2
            | Command::Fixations
            | Command::DataExport
            | Command::AoiMetrics
            | Command::Saccades
            | Command::Blinks
            | Command::Metrics
            | Command::EventExport
            | Command::Synth
            | Command::Map
    );
    if needs_target && args.target.is_none() {
        return Err(anyhow!("that command needs a recording (or, for parse, a path) — see --help"));
    }
    if let (false, Some(extra)) = (needs_target, &args.target) {
        return Err(anyhow!("unexpected {extra:?} — see --help"));
    }
    Ok(args)
}

// ── What arrived ──────────────────────────────────────────────────────────────

/// Counts and latest values, for the summary and for `info`.
#[derive(Default, Clone)]
struct Seen {
    gaze: u64,
    gaze_valid: u64,
    left_tracked: u64,
    right_tracked: u64,
    imu_motion: u64,
    magnetometer: u64,
    events: u64,
    sync_port: u64,
    last_gaze: Option<GazeSample>,
    last_accel: Option<[f64; 3]>,
    last_gyro: Option<[f64; 3]>,
    battery: Option<f64>,
    last_event: Option<String>,
}

impl Seen {
    fn record(&mut self, event: &G3Event) {
        match event {
            G3Event::Gaze(g) => {
                self.gaze += 1;
                self.gaze_valid += u64::from(g.is_valid());
                self.left_tracked += u64::from(g.left.is_tracked());
                self.right_tracked += u64::from(g.right.is_tracked());
                self.last_gaze = Some(g.clone());
            }
            G3Event::Imu(s) => self.record_imu(s),
            G3Event::Event(e) => {
                self.events += 1;
                self.last_event = Some(format!("{} {}", e.tag, e.object));
            }
            G3Event::SyncPort(_) => self.sync_port += 1,
            G3Event::Battery(b) => self.battery = Some(b.level),
            _ => {}
        }
    }

    fn record_imu(&mut self, s: &ImuSample) {
        if s.accelerometer.is_some() || s.gyroscope.is_some() {
            self.imu_motion += 1;
            self.last_accel = s.accelerometer.or(self.last_accel);
            self.last_gyro = s.gyroscope.or(self.last_gyro);
        }
        if s.magnetometer.is_some() {
            self.magnetometer += 1;
        }
    }

    /// The one-second summary line: rates since `previous`, latest values.
    fn line_since(&self, previous: &Self, elapsed: f64, interval: f64) -> String {
        let rate = |now: u64, then: u64| (now - then) as f64 / interval;
        let gaze_n = self.gaze - previous.gaze;
        let valid = if gaze_n == 0 { "   —".to_owned() } else { format!("{:3.0}%", 100.0 * (self.gaze_valid - previous.gaze_valid) as f64 / gaze_n as f64) };
        let point = match self.last_gaze.as_ref().and_then(|g| g.gaze2d) {
            Some([x, y]) => format!("({x:.3}, {y:.3})"),
            None => "(  —  ,   —  )".to_owned(),
        };
        let pupil = |d: Option<f64>| d.map(|d| format!("{d:.2}")).unwrap_or_else(|| " —  ".into());
        let (pl, pr) = match &self.last_gaze {
            Some(g) => (pupil(g.left.pupil_diameter), pupil(g.right.pupil_diameter)),
            None => (pupil(None), pupil(None)),
        };
        let mut line = format!(
            "{elapsed:6.0}s  gaze {:5.1} Hz {valid} valid {point}  pupil L {pl} R {pr} mm  imu {:5.1} Hz",
            rate(self.gaze, previous.gaze),
            rate(self.imu_motion, previous.imu_motion),
        );
        if let Some(b) = self.battery {
            line += &format!("  bat {:.0}%", b * 100.0);
        }
        if self.events > previous.events {
            if let Some(e) = &self.last_event {
                line += &format!("  event: {e}");
            }
        }
        line
    }

    /// The `info` report on what arrived over `secs`.
    fn report(&self, secs: f64) {
        println!("\n  observed over {secs:.1}s");
        if self.gaze == 0 {
            println!("    gaze        nothing — is the head unit plugged in?");
        } else {
            let pct = |n: u64| 100.0 * n as f64 / self.gaze as f64;
            println!(
                "    gaze        {:5.1} Hz   {:.0}% valid · left eye {:.0}% · right eye {:.0}%",
                self.gaze as f64 / secs,
                pct(self.gaze_valid),
                pct(self.left_tracked),
                pct(self.right_tracked),
            );
        }
        println!("    IMU         accel+gyro {:.0} Hz · magnetometer {:.0} Hz", self.imu_motion as f64 / secs, self.magnetometer as f64 / secs,);
        if self.events + self.sync_port > 0 {
            println!("    events      {} · sync-port {}", self.events, self.sync_port);
        }
    }
}

// ── Connecting ────────────────────────────────────────────────────────────────

fn config(args: &Args) -> G3ClientConfig {
    G3ClientConfig { scan_timeout_secs: args.timeout, ..Default::default() }
}

/// The device the arguments describe: `--host` as given, or the scanned unit
/// whose name contains `--device`, or `None` to take the first that answers.
async fn find(args: &Args) -> Result<Option<G3Device>> {
    let from_env = || std::env::var(tobii::g3_client::HOST_ENV).ok().filter(|h| !h.trim().is_empty());
    if let Some(host) = args.host.clone().or_else(|| args.device.is_none().then(from_env).flatten()) {
        return Ok(Some(G3Device::from_host(host.trim()).await?));
    }
    let Some(wanted) = &args.device else {
        return Ok(None);
    };
    let devices = G3Client::new(config(args)).scan_all().await?;
    let wanted_lower = wanted.to_lowercase();
    devices
        .into_iter()
        .find(|d| d.name.to_lowercase().contains(&wanted_lower))
        .map(Some)
        .ok_or_else(|| anyhow!("no unit matching {wanted:?} — try `tobii scan`"))
}

async fn connect(args: &Args) -> Result<(Receiver<G3Event>, G3Handle)> {
    let client = G3Client::new(config(args));
    match find(args).await? {
        Some(device) => {
            match device.primary_address() {
                Some(at) if at.to_string() != device.name => eprintln!("connecting to {} ({at})", device.name),
                _ => eprintln!("connecting to {}", device.name),
            }
            client.connect_to(device).await
        }
        None => {
            eprintln!("scanning for Glasses 3 units …");
            client.connect().await.map_err(|e| e.context("nothing to connect to — try `tobii scan`, or --host <address>"))
        }
    }
}

fn print_info(info: &DeviceInfo) {
    let or_unknown = |v: &Option<String>| v.clone().unwrap_or_else(|| "?".into());
    println!("\n{}", or_unknown(&info.recording_unit_serial));
    println!("  head unit   {}", or_unknown(&info.head_unit_serial));
    if let Some(state) = &info.head_unit_state {
        println!("              {state}");
    }
    println!("  firmware    {}", or_unknown(&info.firmware_version));
    if let Some(level) = info.battery_level {
        let left = info.battery_remaining_time.map(|s| format!(" · {} left", duration(s))).unwrap_or_default();
        println!("  battery     {:.0} %{left}", level * 100.0);
    }
    if let Some(free) = info.storage_free {
        let left = info.storage_remaining_time.map(|s| format!(" · room for {}", duration(s))).unwrap_or_default();
        println!("  SD card     {:.1} GB free{left}", free as f64 / 1e9);
    }
    if let Some(hz) = info.gaze_frequency {
        println!("  gaze rate   {hz:.0} Hz");
    }
    match &info.recording {
        Some(uuid) => println!("  recording   ● {uuid}"),
        None => println!("  recording   no"),
    }
}

fn print_alerts(alerts: &[tobii::alerts::Alert]) {
    for a in alerts {
        println!("  {} {}", if a.is_critical() { "✖" } else { "⚠" }, a.message());
    }
}

fn duration(secs: f64) -> String {
    let secs = secs.max(0.0) as u64;
    if secs >= 3600 {
        format!("{}h {:02}m", secs / 3600, secs % 3600 / 60)
    } else {
        format!("{}m {:02}s", secs / 60, secs % 60)
    }
}

// ── Commands ──────────────────────────────────────────────────────────────────

async fn cmd_scan(args: &Args) -> Result<()> {
    println!("scanning {}s for Glasses 3 units …", args.timeout);
    let devices = G3Client::new(config(args)).scan_all().await?;
    if devices.is_empty() {
        println!("\nnothing found.");
        println!("  · is the recording unit on, and on this network — the same Wi-Fi,");
        println!("    its own access point, or a cable to this computer?");
        println!("  · some networks drop multicast; connect by address with --host");
        println!("  · macOS asks whether the terminal may use the local network the");
        println!("    first time — if that was refused, re-allow it in System Settings →");
        println!("    Privacy & Security → Local Network");
        return Ok(());
    }
    println!();
    for device in &devices {
        let addresses: Vec<String> = device.addresses.iter().zip(&device.interfaces).map(|(a, i)| format!("{} ({i})", a.ip())).collect();
        println!("  {:<20} {}", device.name, addresses.join("  "));
    }
    println!("\n{} unit(s). Connect to one with: tobii stream --device {}", devices.len(), devices[0].name);
    Ok(())
}

async fn cmd_info(args: &Args) -> Result<()> {
    let (mut rx, handle) = connect(args).await?;
    let info = handle.info().await?;
    print_info(&info);
    println!("  address     {}", handle.address());
    // The fuller status has the card's state and whether it is charging.
    let health = match handle.system_status().await {
        Ok(st) => tobii::alerts::UnitHealth::from(&st),
        Err(_) => tobii::alerts::UnitHealth::from(&info),
    };
    print_alerts(&tobii::alerts::alerts(&health, &Default::default()));

    handle.start().await?;
    let mut seen = Seen::default();

    // The first moments after subscribing are not a fair measure of the rate:
    // signals start at different times. Settle, then count.
    let settle = Duration::from_millis(500);
    let settling = Instant::now();
    while let Ok(Some(_)) = tokio::time::timeout(settle.saturating_sub(settling.elapsed()), rx.recv()).await {}

    let window = Duration::from_secs(3);
    let began = Instant::now();
    let mut live = true;
    while began.elapsed() < window {
        match tokio::time::timeout(window - began.elapsed(), rx.recv()).await {
            Ok(Some(G3Event::Disconnected) | None) => {
                live = false;
                break;
            }
            Ok(Some(event)) => seen.record(&event),
            Err(_) => break,
        }
    }
    seen.report(began.elapsed().as_secs_f64());
    if !live {
        println!("  ⚠ the link dropped before the measurement finished");
    }
    println!("\n  stream it with: tobii stream{}", args.host.as_ref().map(|h| format!(" --host {h}")).unwrap_or_default());

    handle.disconnect().await.ok();
    Ok(())
}

async fn cmd_recordings(args: &Args) -> Result<()> {
    let (_rx, handle) = connect(args).await?;
    let recordings = handle.recordings().await?;
    if recordings.is_empty() {
        println!("no recordings on {}", handle.name());
    } else {
        println!("\n  {:<24}  {:>9}  {:<8}  {:>5}  {:<24}  uuid", "created", "length", "mode", "gaze", "name");
    }
    for r in &recordings {
        println!(
            "  {:<24}  {:>9}  {:<8}  {:>5}  {:<24}  {}",
            r.created.as_deref().unwrap_or("?"),
            r.duration.map(duration).unwrap_or_else(|| "?".into()),
            match r.gaze_overlay {
                Some(true) => "video",
                Some(false) => "analysis",
                None => "?",
            },
            r.gaze_coverage().map(|c| format!("{:.0}%", c * 100.0)).unwrap_or_else(|| "?".into()),
            r.name.as_deref().unwrap_or(""),
            r.uuid,
        );
    }
    if let Some(r) = recordings.last() {
        let all: Vec<&str> = recordings.iter().map(|r| r.uuid.as_str()).collect();
        let id = short_id(&r.uuid, &all);
        println!("\n  details:   tobii recording {id}");
        println!("  download:  tobii download {id} --out <dir>");
    }
    handle.disconnect().await.ok();
    Ok(())
}

/// The shortest prefix of `uuid`, eight characters at least, that no other
/// UUID in `all` shares — what to suggest a person type.
fn short_id(uuid: &str, all: &[&str]) -> String {
    (8..uuid.len()).map(|n| &uuid[..n]).find(|prefix| all.iter().filter(|u| u.starts_with(prefix)).count() <= 1).unwrap_or(uuid).to_owned()
}

fn bytes(n: u64) -> String {
    match n {
        n if n >= 1 << 30 => format!("{:.2} GB", n as f64 / (1u64 << 30) as f64),
        n if n >= 1 << 20 => format!("{:.1} MB", n as f64 / (1u64 << 20) as f64),
        n if n >= 1 << 10 => format!("{:.1} kB", n as f64 / (1u64 << 10) as f64),
        n => format!("{n} B"),
    }
}

fn print_mp4(info: &Mp4Info, indent: &str) {
    let mut line = info.duration.map(duration).unwrap_or_else(|| "length ?".into());
    if let Some(brand) = &info.brand {
        line += &format!(" · {brand}");
    }
    if info.fragmented {
        line += " · fragmented";
    }
    if !info.fast_start {
        line += " · index at end";
    }
    println!("{indent}{line}");
    for t in &info.tracks {
        let what = match &t.kind {
            TrackKind::Video => format!(
                "video  {} {}×{}{}",
                t.codec,
                t.width.unwrap_or(0),
                t.height.unwrap_or(0),
                t.frame_rate().map(|f| format!(" @ {f:.2} fps")).unwrap_or_default()
            ),
            TrackKind::Audio => format!("audio  {} {} ch @ {} Hz", t.codec, t.channels.unwrap_or(0), t.sample_rate.unwrap_or(0)),
            TrackKind::Other(k) => format!("{k}  {}", t.codec),
        };
        println!("{indent}  track {}: {what} · {} samples", t.id, t.sample_count);
    }
}

fn print_meta(key: &str, meta: &Meta, indent: &str) {
    let shown = match meta {
        Meta::Json(v) => v.to_string(),
        Meta::Text(t) => format!("{t:?}"),
        Meta::Bytes(b) => format!("{} bytes", b.len()),
    };
    let shown: String = if shown.chars().count() > 100 { shown.chars().take(97).collect::<String>() + "…" } else { shown };
    println!("{indent}{key:<16} {shown}");
}

async fn cmd_recording(args: &Args) -> Result<()> {
    let (_rx, h) = connect(args).await?;
    let r = h.find_recording(args.target.as_deref().unwrap()).await?;
    let index = h.recording_index(&r.uuid).await?;

    println!("\n{}", r.name.as_deref().unwrap_or(&r.uuid));
    println!("  uuid        {}", r.uuid);
    println!("  folder      {}", r.folder.as_deref().unwrap_or("?"));
    println!("  created     {}", r.created.as_deref().unwrap_or("?"));
    println!("  length      {}", r.duration.map(duration).unwrap_or_else(|| "?".into()));
    println!("  mode        {}", if index.gaze_overlay { "video only (gaze burned into the video)" } else { "full analysis" });
    if let (Some(n), Some(c)) = (index.gaze_samples, index.gaze_coverage()) {
        println!("  gaze        {n} samples, {:.1}% with a gaze point", c * 100.0);
    }

    println!("\n  files");
    let files = h.recording_files(&r.uuid).await?;
    let mut total = 0;
    for f in &files {
        let size = tobii::http::size(h.address(), &f.path).await.ok().flatten();
        total += size.unwrap_or(0);
        println!("    {:<36} {:>10}", f.name, size.map(bytes).unwrap_or_else(|| "?".into()));
    }
    println!("    {:<36} {:>10}", "", bytes(total));

    match h.recording_video_info(&r.uuid).await {
        Ok(info) => {
            println!("\n  scene video");
            print_mp4(&info, "    ");
        }
        Err(e) => println!("\n  scene video: {e:#}"),
    }

    let keys = h.recording_meta_keys(&r.uuid).await.unwrap_or_default();
    if !keys.is_empty() {
        println!("\n  metadata");
        for key in keys {
            match h.recording_meta(&r.uuid, &key).await {
                Ok(Some(meta)) => print_meta(&key, &meta, "    "),
                Ok(None) => println!("    {key:<16} (empty)"),
                Err(e) => println!("    {key:<16} {e:#}"),
            }
        }
    }
    let base = h.recording_http_path(&r.uuid).await?;
    println!("\n  served at   {}", tobii::http::url(h.address(), &format!("{base}/{}", tobii::files::INDEX_FILE)));
    h.disconnect().await.ok();
    Ok(())
}

async fn cmd_download(args: &Args) -> Result<()> {
    let (_rx, h) = connect(args).await?;
    let r = h.find_recording(args.target.as_deref().unwrap()).await?;
    let out = args.out.clone().unwrap_or_else(|| ".".into());
    eprintln!("downloading {} ({}) to {out}", r.name.as_deref().unwrap_or(&r.uuid), r.uuid);

    let started = Instant::now();
    let mut last_print = Instant::now() - Duration::from_secs(1);
    let mut last_file = usize::MAX;
    let done = h
        .download_recording(&r.uuid, &out, |p| {
            let new_file = p.file_index != last_file;
            let finished = p.file_size == Some(p.file_bytes);
            if !(new_file || finished || last_print.elapsed() > Duration::from_millis(100)) {
                return;
            }
            last_file = p.file_index;
            last_print = Instant::now();
            let pct = p.fraction().map(|f| format!("{:3.0}%", f * 100.0)).unwrap_or_default();
            let rate = p.bytes as f64 / started.elapsed().as_secs_f64().max(1e-3);
            eprint!("\r\x1b[K  [{}/{}] {:<32} {:>10}  {pct}  {}/s", p.file_index + 1, p.file_count, p.file, bytes(p.bytes), bytes(rate as u64),);
        })
        .await;
    eprintln!();
    let done = done?;
    println!(
        "{} — {} files, {} fetched{}",
        done.dir.display(),
        done.files.len(),
        bytes(done.fetched),
        if done.fetched == 0 { " (already complete)" } else { "" }
    );
    println!("read it with: tobii parse {}", done.dir.display());
    h.disconnect().await.ok();
    Ok(())
}

async fn cmd_delete(args: &Args) -> Result<()> {
    let (_rx, h) = connect(args).await?;
    let r = h.find_recording(args.target.as_deref().unwrap()).await?;
    println!(
        "{}  {}  {}  {}",
        r.uuid,
        r.created.as_deref().unwrap_or("?"),
        r.duration.map(duration).unwrap_or_else(|| "?".into()),
        r.name.as_deref().unwrap_or("")
    );
    if !args.yes {
        use std::io::IsTerminal as _;
        if !io::stdin().is_terminal() {
            return Err(anyhow!("not deleting without confirmation — pass --yes"));
        }
        eprint!("delete this recording from the SD card? there is no undo [y/N] ");
        let mut answer = String::new();
        io::stdin().read_line(&mut answer)?;
        if !matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") {
            println!("kept");
            return Ok(());
        }
    }
    h.delete_recording(&r.uuid).await?;
    println!("deleted");
    h.disconnect().await.ok();
    Ok(())
}

async fn cmd_settings(args: &Args) -> Result<()> {
    let (_rx, h) = connect(args).await?;
    if let Some(mode) = &args.mode {
        h.set_recording_mode(mode.parse()?).await?;
    }
    if let Some(audio) = &args.audio {
        let on = match audio.to_lowercase().as_str() {
            "on" | "yes" | "true" => true,
            "off" | "no" | "false" => false,
            other => return Err(anyhow!("--audio is on or off, not {other:?}")),
        };
        h.set_record_audio(on).await?;
    }
    if let Some(exposure) = &args.exposure {
        h.set_exposure_mode(exposure.parse()?).await?;
    }

    let s = h.recording_settings().await?;
    println!("\n{}", h.name());
    println!(
        "  mode        {}",
        match s.mode {
            Some(RecordingMode::Analysis) => "analysis — clean video, gaze data alongside",
            Some(RecordingMode::Video) => "video — gaze point burned into the video",
            None => "?",
        }
    );
    println!(
        "  audio       {}",
        match s.record_audio {
            Some(true) => "recorded",
            Some(false) => "not recorded",
            None => "? (not on this firmware)",
        }
    );
    match s.exposure {
        Some(e) => {
            let mode = match e.mode() {
                Some(ExposureMode::Scene) => "scene".to_owned(),
                Some(ExposureMode::Gaze) => "gaze".to_owned(),
                Some(ExposureMode::Combined) => "combined".to_owned(),
                None => "custom".to_owned(),
            };
            println!("  exposure    {mode}  (speed {}, spot size {}, spot weight {})", e.change_speed, e.gaze_spot_size, e.gaze_spot_weight);
        }
        None => println!("  exposure    ?"),
    }
    if let Some(z) = s.zoomed {
        println!("  zoomed      {}", if z { "yes" } else { "no" });
    }
    if let Ok(Some(uuid)) = h.current_recording().await {
        println!("  ● recording {uuid} — settings cannot change until it stops");
    }
    h.disconnect().await.ok();
    Ok(())
}

async fn cmd_record(args: &Args) -> Result<()> {
    let (mut rx, h) = connect(args).await?;
    let participant: Option<Value> = match &args.participant {
        Some(text) => Some(serde_json::from_str(text).map_err(|e| anyhow!("--participant is not JSON: {e}"))?),
        None => None,
    };
    let uuid = h.start_recording_with(args.name.as_deref(), participant.as_ref()).await?;
    eprintln!("● recording {uuid}");
    match args.duration {
        Some(secs) => eprintln!("  for {}", duration(secs)),
        None => eprintln!("  press Enter to stop"),
    }

    let (stop_tx, mut stop_rx) = tokio::sync::mpsc::channel::<()>(1);
    if args.duration.is_none() {
        std::thread::spawn(move || {
            let mut line = String::new();
            let _ = io::stdin().read_line(&mut line);
            let _ = stop_tx.blocking_send(());
        });
    }
    let deadline = args.duration.map(|s| tokio::time::Instant::now() + Duration::from_secs_f64(s));
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            _ = stop_rx.recv() => break,
            _ = async { tokio::time::sleep_until(deadline.unwrap()).await }, if deadline.is_some() => break,
            event = rx.recv() => {
                if matches!(event, None | Some(G3Event::Disconnected)) {
                    return Err(anyhow!("lost the unit — the recording continues on the card until stopped there"));
                }
            }
            _ = tick.tick() => {
                if let Ok(Some(d)) = h.recording_duration().await {
                    eprint!("\r\x1b[K  ● {}", duration(d));
                }
            }
        }
    }
    eprintln!();
    h.stop_recording().await?;
    // The recording is listed once the unit has finished writing it.
    let _ = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(e) = rx.recv().await {
            if matches!(&e, G3Event::RecordingAdded(u) if *u == uuid) {
                break;
            }
        }
    })
    .await;
    let r = h.recording(&uuid).await?;
    println!(
        "■ saved {} — {}, folder {}",
        r.name.as_deref().unwrap_or(&uuid),
        r.duration.map(duration).unwrap_or_else(|| "?".into()),
        r.folder.as_deref().unwrap_or("?")
    );
    println!("  uuid {uuid}");
    println!("  download it with: tobii download {uuid}");
    h.disconnect().await.ok();
    Ok(())
}

// ── Video, events, network, clock, firmware ──────────────────────────────────

/// `90`, `90.5`, `1:30`, `0:01:30` → seconds.
fn parse_time(text: &str) -> Option<f64> {
    text.split(':').try_fold(0.0, |acc, part| Some(acc * 60.0 + part.parse::<f64>().ok()?)).filter(|s| *s >= 0.0)
}

/// Ask before doing something that cannot be undone or drops the
/// connection. `--yes` answers for the user; with no terminal, the answer is no.
fn confirm(args: &Args, question: &str) -> Result<bool> {
    use std::io::IsTerminal as _;
    if args.yes {
        return Ok(true);
    }
    if !io::stdin().is_terminal() {
        return Err(anyhow!("not without confirmation — pass --yes"));
    }
    eprint!("{question} [y/N] ");
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    Ok(matches!(answer.trim().to_lowercase().as_str(), "y" | "yes"))
}

fn export_options(args: &Args) -> tobii::video::ExportOptions {
    tobii::video::ExportOptions { start: args.start.unwrap_or(0.0), end: args.end, ..Default::default() }
}

async fn cmd_export(args: &Args) -> Result<()> {
    let target = args.target.as_deref().unwrap();
    let opts = export_options(args);
    let local = std::path::Path::new(target);
    let started = Instant::now();
    let mut last = Instant::now() - Duration::from_secs(1);
    let mut report = move |line: String, last_one: bool| {
        if last_one || last.elapsed() > Duration::from_millis(100) {
            last = Instant::now();
            eprint!("\r\x1b[K  {line}");
        }
    };

    // A recording folder on disk.
    if local.join(tobii::files::INDEX_FILE).exists() || local.file_name().is_some_and(|n| n == tobii::files::INDEX_FILE) {
        let rec = LocalRecording::open(local)?;
        let out = args.out.clone().unwrap_or_else(|| format!("{}-gaze.mp4", rec.index.name.as_deref().unwrap_or("recording")));
        eprintln!("rendering {} → {out}", rec.dir.display());
        let stats = tobii::video::export_local_recording(&rec, &out, &opts, |p| {
            report(format!("{}/{} frames  {:3.0}%", p.frames_done, p.frames_total, p.fraction() * 100.0), false);
        })?;
        eprintln!();
        println!("{out} — {} frames, {} with gaze, {} in {:.1}s", stats.frames, stats.frames_with_gaze, bytes(stats.bytes), started.elapsed().as_secs_f64());
        return Ok(());
    }

    // A Glasses 2 or Glasses X recording on disk: each part (segment) to
    // its own file when there are several.
    if let Some(model @ (tobii::formats::Model::Glasses2 | tobii::formats::Model::GlassesX)) = tobii::formats::Recording::detect(local) {
        let rec = tobii::formats::Recording::open(local)?;
        let base = args.out.clone().unwrap_or_else(|| format!("{}-gaze.mp4", rec.name.as_deref().unwrap_or("recording")));
        let many = rec.parts.len() > 1;
        for (i, part) in rec.parts.iter().enumerate() {
            let out = if many { base.replace(".mp4", &format!("-{}.mp4", i + 1)) } else { base.clone() };
            let video = part.video.as_ref().ok_or_else(|| anyhow!("part {} has no scene video", i + 1))?;
            eprintln!("rendering {} ({}) → {out}", video.display(), model.name());
            let gaze = part.gaze()?;
            let stats = tobii::video::export_with_gaze(video, &gaze, &out, &opts, |p| {
                report(format!("{}/{} frames  {:3.0}%", p.frames_done, p.frames_total, p.fraction() * 100.0), false);
            })?;
            eprintln!();
            println!("{out} — {} frames, {} with gaze, {}", stats.frames, stats.frames_with_gaze, bytes(stats.bytes));
        }
        return Ok(());
    }

    // A recording on the unit.
    let (_rx, h) = connect(args).await?;
    let r = h.find_recording(target).await?;
    let out = args.out.clone().unwrap_or_else(|| format!("{}-gaze.mp4", r.folder.as_deref().unwrap_or(&r.uuid)));
    eprintln!(
        "{} {} → {out}",
        if r.gaze_overlay == Some(true) { "copying (gaze already in the video)" } else { "rendering gaze into" },
        r.name.as_deref().unwrap_or(&r.uuid)
    );
    let stats = h
        .export_recording_video(&r.uuid, &out, &opts, move |phase| match phase {
            tobii::video::ExportPhase::Downloading { bytes: b, total } => {
                report(format!("downloading {}{}", bytes(b), total.map(|t| format!(" / {}", bytes(t))).unwrap_or_default()), total == Some(b));
            }
            tobii::video::ExportPhase::Rendering(p) => {
                report(format!("rendering {}/{} frames  {:3.0}%", p.frames_done, p.frames_total, p.fraction() * 100.0), p.frames_done == p.frames_total);
            }
        })
        .await;
    eprintln!();
    let stats = stats?;
    if stats.copied {
        println!("{out} — {}, copied as recorded (the gaze is already in the picture)", bytes(stats.bytes));
    } else {
        println!("{out} — {} frames, {} with gaze, {} in {:.1}s", stats.frames, stats.frames_with_gaze, bytes(stats.bytes), started.elapsed().as_secs_f64());
    }
    h.disconnect().await.ok();
    Ok(())
}

fn print_events(events: &[tobii::user_events::RecordingEvent]) {
    if events.is_empty() {
        println!("  no events");
    }
    for e in events {
        println!(
            "  {:>9}  {:<24} {:<10} {}{}",
            duration_ms(e.timestamp),
            e.label.as_deref().unwrap_or("(untitled)"),
            e.color.as_deref().unwrap_or(""),
            e.id,
            e.annotation.as_deref().map(|a| format!("  — {a}")).unwrap_or_default()
        );
    }
}

fn duration_ms(secs: f64) -> String {
    format!("{}:{:06.3}", (secs / 60.0) as u64, secs % 60.0)
}

async fn cmd_events(args: &Args) -> Result<()> {
    let (_rx, h) = connect(args).await?;
    let target = args.target.as_deref().unwrap();
    let live = target == "now" || target == "current";
    let uuid = if live { None } else { Some(h.find_recording(target).await?.uuid) };

    if let Some(label) = &args.add {
        let event = match (&uuid, args.at) {
            (None, None) => h.mark_event(label, args.color.as_deref()).await?,
            (_, at) => {
                let mut e =
                    tobii::user_events::RecordingEvent::new(label.clone(), at.ok_or_else(|| anyhow!("--add on a finished recording needs --at <TIME>"))?);
                e.color = args.color.clone();
                match &uuid {
                    Some(u) => h.put_recording_user_event(u, &e).await?,
                    None => h.put_recorder_user_event(&e).await?,
                }
                e
            }
        };
        println!("added {} at {}", event.id, duration_ms(event.timestamp));
    }
    if let Some(id) = &args.remove {
        match &uuid {
            Some(u) => h.delete_recording_user_event(u, id).await?,
            None => h.delete_recorder_user_event(id).await?,
        }
        println!("deleted {id}");
    }
    let events = match &uuid {
        Some(u) => h.recording_user_events(u).await?,
        None => h.recorder_user_events().await?,
    };
    println!("\n  {} event(s)", events.len());
    print_events(&events);
    h.disconnect().await.ok();
    Ok(())
}

async fn cmd_mark(args: &Args) -> Result<()> {
    let label = std::iter::once(args.target.clone().unwrap()).chain(args.extra.iter().cloned()).collect::<Vec<_>>().join(" ");
    let templates = tobii::user_events::EventTemplates::load_default().unwrap_or_default();
    // A template's label or shortcut marks with its colour.
    let template = templates.templates.iter().find(|t| t.label == label || t.shortcut.as_deref() == Some(&label)).cloned();
    let (_rx, h) = connect(args).await?;
    let e = match template {
        Some(t) => h.mark_template(&t).await?,
        None => h.mark_event(&label, args.color.as_deref()).await?,
    };
    println!("marked {:?} at {} ({})", e.label.as_deref().unwrap_or(""), duration_ms(e.timestamp), e.id);
    h.disconnect().await.ok();
    Ok(())
}

fn cmd_templates(args: &Args) -> Result<()> {
    let mut store = tobii::user_events::EventTemplates::load_default()?;
    let mut changed = false;
    if let Some(label) = &args.add {
        store.add(label, args.color.as_deref(), args.key.as_deref())?;
        changed = true;
    }
    if let Some(x) = &args.remove {
        if !store.remove(x) {
            return Err(anyhow!("no template {x:?}"));
        }
        changed = true;
    }
    if changed {
        store.save()?;
    }
    println!("{}", store.path.display());
    if store.templates.is_empty() {
        println!("  no templates — add one with: tobii templates --add <LABEL> [--color C] [--key K]");
    }
    for t in &store.templates {
        println!("  {:<24} {:<10} {}", t.label, t.color.as_deref().unwrap_or(""), t.shortcut.as_deref().map(|k| format!("key {k}")).unwrap_or_default());
    }
    Ok(())
}

async fn cmd_network(args: &Args) -> Result<()> {
    let (_rx, h) = connect(args).await?;
    let drops = "the unit may drop off this network — reconnect at its new address";
    if let Some(ssid) = &args.join {
        if !confirm(args, &format!("join {ssid:?}? {drops}"))? {
            return Ok(());
        }
        h.join_wifi(ssid, args.psk.as_deref().unwrap_or("")).await?;
        println!("joining {ssid:?}");
    } else if args.access_point {
        if !confirm(args, &format!("make the unit its own access point? {drops}"))? {
            return Ok(());
        }
        h.use_access_point().await?;
        println!("switching to access point");
    } else if args.direct_cable {
        if !confirm(args, &format!("switch Ethernet to link-local for a direct cable? {drops}"))? {
            return Ok(());
        }
        h.use_direct_cable().await?;
        println!("switching Ethernet to link-local");
    } else if args.reset {
        if !confirm(args, "reset all network settings to factory defaults?")? {
            return Ok(());
        }
        h.reset_network().await?;
        println!("network reset");
    }

    for (name, status, configs) in [
        ("Wi-Fi", h.wifi_status().await, h.wifi_configurations().await.unwrap_or_default()),
        ("Ethernet", h.ethernet_status().await, h.ethernet_configurations().await.unwrap_or_default()),
    ] {
        println!("\n  {name}");
        match status {
            Ok(s) => {
                println!(
                    "    {}{}",
                    s.state.as_deref().unwrap_or("?"),
                    s.reason.as_deref().filter(|r| *r != "none").map(|r| format!(" ({r})")).unwrap_or_default()
                );
                for ip in [&s.ipv4, &s.ipv6].into_iter().flatten() {
                    println!("    {ip}");
                }
                for c in &configs {
                    let active = s.active_configuration.as_deref() == Some(c.uuid.as_str());
                    let label = match (&c.id, &c.ssid_name, c.access_point) {
                        (_, Some(ssid), Some(true)) => format!("access point \"{ssid}\""),
                        (_, Some(ssid), _) => format!("\"{ssid}\""),
                        (Some(id), _, _) => id.clone(),
                        _ => c.uuid.clone(),
                    };
                    println!("    {} {label}", if active { "●" } else { " " });
                }
            }
            Err(e) => println!("    {e:#}"),
        }
    }
    let networks = h.wifi_networks().await.unwrap_or_default();
    if !networks.is_empty() {
        println!("\n  in range");
        for n in networks {
            println!("    {:>3}%  {:<32} {}", n.strength.unwrap_or(0), n.ssid_name.or(n.name).unwrap_or_default(), n.security.unwrap_or_default());
        }
    }
    h.disconnect().await.ok();
    Ok(())
}

async fn cmd_time(args: &Args) -> Result<()> {
    let (_rx, h) = connect(args).await?;
    if args.sync {
        let (time, zone) = h.sync_time().await?;
        println!("set to {time} ({zone}), NTP on");
    }
    let c = h.clock().await?;
    println!("\n  unit time   {}", c.time.as_deref().unwrap_or("?"));
    println!("  this computer {}", tobii::system::now_rfc3339());
    println!(
        "  NTP         {}{}",
        match c.ntp_enabled {
            Some(true) => "on",
            Some(false) => "off",
            None => "?",
        },
        if c.ntp_synchronized == Some(true) { ", synchronised" } else { "" }
    );
    h.disconnect().await.ok();
    Ok(())
}

async fn cmd_selftest(args: &Args) -> Result<()> {
    let (_rx, h) = connect(args).await?;
    eprintln!("running the hardware self-test …");
    let result = h.run_hardware_test(Duration::from_secs(120)).await?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    h.disconnect().await.ok();
    Ok(())
}

async fn cmd_firmware(args: &Args) -> Result<()> {
    let (mut rx, h) = connect(args).await?;
    let installed = h.firmware_version().await?;
    println!("\n  installed   {installed}");
    match tobii::system::latest_firmware().await {
        Ok(latest) => {
            let newer = tobii::system::compare_versions(&latest.version, &installed) == std::cmp::Ordering::Greater;
            println!("  latest      {}{}", latest.version, if newer { "  ← newer" } else { "" });
            if newer && !latest.url.is_empty() {
                println!("  download    {}", latest.url);
            }
        }
        Err(e) => println!("  latest      ? ({e:#})"),
    }

    if let Some(image) = &args.upgrade {
        if !confirm(args, &format!("install {image} on {}? the unit restarts", h.name()))? {
            return Ok(());
        }
        h.upgrade_firmware(image, |sent, total| {
            eprint!("\r\x1b[K  uploading {} / {}", bytes(sent), bytes(total));
        })
        .await?;
        eprintln!("\n  uploaded; installing …");
        while let Ok(Some(event)) = tokio::time::timeout(Duration::from_secs(600), rx.recv()).await {
            match event {
                G3Event::FirmwareProgress { upgrade, .. } => eprint!("\r\x1b[K  installing {:3.0}%", upgrade * 100.0),
                G3Event::FirmwareCompleted(ok) => {
                    eprintln!();
                    println!("{}", if ok { "installed — the unit is restarting" } else { "the upgrade failed" });
                    break;
                }
                G3Event::Disconnected => {
                    eprintln!();
                    println!("the unit restarted");
                    break;
                }
                _ => {}
            }
        }
    }
    h.disconnect().await.ok();
    Ok(())
}

// ── parse: the file formats, offline ──────────────────────────────────────────

fn record_json(r: &DataRecord) -> Value {
    match r {
        DataRecord::Gaze(g) => raw_json(&G3Event::Gaze(g.clone())),
        DataRecord::Imu(s) => raw_json(&G3Event::Imu(s.clone())),
        DataRecord::Event(e) => raw_json(&G3Event::Event(e.clone())),
        DataRecord::SyncPort(s) => raw_json(&G3Event::SyncPort(s.clone())),
        DataRecord::Other { line, .. } => line.clone(),
    }
}

fn record_time(r: &DataRecord) -> f64 {
    match r {
        DataRecord::Gaze(g) => g.timestamp,
        DataRecord::Imu(s) => s.timestamp,
        DataRecord::Event(e) => e.timestamp,
        DataRecord::SyncPort(s) => s.timestamp,
        DataRecord::Other { line, .. } => line.get("timestamp").and_then(Value::as_f64),
    }
    .unwrap_or(f64::NAN)
}

/// A summary of data records, as `parse` prints it.
fn summarise_data(records: &[DataRecord], indent: &str) {
    let gaze: Vec<&GazeSample> = records.iter().filter_map(|r| if let DataRecord::Gaze(g) = r { Some(g) } else { None }).collect();
    let imu: Vec<&ImuSample> = records.iter().filter_map(|r| if let DataRecord::Imu(s) = r { Some(s) } else { None }).collect();
    let times: Vec<f64> = records.iter().map(record_time).filter(|t| t.is_finite()).collect();
    let span = match (times.iter().cloned().reduce(f64::min), times.iter().cloned().reduce(f64::max)) {
        (Some(a), Some(b)) if b > a => b - a,
        _ => 0.0,
    };
    let per_sec = |n: usize| if span > 0.0 { format!(" · {:.1} Hz", n as f64 / span) } else { String::new() };

    if !gaze.is_empty() {
        let valid = gaze.iter().filter(|g| g.is_valid()).count();
        let mean = |f: &dyn Fn(&GazeSample) -> Option<f64>| {
            let v: Vec<f64> = gaze.iter().filter_map(|g| f(g)).collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        };
        let mm = |v: Option<f64>| v.map(|v| format!("{v:.2} mm")).unwrap_or_else(|| "—".into());
        println!("{indent}gaze        {} samples{} · {:.1}% valid", gaze.len(), per_sec(gaze.len()), 100.0 * valid as f64 / gaze.len() as f64);
        println!("{indent}            mean pupil left {} · right {}", mm(mean(&|g| g.left.pupil_diameter)), mm(mean(&|g| g.right.pupil_diameter)));
    }
    if !imu.is_empty() {
        let motion = imu.iter().filter(|s| s.accelerometer.is_some() || s.gyroscope.is_some()).count();
        let mag = imu.iter().filter(|s| s.magnetometer.is_some()).count();
        println!("{indent}imu         {motion} accel+gyro{} · {mag} magnetometer{}", per_sec(motion), per_sec(mag));
    }
    let mut events = 0;
    for r in records {
        match r {
            DataRecord::Event(e) => {
                events += 1;
                if events <= 5 {
                    println!("{indent}event       {:>9.3}s  {} {}", e.timestamp.unwrap_or(f64::NAN), e.tag, e.object);
                }
            }
            DataRecord::SyncPort(s) => {
                println!("{indent}sync port   {:>9.3}s  {} → {}", s.timestamp.unwrap_or(f64::NAN), s.direction, s.value);
            }
            _ => {}
        }
    }
    if events > 5 {
        println!("{indent}            … {} events in all", events);
    }
    let other = records.iter().filter(|r| matches!(r, DataRecord::Other { .. })).count();
    if other > 0 {
        println!("{indent}other       {other} lines of a type not decoded");
    }
    if span > 0.0 {
        println!(
            "{indent}spans       {:.3}s – {:.3}s",
            times.iter().cloned().fold(f64::INFINITY, f64::min),
            times.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        );
    }
}

fn cmd_parse(args: &Args) -> Result<()> {
    use tobii::formats::{Model, Recording};
    let path = std::path::PathBuf::from(args.target.as_deref().unwrap());
    match Recording::detect(&path) {
        Some(Model::Glasses2 | Model::GlassesX) if path.is_dir() || path.extension().is_some_and(|e| e == "json") => return parse_other_model(&path, args.raw),
        _ => {}
    }
    let is_index = path.is_dir() || path.file_name().is_some_and(|n| n == tobii::files::INDEX_FILE);
    if is_index {
        return parse_folder(&path, args.raw);
    }
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if name.ends_with(".tslv") || name.ends_with(".tslv.gz") {
        let records = tobii::formats::glasses2::read_tslv(&path)?;
        let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
        for r in &records {
            let kind = format!("{:?}", r.item);
            let kind = kind.split(['(', ' ', '{']).next().unwrap_or("?").to_owned();
            *counts.entry(kind).or_default() += 1;
        }
        println!("{}  (Glasses 2 TSLV, {} records)", path.display(), records.len());
        for (k, n) in counts {
            println!("  {k:<20} {n:>8}");
        }
        return Ok(());
    }
    if name.ends_with(".pb.gz") {
        let messages = tobii::formats::glassesx::read_messages(&path)?;
        println!("{}  (Glasses X protobuf, {} messages)", path.display(), messages.len());
        return Ok(());
    }

    let bytes = std::fs::read(&path).map_err(|e| anyhow!("reading {}: {e}", path.display()))?;
    // Decide by content, not by name.
    if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        let info = Mp4Info::from_bytes(&bytes)?;
        println!("{}  (MP4)", path.display());
        print_mp4(&info, "  ");
        return Ok(());
    }
    if let Ok(index) = RecordingIndex::parse(&bytes) {
        if index.raw.get("scenecamera").is_some() || index.raw.get("gaze").is_some() {
            println!("{}  (recording index)", path.display());
            println!("{}", serde_json::to_string_pretty(&index.raw)?);
            return Ok(());
        }
    }
    let in_meta = path.parent().and_then(|p| p.file_name()).is_some_and(|n| n == tobii::files::DEFAULT_META_FOLDER);
    if !in_meta {
        if let Ok(records) = tobii::files::parse_data(&bytes) {
            if args.raw {
                for r in &records {
                    out(&record_json(r).to_string());
                }
            } else {
                println!("{}  ({} data lines)", path.display(), records.len());
                summarise_data(&records, "  ");
            }
            return Ok(());
        }
    }
    let text = String::from_utf8_lossy(&bytes);
    let meta = Meta::decode(&text).unwrap_or_else(|_| Meta::from_bytes(bytes.clone()));
    println!("{}  (metadata entry)", path.display());
    print_meta(&path.file_name().unwrap_or_default().to_string_lossy(), &meta, "  ");
    Ok(())
}

/// A Glasses 2 or Glasses X recording: what it is, and per part (Glasses 2
/// segment) its video and data.
fn parse_other_model(path: &std::path::Path, raw: bool) -> Result<()> {
    let rec = tobii::formats::Recording::open(path)?;
    let mut parts = vec![];
    for part in &rec.parts {
        let mut records: Vec<DataRecord> = vec![];
        records.extend(part.gaze()?.into_iter().map(DataRecord::Gaze));
        records.extend(part.imu()?.into_iter().map(DataRecord::Imu));
        let (events, sync) = part.events()?;
        records.extend(events.into_iter().map(DataRecord::Event));
        records.extend(sync.into_iter().map(DataRecord::SyncPort));
        records.sort_by(|a, b| record_time(a).total_cmp(&record_time(b)));
        parts.push(records);
    }
    if raw {
        for (i, records) in parts.iter().enumerate() {
            for r in records {
                let mut j = record_json(r);
                if rec.parts.len() > 1 {
                    j["part"] = json!(i + 1);
                }
                out(&j.to_string());
            }
        }
        return Ok(());
    }
    println!("\n{}", rec.name.as_deref().unwrap_or("recording"));
    println!("  glasses     {}", rec.model.name());
    println!("  folder      {}", rec.dir.display());
    println!("  created     {}", rec.created.as_deref().unwrap_or("?"));
    println!("  length      {}", rec.duration.map(duration).unwrap_or_else(|| "?".into()));
    for (i, (part, records)) in rec.parts.iter().zip(&parts).enumerate() {
        if rec.parts.len() > 1 {
            println!("\n  segment {}", i + 1);
        }
        println!("\n    data");
        summarise_data(records, "      ");
        match &part.video {
            Some(v) => match Mp4Info::open(v) {
                Ok(info) => {
                    println!("\n    scene video  {}", v.display());
                    print_mp4(&info, "      ");
                }
                Err(e) => println!("\n    ⚠ scene video {}: {e:#}", v.display()),
            },
            None => println!("\n    ⚠ no scene video"),
        }
    }
    Ok(())
}

fn parse_folder(path: &std::path::Path, raw: bool) -> Result<()> {
    let rec = LocalRecording::open(path)?;
    let idx = &rec.index;

    // Every data file the index names, in one stream.
    let mut records = vec![];
    let mut problems = vec![];
    for (what, file) in [("gaze", &idx.gaze_file), ("IMU", &idx.imu_file), ("event", &idx.events_file)] {
        let Some(file) = file else { continue };
        match std::fs::read(rec.path(file)).map_err(anyhow::Error::from).and_then(|b| tobii::files::parse_data(&b)) {
            Ok(r) => records.extend(r),
            Err(e) => problems.push(format!("{what} data ({file}): {e:#}")),
        }
    }

    if raw {
        records.sort_by(|a, b| record_time(a).total_cmp(&record_time(b)));
        for r in &records {
            out(&record_json(r).to_string());
        }
        return Ok(());
    }

    println!("\n{}", idx.name.as_deref().unwrap_or("recording"));
    println!("  folder      {}", rec.dir.display());
    if let Some(uuid) = &idx.uuid {
        println!("  uuid        {uuid}");
    }
    println!("  created     {}", idx.created.as_deref().unwrap_or("?"));
    println!("  length      {}", idx.duration.map(duration).unwrap_or_else(|| "?".into()));
    println!("  mode        {}", if idx.gaze_overlay { "video only (gaze burned in)" } else { "full analysis" });

    println!("\n  files");
    for name in std::iter::once(tobii::files::INDEX_FILE.to_owned()).chain(idx.files()) {
        match std::fs::metadata(rec.path(&name)) {
            Ok(m) => println!("    {name:<36} {:>10}", bytes(m.len())),
            Err(_) => println!("    {name:<36} {:>10}", "missing"),
        }
    }

    println!("\n  data");
    summarise_data(&records, "    ");
    if let (Some(n), Some(c)) = (idx.gaze_samples, idx.gaze_coverage()) {
        let parsed = records.iter().filter(|r| matches!(r, DataRecord::Gaze(_))).count();
        let agrees = if parsed as u64 == n { "matches" } else { "≠" };
        println!("    index says  {n} gaze samples, {:.1}% valid — {agrees} the file", c * 100.0);
    }

    match rec.scene_video() {
        Ok(info) => {
            println!("\n  scene video");
            print_mp4(&info, "    ");
            if let (Some(v), Some(i)) = (info.duration, idx.duration) {
                if (v - i).abs() > 1.0 {
                    println!("    ⚠ video is {v:.1}s, index says {i:.1}s");
                }
            }
        }
        Err(e) => problems.push(format!("scene video: {e:#}")),
    }

    let keys = rec.meta_keys();
    if !keys.is_empty() {
        println!("\n  metadata");
        for key in keys {
            match rec.meta(&key) {
                Ok(m) => print_meta(&key, &m, "    "),
                Err(e) => println!("    {key:<16} {e:#}"),
            }
        }
    }
    for p in problems {
        println!("\n  ⚠ {p}");
    }
    Ok(())
}

/// One interactive command, typed while streaming.
async fn run_command(handle: &G3Handle, line: &str) -> Result<()> {
    let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
    let rest = rest.trim();
    let json_arg = |text: &str| -> Result<Value> {
        if text.is_empty() {
            return Ok(Value::Null);
        }
        // Unquoted text is taken as a string, so `ev note hello` works.
        Ok(serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned())))
    };
    match word {
        "p" => handle.pause().await,
        "r" => handle.resume().await,
        "mark" => {
            let label = if rest.is_empty() { "Untitled" } else { rest };
            let e = handle.mark_event(label, None).await?;
            eprintln!("marked {label:?} at {}", duration(e.timestamp));
            Ok(())
        }
        "i" => {
            print_info(&handle.info().await?);
            Ok(())
        }
        "rec" => {
            handle.start_recording().await?;
            eprintln!("recording");
            Ok(())
        }
        "stop" => handle.stop_recording().await,
        "cal" => {
            let ok = handle.calibrate().await?;
            eprintln!("calibration {}", if ok { "succeeded" } else { "failed — is the marker in view?" });
            Ok(())
        }
        "ev" => {
            let (tag, object) = rest.split_once(' ').unwrap_or((rest, ""));
            if tag.is_empty() {
                return Err(anyhow!("usage: ev <tag> [json]"));
            }
            handle.send_event(tag, json_arg(object)?).await
        }
        "get" => {
            println!("{}", handle.get(rest).await?);
            Ok(())
        }
        "set" => {
            let (path, value) = rest.split_once(' ').ok_or_else(|| anyhow!("usage: set <path> <json>"))?;
            println!("{}", handle.post(path, json_arg(value)?).await?);
            Ok(())
        }
        "call" => {
            let (path, args) = rest.split_once(' ').unwrap_or((rest, "[]"));
            let args = match json_arg(args)? {
                Value::Array(a) => a,
                Value::Null => vec![],
                one => vec![one],
            };
            println!("{}", handle.call(path, args).await?);
            Ok(())
        }
        other => Err(anyhow!("unknown command {other:?} — q p r i rec stop cal ev get set call")),
    }
}

/// LSL outlets for `--lsl`, named after the unit.
#[cfg(feature = "lsl")]
type Lsl = tobii::lsl::LslOutlets;
#[cfg(not(feature = "lsl"))]
type Lsl = ();

fn lsl_outlets(args: &Args, name: &str, serial: &str, gaze_rate: f64) -> Result<Option<Lsl>> {
    if !args.lsl {
        return Ok(None);
    }
    #[cfg(feature = "lsl")]
    {
        let o = tobii::lsl::LslOutlets::new(name, serial, gaze_rate)?;
        eprintln!("LSL: streams \"{name} Gaze\", \"{name} IMU\", \"{name} Events\"");
        Ok(Some(o))
    }
    #[cfg(not(feature = "lsl"))]
    {
        let _ = (name, serial, gaze_rate);
        Err(anyhow!("--lsl needs the `lsl` feature: cargo build --features lsl"))
    }
}

fn lsl_push(lsl: &Option<Lsl>, event: &G3Event) {
    #[cfg(feature = "lsl")]
    if let Some(o) = lsl {
        o.push_event_of(event);
    }
    #[cfg(not(feature = "lsl"))]
    let _ = (lsl, event);
}

async fn cmd_stream(args: &Args) -> Result<()> {
    let (mut rx, handle) = connect(args).await?;
    handle.start().await?;
    let lsl = lsl_outlets(args, &format!("Tobii {}", handle.name()), &handle.name(), 50.0)?;

    eprintln!("streaming from {} — q to quit, p pause, r resume, i info, rec/stop record{}", handle.name(), if args.raw { " (raw)" } else { "" });

    // stdin is read on its own thread: it blocks, and the event loop must not.
    let commands = handle.clone();
    tokio::spawn(async move {
        let (tx, mut lines) = tokio::sync::mpsc::channel::<String>(8);
        std::thread::spawn(move || {
            for line in io::stdin().lock().lines().map_while(std::result::Result::ok) {
                if tx.blocking_send(line).is_err() {
                    break;
                }
            }
        });
        while let Some(line) = lines.recv().await {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if line == "q" {
                let _ = commands.disconnect().await;
                std::process::exit(0);
            }
            if let Err(e) = run_command(&commands, line).await {
                eprintln!("command failed: {e:#}");
            }
        }
    });

    let mut seen = Seen::default();
    let began = Instant::now();
    // Rates are per tick rather than cumulative, so they react when the
    // stream pauses or a cable is pulled.
    let mut previous = Seen::default();
    let mut last_tick = Instant::now();
    let mut ticker = tokio::time::interval(Duration::from_secs(1));
    ticker.tick().await; // the first tick is immediate

    loop {
        tokio::select! {
            event = rx.recv() => {
                let Some(event) = event else { break };
                seen.record(&event);
                lsl_push(&lsl, &event);
                if args.raw {
                    out(&raw_json(&event).to_string());
                } else {
                    match &event {
                        G3Event::RecordingStarted(uuid) => eprintln!("● recording started: {uuid}"),
                        G3Event::RecordingStopped(folder) => eprintln!("■ recording stopped: {folder}"),
                        G3Event::Signal { path, body } => eprintln!("{path} {body}"),
                        _ => {}
                    }
                }
                if matches!(event, G3Event::Disconnected) {
                    eprintln!("\ndisconnected");
                    break;
                }
            }
            _ = ticker.tick(), if !args.raw => {
                let interval = last_tick.elapsed().as_secs_f64();
                out(&seen.line_since(&previous, began.elapsed().as_secs_f64(), interval));
                previous = seen.clone();
                last_tick = Instant::now();
            }
        }
    }
    Ok(())
}

/// Print one line of the stream. A reader that has gone away — `| head` —
/// ends the program quietly rather than in a panic about a broken pipe.
fn out(line: &str) {
    let mut stdout = io::stdout().lock();
    if writeln!(stdout, "{line}").and_then(|_| stdout.flush()).is_err() {
        std::process::exit(0);
    }
}

/// One event as one line of JSON, for `--raw`.
fn raw_json(event: &G3Event) -> Value {
    let eye = |e: &tobii::types::EyeData| {
        json!({
            "gazeorigin": e.gaze_origin,
            "gazedirection": e.gaze_direction,
            "pupildiameter": e.pupil_diameter,
        })
    };
    match event {
        G3Event::Gaze(g) => json!({
            "type": "gaze", "timestamp": g.timestamp,
            "gaze2d": g.gaze2d, "gaze3d": g.gaze3d,
            "eyeleft": eye(&g.left), "eyeright": eye(&g.right),
        }),
        G3Event::Imu(s) => json!({
            "type": "imu", "timestamp": s.timestamp,
            "accelerometer": s.accelerometer, "gyroscope": s.gyroscope, "magnetometer": s.magnetometer,
        }),
        G3Event::Event(e) => json!({ "type": "event", "timestamp": e.timestamp, "tag": e.tag, "object": e.object }),
        G3Event::SyncPort(s) => json!({
            "type": "sync-port", "timestamp": s.timestamp, "direction": s.direction, "value": s.value,
        }),
        G3Event::Battery(b) => json!({ "type": "battery", "level": b.level, "remaining-time": b.remaining_time }),
        G3Event::RecordingStarted(uuid) => json!({ "type": "recording-started", "uuid": uuid }),
        G3Event::RecordingStopped(folder) => json!({ "type": "recording-stopped", "folder": folder }),
        G3Event::RecordingAdded(uuid) => json!({ "type": "recording-added", "uuid": uuid }),
        G3Event::RecordingRemoved(uuid) => json!({ "type": "recording-removed", "uuid": uuid }),
        G3Event::SettingChanged { node, property } => {
            json!({ "type": "setting-changed", "node": node, "property": property })
        }
        G3Event::CalibrationMarker(m) => json!({
            "type": "calibration-marker", "timestamp": m.timestamp,
            "position2d": m.position2d, "position3d": m.position3d,
        }),
        G3Event::VideoSync { timestamp, pts, vts } => json!({ "type": "video-sync", "timestamp": timestamp, "pts": pts, "vts": vts }),
        G3Event::NetworkStateChanged { interface, state, reason } => {
            json!({ "type": "network-state", "interface": interface, "state": state, "reason": reason })
        }
        G3Event::FirmwareProgress { upload, upgrade } => {
            json!({ "type": "firmware-progress", "upload": upload, "upgrade": upgrade })
        }
        G3Event::FirmwareCompleted(ok) => json!({ "type": "firmware-completed", "success": ok }),
        G3Event::WebRtcIceCandidate { session, sdp_mline_index, candidate } => json!({
            "type": "webrtc-ice-candidate", "session": session,
            "sdpMLineIndex": sdp_mline_index, "candidate": candidate,
        }),
        G3Event::WebRtcTimedOut(session) => json!({ "type": "webrtc-timed-out", "session": session }),
        G3Event::Signal { path, body } => json!({ "type": "signal", "path": path, "body": body }),
        G3Event::Connected(name) => json!({ "type": "connected", "name": name }),
        G3Event::Disconnected => json!({ "type": "disconnected" }),
    }
}

// ── Glasses 2 ────────────────────────────────────────────────────────────────

async fn g2_connect(args: &Args) -> Result<tobii::g2_client::G2Client> {
    use tobii::g2_client::G2Client;
    match &args.host {
        Some(h) => G2Client::connect_host(h).await,
        None => {
            eprintln!("looking for Glasses 2 units …");
            G2Client::discover_first(Duration::from_secs(args.timeout)).await
        }
    }
}

async fn cmd_g2(args: &Args) -> Result<()> {
    use tobii::g2_client;
    let action = args.target.as_deref().unwrap();
    match action {
        "scan" => {
            let found = g2_client::discover(Duration::from_secs(args.timeout)).await?;
            if found.is_empty() {
                println!("no Glasses 2 unit answered within {} s", args.timeout);
            }
            for d in found {
                println!(
                    "{:<22} {:<14} {:<10} {}{}",
                    d.id,
                    d.name.as_deref().unwrap_or("-"),
                    d.version.as_deref().unwrap_or("?"),
                    d.address,
                    d.ipv4.map(|ip| format!("  ({ip})")).unwrap_or_default()
                );
            }
            Ok(())
        }
        "status" => {
            let g2 = g2_connect(args).await?;
            let st = g2.status().await?;
            if args.raw {
                out(&st.raw.to_string());
                return Ok(());
            }
            println!("{}  {}", st.serial.as_deref().unwrap_or("?"), st.name.as_deref().unwrap_or(""));
            println!("  address     {}", g2.address);
            println!("  firmware    {}", st.version.as_deref().unwrap_or("?"));
            if let Some(l) = st.battery_level {
                println!("  battery     {:.0}%{}", l * 100.0, st.battery_remaining.map(|r| format!(", {} left", duration(r))).unwrap_or_default());
            }
            if let Some(f) = st.storage_free {
                println!("  SD card     {} free", bytes(f));
            }
            println!("  recording   {}", st.recording_state.as_deref().unwrap_or("none"));
            let conf = g2.configuration().await.ok();
            if let Some(conf) = &conf {
                for (k, label) in [("sys_et_freq", "gaze Hz"), ("sys_sc_fps", "scene fps"), ("sys_livectrl_port", "live port")] {
                    if let Some(v) = conf.get(k) {
                        println!("  {label:<11} {v}");
                    }
                }
            }
            let thresholds = conf.as_ref().map(tobii::alerts::Thresholds::from_g2_configuration).unwrap_or_default();
            print_alerts(&tobii::alerts::alerts(&tobii::alerts::UnitHealth::from(&st), &thresholds));
            Ok(())
        }
        "stream" => {
            let g2 = g2_connect(args).await?;
            let (mut rx, _live) = g2.live().await?;
            let serial = g2.status().await.ok().and_then(|s| s.serial).unwrap_or_else(|| g2.address.to_string());
            let rate = g2.configuration().await.ok().and_then(|c| c.get("sys_et_freq").and_then(Value::as_f64)).unwrap_or(50.0);
            let lsl = lsl_outlets(args, &format!("Tobii {serial}"), &serial, rate)?;
            eprintln!("streaming from {} — Ctrl-C to stop", g2.address);
            let until = args.duration.map(|d| tokio::time::Instant::now() + Duration::from_secs_f64(d));
            let (mut gaze, mut valid, mut imu, mut last) = (0u64, 0u64, 0u64, None);
            let mut tick = tokio::time::interval(Duration::from_secs(1));
            loop {
                tokio::select! {
                    e = rx.recv() => {
                        let Some(e) = e else { break };
                        lsl_push(&lsl, &e);
                        if args.raw {
                            out(&raw_json(&e).to_string());
                        }
                        match e {
                            G3Event::Gaze(g) => {
                                gaze += 1;
                                if let Some(p) = g.gaze2d {
                                    valid += 1;
                                    last = Some(p);
                                }
                            }
                            G3Event::Imu(_) => imu += 1,
                            G3Event::Disconnected => break,
                            _ => {}
                        }
                    }
                    _ = tick.tick() => {
                        if !args.raw && gaze + imu > 0 {
                            eprintln!(
                                "gaze {gaze:>6} ({valid} valid)  imu {imu:>6}  {}",
                                last.map(|[x, y]| format!("at ({x:.3}, {y:.3})")).unwrap_or_default()
                            );
                        }
                        if until.is_some_and(|u| tokio::time::Instant::now() >= u) {
                            break;
                        }
                    }
                }
            }
            Ok(())
        }
        "record" => {
            let g2 = g2_connect(args).await?;
            let project = g2.create_project(args.name.as_deref()).await?;
            let participant = g2.create_participant(&project, args.participant.as_deref()).await?;
            eprintln!("calibrating: the wearer looks at the centre of the calibration card …");
            // The unit reports where it sees the card while it calibrates;
            // show it, so the card can be moved into view.
            let watch = match g2.live().await {
                Ok((mut rx, live)) => Some(tokio::spawn(async move {
                    let _live = live;
                    let mut last = Instant::now() - Duration::from_secs(1);
                    while let Some(e) = rx.recv().await {
                        if let G3Event::CalibrationMarker(m) = e {
                            if last.elapsed() >= Duration::from_millis(200) {
                                last = Instant::now();
                                match m.position2d {
                                    Some([x, y]) => eprint!("\r\x1b[K  card at ({x:.2}, {y:.2})"),
                                    None => eprint!("\r\x1b[K  card not in view"),
                                }
                            }
                        }
                    }
                })),
                Err(_) => None,
            };
            let state = g2.calibrate(&participant, Duration::from_secs(30)).await;
            if let Some(w) = watch {
                w.abort();
                eprintln!();
            }
            let state = state?;
            if state != "calibrated" {
                return Err(anyhow!("calibration {state}"));
            }
            let rec = g2.create_recording(&participant, args.name.as_deref()).await?;
            g2.start_recording(&rec).await?;
            match args.duration {
                Some(d) => {
                    eprintln!("recording {rec} for {d} s …");
                    tokio::time::sleep(Duration::from_secs_f64(d)).await;
                }
                None => {
                    eprintln!("recording {rec} — Enter to stop");
                    let mut line = String::new();
                    tokio::task::spawn_blocking(move || std::io::stdin().read_line(&mut line)).await??;
                }
            }
            g2.stop_recording(&rec).await?;
            println!("recording {rec} stopped: {}", g2.recording_status(&rec).await?.get("rec_state").and_then(Value::as_str).unwrap_or("?"));
            Ok(())
        }
        "event" => {
            let tag = args.extra.first().ok_or_else(|| anyhow!("g2 event needs a tag"))?;
            let g2 = g2_connect(args).await?;
            let ets = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_micros() as i64;
            g2.send_event("tobii", tag, ets).await?;
            println!("logged {tag:?}");
            Ok(())
        }
        other => Err(anyhow!("g2 {other}: expected scan, status, stream, record or event")),
    }
}

// ── Analysis ─────────────────────────────────────────────────────────────────

fn ivt_filter(args: &Args) -> tobii::analysis::IvtFilter {
    use tobii::analysis::IvtFilter;
    let mut f = if args.attention { IvtFilter::attention() } else { IvtFilter::default() };
    if let Some(t) = args.threshold {
        f.velocity_threshold = t;
    }
    f
}

fn open_local(args: &Args) -> Result<tobii::formats::Recording> {
    let path = args.target.as_deref().unwrap();
    tobii::formats::Recording::open(path).map_err(|e| anyhow!("{e:#} — analysis reads a recording folder; `tobii download <REC>` fetches one from a unit"))
}

/// One part's gaze and eye movements, with the filter the flags choose
/// (`--i2mc`, `--attention`, `--threshold`) and blinks if `--blinks`.
struct Analysed {
    filter: String,
    gaze: Vec<tobii::types::GazeSample>,
    moves: Vec<tobii::analysis::EyeMovement>,
    blinks: Vec<tobii::analysis::Blink>,
}

fn fixation_filter(args: &Args) -> tobii::analysis::FixationFilter {
    if args.i2mc {
        tobii::analysis::I2mcFilter::default().into()
    } else {
        ivt_filter(args).into()
    }
}

fn analyse(args: &Args, part: &tobii::formats::Part) -> Result<Analysed> {
    use tobii::analysis::{add_blinks, blinks};
    let gaze = part.gaze()?;
    let f = fixation_filter(args);
    let (filter, mut moves) = (f.name(), f.classify(&gaze));
    let found = if args.blinks { blinks(&gaze) } else { vec![] };
    if args.blinks {
        moves = add_blinks(&moves, &found);
    }
    Ok(Analysed { filter, gaze, moves, blinks: found })
}

fn video_size(part: &tobii::formats::Part) -> Option<(u32, u32)> {
    let info = Mp4Info::open(part.video.as_ref()?).ok()?;
    info.tracks.iter().find(|t| t.kind == tobii::mp4::TrackKind::Video).and_then(|t| Some((t.width?, t.height?)))
}

fn aspect(part: &tobii::formats::Part) -> f64 {
    video_size(part).map_or(16.0 / 9.0, |(w, h)| f64::from(w) / f64::from(h))
}

fn parse_aois(args: &Args) -> Result<Vec<tobii::analysis::Aoi>> {
    args.aois.iter().map(|a| tobii::analysis::Aoi::parse(a).map_err(|e| anyhow!("--aoi {a:?}: {e}"))).collect()
}

fn part_out_path(base: &str, i: usize, many: bool) -> String {
    if many {
        base.replace(".tsv", &format!("-{}.tsv", i + 1))
    } else {
        base.to_owned()
    }
}

fn cmd_saccades(args: &Args) -> Result<()> {
    use tobii::analysis::intervals::Stats;
    use tobii::analysis::saccades;
    let rec = open_local(args)?;
    for (i, part) in rec.parts.iter().enumerate() {
        let a = analyse(args, part)?;
        let list = saccades(&a.moves, aspect(part));
        if args.raw {
            for s in &list {
                out(&json!({
                    "part": i + 1, "start": s.start, "end": s.end, "duration": s.duration(), "amplitude": s.amplitude,
                    "direction": s.direction, "from": s.from, "to": s.to, "peak_velocity": s.peak_velocity, "mean_velocity": s.mean_velocity,
                })
                .to_string());
            }
            continue;
        }
        if rec.parts.len() > 1 {
            println!("\nsegment {}", i + 1);
        }
        println!("{} — {}: {} saccades between fixations", rec.name.as_deref().unwrap_or("recording"), a.filter, list.len());
        let st = |f: fn(&tobii::analysis::Saccade) -> f64| Stats::of(&list.iter().map(f).collect::<Vec<_>>());
        for (label, unit, stats) in
            [("amplitude", "°", st(|s| s.amplitude)), ("peak velocity", "°/s", st(|s| s.peak_velocity)), ("duration", "ms", st(|s| s.duration() * 1000.0))]
        {
            if let Some(x) = stats {
                println!(
                    "  {label:<14} mean {:>7.2} {unit}  min {:>7.2}  max {:>7.2}  sd {}",
                    x.mean,
                    x.min,
                    x.max,
                    x.sd.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
            }
        }
        // Directions in eight sectors, 0° to the right, counterclockwise.
        let mut sectors = [0usize; 8];
        for s in &list {
            sectors[(((s.direction + 22.5) % 360.0) / 45.0) as usize] += 1;
        }
        let names = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"];
        let parts: Vec<String> = names.iter().zip(sectors).filter(|(_, n)| *n > 0).map(|(d, n)| format!("{d} {n}")).collect();
        if !parts.is_empty() {
            println!("  direction      {}", parts.join(", "));
        }
    }
    Ok(())
}

fn cmd_blinks(args: &Args) -> Result<()> {
    let rec = open_local(args)?;
    for (i, part) in rec.parts.iter().enumerate() {
        let gaze = part.gaze()?;
        let flags = gaze.iter().any(|g| g.left.blink.is_some() || g.right.blink.is_some());
        let list = tobii::analysis::blinks(&gaze);
        if args.raw {
            for b in &list {
                out(&json!({ "part": i + 1, "start": b.start, "end": b.end, "duration": b.duration() }).to_string());
            }
            continue;
        }
        if rec.parts.len() > 1 {
            println!("\nsegment {}", i + 1);
        }
        let span = gaze.iter().filter_map(|g| g.timestamp).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), t| (a.min(t), b.max(t)));
        let minutes = ((span.1 - span.0) / 60.0).max(1e-9);
        let source = if flags { "the glasses' blink flags" } else { "both eyes lost for 60–500 ms (an estimate: looking away looks the same)" };
        println!("{} blinks, {:.1} a minute — from {source}", list.len(), list.len() as f64 / minutes);
        if let Some(s) = tobii::analysis::intervals::Stats::of(&list.iter().map(|b| b.duration() * 1000.0).collect::<Vec<_>>()) {
            println!("  duration  mean {:.0} ms  min {:.0}  max {:.0}", s.mean, s.min, s.max);
        }
    }
    Ok(())
}

fn cmd_metrics(args: &Args) -> Result<()> {
    use tobii::analysis::{bins, interval_metrics, markers, IntervalMetrics, Toi};
    let aois = parse_aois(args)?;
    let tois: Vec<Toi> = args.tois.iter().map(|t| Toi::parse(t).map_err(|e| anyhow!("--toi {t:?}: {e}"))).collect::<Result<_>>()?;
    let rec = open_local(args)?;
    let many = rec.parts.len() > 1;
    for (i, part) in rec.parts.iter().enumerate() {
        let a = analyse(args, part)?;
        let (events, sync) = part.events()?;
        let marks = markers(&events, &sync);
        let duration = a.gaze.iter().filter_map(|g| g.timestamp).fold(rec.duration.unwrap_or(0.0), f64::max);
        let tois = if tois.is_empty() { vec![Toi::whole(duration)] } else { tois.clone() };
        let mut intervals: Vec<_> = tois.iter().flat_map(|t| t.intervals(&marks, duration)).collect();
        if let Some(b) = args.bin {
            intervals = bins(&intervals, b);
        }
        let pupil = tobii::analysis::SignalFilter::default().pupil(&a.gaze);
        let metrics = interval_metrics(&intervals, &a.moves, &aois, aspect(part), Some(&pupil));
        let o2 = |v: Option<f64>| v.map(|v| format!("{v:.3}")).unwrap_or_default();
        let row = |m: &IntervalMetrics| -> Vec<String> {
            let amp = m.amplitude();
            let pv = m.peak_velocity();
            let first = m.first_saccade();
            vec![
                m.interval.toi.clone(),
                m.interval.index.to_string(),
                m.interval.bin.map(|b| b.to_string()).unwrap_or_default(),
                format!("{:.3}", m.interval.start),
                format!("{:.3}", m.interval.duration()),
                m.fixation_count.to_string(),
                format!("{:.3}", m.total_fixation_duration),
                o2(m.average_fixation_duration()),
                o2(m.fixation_pupil_diameter),
                m.saccades.len().to_string(),
                o2(amp.map(|s| s.mean)),
                o2(amp.map(|s| s.total)),
                o2(pv.map(|s| s.mean)),
                o2(pv.map(|s| s.max)),
                o2(m.time_to_first_saccade),
                o2(first.map(|s| s.amplitude)),
                o2(first.map(|s| s.direction)),
                m.blink_count.to_string(),
                format!("{:.3}", m.total_blink_duration),
            ]
        };
        let header = [
            "TOI",
            "Interval",
            "Bin",
            "Start [s]",
            "Duration [s]",
            "Fixations",
            "Total fixation duration [s]",
            "Average fixation duration [s]",
            "Fixation pupil diameter [mm]",
            "Saccades",
            "Average saccade amplitude [°]",
            "Total saccade amplitude [°]",
            "Average peak velocity [°/s]",
            "Maximum peak velocity [°/s]",
            "Time to first saccade [s]",
            "First saccade amplitude [°]",
            "First saccade direction [°]",
            "Blinks",
            "Total blink duration [s]",
        ];
        let aoi_header = [
            "Time to first fixation [s]",
            "Fixations",
            "Total fixation duration [s]",
            "Visits",
            "Total visit duration [s]",
            "Glances",
            "Total glance duration [s]",
            "Pupil diameter [mm]",
        ];
        let aoi_row = |m: &tobii::analysis::AoiMetrics| -> Vec<String> {
            vec![
                o2(m.time_to_first_fixation),
                m.fixation_count.to_string(),
                format!("{:.3}", m.total_fixation_duration),
                m.visit_count.to_string(),
                format!("{:.3}", m.total_visit_duration),
                m.glance_count().to_string(),
                format!("{:.3}", m.total_glance_duration()),
                o2(m.average_pupil_diameter),
            ]
        };
        if args.raw {
            for m in &metrics {
                let mut j = serde_json::Map::new();
                j.insert("part".into(), json!(i + 1));
                for (h, v) in header.iter().zip(row(m)) {
                    j.insert((*h).into(), json!(v));
                }
                for am in &m.aois {
                    for (h, v) in aoi_header.iter().zip(aoi_row(am)) {
                        j.insert(format!("{h} [{}]", am.name), json!(v));
                    }
                }
                out(&Value::Object(j).to_string());
            }
            continue;
        }
        if let Some(base) = &args.out {
            let path = part_out_path(base, i, many);
            let mut f = std::io::BufWriter::new(std::fs::File::create(&path).map_err(|e| anyhow!("creating {path}: {e}"))?);
            let mut cols: Vec<String> = header.iter().map(std::string::ToString::to_string).collect();
            for a in &aois {
                cols.extend(aoi_header.iter().map(|h| format!("{} [{h}]", a.name)));
            }
            use std::io::Write as _;
            writeln!(f, "{}", cols.join("\t"))?;
            for m in &metrics {
                let mut cells = row(m);
                for am in &m.aois {
                    cells.extend(aoi_row(am));
                }
                writeln!(f, "{}", cells.join("\t"))?;
            }
            f.flush()?;
            println!("{path} — {} intervals, {} AOIs ({})", metrics.len(), aois.len(), a.filter);
            continue;
        }
        if many {
            println!("\nsegment {}", i + 1);
        }
        println!("{} — {}, {} intervals", rec.name.as_deref().unwrap_or("recording"), a.filter, metrics.len());
        for m in &metrics {
            let iv = &m.interval;
            let bin = iv.bin.map(|b| format!(" bin {b}")).unwrap_or_default();
            println!("\n{} #{}{bin}  {:.2}–{:.2} s", iv.toi, iv.index, iv.start, iv.end);
            println!(
                "  fixations {:>4}  {:>7.2} s  mean {:>4.0} ms  pupil {}",
                m.fixation_count,
                m.total_fixation_duration,
                m.average_fixation_duration().unwrap_or(0.0) * 1000.0,
                m.fixation_pupil_diameter.map(|p| format!("{p:.2} mm")).unwrap_or_else(|| "-".into())
            );
            if let Some(amp) = m.amplitude() {
                println!(
                    "  saccades  {:>4}  amplitude mean {:.1}° total {:.1}°  peak velocity max {:.0} °/s",
                    m.saccades.len(),
                    amp.mean,
                    amp.total,
                    m.peak_velocity().map_or(0.0, |p| p.max)
                );
            }
            if m.blink_count > 0 {
                println!("  blinks    {:>4}  {:>7.2} s", m.blink_count, m.total_blink_duration);
            }
            for am in &m.aois {
                println!(
                    "  {:<14} TTFF {:>7}  fix {:>3}  {:>6.2} s  visits {:>3}  glances {:>3}  {:>6.2} s",
                    am.name,
                    am.time_to_first_fixation.map(|v| format!("{v:.2} s")).unwrap_or_else(|| "-".into()),
                    am.fixation_count,
                    am.total_fixation_duration,
                    am.visit_count,
                    am.glance_count(),
                    am.total_glance_duration()
                );
            }
        }
        if intervals.is_empty() {
            println!(
                "  no intervals — {} markers in the recording: {}",
                marks.len(),
                marks.iter().take(8).map(tobii::analysis::Marker::label).collect::<Vec<_>>().join(", ")
            );
        }
    }
    Ok(())
}

fn cmd_event_export(args: &Args) -> Result<()> {
    use tobii::analysis::{write_events_tsv, ExportInfo};
    let aois = parse_aois(args)?;
    let rec = open_local(args)?;
    let base = args.out.clone().unwrap_or_else(|| format!("{}-events.tsv", rec.name.as_deref().unwrap_or("recording")));
    let many = rec.parts.len() > 1;
    for (i, part) in rec.parts.iter().enumerate() {
        let path = part_out_path(&base, i, many);
        let a = analyse(args, part)?;
        let info = ExportInfo {
            recording_name: rec.name.clone().unwrap_or_default(),
            participant_name: args.participant.clone().unwrap_or_default(),
            video_size: video_size(part),
            filter_name: Some(a.filter.clone()),
        };
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).map_err(|e| anyhow!("creating {path}: {e}"))?);
        write_events_tsv(&mut f, &info, &a.moves, &aois)?;
        std::io::Write::flush(&mut f)?;
        println!("{path} — {} eye movements, {} blinks ({})", a.moves.len(), a.blinks.len(), a.filter);
    }
    Ok(())
}

fn scenario(args: &Args) -> tobii::synth::Scenario {
    let mut s = tobii::synth::Scenario::default();
    if let Some(d) = args.duration {
        s.duration = d;
    }
    if let Some(seed) = args.seed {
        s.seed = seed;
    }
    if let Some(n) = args.noise {
        s.noise = n;
    }
    s
}

fn write_synthetic(synth: &tobii::synth::Synthetic, model: &str, dir: &std::path::Path) -> Result<std::path::PathBuf> {
    match model {
        "g3" | "glasses3" => synth.write_glasses3(dir),
        "g2" | "glasses2" => synth.write_glasses2(dir),
        "gx" | "glassesx" => synth.write_glassesx(dir),
        other => Err(anyhow!("--model {other:?}: g3, g2 or gx")),
    }
}

fn cmd_synth(args: &Args) -> Result<()> {
    let dir = std::path::PathBuf::from(args.target.as_deref().unwrap());
    let synth = scenario(args).generate();
    let model = args.model.as_deref().unwrap_or("g3");
    let rec = write_synthetic(&synth, model, &dir)?;
    let t = &synth.truth;
    println!(
        "{} — {:.0} s at {:.0} Hz: {} fixations, {} saccades, {} blinks, {} trials; the answer in {}",
        rec.display(),
        synth.scenario.duration,
        synth.scenario.rate,
        t.fixations.len(),
        t.saccades.len(),
        t.blinks.len(),
        t.trials.len(),
        rec.join("truth.json").display()
    );
    Ok(())
}

fn cmd_validate(args: &Args) -> Result<()> {
    use tobii::analysis::{add_blinks, blinks, saccades, FixationFilter, I2mcFilter, IvtFilter};
    use tobii::synth::compare;
    let base = scenario(args);
    let scratch = std::env::temp_dir().join(format!("tobii-validate-{}", std::process::id()));
    let mut rows = Vec::new();
    for noise in [base.noise, base.noise * 4.0] {
        let synth = tobii::synth::Scenario { noise, ..base.clone() }.generate();
        for model in ["g3", "g2", "gx"] {
            let dir = scratch.join(format!("{model}-{noise}"));
            let _ = std::fs::remove_dir_all(&dir);
            let rec = tobii::formats::Recording::open(write_synthetic(&synth, model, &dir)?)?;
            let gaze = rec.parts[0].gaze()?;
            for filter in [FixationFilter::from(IvtFilter::default()), FixationFilter::from(I2mcFilter::default())] {
                let found = blinks(&gaze);
                let moves = add_blinks(&filter.classify(&gaze), &found);
                let r = compare(&synth.truth, &moves, &found, &saccades(&moves, 16.0 / 9.0));
                if args.raw {
                    let mut j = serde_json::to_value(&r)?;
                    j["model"] = json!(model);
                    j["noise"] = json!(noise);
                    j["filter"] = json!(filter.name());
                    out(&j.to_string());
                }
                rows.push((model, noise, filter.name(), r));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&scratch);
    if args.raw {
        return Ok(());
    }
    println!("{:.0} s at {:.0} Hz, seed {}; noise in degrees", base.duration, base.rate, base.seed);
    println!(
        "{:<5} {:>5} {:<24} {:>6} {:>6} {:>11} {:>8} {:>9} {:>8} {:>7} {:>11}",
        "model", "noise", "filter", "acc", "κ", "fixations", "edge ms", "saccades", "amp °", "dir °", "blinks"
    );
    for (model, noise, filter, r) in rows {
        println!(
            "{:<5} {:>5.2} {:<24} {:>6.3} {:>6.3} {:>5}/{:<5} {:>8.1} {:>4}/{:<4} {:>8.2} {:>7.2} {:>5.0}%/{:<4.0}%",
            model,
            noise,
            filter,
            r.accuracy,
            r.kappa,
            r.fixations_matched,
            r.fixations_true,
            (r.onset_error + r.offset_error) * 500.0,
            r.saccades_matched,
            r.saccades_true,
            r.amplitude_error,
            r.direction_error,
            r.blink_recall * 100.0,
            r.blink_precision * 100.0
        );
    }
    println!("\nfixations: true ones found (over half covered); edge: mean start/end error; blinks: recall/precision");
    Ok(())
}

fn cmd_fixations(args: &Args) -> Result<()> {
    use tobii::analysis::MovementKind;
    let rec = open_local(args)?;
    for (i, part) in rec.parts.iter().enumerate() {
        let a = analyse(args, part)?;
        let moves = a.moves;
        if args.raw {
            for m in &moves {
                let mut j = json!({
                    "type": m.kind.name(), "start": m.start, "end": m.end, "duration": m.duration(),
                    "point": m.point, "mean_velocity": m.mean_velocity, "peak_velocity": m.peak_velocity,
                    "valid_samples": m.valid_samples, "pupil_diameter": m.pupil_diameter,
                });
                if rec.parts.len() > 1 {
                    j["part"] = json!(i + 1);
                }
                out(&j.to_string());
            }
            continue;
        }
        if rec.parts.len() > 1 {
            println!("\nsegment {}", i + 1);
        }
        println!("{} — {}", rec.name.as_deref().unwrap_or("recording"), a.filter);
        let total: f64 = moves.iter().map(tobii::analysis::EyeMovement::duration).sum();
        let kinds = [MovementKind::Fixation, MovementKind::Saccade, MovementKind::Blink, MovementKind::Unclassified, MovementKind::EyesNotFound];
        for kind in kinds.into_iter().filter(|k| *k != MovementKind::Blink || args.blinks) {
            let of: Vec<_> = moves.iter().filter(|m| m.kind == kind).collect();
            // `+ 0.0`: an empty float sum is -0.0.
            let time: f64 = of.iter().map(|m| m.duration()).sum::<f64>() + 0.0;
            let mean = if of.is_empty() { 0.0 } else { time / of.len() as f64 };
            println!(
                "  {:<13} {:>6}  {:>8.2} s  {:>5.1}%  mean {:>4.0} ms",
                kind.name(),
                of.len(),
                time,
                if total > 0.0 { 100.0 * time / total } else { 0.0 },
                mean * 1000.0
            );
        }
        let fix: Vec<_> = moves.iter().filter(|m| m.is_fixation() && m.pupil_diameter.is_some()).collect();
        let n: usize = fix.iter().map(|m| m.pupil_samples).sum();
        if n > 0 {
            let mean = fix.iter().map(|m| m.pupil_diameter.unwrap() * m.pupil_samples as f64).sum::<f64>() / n as f64;
            println!("  pupil during fixations {mean:.2} mm");
        }
    }
    Ok(())
}

fn cmd_data_export(args: &Args) -> Result<()> {
    use tobii::analysis::{write_tsv, ExportInfo};
    let rec = open_local(args)?;
    let base = args.out.clone().unwrap_or_else(|| format!("{}.tsv", rec.name.as_deref().unwrap_or("recording")));
    let many = rec.parts.len() > 1;
    for (i, part) in rec.parts.iter().enumerate() {
        let out_path = part_out_path(&base, i, many);
        let a = analyse(args, part)?;
        let imu = part.imu()?;
        let (events, _) = part.events()?;
        let info = ExportInfo {
            recording_name: rec.name.clone().unwrap_or_default(),
            participant_name: args.participant.clone().unwrap_or_default(),
            video_size: video_size(part),
            filter_name: Some(a.filter.clone()),
        };
        let mut file = std::io::BufWriter::new(std::fs::File::create(&out_path).map_err(|e| anyhow!("creating {out_path}: {e}"))?);
        write_tsv(&mut file, &info, &a.gaze, &imu, &events, &a.moves)?;
        std::io::Write::flush(&mut file)?;
        println!("{out_path} — {} gaze, {} IMU, {} events, {} eye movements", a.gaze.len(), imu.len(), events.len(), a.moves.len());
    }
    Ok(())
}

fn cmd_aoi(args: &Args) -> Result<()> {
    use tobii::analysis::aoi_metrics;
    if args.aois.is_empty() {
        return Err(anyhow!("aoi needs at least one --aoi name:x0,y0,x1,y1"));
    }
    let aois = parse_aois(args)?;
    let rec = open_local(args)?;
    for (i, part) in rec.parts.iter().enumerate() {
        let moves = analyse(args, part)?.moves;
        let metrics = aoi_metrics(&aois, &moves, 0.0);
        if args.raw {
            for m in &metrics {
                out(&json!({
                    "aoi": m.name, "part": i + 1, "time_to_first_fixation": m.time_to_first_fixation,
                    "first_fixation_duration": m.first_fixation_duration, "fixation_count": m.fixation_count,
                    "total_fixation_duration": m.total_fixation_duration, "average_fixation_duration": m.average_fixation_duration(),
                    "visit_count": m.visit_count, "total_visit_duration": m.total_visit_duration, "average_visit_duration": m.average_visit_duration(),
                    "glance_count": m.glance_count(), "total_glance_duration": m.total_glance_duration(),
                    "first_glance_duration": m.first_glance_duration(), "average_pupil_diameter": m.average_pupil_diameter,
                })
                .to_string());
            }
            continue;
        }
        if rec.parts.len() > 1 {
            println!("\nsegment {}", i + 1);
        }
        println!(
            "{:<16} {:>8} {:>8} {:>5} {:>8} {:>6} {:>8} {:>7} {:>8} {:>7}",
            "AOI", "TTFF s", "first s", "fix", "fix s", "visits", "visit s", "glances", "glance s", "pupil"
        );
        for m in metrics {
            let o = |v: Option<f64>| v.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into());
            println!(
                "{:<16} {:>8} {:>8} {:>5} {:>8.3} {:>6} {:>8.3} {:>7} {:>8.3} {:>7}",
                m.name,
                o(m.time_to_first_fixation),
                o(m.first_fixation_duration),
                m.fixation_count,
                m.total_fixation_duration,
                m.visit_count,
                m.total_visit_duration,
                m.glance_count(),
                m.total_glance_duration(),
                m.average_pupil_diameter.map(|p| format!("{p:.2}")).unwrap_or_else(|| "-".into()),
            );
        }
    }
    Ok(())
}

#[cfg(not(feature = "mapping"))]
fn cmd_map(_: &Args) -> Result<()> {
    Err(anyhow!("map needs the `mapping` feature: cargo run --features mapping -- map …"))
}

#[cfg(feature = "mapping")]
fn cmd_map(args: &Args) -> Result<()> {
    use tobii::analysis::{aoi_metrics, Aoi};
    use tobii::mapping::{coverage, heatmap_png, map_gaze, map_movements, map_video, on_reference, MapperOptions, Reference};
    let rec = open_local(args)?;
    let index = args.segment.unwrap_or(1) - 1;
    let part = rec.parts.get(index).ok_or_else(|| anyhow!("the recording has {} segment(s)", rec.parts.len()))?;
    let video = part.video.clone().ok_or_else(|| anyhow!("no scene video"))?;
    let spec = args.reference.as_deref().ok_or_else(|| anyhow!("map needs --reference <IMAGE> | snapshot | <SECONDS>s"))?;
    let reference = if spec == "snapshot" {
        let local = tobii::files::LocalRecording::open(&rec.dir).map_err(|_| anyhow!("--reference snapshot: only Glasses 3 recordings have snapshots"))?;
        let snap = local.index.snapshots.first().ok_or_else(|| anyhow!("the recording has no snapshot"))?;
        eprintln!("reference: snapshot {}", snap.file);
        Reference::open(local.path(&snap.file))?
    } else if let Some(t) = spec.strip_suffix('s').and_then(|t| t.parse::<f64>().ok()) {
        eprintln!("reference: the video at {t:.2} s");
        Reference::from_video(&video, t)?
    } else {
        Reference::open(spec)?
    };
    eprintln!("reference {}×{}, {} features; matching the video …", reference.width, reference.height, reference.feature_count());
    let started = Instant::now();
    let frames = map_video(&video, &reference, &MapperOptions::default(), |done, total| {
        if done % 25 == 0 {
            eprint!("\r\x1b[K  {done}/{total} frames");
        }
    })?;
    eprintln!("\r\x1b[K  {} frames in {:.1} s, {:.0}% mapped", frames.len(), started.elapsed().as_secs_f64(), coverage(&frames) * 100.0);

    let gaze = part.gaze()?;
    let mapped = map_gaze(&frames, &gaze);
    let movements = ivt_filter(args).classify(&gaze);
    let mapped_moves = map_movements(&frames, &movements, &gaze);
    let fixations: Vec<_> = mapped_moves.iter().filter(|m| m.is_fixation()).collect();
    let on = fixations.iter().filter(|m| m.point.is_some_and(on_reference)).count();
    println!(
        "{} gaze samples, {} mapped; {} fixations, {} mapped onto the reference",
        gaze.len(),
        mapped.iter().filter(|m| m.is_some()).count(),
        fixations.len(),
        on
    );

    if !args.aois.is_empty() {
        let aois: Vec<Aoi> = args.aois.iter().map(|a| Aoi::parse(a).map_err(|e| anyhow!("--aoi {a:?}: {e}"))).collect::<Result<_>>()?;
        println!("\nAOIs on the reference (normalised reference coordinates)");
        println!("{:<16} {:>10} {:>10} {:>6} {:>10} {:>6} {:>10}", "AOI", "TTFF s", "first s", "fix", "fix s", "visits", "visit s");
        for m in aoi_metrics(&aois, &mapped_moves, 0.0) {
            let o = |v: Option<f64>| v.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into());
            println!(
                "{:<16} {:>10} {:>10} {:>6} {:>10.3} {:>6} {:>10.3}",
                m.name,
                o(m.time_to_first_fixation),
                o(m.first_fixation_duration),
                m.fixation_count,
                m.total_fixation_duration,
                m.visit_count,
                m.total_visit_duration
            );
        }
    }
    if let Some(png) = &args.heatmap {
        let fix: Vec<_> = mapped_moves.iter().filter(|m| m.is_fixation()).cloned().collect();
        heatmap_png(&reference, &fix, png)?;
        println!("{png} — heatmap of the mapped fixations on the reference");
    }
    if let Some(path) = &args.out {
        use std::io::Write as _;
        let (rw, rh) = (f64::from(reference.width), f64::from(reference.height));
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| anyhow!("creating {path}: {e}"))?);
        writeln!(f, "Recording timestamp [μs]\tGaze point X [MCS norm]\tGaze point Y [MCS norm]\tMapped gaze point X [px]\tMapped gaze point Y [px]\tOn reference\tEye movement type\tMapped fixation point X [px]\tMapped fixation point Y [px]")?;
        let mut at = 0usize;
        for (g, m) in gaze.iter().zip(&mapped) {
            let Some(t) = g.timestamp else { continue };
            while at + 1 < mapped_moves.len() && mapped_moves[at].end <= t {
                at += 1;
            }
            let mv = mapped_moves.get(at).filter(|m| t >= m.start && t < m.end);
            let c = |v: Option<f64>| v.map(|v| format!("{v:.3}")).unwrap_or_default();
            writeln!(
                f,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                (t * 1e6).round() as i64,
                c(g.gaze2d.map(|p| p[0])),
                c(g.gaze2d.map(|p| p[1])),
                c(m.map(|p| p[0] * rw)),
                c(m.map(|p| p[1] * rh)),
                m.map(|p| if on_reference(p) { "1" } else { "0" }).unwrap_or(""),
                mv.map(|m| m.kind.name()).unwrap_or(""),
                c(mv.filter(|m| m.is_fixation()).and_then(|m| m.point).map(|p| p[0] * rw)),
                c(mv.filter(|m| m.is_fixation()).and_then(|m| m.point).map(|p| p[1] * rh)),
            )?;
        }
        f.flush()?;
        println!("{path} — mapped gaze, one row per sample");
    }
    Ok(())
}

/// Called from `main.rs`, which is the binary's entry point; this is the body.
#[tokio::main]
pub async fn run() -> Result<()> {
    // Quiet by default: this program prints its own status.
    // `RUST_LOG=tobii=info` brings the library's logs back.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    let args = parse_args()?;
    match args.command {
        Command::Scan => cmd_scan(&args).await,
        Command::Info => cmd_info(&args).await,
        Command::Stream => cmd_stream(&args).await,
        Command::Recordings => cmd_recordings(&args).await,
        Command::Recording => cmd_recording(&args).await,
        Command::Download => cmd_download(&args).await,
        Command::Delete => cmd_delete(&args).await,
        Command::Settings => cmd_settings(&args).await,
        Command::Record => cmd_record(&args).await,
        Command::Parse => cmd_parse(&args),
        Command::Export => cmd_export(&args).await,
        Command::Events => cmd_events(&args).await,
        Command::Mark => cmd_mark(&args).await,
        Command::Templates => cmd_templates(&args),
        Command::Network => cmd_network(&args).await,
        Command::Time => cmd_time(&args).await,
        Command::Selftest => cmd_selftest(&args).await,
        Command::Firmware => cmd_firmware(&args).await,
        Command::G2 => cmd_g2(&args).await,
        Command::Fixations => cmd_fixations(&args),
        Command::DataExport => cmd_data_export(&args),
        Command::AoiMetrics => cmd_aoi(&args),
        Command::Saccades => cmd_saccades(&args),
        Command::Blinks => cmd_blinks(&args),
        Command::Metrics => cmd_metrics(&args),
        Command::EventExport => cmd_event_export(&args),
        Command::Synth => cmd_synth(&args),
        Command::Validate => cmd_validate(&args),
        Command::Map => cmd_map(&args),
    }
}

#[cfg(test)]
mod tests {
    use super::short_id;

    #[test]
    fn short_ids_are_unique() {
        let all = ["5a5c3d2e-0000-4000-8000-000000000001", "5a5c3d2e-0000-4000-8000-000000000002", "9f00aa11-1111"];
        assert_eq!(short_id(all[0], &all), "5a5c3d2e-0000-4000-8000-000000000001");
        assert_eq!(short_id(all[2], &all), "9f00aa11");
    }
}
