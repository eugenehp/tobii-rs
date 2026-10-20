# tobii

[![crates.io](https://img.shields.io/crates/v/tobii.svg)](https://crates.io/crates/tobii)
[![docs.rs](https://docs.rs/tobii/badge.svg)](https://docs.rs/tobii)

**Tobii Pro Glasses** wearable eye trackers in pure Rust: control a
**Glasses 3** or **Glasses 2** unit, stream live gaze, IMU and scene video,
manage and download recordings, read recordings of **Glasses 2, 3 and X**,
and analyse them — fixations (I-VT, I2MC), saccades, blinks, pupil, areas
and times of interest, gaze mapped onto a reference image — with tables,
heatmaps and video export.

A library, a CLI (`tobii`) and a terminal UI (`tobii-tui`). No native
dependencies: video codecs are [threers](https://crates.io/crates/threers),
computer vision [opencv-no-c](https://crates.io/crates/opencv-no-c), Lab
Streaming Layer [rlsl](https://crates.io/crates/rlsl).

```shell
cargo install tobii                    # the CLI and the TUI

tobii scan                             # what is on the network
tobii info                             # what is this unit, what does it stream
tobii                                  # stream (summary once a second)
tobii-tui                              # live gaze map, eyes, IMU and video
tobii-tui --simulate                   # the same, against a built-in mock unit
tobii-tui --open rec/                  # replay any model's recording, no unit
tobii-tui --g2 192.168.71.50           # a Glasses 2 unit: live gaze and video

tobii settings --mode video            # gaze burned into recorded video
tobii record --name P07                # record to the SD card until Enter
tobii download latest --out .          # copy a recording off the card
tobii parse ./20261019T101500Z         # read it: gaze, IMU, events, video, metadata
tobii export latest --out g.mp4        # the scene video with the gaze point drawn in
tobii fixations ./20261019T101500Z     # fixations, saccades, blinks
tobii validate                         # the analysis scored on synthetic recordings
```

## Contents

* [Gaze heatmap](#gaze-heatmap) · [Analysis](#analysis) ·
  [Mapping onto a reference image](#mapping-onto-a-reference-image) ·
  [Validation](#validation)
* [Glasses 2 and Glasses X](#glasses-2-and-glasses-x) · [Features](#features)
* [How the glasses talk](#how-the-glasses-talk) · [Library](#library) ·
  [CLI](#cli) · [Lab Streaming Layer](#lab-streaming-layer) · [TUI](#tui) ·
  [Networks](#networks)
* [Cargo features](#cargo-features) · [Status and limits](#status-and-limits) ·
  [Project layout](#project-layout)

## Gaze heatmap

`cargo run --release --example heatmap` draws where the wearer looked over a
recording's scene video and writes it to MP4. Green is a glance and red a long
look; the white ring is the gaze point at that moment.

**Video:** looks fade over the last three seconds (`--window 3`, the default).

<video src="docs/heatmap.mp4" width="640" controls autoplay loop muted playsinline>
  <a href="docs/heatmap.mp4"><img src="docs/heatmap.gif" width="640" alt="Animated gaze heatmap over the scene video: patches of green, warming to orange and red where the wearer looked longest, fading after a few seconds, with the current gaze point as a white ring."></a>
</video>

[docs/heatmap.mp4](docs/heatmap.mp4) (H.264, encoded by tobii itself)

**Image:** the whole recording at once (`--window 0`), scaled so that red is
the place looked at most.

<img src="docs/heatmap.png" width="640" alt="Gaze heatmap of a whole recording: six patches where the wearer looked, red at the centre of the most-viewed ones, fading to green at their edges.">

Both are from the mock unit (`cargo run --example mock_g3`), so the scene is
its synthetic gradient and moving square rather than a camera's picture. The
drawing is a callback to `video::export_with`, so any other overlay plugs in
the same way.

## Analysis

Fixations, blinks, saccades, areas of interest, times of interest and tables,
from any model's recording (`analysis/`):

```shell
tobii fixations rec/                    # Tobii I-VT: fixations, saccades, gaps
tobii fixations rec/ --attention --raw  # the Attention preset, one JSON line each
tobii fixations rec/ --i2mc --blinks    # I2MC for noisy data; blinks among the movements
tobii saccades rec/                     # amplitude, direction, peak velocity
tobii blinks rec/
tobii aoi rec/ --aoi screen:0.3,0.2,0.7,0.6 --aoi door:poly:0.8,0,1,0,1,1,0.8,1@10-40
tobii metrics rec/ --toi trial:tag:start..tag:stop --toi ttl:sync-in:1..+2 \
    --aoi screen:0.3,0.2,0.7,0.6 --bin 5 --out metrics.tsv
tobii data-export rec/ --out rec.tsv --participant P07
tobii event-export rec/ --blinks --aoi screen:0.3,0.2,0.7,0.6 --out events.tsv
cargo run --release --example heatmap -- rec/ heat.mp4 --fixations --window 0
```

```rust
use tobii::analysis::{add_blinks, aoi_metrics, blinks, interval_metrics, markers, saccades, Aoi, FixationFilter, IvtFilter, I2mcFilter, SignalFilter, Toi};
use tobii::formats::Recording;

let rec = Recording::open("rec")?;
let part = &rec.parts[0];
let gaze = part.gaze()?;
let filter: FixationFilter = IvtFilter::default().into();      // or IvtFilter::attention(), I2mcFilter::default()
let movements = add_blinks(&filter.classify(&gaze), &blinks(&gaze));
let screen = Aoi::rect("screen", [0.3, 0.2, 0.7, 0.6]);
let metrics = aoi_metrics(&[screen.clone()], &movements, 0.0);  // fixations, visits, glances, pupil
let amplitudes: Vec<f64> = saccades(&movements, 16.0 / 9.0).iter().map(|s| s.amplitude).collect();
let (events, sync) = part.events()?;
let trials = Toi::parse("trial:tag:start..tag:stop")?.intervals(&markers(&events, &sync), 60.0);
let pupil = SignalFilter::default().pupil(&gaze);
let per_trial = interval_metrics(&trials, &movements, &[screen], 16.0 / 9.0, Some(&pupil));
let start = part.start_unix();                                   // wall-clock time of t = 0
```

* **The I-VT filter** (`IvtFilter`, Olsen 2012) with its standard
  defaults: eyes averaged, a 20 ms velocity window, 30 °/s threshold (100
  for *Attention*), fixations within 75 ms and 0.5° merged, ones under 60 ms
  discarded. Gap fill-in (every missing sample within 75 ms of the last
  valid one), moving-median or moving-average noise reduction and
  *reclassify as saccade* are there, off by default. For glasses the gaze
  direction is the 3D gaze point's, from the scene camera.
* **I2MC** (`I2mcFilter`, Hessels et al. 2017), for noisy data: two-means
  clustering in 200 ms windows at 1×, 2×, 5× (and 10×) downsampling; a
  sample is a fixation while its weight stays under the mean plus two
  standard deviations. Windows skip around missing data; k-means starts
  from a fixed seed, so results are the same every run. Gap fill-in and a
  3-sample moving average are on by default.
* **Blinks** (`analysis::blinks`). `BlinkDetector` finds them in an
  eye-openness signal — Nyström et al.'s valleys confirmed by lid velocity
  (Savitzky–Golay smoothing, median absolute deviation thresholds, merged
  within 100 ms, 30 ms minimum), or a 2 mm threshold. Tobii glasses don't
  record eye openness, so for their recordings blinks come from Glasses X's
  own blink flags, or for Glasses 2 and 3 from both eyes being lost for
  60–500 ms — an estimate: a look away or slipping glasses looks the same.
  `add_blinks` cuts the eye movements a blink overlaps.
* **Saccades** between two fixations: amplitude (the angle between the
  fixations' gaze directions), direction (counterclockwise from the right,
  in the picture), peak and mean velocity.
* **Pupil**: each movement's mean diameter through the default pupil filter
  (gap fill-in 80 ms, 5-sample moving median, eyes averaged);
  `analysis::filters` has the rest — moving average, Savitzky–Golay, the
  eye-openness presets.
* **AOIs** are shapes in normalised video coordinates, optionally active
  for a time range — what suits a screen or object that stays put in the
  picture (on a moving scene, map onto a reference image first; see below).
  Metrics: time to first fixation, first fixation duration, fixation count
  and duration, visits, glances (a visit and the saccade into it), mean
  pupil diameter.
* **Times of interest** (`Toi`): spans, or intervals between markers —
  events (by tag or type) and sync-port TTL changes, with offsets, or of
  fixed length — optionally cut into bins. `metrics` reports fixations,
  saccade amplitude and velocity, time to first saccade, blinks, pupil and
  every AOI per interval.
* **Tables**: `data-export` writes one row per sample per sensor with named,
  unit-tagged columns (`Recording timestamp [μs]`, `Gaze point X [MCS px]`,
  `Gyro X [°/s]`, `Eye movement type` = `Fixation` / `Saccade` / `Blink` /
  `Unclassified` / `EyesNotFound`, …). `event-export` writes one row per eye
  movement with its pupil, saccade amplitude and direction, the AOIs a
  saccade leaves and enters, and per-AOI hits.
* **Wall-clock time**: `Part::start_unix` — Glasses 2 from the unit's own
  wall-clock records, others from the recording's start time.

### Mapping onto a reference image

The scene camera moves with the head, so a gaze point in the video is where
in the *picture* the wearer looked. Mapped onto a reference image — a
poster, a shelf, a page, a screen — it is where on the *thing*:

```shell
tobii map rec/ --reference poster.jpg \
    --aoi logo:0.1,0.1,0.4,0.3 --heatmap poster-heat.png --out mapped.tsv
tobii map rec/ --reference snapshot   # the recording's own snapshot
tobii map rec/ --reference 12.5s      # a frame of the video
```

Each frame is matched against the reference — ORB features at several
scales, a ratio test, a RANSAC homography — and gaze is carried through it;
fixations map to the mean of their samples; AOIs, metrics and the heatmap
are then in the reference's coordinates. It works on any model's recording,
in parallel over frames (`mapping.rs`, the `mapping` feature). On a
synthetic recording with the answer known — a textured reference moving,
turning, scaling and tilting through the scene — every frame maps and gaze
lands within 0.2 % of the reference's size (`tests/mapping.rs`).

It needs a reference with texture (print, labels, packaging — not a blank
wall), assumes it is flat, and leaves frames unmapped (motion blur, the
thing out of view) rather than guessing.

### Validation

`synth` makes recordings whose answer is known: fixations at random targets
across the camera's field of view, saccades timed by the main sequence with
a smooth velocity profile, blinks, angular noise, a pupil that changes
between trials, trial events and TTL pulses. They are written in any
model's format, with a `truth.json` beside them:

```shell
tobii synth synthetic/ --model g3 --duration 120 --seed 4 --noise 0.3
tobii validate                    # every format, I-VT and I2MC, low and high noise
```

```text
60 s at 50 Hz, seed 1; noise in degrees
model noise filter                      acc      κ   fixations  edge ms  saccades    amp °   dir °      blinks
g3     0.15 Tobii I-VT (Fixation)     0.964  0.869   116/116        9.1  100/100      0.05    0.17   100%/100 %
g3     0.15 I2MC                      0.933  0.718   114/116       23.6  100/100      0.54    0.68   100%/100 %
g3     0.60 Tobii I-VT (Fixation)     0.246  0.105     3/116       27.9    4/100      0.33    1.19   100%/100 %
g3     0.60 I2MC                      0.929  0.704   113/116       27.0  100/100      0.55    1.10   100%/100 %
…  (the same for g2 and gx: the formats carry the same data)
```

With little noise I-VT is near-perfect; at 0.6° per sample the velocity
noise alone tops 30 °/s and I-VT breaks down, where I2MC barely moves —
which is what I2MC is for. In code, `synth::Scenario::generate` and
`synth::compare`; `tests/validation.rs` holds these numbers to account.

## Glasses 2 and Glasses X

| | Glasses 2 | Glasses 3 | Glasses X |
|---|---|---|---|
| Find units | `g2_client::discover` — UDP `[ff02::1]:13006` | mDNS | — (pairs with a phone app) |
| Status, configuration | `G2Client::status`, `configuration` | everything in this README | — |
| Live gaze and IMU | `G2Client::live` — UDP JSON, as `G3Event`s | `G3Client` | — |
| Live scene video | `G2Client::live_video` — H.264 in MPEG-TS over UDP | RTSP | — |
| Calibrate, record, events | projects → participants → `calibrate` → `create_recording`, `start`/`pause`/`stop`, `send_event` | `control.rs` | — |
| Recordings on disk | `formats::glasses2` — TSLV, one part per segment | `files.rs` | `formats::glassesx` — protobuf |
| Analysis, export, heatmap | yes | yes | yes |

`formats::Recording::open` reads a recording folder of any model, telling
them apart from the files in it:

```rust
use tobii::formats::Recording;

let rec = Recording::open("card/projects/p1/recordings/r1")?;   // or a Glasses 3 / X folder
println!("{} — {} part(s)", rec.model.name(), rec.parts.len());
for part in &rec.parts {
    let gaze = part.gaze()?;      // seconds from the start of part.video
    let imu = part.imu()?;        // gyroscope in °/s, as Glasses 3
    let (events, sync) = part.events()?;
}
```

```shell
tobii g2 scan                      # Glasses 2 units on the network
tobii g2 status --host 192.168.71.50
tobii g2 stream --raw              # live gaze/IMU as JSON lines
tobii g2 record --name trial1 --participant P07 --duration 60
tobii g2 event "door opened"
tobii parse card/projects/p1/recordings/r1    # Glasses 2 card, Glasses X folder, .tslv.gz, .pb.gz
tobii export card/projects/p1/recordings/r1   # one MP4 per segment
```

* **Glasses 2 recordings** are `projects/<p>/recordings/<r>/segments/<n>/`
  with `et.tslv.gz` (gaze, pupils, video sync, events), `mems.tslv.gz`
  (gyroscope, accelerometer) and `fullstream.mp4`. TSLV is
  type-status-length-value records, gzipped; a sample collects the records
  stamped within 0.5 ms of each other, and records with a non-zero status
  are left out. Glasses 2 report a pupil centre where Glasses 3 report a
  gaze origin; it is in `gaze_origin`.
* **Glasses X recordings** are a `recording*.json` descriptor with
  `gaze2d.pb.gz`, `gaze3d.pb.gz`, `accelerometergyro.pb.gz`,
  `magnetometer.pb.gz` (length-prefixed protobuf, gzipped) and
  `scenevideo.mp4`. `gaze3d` is the convergence point and carries each
  eye's blink flag; the gyroscope is converted from rad/s.
* **Glasses 3 events** marked here are stored as `meta/user-event-*.json`
  (`timestamp`, `label`, `annotation`), the form analysis software imports.
* **Glasses 2 live data** carries more than gaze: the calibration card's
  position while the unit calibrates (`marker2d`/`marker3d` →
  `G3Event::CalibrationMarker`; `g2 record` shows it) and the scene video's
  timing (`pts`/`vts` → `G3Event::VideoSync`). `g2_client::VideoClock`
  puts a live frame's PTS on the gaze clock, so the TUI draws the gaze of
  the frame's moment rather than the newest.

None of the Glasses 2 and Glasses X support has been tried against real
hardware or files yet: the tests write recordings in their formats and talk
to a pretend Glasses 2 unit. Run `RUST_LOG=tobii=debug` on first contact.

## Features

| | tobii |
|---|---|
| Find units (mDNS), connect, liveness ping | `G3Client::scan_all` / `connect_to` — all interfaces, link-local IPv6 included |
| Live view: scene video, gaze | TUI view `4`: scene video over RTSP (`live.rs`) with the live gaze ring. WebRTC signalling as an API (`webrtc.rs`) for those with a WebRTC stack. No sound. |
| Recording settings: mode (analysis / video only), record audio, exposure (scene / gaze / combined), zoom | `control.rs`; `tobii settings` |
| Calibration, with the card's position shown | `calibrate`, `calibration_markers`; TUI `k` shows the card on the scene map and video |
| Record, with name and participant data | `start_recording_with`; `tobii record`; TUI `Space` |
| Event markers and templates (with shortcuts) | `user_events.rs`; `mark`, `templates`; TUI `m` and template keys |
| Recordings: list, details, rename, delete | `recordings.rs`; `recordings`, `recording`, `delete` |
| A recording's events: add, edit, delete | `put_recording_user_event` / `delete_recording_user_event`; `tobii events` |
| Replay a recording with gaze | TUI `o` — the scene video with its own gaze, play / pause / seek |
| Download a recording folder | `download_recording` (resumable); `tobii download` |
| Export video or a clip with the gaze drawn in | `video.rs` — decode, draw, encode with threers, audio kept; `tobii export` |
| Network: Wi-Fi status, networks, join, access point, Ethernet, direct cable, reset | `network.rs`; `tobii network` |
| Set the unit's clock | `sync_time`; `tobii time --sync` |
| Battery, SD card, head unit, with warnings | `system_status`, `alerts.rs`; header, `info`, `g2 status` |
| Hardware self-test | `run_hardware_test`; `tobii selftest` |
| Firmware: latest-version check, upload, progress | `latest_firmware`, `upgrade_firmware`; `tobii firmware` |
| Analysis, mapping, validation | `analysis/`, `mapping.rs`, `synth.rs` — above |

**Unit warnings** (`alerts.rs`): battery low at 30 % and very low at 10 %
while on battery; card filling under 1 GB, nearly full under 300 MB, full
under 52 MiB, read-only, failing or missing; a head unit whose firmware did
not load or that is not connected. A Glasses 2 unit's own thresholds in
`/api/system/conf` take precedence.

Export, replay and live view work on every platform: video is decoded with
VideoToolbox on macOS and with threers' pure-Rust decoder elsewhere.

---

## How the glasses talk

| Layer | What | Where in this crate |
|---|---|---|
| Discovery | mDNS `PTR _tobii-g3api._tcp.local`, sent from an ephemeral port out of every interface (IPv4 `224.0.0.251`, IPv6 `ff02::fb` per interface). The `A`/`AAAA` records give the addresses; their name, `TG03B-<serial>.local`, gives the serial. | `mdns.rs` |
| API | WebSocket `ws://<unit>/websocket`, subprotocol `g3api`, JSON messages. The same tree is served over HTTP under `/rest`. | `protocol.rs`, `g3_client.rs` |
| Live data | Signals on the `rudimentary` node — `gaze`, `imu`, `event`, `sync-port` — kept flowing by calling `rudimentary!keepalive` every few seconds. | `g3_client.rs`, `parse.rs` |
| Recordings | Files served over HTTP from each recording's `http-path`; `recording.g3` is the index. | `recordings.rs`, `files.rs`, `mp4.rs`, `http.rs` |

### The API tree

The unit exposes a tree of nodes; a path names one member of one node, told
apart by the character that joins them:

| Joiner | Member | Example | Use |
|---|---|---|---|
| `.` | property | `/system/battery.level` | `GET` reads, `POST` sets |
| `!` | action | `/recorder!start` | `POST` with the argument array |
| `:` | signal | `/rudimentary:gaze` | `POST null` subscribes |
| — | node | `/system` | `GET` describes it |

```text
→ {"path":"/system.version","id":7,"method":"GET"}
← {"id":7,"body":"1.23.0"}

→ {"path":"/rudimentary:gaze","id":8,"method":"POST","body":null}
← {"id":8,"body":12}                                  ← signal number
← {"signal":12,"body":[4.81,{"gaze2d":[0.47,0.48],"eyeleft":{…},…}]}
```

Unsubscribing is a `POST` of the signal number back to the signal's path.
Errors come back on the request's `id` with `error` (e.g. `404`) and
sometimes `error-info` set.

### Gaze, IMU, events

| Event | Rate | Fields |
|---|---|---|
| `G3Event::Gaze` | 50 Hz (100 Hz licensed) | `gaze2d` (normalised scene-camera coords, origin top-left), `gaze3d` (mm), per eye `gaze_origin` (mm), `gaze_direction` (unit vector), `pupil_diameter` (mm), `blink` (Glasses X) |
| `G3Event::Imu` | ~100 Hz accel+gyro, ~10 Hz magnetometer | `accelerometer` (m/s²), `gyroscope` (°/s), `magnetometer` (µT) |
| `G3Event::Event` | on demand | `tag`, `object` — markers sent by any client |
| `G3Event::SyncPort` | on change | `direction`, `value` (TTL port) |
| `G3Event::Battery` | every 3 s | `level` (0–1), `remaining_time` (s) |
| `G3Event::RecordingStarted` / `Stopped` | on change | UUID / folder |
| `G3Event::Signal` | — | anything else you `subscribe` to, raw |

An untracked eye leaves its fields out; this crate keeps that as `None`
rather than turning it into zeros. A blink is a gaze sample with nothing in
it, and the charts break their lines there instead of drawing a jump.

---

## Library

```toml
[dependencies]
tobii = "0.1"                                             # with the CLI's TUI and video
tobii = { version = "0.1", default-features = false }     # library only
tobii = { version = "0.1", features = ["mapping"] }       # and gaze mapping
```

```rust
use tobii::prelude::*;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let client = G3Client::new(G3ClientConfig::default());

    // Scan and connect — or `client.connect_host("192.168.75.51")`.
    let devices = client.scan_all().await?;
    let (mut rx, handle) = client.connect_to(devices.into_iter().next().unwrap()).await?;
    handle.start().await?;

    while let Some(event) = rx.recv().await {
        match event {
            G3Event::Gaze(g) => println!("{:?}  pupil L {:?}", g.gaze2d, g.left.pupil_diameter),
            G3Event::Disconnected => break,
            _ => {}
        }
    }
    Ok(())
}
```

`G3Handle` also has raw `get` / `post` / `call` / `subscribe` for any part
of the API not wrapped below.

`client.connect()` scans for the first unit, or connects straight to
`TOBII_HOST` when that is set; the CLI's and the TUI's `--host` default
to it too. So everything runs against the mock unit, no glasses needed:

```shell
cargo run --example mock_g3                                   # leave running
export TOBII_HOST=127.0.0.1:8080
cargo run --example gaze        # live gaze for ten seconds
cargo run --example download    # fetch the newest recording, read it offline
cargo run --example export      # its video with the gaze drawn in, read back
cargo run --release --example heatmap   # a gaze heatmap over the video, to MP4
cargo run -- recordings         # the CLI
cargo run --bin tobii-tui       # the TUI
```

**Building on tobii with video:** the codecs are hot loops that run
10–50× slower unoptimised. Add this to *your* `Cargo.toml` (profiles only
apply from the top-level crate) to keep debug builds usable:

```toml
[profile.dev.package.threers]
opt-level = 3
```

**Your own overlays:** `video::export_with(video, out, &opts, draw, progress)`
runs the export pipeline — decode, your `draw(&mut Frame) -> bool` on every
frame in order, H.264 encode, audio copied — so any picture can be drawn
over the scene video. `export_with_gaze` is the gaze ring through it;
`examples/heatmap.rs` is a gaze heatmap that fades over a window
(`--window 3`) or builds up over the whole recording (`--window 0`).

### Controlling the unit (`control.rs`)

Recording happens on the unit, to its SD card; a client only starts and stops
it, and sets what it will record. Settings that shape a recording are refused
by the unit while one is in progress.

| Method | API member | |
|---|---|---|
| `recording_mode` / `set_recording_mode` | `settings.gaze-overlay` | `Analysis` (clean video + gaze data) or `Video` (gaze burned in; cannot be undone) |
| `record_audio` / `set_record_audio` | `settings.mute-audio` (inverted) | |
| `exposure` / `set_exposure` / `set_exposure_mode` | `system/scenecamera.autoexposure-*` | presets `Scene` / `Gaze` / `Combined`, or custom values (range-checked) |
| `zoom_on(x, y)` / `zoom_off` / `zoomed` | `system/scenecamera!zoom-*` | |
| `recording_settings` | — | all of the above at once |
| `start_recording` / `stop_recording` | `recorder!start` / `!stop` | |
| `start_recording_with(name, participant)` | + `recorder.visible-name`, `recorder!meta-insert` | start, name, and attach participant JSON |
| `current_recording` / `recording_duration` | `recorder.uuid` / `.duration` | |
| `recorder_meta_keys` / `recorder_meta` / `set_recorder_meta` | `recorder!meta-*` | arbitrary metadata on the recording in progress |
| `calibrate` / `calibrate_with_marker` / `emit_calibration_markers` | `calibrate!run` / `!calibrate` / `!emit-markers` | |

Changes made by any client arrive as `G3Event::SettingChanged`; recordings
appearing and disappearing as `G3Event::RecordingAdded` / `RecordingRemoved`.

### Recordings and their files (`recordings.rs`)

| Method | |
|---|---|
| `recordings` / `recording(uuid)` / `find_recording("latest" \| prefix \| name)` | what the API says: name, folder, length, mode, gaze coverage |
| `rename_recording` / `delete_recording` | `delete` has no undo |
| `recording_meta_keys` / `recording_meta` / `set_recording_meta` / `recording_participant` | metadata on finished recordings |
| `recording_index(uuid)` | `recording.g3`, parsed |
| `recording_files(uuid)` | every file: index, what it names, `meta/*` |
| `recording_gaze` / `recording_imu` / `recording_events` | fetched and decoded |
| `recording_video_info(uuid)` | scene video duration, codec, resolution, fps, audio — by HTTP byte range, reading only the MP4's `moov` |
| `fetch_recording_file` / `download_recording_file` | one file, as stored |
| `download_recording(uuid, dir, progress)` | the whole folder; one file at a time, `.part` then rename, resumable |

Files are served over plain HTTP on the same port as the WebSocket, under
each recording's `http-path`. The socket is opened by this crate, so a
cable-connected unit on a link-local IPv6 address works the same.

### File formats (`files.rs`, `mp4.rs`) — offline

| File | Format | Reader |
|---|---|---|
| `recording.g3` | JSON index — which file is which, sample counts, snapshots | `RecordingIndex::parse` |
| `gazedata.gz` | gzipped JSON lines: `{"type":"gaze","timestamp":t,"data":{gaze2d,…}}` | `files::parse_gaze_data` |
| `imudata.gz` | gzipped JSON lines, `"type":"imu"` | `files::parse_imu_data` |
| `eventdata.gz` | gzipped JSON lines, `"event"` and `"syncport"` | `files::parse_event_data` |
| `scenevideo.mp4` | H.264 MP4 | `Mp4Info::open` — container metadata, no decoding |
| `meta/<key>` | metadata entry; the API carries it base64, participant data is JSON | `Meta::decode` / `Meta::from_bytes` |

Data lines decode to the same `GazeSample` / `ImuSample` / `UserEvent` types
as live data, with timestamps in seconds from the start of the recording.
Gzip is detected by content, so unpacked files read the same. Lines of an
unknown `type` are kept as `DataRecord::Other`, and a corrupt line fails the
file with its line number rather than silently shortening it.

```rust
let rec = LocalRecording::open("20261019T101500Z")?;   // a downloaded folder
let gaze = rec.gaze()?;                                 // Vec<GazeSample>
let video = rec.scene_video()?;                         // Mp4Info
let participant = rec.meta("participant")?;             // Meta::Json(…)
```

---

## CLI

```text
$ tobii info
TG03B-080200005381
  head unit   TG03H-080200005381
              connected
  firmware    1.23.0
  battery     87 % · 1h 30m left
  SD card     28.4 GB free · room for 10h 00m
  gaze rate   50 Hz
  recording   no

  observed over 3.0s
    gaze         50.0 Hz   96% valid · left eye 97% · right eye 98%
    IMU         accel+gyro 100 Hz · magnetometer 10 Hz
```

`stream` prints one line a second; `--raw` prints every event as a line of
JSON (`{"type":"gaze",…}`) for piping into a parser. `tobii --help` lists
every command.

| Option | |
|---|---|
| `--host <ADDR>` | skip the scan: `192.168.75.51`, `TG03B-….local`, `fe80::…%en0`, `host:port` |
| `--device <NAME>` | the scanned unit whose serial contains this |
| `--timeout <SECS>` | how long to scan (default 3) |
| `--raw` | every event as JSON |

While streaming, type `p`/`r` (pause/resume), `i` (info), `rec`/`stop`,
`cal`, `ev <tag> [json]`, `get <path>`, `set <path> <json>`,
`call <path> [json array]`, or `q`.

### Recording and files

| Command | |
|---|---|
| `settings [--mode analysis\|video] [--audio on\|off] [--exposure scene\|gaze\|combined]` | show, or change then show |
| `record [--name N] [--participant JSON] [--duration S]` | record until Enter or for `S` seconds |
| `recordings` | list: created, length, mode, gaze coverage, name, UUID |
| `recording <REC>` | everything about one: files and sizes, video tracks, metadata |
| `download <REC> [--out DIR]` | copy it off the card, with progress; re-run to resume |
| `delete <REC> [--yes]` | asks first |
| `parse <PATH> [--raw]` | read a downloaded folder or any one file from it, offline; `--raw` prints data lines as JSON, merged in time order |

`<REC>` is a UUID, a unique UUID prefix, a recording's name, or `latest`.

```text
$ tobii parse ./20261019T101500Z
pilot
  data
    gaze        300 samples · 50.1 Hz · 97.7% valid
                mean pupil left 3.29 mm · right 3.17 mm
    imu         600 accel+gyro · 100.2 Hz · 60 magnetometer · 10.0 Hz
    event           1.000s  stimulus {"id":1}
    index says  300 gaze samples, 97.7% valid — matches the file
  scene video
    0m 06s · isom
      track 1: video  avc1 1920×1080 @ 25.00 fps · 150 samples
      track 2: audio  mp4a 1 ch @ 48000 Hz · 281 samples
  metadata
    participant      {"name":"P01","age":31}
```

---

## Lab Streaming Layer

`--lsl` sends gaze, IMU and events out as LSL streams while streaming, for
LabRecorder and anything else that reads LSL — from a Glasses 3 or a
Glasses 2 unit:

```shell
cargo install tobii --features lsl
tobii stream --lsl
tobii g2 stream --lsl --host 192.168.71.50
```

Three streams, named after the unit: `Gaze` (14 channels: gaze point,
3D gaze point, both eyes' directions, both pupils, valid), `IMU` (9:
accelerometer, gyroscope, magnetometer) and `Markers` (an event's tag and
its value as JSON; sync-port changes as `sync-in` / `sync-out` and the
level). Timestamps are the glasses' own, moved onto LSL's clock at the
first sample, so the device's spacing is kept and LSL's clock sync lines
them up with other streams. In code: `tobii::lsl::LslOutlets`.

It is built on [rlsl](https://github.com/eugenehp/rlsl), LSL in pure Rust —
nothing native to install. `tests/lsl.rs` checks it against the reference
C++ liblsl: pylsl resolves the streams and pulls samples from them. **rlsl is
GPL-3.0**, so a build with the `lsl` feature is covered by the GPL; the
default build does not include it.

## TUI

| Key | Action |
|---|---|
| `1` / `2` / `3` / `4` | gaze on the scene camera + x/y over time · pupils and tracking · accelerometer and gyroscope · live scene video |
| `o` | replay a recording from the SD card, with its gaze — `Space` play/pause, `←` `→` seek 5 s, `Esc` close |
| `Space` | start / stop a recording on the SD card |
| `m` | mark a user event on the recording; a template's key marks that template |
| `k` | calibrate, showing where the calibration card is |
| `p` / `r` | pause / resume streaming |
| `Tab` | unit picker · `s` rescan · `d` disconnect · `c` clear · `q` quit |

The scene map keeps the camera's 16:9 shape and draws the last second as a
scanpath. Video is drawn with half-block characters in true colour — two
pixels per cell, so a 160-column terminal shows the scene at 160×90 — with
the gaze ring and calibration marker on top. Live video comes from the unit's
RTSP stream on port 8554 (`--rtsp ADDR:PORT` to take it from elsewhere). A
unit that drops off the network is noticed within about six seconds (the
battery poll doubles as a liveness check) and the TUI goes back to scanning.
Unit warnings show in the footer. Logs go to `tobii-tui.log`.

`--simulate` serves the mock unit from `tests/common/mock.rs` in-process and
connects to it over a real WebSocket, so it exercises the whole client: gaze
with fixations, saccades and a blink every four seconds, IMU, a working
recorder and user events. Like a real unit it also serves HTTP on the same
port, with recordings that have every real file — index, gzipped data, a
playable MP4 (encoded with threers), a snapshot, metadata — and settings that
lock while recording, Wi-Fi and Ethernet, a clock, a self-test, firmware
upload, WebRTC signalling, and an RTSP server streaming live video. The mock
also runs on its own:

```shell
cargo run --example mock_g3                    # ws://127.0.0.1:8080/websocket
TOBII_HOST=127.0.0.1:8080 tobii info
```

---

## Networks

| Connection | Addressing | Notes |
|---|---|---|
| Unit's own Wi-Fi access point | DHCP from the unit | the simplest; mDNS works |
| Same Wi-Fi / LAN | DHCP from the router | some networks drop multicast — use `--host` |
| Cable, directly to the computer | link-local only (`169.254…`, `fe80::…`) | needs the interface scope; discovery attaches it |

**macOS:** the first scan triggers *"… would like to find devices on your
local network"* for the terminal app. If it was refused, re-allow it under
System Settings → Privacy & Security → Local Network; until then, scans find
nothing.

Note that `if-addrs` omits link-local IPv6 addresses on macOS, so discovery
enumerates interfaces with `if_nameindex` and queries IPv6 per interface
index — otherwise a cable-connected unit with no IPv4 would never be asked.

---

## Cargo features

| Feature | Default | What |
|---|---|---|
| `tui` | yes | the `tobii-tui` terminal UI (ratatui, crossterm) |
| `video` | yes | export with the gaze drawn in, replay, live video — [threers](https://crates.io/crates/threers) codecs, VideoToolbox on macOS |
| `mapping` | | gaze onto a reference image, `tobii map` — [opencv-no-c](https://crates.io/crates/opencv-no-c) |
| `lsl` | | Lab Streaming Layer outlets, `--lsl` — [rlsl](https://crates.io/crates/rlsl), **GPL-3.0** |

`TOBII_HOST` sets the default unit; `TOBII_DECODER=native` uses threers'
decoder on macOS too; `RUST_LOG=tobii=debug` logs everything the client sees.

## Status and limits

* **Tested** against the mock unit (`tests/client.rs`, `tests/recordings.rs`,
  `tests/device.rs`, `tests/video.rs`), Glasses 2 and X in `tests/g2.rs` and
  `tests/formats.rs`, the analysis against synthetic recordings in every
  format (`tests/validation.rs`), the TUI driven end to end in a
  pseudo-terminal, mDNS against a real network
  (`cargo test --lib -- --ignored live_browse`), the MP4 reader against
  ffprobe on libx264 files with B-frames and edit lists, and the firmware
  check against Tobii's real release file. **Not yet run against real
  glasses.**
* The RTSP live stream (`rtsp://<unit>:8554/live/all`) is from Tobii's
  documentation; the client takes the largest H.264 track, which should be
  the scene camera.
* The recording file *names* (`gazedata.gz`, `scenevideo.mp4`, …) are what
  current firmware writes, but nothing here depends on them: everything goes
  through `recording.g3`, whose optional fields (`imu`, `events`,
  `snapshots[].time`, `meta-folder`) follow Tobii's documented format and
  are `None` when absent.
* The `rudimentary` signal framing is `[timestamp, {…}]`; `parse.rs` also
  accepts `[{…}]`, `{…}` and the recording-line wrapper, so a different
  framing still decodes. Run `RUST_LOG=tobii=debug` on first contact with
  hardware: any body that does not decode is logged with its path.
* **Video** (export, replay, live) decodes with VideoToolbox on macOS and
  with threers' pure-Rust H.264/HEVC decoder everywhere else
  (`TOBII_DECODER=native` uses it on macOS too). The native decoder is
  bit-exact with ffmpeg on 1080p High-profile video with B-frames: about
  60 fps at 1080p in a release build (130 on this crate's own exports) —
  over twice real time for the scene camera, against well over 100 for
  VideoToolbox. It refuses interlaced, 4:2:2/4:4:4 and a few rare features
  with an error rather than guessing. Encoding is threers' pure-Rust H.264
  with P-frames: a keyframe every 50 frames
  (`ExportOptions::keyframe_interval`), quarter-sample motion compensation
  and CABAC between. On 1080p camera footage that is 3.3× smaller than
  intra-only at the same PSNR, about 1.1× the size of an x264 CRF 18
  source, at ~20–30 fps on a 14-core machine in a release build
  (`keyframe_interval: 1` gives intra-only, encoded in parallel,
  ~40–55 fps). threers' decoder and ffmpeg both reproduce the encoder's
  pictures exactly. Audio is copied across untouched.
* **No live sound**: RTSP audio is not decoded.
* The firmware check runs `curl`, because the release file is on HTTPS and
  the unit itself only needs plain HTTP, so this crate carries no TLS.
* Glasses X recordings may also come from Tobii's cloud, which needs a
  Tobii account and is not covered.

---

## Project layout

```
tobii-rs/
├── Cargo.toml
├── CHANGELOG.md
├── docs/                # The README's heatmap video, GIF and image (examples/heatmap.rs)
├── examples/
│   ├── mock_g3.rs       # The mock unit, served on a port
│   ├── gaze.rs          # Live gaze
│   ├── download.rs      # Download a recording, read it offline
│   ├── export.rs        # Video with gaze drawn in, read back frame by frame
│   └── heatmap.rs       # Gaze heatmap over the scene video (export_with)
├── tests/
│   ├── client.rs        # Client against the mock: requests, streams, recorder…
│   ├── recordings.rs    # Settings, recorder metadata, files, parsing, downloads
│   ├── device.rs        # User events, network, clock, self-test, firmware, WebRTC
│   ├── video.rs         # Export with gaze, replay reading, live RTSP
│   ├── formats.rs       # Glasses 2 / X recordings written in their formats, read back
│   ├── validation.rs    # Analysis scored against synthetic recordings
│   ├── g2.rs            # The Glasses 2 client against a pretend unit
│   ├── lsl.rs           # LSL outlets read by pylsl (liblsl), when installed
│   ├── mapping.rs       # Mapping against a known moving homography
│   └── common/mock.rs   # The mock unit (also --simulate in the TUI)
└── src/
    ├── lib.rs           # Crate root + prelude
    ├── main.rs, cli.rs  # The tobii CLI
    ├── bin/tui.rs, tui.rs, tui_video.rs  # The TUI, and its video view
    ├── g3_client.rs     # G3Client (scan/connect) + G3Handle (connection, streaming)
    ├── g2_client.rs     # Glasses 2: discovery, REST, live UDP data, video clock
    ├── analysis/        # I-VT and I2MC, blinks, saccades, filters, AOIs, TOIs, TSV export
    ├── synth.rs         # Synthetic recordings with a known answer, and scoring
    ├── alerts.rs        # Battery, storage and head-unit warnings
    ├── mpegts.rs        # MPEG-TS demux (Glasses 2 live video)
    ├── lsl.rs           # Lab Streaming Layer outlets (feature lsl, via rlsl)
    ├── mapping.rs       # Gaze onto a reference image (feature mapping, via opencv-no-c)
    ├── control.rs       # G3Handle: settings, recorder, calibration, scene camera
    ├── recordings.rs    # G3Handle: recordings, metadata, files, downloads
    ├── files.rs         # recording.g3, data lines, gzip, metadata, LocalRecording
    ├── formats/         # Recording::open for every model; Glasses 2 TSLV, Glasses X protobuf
    ├── user_events.rs   # Event markers as recording metadata, and event templates
    ├── network.rs       # Wi-Fi, Ethernet, access point, direct cable
    ├── system.rs        # Clock, status, self-test, firmware, calibration markers
    ├── webrtc.rs        # WebRTC signalling
    ├── video.rs         # Gaze overlay, VideoReader, export (threers codecs)
    ├── live.rs          # RTSP client, H.264 depacketiser, live decode
    ├── mp4.rs           # MP4 metadata and sample tables (moov only)
    ├── http.rs          # Plain HTTP to the unit, scope-safe
    ├── mdns.rs          # Discovery and the minimal DNS codec
    ├── protocol.rs      # Paths, message framing, constants
    ├── parse.rs         # Signal bodies → GazeSample, ImuSample, …
    └── types.rs         # G3Event and the sample types
```

## License

Apache-2.0 (see [LICENSE](LICENSE)). A build with the `lsl` feature links
rlsl and is covered by the GPL-3.0.
