# Changelog

## 0.1.0 — unreleased

First release.

* **Glasses 3**: mDNS discovery on every interface (link-local IPv6
  included), the g3api WebSocket client with keepalive and reconnect, live
  gaze, IMU, events and sync port; settings, recorder, calibration with the
  card's position, event markers and templates, recordings (list, rename,
  delete, metadata, resumable download), network, clock, self-test,
  firmware check and upgrade, WebRTC signalling, live scene video over RTSP.
* **Glasses 2**: UDP discovery, REST control (projects, participants,
  calibration with the card shown, recording, events), live gaze and IMU,
  live scene video over MPEG-TS with its clock, recordings on the SD card.
* **Glasses X**: recordings, with each eye's blink flag.
* **Recordings of every model** through one `formats::Recording`.
* **Video**: export with the gaze drawn in (or any overlay), replay, live
  view — pure-Rust H.264 through threers, VideoToolbox on macOS.
* **Analysis**: Tobii I-VT and I2MC fixation filters, blinks (eye-openness
  algorithms, Glasses X flags, lost-eye gaps), saccade amplitude and
  direction, pupil and eye-openness filters, AOIs with visits and glances,
  times of interest from events and TTL with bins and per-interval metrics,
  sample and event TSV export.
* **Mapping** (feature `mapping`): gaze onto a reference image by ORB
  features and RANSAC homographies.
* **Validation**: synthetic recordings with a known answer in every model's
  format (`synth`), and `tobii validate`.
* **Unit warnings**: battery, storage and head unit.
* **Lab Streaming Layer** (feature `lsl`): gaze, IMU, events and sync port.
* **CLI** `tobii` and **TUI** `tobii-tui`, with a built-in mock unit.
