//! The unit itself: clock, power and storage, self-tests, firmware, and the
//! calibration marker stream.
//!
//! The unit's clock, power, storage, self-test and firmware, as methods on
//! [`G3Handle`].
//!
//! # Clock
//!
//! [`G3Handle::sync_time`] sets the clock reliably: switch NTP off if
//! it is on, set the unit's time and time zone to this computer's, then turn
//! NTP back on — so a unit that later finds a time server keeps itself right,
//! and recordings made before then are still stamped correctly.
//!
//! # Firmware
//!
//! [`latest_firmware`] reads the release file Tobii publishes; [`G3Handle::upgrade_firmware`] uploads an image
//! (`POST /rest/upgradefile`), after which the unit reports progress on the
//! `upgrade` node and reboots.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::g3_client::G3Handle;
use crate::http;

// ── Paths ─────────────────────────────────────────────────────────────────────

pub const SYSTEM: &str = "/system";
pub const HWTESTS: &str = "/system/hwtests";
pub const UPGRADE: &str = "/upgrade";
/// Where a firmware image is uploaded, over HTTP.
pub const UPGRADE_FILE_URL_PATH: &str = "/rest/upgradefile";
/// The file Tobii publishes the current firmware release in.
pub const LATEST_FIRMWARE_URL: &str = "https://s3-eu-west-1.amazonaws.com/tobiipro.g3.fw/latest-version.json";

/// How often the calibration marker stream is renewed. The firmware stops
/// emitting markers three seconds after the last request; asking again a
/// second before that keeps them coming.
const MARKER_KEEPALIVE: Duration = Duration::from_millis(2000);

// ── Types ─────────────────────────────────────────────────────────────────────

/// Power, storage and head-unit state, read at once.
#[derive(Debug, Clone, Default)]
pub struct SystemStatus {
    pub battery_level: Option<f64>,
    pub battery_remaining_time: Option<f64>,
    pub charging: Option<bool>,
    /// The firmware's word for it, e.g. `"full"`, `"good"`, `"low"`.
    pub battery_state: Option<String>,
    pub storage_free: Option<u64>,
    pub storage_remaining_time: Option<f64>,
    /// e.g. `"available"`, `"not-inserted"`, `"read-only"`.
    pub card_state: Option<String>,
    /// e.g. `"good"`, `"low"`, `"full"`.
    pub space_state: Option<String>,
    /// e.g. `"connected"`, `"disconnected"`.
    pub head_unit: Option<String>,
}

/// The unit's clock.
#[derive(Debug, Clone, Default)]
pub struct ClockStatus {
    /// The unit's time, as it reports it (RFC 3339).
    pub time: Option<String>,
    pub ntp_enabled: Option<bool>,
    pub ntp_synchronized: Option<bool>,
}

/// The firmware release Tobii currently publishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirmwareRelease {
    pub version: String,
    /// Where the image is.
    pub url: String,
    /// The oldest client version that can talk to it, when given
    /// (`minimum_controller_version`).
    pub minimum_client_version: Option<String>,
}

/// Where the calibration card is, as the scene camera sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationMarker {
    pub timestamp: Option<f64>,
    /// Normalised scene-camera position, like `gaze2d`. `None` when the card
    /// is not in view.
    pub position2d: Option<[f64; 2]>,
    /// Position in millimetres, in the glasses' coordinate system.
    pub position3d: Option<[f64; 3]>,
}

/// Decode a `calibrate:marker` body: `[timestamp, [x, y, z], [x, y]]`, with
/// empty arrays when no marker is seen.
pub fn parse_calibration_marker(body: &Value) -> Option<CalibrationMarker> {
    let items = body.as_array()?;
    let vec = |v: Option<&Value>, n: usize| -> Option<Vec<f64>> {
        let a = v?.as_array()?;
        (a.len() == n).then(|| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>()).filter(|v| v.len() == n)
    };
    let (timestamp, rest) = match items.first().and_then(Value::as_f64) {
        Some(t) => (Some(t), &items[1..]),
        None => (None, &items[..]),
    };
    // Older bodies carry only the 2D point.
    let (p3, p2) = match rest.len() {
        0 => (None, None),
        1 => (None, vec(rest.first(), 2)),
        _ => (vec(rest.first(), 3), vec(rest.get(1), 2)),
    };
    Some(CalibrationMarker { timestamp, position2d: p2.map(|v| [v[0], v[1]]), position3d: p3.map(|v| [v[0], v[1], v[2]]) })
}

/// A running request for calibration markers. Dropping it stops them.
pub struct MarkerStream {
    running: Arc<AtomicBool>,
}

impl MarkerStream {
    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
    }
}

impl Drop for MarkerStream {
    fn drop(&mut self) {
        self.stop();
    }
}

// ── Time, without a date library ──────────────────────────────────────────────

/// Now, as RFC 3339 UTC with milliseconds — the form the unit takes
/// (JavaScript's `new Date().toISOString()`).
pub fn now_rfc3339() -> String {
    let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    rfc3339(since.as_secs() as i64, since.subsec_millis())
}

/// Unix seconds → `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn rfc3339(unix: i64, millis: u32) -> String {
    // Howard Hinnant's days-from-civil, inverted.
    let days = unix.div_euclid(86_400);
    let secs = unix.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}Z", secs / 3600, secs % 3600 / 60, secs % 60)
}

/// The inverse of [`rfc3339`]: `2026-10-19T14:03:07.250Z`, or with an
/// offset (`+02:00`), or no zone (taken as UTC) → seconds since the epoch.
pub fn parse_rfc3339(text: &str) -> Option<f64> {
    let t = text.trim();
    let (date, rest) = t.split_once(['T', ' '])?;
    let mut d = date.split('-');
    let (y, mo, da): (i64, u32, u32) = (d.next()?.parse().ok()?, d.next()?.parse().ok()?, d.next()?.parse().ok()?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&da) {
        return None;
    }
    let zone_at = rest.find(['Z', 'z', '+', '-']).unwrap_or(rest.len());
    let (time, zone) = rest.split_at(zone_at);
    let mut parts = time.split(':');
    let (h, mi): (i64, i64) = (parts.next()?.parse().ok()?, parts.next()?.parse().ok()?);
    let sec: f64 = match parts.next() {
        Some(s) => s.parse().ok()?,
        None => 0.0,
    };
    let offset = match zone {
        "" | "Z" | "z" => 0,
        z => {
            let sign = if z.starts_with('-') { -1 } else { 1 };
            let z = z[1..].replace(':', "");
            let (zh, zm) = z.split_at(z.len().min(2));
            sign * (zh.parse::<i64>().ok()? * 3600 + zm.parse::<i64>().unwrap_or(0) * 60)
        }
    };
    // Howard Hinnant's days-from-civil.
    let yy = if mo <= 2 { y - 1 } else { y };
    let era = yy.div_euclid(400);
    let yoe = yy - era * 400;
    let doy = (153 * ((i64::from(mo) + 9) % 12) + 2) / 5 + i64::from(da) - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    Some((days * 86_400 + h * 3600 + mi * 60 - offset) as f64 + sec)
}

/// This computer's IANA time zone, e.g. `Europe/Stockholm`.
///
/// From `TZ` when set to a zone name, else from where `/etc/localtime`
/// points. `UTC` when neither says.
pub fn local_timezone() -> String {
    if let Ok(tz) = std::env::var("TZ") {
        let tz = tz.trim_start_matches(':');
        if tz.contains('/') && !tz.starts_with('/') {
            return tz.to_owned();
        }
    }
    if let Ok(target) = std::fs::read_link("/etc/localtime") {
        let target = target.to_string_lossy().into_owned();
        if let Some((_, zone)) = target.split_once("zoneinfo/") {
            return zone.to_owned();
        }
    }
    if let Ok(zone) = std::fs::read_to_string("/etc/timezone") {
        let zone = zone.trim();
        if !zone.is_empty() {
            return zone.to_owned();
        }
    }
    "UTC".to_owned()
}

/// Compare dotted version strings numerically, ignoring any suffix after a
/// `-` or `+` (`1.23.0-citronkola` is `1.23.0`).
pub fn compare_versions(a: &str, b: &str) -> std::cmp::Ordering {
    let parts = |v: &str| -> Vec<u64> { v.trim_start_matches('v').split(['-', '+']).next().unwrap_or("").split('.').map(|p| p.parse().unwrap_or(0)).collect() };
    let (a, b) = (parts(a), parts(b));
    for i in 0..a.len().max(b.len()) {
        match a.get(i).unwrap_or(&0).cmp(b.get(i).unwrap_or(&0)) {
            std::cmp::Ordering::Equal => continue,
            other => return other,
        }
    }
    std::cmp::Ordering::Equal
}

/// The firmware release Tobii currently publishes.
///
/// Over HTTPS, which this crate's own HTTP client does not speak — the unit
/// serves plain HTTP only — so this asks the system's `curl`, present on
/// macOS, Windows 10+ and nearly every Linux.
pub async fn latest_firmware() -> Result<FirmwareRelease> {
    let output = tokio::process::Command::new("curl")
        .args(["--silent", "--show-error", "--fail", "--max-time", "20", LATEST_FIRMWARE_URL])
        .output()
        .await
        .context("running curl to check for firmware (is curl installed?)")?;
    if !output.status.success() {
        bail!("checking {LATEST_FIRMWARE_URL}: {}", String::from_utf8_lossy(&output.stderr).trim());
    }
    parse_firmware_release(&output.stdout)
}

/// Parse Tobii's `latest-version.json`.
pub fn parse_firmware_release(bytes: &[u8]) -> Result<FirmwareRelease> {
    let v: Value = serde_json::from_slice(bytes).context("the firmware release file is not JSON")?;
    let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_owned);
    Ok(FirmwareRelease {
        version: s("latest_version").ok_or_else(|| anyhow!("no latest_version in the release file"))?,
        url: s("url").unwrap_or_default(),
        minimum_client_version: s("minimum_controller_version"),
    })
}

// ── On the unit ───────────────────────────────────────────────────────────────

fn string(v: Option<Value>) -> Option<String> {
    v.and_then(|v| v.as_str().map(str::to_owned)).filter(|s| !s.is_empty())
}

fn ok(what: &str, v: Value) -> Result<()> {
    if v == Value::Bool(true) {
        Ok(())
    } else {
        bail!("{what}: the unit refused ({v})")
    }
}

impl G3Handle {
    /// Power, storage and head unit, at once.
    pub async fn system_status(&self) -> Result<SystemStatus> {
        let get = |p: &'static str| async move { self.get(p).await.ok() };
        let (level, remaining, charging, bstate, free, sremaining, card, space, head) = tokio::join!(
            get("/system/battery.level"),
            get("/system/battery.remaining-time"),
            get("/system/battery.charging"),
            get("/system/battery.state"),
            get("/system/storage.free"),
            get("/system/storage.remaining-time"),
            get("/system/storage.card-state"),
            get("/system/storage.space-state"),
            get("/system/headunit.connection-state"),
        );
        Ok(SystemStatus {
            battery_level: level.and_then(|v| v.as_f64()),
            battery_remaining_time: remaining.and_then(|v| v.as_f64()),
            charging: charging.and_then(|v| v.as_bool()),
            battery_state: string(bstate),
            storage_free: free.and_then(|v| v.as_u64()),
            storage_remaining_time: sremaining.and_then(|v| v.as_f64()),
            card_state: string(card),
            space_state: string(space),
            head_unit: string(head),
        })
    }

    /// Subscribe to the signals that report power, storage and head-unit
    /// changes. They arrive as [`crate::types::G3Event::Signal`].
    pub async fn watch_system(&self) -> Result<()> {
        for path in ["/system/battery:state-changed", "/system/storage:state-changed", "/system/headunit:connection-state-changed"] {
            if let Err(e) = self.subscribe(path).await {
                log::debug!("{path}: {e:#}");
            }
        }
        Ok(())
    }

    // ── Clock ─────────────────────────────────────────────────────────────────

    pub async fn clock(&self) -> Result<ClockStatus> {
        let (time, ntp, synced) = tokio::join!(self.get("/system.time"), self.get("/system.ntp-is-enabled"), self.get("/system.ntp-is-synchronized"),);
        Ok(ClockStatus { time: string(time.ok()), ntp_enabled: ntp.ok().and_then(|v| v.as_bool()), ntp_synchronized: synced.ok().and_then(|v| v.as_bool()) })
    }

    /// Set the unit's clock (`system!set-time`), RFC 3339.
    pub async fn set_time(&self, rfc3339: &str) -> Result<()> {
        ok("set time", self.call("/system!set-time", vec![json!(rfc3339)]).await?)
    }

    /// Set the unit's time zone (`system!set-timezone`), an IANA name.
    pub async fn set_timezone(&self, zone: &str) -> Result<()> {
        ok("set time zone", self.call("/system!set-timezone", vec![json!(zone)]).await?)
    }

    /// Turn network time on or off (`system!use-ntp`).
    pub async fn use_ntp(&self, on: bool) -> Result<()> {
        ok("use NTP", self.call("/system!use-ntp", vec![json!(on)]).await?)
    }

    /// Set the unit's clock and zone to this computer's. Returns what was
    /// sent.
    pub async fn sync_time(&self) -> Result<(String, String)> {
        if self.get("/system.ntp-is-enabled").await?.as_bool() == Some(true) {
            self.use_ntp(false).await?;
        }
        let (time, zone) = (now_rfc3339(), local_timezone());
        let (t, z) = tokio::join!(self.set_time(&time), self.set_timezone(&zone));
        // NTP back on whether or not the setting worked: leaving a unit with network time off is worse than either.
        let restored = self.use_ntp(true).await;
        t?;
        z?;
        restored?;
        Ok((time, zone))
    }

    // ── Hardware self-test ────────────────────────────────────────────────────

    /// Start the unit's hardware self-test (`system/hwtests!run`).
    pub async fn start_hardware_test(&self) -> Result<()> {
        ok("hardware test", self.call(&format!("{HWTESTS}!run"), vec![]).await?)
    }

    pub async fn hardware_test_running(&self) -> Result<bool> {
        Ok(self.get(&format!("{HWTESTS}.running")).await?.as_bool() == Some(true))
    }

    /// The last self-test's results, as the unit reports them.
    pub async fn hardware_test_result(&self) -> Result<Value> {
        self.get(&format!("{HWTESTS}.result")).await
    }

    /// Run the self-test and wait up to `timeout` for its result.
    pub async fn run_hardware_test(&self, timeout: Duration) -> Result<Value> {
        self.start_hardware_test().await?;
        let deadline = tokio::time::Instant::now() + timeout;
        tokio::time::sleep(Duration::from_millis(200)).await;
        while self.hardware_test_running().await? {
            if tokio::time::Instant::now() >= deadline {
                bail!("the hardware test did not finish within {} s", timeout.as_secs());
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        self.hardware_test_result().await
    }

    // ── Firmware ──────────────────────────────────────────────────────────────

    pub async fn firmware_version(&self) -> Result<String> {
        string(Some(self.get("/system.version").await?)).ok_or_else(|| anyhow!("the unit reports no version"))
    }

    pub async fn upgrade_in_progress(&self) -> Result<bool> {
        Ok(self.get(&format!("{UPGRADE}.in-progress")).await?.as_bool() == Some(true))
    }

    /// Upload a firmware image and start the upgrade. Upload progress is
    /// reported as `(sent, total)` bytes; after that the unit reports its own
    /// progress as [`crate::types::G3Event::FirmwareProgress`] and the end as
    /// [`crate::types::G3Event::FirmwareCompleted`], and then reboots —
    /// the connection drops.
    pub async fn upgrade_firmware(&self, image: impl AsRef<Path>, progress: impl FnMut(u64, u64) + Send + 'static) -> Result<()> {
        for path in [format!("{UPGRADE}:progress"), format!("{UPGRADE}:completed")] {
            if let Err(e) = self.subscribe(&path).await {
                log::warn!("{path}: {e:#}");
            }
        }
        http::post_file(self.address(), UPGRADE_FILE_URL_PATH, image.as_ref(), Duration::from_secs(300), progress).await?;
        Ok(())
    }

    // ── Calibration markers ───────────────────────────────────────────────────

    /// Start the calibration marker stream: where the unit sees the
    /// calibration card, arriving as
    /// [`crate::types::G3Event::CalibrationMarker`] about 25 times a second
    /// until the returned stream is dropped. Shown over the live video, they
    /// guide the wearer to the card.
    pub async fn calibration_markers(&self) -> Result<MarkerStream> {
        self.subscribe("/calibrate:marker").await?;
        self.emit_calibration_markers().await?;
        let running = Arc::new(AtomicBool::new(true));
        let (h, flag) = (self.clone(), Arc::clone(&running));
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(MARKER_KEEPALIVE);
            tick.tick().await;
            loop {
                tick.tick().await;
                if !flag.load(Ordering::SeqCst) || h.is_closed() {
                    break;
                }
                if let Err(e) = h.emit_calibration_markers().await {
                    log::debug!("emit-markers: {e:#}");
                }
            }
            let _ = h.unsubscribe("/calibrate:marker").await;
        });
        Ok(MarkerStream { running })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rfc3339_parses_back() {
        let t = super::parse_rfc3339("2026-10-19T14:03:07.250Z").unwrap();
        assert_eq!(super::rfc3339(t.floor() as i64, 250), "2026-10-19T14:03:07.250Z");
        assert_eq!(super::parse_rfc3339("2026-10-19T16:03:07+02:00").unwrap(), t.floor());
        assert_eq!(super::parse_rfc3339("1970-01-01T00:00:00"), Some(0.0));
        assert!(super::parse_rfc3339("yesterday").is_none());
    }

    use super::*;

    #[test]
    fn rfc3339_formatting() {
        assert_eq!(rfc3339(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(rfc3339(951_782_400, 5), "2000-02-29T00:00:00.005Z");
        assert_eq!(rfc3339(1_792_403_445, 123), "2026-10-19T09:50:45.123Z");
        assert!(now_rfc3339().ends_with('Z'));
    }

    #[test]
    fn versions_compare_numerically() {
        use std::cmp::Ordering::*;
        assert_eq!(compare_versions("1.23.0-citronkola", "1.23.0"), Equal);
        assert_eq!(compare_versions("1.9.2", "1.10.0"), Less);
        assert_eq!(compare_versions("v2.0", "1.99.99"), Greater);
    }

    #[test]
    fn marker_bodies() {
        let m = parse_calibration_marker(&json!([3.5, [10.0, -2.0, 600.0], [0.5, 0.48]])).unwrap();
        assert_eq!(m.position2d, Some([0.5, 0.48]));
        assert_eq!(m.position3d, Some([10.0, -2.0, 600.0]));
        let none = parse_calibration_marker(&json!([3.6, [], []])).unwrap();
        assert_eq!(none.position2d, None);
        let old = parse_calibration_marker(&json!([3.7, [0.5, 0.5]])).unwrap();
        assert_eq!(old.position2d, Some([0.5, 0.5]));
    }

    #[test]
    fn release_file() {
        let r = parse_firmware_release(br#"{"latest_version":"1.24.0","url":"https://x/fw.bin","minimum_controller_version":"1.19.0"}"#).unwrap();
        assert_eq!(r.version, "1.24.0");
        assert_eq!(r.minimum_client_version.as_deref(), Some("1.19.0"));
    }
}
