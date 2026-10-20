//! Warnings about the unit itself — power, storage, head unit.
//!
//! * **Battery** — low at 30 %, very low at 10 %; only while running on
//!   the battery, not while it charges.
//! * **Storage** — low under 1 GB, very low under 300 MB, full under
//!   52 MiB; a card that is read-only,
//!   failing or missing.
//! * **Head unit** — a Glasses 2 head unit whose FPGA variant is not
//!   `normal` (its firmware failed to load), or a Glasses 3 head unit that
//!   is not connected.
//!
//! [`UnitHealth`] gathers what any model reports; [`alerts`] turns it into
//! [`Alert`]s.

use serde_json::Value;

use crate::g2_client::G2Status;
use crate::system::SystemStatus;
use crate::types::DeviceInfo;

/// When to warn. A Glasses 2 unit may carry its own thresholds in
/// `/api/system/conf`; [`Thresholds::from_g2_configuration`] reads them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thresholds {
    /// `0.0`–`1.0`.
    pub low_battery: f64,
    pub very_low_battery: f64,
    /// Bytes.
    pub low_storage: u64,
    pub very_low_storage: u64,
}

/// Bytes left at which a card counts as full.
pub const STORAGE_FULL: u64 = 54_525_952;

impl Default for Thresholds {
    fn default() -> Self {
        Self { low_battery: 0.30, very_low_battery: 0.10, low_storage: 1_000_000_000, very_low_storage: 300_000_000 }
    }
}

impl Thresholds {
    /// The unit's own thresholds from a Glasses 2 configuration
    /// (`low_battery_level_threshold`, …), the defaults for any it lacks.
    pub fn from_g2_configuration(conf: &Value) -> Self {
        let d = Self::default();
        let pct = |k: &str, or: f64| conf.get(k).and_then(Value::as_f64).map_or(or, |v| v / 100.0);
        let bytes = |k: &str, or: u64| conf.get(k).and_then(Value::as_u64).unwrap_or(or);
        Self {
            low_battery: pct("low_battery_level_threshold", d.low_battery),
            very_low_battery: pct("very_low_battery_level_threshold", d.very_low_battery),
            low_storage: bytes("low_available_disk_space_threshold", d.low_storage),
            very_low_storage: bytes("very_low_available_disk_space_threshold", d.very_low_storage),
        }
    }
}

/// The state of the storage card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardState {
    Available,
    ReadOnly,
    Error,
    /// No card, or the unit cannot tell.
    Missing,
}

/// Power, storage and head unit, from any model.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UnitHealth {
    /// `0.0`–`1.0`.
    pub battery_level: Option<f64>,
    /// Running on the battery; `None` when the unit does not say.
    pub on_battery: Option<bool>,
    pub storage_free: Option<u64>,
    pub card: Option<CardState>,
    /// What is wrong with the head unit, if anything.
    pub head_unit_problem: Option<String>,
}

impl From<&G2Status> for UnitHealth {
    fn from(s: &G2Status) -> Self {
        let text = |p: &str| s.raw.pointer(p).and_then(Value::as_str).map(str::to_ascii_lowercase);
        let card = text("/sys_storage/status").or_else(|| text("/sys_storage/state")).map(|c| match c.replace(['_', '-'], "").as_str() {
            "available" => CardState::Available,
            "readonly" => CardState::ReadOnly,
            "error" => CardState::Error,
            _ => CardState::Missing,
        });
        let variant = text("/sys_headunit/fpga_variant");
        Self {
            battery_level: s.battery_level,
            on_battery: text("/sys_battery/status").map(|b| b == "discharging"),
            storage_free: s.storage_free,
            card,
            head_unit_problem: variant.filter(|v| v != "normal").map(|v| format!("head unit firmware variant {v:?}")),
        }
    }
}

impl From<&SystemStatus> for UnitHealth {
    fn from(s: &SystemStatus) -> Self {
        Self {
            battery_level: s.battery_level,
            on_battery: s.charging.map(|c| !c),
            storage_free: s.storage_free,
            card: s.card_state.as_deref().map(g3_card),
            head_unit_problem: s.head_unit.as_deref().filter(|h| !h.eq_ignore_ascii_case("connected")).map(|h| format!("head unit {h}")),
        }
    }
}

impl From<&DeviceInfo> for UnitHealth {
    fn from(s: &DeviceInfo) -> Self {
        Self {
            battery_level: s.battery_level,
            on_battery: None,
            storage_free: s.storage_free,
            card: None,
            head_unit_problem: s.head_unit_state.as_deref().filter(|h| !h.eq_ignore_ascii_case("connected")).map(|h| format!("head unit {h}")),
        }
    }
}

fn g3_card(state: &str) -> CardState {
    match state.to_ascii_lowercase().replace(['_', '-'], "").as_str() {
        "available" => CardState::Available,
        "readonly" => CardState::ReadOnly,
        "error" | "failed" | "corrupt" => CardState::Error,
        _ => CardState::Missing,
    }
}

/// One warning.
#[derive(Debug, Clone, PartialEq)]
pub enum Alert {
    LowBattery(f64),
    VeryLowBattery(f64),
    LowStorage(u64),
    VeryLowStorage(u64),
    StorageFull(u64),
    StorageReadOnly,
    StorageError,
    StorageMissing,
    HeadUnit(String),
}

impl Alert {
    /// Whether recording is at risk now, rather than soon.
    pub fn is_critical(&self) -> bool {
        !matches!(self, Self::LowBattery(_) | Self::LowStorage(_))
    }

    pub fn message(&self) -> String {
        let gb = |b: &u64| format!("{:.2} GB", *b as f64 / 1e9);
        match self {
            Self::LowBattery(l) => format!("battery low: {:.0} %", l * 100.0),
            Self::VeryLowBattery(l) => format!("battery very low: {:.0} % — charge it", l * 100.0),
            Self::LowStorage(b) => format!("SD card filling up: {} free", gb(b)),
            Self::VeryLowStorage(b) => format!("SD card nearly full: {} free", gb(b)),
            Self::StorageFull(b) => format!("SD card full: {} free — recording stops", gb(b)),
            Self::StorageReadOnly => "SD card is read-only".into(),
            Self::StorageError => "SD card error".into(),
            Self::StorageMissing => "no SD card".into(),
            Self::HeadUnit(p) => p.clone(),
        }
    }
}

/// The warnings for a unit, most serious first.
pub fn alerts(h: &UnitHealth, t: &Thresholds) -> Vec<Alert> {
    let mut out = Vec::new();
    if let Some(p) = &h.head_unit_problem {
        out.push(Alert::HeadUnit(p.clone()));
    }
    match h.card {
        Some(CardState::ReadOnly) => out.push(Alert::StorageReadOnly),
        Some(CardState::Error) => out.push(Alert::StorageError),
        Some(CardState::Missing) => out.push(Alert::StorageMissing),
        Some(CardState::Available) | None => {
            if let Some(free) = h.storage_free {
                if free <= STORAGE_FULL {
                    out.push(Alert::StorageFull(free));
                } else if free <= t.very_low_storage {
                    out.push(Alert::VeryLowStorage(free));
                } else if free <= t.low_storage {
                    out.push(Alert::LowStorage(free));
                }
            }
        }
    }
    if let (Some(level), true) = (h.battery_level, h.on_battery.unwrap_or(true)) {
        if level <= t.very_low_battery + 1e-9 {
            out.push(Alert::VeryLowBattery(level));
        } else if level <= t.low_battery + 1e-9 {
            out.push(Alert::LowBattery(level));
        }
    }
    out.sort_by_key(|a| !a.is_critical());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn glasses2_status() {
        let st = G2Status::from_json(json!({
            "sys_battery": {"level": 8, "status": "discharging"},
            "sys_storage": {"remaining": 200_000_000u64, "status": "available"},
            "sys_headunit": {"fpga_variant": "normal"},
        }));
        let a = alerts(&UnitHealth::from(&st), &Thresholds::default());
        assert_eq!(a, [Alert::VeryLowStorage(200_000_000), Alert::VeryLowBattery(0.08)]);
        // Charging: no battery warning. Read-only card: no space warning.
        let st = G2Status::from_json(json!({
            "sys_battery": {"level": 8, "status": "charging"},
            "sys_storage": {"remaining": 10, "status": "readonly"},
            "sys_headunit": {"fpga_variant": "failsafe"},
        }));
        let a = alerts(&UnitHealth::from(&st), &Thresholds::default());
        assert_eq!(a.len(), 2);
        assert!(matches!(a[0], Alert::HeadUnit(_)) && a[1] == Alert::StorageReadOnly);
        let t = Thresholds::from_g2_configuration(&json!({"low_battery_level_threshold": 50}));
        assert_eq!(t.low_battery, 0.5);
    }

    #[test]
    fn glasses3_status() {
        let s = SystemStatus {
            battery_level: Some(0.25),
            charging: Some(false),
            storage_free: Some(40_000_000),
            card_state: Some("available".into()),
            head_unit: Some("connected".into()),
            ..Default::default()
        };
        let a = alerts(&UnitHealth::from(&s), &Thresholds::default());
        assert_eq!(a, [Alert::StorageFull(40_000_000), Alert::LowBattery(0.25)]);
        assert!(a[0].is_critical() && !a[1].is_critical());
        let none = SystemStatus { card_state: Some("not-inserted".into()), ..Default::default() };
        assert_eq!(alerts(&UnitHealth::from(&none), &Thresholds::default()), [Alert::StorageMissing]);
    }
}
