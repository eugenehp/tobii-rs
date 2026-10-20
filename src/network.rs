//! The unit's networking: Wi-Fi, Ethernet, and switching between them.
//!
//! The unit's networking, as methods on [`G3Handle`]. A unit can
//! be its own Wi-Fi access point (configuration id `default-ap`), join a
//! Wi-Fi network, or use Ethernet — on a router, or straight into a computer
//! with link-local addressing (configuration id `default-link-local`, a
//! direct Ethernet connection, DEC).
//!
//! Configurations are the unit's saved settings, networks are what its
//! Wi-Fi radio currently sees; both are child nodes listed by `GET`.
//!
//! Changing the network a unit is reached over drops the connection to it —
//! expect [`crate::types::G3Event::Disconnected`] and reconnect at the new
//! address.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use crate::g3_client::G3Handle;

pub const WIFI: &str = "/network/wifi";
pub const ETHERNET: &str = "/network/ethernet";

/// Configuration id of the unit's own access point.
pub const ACCESS_POINT_ID: &str = "default-ap";
/// Configuration id of direct-cable link-local Ethernet.
pub const DIRECT_CABLE_ID: &str = "default-link-local";

/// One interface's state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InterfaceStatus {
    /// `"connected"`, `"disconnected"`, `"connecting"`, … as the unit says.
    pub state: Option<String>,
    /// Why, when it says: `"none"`, `"no-secrets"`, …
    pub reason: Option<String>,
    pub ipv4: Option<String>,
    pub ipv6: Option<String>,
    /// UUID of the configuration in use.
    pub active_configuration: Option<String>,
}

/// A saved network configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkConfiguration {
    pub uuid: String,
    /// Its name: `default-ap`, `default-link-local`, or one the unit made
    /// when a network was joined.
    pub id: Option<String>,
    /// Wi-Fi only.
    pub ssid_name: Option<String>,
    /// Wi-Fi only: the unit is the access point.
    pub access_point: Option<bool>,
}

/// A Wi-Fi network in range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WifiNetwork {
    pub uuid: String,
    pub name: Option<String>,
    pub ssid_name: Option<String>,
    /// `0`–`100`.
    pub strength: Option<u64>,
    /// `"wpa-psk"`, `"open"`, or `"unknown"`.
    pub security: Option<String>,
}

fn string(v: Option<Value>) -> Option<String> {
    v.and_then(|v| v.as_str().map(str::to_owned)).filter(|s| !s.is_empty())
}

fn ok(what: &str, v: Value) -> Result<()> {
    match v {
        // Some actions answer with nothing on success.
        Value::Bool(true) | Value::Null | Value::Array(_) => Ok(()),
        other => bail!("{what}: the unit refused ({other})"),
    }
}

impl G3Handle {
    async fn children_of(&self, node: &str) -> Result<Vec<String>> {
        Ok(self
            .get(node)
            .await?
            .get("children")
            .and_then(Value::as_array)
            .map(|c| c.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
            .unwrap_or_default())
    }

    async fn interface_status(&self, node: &str) -> Result<InterfaceStatus> {
        let get = |m: &str| {
            let path = format!("{node}.{m}");
            async move { self.get(&path).await.ok() }
        };
        let (state, reason, ipv4, ipv6, active) =
            tokio::join!(get("state"), get("state-reason"), get("ipv4-address"), get("ipv6-address"), get("active-configuration"),);
        if state.is_none() && ipv4.is_none() {
            bail!("{node}: the unit does not report this interface");
        }
        Ok(InterfaceStatus { state: string(state), reason: string(reason), ipv4: string(ipv4), ipv6: string(ipv6), active_configuration: string(active) })
    }

    pub async fn wifi_status(&self) -> Result<InterfaceStatus> {
        self.interface_status(WIFI).await
    }

    pub async fn ethernet_status(&self) -> Result<InterfaceStatus> {
        self.interface_status(ETHERNET).await
    }

    async fn configurations(&self, node: &str) -> Result<Vec<NetworkConfiguration>> {
        let base = format!("{node}/configurations");
        let mut out = vec![];
        for uuid in self.children_of(&base).await? {
            let get = |m: &str| {
                let path = format!("{base}/{uuid}.{m}");
                async move { self.get(&path).await.ok() }
            };
            let (id, ssid, ap) = tokio::join!(get("id"), get("ssid-name"), get("access-point"));
            out.push(NetworkConfiguration { id: string(id), ssid_name: string(ssid), access_point: ap.and_then(|v| v.as_bool()), uuid });
        }
        Ok(out)
    }

    /// Saved Wi-Fi configurations.
    pub async fn wifi_configurations(&self) -> Result<Vec<NetworkConfiguration>> {
        self.configurations(WIFI).await
    }

    /// Saved Ethernet configurations.
    pub async fn ethernet_configurations(&self) -> Result<Vec<NetworkConfiguration>> {
        self.configurations(ETHERNET).await
    }

    /// The Wi-Fi networks the unit sees, strongest first.
    pub async fn wifi_networks(&self) -> Result<Vec<WifiNetwork>> {
        let base = format!("{WIFI}/networks");
        let mut out = vec![];
        for uuid in self.children_of(&base).await? {
            let get = |m: &str| {
                let path = format!("{base}/{uuid}.{m}");
                async move { self.get(&path).await.ok() }
            };
            let (name, ssid, strength, security) = tokio::join!(get("name"), get("ssid-name"), get("strength"), get("security"));
            out.push(WifiNetwork {
                name: string(name),
                ssid_name: string(ssid),
                strength: strength.and_then(|v| v.as_u64()),
                security: string(security),
                uuid,
            });
        }
        out.sort_by_key(|n| std::cmp::Reverse(n.strength));
        Ok(out)
    }

    /// Join a Wi-Fi network the unit sees (`network/wifi!connect-network`).
    /// `psk` is the passphrase; empty for an open network.
    pub async fn join_wifi_network(&self, network_uuid: &str, psk: &str) -> Result<()> {
        ok("join Wi-Fi", self.call(&format!("{WIFI}!connect-network"), vec![json!(network_uuid), json!(psk)]).await?)
    }

    /// Join a network by its name, as a person would.
    pub async fn join_wifi(&self, ssid: &str, psk: &str) -> Result<()> {
        let networks = self.wifi_networks().await?;
        let network = networks
            .iter()
            .find(|n| n.ssid_name.as_deref() == Some(ssid) || n.name.as_deref() == Some(ssid))
            .ok_or_else(|| anyhow!("the unit does not see a network named {ssid:?}"))?;
        self.join_wifi_network(&network.uuid, psk).await
    }

    /// Switch Wi-Fi to a saved configuration (`network/wifi!connect`).
    pub async fn connect_wifi_configuration(&self, configuration_uuid: &str) -> Result<()> {
        ok("connect Wi-Fi", self.call(&format!("{WIFI}!connect"), vec![json!(configuration_uuid)]).await?)
    }

    pub async fn disconnect_wifi(&self) -> Result<()> {
        ok("disconnect Wi-Fi", self.call(&format!("{WIFI}!disconnect"), vec![]).await?)
    }

    /// Make the unit its own access point again.
    pub async fn use_access_point(&self) -> Result<()> {
        let configs = self.wifi_configurations().await?;
        let ap = configs
            .iter()
            .find(|c| c.id.as_deref() == Some(ACCESS_POINT_ID) || c.access_point == Some(true))
            .ok_or_else(|| anyhow!("the unit has no access point configuration"))?;
        self.connect_wifi_configuration(&ap.uuid).await
    }

    /// Whether Wi-Fi is currently the unit's own access point.
    pub async fn is_access_point(&self) -> Result<bool> {
        let Some(active) = self.wifi_status().await?.active_configuration else {
            return Ok(false);
        };
        Ok(self.wifi_configurations().await?.iter().any(|c| c.uuid == active && c.access_point == Some(true)))
    }

    /// Find an Ethernet configuration's UUID by its id
    /// (`network/ethernet/configurations!find-by-id`), falling back to
    /// reading every configuration's id.
    pub async fn find_ethernet_configuration(&self, id: &str) -> Result<String> {
        let found = self.call(&format!("{ETHERNET}/configurations!find-by-id"), vec![json!(id)]).await;
        if let Ok(Value::String(uuid)) = found {
            if !uuid.is_empty() {
                return Ok(uuid);
            }
        }
        self.ethernet_configurations()
            .await?
            .into_iter()
            .find(|c| c.id.as_deref() == Some(id))
            .map(|c| c.uuid)
            .ok_or_else(|| anyhow!("no Ethernet configuration {id:?}"))
    }

    pub async fn connect_ethernet_configuration(&self, configuration_uuid: &str) -> Result<()> {
        ok("connect Ethernet", self.call(&format!("{ETHERNET}!connect"), vec![json!(configuration_uuid)]).await?)
    }

    pub async fn disconnect_ethernet(&self) -> Result<()> {
        ok("disconnect Ethernet", self.call(&format!("{ETHERNET}!disconnect"), vec![]).await?)
    }

    /// Switch Ethernet to link-local addressing, for a cable straight into a
    /// computer — the fallback for a unit on a network it cannot reach
    /// well.
    pub async fn use_direct_cable(&self) -> Result<()> {
        let uuid = self.find_ethernet_configuration(DIRECT_CABLE_ID).await?;
        self.connect_ethernet_configuration(&uuid).await
    }

    /// Reset all network settings to the factory defaults
    /// (`network!reset`). The unit comes back as its own access point.
    pub async fn reset_network(&self) -> Result<()> {
        ok("network reset", self.call("/network!reset", vec![]).await?)
    }
}
