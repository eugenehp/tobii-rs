//! Finding Glasses 3 units on the local network with mDNS.
//!
//! The details below are the ones that make discovery work on a direct
//! cable:
//!
//! * One `PTR` query for `_tobii-g3api._tcp.local`, sent out of **every**
//!   interface — IPv4 to `224.0.0.251`, IPv6 to `ff02::fb` on each interface
//!   with a link-local address — and repeated every second for the scan
//!   window.
//! * From an ephemeral port rather than 5353, so the glasses answer the
//!   socket directly (an mDNS "legacy unicast" query, RFC 6762 §6.7) and no
//!   other mDNS responder on this machine is disturbed.
//! * The `A` and `AAAA` records of the answer give the unit's addresses, and
//!   their name — `TG03B-080200005381.local` — gives its serial.
//! * A link-local IPv6 address (`fe80::…`) only means something together with
//!   the interface it was heard on, so the answering socket's interface is
//!   attached to it as the scope. A unit plugged straight into a laptop with
//!   no DHCP has only this kind of address.
//!
//! The DNS codec is the minimum this needs — queries out, `A`, `AAAA`, `PTR`,
//! `SRV` and `TXT` in — so it is written here rather than pulled in.

use std::collections::BTreeMap;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use std::time::Duration;

use log::{debug, info};
use socket2::{Domain, Protocol, Socket, Type};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use crate::protocol::{HTTP_PORT, MDNS_IPV4_GROUP, MDNS_IPV6_GROUP, MDNS_PORT, MDNS_SERVICE};

// ── DNS codec ─────────────────────────────────────────────────────────────────

/// DNS record types this module reads.
pub mod rtype {
    pub const A: u16 = 1;
    pub const PTR: u16 = 12;
    pub const TXT: u16 = 16;
    pub const AAAA: u16 = 28;
    pub const SRV: u16 = 33;
}

const CLASS_IN: u16 = 1;

/// The data of one resource record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RData {
    A(Ipv4Addr),
    Aaaa(Ipv6Addr),
    Ptr(String),
    Srv { priority: u16, weight: u16, port: u16, target: String },
    Txt(Vec<String>),
    Other(u16),
}

/// One resource record from the answer, authority or additional section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// Owner name, without the trailing dot.
    pub name: String,
    pub data: RData,
    pub ttl: u32,
}

fn malformed(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("malformed DNS message: {what}"))
}

/// Encode a one-question query.
pub fn encode_query(name: &str, qtype: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + name.len() + 6);
    // id 0, flags 0 (standard query), one question, no records.
    out.extend_from_slice(&[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    for label in name.trim_end_matches('.').split('.') {
        out.push(label.len() as u8);
        out.extend_from_slice(label.as_bytes());
    }
    out.push(0);
    out.extend_from_slice(&qtype.to_be_bytes());
    out.extend_from_slice(&CLASS_IN.to_be_bytes());
    out
}

fn u16_at(msg: &[u8], at: usize) -> io::Result<u16> {
    msg.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]])).ok_or_else(|| malformed("truncated"))
}

fn u32_at(msg: &[u8], at: usize) -> io::Result<u32> {
    msg.get(at..at + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| malformed("truncated"))
}

/// Read a possibly-compressed name at `at`.
///
/// Returns the name and the offset just past it *in the original position* —
/// a compression pointer ends the name where it stands, wherever it points.
fn read_name(msg: &[u8], mut at: usize) -> io::Result<(String, usize)> {
    let mut labels: Vec<String> = vec![];
    let mut end = None;
    // A pointer can only point backwards to a well-formed message, but a
    // hostile one can loop; no real name has this many labels.
    for _ in 0..128 {
        let len = *msg.get(at).ok_or_else(|| malformed("name runs past end"))? as usize;
        match len {
            0 => {
                let end = end.unwrap_or(at + 1);
                return Ok((labels.join("."), end));
            }
            l if l & 0xC0 == 0xC0 => {
                let pointer = (u16_at(msg, at)? & 0x3FFF) as usize;
                end.get_or_insert(at + 2);
                at = pointer;
            }
            l => {
                let bytes = msg.get(at + 1..at + 1 + l).ok_or_else(|| malformed("label runs past end"))?;
                labels.push(String::from_utf8_lossy(bytes).into_owned());
                at += 1 + l;
            }
        }
    }
    Err(malformed("name compression loop"))
}

/// Decode every record in the answer, authority and additional sections.
///
/// Questions are skipped: a response may echo them, and nothing here needs
/// them.
pub fn decode_records(msg: &[u8]) -> io::Result<Vec<Record>> {
    let questions = u16_at(msg, 4)?;
    let records = u16_at(msg, 6)? as usize + u16_at(msg, 8)? as usize + u16_at(msg, 10)? as usize;

    let mut at = 12;
    for _ in 0..questions {
        let (_, next) = read_name(msg, at)?;
        at = next + 4;
    }

    let mut out = Vec::with_capacity(records);
    for _ in 0..records {
        let (name, next) = read_name(msg, at)?;
        let kind = u16_at(msg, next)?;
        let ttl = u32_at(msg, next + 4)?;
        let len = u16_at(msg, next + 8)? as usize;
        let start = next + 10;
        let rdata = msg.get(start..start + len).ok_or_else(|| malformed("record data runs past end"))?;

        let data = match kind {
            rtype::A if len == 4 => RData::A(Ipv4Addr::new(rdata[0], rdata[1], rdata[2], rdata[3])),
            rtype::AAAA if len == 16 => {
                let mut octets = [0u8; 16];
                octets.copy_from_slice(rdata);
                RData::Aaaa(Ipv6Addr::from(octets))
            }
            rtype::PTR => RData::Ptr(read_name(msg, start)?.0),
            rtype::SRV if len >= 6 => RData::Srv {
                priority: u16_at(msg, start)?,
                weight: u16_at(msg, start + 2)?,
                port: u16_at(msg, start + 4)?,
                target: read_name(msg, start + 6)?.0,
            },
            rtype::TXT => {
                let mut strings = vec![];
                let mut i = 0;
                while i < rdata.len() {
                    let l = rdata[i] as usize;
                    let s = rdata.get(i + 1..i + 1 + l).ok_or_else(|| malformed("TXT string"))?;
                    strings.push(String::from_utf8_lossy(s).into_owned());
                    i += 1 + l;
                }
                RData::Txt(strings)
            }
            other => RData::Other(other),
        };
        out.push(Record { name, data, ttl });
        at = start + len;
    }
    Ok(out)
}

// ── What a response tells us ──────────────────────────────────────────────────

/// One address of one unit, as heard on one interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sighting {
    /// The unit's host name without `.local` — its recording unit serial,
    /// e.g. `TG03B-080200005381`.
    pub name: String,
    /// Where its API is served. Link-local IPv6 addresses carry the scope of
    /// the interface they were heard on.
    pub addr: SocketAddr,
    /// Name of the local interface the answer arrived on, e.g. `en0`.
    pub interface: String,
}

fn is_ipv6_link_local(ip: &Ipv6Addr) -> bool {
    (ip.segments()[0] & 0xffc0) == 0xfe80
}

/// Pull G3 sightings out of one mDNS response.
///
/// A response counts only if it answers for the Glasses 3 service, since
/// anything on the network may reply to a multicast query.
pub fn sightings(records: &[Record], service: &str, scope_id: u32, interface: &str) -> Vec<Sighting> {
    let service = service.to_ascii_lowercase();
    let answers_for_g3 = records.iter().any(|r| {
        let name = r.name.to_ascii_lowercase();
        name == service || name.ends_with(&format!(".{service}"))
    });
    if !answers_for_g3 {
        return vec![];
    }

    // The service record says which port to use; the glasses serve on 80.
    let port = records
        .iter()
        .find_map(|r| match &r.data {
            RData::Srv { port, .. } if *port != 0 => Some(*port),
            _ => None,
        })
        .unwrap_or(HTTP_PORT);

    records
        .iter()
        .filter_map(|r| {
            let name = r.name.strip_suffix(".local")?.to_owned();
            let addr = match r.data {
                RData::A(ip) => SocketAddr::V4(SocketAddrV4::new(ip, port)),
                RData::Aaaa(ip) => {
                    let scope = if is_ipv6_link_local(&ip) { scope_id } else { 0 };
                    if is_ipv6_link_local(&ip) && scope == 0 {
                        // Unusable without an interface to go with it.
                        return None;
                    }
                    SocketAddr::V6(SocketAddrV6::new(ip, port, 0, scope))
                }
                _ => return None,
            };
            Some(Sighting { name, addr, interface: interface.to_owned() })
        })
        .collect()
}

// ── Sockets ───────────────────────────────────────────────────────────────────

/// One query socket bound to one interface address.
struct QuerySocket {
    socket: UdpSocket,
    group: SocketAddr,
    scope_id: u32,
    interface: String,
}

fn ipv4_socket(ip: Ipv4Addr) -> io::Result<UdpSocket> {
    let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    socket.set_nonblocking(true)?;
    socket.bind(&SocketAddr::V4(SocketAddrV4::new(ip, 0)).into())?;
    // Without this the OS picks the outgoing interface by its routing table,
    // which means one interface for every socket and a cable-connected unit
    // that is never asked.
    socket.set_multicast_if_v4(&ip)?;
    socket.set_multicast_ttl_v4(255)?;
    UdpSocket::from_std(socket.into())
}

/// An IPv6 socket that sends out of interface `scope_id`.
///
/// Bound to the unspecified address, not to one of the interface's own: the
/// kernel picks the link-local source for a link-local destination, and the
/// interface need not have an address anyone enumerated.
fn ipv6_socket(scope_id: u32) -> io::Result<UdpSocket> {
    let socket = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP))?;
    socket.set_nonblocking(true)?;
    socket.set_only_v6(true)?;
    socket.bind(&SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0)).into())?;
    socket.set_multicast_if_v6(scope_id)?;
    socket.set_multicast_hops_v6(255)?;
    UdpSocket::from_std(socket.into())
}

/// Every network interface, by name and index, loopback excluded.
///
/// From `if_nameindex` where there is one, because it lists interfaces
/// rather than addresses — an interface whose only address is link-local
/// IPv6 is still in it.
#[cfg(unix)]
pub fn interfaces() -> Vec<(String, u32)> {
    let mut out = vec![];
    // SAFETY: `if_nameindex` returns an array terminated by a zero entry, or
    // null; it is read up to the terminator and then freed exactly once.
    unsafe {
        let list = libc::if_nameindex();
        if list.is_null() {
            return out;
        }
        let mut entry = list;
        while (*entry).if_index != 0 && !(*entry).if_name.is_null() {
            let name = std::ffi::CStr::from_ptr((*entry).if_name).to_string_lossy().into_owned();
            out.push((name, (*entry).if_index));
            entry = entry.add(1);
        }
        libc::if_freenameindex(list);
    }
    out.retain(|(name, _)| !name.starts_with("lo"));
    out
}

#[cfg(not(unix))]
pub fn interfaces() -> Vec<(String, u32)> {
    let mut out: Vec<(String, u32)> =
        if_addrs::get_if_addrs().unwrap_or_default().into_iter().filter(|i| !i.is_loopback()).filter_map(|i| Some((i.name.clone(), i.index?))).collect();
    out.sort();
    out.dedup();
    out
}

/// A socket for every usable interface: one per IPv4 address, and one per
/// interface for IPv6 link-local. Interfaces that refuse are skipped, not
/// fatal — a laptop has a dozen virtual interfaces and many will refuse.
fn query_sockets() -> io::Result<Vec<QuerySocket>> {
    let mut out = vec![];
    for iface in if_addrs::get_if_addrs()? {
        let IpAddr::V4(ip) = iface.ip() else { continue };
        if iface.is_loopback() {
            continue;
        }
        match ipv4_socket(ip) {
            Ok(socket) => out.push(QuerySocket {
                socket,
                group: SocketAddr::V4(SocketAddrV4::new(MDNS_IPV4_GROUP, MDNS_PORT)),
                scope_id: iface.index.unwrap_or(0),
                interface: iface.name.clone(),
            }),
            Err(e) => debug!("mdns: skipping {} {ip}: {e}", iface.name),
        }
    }
    for (name, index) in interfaces() {
        match ipv6_socket(index) {
            Ok(socket) => out.push(QuerySocket {
                socket,
                group: SocketAddr::V6(SocketAddrV6::new(MDNS_IPV6_GROUP, MDNS_PORT, 0, index)),
                scope_id: index,
                interface: name,
            }),
            Err(e) => debug!("mdns: skipping {name} (IPv6): {e}"),
        }
    }
    Ok(out)
}

/// Query every interface for Glasses 3 units for `window`, returning every
/// address heard, grouped by unit name.
///
/// With `first_only`, returns shortly after the first unit answers.
pub async fn browse(window: Duration, first_only: bool) -> io::Result<BTreeMap<String, Vec<Sighting>>> {
    browse_service(MDNS_SERVICE, window, first_only).await
}

/// [`browse`] for any DNS-SD service type, e.g. `_ssh._tcp.local` — useful
/// for checking that discovery works at all on a network with no glasses.
pub async fn browse_service(service: &str, window: Duration, first_only: bool) -> io::Result<BTreeMap<String, Vec<Sighting>>> {
    let sockets = query_sockets()?;
    if sockets.is_empty() {
        return Err(io::Error::new(io::ErrorKind::NotFound, "no network interface to query on"));
    }
    info!("mdns: querying {service} on {} socket(s)", sockets.len());

    let query = encode_query(service, rtype::PTR);
    let service = service.to_owned();
    let (found_tx, mut found_rx) = mpsc::unbounded_channel::<Sighting>();

    let mut tasks = vec![];
    for qs in sockets {
        let found_tx = found_tx.clone();
        let query = query.clone();
        let service = service.clone();
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; 9000];
            let mut resend = tokio::time::interval(Duration::from_secs(1));
            loop {
                tokio::select! {
                    _ = resend.tick() => {
                        if let Err(e) = qs.socket.send_to(&query, qs.group).await {
                            debug!("mdns: send on {} failed: {e}", qs.interface);
                        }
                    }
                    got = qs.socket.recv_from(&mut buf) => {
                        let Ok((len, from)) = got else { continue };
                        match decode_records(&buf[..len]) {
                            Ok(records) => {
                                for s in sightings(&records, &service, qs.scope_id, &qs.interface) {
                                    debug!("mdns: {} at {} (from {from} on {})", s.name, s.addr, s.interface);
                                    let _ = found_tx.send(s);
                                }
                            }
                            Err(e) => debug!("mdns: undecodable reply from {from}: {e}"),
                        }
                    }
                }
            }
        }));
    }
    drop(found_tx);

    let mut found: BTreeMap<String, Vec<Sighting>> = BTreeMap::new();
    let deadline = tokio::time::sleep(window);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            _ = &mut deadline => break,
            sighting = found_rx.recv() => {
                let Some(s) = sighting else { break };
                let seen = found.entry(s.name.clone()).or_default();
                if !seen.iter().any(|x| x.addr == s.addr) {
                    info!("mdns: found {} at {} on {}", s.name, s.addr, s.interface);
                    seen.push(s);
                }
                if first_only {
                    // Give the other interfaces a moment to answer too, so
                    // the unit arrives with all its addresses.
                    let soon = tokio::time::Instant::now() + Duration::from_millis(300);
                    if soon < deadline.deadline() {
                        deadline.as_mut().reset(soon);
                    }
                }
            }
        }
    }
    for task in tasks {
        task.abort();
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build the response Tobii's source quotes as an example, in wire form:
    /// PTR, SRV, AAAA and A for `TG03B-080200005381`, with name compression.
    fn example_response() -> Vec<u8> {
        let mut m = vec![0, 0, 0x84, 0, 0, 0, 0, 4, 0, 0, 0, 0];
        // PTR  _tobii-g3api._tcp.local → TG03B-080200005381._tobii-g3api._tcp.local
        let service_at = m.len();
        for l in ["_tobii-g3api", "_tcp", "local"] {
            m.push(l.len() as u8);
            m.extend_from_slice(l.as_bytes());
        }
        m.push(0);
        m.extend_from_slice(&[0, 12, 0, 1, 0, 0, 0, 10]);
        let instance = b"TG03B-080200005381";
        m.extend_from_slice(&((instance.len() + 1 + 2) as u16).to_be_bytes());
        let instance_at = m.len();
        m.push(instance.len() as u8);
        m.extend_from_slice(instance);
        m.extend_from_slice(&[0xC0, service_at as u8]);
        // SRV  instance → port 80, target TG03B-080200005381.local
        m.extend_from_slice(&[0xC0, instance_at as u8]);
        m.extend_from_slice(&[0, 33, 0, 1, 0, 0, 0, 10]);
        let target_len = 1 + instance.len() + 1 + 5 + 1;
        m.extend_from_slice(&((6 + target_len) as u16).to_be_bytes());
        m.extend_from_slice(&[0, 0, 0, 0, 0, 80]);
        let host_at = m.len();
        m.push(instance.len() as u8);
        m.extend_from_slice(instance);
        m.push(5);
        m.extend_from_slice(b"local");
        m.push(0);
        // AAAA host → fe80::76fe:48ff:fe47:6988
        m.extend_from_slice(&[0xC0, host_at as u8]);
        m.extend_from_slice(&[0, 28, 0x80, 1, 0, 0, 0, 10, 0, 16]);
        m.extend_from_slice(&"fe80::76fe:48ff:fe47:6988".parse::<Ipv6Addr>().unwrap().octets());
        // A host → 192.168.1.16
        m.extend_from_slice(&[0xC0, host_at as u8]);
        m.extend_from_slice(&[0, 1, 0x80, 1, 0, 0, 0, 10, 0, 4, 192, 168, 1, 16]);
        m
    }

    #[test]
    fn query_encoding() {
        let q = encode_query(MDNS_SERVICE, rtype::PTR);
        assert_eq!(&q[..12], &[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&q[12..25], b"\x0c_tobii-g3api");
        assert_eq!(&q[q.len() - 4..], &[0, 12, 0, 1]);
    }

    #[test]
    fn decodes_example_response() {
        let records = decode_records(&example_response()).unwrap();
        assert_eq!(records.len(), 4);
        assert_eq!(records[0].data, RData::Ptr("TG03B-080200005381._tobii-g3api._tcp.local".into()));
        assert!(matches!(&records[1].data, RData::Srv { port: 80, target, .. } if target == "TG03B-080200005381.local"));
        assert_eq!(records[3].data, RData::A(Ipv4Addr::new(192, 168, 1, 16)));
    }

    #[test]
    fn link_local_gets_the_interface_scope() {
        let records = decode_records(&example_response()).unwrap();
        let found = sightings(&records, MDNS_SERVICE, 7, "en7");
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|s| s.name == "TG03B-080200005381"));
        let v6 = found.iter().find(|s| s.addr.is_ipv6()).unwrap();
        assert_eq!(v6.addr.to_string(), "[fe80::76fe:48ff:fe47:6988%7]:80");

        // No interface to scope it to: the link-local address is dropped.
        assert_eq!(sightings(&records, MDNS_SERVICE, 0, "?").len(), 1);
    }

    #[test]
    fn ignores_other_services() {
        let records = vec![Record { name: "printer.local".into(), data: RData::A(Ipv4Addr::new(10, 0, 0, 2)), ttl: 10 }];
        assert!(sightings(&records, MDNS_SERVICE, 0, "en0").is_empty());
    }

    /// Discovery against whatever this machine's own mDNS responder
    /// advertises — it proves the sockets send and receive, with no glasses.
    /// `cargo test -- --ignored live_browse` on a Mac with Remote Login on.
    #[tokio::test]
    #[ignore = "needs a network and a local _ssh._tcp responder"]
    async fn live_browse() {
        let found = browse_service("_ssh._tcp.local", Duration::from_secs(2), false).await.unwrap();
        for (name, seen) in &found {
            for s in seen {
                println!("{name}  {}  ({})", s.addr, s.interface);
            }
        }
        assert!(!found.is_empty(), "nothing answered for _ssh._tcp.local");
    }

    #[test]
    fn rejects_pointer_loops() {
        let mut m = vec![0, 0, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        m.extend_from_slice(&[0xC0, 12]); // points at itself
        assert!(decode_records(&m).is_err());
    }
}
