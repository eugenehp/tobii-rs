//! Live scene video over RTSP.
//!
//! The unit serves its live streams over RTSP on port 8554 (`/live/all`:
//! scene camera, eye cameras, gaze and more; `/live/scene`: the scene camera
//! alone). The unit also speaks WebRTC — see [`crate::webrtc`] for that
//! signalling — but RTSP needs no media stack: this module is a small
//! RTSP client and H.264 depacketiser, and the frames are decoded like recorded
//! video (see [`crate::video::preferred_backend`]).
//!
//! * [`RtspStream`] — connect, pick the largest H.264 video track (the scene
//!   camera), and read whole access units. Portable.
//! * [`G2VideoStream`] — a Glasses 2 unit's live video: H.264 in MPEG-TS
//!   over UDP. Portable.
//! * [`LiveVideo`] — a background thread decoding either, holding the latest
//!   frame. With the `video` feature.
//!
//! The RTSP paths and port are those Tobii documents for the Glasses 3;
//! they have not been tried against a unit here.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;

/// Port the unit serves RTSP on.
pub const RTSP_PORT: u16 = 8554;
/// The stream with everything.
pub const LIVE_ALL: &str = "/live/all";
/// The scene camera alone.
pub const LIVE_SCENE: &str = "/live/scene";

// ── SPS ───────────────────────────────────────────────────────────────────────

/// Undo emulation prevention: `00 00 03` → `00 00`.
fn unescape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Result<u32> {
        let byte = *self.data.get(self.at / 8).ok_or_else(|| anyhow!("SPS truncated"))?;
        let b = (byte >> (7 - self.at % 8)) & 1;
        self.at += 1;
        Ok(u32::from(b))
    }
    fn bits(&mut self, n: u32) -> Result<u32> {
        (0..n).try_fold(0, |acc, _| Ok((acc << 1) | self.bit()?))
    }
    fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                bail!("SPS: bad Exp-Golomb code");
            }
        }
        Ok((1u32 << zeros) - 1 + self.bits(zeros)?)
    }
    fn se(&mut self) -> Result<i32> {
        let v = self.ue()?;
        Ok(if v % 2 == 1 { v.div_ceil(2) as i32 } else { -((v / 2) as i32) })
    }
}

/// Picture size from an H.264 sequence parameter set (with its NAL header).
pub fn sps_dimensions(sps: &[u8]) -> Result<(u32, u32)> {
    let data = unescape(sps.get(1..).ok_or_else(|| anyhow!("empty SPS"))?);
    let mut b = Bits { data: &data, at: 0 };
    let profile = b.bits(8)?;
    b.bits(16)?; // constraints, level
    b.ue()?; // seq_parameter_set_id
    let mut chroma = 1;
    if [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135].contains(&profile) {
        chroma = b.ue()?;
        if chroma == 3 {
            b.bit()?;
        }
        b.ue()?;
        b.ue()?; // bit depths
        b.bit()?;
        if b.bit()? == 1 {
            for i in 0..if chroma == 3 { 12 } else { 8 } {
                if b.bit()? == 1 {
                    let size = if i < 6 { 16 } else { 64 };
                    let (mut last, mut next) = (8i32, 8i32);
                    for _ in 0..size {
                        if next != 0 {
                            next = (last + b.se()? + 256) % 256;
                        }
                        last = if next == 0 { last } else { next };
                    }
                }
            }
        }
    }
    b.ue()?; // log2_max_frame_num
    match b.ue()? {
        0 => {
            b.ue()?;
        }
        1 => {
            b.bit()?;
            b.se()?;
            b.se()?;
            for _ in 0..b.ue()? {
                b.se()?;
            }
        }
        _ => {}
    }
    b.ue()?; // max_num_ref_frames
    b.bit()?;
    let w_mbs = b.ue()? + 1;
    let h_units = b.ue()? + 1;
    let frame_mbs_only = b.bit()?;
    if frame_mbs_only == 0 {
        b.bit()?;
    }
    b.bit()?;
    let (mut l, mut r, mut t, mut bo) = (0, 0, 0, 0);
    if b.bit()? == 1 {
        l = b.ue()?;
        r = b.ue()?;
        t = b.ue()?;
        bo = b.ue()?;
    }
    let (cx, cy) = match chroma {
        0 => (1, 2 - frame_mbs_only),
        1 => (2, 2 * (2 - frame_mbs_only)),
        2 => (2, 2 - frame_mbs_only),
        _ => (1, 2 - frame_mbs_only),
    };
    let width = w_mbs * 16 - cx * (l + r);
    let height = (2 - frame_mbs_only) * h_units * 16 - cy * (t + bo);
    Ok((width, height))
}

// ── SDP ───────────────────────────────────────────────────────────────────────

/// One H.264 video track from an SDP description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdpVideo {
    pub control: String,
    pub payload_type: u8,
    pub sps: Option<Vec<u8>>,
    pub pps: Option<Vec<u8>>,
}

/// The H.264 video tracks an SDP describes.
pub fn parse_sdp_video(sdp: &str) -> Vec<SdpVideo> {
    let mut out = vec![];
    let mut current: Option<(SdpVideo, bool)> = None; // (track, is H.264)
    let flush = |current: &mut Option<(SdpVideo, bool)>, out: &mut Vec<SdpVideo>| {
        if let Some((v, true)) = current.take() {
            out.push(v);
        }
    };
    for line in sdp.lines().map(str::trim) {
        if let Some(m) = line.strip_prefix("m=") {
            flush(&mut current, &mut out);
            let mut f = m.split_whitespace();
            if f.next() == Some("video") {
                let pt = f.nth(2).and_then(|p| p.parse().ok()).unwrap_or(96);
                current = Some((SdpVideo { control: String::new(), payload_type: pt, sps: None, pps: None }, false));
            }
            continue;
        }
        let Some((v, h264)) = current.as_mut() else { continue };
        if let Some(c) = line.strip_prefix("a=control:") {
            v.control = c.to_owned();
        } else if let Some(map) = line.strip_prefix("a=rtpmap:") {
            if map.to_ascii_uppercase().contains("H264/") {
                *h264 = true;
            }
        } else if let Some(fmtp) = line.strip_prefix("a=fmtp:") {
            if let Some(sets) = fmtp.split(';').map(str::trim).find_map(|p| p.split_once(' ').map(|x| x.1).unwrap_or(p).strip_prefix("sprop-parameter-sets=")) {
                let engine = base64::engine::general_purpose::STANDARD;
                for set in sets.split(',') {
                    let Ok(nal) = engine.decode(set.trim()) else { continue };
                    match nal.first().map(|h| h & 0x1f) {
                        Some(7) => v.sps = Some(nal),
                        Some(8) => v.pps = Some(nal),
                        _ => {}
                    }
                }
            }
        }
    }
    flush(&mut current, &mut out);
    out
}

// ── RTSP ──────────────────────────────────────────────────────────────────────

/// One H.264 access unit: the NAL units of one picture.
#[derive(Debug, Clone)]
pub struct AccessUnit {
    /// Seconds since the stream started.
    pub time: f64,
    /// RTP timestamp, 90 kHz, unwrapped.
    pub rtp_time: i64,
    /// NAL units without start codes, SPS and PPS included when sent.
    pub nals: Vec<Vec<u8>>,
    /// Contains an IDR picture.
    pub keyframe: bool,
}

/// An RTSP session playing one H.264 track over TCP.
pub struct RtspStream {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    url: String,
    session: String,
    cseq: u32,
    payload_type: u8,
    pub sps: Option<Vec<u8>>,
    pub pps: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    // depacketisation
    current: Vec<Vec<u8>>,
    current_ts: Option<u32>,
    fragment: Option<Vec<u8>>,
    first_ts: Option<i64>,
    last_ts: Option<(u32, i64)>,
    last_keepalive: std::time::Instant,
}

/// What an RTSP reply said.
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

fn host_of(addr: SocketAddr) -> String {
    match addr {
        SocketAddr::V4(a) => format!("{}:{}", a.ip(), a.port()),
        SocketAddr::V6(a) => format!("[{}]:{}", a.ip(), a.port()),
    }
}

impl RtspStream {
    /// Connect to `rtsp://addr<path>` and start playing its largest H.264
    /// video track.
    pub fn connect(addr: SocketAddr, path: &str) -> Result<Self> {
        let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).with_context(|| format!("RTSP connect to {addr}"))?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        let url = format!("rtsp://{}{}", host_of(addr), path);
        let mut s = Self {
            reader: BufReader::new(stream.try_clone()?),
            writer: stream,
            url: url.clone(),
            session: String::new(),
            cseq: 0,
            payload_type: 96,
            sps: None,
            pps: None,
            width: 0,
            height: 0,
            current: vec![],
            current_ts: None,
            fragment: None,
            first_ts: None,
            last_ts: None,
            last_keepalive: std::time::Instant::now(),
        };

        s.request("OPTIONS", &url, &[])?;
        let described = s.request("DESCRIBE", &url, &[("Accept", "application/sdp")])?;
        let base = described.header("Content-Base").unwrap_or(&url).trim_end_matches('/').to_owned();
        let mut tracks = parse_sdp_video(&described.body);
        if tracks.is_empty() {
            bail!("{url}: no H.264 video in the stream description");
        }
        // The scene camera is the largest picture; eye cameras are smaller.
        tracks.sort_by_key(|t| std::cmp::Reverse(t.sps.as_deref().and_then(|s| sps_dimensions(s).ok()).map(|(w, h)| w * h).unwrap_or(0)));
        let track = tracks.swap_remove(0);
        let control = match track.control.as_str() {
            "" | "*" => base.clone(),
            c if c.starts_with("rtsp://") => c.to_owned(),
            c => format!("{base}/{c}"),
        };
        s.payload_type = track.payload_type;
        if let Some(sps) = &track.sps {
            (s.width, s.height) = sps_dimensions(sps)?;
        }
        s.sps = track.sps;
        s.pps = track.pps;

        let setup = s.request("SETUP", &control, &[("Transport", "RTP/AVP/TCP;unicast;interleaved=0-1")])?;
        s.session = setup.header("Session").ok_or_else(|| anyhow!("SETUP: no session"))?.split(';').next().unwrap_or("").trim().to_owned();
        let session = s.session.clone();
        s.request("PLAY", &base, &[("Session", &session), ("Range", "npt=0.000-")])?;
        Ok(s)
    }

    fn send(&mut self, method: &str, url: &str, headers: &[(&str, &str)]) -> Result<()> {
        self.cseq += 1;
        let mut msg = format!("{method} {url} RTSP/1.0\r\nCSeq: {}\r\nUser-Agent: tobii\r\n", self.cseq);
        for (k, v) in headers {
            msg += &format!("{k}: {v}\r\n");
        }
        msg += "\r\n";
        self.writer.write_all(msg.as_bytes())?;
        Ok(())
    }

    fn request(&mut self, method: &str, url: &str, headers: &[(&str, &str)]) -> Result<Reply> {
        self.send(method, url, headers)?;
        loop {
            // Interleaved data may already be flowing; skip it.
            if self.peek_byte()? == b'$' {
                self.read_interleaved()?;
                continue;
            }
            let reply = self.read_reply()?;
            if !(200..300).contains(&reply.status) {
                bail!("{method} {url}: RTSP {}", reply.status);
            }
            return Ok(reply);
        }
    }

    fn peek_byte(&mut self) -> Result<u8> {
        let buf = self.reader.fill_buf()?;
        buf.first().copied().ok_or_else(|| anyhow!("RTSP connection closed"))
    }

    fn read_reply(&mut self) -> Result<Reply> {
        let mut line = String::new();
        self.reader.read_line(&mut line)?;
        let status = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| anyhow!("bad RTSP reply {line:?}"))?;
        let mut headers = vec![];
        loop {
            line.clear();
            self.reader.read_line(&mut line)?;
            let l = line.trim_end();
            if l.is_empty() {
                break;
            }
            if let Some((k, v)) = l.split_once(':') {
                headers.push((k.trim().to_owned(), v.trim().to_owned()));
            }
        }
        let length: usize = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("Content-Length")).and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
        let mut body = vec![0u8; length];
        self.reader.read_exact(&mut body)?;
        Ok(Reply { status, headers, body: String::from_utf8_lossy(&body).into_owned() })
    }

    /// One `$`-framed packet: `(channel, payload)`.
    fn read_interleaved(&mut self) -> Result<(u8, Vec<u8>)> {
        let mut head = [0u8; 4];
        self.reader.read_exact(&mut head)?;
        let len = u16::from_be_bytes([head[2], head[3]]) as usize;
        let mut payload = vec![0u8; len];
        self.reader.read_exact(&mut payload)?;
        Ok((head[1], payload))
    }

    /// The next whole access unit.
    pub fn next_access_unit(&mut self) -> Result<AccessUnit> {
        loop {
            if self.last_keepalive.elapsed() > Duration::from_secs(20) {
                // Sessions time out without traffic from the client.
                let session = self.session.clone();
                let url = self.url.clone();
                self.send("GET_PARAMETER", &url, &[("Session", &session)])?;
                self.last_keepalive = std::time::Instant::now();
            }
            if self.peek_byte()? != b'$' {
                self.read_reply()?; // a keepalive's answer
                continue;
            }
            let (channel, packet) = self.read_interleaved()?;
            if channel != 0 || packet.len() < 12 {
                continue; // RTCP, or not RTP
            }
            if let Some(au) = self.depacketise(&packet) {
                return Ok(au);
            }
        }
    }

    /// Feed one RTP packet; returns an access unit when one completes.
    fn depacketise(&mut self, packet: &[u8]) -> Option<AccessUnit> {
        let csrc = (packet[0] & 0x0f) as usize;
        let extension = packet[0] & 0x10 != 0;
        let padding = packet[0] & 0x20 != 0;
        let marker = packet[1] & 0x80 != 0;
        if packet[1] & 0x7f != self.payload_type {
            return None;
        }
        let ts = u32::from_be_bytes([packet[4], packet[5], packet[6], packet[7]]);
        let mut start = 12 + csrc * 4;
        if extension {
            let len = u16::from_be_bytes([*packet.get(start + 2)?, *packet.get(start + 3)?]) as usize;
            start += 4 + len * 4;
        }
        let mut end = packet.len();
        if padding {
            end = end.saturating_sub(*packet.last()? as usize);
        }
        let payload = packet.get(start..end)?;

        // A new timestamp closes the previous picture, marker or not.
        let mut done = None;
        if self.current_ts.is_some_and(|t| t != ts) && !self.current.is_empty() {
            done = self.finish();
        }
        self.current_ts = Some(ts);

        let kind = payload.first()? & 0x1f;
        match kind {
            1..=23 => self.current.push(payload.to_vec()),
            24 => {
                // STAP-A: [size][NAL]…
                let mut at = 1;
                while at + 2 <= payload.len() {
                    let n = u16::from_be_bytes([payload[at], payload[at + 1]]) as usize;
                    at += 2;
                    if let Some(nal) = payload.get(at..at + n) {
                        self.current.push(nal.to_vec());
                    }
                    at += n;
                }
            }
            28 => {
                // FU-A: indicator, header, fragment.
                let header = *payload.get(1)?;
                if header & 0x80 != 0 {
                    let mut nal = vec![(payload[0] & 0xe0) | (header & 0x1f)];
                    nal.extend_from_slice(payload.get(2..)?);
                    self.fragment = Some(nal);
                } else if let Some(nal) = self.fragment.as_mut() {
                    nal.extend_from_slice(payload.get(2..)?);
                }
                if header & 0x40 != 0 {
                    if let Some(nal) = self.fragment.take() {
                        self.current.push(nal);
                    }
                }
            }
            _ => {}
        }
        if marker && done.is_none() {
            done = self.finish();
        }
        done
    }

    fn finish(&mut self) -> Option<AccessUnit> {
        let nals = std::mem::take(&mut self.current);
        let ts = self.current_ts?;
        let unwrapped = match self.last_ts {
            None => i64::from(ts),
            Some((prev, prev_unwrapped)) => prev_unwrapped + i64::from(ts.wrapping_sub(prev) as i32),
        };
        self.last_ts = Some((ts, unwrapped));
        let first = *self.first_ts.get_or_insert(unwrapped);
        for nal in &nals {
            match nal.first().map(|h| h & 0x1f) {
                Some(7) => {
                    if let Ok((w, h)) = sps_dimensions(nal) {
                        (self.width, self.height) = (w, h);
                    }
                    self.sps = Some(nal.clone());
                }
                Some(8) => self.pps = Some(nal.clone()),
                _ => {}
            }
        }
        let keyframe = nals.iter().any(|n| n.first().map(|h| h & 0x1f) == Some(5));
        Some(AccessUnit { time: (unwrapped - first) as f64 / 90_000.0, rtp_time: unwrapped, nals, keyframe })
    }
}

// ── Sources ───────────────────────────────────────────────────────────────────

/// Anything that yields H.264 access units for [`LiveVideo`]: an
/// [`RtspStream`] (Glasses 3), or a [`G2VideoStream`] (Glasses 2).
pub trait VideoSource: Send {
    fn next_access_unit(&mut self) -> Result<AccessUnit>;
    /// The latest SPS, and every PPS (by id) the stream has carried.
    fn parameter_sets(&self) -> (Option<Vec<u8>>, Vec<Vec<u8>>);
    /// The picture size the SPS gives, `(0, 0)` until one has come.
    fn size(&self) -> (u32, u32);
}

impl VideoSource for RtspStream {
    fn next_access_unit(&mut self) -> Result<AccessUnit> {
        Self::next_access_unit(self)
    }
    fn parameter_sets(&self) -> (Option<Vec<u8>>, Vec<Vec<u8>>) {
        (self.sps.clone(), self.pps.iter().cloned().collect())
    }
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// A PPS's `pic_parameter_set_id`: the first Exp-Golomb code after the
/// NAL header.
pub fn pps_id(pps: &[u8]) -> Option<u32> {
    let mut bits = Bits { data: pps.get(1..)?, at: 0 };
    bits.ue().ok()
}

/// An `avcC` with one SPS and any number of PPSs.
pub fn avcc(sps: &[u8], pps: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![1, *sps.get(1).unwrap_or(&66), *sps.get(2).unwrap_or(&0), *sps.get(3).unwrap_or(&30), 0xff, 0xe1];
    out.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    out.extend_from_slice(sps);
    out.push(pps.len() as u8);
    for p in pps {
        out.extend_from_slice(&(p.len() as u16).to_be_bytes());
        out.extend_from_slice(p);
    }
    out
}

/// A Glasses 2 unit's live scene video: H.264 in an MPEG transport stream
/// over UDP to its live-control port, flowing while
/// `{"op":"start","type":"live.video.unicast","key":…}` keepalives arrive —
/// the same scheme as its live data (see [`crate::g2_client`]).
pub struct G2VideoStream {
    socket: std::net::UdpSocket,
    start: Vec<u8>,
    stop: Vec<u8>,
    keepalive: Duration,
    last_sent: std::time::Instant,
    last_data: std::time::Instant,
    demux: crate::mpegts::TsDemuxer,
    queue: std::collections::VecDeque<AccessUnit>,
    sps: Option<Vec<u8>>,
    /// By `pic_parameter_set_id`.
    pps: std::collections::BTreeMap<u32, Vec<u8>>,
    width: u32,
    height: u32,
    first_pts: Option<i64>,
    last_pts: Option<i64>,
}

impl G2VideoStream {
    /// Ask `to` (the unit's live-control address) for video, keeping it
    /// alive every `keepalive`.
    pub fn connect(to: SocketAddr, keepalive: Duration) -> Result<Self> {
        let local: SocketAddr = if to.is_ipv6() { "[::]:0".parse()? } else { "0.0.0.0:0".parse()? };
        let socket = std::net::UdpSocket::bind(local)?;
        socket.connect(to).with_context(|| format!("live video from {to}"))?;
        socket.set_read_timeout(Some(Duration::from_millis(250)))?;
        let key = crate::user_events::new_event_id();
        let msg = |op: &str| serde_json::json!({ "op": op, "type": "live.video.unicast", "key": key }).to_string().into_bytes();
        let (start, stop) = (msg("start"), msg("stop"));
        socket.send(&start)?;
        let now = std::time::Instant::now();
        Ok(Self {
            socket,
            start,
            stop,
            keepalive,
            last_sent: now,
            last_data: now,
            demux: crate::mpegts::TsDemuxer::new(),
            queue: Default::default(),
            sps: None,
            pps: Default::default(),
            width: 0,
            height: 0,
            first_pts: None,
            last_pts: None,
        })
    }

    fn take_pes(&mut self, pes: crate::mpegts::VideoPes) {
        let nals: Vec<Vec<u8>> = crate::mpegts::split_annexb(&pes.data).into_iter().map(<[u8]>::to_vec).collect();
        for n in &nals {
            match n.first().map(|h| h & 0x1f) {
                Some(7) => {
                    if let Ok((w, h)) = sps_dimensions(n) {
                        (self.width, self.height) = (w, h);
                    }
                    self.sps = Some(n.clone());
                }
                Some(8) => {
                    if let Some(id) = pps_id(n) {
                        self.pps.insert(id, n.clone());
                    }
                }
                _ => {}
            }
        }
        // 33-bit timestamps, unwrapped; a packet without one follows the last.
        let pts = match (pes.pts, self.last_pts) {
            (Some(p), Some(last)) => {
                let p = p as i64;
                let wrap = 1i64 << 33;
                let base = last - last.rem_euclid(wrap);
                [base + p - wrap, base + p, base + p + wrap].into_iter().min_by_key(|c| (c - last).abs()).unwrap()
            }
            (Some(p), None) => p as i64,
            (None, Some(last)) => last + 3600,
            (None, None) => 0,
        };
        self.last_pts = Some(pts);
        let first = *self.first_pts.get_or_insert(pts);
        let keyframe = nals.iter().any(|n| n.first().map(|h| h & 0x1f) == Some(5));
        self.queue.push_back(AccessUnit { time: (pts - first) as f64 / 90_000.0, rtp_time: pts, nals, keyframe });
    }
}

impl VideoSource for G2VideoStream {
    fn next_access_unit(&mut self) -> Result<AccessUnit> {
        let mut buf = vec![0u8; 65_536];
        loop {
            if let Some(au) = self.queue.pop_front() {
                return Ok(au);
            }
            if self.last_sent.elapsed() >= self.keepalive {
                self.socket.send(&self.start)?;
                self.last_sent = std::time::Instant::now();
            }
            match self.socket.recv(&mut buf) {
                Ok(n) => {
                    self.last_data = std::time::Instant::now();
                    for pes in self.demux.push(&buf[..n]) {
                        self.take_pes(pes);
                    }
                }
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                    if self.last_data.elapsed() > Duration::from_secs(10) {
                        bail!("no live video for 10 s");
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
    fn parameter_sets(&self) -> (Option<Vec<u8>>, Vec<Vec<u8>>) {
        (self.sps.clone(), self.pps.values().cloned().collect())
    }
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

impl Drop for G2VideoStream {
    fn drop(&mut self) {
        let _ = self.socket.send(&self.stop);
    }
}

// ── Decoding ──────────────────────────────────────────────────────────────────

#[cfg(feature = "video")]
pub use decode::LiveVideo;

#[cfg(feature = "video")]
mod decode {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use threers::codec::mp4_demux::{TrackCodec, VideoTrack};

    use crate::video::{open_decoder, Decoder, Frame};

    #[derive(Default)]
    struct Shared {
        latest: Option<Arc<Frame>>,
        /// The latest frame's 90 kHz presentation (RTP) time.
        latest_pts: Option<i64>,
        frames: u64,
        error: Option<String>,
    }

    /// Live scene video, decoded on a background thread. Holds the latest
    /// frame; older ones are dropped, as a viewer wants.
    pub struct LiveVideo {
        shared: Arc<Mutex<Shared>>,
        stop: Arc<AtomicBool>,
    }

    impl LiveVideo {
        /// Start playing `rtsp://addr<path>`.
        pub fn start(addr: SocketAddr, path: &str) -> Result<Self> {
            Self::from_source(RtspStream::connect(addr, path)?)
        }

        /// Decode any [`VideoSource`] — a Glasses 2 unit's
        /// [`G2VideoStream`], for one.
        pub fn from_source(mut stream: impl VideoSource + 'static) -> Result<Self> {
            let shared = Arc::new(Mutex::new(Shared::default()));
            let stop = Arc::new(AtomicBool::new(false));
            let (s, flag) = (Arc::clone(&shared), Arc::clone(&stop));
            std::thread::Builder::new().name("tobii live video".into()).spawn(move || {
                if let Err(e) = run(&mut stream, &s, &flag) {
                    s.lock().unwrap().error = Some(format!("{e:#}"));
                }
            })?;
            Ok(Self { shared, stop })
        }

        /// The newest decoded frame.
        pub fn latest(&self) -> Option<Arc<Frame>> {
            self.shared.lock().unwrap().latest.clone()
        }

        /// The newest frame's 90 kHz presentation time — for a Glasses 2
        /// unit, what [`crate::g2_client::VideoClock`] places on the gaze
        /// clock; for RTSP, the RTP timestamp.
        pub fn latest_pts(&self) -> Option<i64> {
            self.shared.lock().unwrap().latest_pts
        }

        /// Frames decoded so far.
        pub fn frames(&self) -> u64 {
            self.shared.lock().unwrap().frames
        }

        /// Why the stream stopped, if it did.
        pub fn error(&self) -> Option<String> {
            self.shared.lock().unwrap().error.clone()
        }

        pub fn stop(&self) {
            self.stop.store(true, Ordering::SeqCst);
        }
    }

    impl Drop for LiveVideo {
        fn drop(&mut self) {
            self.stop();
        }
    }

    fn run(stream: &mut dyn VideoSource, shared: &Mutex<Shared>, stop: &AtomicBool) -> Result<()> {
        let mut decoder: Option<(Decoder, Vec<u8>)> = None;
        let mut pending: std::collections::VecDeque<(i64, f64)> = Default::default();
        while !stop.load(Ordering::SeqCst) {
            let au = stream.next_access_unit()?;
            let (Some(sps), pps) = stream.parameter_sets() else { continue };
            if pps.is_empty() {
                continue;
            }
            let avcc = super::avcc(&sps, &pps);
            // A new SPS (resolution change) needs a new session.
            if decoder.as_ref().is_none_or(|(_, cfg)| *cfg != avcc) {
                if !au.keyframe {
                    continue; // wait for a picture that can start a decoder
                }
                let (width, height) = stream.size();
                let track = VideoTrack { codec: TrackCodec::H264, width, height, config: avcc.clone(), timescale: 90_000, samples: vec![] };
                decoder = Some((open_decoder(&track)?, avcc));
                pending.clear();
            }
            let (dec, _) = decoder.as_mut().unwrap();
            let mut sample = Vec::new();
            for nal in au.nals.iter().filter(|n| !matches!(n.first().map(|h| h & 0x1f), Some(7..=9))) {
                sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                sample.extend_from_slice(nal);
            }
            if sample.is_empty() {
                continue;
            }
            dec.push(&sample, au.rtp_time, au.rtp_time, 3600).map_err(|e| anyhow!("decoding: {e}"))?;
            pending.push_back((au.rtp_time, au.time));
            while pending.len() > 8 {
                pending.pop_front();
            }
            // The newest picture that has come out; older ones are stale.
            let mut newest = None;
            for &(pts, time) in &pending {
                if let Some(bgra) = dec.take(pts) {
                    newest = Some((pts, time, bgra));
                }
            }
            if let Some((pts, time, bgra)) = newest {
                pending.retain(|&(p, _)| p > pts);
                let (width, height) = dec.size();
                let mut s = shared.lock().unwrap();
                s.latest = Some(Arc::new(Frame { time, duration: 0.04, width, height, bgra }));
                s.latest_pts = Some(pts);
                s.frames += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdp_tracks_and_parameter_sets() {
        let sdp = "v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1; sprop-parameter-sets=Z0IAH5WoFAFuQA==,aM48gA==\r\na=control:trackID=0\r\nm=application 0 RTP/AVP 98\r\na=rtpmap:98 x-tobii/90000\r\na=control:trackID=2\r\n";
        let v = parse_sdp_video(sdp);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].control, "trackID=0");
        assert_eq!(v[0].sps.as_ref().unwrap()[0] & 0x1f, 7);
        assert_eq!(v[0].pps.as_ref().unwrap()[0] & 0x1f, 8);
    }

    #[test]
    fn unescapes_emulation_prevention() {
        assert_eq!(unescape(&[0, 0, 3, 1, 0, 0, 3, 0]), vec![0, 0, 1, 0, 0, 0]);
    }
}

#[cfg(all(test, feature = "video"))]
mod sps_tests {
    use super::*;

    #[test]
    fn dimensions_from_threers_encoder() {
        for (w, h) in [(320u32, 180u32), (1920, 1080), (640, 480), (1088, 1088), (34, 18)] {
            let enc = threers::codec::h264::CompressedEncoder::new(w, h, 26);
            assert_eq!(sps_dimensions(enc.sps()).unwrap(), (w, h), "{w}x{h}");
        }
    }

    #[test]
    fn dimensions_from_x264_high_profile() {
        let path = "/tmp/g3vid/ref.mp4"; // made by ffmpeg/libx264, when present
        let Ok(info) = crate::mp4::Mp4Info::open(path) else { return };
        let avcc = info.video().unwrap().config.clone().unwrap();
        let len = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
        assert_eq!(sps_dimensions(&avcc[8..8 + len]).unwrap(), (640, 360));
    }
}
