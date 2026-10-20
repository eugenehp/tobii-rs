//! Enough MPEG transport stream to take the H.264 video out of one: what
//! Glasses 2 units send as live video.
//!
//! Transport streams are 188-byte packets, each tagged with a PID. The
//! program association table (PID 0) names the program map table's PID;
//! that names the elementary streams, and the one with stream type `0x1B`
//! is H.264. Its packets carry PES packets, each one access unit of Annex B
//! byte stream with a 90 kHz presentation timestamp.
//!
//! [`TsDemuxer`] takes datagrams as they arrive — any number of packets
//! each, raw or behind an RTP header — and hands back complete PES payloads
//! with their timestamps.

/// One video PES packet's payload: an access unit, Annex B.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoPes {
    /// 90 kHz, 33 bits, when the packet carried one.
    pub pts: Option<u64>,
    pub data: Vec<u8>,
}

/// H.264 elementary stream type (ISO/IEC 13818-1 Table 2-34).
const STREAM_TYPE_H264: u8 = 0x1B;

#[derive(Default)]
pub struct TsDemuxer {
    pmt_pid: Option<u16>,
    video_pid: Option<u16>,
    /// The PES being collected: its timestamp and bytes so far, and how
    /// long it says it is (0: until the next one starts).
    current: Option<(Option<u64>, Vec<u8>, usize)>,
    out: Vec<VideoPes>,
}

impl TsDemuxer {
    pub fn new() -> Self {
        Self::default()
    }

    /// The video PID, once known.
    pub fn video_pid(&self) -> Option<u16> {
        self.video_pid
    }

    /// Feed one datagram (or any run of bytes holding whole packets);
    /// returns the access units it completed.
    pub fn push(&mut self, data: &[u8]) -> Vec<VideoPes> {
        let Some(start) = sync_offset(data) else { return vec![] };
        for packet in data[start..].chunks_exact(188) {
            if packet[0] == 0x47 {
                self.packet(packet);
            }
        }
        std::mem::take(&mut self.out)
    }

    /// The access unit still being collected, at the end of a stream.
    pub fn flush(&mut self) -> Option<VideoPes> {
        self.current.take().map(|(pts, data, _)| VideoPes { pts, data }).filter(|p| !p.data.is_empty())
    }

    fn packet(&mut self, p: &[u8]) {
        let start = p[1] & 0x40 != 0;
        let pid = (u16::from(p[1] & 0x1f) << 8) | u16::from(p[2]);
        let afc = (p[3] >> 4) & 3;
        let mut at = 4;
        if afc & 2 != 0 {
            at += 1 + p[4] as usize;
        }
        if afc & 1 == 0 || at >= 188 {
            return; // no payload
        }
        let payload = &p[at..];
        if pid == 0 {
            self.pat(payload, start);
        } else if Some(pid) == self.pmt_pid {
            self.pmt(payload, start);
        } else if Some(pid) == self.video_pid || (self.video_pid.is_none() && self.pmt_pid.is_none() && start && is_video_pes(payload)) {
            // Without tables yet, the first H.264-looking PES stream is taken.
            self.video_pid = Some(pid);
            self.video(payload, start);
        }
    }

    /// A PSI section's body, past the pointer field.
    fn section(payload: &[u8], start: bool) -> Option<&[u8]> {
        if !start {
            return None; // sections spanning packets are not needed here
        }
        let pointer = *payload.first()? as usize;
        let s = payload.get(1 + pointer..)?;
        let len = (((*s.get(1)? & 0x0f) as usize) << 8) | *s.get(2)? as usize;
        // Up to the CRC.
        s.get(3..(3 + len).saturating_sub(4).min(s.len()))
    }

    fn pat(&mut self, payload: &[u8], start: bool) {
        let Some(s) = Self::section(payload, start) else { return };
        // transport_stream_id, version, section numbers: 5 bytes.
        for entry in s.get(5..).unwrap_or_default().chunks_exact(4) {
            let program = u16::from_be_bytes([entry[0], entry[1]]);
            let pid = (u16::from(entry[2] & 0x1f) << 8) | u16::from(entry[3]);
            if program != 0 {
                self.pmt_pid = Some(pid);
                return;
            }
        }
    }

    fn pmt(&mut self, payload: &[u8], start: bool) {
        let Some(s) = Self::section(payload, start) else { return };
        if s.len() < 9 {
            return;
        }
        let info_len = (((s[7] & 0x0f) as usize) << 8) | s[8] as usize;
        let mut at = 9 + info_len;
        while at + 5 <= s.len() {
            let (kind, pid) = (s[at], (u16::from(s[at + 1] & 0x1f) << 8) | u16::from(s[at + 2]));
            let es_len = (((s[at + 3] & 0x0f) as usize) << 8) | s[at + 4] as usize;
            if kind == STREAM_TYPE_H264 {
                self.video_pid = Some(pid);
                return;
            }
            at += 5 + es_len;
        }
    }

    fn video(&mut self, payload: &[u8], start: bool) {
        if start {
            if let Some((pts, data, _)) = self.current.take() {
                if !data.is_empty() {
                    self.out.push(VideoPes { pts, data });
                }
            }
            let Some((pts, header_len, total)) = pes_header(payload) else { return };
            let body = payload.get(header_len..).unwrap_or_default().to_vec();
            self.current = Some((pts, body, total));
        } else if let Some((_, data, _)) = self.current.as_mut() {
            data.extend_from_slice(payload);
        }
        // A PES that says how long it is ends when it has that many bytes.
        if let Some((pts, data, total)) = &self.current {
            if *total > 0 && data.len() >= *total {
                let mut data = data.clone();
                data.truncate(*total);
                self.out.push(VideoPes { pts: *pts, data });
                self.current = None;
            }
        }
    }
}

fn is_video_pes(payload: &[u8]) -> bool {
    payload.len() > 4 && payload[..3] == [0, 0, 1] && (0xE0..=0xEF).contains(&payload[3])
}

/// `(pts, bytes of header, payload length or 0)` of a PES packet.
fn pes_header(p: &[u8]) -> Option<(Option<u64>, usize, usize)> {
    if p.len() < 9 || p[..3] != [0, 0, 1] {
        return None;
    }
    let packet_len = u16::from_be_bytes([p[4], p[5]]) as usize;
    let header_data = p[8] as usize;
    let pts = (p[7] & 0x80 != 0 && p.len() >= 14)
        .then(|| ((u64::from(p[9]) >> 1) & 7) << 30 | u64::from(p[10]) << 22 | (u64::from(p[11]) >> 1) << 15 | u64::from(p[12]) << 7 | u64::from(p[13]) >> 1);
    let header_len = 9 + header_data;
    let payload_len = if packet_len == 0 { 0 } else { packet_len.saturating_sub(3 + header_data) };
    Some((pts, header_len, payload_len))
}

/// Where the 188-byte packets start: at 0 for raw TS, past a 12-byte (or
/// longer) RTP header otherwise.
fn sync_offset(d: &[u8]) -> Option<usize> {
    (0..d.len().min(188)).find(|&o| d[o] == 0x47 && (o + 188 >= d.len() || d[o + 188] == 0x47))
}

/// Split Annex B into NAL units, start codes removed.
pub fn split_annexb(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = vec![];
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = vec![];
    for (k, &s) in starts.iter().enumerate() {
        let mut end = starts.get(k + 1).map_or(data.len(), |&n| n - 3);
        while end > s && data[end - 1] == 0 {
            end -= 1; // the zero of a 4-byte start code, or trailing zeros
        }
        if end > s {
            out.push(&data[s..end]);
        }
    }
    out
}

/// Writing transport streams — for tests, and for anything that wants to
/// send H.264 the way Glasses 2 do.
pub mod write {
    /// A transport stream with one H.264 program: video on PID 0x100, the
    /// PMT on 0x1000. Each access unit (Annex B) becomes one PES packet.
    #[derive(Default)]
    pub struct TsMuxer {
        continuity: [u8; 3],
        sent_tables: bool,
    }

    const PMT_PID: u16 = 0x1000;
    pub const VIDEO_PID: u16 = 0x100;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= u32::from(b) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04c1_1db7 } else { crc << 1 };
            }
        }
        crc
    }

    impl TsMuxer {
        fn packets(&mut self, which: usize, pid: u16, payload: &[u8], out: &mut Vec<u8>) {
            let mut first = true;
            let mut rest = payload;
            while !rest.is_empty() {
                let mut p = vec![0x47, (u8::from(first) << 6) | (pid >> 8) as u8, pid as u8];
                let room = 184;
                let take = rest.len().min(room);
                if take < room {
                    // Stuff with an adaptation field to fill the packet.
                    p.push(0x30 | (self.continuity[which] & 0x0f));
                    let af_len = room - take - 1;
                    p.push(af_len as u8);
                    if af_len > 0 {
                        p.push(0);
                        p.resize(p.len() + af_len - 1, 0xff);
                    }
                } else {
                    p.push(0x10 | (self.continuity[which] & 0x0f));
                }
                p.extend_from_slice(&rest[..take]);
                debug_assert_eq!(p.len(), 188);
                out.extend_from_slice(&p);
                self.continuity[which] = self.continuity[which].wrapping_add(1);
                rest = &rest[take..];
                first = false;
            }
        }

        fn section(table_id: u8, id: u16, body: &[u8]) -> Vec<u8> {
            let len = 5 + body.len() + 4;
            let mut s = vec![table_id, 0xb0 | (len >> 8) as u8, len as u8, (id >> 8) as u8, id as u8, 0xc1, 0, 0];
            s.extend_from_slice(body);
            let crc = crc32(&s);
            s.extend_from_slice(&crc.to_be_bytes());
            let mut p = vec![0]; // pointer_field
            p.extend_from_slice(&s);
            p
        }

        /// One access unit (Annex B) at `pts` (90 kHz) → TS packets.
        pub fn access_unit(&mut self, annexb: &[u8], pts: u64) -> Vec<u8> {
            let mut out = Vec::new();
            if !self.sent_tables {
                let pat = Self::section(0x00, 1, &[0, 1, 0xe0 | (PMT_PID >> 8) as u8, PMT_PID as u8]);
                self.packets(0, 0, &pat, &mut out);
                let pmt_body = [0xe0 | (VIDEO_PID >> 8) as u8, VIDEO_PID as u8, 0xf0, 0, 0x1b, 0xe0 | (VIDEO_PID >> 8) as u8, VIDEO_PID as u8, 0xf0, 0];
                let pmt = Self::section(0x02, 1, &pmt_body);
                self.packets(1, PMT_PID, &pmt, &mut out);
                self.sent_tables = true;
            }
            let p = pts & ((1 << 33) - 1);
            let mut pes = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0x80, 5];
            pes.extend_from_slice(&[
                0x21 | (((p >> 30) & 7) << 1) as u8,
                (p >> 22) as u8,
                (((p >> 15) & 0x7f) << 1) as u8 | 1,
                (p >> 7) as u8,
                ((p & 0x7f) << 1) as u8 | 1,
            ]);
            pes.extend_from_slice(annexb);
            self.packets(2, VIDEO_PID, &pes, &mut out);
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muxed_access_units_come_back_out() {
        let mut mux = write::TsMuxer::default();
        let aus: Vec<Vec<u8>> = (0..5u8).map(|i| [&[0, 0, 0, 1, 0x65][..], &vec![i; 400 + i as usize * 97]].concat()).collect();
        let mut stream = Vec::new();
        for (i, au) in aus.iter().enumerate() {
            stream.extend(mux.access_unit(au, 90_000 + i as u64 * 3600));
        }
        let mut demux = TsDemuxer::new();
        let mut got = Vec::new();
        // Datagrams of seven packets, as UDP senders use.
        for d in stream.chunks(188 * 7) {
            got.extend(demux.push(d));
        }
        got.extend(demux.flush());
        assert_eq!(demux.video_pid(), Some(write::VIDEO_PID));
        assert_eq!(got.len(), 5);
        for (i, (g, want)) in got.iter().zip(&aus).enumerate() {
            assert_eq!(g.pts, Some(90_000 + i as u64 * 3600));
            assert_eq!(&g.data, want, "access unit {i}");
        }
        // Behind an RTP header, the same.
        let mut demux = TsDemuxer::new();
        let mut rtp = vec![0x80, 33, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1];
        rtp.extend_from_slice(&stream[..188 * 7]);
        let out = demux.push(&rtp);
        assert_eq!(demux.video_pid(), Some(write::VIDEO_PID));
        assert_eq!(out.first().map(|p| &p.data), Some(&aus[0]), "the first access unit, from behind the RTP header");
    }

    #[test]
    fn annexb_splits() {
        let d = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 4, 5, 0];
        let nals = split_annexb(&d);
        assert_eq!(nals, vec![&[0x67, 1, 2][..], &[0x68, 3][..], &[0x65, 4, 5][..]]);
    }
}
