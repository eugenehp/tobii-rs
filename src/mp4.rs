//! What is in an MP4 file — the scene video, and the eye videos on units that
//! record them — without decoding it.
//!
//! Reads the container's `moov` box and nothing else: the media data
//! (`mdat`) is seeked over, so a two-hour recording costs a few kilobytes of
//! reading. Reported per file: duration, creation time, whether it is
//! fragmented or "fast-start", and per track its kind, codec, resolution or
//! sample rate, sample count and frame rate.
//!
//! The box layouts are ISO/IEC 14496-12 (`mvhd`, `tkhd`, `mdhd`, `hdlr`,
//! `stsd`, `stts`); only the fields reported here are read.

use std::io::{self, Cursor, Read, Seek, SeekFrom};

/// Seconds between 1904-01-01 (the MP4 epoch) and 1970-01-01.
const MP4_EPOCH_OFFSET: u64 = 2_082_844_800;

/// A `moov` larger than this is not metadata; refuse rather than allocate it.
const MAX_MOOV: u64 = 64 * 1024 * 1024;

/// What kind of media a track carries, from its `hdlr` box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrackKind {
    Video,
    Audio,
    /// Any other handler — timed metadata, hints, subtitles — by its code.
    Other(String),
}

/// One track of an MP4 file.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub id: u32,
    pub kind: TrackKind,
    /// Sample entry code: `avc1` (H.264), `hvc1`/`hev1` (H.265), `mp4a`
    /// (AAC), …
    pub codec: String,
    /// Picture size, for video.
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Channel count and sample rate in Hz, for audio.
    pub channels: Option<u16>,
    pub sample_rate: Option<u32>,
    /// Track length in seconds.
    pub duration: Option<f64>,
    /// Number of samples (frames, for video).
    pub sample_count: u64,
    /// Ticks per second for the sample times below.
    pub timescale: u32,
    /// The decoder configuration: the `avcC`/`hvcC` payload for video, the
    /// `AudioSpecificConfig` from `esds` for AAC.
    pub config: Option<Vec<u8>>,
    /// Every sample, in decode order (file order) — empty when the file
    /// lists none in `moov` (a fragmented file).
    pub samples: Vec<SampleRef>,
}

/// Where one sample is in the file, and when it plays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleRef {
    pub offset: u64,
    pub size: u32,
    /// In the track's timescale.
    pub duration: u32,
    /// Decode time.
    pub dts: i64,
    /// Presentation time — `dts` plus the `ctts` offset. Not in file order
    /// when the stream has B-frames.
    pub pts: i64,
    /// A keyframe: decoding can start here.
    pub sync: bool,
}

impl Track {
    /// A sample time in seconds.
    pub fn seconds(&self, ticks: i64) -> f64 {
        if self.timescale == 0 {
            0.0
        } else {
            ticks as f64 / f64::from(self.timescale)
        }
    }

    /// The latest keyframe at or before `secs`, by index into `samples` —
    /// where decoding must start to show the picture at `secs`.
    pub fn sync_before(&self, secs: f64) -> usize {
        let target = (secs * f64::from(self.timescale)) as i64;
        let mut best = 0;
        for (i, s) in self.samples.iter().enumerate() {
            if s.sync && s.pts <= target {
                best = i;
            }
            if s.dts > target && s.sync {
                break;
            }
        }
        best
    }

    /// Frames per second, for a video track with a known duration.
    pub fn frame_rate(&self) -> Option<f64> {
        match (self.kind == TrackKind::Video, self.duration) {
            (true, Some(d)) if d > 0.0 && self.sample_count > 0 => Some(self.sample_count as f64 / d),
            _ => None,
        }
    }
}

/// What an MP4 file contains.
#[derive(Debug, Clone, PartialEq)]
pub struct Mp4Info {
    /// Major brand from `ftyp`, e.g. `isom`, `mp42`.
    pub brand: Option<String>,
    /// Movie length in seconds, from `mvhd`.
    pub duration: Option<f64>,
    /// Creation time as Unix seconds, when the file records one.
    pub created_unix: Option<u64>,
    /// The `moov` comes before the media, so playback can start before the
    /// file has fully downloaded.
    pub fast_start: bool,
    /// The file is fragmented (`mvex` present): samples live in `moof`
    /// fragments, and the counts here cover only what `moov` lists.
    pub fragmented: bool,
    pub tracks: Vec<Track>,
}

impl Mp4Info {
    /// The first video track.
    pub fn video(&self) -> Option<&Track> {
        self.tracks.iter().find(|t| t.kind == TrackKind::Video)
    }

    /// The first audio track — present when the unit recorded sound.
    pub fn audio(&self) -> Option<&Track> {
        self.tracks.iter().find(|t| t.kind == TrackKind::Audio)
    }

    /// Read a file's metadata from anything seekable — a `File`, or a
    /// `Cursor` over bytes.
    pub fn read<R: Read + Seek>(mut reader: R) -> io::Result<Self> {
        let end = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;

        let mut brand = None;
        let mut moov: Option<Vec<u8>> = None;
        let mut seen_mdat = false;
        let mut fast_start = false;

        let mut at = 0u64;
        while at + 8 <= end {
            reader.seek(SeekFrom::Start(at))?;
            let mut head = [0u8; 8];
            reader.read_exact(&mut head)?;
            let mut size = u64::from(u32::from_be_bytes([head[0], head[1], head[2], head[3]]));
            let kind = [head[4], head[5], head[6], head[7]];
            let mut header_len = 8;
            if size == 1 {
                let mut large = [0u8; 8];
                reader.read_exact(&mut large)?;
                size = u64::from_be_bytes(large);
                header_len = 16;
            } else if size == 0 {
                size = end - at;
            }
            if size < header_len {
                return Err(bad("box smaller than its header"));
            }
            let payload = size - header_len;

            match &kind {
                b"ftyp" if payload >= 4 => {
                    let mut b = [0u8; 4];
                    reader.read_exact(&mut b)?;
                    brand = Some(fourcc(&b));
                }
                b"moov" => {
                    if payload > MAX_MOOV {
                        return Err(bad("moov box implausibly large"));
                    }
                    let mut buf = vec![0u8; payload as usize];
                    reader.read_exact(&mut buf)?;
                    fast_start = !seen_mdat;
                    moov = Some(buf);
                }
                b"mdat" => seen_mdat = true,
                _ => {}
            }
            at = at.checked_add(size).ok_or_else(|| bad("box size overflows"))?;
        }

        let moov = moov.ok_or_else(|| bad("no moov box — not an MP4, or truncated"))?;
        let mut info = parse_moov(&moov)?;
        info.brand = brand;
        info.fast_start = fast_start;
        Ok(info)
    }

    /// Read a file's metadata from bytes in memory.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        Self::read(Cursor::new(bytes))
    }

    /// Read a file's metadata from a path.
    pub fn open(path: impl AsRef<std::path::Path>) -> io::Result<Self> {
        Self::read(io::BufReader::new(std::fs::File::open(path)?))
    }
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("MP4: {what}"))
}

fn fourcc(b: &[u8]) -> String {
    String::from_utf8_lossy(&b[..4]).trim_end_matches('\0').trim().to_owned()
}

// ── Box walking within moov ───────────────────────────────────────────────────

/// The child boxes of a container's payload: `(type, payload)`.
fn children(data: &[u8]) -> io::Result<Vec<([u8; 4], &[u8])>> {
    let mut out = vec![];
    let mut at = 0usize;
    while at + 8 <= data.len() {
        let mut size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[at + 4..at + 8].try_into().unwrap();
        let mut header = 8;
        if size == 1 {
            let large = data.get(at + 8..at + 16).ok_or_else(|| bad("truncated box"))?;
            size = u64::from_be_bytes(large.try_into().unwrap()) as usize;
            header = 16;
        } else if size == 0 {
            size = data.len() - at;
        }
        if size < header || at + size > data.len() {
            return Err(bad("box runs past its parent"));
        }
        out.push((kind, &data[at + header..at + size]));
        at += size;
    }
    Ok(out)
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> io::Result<Option<&'a [u8]>> {
    Ok(children(data)?.into_iter().find(|(k, _)| k == kind).map(|(_, d)| d))
}

/// A big-endian reader over a box payload.
struct Fields<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Fields<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let s = self.data.get(self.at..self.at + n).ok_or_else(|| bad("truncated box"))?;
        self.at += n;
        Ok(s)
    }
    fn skip(&mut self, n: usize) -> io::Result<()> {
        self.take(n).map(|_| ())
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }
    /// A full box's version byte, with the three flag bytes skipped.
    fn version(&mut self) -> io::Result<u8> {
        let v = self.u8()?;
        self.skip(3)?;
        Ok(v)
    }
}

/// `(creation, timescale, duration)` from an `mvhd` or `mdhd`, which share
/// their opening layout.
fn time_header(data: &[u8]) -> io::Result<(u64, u32, u64)> {
    let mut f = Fields::new(data);
    if f.version()? == 1 {
        let created = f.u64()?;
        f.skip(8)?;
        let timescale = f.u32()?;
        Ok((created, timescale, f.u64()?))
    } else {
        let created = u64::from(f.u32()?);
        f.skip(4)?;
        let timescale = f.u32()?;
        Ok((created, timescale, u64::from(f.u32()?)))
    }
}

fn seconds(duration: u64, timescale: u32) -> Option<f64> {
    // All-ones is "unknown"; zero is what a fragmented file's moov says.
    if timescale == 0 || duration == 0 || duration == u64::from(u32::MAX) || duration == u64::MAX {
        return None;
    }
    Some(duration as f64 / f64::from(timescale))
}

/// Build the info from a `moov` payload read some other way — e.g. fetched
/// over HTTP by byte range, without the rest of the file.
pub fn from_moov(moov: &[u8], brand: Option<String>, fast_start: bool) -> io::Result<Mp4Info> {
    let mut info = parse_moov(moov)?;
    info.brand = brand;
    info.fast_start = fast_start;
    Ok(info)
}

/// A top-level box header: `(type, header length, total size)`, from the
/// first 16 bytes at a box's start. `total` is `None` for "to end of file".
pub fn box_header(head: &[u8]) -> io::Result<([u8; 4], u64, Option<u64>)> {
    if head.len() < 8 {
        return Err(bad("truncated box header"));
    }
    let size = u64::from(u32::from_be_bytes(head[..4].try_into().unwrap()));
    let kind: [u8; 4] = head[4..8].try_into().unwrap();
    match size {
        0 => Ok((kind, 8, None)),
        1 => {
            let large = head.get(8..16).ok_or_else(|| bad("truncated box header"))?;
            let size = u64::from_be_bytes(large.try_into().unwrap());
            if size < 16 {
                return Err(bad("box smaller than its header"));
            }
            Ok((kind, 16, Some(size)))
        }
        s if s < 8 => Err(bad("box smaller than its header")),
        s => Ok((kind, 8, Some(s))),
    }
}

/// The major brand from an `ftyp` payload.
pub fn brand(ftyp_payload: &[u8]) -> Option<String> {
    (ftyp_payload.len() >= 4).then(|| fourcc(ftyp_payload))
}

fn parse_moov(moov: &[u8]) -> io::Result<Mp4Info> {
    let mut info = Mp4Info { brand: None, duration: None, created_unix: None, fast_start: false, fragmented: false, tracks: vec![] };
    for (kind, data) in children(moov)? {
        match &kind {
            b"mvhd" => {
                let (created, timescale, duration) = time_header(data)?;
                info.duration = seconds(duration, timescale);
                info.created_unix = created.checked_sub(MP4_EPOCH_OFFSET).filter(|_| created != 0);
            }
            b"mvex" => info.fragmented = true,
            b"trak" => info.tracks.push(parse_trak(data)?),
            _ => {}
        }
    }
    Ok(info)
}

fn parse_trak(trak: &[u8]) -> io::Result<Track> {
    let mut track = Track {
        id: 0,
        kind: TrackKind::Other(String::new()),
        codec: String::new(),
        width: None,
        height: None,
        channels: None,
        sample_rate: None,
        duration: None,
        sample_count: 0,
        timescale: 0,
        config: None,
        samples: vec![],
    };

    if let Some(tkhd) = child(trak, b"tkhd")? {
        let mut f = Fields::new(tkhd);
        let v = f.version()?;
        f.skip(if v == 1 { 16 } else { 8 })?; // creation, modification
        track.id = f.u32()?;
        f.skip(4)?; // reserved
        f.skip(if v == 1 { 8 } else { 4 })?; // duration, in movie timescale
        f.skip(8 + 2 + 2 + 2 + 2 + 36)?; // reserved, layer, group, volume, reserved, matrix
        let (w, h) = (f.u32()? >> 16, f.u32()? >> 16);
        if w > 0 && h > 0 {
            track.width = Some(w);
            track.height = Some(h);
        }
    }

    let Some(mdia) = child(trak, b"mdia")? else {
        return Ok(track);
    };
    if let Some(mdhd) = child(mdia, b"mdhd")? {
        let (_, timescale, duration) = time_header(mdhd)?;
        track.duration = seconds(duration, timescale);
        track.timescale = timescale;
    }
    if let Some(hdlr) = child(mdia, b"hdlr")? {
        let mut f = Fields::new(hdlr);
        f.skip(8)?; // version/flags, pre-defined
        track.kind = match &fourcc(f.take(4)?)[..] {
            "vide" => TrackKind::Video,
            "soun" => TrackKind::Audio,
            other => TrackKind::Other(other.to_owned()),
        };
    }

    let Some(stbl) = child(mdia, b"minf")?.map(|minf| child(minf, b"stbl")).transpose()?.flatten() else {
        return Ok(track);
    };
    if let Some(stsd) = child(stbl, b"stsd")? {
        let mut f = Fields::new(stsd);
        f.skip(4)?; // version/flags
        if f.u32()? > 0 {
            let entry_size = f.u32()? as usize;
            let entry_start = f.at;
            track.codec = fourcc(f.take(4)?);
            let entry = stsd.get(entry_start + 4..entry_start - 4 + entry_size).unwrap_or(&[]);
            f.skip(6 + 2)?; // reserved, data reference index
            match track.kind {
                TrackKind::Video => {
                    f.skip(16)?; // pre-defined and reserved
                    let (w, h) = (u32::from(f.u16()?), u32::from(f.u16()?));
                    // The sample entry is the coded size; prefer it when the
                    // track header said nothing.
                    track.width = track.width.or(Some(w)).filter(|&w| w > 0);
                    track.height = track.height.or(Some(h)).filter(|&h| h > 0);
                    // Child boxes follow the 78-byte visual sample entry.
                    if let Some(boxes) = entry.get(78..) {
                        for (kind, data) in children(boxes).unwrap_or_default() {
                            if &kind == b"avcC" || &kind == b"hvcC" {
                                track.config = Some(data.to_vec());
                            }
                        }
                    }
                }
                TrackKind::Audio => {
                    let version = f.u16()?;
                    f.skip(6)?; // revision, vendor
                    track.channels = Some(f.u16()?);
                    f.skip(2 + 4)?; // sample size, pre-defined/reserved
                    track.sample_rate = Some(f.u32()? >> 16);
                    // 28 bytes of audio sample entry, more in versions 1 and 2.
                    let fixed = 28
                        + match version {
                            1 => 16,
                            2 => 36,
                            _ => 0,
                        };
                    if let Some(boxes) = entry.get(fixed..) {
                        for (kind, data) in children(boxes).unwrap_or_default() {
                            if &kind == b"esds" {
                                track.config = audio_specific_config(data);
                            }
                        }
                    }
                }
                TrackKind::Other(_) => {}
            }
        }
    }
    let mut durations: Vec<u32> = vec![];
    if let Some(stts) = child(stbl, b"stts")? {
        let mut f = Fields::new(stts);
        f.skip(4)?;
        let entries = f.u32()?;
        for _ in 0..entries {
            let count = f.u32()?;
            let delta = f.u32()?;
            track.sample_count += u64::from(count);
            if durations.len() + (count as usize) <= 50_000_000 {
                durations.extend(std::iter::repeat_n(delta, count as usize));
            }
        }
    }
    track.samples = sample_table(stbl, &durations)?;

    // An edit list says where presentation starts in the media: encoders put
    // the first B-frame delay there, and AAC its priming samples. Shifting by
    // it is what makes time 0 the first picture shown — and what keeps gaze,
    // stamped from the start of the recording, on the right frame.
    if let Some(shift) = child(trak, b"edts")?.map(|edts| child(edts, b"elst")).transpose()?.flatten().and_then(edit_start) {
        for s in &mut track.samples {
            s.pts -= shift;
            s.dts -= shift;
        }
    }
    Ok(track)
}

/// `media_time` of the first non-empty edit, in the track's timescale.
fn edit_start(elst: &[u8]) -> Option<i64> {
    let mut f = Fields::new(elst);
    let version = f.version().ok()?;
    let entries = f.u32().ok()?;
    for _ in 0..entries {
        let (_duration, media_time) =
            if version == 1 { (f.u64().ok()?, f.u64().ok()? as i64) } else { (u64::from(f.u32().ok()?), i64::from(f.u32().ok()? as i32)) };
        f.skip(4).ok()?; // media rate
        if media_time >= 0 {
            return Some(media_time);
        }
    }
    None
}

/// The `AudioSpecificConfig` inside an `esds` payload: `ES_Descriptor` (tag 3) →
/// `DecoderConfigDescriptor` (tag 4) → `DecoderSpecificInfo` (tag 5).
fn audio_specific_config(esds: &[u8]) -> Option<Vec<u8>> {
    fn descriptor(data: &[u8], at: usize) -> Option<(u8, usize, usize)> {
        let tag = *data.get(at)?;
        let mut len = 0usize;
        let mut i = at + 1;
        for _ in 0..4 {
            let b = *data.get(i)?;
            i += 1;
            len = (len << 7) | (b & 0x7f) as usize;
            if b & 0x80 == 0 {
                break;
            }
        }
        Some((tag, i, len))
    }
    let data = esds.get(4..)?; // version and flags
    let (tag, mut at, _) = descriptor(data, 0)?;
    if tag != 3 {
        return None;
    }
    let flags = *data.get(at + 2)?;
    at += 3;
    if flags & 0x80 != 0 {
        at += 2; // dependsOn_ES_ID
    }
    if flags & 0x40 != 0 {
        at += 1 + *data.get(at)? as usize; // URL
    }
    if flags & 0x20 != 0 {
        at += 2; // OCR_ES_ID
    }
    let (tag, at, _) = descriptor(data, at)?;
    if tag != 4 {
        return None;
    }
    let (tag, start, len) = descriptor(data, at + 13)?;
    (tag == 5).then(|| data.get(start..start + len).map(<[u8]>::to_vec)).flatten()
}

/// Every sample's place and time, from `stsz`, `stsc`, `stco`/`co64`,
/// `ctts` and `stss`. Empty when the tables are absent.
fn sample_table(stbl: &[u8], durations: &[u32]) -> io::Result<Vec<SampleRef>> {
    let Some(stsz) = child(stbl, b"stsz")? else { return Ok(vec![]) };
    let mut f = Fields::new(stsz);
    f.skip(4)?;
    let uniform = f.u32()?;
    let count = f.u32()? as usize;
    let mut sizes = Vec::with_capacity(count);
    for _ in 0..count {
        sizes.push(if uniform != 0 { uniform } else { f.u32()? });
    }

    let mut chunk_offsets: Vec<u64> = vec![];
    if let Some(stco) = child(stbl, b"stco")? {
        let mut f = Fields::new(stco);
        f.skip(4)?;
        for _ in 0..f.u32()? {
            chunk_offsets.push(u64::from(f.u32()?));
        }
    } else if let Some(co64) = child(stbl, b"co64")? {
        let mut f = Fields::new(co64);
        f.skip(4)?;
        for _ in 0..f.u32()? {
            chunk_offsets.push(f.u64()?);
        }
    }

    // (first chunk, samples per chunk), 1-based chunks.
    let mut runs: Vec<(u32, u32)> = vec![];
    if let Some(stsc) = child(stbl, b"stsc")? {
        let mut f = Fields::new(stsc);
        f.skip(4)?;
        for _ in 0..f.u32()? {
            let first = f.u32()?;
            let per = f.u32()?;
            f.skip(4)?;
            runs.push((first, per));
        }
    }

    let mut composition: Vec<i64> = vec![];
    if let Some(ctts) = child(stbl, b"ctts")? {
        let mut f = Fields::new(ctts);
        f.skip(4)?;
        for _ in 0..f.u32()? {
            let n = f.u32()?;
            let offset = i64::from(f.u32()? as i32);
            composition.extend(std::iter::repeat_n(offset, n as usize));
        }
    }

    let sync: Option<std::collections::HashSet<u32>> = match child(stbl, b"stss")? {
        Some(stss) => {
            let mut f = Fields::new(stss);
            f.skip(4)?;
            let n = f.u32()?;
            let mut set = std::collections::HashSet::with_capacity(n as usize);
            for _ in 0..n {
                set.insert(f.u32()?);
            }
            Some(set)
        }
        None => None,
    };

    let mut out = Vec::with_capacity(count);
    let mut sample = 0usize;
    let mut dts = 0i64;
    for (ci, &chunk_offset) in chunk_offsets.iter().enumerate() {
        let chunk = ci as u32 + 1;
        let per = runs.iter().rev().find(|(first, _)| *first <= chunk).map(|r| r.1).unwrap_or(1);
        let mut offset = chunk_offset;
        for _ in 0..per {
            if sample >= count {
                break;
            }
            let duration = durations.get(sample).copied().unwrap_or(0);
            out.push(SampleRef {
                offset,
                size: sizes[sample],
                duration,
                dts,
                pts: dts + composition.get(sample).copied().unwrap_or(0),
                sync: sync.as_ref().is_none_or(|s| s.contains(&(sample as u32 + 1))),
            });
            offset += u64::from(sizes[sample]);
            dts += i64::from(duration);
            sample += 1;
        }
    }
    Ok(out)
}

// ── Building, for tests and the mock unit ─────────────────────────────────────

/// Write a minimal, structurally valid MP4 — `ftyp`, `moov` with one H.264
/// video track and optionally one AAC audio track, and an `mdat` of
/// placeholder bytes. It plays nothing; it is for exercising parsers.
#[doc(hidden)]
pub fn build_test_mp4(width: u16, height: u16, fps: u32, seconds: u32, with_audio: bool) -> Vec<u8> {
    fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    }
    fn full(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut p = vec![0, 0, 0, 0];
        p.extend_from_slice(payload);
        boxed(kind, &p)
    }
    let be32 = |v: u32| v.to_be_bytes();
    let created = (1_760_000_000u64 + MP4_EPOCH_OFFSET) as u32;

    let time_header = |kind: &[u8; 4], timescale: u32, duration: u32, tail: &[u8]| {
        let mut p = vec![];
        p.extend_from_slice(&be32(created));
        p.extend_from_slice(&be32(created));
        p.extend_from_slice(&be32(timescale));
        p.extend_from_slice(&be32(duration));
        p.extend_from_slice(tail);
        full(kind, &p)
    };

    let track = |id: u32, handler: &[u8; 4], timescale: u32, samples: u32, entry: Vec<u8>, w: u16, h: u16| {
        let mut tkhd = vec![];
        tkhd.extend_from_slice(&be32(created));
        tkhd.extend_from_slice(&be32(created));
        tkhd.extend_from_slice(&be32(id));
        tkhd.extend_from_slice(&[0; 4]);
        tkhd.extend_from_slice(&be32(seconds * 1000));
        tkhd.extend_from_slice(&[0; 8 + 2 + 2 + 2 + 2 + 36]);
        tkhd.extend_from_slice(&be32(u32::from(w) << 16));
        tkhd.extend_from_slice(&be32(u32::from(h) << 16));

        let mut hdlr = vec![0; 4];
        hdlr.extend_from_slice(handler);
        hdlr.extend_from_slice(&[0; 12]);
        hdlr.push(0);

        let mut stsd = be32(1).to_vec();
        stsd.extend(boxed(&entry[..4].try_into().unwrap(), &entry[4..]));
        let mut stts = be32(1).to_vec();
        stts.extend_from_slice(&be32(samples));
        stts.extend_from_slice(&be32(timescale * seconds / samples.max(1)));

        let stbl = boxed(b"stbl", &[full(b"stsd", &stsd), full(b"stts", &stts)].concat());
        let minf = boxed(b"minf", &stbl);
        let mdhd = time_header(b"mdhd", timescale, timescale * seconds, &[0x55, 0xc4, 0, 0]);
        let mdia = boxed(b"mdia", &[mdhd, full(b"hdlr", &hdlr), minf].concat());
        boxed(b"trak", &[full(b"tkhd", &tkhd), mdia].concat())
    };

    let mut avc1 = b"avc1".to_vec();
    avc1.extend_from_slice(&[0; 6 + 2 + 16]);
    avc1.extend_from_slice(&width.to_be_bytes());
    avc1.extend_from_slice(&height.to_be_bytes());
    avc1.extend_from_slice(&[0; 50]);

    let mut moov = time_header(b"mvhd", 1000, seconds * 1000, &[0; 80]);
    moov.extend(track(1, b"vide", 90_000, fps * seconds, avc1, width, height));
    if with_audio {
        let mut mp4a = b"mp4a".to_vec();
        mp4a.extend_from_slice(&[0; 6 + 2 + 8]);
        mp4a.extend_from_slice(&1u16.to_be_bytes());
        mp4a.extend_from_slice(&16u16.to_be_bytes());
        mp4a.extend_from_slice(&[0; 4]);
        mp4a.extend_from_slice(&be32(48_000 << 16));
        moov.extend(track(2, b"soun", 48_000, 48_000 * seconds / 1024, mp4a, 0, 0));
    }

    let mut ftyp = b"isom".to_vec();
    ftyp.extend_from_slice(&be32(512));
    ftyp.extend_from_slice(b"isomavc1");
    [boxed(b"ftyp", &ftyp), boxed(b"moov", &moov), boxed(b"mdat", &[0u8; 64])].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_was_built() {
        let info = Mp4Info::from_bytes(&build_test_mp4(1920, 1080, 25, 12, true)).unwrap();
        assert_eq!(info.brand.as_deref(), Some("isom"));
        assert_eq!(info.duration, Some(12.0));
        assert_eq!(info.created_unix, Some(1_760_000_000));
        assert!(info.fast_start);
        assert!(!info.fragmented);

        let v = info.video().unwrap();
        assert_eq!((v.codec.as_str(), v.width, v.height), ("avc1", Some(1920), Some(1080)));
        assert_eq!(v.sample_count, 300);
        assert!((v.frame_rate().unwrap() - 25.0).abs() < 1e-9);

        let a = info.audio().unwrap();
        assert_eq!((a.codec.as_str(), a.channels, a.sample_rate), ("mp4a", Some(1), Some(48_000)));
    }

    #[test]
    fn moov_after_mdat_is_not_fast_start() {
        let built = build_test_mp4(640, 480, 30, 2, false);
        // Move the mdat (the last 72 bytes) before the moov.
        let ftyp_len = u32::from_be_bytes(built[..4].try_into().unwrap()) as usize;
        let (head, rest) = built.split_at(ftyp_len);
        let (moov, mdat) = rest.split_at(rest.len() - 72);
        let reordered = [head, mdat, moov].concat();
        let info = Mp4Info::from_bytes(&reordered).unwrap();
        assert!(!info.fast_start);
        assert_eq!(info.video().unwrap().width, Some(640));
        assert!(info.audio().is_none());
    }

    #[test]
    fn not_an_mp4() {
        assert!(Mp4Info::from_bytes(b"{\"name\":\"recording\"}").is_err());
        assert!(Mp4Info::from_bytes(&[]).is_err());
    }
}
