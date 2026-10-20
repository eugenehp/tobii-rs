//! Recordings on the SD card: finding them, describing them, changing them,
//! and getting their files.
//!
//! More methods on [`G3Handle`]. The API side (`/recordings/<uuid>…`) says
//! what a recording is; the HTTP side (`http://<unit><http-path>/<file>`)
//! serves its files. The two meet in the recording's `http-path`.
//!
//! # Downloads
//!
//! [`G3Handle::download_recording`] copies a recording folder as it is on the
//! card — the index, every file it names, and the metadata entries — one file
//! at a time: the unit may crash when asked for several at once. Each file is written to `<name>.part` and renamed when
//! complete, so a folder never holds a half file under a real name, and a
//! file already present at its full size is not fetched again — re-running an
//! interrupted download resumes it.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use log::{debug, info, warn};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;

use crate::files::{self, Meta, RecordingIndex, INDEX_FILE, PARTICIPANT_KEY};
use crate::g3_client::G3Handle;
use crate::http;
use crate::mp4::{self, Mp4Info};
use crate::protocol::{paths, recording_member};
use crate::types::{GazeSample, ImuSample, RecordingInfo, SyncPortSample, UserEvent};

/// A file of a recording, as served by the unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
    /// Path within the recording folder, e.g. `gazedata.gz` or
    /// `meta/participant`.
    pub name: String,
    /// HTTP path on the unit.
    pub path: String,
}

/// Where a download is.
#[derive(Debug, Clone)]
pub struct DownloadProgress {
    /// The file being fetched.
    pub file: String,
    /// Index of that file, and how many there are.
    pub file_index: usize,
    pub file_count: usize,
    /// Bytes of this file so far, and its size when known.
    pub file_bytes: u64,
    pub file_size: Option<u64>,
    /// Bytes of the whole download so far, and its total when known.
    pub bytes: u64,
    pub total: Option<u64>,
}

impl DownloadProgress {
    /// The share done, `0`–`1`, when the total is known.
    pub fn fraction(&self) -> Option<f64> {
        self.total.filter(|&t| t > 0).map(|t| self.bytes as f64 / t as f64)
    }
}

/// What a finished download produced.
#[derive(Debug, Clone)]
pub struct Downloaded {
    /// The recording folder that was written.
    pub dir: PathBuf,
    /// Every file in it, in the order fetched.
    pub files: Vec<PathBuf>,
    /// Bytes fetched — less than the folder's size when a resumed download
    /// skipped files already complete.
    pub fetched: u64,
}

/// A recording's folder name made safe as a single path component.
fn safe_component(name: &str) -> String {
    let cleaned: String = name.chars().map(|c| if c == '/' || c == '\\' || c == ':' || c.is_control() { '_' } else { c }).collect();
    match cleaned.trim() {
        "" | "." | ".." => "recording".to_owned(),
        other => other.to_owned(),
    }
}

/// A file name from the index, checked to stay inside the recording folder.
fn safe_relative(name: &str) -> Result<PathBuf> {
    let path = Path::new(name);
    if path.is_absolute() || path.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
        bail!("refusing file name {name:?} from the unit: it leaves the recording folder");
    }
    Ok(path.to_path_buf())
}

fn string(v: Value) -> Option<String> {
    v.as_str().filter(|s| !s.is_empty()).map(str::to_owned)
}

impl G3Handle {
    // ── Listing and describing ────────────────────────────────────────────────

    /// UUIDs of the recordings on the SD card, as the unit lists them.
    pub async fn recording_ids(&self) -> Result<Vec<String>> {
        let node = self.get(paths::RECORDINGS).await?;
        Ok(node.get("children").and_then(Value::as_array).map(|c| c.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()).unwrap_or_default())
    }

    /// What the API says about one recording.
    pub async fn recording(&self, uuid: &str) -> Result<RecordingInfo> {
        let get = |member: &str| {
            let path = recording_member(uuid, member);
            async move { self.get(&path).await.ok() }
        };
        let (visible_name, name, folder, created, duration, http_path, overlay, samples, valid) = tokio::join!(
            get(".visible-name"),
            get(".name"),
            get(".folder"),
            get(".created"),
            get(".duration"),
            get(".http-path"),
            get(".gaze-overlay"),
            get(".gaze-samples"),
            get(".valid-gaze-samples"),
        );
        if http_path.is_none() && folder.is_none() && name.is_none() {
            bail!("no recording {uuid} on the unit");
        }
        Ok(RecordingInfo {
            uuid: uuid.to_owned(),
            // The visible name is what a person typed; `name` is the folder
            // name the unit generated, which is what is left when they typed
            // nothing.
            name: visible_name.and_then(string).or_else(|| name.and_then(string)),
            folder: folder.and_then(string),
            created: created.and_then(string),
            duration: duration.and_then(|v| v.as_f64()),
            http_path: http_path.and_then(string),
            gaze_overlay: overlay.and_then(|v| v.as_bool()),
            gaze_samples: samples.and_then(|v| v.as_u64()),
            valid_gaze_samples: valid.and_then(|v| v.as_u64()),
        })
    }

    /// Every recording on the SD card, in the order the unit lists them.
    pub async fn recordings(&self) -> Result<Vec<RecordingInfo>> {
        let mut out = vec![];
        // One at a time: each is nine requests, and the unit is small.
        for uuid in self.recording_ids().await? {
            match self.recording(&uuid).await {
                Ok(r) => out.push(r),
                Err(e) => warn!("recording {uuid}: {e:#}"),
            }
        }
        Ok(out)
    }

    /// Find a recording by UUID, UUID prefix, name, or `latest` — what a
    /// person might type.
    pub async fn find_recording(&self, wanted: &str) -> Result<RecordingInfo> {
        let all = self.recordings().await?;
        if wanted == "latest" || wanted == "last" {
            return all.into_iter().max_by(|a, b| a.created.cmp(&b.created)).ok_or_else(|| anyhow!("there are no recordings on the unit"));
        }
        let lower = wanted.to_lowercase();
        let matches: Vec<RecordingInfo> = all
            .into_iter()
            .filter(|r| r.uuid.starts_with(&lower) || r.name.as_deref().is_some_and(|n| n.to_lowercase() == lower) || r.folder.as_deref() == Some(wanted))
            .collect();
        match matches.len() {
            0 => bail!("no recording matches {wanted:?}"),
            1 => Ok(matches.into_iter().next().unwrap()),
            n => bail!("{n} recordings match {wanted:?} — give more of the UUID"),
        }
    }

    /// Delete a recording from the SD card (`recordings!delete`). There is
    /// no undo.
    pub async fn delete_recording(&self, uuid: &str) -> Result<()> {
        let ok = self.call(paths::RECORDINGS_DELETE, vec![json!(uuid)]).await?;
        if ok != Value::Bool(true) {
            bail!("the unit did not delete {uuid} ({ok})");
        }
        info!("deleted recording {uuid}");
        Ok(())
    }

    /// Rename a recording (`recordings/<uuid>.visible-name`).
    pub async fn rename_recording(&self, uuid: &str, name: &str) -> Result<()> {
        let ok = self.post(&recording_member(uuid, ".visible-name"), json!(name)).await?;
        if ok != Value::Bool(true) {
            bail!("the unit did not rename {uuid} ({ok})");
        }
        Ok(())
    }

    // ── Metadata ──────────────────────────────────────────────────────────────

    /// Metadata keys stored with a recording.
    pub async fn recording_meta_keys(&self, uuid: &str) -> Result<Vec<String>> {
        let v = self.call(&recording_member(uuid, "!meta-keys"), vec![]).await?;
        Ok(v.as_array().map(|a| a.iter().filter_map(|k| k.as_str().map(str::to_owned)).collect()).unwrap_or_default())
    }

    /// One metadata entry of a recording; `None` when absent.
    pub async fn recording_meta(&self, uuid: &str, key: &str) -> Result<Option<Meta>> {
        match self.call(&recording_member(uuid, "!meta-lookup"), vec![json!(key)]).await? {
            Value::Null => Ok(None),
            Value::String(s) if s.is_empty() => Ok(None),
            Value::String(s) => Meta::decode(&s).map(Some),
            other => bail!("meta-lookup {key}: expected base64 text, got {other}"),
        }
    }

    /// Store bytes under a key with a finished recording.
    pub async fn set_recording_meta(&self, uuid: &str, key: &str, bytes: &[u8]) -> Result<()> {
        let ok = self.call(&recording_member(uuid, "!meta-insert"), vec![json!(key), json!(Meta::encode_bytes(bytes))]).await?;
        if ok != Value::Bool(true) {
            bail!("the unit did not store {key} on {uuid} ({ok})");
        }
        Ok(())
    }

    /// A recording's participant data (the `participant` metadata entry).
    pub async fn recording_participant(&self, uuid: &str) -> Result<Option<Value>> {
        Ok(match self.recording_meta(uuid, PARTICIPANT_KEY).await? {
            Some(Meta::Json(v)) => Some(v),
            Some(other) => Some(Value::String(String::from_utf8_lossy(&other.into_bytes()).into_owned())),
            None => None,
        })
    }

    // ── Files ─────────────────────────────────────────────────────────────────

    /// The HTTP path a recording's files are served under.
    pub async fn recording_http_path(&self, uuid: &str) -> Result<String> {
        let v = self.get(&recording_member(uuid, ".http-path")).await?;
        string(v).ok_or_else(|| anyhow!("recording {uuid} has no http-path"))
    }

    /// A recording's index, `recording.g3`, parsed.
    pub async fn recording_index(&self, uuid: &str) -> Result<RecordingIndex> {
        let base = self.recording_http_path(uuid).await?;
        let bytes = http::get(self.address(), &format!("{base}/{INDEX_FILE}")).await?;
        RecordingIndex::parse(&bytes)
    }

    /// Every file of a recording: the index, what it names, and the metadata
    /// entries.
    pub async fn recording_files(&self, uuid: &str) -> Result<Vec<RemoteFile>> {
        let base = self.recording_http_path(uuid).await?;
        let index = RecordingIndex::parse(&http::get(self.address(), &format!("{base}/{INDEX_FILE}")).await?)?;
        let keys = self.recording_meta_keys(uuid).await.unwrap_or_else(|e| {
            debug!("meta-keys {uuid}: {e:#}");
            vec![]
        });

        let mut names = vec![INDEX_FILE.to_owned()];
        names.extend(index.files());
        names.extend(keys.iter().map(|k| format!("{}/{k}", index.meta_folder)));
        names.dedup();
        Ok(names.into_iter().map(|name| RemoteFile { path: format!("{base}/{name}"), name }).collect())
    }

    /// One file of a recording, as stored — gzipped data files stay gzipped.
    pub async fn fetch_recording_file(&self, uuid: &str, name: &str) -> Result<Vec<u8>> {
        safe_relative(name)?;
        let base = self.recording_http_path(uuid).await?;
        http::get(self.address(), &format!("{base}/{name}")).await
    }

    async fn fetch_named(&self, uuid: &str, pick: fn(&RecordingIndex) -> Option<&String>, what: &str) -> Result<Vec<u8>> {
        let index = self.recording_index(uuid).await?;
        let name = pick(&index).ok_or_else(|| anyhow!("recording {uuid} has no {what} file"))?.clone();
        self.fetch_recording_file(uuid, &name).await
    }

    /// A recording's gaze data, decoded. Timestamps are seconds from the
    /// start of the recording, as in the scene video.
    pub async fn recording_gaze(&self, uuid: &str) -> Result<Vec<GazeSample>> {
        files::parse_gaze_data(&self.fetch_named(uuid, |i| i.gaze_file.as_ref(), "gaze").await?)
    }

    /// A recording's IMU data, decoded.
    pub async fn recording_imu(&self, uuid: &str) -> Result<Vec<ImuSample>> {
        files::parse_imu_data(&self.fetch_named(uuid, |i| i.imu_file.as_ref(), "IMU").await?)
    }

    /// A recording's user events and sync-port changes, decoded.
    pub async fn recording_events(&self, uuid: &str) -> Result<(Vec<UserEvent>, Vec<SyncPortSample>)> {
        files::parse_event_data(&self.fetch_named(uuid, |i| i.events_file.as_ref(), "event").await?)
    }

    /// The scene video's container metadata — duration, resolution, codec,
    /// frame rate, audio — without downloading the video.
    ///
    /// Walks the file's top-level boxes by HTTP byte range and fetches only
    /// the `moov`. On a server that ignores ranges, falls back to streaming
    /// the file to a temporary file and reading that.
    pub async fn recording_video_info(&self, uuid: &str) -> Result<Mp4Info> {
        let index = self.recording_index(uuid).await?;
        let name = index.scene_video.ok_or_else(|| anyhow!("recording {uuid} has no scene video"))?;
        safe_relative(&name)?;
        let path = format!("{}/{name}", self.recording_http_path(uuid).await?);
        let addr = self.address();

        let size = http::size(addr, &path).await?.ok_or_else(|| anyhow!("{path}: no Content-Length"))?;
        let mut at = 0u64;
        let mut brand = None;
        let mut seen_mdat = false;
        while at + 8 <= size {
            let Some(head) = http::get_range(addr, &path, at, 16.min(size - at)).await? else {
                debug!("{path}: no range support; reading the whole file");
                return self.video_info_by_download(&path).await;
            };
            let (kind, header_len, box_size) = mp4::box_header(&head)?;
            let box_size = box_size.unwrap_or(size - at);
            match &kind {
                b"ftyp" => {
                    if let Some(p) = http::get_range(addr, &path, at + header_len, 4).await? {
                        brand = mp4::brand(&p);
                    }
                }
                b"moov" => {
                    let payload = box_size - header_len;
                    let moov =
                        http::get_range(addr, &path, at + header_len, payload).await?.ok_or_else(|| anyhow!("{path}: range request for moov refused"))?;
                    return Ok(mp4::from_moov(&moov, brand, !seen_mdat)?);
                }
                b"mdat" => seen_mdat = true,
                _ => {}
            }
            at += box_size;
        }
        bail!("{path}: no moov box — not an MP4, or still being written")
    }

    async fn video_info_by_download(&self, path: &str) -> Result<Mp4Info> {
        let tmp = std::env::temp_dir().join(format!("tobii-{}.mp4", std::process::id()));
        let result = async {
            fetch_to_file(self.address(), path, &tmp, &mut |_, _| {}).await?;
            Ok(Mp4Info::open(&tmp)?)
        }
        .await;
        let _ = tokio::fs::remove_file(&tmp).await;
        result
    }

    /// Download one file of a recording to `dest`.
    pub async fn download_recording_file(
        &self,
        uuid: &str,
        name: &str,
        dest: impl AsRef<Path>,
        mut progress: impl FnMut(u64, Option<u64>) + Send,
    ) -> Result<u64> {
        safe_relative(name)?;
        let base = self.recording_http_path(uuid).await?;
        fetch_to_file(self.address(), &format!("{base}/{name}"), dest.as_ref(), &mut progress).await
    }

    /// Download a whole recording into `dest_dir/<folder>/`, as it is on the
    /// SD card, reporting progress as it goes. Returns the folder written.
    ///
    /// Read the result with [`crate::files::LocalRecording::open`].
    pub async fn download_recording(&self, uuid: &str, dest_dir: impl AsRef<Path>, mut progress: impl FnMut(&DownloadProgress) + Send) -> Result<Downloaded> {
        let info = self.recording(uuid).await?;
        let folder = info.folder.clone().or(info.name.clone()).unwrap_or_else(|| uuid.to_owned());
        let dir = dest_dir.as_ref().join(safe_component(&folder));
        let files = self.recording_files(uuid).await?;
        let addr = self.address();

        // Sizes first, one at a time: the unit may crash if asked in
        // parallel.
        let mut sizes = Vec::with_capacity(files.len());
        for f in &files {
            sizes.push(http::size(addr, &f.path).await.unwrap_or(None));
        }
        let total = sizes.iter().try_fold(0u64, |acc, s| s.map(|s| acc + s));

        tokio::fs::create_dir_all(&dir).await.with_context(|| format!("creating {}", dir.display()))?;
        let mut written = Vec::with_capacity(files.len());
        let mut done = 0u64;
        let mut fetched = 0u64;
        for (i, (file, size)) in files.iter().zip(&sizes).enumerate() {
            let dest = dir.join(safe_relative(&file.name)?);
            let mut report =
                DownloadProgress { file: file.name.clone(), file_index: i, file_count: files.len(), file_bytes: 0, file_size: *size, bytes: done, total };

            // Already here at full size: a resumed download.
            if let (Some(size), Ok(meta)) = (size, tokio::fs::metadata(&dest).await) {
                if meta.len() == *size {
                    debug!("{}: already complete", file.name);
                    done += size;
                    report.file_bytes = *size;
                    report.bytes = done;
                    progress(&report);
                    written.push(dest);
                    continue;
                }
            }

            progress(&report);
            let n = fetch_to_file(addr, &file.path, &dest, &mut |file_bytes, file_size| {
                report.file_bytes = file_bytes;
                report.file_size = file_size.or(report.file_size);
                report.bytes = done + file_bytes;
                progress(&report);
            })
            .await
            .with_context(|| format!("downloading {}", file.name))?;
            done += n;
            fetched += n;
            written.push(dest);
        }
        info!("downloaded {uuid} to {} ({fetched} bytes)", dir.display());
        Ok(Downloaded { dir, files: written, fetched })
    }
}

/// Stream one HTTP file to `dest` via `dest.part`, reporting
/// `(bytes so far, size)`.
async fn fetch_to_file(addr: std::net::SocketAddr, path: &str, dest: &Path, progress: &mut (dyn FnMut(u64, Option<u64>) + Send)) -> Result<u64> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let mut part_name = dest.file_name().unwrap_or_default().to_os_string();
    part_name.push(".part");
    let part = dest.with_file_name(part_name);

    let result = async {
        let response = http::request(addr, hyper::Method::GET, path).await?;
        let size = http::content_length(&response);
        let mut body = response.into_body();
        let mut file = tokio::fs::File::create(&part).await.with_context(|| format!("creating {}", part.display()))?;
        let mut n = 0u64;
        progress(0, size);
        while let Some(chunk) = http::next_frame(&mut body).await? {
            file.write_all(&chunk).await?;
            n += chunk.len() as u64;
            progress(n, size);
        }
        file.flush().await?;
        if let Some(size) = size {
            if n != size {
                bail!("{path}: got {n} of {size} bytes");
            }
        }
        anyhow::Ok(n)
    }
    .await;

    match result {
        Ok(n) => {
            tokio::fs::rename(&part, dest).await.with_context(|| format!("finishing {}", dest.display()))?;
            Ok(n)
        }
        Err(e) => {
            let _ = tokio::fs::remove_file(&part).await;
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_from_the_unit_stay_inside() {
        assert!(safe_relative("gazedata.gz").is_ok());
        assert!(safe_relative("meta/participant").is_ok());
        assert!(safe_relative("../etc/passwd").is_err());
        assert!(safe_relative("/etc/passwd").is_err());
        assert!(safe_relative("meta/../../x").is_err());
        assert_eq!(safe_component("a/b:c"), "a_b_c");
        assert_eq!(safe_component(".."), "recording");
    }
}
