//! WebRTC signalling — the unit's other way of sending live video, audio
//! and gaze.
//!
//! This is the signalling only; the media needs a WebRTC stack, which this
//! crate does not carry (its own live view reads the unit's RTSP stream
//! instead — see [`crate::live`]). With a stack of your own, the session is:
//!
//! 1. [`G3Handle::webrtc_create`] → a session id.
//! 2. Optionally [`G3Handle::webrtc_set_stun_server`].
//! 3. Subscribe with [`G3Handle::webrtc_watch`]: the unit's ICE candidates
//!    arrive as [`crate::types::G3Event::WebRtcIceCandidate`], and an expired
//!    session as [`crate::types::G3Event::WebRtcTimedOut`].
//! 4. [`G3Handle::webrtc_setup`] → the unit's SDP offer. A client that
//!    does not want the eye cameras disables the eye-camera stream with [`suspend_stream`]`(sdp,
//!    "eyesvideo")` before using it.
//! 5. Create an answer and send it with [`G3Handle::webrtc_start`].
//! 6. Send your ICE candidates with [`G3Handle::webrtc_add_ice_candidate`].
//! 7. Call [`G3Handle::webrtc_keepalive`] every few seconds (5.5 s works).
//! 8. [`G3Handle::webrtc_delete`] when done.
//!
//! The answering side must create a data channel named `gaze`; the unit
//! sends gaze samples on it as `[timestamp, {gaze2d, …}]`, which
//! [`crate::parse::parse_gaze`] decodes.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use crate::g3_client::G3Handle;

pub const WEBRTC: &str = "/webrtc";

/// Disable one media section of an SDP offer by setting its port to 0 —
/// used to turn off `eyesvideo`.
pub fn suspend_stream(sdp: &str, mid: &str) -> String {
    // Split before every line starting `m=`, keeping the separators.
    let mut sections: Vec<String> = vec![String::new()];
    for line in sdp.split_inclusive('\n') {
        if line.starts_with("m=") {
            sections.push(String::new());
        }
        sections.last_mut().unwrap().push_str(line);
    }
    let marker = format!("a=mid:{mid}");
    for section in sections.iter_mut().skip(1) {
        if !section.lines().any(|l| l.trim_end() == marker) {
            continue;
        }
        let (first, rest) = section.split_once('\n').map(|(a, b)| (a.to_owned(), b.to_owned())).unwrap_or((section.clone(), String::new()));
        // m=<media> <port>[/<count>] <proto> <fmt…>
        let mut fields: Vec<&str> = first.trim_end_matches('\r').split(' ').collect();
        if fields.len() >= 3 {
            fields[1] = "0";
        }
        let cr = if first.ends_with('\r') { "\r" } else { "" };
        *section = format!("{}{cr}\n{rest}", fields.join(" "));
    }
    sections.concat()
}

fn session(id: &str) -> String {
    format!("{WEBRTC}/{id}")
}

impl G3Handle {
    /// Create a session; returns its id.
    pub async fn webrtc_create(&self) -> Result<String> {
        match self.call(&format!("{WEBRTC}!create"), vec![]).await? {
            Value::String(id) if !id.is_empty() => Ok(id),
            other => bail!("webrtc!create returned {other}"),
        }
    }

    pub async fn webrtc_delete(&self, id: &str) -> Result<()> {
        self.call(&format!("{WEBRTC}!delete"), vec![json!(id)]).await?;
        Ok(())
    }

    /// The unit's SDP offer for a session.
    pub async fn webrtc_setup(&self, id: &str) -> Result<String> {
        match self.call(&format!("{}!setup", session(id)), vec![]).await? {
            Value::String(sdp) => Ok(sdp),
            other => Err(anyhow!("webrtc setup returned {other}")),
        }
    }

    /// Hand the unit the SDP answer; returns whether it started.
    pub async fn webrtc_start(&self, id: &str, answer_sdp: &str) -> Result<bool> {
        Ok(self.call(&format!("{}!start", session(id)), vec![json!(answer_sdp)]).await? == Value::Bool(true))
    }

    pub async fn webrtc_add_ice_candidate(&self, id: &str, sdp_mline_index: u32, candidate: &str) -> Result<()> {
        self.call(&format!("{}!add-ice-candidate", session(id)), vec![json!(sdp_mline_index), json!(candidate)]).await?;
        Ok(())
    }

    pub async fn webrtc_keepalive(&self, id: &str) -> Result<()> {
        self.call(&format!("{}!keepalive", session(id)), vec![]).await?;
        Ok(())
    }

    /// e.g. `stun://stun.example.org:3478`.
    pub async fn webrtc_set_stun_server(&self, id: &str, url: &str) -> Result<()> {
        self.post(&format!("{}.stun-server", session(id)), json!(url)).await?;
        Ok(())
    }

    /// Ask for a keyframe-only stream, for poor links.
    pub async fn webrtc_set_iframe_stream(&self, id: &str, on: bool) -> Result<()> {
        self.post(&format!("{}.iframe-stream", session(id)), json!(on)).await?;
        Ok(())
    }

    /// Subscribe to a session's ICE candidates and its time-out.
    pub async fn webrtc_watch(&self, id: &str) -> Result<()> {
        self.subscribe(&format!("{}:new-ice-candidate", session(id))).await?;
        self.subscribe(&format!("{}:timed-out", session(id))).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suspends_only_the_named_stream() {
        let sdp = "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\na=mid:scenevideo\r\nm=video 9/2 UDP/TLS/RTP/SAVPF 97\r\na=mid:eyesvideo\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\na=mid:gaze\r\n";
        let out = suspend_stream(sdp, "eyesvideo");
        assert!(out.contains("m=video 9 UDP/TLS/RTP/SAVPF 96\r\na=mid:scenevideo"));
        assert!(out.contains("m=video 0 UDP/TLS/RTP/SAVPF 97\r\na=mid:eyesvideo"));
        assert!(out.contains("m=application 9 UDP/DTLS/SCTP"));
        assert_eq!(suspend_stream(sdp, "nothing"), sdp);
    }
}
