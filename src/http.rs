//! Plain HTTP to a unit, for the files on its SD card.
//!
//! The unit serves its recordings over HTTP on the same port as the
//! WebSocket: a recording's files live under its `http-path`, e.g.
//! `GET /recordings/<folder>/recording.g3`. Each request here opens its own
//! connection, and callers fetch one file at a time: the unit may crash
//! when asked for several at once.
//!
//! The socket is opened here rather than from a URL, for the same reason as
//! the WebSocket's: a link-local IPv6 address needs its interface scope, and a
//! URL cannot carry one.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use http_body_util::{BodyExt, Empty};
use hyper::body::{Bytes, Incoming};
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use log::debug;
use tokio::net::TcpStream;

use crate::protocol::HTTP_PORT;

/// Deadline for the TCP connection.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Deadline for the response head, once connected. A unit answers at once
/// when idle; this is slack for one that is busy recording.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(30);

/// Longest wait for the next piece of a body before giving up on it.
pub(crate) const IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// The `Host` header for an address: brackets for IPv6, no scope, and the
/// port only when it is not 80.
pub(crate) fn host_header(addr: SocketAddr) -> String {
    let host = match addr.ip() {
        IpAddr::V4(ip) => ip.to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
    };
    if addr.port() == HTTP_PORT {
        host
    } else {
        format!("{host}:{}", addr.port())
    }
}

/// `http://<host><path>`, for showing a person where a file is.
pub fn url(addr: SocketAddr, path: &str) -> String {
    format!("http://{}{}", host_header(addr), path)
}

/// Percent-encode what a path segment cannot carry as it is.
///
/// Recording folder and file names are plain, but a visible name typed by a
/// person can end up in one, and a space in a request line ends it.
pub(crate) fn encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' | b'!' | b':' | b'?' | b'=' | b'&' => out.push(b as char),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// Send one request and return the response with its body unread.
pub(crate) async fn request(addr: SocketAddr, method: Method, path: &str) -> Result<Response<Incoming>> {
    request_with(addr, method, path, &[]).await
}

/// [`request`] with extra headers, e.g. `Range`.
pub(crate) async fn request_with(addr: SocketAddr, method: Method, path: &str, headers: &[(&str, String)]) -> Result<Response<Incoming>> {
    let path = encode_path(path);
    let what = format!("{method} {}", url(addr, &path));
    let exchange = async {
        let stream = tokio::time::timeout(CONNECT_TIMEOUT, TcpStream::connect(addr))
            .await
            .map_err(|_| anyhow!("could not connect within {} s", CONNECT_TIMEOUT.as_secs()))??;
        stream.set_nodelay(true)?;
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream)).await?;
        tokio::spawn(async move {
            if let Err(e) = connection.await {
                debug!("http connection: {e}");
            }
        });
        let mut request = Request::builder().method(method).uri(&path).header(hyper::header::HOST, host_header(addr));
        for (name, value) in headers {
            request = request.header(*name, value);
        }
        let request = request.body(Empty::<Bytes>::new())?;
        anyhow::Ok(sender.send_request(request).await?)
    };
    let response = tokio::time::timeout(CONNECT_TIMEOUT + RESPONSE_TIMEOUT, exchange)
        .await
        .map_err(|_| anyhow!("{what}: no response within {} s", (CONNECT_TIMEOUT + RESPONSE_TIMEOUT).as_secs()))?
        .with_context(|| what.clone())?;
    debug!("{what} → {}", response.status());
    if response.status() == StatusCode::NOT_FOUND {
        bail!("{what}: not found");
    }
    if !response.status().is_success() {
        bail!("{what}: HTTP {}", response.status());
    }
    Ok(response)
}

/// `GET` a whole file into memory.
pub async fn get(addr: SocketAddr, path: &str) -> Result<Vec<u8>> {
    let response = request(addr, Method::GET, path).await?;
    let mut body = response.into_body();
    let mut out = Vec::new();
    while let Some(frame) = next_frame(&mut body).await? {
        out.extend_from_slice(&frame);
    }
    Ok(out)
}

/// A request with an optional JSON body, returning the response body —
/// for APIs that take JSON in (the Glasses 2 REST API). Empty bodies come
/// back as `Value::Null`; bodies that are not JSON are an error.
pub async fn json(addr: SocketAddr, method: Method, path: &str, body: Option<&serde_json::Value>) -> Result<serde_json::Value> {
    use http_body_util::Full;
    let path = encode_path(path);
    let what = format!("{method} {}", url(addr, &path));
    let payload = body.map(std::string::ToString::to_string).unwrap_or_default();
    let exchange = async {
        let stream = tokio::time::timeout(CONNECT_TIMEOUT, TcpStream::connect(addr))
            .await
            .map_err(|_| anyhow!("could not connect within {} s", CONNECT_TIMEOUT.as_secs()))??;
        stream.set_nodelay(true)?;
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream)).await?;
        tokio::spawn(async move {
            if let Err(e) = connection.await {
                debug!("http connection: {e}");
            }
        });
        let mut request = Request::builder().method(method).uri(&path).header(hyper::header::HOST, host_header(addr));
        if body.is_some() {
            request = request.header(hyper::header::CONTENT_TYPE, "application/json");
        }
        let response = sender.send_request(request.body(Full::new(Bytes::from(payload)))?).await?;
        let status = response.status();
        let mut incoming = response.into_body();
        let mut out = Vec::new();
        while let Some(frame) = next_frame(&mut incoming).await? {
            out.extend_from_slice(&frame);
        }
        anyhow::Ok((status, out))
    };
    let (status, bytes) = tokio::time::timeout(CONNECT_TIMEOUT + RESPONSE_TIMEOUT, exchange)
        .await
        .map_err(|_| anyhow!("{what}: no response within {} s", (CONNECT_TIMEOUT + RESPONSE_TIMEOUT).as_secs()))?
        .with_context(|| what.clone())?;
    debug!("{what} → {status}");
    if !status.is_success() {
        let detail = String::from_utf8_lossy(&bytes);
        bail!("{what}: HTTP {status}{}", if detail.trim().is_empty() { String::new() } else { format!(": {}", detail.trim()) });
    }
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(serde_json::Value::Null);
    }
    serde_json::from_slice(&bytes).with_context(|| format!("{what}: the reply is not JSON"))
}

/// `GET` a byte range, `[start, start + len)`.
///
/// Returns `None` when the server ignored the range and began sending the
/// whole file — the connection is dropped at that point rather than read to
/// the end, so asking costs nothing on a server without range support.
pub async fn get_range(addr: SocketAddr, path: &str, start: u64, len: u64) -> Result<Option<Vec<u8>>> {
    let range = format!("bytes={start}-{}", start + len.max(1) - 1);
    let response = request_with(addr, Method::GET, path, &[("Range", range)]).await?;
    if response.status() != StatusCode::PARTIAL_CONTENT {
        return Ok(None);
    }
    let mut body = response.into_body();
    let mut out = Vec::with_capacity(len as usize);
    while let Some(frame) = next_frame(&mut body).await? {
        out.extend_from_slice(&frame);
    }
    Ok(Some(out))
}

/// `POST` a file as the request body, streamed from disk, reporting
/// `(bytes sent, total)`. Returns the response body.
///
/// For the firmware upload, which can take minutes.
pub async fn post_file(
    addr: SocketAddr,
    path: &str,
    file: &std::path::Path,
    timeout: Duration,
    mut progress: impl FnMut(u64, u64) + Send + 'static,
) -> Result<Vec<u8>> {
    use futures_util::StreamExt as _;
    use hyper::body::Frame;
    use tokio::io::AsyncReadExt;

    let total = tokio::fs::metadata(file).await.with_context(|| format!("reading {}", file.display()))?.len();
    let reader = tokio::fs::File::open(file).await?;
    let chunks = futures_util::stream::unfold((reader, 0u64), move |(mut reader, sent)| async move {
        let mut buf = vec![0u8; 256 * 1024];
        match reader.read(&mut buf).await {
            Ok(0) => None,
            Ok(n) => {
                buf.truncate(n);
                Some((Ok::<_, std::io::Error>(Frame::data(Bytes::from(buf))), (reader, sent + n as u64)))
            }
            Err(e) => Some((Err(e), (reader, sent))),
        }
    });
    let mut sent = 0u64;
    let chunks = chunks.map(move |frame| {
        if let Ok(f) = &frame {
            if let Some(d) = f.data_ref() {
                sent += d.len() as u64;
                progress(sent, total);
            }
        }
        frame
    });
    let body = http_body_util::StreamBody::new(chunks);

    let encoded = encode_path(path);
    let what = format!("POST {}", url(addr, &encoded));
    let exchange = async {
        let stream = TcpStream::connect(addr).await?;
        stream.set_nodelay(true)?;
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream)).await?;
        tokio::spawn(async move {
            if let Err(e) = connection.await {
                debug!("http connection: {e}");
            }
        });
        let request = Request::builder()
            .method(Method::POST)
            .uri(&encoded)
            .header(hyper::header::HOST, host_header(addr))
            .header(hyper::header::CONTENT_TYPE, "application/octet-stream")
            .header(hyper::header::CONTENT_LENGTH, total)
            .body(body)?;
        let response = sender.send_request(request).await?;
        let status = response.status();
        let mut body = response.into_body();
        let mut out = Vec::new();
        while let Some(frame) = next_frame(&mut body).await? {
            out.extend_from_slice(&frame);
        }
        if !status.is_success() {
            bail!("HTTP {status}: {}", String::from_utf8_lossy(&out));
        }
        anyhow::Ok(out)
    };
    tokio::time::timeout(timeout, exchange).await.map_err(|_| anyhow!("{what}: not finished within {} s", timeout.as_secs()))?.with_context(|| what.clone())
}

/// The size of a file, from a `HEAD` request's `Content-Length`.
pub async fn size(addr: SocketAddr, path: &str) -> Result<Option<u64>> {
    let response = request(addr, Method::HEAD, path).await?;
    Ok(content_length(&response))
}

pub(crate) fn content_length(response: &Response<Incoming>) -> Option<u64> {
    response.headers().get(hyper::header::CONTENT_LENGTH)?.to_str().ok()?.parse().ok()
}

/// The next data frame of a body, or `None` at its end.
pub(crate) async fn next_frame(body: &mut Incoming) -> Result<Option<Bytes>> {
    loop {
        let frame = tokio::time::timeout(IDLE_TIMEOUT, body.frame()).await.map_err(|_| anyhow!("transfer stalled for {} s", IDLE_TIMEOUT.as_secs()))?;
        match frame {
            None => return Ok(None),
            Some(frame) => {
                // Trailers are not data; skip them.
                if let Ok(data) = frame?.into_data() {
                    return Ok(Some(data));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv6Addr, SocketAddrV6};

    #[test]
    fn host_headers() {
        assert_eq!(host_header("10.0.0.5:80".parse().unwrap()), "10.0.0.5");
        assert_eq!(host_header("10.0.0.5:8080".parse().unwrap()), "10.0.0.5:8080");
        let ll = SocketAddr::V6(SocketAddrV6::new("fe80::1".parse::<Ipv6Addr>().unwrap(), 80, 0, 7));
        assert_eq!(host_header(ll), "[fe80::1]");
    }

    #[test]
    fn encodes_only_what_it_must() {
        assert_eq!(encode_path("/recordings/abc/gazedata.gz"), "/recordings/abc/gazedata.gz");
        assert_eq!(encode_path("/recordings/my rec/x"), "/recordings/my%20rec/x");
        assert_eq!(encode_path("/a/ö"), "/a/%C3%B6");
    }
}
