//! A pretend Glasses 3 unit, for trying the CLI and TUI without hardware.
//!
//! ```text
//! cargo run --example mock_g3              # 127.0.0.1:8080, RTSP on 127.0.0.1:8554
//! cargo run --example mock_g3 -- 9000      # another port
//!
//! export TOBII_HOST=127.0.0.1:8080       # what the CLI, TUI and examples connect to
//! cargo run -- info
//! cargo run -- export pilot
//! cargo run --bin tobii-tui -- --rtsp 127.0.0.1:8554
//! cargo run --example gaze
//! ```
//!
//! It is the same mock the integration tests run against
//! (`tests/common/mock.rs`): gaze at 50 Hz with fixations, saccades and a
//! blink every four seconds, IMU at 100 Hz, a working recorder, recordings
//! with real files and playable video, and a live RTSP stream.

#[path = "../tests/common/mock.rs"]
mod mock;

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let port: u16 = std::env::args().nth(1).and_then(|p| p.parse().ok()).unwrap_or(8080);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!("mock Glasses 3 unit {} on ws://{}/websocket", mock::SERIAL, listener.local_addr()?);
    #[cfg(feature = "video")]
    println!("live video on rtsp://{}/live/all", mock::video::spawn_rtsp());
    mock::serve_with(listener, mock::Options { real_video: true, ..Default::default() }).await;
    Ok(())
}
