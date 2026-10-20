//! Live gaze from the first unit found, for ten seconds.
//!
//! ```text
//! cargo run --example gaze                                # scan for a unit
//! TOBII_HOST=127.0.0.1:8080 cargo run --example gaze   # or the mock: cargo run --example mock_g3
//! ```

use std::time::{Duration, Instant};

use tobii::prelude::*;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let (mut events, unit) = G3Client::new(G3ClientConfig::default()).connect().await?;
    unit.start().await?;

    let until = Instant::now() + Duration::from_secs(10);
    let (mut samples, mut valid) = (0u32, 0u32);
    while let Ok(Some(event)) = tokio::time::timeout_at(until.into(), events.recv()).await {
        match event {
            G3Event::Gaze(g) => {
                samples += 1;
                if let Some([x, y]) = g.gaze2d {
                    valid += 1;
                    // Every 25th sample: twice a second at 50 Hz.
                    if samples % 25 == 0 {
                        println!("gaze at ({x:.3}, {y:.3}) of the scene camera");
                    }
                }
            }
            G3Event::Disconnected => break,
            _ => {}
        }
    }
    println!("{samples} gaze samples, {valid} with a gaze point");
    Ok(())
}
