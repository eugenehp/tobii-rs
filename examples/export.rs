//! The newest recording's scene video with the gaze point drawn in, as MP4 —
//! and its first frames read back.
//!
//! ```text
//! TOBII_HOST=127.0.0.1:8080 cargo run --example export [OUT.mp4]
//! ```

use tobii::prelude::*;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let out = std::env::args().nth(1).unwrap_or_else(|| "gaze.mp4".into());
    let (_events, unit) = G3Client::new(G3ClientConfig::default()).connect().await?;
    let rec = unit.find_recording("latest").await?;

    let stats = unit
        .export_recording_video(&rec.uuid, &out, &ExportOptions::default(), |phase| {
            if let ExportPhase::Rendering(p) = phase {
                if p.frames_done % 100 == 0 {
                    eprintln!("  {:.0}%", p.fraction() * 100.0);
                }
            }
        })
        .await?;
    if stats.copied {
        println!("{out}: copied as recorded — the gaze is already in this recording's picture");
    } else {
        println!("{out}: {} frames, {} with gaze drawn", stats.frames, stats.frames_with_gaze);
    }

    // Read it back, frame by frame.
    let reader = VideoReader::open(&out)?;
    println!("{}×{} at {:.0} fps, decoded with {:?}", reader.width(), reader.height(), reader.frame_rate(), reader.backend());
    for frame in reader.take(3) {
        let frame = frame?;
        println!("  frame at {:.2} s, {} bytes of BGRA", frame.time, frame.bgra.len());
    }
    Ok(())
}
