//! Download the newest recording and read its gaze data back from disk.
//!
//! ```text
//! TOBII_HOST=127.0.0.1:8080 cargo run --example download [DIR]
//! ```

use tobii::prelude::*;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "recordings".into());
    let (_events, unit) = G3Client::new(G3ClientConfig::default()).connect().await?;

    let rec = unit.find_recording("latest").await?;
    println!("{} — {:.1} s", rec.name.as_deref().unwrap_or(&rec.uuid), rec.duration.unwrap_or(0.0));

    // Resumable: run it again after an interruption and finished files are kept.
    let done = unit
        .download_recording(&rec.uuid, &dir, |p| {
            if p.file_bytes == p.file_size.unwrap_or(u64::MAX) {
                println!("  {} ({}/{})", p.file, p.file_index + 1, p.file_count);
            }
        })
        .await?;

    // Offline from here: the folder is the same as on the SD card.
    let local = LocalRecording::open(&done.dir)?;
    let gaze = local.gaze()?;
    let valid = gaze.iter().filter(|g| g.is_valid()).count();
    println!("{}: {} gaze samples, {valid} valid", done.dir.display(), gaze.len());
    Ok(())
}
