//! Entry point for the `tui` binary.
//!
//! The body of it lives in `src/tui.rs`; see the note in `src/main.rs`.

#[path = "../tui.rs"]
mod tui;

fn main() -> anyhow::Result<()> {
    tui::run()
}
