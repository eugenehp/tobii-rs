//! Entry point for the `tobii` command-line client.
//!
//! The body of it lives in `cli.rs`: the binary stays a one-line shim, and
//! the CLI reads as a module of its own.

#[path = "cli.rs"]
mod cli;

fn main() -> anyhow::Result<()> {
    cli::run()
}
