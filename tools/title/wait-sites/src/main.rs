//! `wait-sites --log <run log> --exe <the title's file>`: see the library.

use std::path::PathBuf;

use anyhow::Context as _;
use clap::Parser;
use mangrove_wait_sites::{Options, log::Log, pdata::Image, render};

/// Prints, for the longest waits of a MANGROVE_WAIT_SITES log, the title
/// function that holds each site and the functions that call it.
#[derive(Parser)]
struct Args {
    /// The run's log (`wait-site` and `wait-sites` lines).
    #[arg(long)]
    log: PathBuf,
    /// The title's own executable (or DLL, with `--module`): read, never
    /// copied or stored.
    #[arg(long)]
    exe: PathBuf,
    /// The module name the log's sites carry; the file name of `--exe` by
    /// default.
    #[arg(long)]
    module: Option<String>,
    /// How many sites to print.
    #[arg(long, default_value_t = 20)]
    top: usize,
    /// How many calling functions to print per site.
    #[arg(long, default_value_t = 6)]
    callers: usize,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let text =
        std::fs::read(&args.log).with_context(|| format!("reading {}", args.log.display()))?;
    let bytes =
        std::fs::read(&args.exe).with_context(|| format!("reading {}", args.exe.display()))?;
    let module = args
        .module
        .or_else(|| {
            args.exe
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
        })
        .context("no module name")?
        .to_ascii_lowercase();
    let image = Image::parse(&bytes)?;
    let log = Log::parse(&String::from_utf8_lossy(&text));
    print!(
        "{}",
        render(
            &log,
            &image,
            &Options {
                module,
                top: args.top,
                callers: args.callers
            }
        )
    );
    Ok(())
}
