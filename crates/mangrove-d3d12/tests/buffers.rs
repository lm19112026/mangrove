//! Committed buffers start zeroed, as D3D12 has them, though the CPU no
//! longer fills them (`recycle.rs`: Metal's new buffers are zero-filled):
//! buffers of many lengths in every heap type, each written over and
//! released before the next is made, read zero on the CPU and on the GPU.
//! `tests/pool.rs` checks the same with released buffers taken again
//! (`MANGROVE_D3D12_BUFFER_POOL=1`).
//!
//! `bench_buffer_churn` (ignored) makes and releases buffers, upload ones
//! written whole and GPU-only ones untouched, and prints the time a frame.
//!
//! With the Metal route's Wine:
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --test buffers`.
//! Skipped where winemetal is not installed.

#![cfg(windows)]

#[path = "common/buffers.rs"]
mod common;

use common::*;

#[test]
fn committed_buffers_start_zeroed_after_others_were_written_and_released() {
    let Some(k) = Kit::new() else { return };
    k.zeroed_after_reuse(6);
}

#[test]
fn a_buffer_the_gpu_wrote_and_released_does_not_show_through_a_new_one() {
    let Some(k) = Kit::new() else { return };
    k.gpu_sees_zero(6);
}

/// Not a check: per frame, 64 buffers of 64 KiB to 4 MiB made and
/// released, upload buffers written whole by the CPU and GPU-only ones not
/// touched. Prints the CPU time a frame of each.
#[test]
#[ignore = "a benchmark: run with --ignored --nocapture"]
fn bench_buffer_churn() {
    let Some(k) = Kit::new() else { return };
    k.churn();
}
