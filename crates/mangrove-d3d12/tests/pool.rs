//! Released committed buffers taken again (`MANGROVE_D3D12_BUFFER_POOL=1`,
//! `recycle.rs`) start zeroed as new ones do, on the CPU and on the GPU,
//! and are taken again at all. This file's process turns the pool on.
//!
//! With the Metal route's Wine:
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --test pool`.
//! Skipped where winemetal is not installed.

#![cfg(windows)]

#[path = "common/buffers.rs"]
mod common;

use common::*;

#[test]
fn buffers_taken_again_start_zeroed() {
    // SAFETY: set before anything of d3d12 reads it, in this test's own
    // process (its only test).
    unsafe { std::env::set_var("MANGROVE_D3D12_BUFFER_POOL", "1") };
    let Some(k) = Kit::new() else { return };
    let before = mangrove_d3d12::buffers_taken_again();
    k.zeroed_after_reuse(6);
    k.gpu_sees_zero(6);
    let taken = mangrove_d3d12::buffers_taken_again() - before;
    assert!(taken > 100, "released buffers were taken again ({taken})");
}
