//! A native test window for the HUD (macOS only; see `mac.rs`). Off macOS the
//! example is an empty program, so Windows and Linux builds of the workspace
//! link it like any other binary.
// A throwaway test window: every call is an Objective-C message on live objects.
#![allow(
    clippy::undocumented_unsafe_blocks,
    clippy::deref_addrof,
    static_mut_refs
)]

#[cfg(target_os = "macos")]
include!("mac.rs");

#[cfg(not(target_os = "macos"))]
fn main() {}
