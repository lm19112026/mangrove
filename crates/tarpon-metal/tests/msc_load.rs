//! `tarponmsc.dll` is found by the path of the running Wine's own folder,
//! with no placeholder of it in the prefix's system32 and none beside the
//! executable (a prefix shared by several Wines has none, 14 Dec 2026).
#![cfg(windows)]

#[test]
fn the_running_wines_builtin_is_loaded_without_a_placeholder() {
    tarpon_metal::Msc::get().expect(
        "no tarponmsc: run `tools/macos/build-tarponmsc.sh <wine dir>` on this Wine first",
    );
}
