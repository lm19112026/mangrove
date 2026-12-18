//! `tarponmsc.dll` is found by the path of the running Wine's own folder,
//! with no placeholder of it in the prefix's system32 and none beside the
//! executable (a prefix shared by several Wines has none, 14 Dec 2026).
#![cfg(windows)]

/// Whether this process runs under Wine (its ntdll exports `wine_get_version`).
fn under_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: ntdll is always loaded; both names end with a NUL.
    unsafe {
        GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_version".as_ptr().cast(),
        )
    }
    .is_some()
}

#[test]
fn the_running_wines_builtin_is_loaded_without_a_placeholder() {
    // `tarponmsc` is a Wine builtin with a unix library: a real Windows has none to load.
    if !under_wine() {
        eprintln!("SKIPPED: not running under Wine, there is no tarponmsc to load");
        assert!(
            !std::env::var("TARPON_TEST_NO_SKIP").is_ok_and(|v| v == "1"),
            "skipped (not under Wine) with TARPON_TEST_NO_SKIP=1"
        );
        return;
    }
    tarpon_metal::Msc::get().expect(
        "no tarponmsc: run `tools/macos/build-tarponmsc.sh <wine dir>` on this Wine first",
    );
}
