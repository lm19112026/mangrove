//! `TARPON_DIRECT_TEXTURES_TRACKED`: a texture over title memory read in
//! place, committed as `XMemVirtualAlloc` commits direct title memory (plain
//! private memory, no write watch) and put on GPU memory
//! (`crate::alias::alias_region`, the remap `crate::direct` makes too).
//! Without the switch it has no tracker, and every refresh reads and
//! compares all of its memory; with it, a refresh that finds nothing
//! changed reads nothing. Either way a title write and a shader's write in
//! place (told at the landing, as `Shadow::copy_back` tells for in-place
//! memory) upload the subresource they reach, and the staged bytes are the
//! memory's.

use super::*;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

const PAGE: usize = crate::watch::PAGE;

#[test]
fn textures_over_in_place_memory_are_tracked_with_the_switch() {
    let Some(host) = in_child("textures_over_in_place_memory_are_tracked_with_the_switch") else {
        return;
    };
    for on in [false, true] {
        one(host, on);
    }
}

/// Direct title memory itself (`crate::direct::back`, as `XMemVirtualAlloc`
/// commits it with `TARPON_DIRECT_MEMORY=1`): tracked with the switch,
/// clean once brought up, a title write uploads the slice it reaches, and
/// what the landing tells of shaders' writes in place reaches the tracker.
/// Skipped where the host has no direct title memory.
#[test]
fn textures_over_direct_title_memory_are_tracked_with_the_switch() {
    if in_child("textures_over_direct_title_memory_are_tracked_with_the_switch").is_none() {
        return;
    }
    crate::direct::TEST_DIRECT.with(|c| c.set(Some(true)));
    if !crate::direct::enabled() {
        eprintln!("skipped: no direct title memory on this host");
        return;
    }
    for on in [false, true] {
        crate::watch::DIRECT_TEXTURES_TRACKED_TEST.with(|c| c.set(Some(on)));
        let len = 2 * PAGE;
        // SAFETY: a fresh allocation of the test's, freed at the end.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base != 0 && base.is_multiple_of(PAGE));
        assert!(crate::direct::back(base, len), "backed by GPU heaps");
        assert!(
            !crate::direct::reserved_over(base, len),
            "committed, not a reservation"
        );
        assert!(
            crate::shadow::in_place_covers(base as u64, (base + len) as u64),
            "registered in place"
        );
        // SAFETY: the allocation's bytes, now in GPU heaps.
        unsafe {
            (base as *mut u8).write_bytes(0x31, PAGE);
            ((base + PAGE) as *mut u8).write_bytes(0x32, PAGE);
        }
        let (object, s) = linear_rgba8_staging(base, 128, 128, 2).expect("staging");
        assert_eq!(s.tracked.is_some(), on, "tracked with the switch only");
        let subs = |u: &Upload| u.2.iter().map(|s| s.0).collect::<Vec<_>>();
        let (_, upload) = s.refresh_now(Staging::detile);
        assert_eq!(subs(&upload.expect("first upload")), [0, 1]);
        let (read, upload) = s.refresh_now(Staging::detile);
        assert!(upload.is_none());
        assert_eq!(
            read,
            if on { 0 } else { len },
            "{on}: bytes read for nothing"
        );
        // SAFETY: inside the allocation.
        unsafe { ((base + PAGE + 4) as *mut u8).write_volatile(0x7a) };
        let (_, upload) = s.refresh_now(Staging::detile);
        let upload = upload.expect("a title write uploads");
        assert_eq!(subs(&upload), [1]);
        assert_eq!(staging_byte(&upload, &s, 1, 4), 0x7a);
        // The landing tells of shaders' writes into slice 0's page: the
        // tracker takes it as changed (untracked, the compare finds the
        // bytes as they were).
        let part = crate::shadow::find_aliased_covering(base as u64, (base + PAGE) as u64)
            .expect("registered in place");
        assert_eq!(part.copy_back(base, PAGE), 0);
        let (_, upload) = s.refresh_now(Staging::detile);
        assert_eq!(
            upload.map(|u| subs(&u)),
            on.then(|| vec![0]),
            "{on}: told by the landing"
        );
        drop(part);
        release_staging(object, s);
        crate::object::release_ref(object);
        crate::direct::released(base, 0);
        // SAFETY: ours; nothing holds it now.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }
    crate::watch::DIRECT_TEXTURES_TRACKED_TEST.with(|c| c.set(None));
    crate::direct::TEST_DIRECT.with(|c| c.set(None));
    crate::direct::reset_for_tests();
}

/// `TARPON_BLANK_PROBE=1`: a video plane (one byte an element) uploaded
/// blank and then written without the tracker being told (here: plain
/// private memory, as in-place memory is) is found at the next refresh by
/// the probe, and not without it. Once it has content the probe stops.
#[test]
fn a_blank_plane_written_unseen_is_found_by_the_probe() {
    let Some(_host) = in_child("a_blank_plane_written_unseen_is_found_by_the_probe") else {
        return;
    };
    crate::direct::TEST_DIRECT.with(|c| c.set(Some(true)));
    if !crate::direct::enabled() {
        eprintln!("skipped: no direct title memory on this host");
        return;
    }
    crate::watch::DIRECT_TEXTURES_TRACKED_TEST.with(|c| c.set(Some(true)));
    for probe in [false, true] {
        crate::blank_probe::TEST_ON.with(|c| c.set(Some(probe)));
        // 512x512, one byte a texel: 256 KiB, a plane.
        let len = 4 * PAGE;
        // SAFETY: a fresh allocation of the test's, freed at the end.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base != 0 && base.is_multiple_of(PAGE));
        assert!(crate::direct::back(base, len), "backed by GPU heaps");
        let (object, s) = linear_staging(base, 512, 512, 1, 61).expect("staging");
        assert!(s.tracked.is_some(), "tracked");
        let (_, upload) = s.refresh_now(Staging::detile);
        assert!(upload.is_some(), "{probe}: the blank first upload");
        let (read, upload) = s.refresh_now(Staging::detile);
        assert!(upload.is_none(), "{probe}: nothing changed");
        assert!(read == 0 || probe, "{probe}: a clean plane is not read");
        // The decoder's first frame lands in memory the tracker is not told of.
        // SAFETY: inside the allocation.
        unsafe {
            ((base + 100) as *mut u8).write_volatile(0x80);
            ((base + len - 1) as *mut u8).write_volatile(0x81);
        }
        let (_, upload) = s.refresh_now(Staging::detile);
        assert_eq!(upload.is_some(), probe, "{probe}: found only by the probe");
        if probe {
            // Content is in: the probe is over, a clean plane is not read.
            let (read, upload) = s.refresh_now(Staging::detile);
            assert!(upload.is_none() && read == 0, "{read}");
        }
        release_staging(object, s);
        crate::object::release_ref(object);
        crate::direct::released(base, 0);
        // SAFETY: ours; nothing holds it now.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }
    crate::blank_probe::TEST_ON.with(|c| c.set(None));
    crate::watch::DIRECT_TEXTURES_TRACKED_TEST.with(|c| c.set(None));
    crate::direct::TEST_DIRECT.with(|c| c.set(None));
    crate::direct::reset_for_tests();
}

/// Runs test `name` of this file in a child process of its own (the
/// in-place registry, direct memory and the guards are global): `None`
/// here, the host in the child (`None` too where there is none).
fn in_child(name: &str) -> Option<&'static crate::host::Host> {
    const CHILD: &str = "TARPON_TEST_DIRECT_TRACKED_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("texture::tests::direct_tracked::{name}"),
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("TARPON_FAULT_TRACKING", "1")
            .output()
            .expect("run the in-place texture test in a child");
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{stdout}{stderr}"
        );
        print!("{stdout}{stderr}");
        return None;
    }
    let host = host();
    if host.is_none() {
        assert!(
            std::env::var_os("TARPON_REQUIRE_GPU_TESTS").is_none(),
            "D3D12 is required for in-place textures"
        );
        eprintln!("skipped: no D3D12 host");
    }
    // Memory the host reads in place and tracks is what D3DMetal does; on
    // the software adapter the tracked refresh read all of it again (CI:
    // "nothing changed, nothing uploaded" failed).
    host.filter(|_| crate::needs_metal("title memory read in place by the host"))
}

/// The fixture with the switch `on` or off.
fn one(host: &crate::host::Host, on: bool) {
    crate::watch::DIRECT_TEXTURES_TRACKED_TEST.with(|c| c.set(Some(on)));
    let len = 2 * PAGE;
    // SAFETY: a fresh allocation of the test's, freed at the end.
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert!(base != 0 && base.is_multiple_of(PAGE));
    // SAFETY: the allocation's bytes: one slice of 0x11, one of 0x22.
    unsafe {
        (base as *mut u8).write_bytes(0x11, PAGE);
        ((base + PAGE) as *mut u8).write_bytes(0x22, PAGE);
    }
    if !crate::alias::alias_region(base, len, true) {
        eprintln!("skipped: this host puts no title memory in place");
        // SAFETY: ours.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        return;
    }
    assert!(crate::shadow::in_place_covers(
        base as u64,
        (base + len) as u64
    ));
    let (object, s) = linear_rgba8_staging(base, 128, 128, 2).expect("staging");
    assert_eq!(s.tracked.is_some(), on, "tracked with the switch only");
    let subs = |u: &Upload| u.2.iter().map(|s| s.0).collect::<Vec<_>>();

    let (read, upload) = s.refresh_now(Staging::detile);
    assert_eq!(read, len, "{on}: read whole the first time");
    let upload = upload.expect("the first refresh uploads");
    assert_eq!(subs(&upload), [0, 1]);
    assert_eq!(staging_byte(&upload, &s, 0, 0), 0x11);
    assert_eq!(staging_byte(&upload, &s, 1, 0), 0x22);

    // Nothing changed: nothing uploaded. Untracked, all of it was read and
    // compared again; tracked, nothing was read.
    let (read, upload) = s.refresh_now(Staging::detile);
    assert!(upload.is_none(), "{on}: nothing changed, nothing uploaded");
    assert_eq!(
        read,
        if on { 0 } else { len },
        "{on}: bytes read for nothing"
    );
    if on {
        assert!(s.tracked.as_ref().unwrap().clean(), "clean once brought up");
    }

    // A title write into slice 1 (with the switch its guard sees it).
    // SAFETY: inside the allocation.
    unsafe { ((base + PAGE + 64) as *mut u8).write_volatile(0x77) };
    let (read, upload) = s.refresh_now(Staging::detile);
    let upload = upload.expect("a title write uploads");
    assert_eq!(subs(&upload), [1], "{on}: only the slice written");
    assert_eq!(staging_byte(&upload, &s, 1, 64), 0x77);
    assert_eq!(staging_byte(&upload, &s, 1, 0), 0x22);
    assert_eq!(
        read,
        if on { PAGE } else { len },
        "{on}: bytes read for a title write"
    );

    // A shader writes slice 0 in place; the landing tells the trackers as
    // it does for in-place memory (`Shadow::copy_back` of an aliased copy).
    let shadow =
        crate::shadow::find_aliased_covering(base as u64, (base + len) as u64).expect("in place");
    let at = shadow.offset(base as u64 + 8);
    crate::alias::tests::gpu_write(&host.device, &shadow.buffer, at, &[0x55]);
    // SAFETY: inside the allocation; the GPU's copy ran.
    let wrote = unsafe { ((base + 8) as *const u8).read_volatile() };
    assert_eq!(wrote, 0x55, "the GPU wrote in place");
    assert_eq!(shadow.copy_back(base, PAGE), 0);
    let (_, upload) = s.refresh_now(Staging::detile);
    let upload = upload.expect("a shader's write in place uploads");
    assert_eq!(subs(&upload), [0], "{on}: only the slice the shader wrote");
    assert_eq!(staging_byte(&upload, &s, 0, 8), 0x55);
    assert_eq!(staging_byte(&upload, &s, 0, 0), 0x11);

    let (read, upload) = s.refresh_now(Staging::detile);
    assert!(upload.is_none());
    assert_eq!(read, if on { 0 } else { len });

    drop(shadow);
    release_staging(object, s);
    crate::object::release_ref(object);
    assert!(crate::alias::unalias_region(base));
    // SAFETY: ours; nothing holds it now.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    crate::watch::DIRECT_TEXTURES_TRACKED_TEST.with(|c| c.set(None));
}
