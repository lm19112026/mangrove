use crate::alias::{PhysicalHeap, Tile};
use crate::backend::{BufferState, HostCommands, HostGpu, HostMemory};
use crate::watch::PAGE;
use std::sync::Mutex;

/// What the test's "runtime" maps: page address and its tile.
static SHOWN: Mutex<Vec<(usize, Tile)>> = Mutex::new(Vec::new());

fn lookup(at: usize, len: usize, out: &mut Vec<Option<Tile>>) -> bool {
    let shown = SHOWN.lock().unwrap();
    out.clear();
    out.extend((at / PAGE..(at + len).div_ceil(PAGE)).map(|page| {
        shown
            .iter()
            .find(|(a, _)| *a == page * PAGE)
            .map(|(_, t)| t.clone())
    }));
    true
}

/// Title memory of four pages showing heap tiles 2, 0, 3, 1 in turn.
#[test]
fn a_buffer_on_gpu_physical_pages_is_read_and_written_in_place() {
    let Some(host) = super::host() else {
        return; // no host GPU here
    };
    let _mode = super::flight::ModeGuard::new(false, false);
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(Some(true)));
    if !crate::alias::physical_tiles() {
        crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
        return; // not Rosetta and D3DMetal
    }
    crate::tiled::on_physical_tiles(lookup);
    let heap = PhysicalHeap::new(&host.device, 4 * PAGE).expect("a CPU-visible heap");
    // SAFETY: a fresh reservation of four pages, never freed (its
    // addresses stay the test's).
    let at = unsafe {
        windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            4 * PAGE,
            windows_sys::Win32::System::Memory::MEM_RESERVE
                | windows_sys::Win32::System::Memory::MEM_COMMIT,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    let order = [2usize, 0, 3, 1];
    for (k, &tile) in order.iter().enumerate() {
        assert!(
            // SAFETY: our reservation's page and the heap's tile.
            unsafe { heap.alias_view(at + k * PAGE, tile * PAGE, PAGE) },
            "remap page {k}"
        );
        SHOWN
            .lock()
            .unwrap()
            .push((at + k * PAGE, heap.tile(tile * PAGE).unwrap()));
    }
    // The title writes each page through its own address.
    for k in 0..4 {
        // SAFETY: mapped read-write.
        unsafe { ((at + k * PAGE) as *mut u32).write_volatile(0x1000 + k as u32) };
    }
    let resource = 0x7e57_0000_usize;
    crate::shadow::register(resource, at as u64, (4 * PAGE) as u64);
    let copy = crate::shadow::find(at as u64, (4 * PAGE) as u64).expect("a copy");
    assert!(copy.is_aliased(), "the copy reads the pages in place");

    // The GPU reads what the title wrote, with no refresh.
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("readback");
    let read = |page: usize| {
        // SAFETY: mapped readback memory, no copy into it in flight.
        unsafe { out_ptr.cast::<u32>().write_volatile(0xDEAD_DEAD) };
        let list = host.new_list().unwrap();
        list.copy_buffer(
            &out,
            0,
            &copy.buffer,
            copy.offset((at + page * PAGE) as u64),
            4,
        );
        list.keep(&out);
        HostCommands::close(&list);
        host.execute(&[&list]);
        // SAFETY: the copy has run.
        unsafe { out_ptr.cast::<u32>().read_volatile() }
    };
    for k in 0..4 {
        assert_eq!(read(k), 0x1000 + k as u32, "page {k} as the GPU reads it");
    }
    // What the GPU writes the title reads at once.
    let (src, src_ptr) = host.upload_buffer(64).expect("upload");
    // SAFETY: mapped upload memory.
    unsafe { src_ptr.cast::<u32>().write_volatile(0xBEEF) };
    let list = host.new_list().unwrap();
    list.copy_buffer(
        &copy.buffer,
        copy.offset((at + 2 * PAGE + 8) as u64),
        &src,
        0,
        4,
    );
    list.keep(&src);
    HostCommands::close(&list);
    host.execute(&[&list]);
    assert_eq!(
        // SAFETY: mapped read-write.
        unsafe { ((at + 2 * PAGE + 8) as *const u32).read_volatile() },
        0xBEEF
    );

    // The title maps tile 3 at its second page as well: the copy follows.
    // SAFETY: as above.
    assert!(unsafe { heap.alias_view(at + PAGE, 3 * PAGE, PAGE) });
    crate::tiled::physical_retiled(at + PAGE, PAGE, &[heap.tile(3 * PAGE)]);
    assert_eq!(read(1), 0x1002, "the second page shows tile 3 now");
    // Unmapped, it reads zeros (D3DMetal ignores null tile mappings: a
    // tile of zeros stands in), and the other pages are as they were.
    crate::tiled::physical_retiled(at + PAGE, PAGE, &[None]);
    assert_eq!(read(1), 0, "an unmapped page reads zeros");
    assert_eq!([read(0), read(3)], [0x1000, 0x1003]);

    crate::shadow::unregister(resource, at as u64);
    // Only this test's pages: the tests run side by side.
    SHOWN
        .lock()
        .unwrap()
        .retain(|(a, _)| *a < at || *a >= at + 4 * PAGE);
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
}

/// `MANGROVE_PHYSICAL_RUNS=1`: title memory of three pages showing heap
/// tiles 1, 2, 3 in order reads the heap's own buffer from tile 1; once
/// the title maps tile 0 at its second page, that copy is taken out and
/// the next one, over tiles, shows the new page.
#[test]
fn a_buffer_on_one_run_of_a_heap_reads_its_buffer() {
    let Some(host) = super::host() else {
        return; // no host GPU here
    };
    let _mode = super::flight::ModeGuard::new(false, false);
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(Some(true)));
    if !crate::alias::physical_tiles() {
        crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
        return; // not Rosetta and D3DMetal
    }
    crate::tiled::TEST_PHYSICAL_RUNS.with(|c| c.set(Some(true)));
    crate::tiled::on_physical_tiles(lookup);
    let heap = PhysicalHeap::new(&host.device, 4 * PAGE).expect("a CPU-visible heap");
    // SAFETY: a fresh reservation of three pages, never freed (its
    // addresses stay the test's).
    let at = unsafe {
        windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            3 * PAGE,
            windows_sys::Win32::System::Memory::MEM_RESERVE
                | windows_sys::Win32::System::Memory::MEM_COMMIT,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    for k in 0..3 {
        // SAFETY: our reservation's page and the heap's tile.
        let mapped = unsafe { heap.alias_view(at + k * PAGE, (k + 1) * PAGE, PAGE) };
        assert!(mapped, "remap page {k}");
        SHOWN
            .lock()
            .unwrap()
            .push((at + k * PAGE, heap.tile((k + 1) * PAGE).unwrap()));
    }
    for k in 0..3 {
        // SAFETY: mapped read-write.
        unsafe { ((at + k * PAGE) as *mut u32).write_volatile(0x2000 + k as u32) };
    }
    let resource = 0x7e57_1000_usize;
    crate::shadow::register(resource, at as u64, (3 * PAGE) as u64);
    let copy = crate::shadow::find(at as u64, (3 * PAGE) as u64).expect("a copy");
    assert!(copy.is_aliased(), "the copy reads the pages in place");
    assert_eq!(
        copy.offset(at as u64),
        PAGE as u64,
        "on the heap's own buffer, from tile 1"
    );

    let (out, out_ptr) = host.mapped_buffer(64, true).expect("readback");
    let read = |copy: &crate::shadow::Shadow, page: usize| {
        // SAFETY: mapped readback memory, no copy into it in flight.
        unsafe { out_ptr.cast::<u32>().write_volatile(0xDEAD_DEAD) };
        let list = host.new_list().unwrap();
        list.copy_buffer(
            &out,
            0,
            &copy.buffer,
            copy.offset((at + page * PAGE) as u64),
            4,
        );
        list.keep(&out);
        HostCommands::close(&list);
        host.execute(&[&list]);
        // SAFETY: the copy has run.
        unsafe { out_ptr.cast::<u32>().read_volatile() }
    };
    for k in 0..3 {
        assert_eq!(
            read(&copy, k),
            0x2000 + k as u32,
            "page {k} as the GPU reads it"
        );
    }
    // What the GPU writes the title reads at once.
    let (src, src_ptr) = host.upload_buffer(64).expect("upload");
    // SAFETY: mapped upload memory.
    unsafe { src_ptr.cast::<u32>().write_volatile(0xFEED) };
    let list = host.new_list().unwrap();
    list.copy_buffer(
        &copy.buffer,
        copy.offset((at + 2 * PAGE + 8) as u64),
        &src,
        0,
        4,
    );
    list.keep(&src);
    HostCommands::close(&list);
    host.execute(&[&list]);
    // SAFETY: mapped read-write.
    let seen = unsafe { ((at + 2 * PAGE + 8) as *const u32).read_volatile() };
    assert_eq!(seen, 0xFEED);

    // The title maps tile 0 at its second page: the copy on the run goes.
    // SAFETY: tile 0 holds what the title wrote nowhere yet: zeros.
    assert!(unsafe { heap.alias_view(at + PAGE, 0, PAGE) });
    {
        let mut shown = SHOWN.lock().unwrap();
        shown.retain(|(a, _)| *a != at + PAGE);
        shown.push((at + PAGE, heap.tile(0).unwrap()));
    }
    // SAFETY: mapped read-write.
    unsafe { ((at + PAGE) as *mut u32).write_volatile(0x2100) };
    crate::tiled::physical_retiled(at + PAGE, PAGE, &[heap.tile(0)]);
    let again = crate::shadow::find(at as u64, (3 * PAGE) as u64).expect("a copy again");
    assert!(
        !std::sync::Arc::ptr_eq(&copy, &again),
        "the copy on the run was taken out"
    );
    assert!(
        again.is_aliased(),
        "the new copy reads the pages in place too"
    );
    assert_eq!(
        again.offset(at as u64),
        0,
        "over tiles, not one run any more"
    );
    assert_eq!(
        [read(&again, 0), read(&again, 1), read(&again, 2)],
        [0x2000, 0x2100, 0x2002]
    );

    crate::shadow::unregister(resource, at as u64);
    SHOWN
        .lock()
        .unwrap()
        .retain(|(a, _)| *a < at || *a >= at + 3 * PAGE);
    crate::tiled::TEST_PHYSICAL_RUNS.with(|c| c.set(None));
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
}
/// A buffer with a page that is not GPU memory is copied as before.
#[test]
fn a_buffer_off_gpu_pages_is_copied() {
    if super::host().is_none() {
        return;
    }
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(Some(true)));
    crate::tiled::on_physical_tiles(lookup);
    let p = crate::watch::tests::pool(2);
    crate::shadow::register(p, p as u64, (2 * PAGE) as u64);
    let copy = crate::shadow::find(p as u64, (2 * PAGE) as u64).expect("a copy");
    assert!(!copy.is_aliased());
    crate::shadow::unregister(p, p as u64);
    drop(copy);
    crate::watch::tests::free(p);
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
}

/// Multi-run physical views (`[2, 0, 3, 1]`): wrapped zero-copy even on hosts
/// without `CreateReservedResource` (e.g. `mangrove-d3d12`), two virtual views
/// of the same runs share one canonical GPU buffer, and `physical_retiled`
/// replaces only the remapped view.
#[test]
fn multi_run_physical_views_share_canonical_buffer_and_retile_in_place() {
    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::flight::ModeGuard::new(false, false);
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(Some(true)));
    if !crate::alias::physical_tiles() {
        crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
        return;
    }
    crate::tiled::TEST_PHYSICAL_RUNS.with(|c| c.set(Some(true)));
    crate::tiled::on_physical_tiles(lookup);
    let heap = PhysicalHeap::new(&host.device, 4 * PAGE).expect("a CPU-visible heap");
    let alloc = || {
        // SAFETY: fresh 4-page reservation for this test.
        let p = unsafe {
            windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                windows_sys::Win32::System::Memory::MEM_RESERVE
                    | windows_sys::Win32::System::Memory::MEM_COMMIT,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        p
    };
    let (at1, at2) = (alloc(), alloc());
    let order = [2usize, 0, 3, 1];
    for at in [at1, at2] {
        for (k, &tile) in order.iter().enumerate() {
            // SAFETY: our reservation's page and the heap's tile.
            let mapped = unsafe { heap.alias_view(at + k * PAGE, tile * PAGE, PAGE) };
            assert!(mapped, "remap page {k}");
            SHOWN
                .lock()
                .unwrap()
                .push((at + k * PAGE, heap.tile(tile * PAGE).unwrap()));
        }
    }
    for k in 0..4 {
        // SAFETY: mapped read-write.
        unsafe { ((at1 + k * PAGE) as *mut u32).write_volatile(0x3000 + k as u32) };
    }
    let (res1, res2) = (0x7e57_2000_usize, 0x7e57_3000_usize);
    crate::shadow::register(res1, at1 as u64, (4 * PAGE) as u64);
    crate::shadow::register(res2, at2 as u64, (4 * PAGE) as u64);
    let copy1 = crate::shadow::find(at1 as u64, (4 * PAGE) as u64).expect("copy1");
    let copy2 = crate::shadow::find(at2 as u64, (4 * PAGE) as u64).expect("copy2");
    assert!(
        copy1.is_aliased(),
        "copy1 reads multi-run physical pages in place"
    );
    assert!(
        copy2.is_aliased(),
        "copy2 reads multi-run physical pages in place"
    );

    let (out, out_ptr) = host.mapped_buffer(64, true).expect("readback");
    let read = |copy: &crate::shadow::Shadow, base: usize, page: usize| {
        // SAFETY: mapped readback memory, no copy into it in flight.
        unsafe { out_ptr.cast::<u32>().write_volatile(0xDEAD_DEAD) };
        let list = host.new_list().unwrap();
        list.copy_buffer(
            &out,
            0,
            &copy.buffer,
            copy.offset((base + page * PAGE) as u64),
            4,
        );
        list.keep(&out);
        HostCommands::close(&list);
        host.execute(&[&list]);
        // SAFETY: the copy has run.
        unsafe { out_ptr.cast::<u32>().read_volatile() }
    };
    for k in 0..4 {
        assert_eq!(read(&copy1, at1, k), 0x3000 + k as u32, "copy1 page {k}");
        assert_eq!(read(&copy2, at2, k), 0x3000 + k as u32, "copy2 page {k}");
    }

    // GPU write through copy1 is immediately visible to the CPU at both views.
    let (src, src_ptr) = host.upload_buffer(64).expect("upload");
    // SAFETY: mapped upload memory.
    unsafe { src_ptr.cast::<u32>().write_volatile(0xCAFE_BABE) };
    let list = host.new_list().unwrap();
    list.copy_buffer(
        &copy1.buffer,
        copy1.offset((at1 + 2 * PAGE + 12) as u64),
        &src,
        0,
        4,
    );
    list.keep(&src);
    HostCommands::close(&list);
    host.execute(&[&list]);
    // SAFETY: mapped read-write.
    let seen1 = unsafe { ((at1 + 2 * PAGE + 12) as *const u32).read_volatile() };
    assert_eq!(seen1, 0xCAFE_BABE);
    // SAFETY: mapped read-write.
    let seen2 = unsafe { ((at2 + 2 * PAGE + 12) as *const u32).read_volatile() };
    assert_eq!(seen2, 0xCAFE_BABE);

    // Retiling page 1 of `at1` to tile 3 updates `at1` without breaking `at2`.
    // SAFETY: our reservation's page and the heap's tile.
    let remapped = unsafe { heap.alias_view(at1 + PAGE, 3 * PAGE, PAGE) };
    assert!(remapped);
    {
        let mut shown = SHOWN.lock().unwrap();
        shown.retain(|(a, _)| *a != at1 + PAGE);
        shown.push((at1 + PAGE, heap.tile(3 * PAGE).unwrap()));
    }
    crate::tiled::physical_retiled(at1 + PAGE, PAGE, &[heap.tile(3 * PAGE)]);
    let copy1_new = crate::shadow::find(at1 as u64, (4 * PAGE) as u64).expect("copy1 after retile");
    assert!(copy1_new.is_aliased());
    assert_eq!(
        read(&copy1_new, at1, 1),
        0x3002,
        "at1 page 1 now shows tile 3"
    );
    assert_eq!(
        read(&copy2, at2, 1),
        0x3001,
        "at2 page 1 still shows tile 0"
    );

    crate::shadow::unregister(res1, at1 as u64);
    crate::shadow::unregister(res2, at2 as u64);
    SHOWN
        .lock()
        .unwrap()
        .retain(|(a, _)| (*a < at1 || *a >= at1 + 4 * PAGE) && (*a < at2 || *a >= at2 + 4 * PAGE));
    crate::tiled::TEST_PHYSICAL_RUNS.with(|c| c.set(None));
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
}

/// Loose windows (outside any registered buffer) over physical GPU heap pages
/// are wrapped in place too, shrinking to the contiguous mapped physical pages
/// when a 256 KiB loose window is only partially backed by physical tiles.
#[test]
fn loose_window_on_partial_physical_pages_is_wrapped_in_place() {
    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::flight::ModeGuard::new(false, false);
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(Some(true)));
    if !crate::alias::physical_tiles() {
        crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
        return;
    }
    crate::tiled::TEST_PHYSICAL_RUNS.with(|c| c.set(Some(true)));
    crate::tiled::on_physical_tiles(lookup);
    let heap = PhysicalHeap::new(&host.device, 4 * PAGE).expect("a CPU-visible heap");
    // Reserve 8 pages so we can find a 256 KiB-aligned 4-page window inside it.
    // SAFETY: standalone 8-page allocation for this test.
    let raw = unsafe {
        windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            8 * PAGE,
            windows_sys::Win32::System::Memory::MEM_RESERVE
                | windows_sys::Win32::System::Memory::MEM_COMMIT,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(raw, 0);
    // An earlier test's copies over this reused address are not ours.
    crate::shadow::drop_copies_over_for_test(raw, raw + 8 * PAGE);
    let window = raw.next_multiple_of(4 * PAGE);
    // Map only pages 0..3 as physical tiles `[2, 0, 3]` (page 3 stays non-physical).
    for (k, tile) in [2usize, 0, 3].into_iter().enumerate() {
        // SAFETY: our reservation's page and the heap's tile.
        let mapped = unsafe { heap.alias_view(window + k * PAGE, tile * PAGE, PAGE) };
        assert!(mapped, "remap page {k}");
        SHOWN
            .lock()
            .unwrap()
            .push((window + k * PAGE, heap.tile(tile * PAGE).unwrap()));
        // SAFETY: mapped read-write.
        unsafe { ((window + k * PAGE) as *mut u32).write_volatile(0x4000 + k as u32) };
    }
    // Look up an unregistered (loose) range inside pages 0..3.
    let copy = crate::shadow::find((window + 16) as u64, (2 * PAGE) as u64).expect("loose copy");
    assert!(
        copy.is_aliased(),
        "loose window over 3 physical pages should be zero-copy"
    );
    assert_eq!(copy.range(), (window as u64, (3 * PAGE) as u64));

    let (out, out_ptr) = host.mapped_buffer(64, true).expect("readback");
    let read_page = |view: &crate::shadow::Shadow, page: usize| {
        // SAFETY: the previous copy has completed.
        unsafe { out_ptr.cast::<u32>().write_volatile(0xDEAD_DEAD) };
        let list = host.new_list().unwrap();
        list.copy_buffer(
            &out,
            0,
            &view.buffer,
            view.offset((window + page * PAGE) as u64),
            4,
        );
        list.keep(&out);
        HostCommands::close(&list);
        host.execute(&[&list]);
        // SAFETY: the GPU copy has completed.
        unsafe { out_ptr.cast::<u32>().read_volatile() }
    };
    assert_eq!(read_page(&copy, 1), 0x4001);
    assert_eq!(read_page(&copy, 2), 0x4002);

    // A reserved buffer can remap in place; a direct view is replaced.
    // SAFETY: our reservation's page and the heap's tile.
    let remapped = unsafe { heap.alias_view(window + PAGE, PAGE, PAGE) };
    assert!(remapped);
    // SAFETY: mapped read-write.
    unsafe { ((window + PAGE) as *mut u32).write_volatile(0x4100) };
    {
        let mut shown = SHOWN.lock().unwrap();
        shown.retain(|(a, _)| *a != window + PAGE);
        shown.push((window + PAGE, heap.tile(PAGE).unwrap()));
    }
    crate::tiled::physical_retiled(window + PAGE, PAGE, &[heap.tile(PAGE)]);
    let again = crate::shadow::find((window + 16) as u64, (2 * PAGE) as u64).expect("loose again");
    assert!(again.is_aliased());
    assert_eq!(again.range(), copy.range());
    assert_eq!(read_page(&again, 1), 0x4100);
    assert_eq!(read_page(&again, 2), 0x4002);

    crate::shadow::drop_copy(&again);
    SHOWN
        .lock()
        .unwrap()
        .retain(|(a, _)| *a < window || *a >= window + 4 * PAGE);
    crate::tiled::TEST_PHYSICAL_RUNS.with(|c| c.set(None));
    crate::alias::TEST_PHYSICAL_TILES.with(|c| c.set(None));
}

fn copy_and_barrier_roundtrip<H>(host: &H)
where
    H: HostGpu + HostMemory,
    H::Error: std::fmt::Debug,
    H::List: HostCommands<Buffer = H::Buffer>,
{
    const WORDS: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    let (upload, upload_ptr) = host.upload_buffer(64).expect("upload buffer");
    let mid = host.default_buffer(64).expect("mid default buffer");
    let dst = host.default_buffer(64).expect("dst default buffer");
    let (readback, readback_ptr) = host.readback_buffer(64).expect("readback buffer");

    // SAFETY: `upload_ptr` and `readback_ptr` are mapped 64-byte buffers
    // owned by this test with no submission referencing them yet.
    unsafe {
        std::ptr::copy_nonoverlapping(WORDS.as_ptr(), upload_ptr.cast::<u32>(), WORDS.len());
        std::ptr::write_bytes(readback_ptr, 0, 16);
    }

    let list = host.new_list().expect("new list");
    list.copy_buffer(&mid, 16, &upload, 0, 16);
    list.buffer_barrier(&mid, BufferState::CopyDest, BufferState::CopySource);
    list.uav_barrier();
    list.copy_whole_buffer(&dst, &mid);
    list.buffer_barrier(&dst, BufferState::CopyDest, BufferState::CopySource);
    list.copy_buffer(&readback, 0, &dst, 16, 16);
    list.close();
    host.execute(&[&list]);

    let got = unsafe {
        // SAFETY: `host.execute` waited for the submission to finish.
        std::slice::from_raw_parts(readback_ptr.cast::<u32>(), WORDS.len())
    };
    assert_eq!(got, &WORDS);
}

#[test]
fn host_memory_title_buffer_zero_copy_roundtrip() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);
    let page = crate::watch::PAGE;
    // SAFETY: standalone `PAGE`-byte allocation freed after `tb` drops.
    let ptr = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            page,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    }
    .cast::<u8>();
    assert!(!ptr.is_null());

    // SAFETY: `ptr` is valid RW memory of `page` bytes.
    unsafe { ptr.cast::<u32>().write_volatile(0x1357_2468) };

    let Some(tb) = (unsafe {
        // SAFETY: `[ptr, ptr + page)` is committed, page-aligned, owned, and outlives `tb`.
        host.title_buffer(ptr as usize, page, true)
    }) else {
        // SAFETY: `ptr` was allocated with `VirtualAlloc`.
        unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) };
        return;
    };

    assert_eq!(
        tb.gpu,
        // SAFETY: `tb.buffer` is live.
        unsafe { tb.buffer.GetGPUVirtualAddress() } + tb.offset
    );

    let (readback, readback_ptr) = host.readback_buffer(64).expect("readback buffer");
    let (upload, upload_ptr) = host.upload_buffer(64).expect("upload buffer");

    // 1. Existing contents survived creation (`preserve_contents = true`).
    let list = host.new_list().expect("list 1");
    list.copy_buffer(&readback, 0, &tb.buffer, tb.offset, 4);
    HostCommands::close(&list);
    host.execute(&[&list]);
    assert_eq!(
        // SAFETY: `host.execute` waited for completion.
        unsafe { readback_ptr.cast::<u32>().read_volatile() },
        0x1357_2468
    );

    // 2. CPU write is visible to the GPU without a refresh copy.
    // SAFETY: `ptr` is mapped title memory.
    unsafe { ptr.cast::<u32>().write_volatile(0xCAFE_BABE) };
    let list = host.new_list().expect("list 2");
    list.copy_buffer(&readback, 0, &tb.buffer, tb.offset, 4);
    HostCommands::close(&list);
    host.execute(&[&list]);
    assert_eq!(
        // SAFETY: `host.execute` waited for completion.
        unsafe { readback_ptr.cast::<u32>().read_volatile() },
        0xCAFE_BABE
    );

    // 3. GPU write is visible to the CPU without a copy-back.
    // SAFETY: `upload_ptr` is mapped upload memory.
    unsafe { upload_ptr.cast::<u32>().write_volatile(0xBEEF_F00D) };
    let list = host.new_list().expect("list 3");
    list.copy_buffer(&tb.buffer, tb.offset + 16, &upload, 0, 4);
    HostCommands::close(&list);
    host.execute(&[&list]);
    assert_eq!(
        // SAFETY: `host.execute` waited for completion.
        unsafe { ptr.add(16).cast::<u32>().read_volatile() },
        0xBEEF_F00D
    );

    drop(tb);
    // SAFETY: `tb` is dropped before freeing the backing allocation.
    unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) };
}

#[test]
fn host_commands_copy_and_barrier_roundtrip() {
    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);
    copy_and_barrier_roundtrip(host);
}

#[test]
fn host_pipelines_create_root_and_compute_roundtrip() {
    use crate::backend::{HostCommands, HostGpu, HostMemory, HostPipelines};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);

    const SRC: &[u8] = b"RWByteAddressBuffer out_buf : register(u0);
[numthreads(1, 1, 1)]
void main() { out_buf.Store(0, 0xCAFEBABEu); }";

    let mut code: Option<ID3DBlob> = None;
    // SAFETY: valid static HLSL source string.
    unsafe {
        D3DCompile(
            SRC.as_ptr().cast(),
            SRC.len(),
            None,
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )
    }
    .expect("D3DCompile cs_5_1");
    let code = code.unwrap();
    // SAFETY: compiled blob owns its bytecode slice.
    let cs_bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };

    let param = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: &param,
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut rs_blob: Option<ID3DBlob> = None;
    // SAFETY: valid versioned root signature description.
    unsafe { D3D12SerializeVersionedRootSignature(&rs_desc, &mut rs_blob, None) }
        .expect("serialize root signature");
    let rs_blob = rs_blob.unwrap();
    // SAFETY: serialized blob owns its bytes.
    let rs_bytes = unsafe {
        std::slice::from_raw_parts(
            rs_blob.GetBufferPointer().cast::<u8>(),
            rs_blob.GetBufferSize(),
        )
    };

    let root = host
        .create_root_signature(rs_bytes)
        .expect("create_root_signature");
    let pso = host
        .create_compute_pipeline(&root, cs_bytes)
        .expect("create_compute_pipeline");

    let (out, out_ptr) = host.shared_buffer(64).expect("shared buffer");
    // SAFETY: mapped 64-byte shared buffer owned by this test.
    unsafe { out_ptr.cast::<u32>().write_volatile(0) };
    // SAFETY: live shared buffer.
    let gpu = unsafe { out.GetGPUVirtualAddress() };

    let list = host.new_list().expect("new list");
    // SAFETY: open list, live root signature, pipeline, and UAV buffer.
    unsafe {
        list.list.SetComputeRootSignature(&root);
        list.list.SetComputeRootUnorderedAccessView(0, gpu);
        list.list.SetPipelineState(&pso);
        list.list.Dispatch(1, 1, 1);
    }
    HostCommands::close(&list);
    host.execute(&[&list]);

    assert_eq!(
        // SAFETY: `host.execute` waited for completion.
        unsafe { out_ptr.cast::<u32>().read_volatile() },
        0xCAFE_BABE
    );
}

#[test]
fn host_compute_dispatch_roundtrip() {
    use crate::backend::{BufferState, HostCommands, HostCompute, HostGpu, HostMemory};
    use crate::compute::{Param, pipeline};
    use windows::core::s;

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);

    let Ok((root, pso)) = pipeline(
        r#"
cbuffer C : register(b0) { uint addend; uint unused0; uint unused1; uint unused2; };
RWByteAddressBuffer dst : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
dst.Store(id.x * 4, addend + id.x);
}
"#,
        s!("host_compute_roundtrip"),
        0,
        &[
            Param::Constants {
                register: 0,
                count: 4,
            },
            Param::Uav { register: 0 },
        ],
    ) else {
        return;
    };
    let (out, _) = host.shared_buffer(64).expect("shared buffer");
    let (readback, readback_ptr) = host.readback_buffer(64).expect("readback buffer");
    // SAFETY: `readback_ptr` is a mapped 64-byte readback buffer.
    unsafe { std::ptr::write_bytes(readback_ptr, 0, 16) };
    // SAFETY: `out` is a live UAV-capable buffer in `COMMON`.
    let out_gpu = unsafe { out.GetGPUVirtualAddress() };

    let list = host.new_list().expect("new list");
    list.buffer_barrier(&out, BufferState::Common, BufferState::UnorderedAccess);
    list.set_compute_root_signature(&root);
    list.set_pipeline_state(&pso);
    list.set_compute_constants(0, &[100, 0, 0, 0], 0);
    list.set_compute_constant(0, 200, 0);
    list.set_compute_uav(1, out_gpu);
    list.dispatch(1, 1, 1);
    list.buffer_barrier(&out, BufferState::UnorderedAccess, BufferState::CopySource);
    list.copy_buffer(&readback, 0, &out, 0, 16);
    HostCommands::close(&list);
    host.execute(&[&list]);

    let got = unsafe {
        // SAFETY: `host.execute` waited for completion.
        std::slice::from_raw_parts(readback_ptr.cast::<u32>(), 4)
    };
    assert_eq!(got, &[200, 201, 202, 203]);
}

#[test]
fn host_textures_copy_and_barrier_roundtrip() {
    use crate::backend::{
        HostCommands, HostGpu, HostMemory, HostTextures, TextureBox, TextureCopyLocation,
        TextureFootprint, TextureState,
    };
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);

    const W: u32 = 4;
    const H: u32 = 4;
    const ROW_PITCH: u32 = 256;
    const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(W),
        Height: H,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let default_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut tex_a: Option<ID3D12Resource> = None;
    let mut tex_b: Option<ID3D12Resource> = None;
    // SAFETY: plain 4x4 RGBA8 default textures.
    unsafe {
        host.device
            .CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut tex_a,
            )
            .unwrap();
        host.device
            .CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex_b,
            )
            .unwrap();
    }
    let (tex_a, tex_b) = (tex_a.unwrap(), tex_b.unwrap());

    let bytes = u64::from(ROW_PITCH) * u64::from(H);
    let (upload, upload_ptr) = host.upload_buffer(bytes).expect("upload buffer");
    let (readback, readback_ptr) = host.readback_buffer(bytes).expect("readback buffer");
    let footprint = TextureFootprint {
        offset: 0,
        format: FORMAT.0 as u32,
        width: W,
        height: H,
        depth: 1,
        row_pitch: ROW_PITCH,
    };

    // Write distinct pixels into rows 0..H of the upload footprint.
    // SAFETY: `upload_ptr` and `readback_ptr` are mapped `bytes`-byte buffers owned by this test.
    unsafe {
        std::ptr::write_bytes(readback_ptr, 0, bytes as usize);
        for y in 0..H {
            for x in 0..W {
                let pixel = [0x10 + x as u8, 0x20 + y as u8, 0x30, 0xFF];
                std::ptr::copy_nonoverlapping(
                    pixel.as_ptr(),
                    upload_ptr.add((y * ROW_PITCH + x * 4) as usize),
                    4,
                );
            }
        }
    }

    let list = host.new_list().expect("new list");
    let partial = TextureBox {
        left: 0,
        top: 0,
        front: 0,
        right: W,
        bottom: 2,
        back: 1,
    };
    let bottom = TextureBox {
        left: 0,
        top: 2,
        front: 0,
        right: W,
        bottom: H,
        back: 1,
    };
    list.copy_texture_region(
        &TextureCopyLocation::Subresource {
            resource: &tex_a,
            index: 0,
        },
        0,
        0,
        0,
        &TextureCopyLocation::PlacedFootprint {
            resource: &upload,
            footprint,
        },
        Some(&partial),
    );
    list.copy_texture_region(
        &TextureCopyLocation::Subresource {
            resource: &tex_a,
            index: 0,
        },
        0,
        2,
        0,
        &TextureCopyLocation::PlacedFootprint {
            resource: &upload,
            footprint,
        },
        Some(&bottom),
    );
    list.texture_barriers(&[
        (&tex_a, TextureState::COPY_DEST, TextureState::COPY_SOURCE),
        (&tex_b, TextureState::COMMON, TextureState::COPY_DEST),
    ]);
    list.copy_texture_resource(&tex_b, &tex_a);
    list.texture_barrier(&tex_b, TextureState::COPY_DEST, TextureState::COPY_SOURCE);
    list.copy_texture_region(
        &TextureCopyLocation::PlacedFootprint {
            resource: &readback,
            footprint,
        },
        0,
        0,
        0,
        &TextureCopyLocation::Subresource {
            resource: &tex_b,
            index: 0,
        },
        None,
    );
    HostCommands::close(&list);
    host.execute(&[&list]);

    for y in 0..H {
        for x in 0..W {
            // SAFETY: `host.execute` waited for completion; offset is within `bytes`.
            let got = unsafe {
                std::slice::from_raw_parts(readback_ptr.add((y * ROW_PITCH + x * 4) as usize), 4)
            };
            assert_eq!(
                got,
                &[0x10 + x as u8, 0x20 + y as u8, 0x30, 0xFF],
                "pixel ({x}, {y})"
            );
        }
    }
}

#[test]
fn host_volume_uint_clear_preserves_channel_bits() {
    use crate::backend::{
        HostExecution, HostTextures, TextureCopyLocation, TextureFootprint, TextureState,
    };
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let require_gpu = std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_some();
    let Some(host) = super::host() else {
        assert!(!require_gpu, "volume UINT clear requires a host GPU");
        return;
    };
    if let Ok(expected) = std::env::var("MANGROVE_EXPECT_D3D12_BACKEND") {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        use windows::core::{s, w};

        // SAFETY: the live host has loaded d3d12.dll. Only query the export.
        let is_metal = unsafe {
            let module = GetModuleHandleW(w!("d3d12.dll")).expect("loaded d3d12.dll");
            GetProcAddress(module, s!("MangrovePipelineArchiveWrite")).is_some()
        };
        let actual = if is_metal { "metal" } else { "system" };
        assert_eq!(actual, expected, "volume clear D3D12 backend");
        eprintln!("volume clear backend={actual}");
    }
    let _mode = super::ModeGuard::new(false, false);

    const WIDTH: u32 = 32;
    const HEIGHT: u32 = 16;
    const DEPTH: u16 = 64;
    const ROW_PITCH: u32 = 256;
    let bytes = u64::from(ROW_PITCH) * u64::from(HEIGHT) * u64::from(DEPTH);
    let make_heap = |flags| -> ID3D12DescriptorHeap {
        // SAFETY: this is a valid one-slot CBV/SRV/UAV heap description.
        unsafe {
            host.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: flags,
                    NodeMask: 0,
                })
        }
        .expect("one-slot UAV heap")
    };
    let cpu_heap = make_heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
    let gpu_heap = make_heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE);
    let (readback, readback_ptr) = host.readback_buffer(bytes).expect("volume readback buffer");

    for (name, format, channels, expected) in [
        (
            "RGBA8_UNORM",
            DXGI_FORMAT_R8G8B8A8_UNORM,
            [0x12, 0x34, 0x56, 0x78],
            0x7856_3412u32,
        ),
        (
            "R11G11B10_FLOAT",
            DXGI_FORMAT_R11G11B10_FLOAT,
            [0x380, 0x3c0, 0x1c0, 0],
            0x701e_0380,
        ),
    ] {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: the live device receives the matching writable format feature structure.
        let supported = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                std::mem::size_of_val(&support) as u32,
            )
        }
        .is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0;
        if !supported {
            assert!(
                !require_gpu,
                "{name} typed UAVs are required for volume clear"
            );
            continue;
        }

        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Width: u64::from(WIDTH),
            Height: HEIGHT,
            DepthOrArraySize: DEPTH,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: 0,
                    FirstWSlice: 0,
                    WSize: u32::from(DEPTH),
                },
            },
        };
        let mut volume: Option<ID3D12Resource> = None;
        // SAFETY: valid single-mip texture description, default heap, and owned out-pointer.
        unsafe {
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut volume,
            )
        }
        .expect("volume UAV resource");
        let volume = volume.expect("volume UAV resource");
        let list = host.new_list().expect("volume clear command list");
        list.set_descriptor_heaps(&[&gpu_heap]);
        // SAFETY: both live heaps hold one valid UAV. The command list is open,
        // its shader-visible heap is bound, and the volume is in UAV state.
        unsafe {
            let cpu = cpu_heap.GetCPUDescriptorHandleForHeapStart();
            host.device
                .CreateUnorderedAccessView(&volume, None, Some(&uav), cpu);
            host.device.CreateUnorderedAccessView(
                &volume,
                None,
                Some(&uav),
                gpu_heap.GetCPUDescriptorHandleForHeapStart(),
            );
            list.list.ClearUnorderedAccessViewUint(
                gpu_heap.GetGPUDescriptorHandleForHeapStart(),
                cpu,
                &volume,
                &channels,
                &[],
            );
        }
        list.texture_barrier(
            &volume,
            TextureState::UNORDERED_ACCESS,
            TextureState::COPY_SOURCE,
        );
        let footprint = TextureFootprint {
            offset: 0,
            format: format.0 as u32,
            width: WIDTH,
            height: HEIGHT,
            depth: u32::from(DEPTH),
            row_pitch: ROW_PITCH,
        };
        list.copy_texture_region(
            &TextureCopyLocation::PlacedFootprint {
                resource: &readback,
                footprint,
            },
            0,
            0,
            0,
            &TextureCopyLocation::Subresource {
                resource: &volume,
                index: 0,
            },
            None,
        );
        HostCommands::close(&list);
        host.execute(&[&list]);
        // SAFETY: the device and mapped readback buffer are alive after GPU completion.
        let data = unsafe {
            host.device
                .GetDeviceRemovedReason()
                .expect("a live volume clear device");
            std::slice::from_raw_parts(readback_ptr, bytes as usize)
        };
        let (rows, _) = data.as_chunks::<{ ROW_PITCH as usize }>();
        for (row_index, row) in rows.iter().enumerate() {
            let (texels, _) = row.as_chunks::<4>();
            for (x, &texel) in texels[..WIDTH as usize].iter().enumerate() {
                assert_eq!(
                    u32::from_le_bytes(texel),
                    expected,
                    "{name} texel ({x}, {}, {})",
                    row_index % HEIGHT as usize,
                    row_index / HEIGHT as usize,
                );
            }
        }
        eprintln!("{name} volume UINT clear matched all packed texels");
    }
}

#[test]
fn host_present_rejects_unpresentable_format_without_window() {
    use crate::backend::HostPresent;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut tex: Option<ID3D12Resource> = None;
    // SAFETY: plain 4x4 R32_UINT texture, never opened in a swap chain.
    unsafe {
        host.device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex,
            )
            .unwrap();
    }
    let tex = tex.unwrap();
    assert_eq!(HostPresent::present(host, &tex, 0, None, 1), None);
}

#[test]
fn host_backend_defaults_to_d3d12() {
    use crate::backend::{BackendKind, HostBackend};

    let Some(host) = super::host() else {
        return;
    };
    assert_eq!(host.kind(), BackendKind::D3D12);
    assert_eq!(host.name(), "d3d12");
}

#[test]
fn host_graphics_state_and_bindings_execute() {
    use crate::backend::{
        HostCommands, HostGpu, HostGraphics, HostMemory, HostRect, IndexBufferView,
        VertexBufferView, Viewport,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT;

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);

    let vb = host.default_buffer(256).expect("vertex buffer");
    let ib = host.default_buffer(64).expect("index buffer");
    // SAFETY: live default buffers.
    let (vb_gpu, ib_gpu) = unsafe { (vb.GetGPUVirtualAddress(), ib.GetGPUVirtualAddress()) };

    let list = host.new_list().expect("new list");
    list.set_primitive_topology(4);
    list.set_viewports(&[Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 64.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }]);
    list.set_scissor_rects(&[HostRect {
        left: 0,
        top: 0,
        right: 64,
        bottom: 64,
    }]);
    list.set_blend_factor(Some([1.0, 0.5, 0.25, 1.0]));
    list.set_stencil_ref(3);
    list.set_depth_bounds(0.0, 1.0);
    list.set_vertex_buffers(
        0,
        &[VertexBufferView {
            gpu_address: vb_gpu,
            size_bytes: 256,
            stride_bytes: 16,
        }],
    );
    list.set_index_buffer(Some(&IndexBufferView {
        gpu_address: ib_gpu,
        size_bytes: 64,
        format: DXGI_FORMAT_R16_UINT.0 as u32,
    }));
    list.set_index_buffer(None);
    HostCommands::close(&list);
    host.execute(&[&list]);
}

#[test]
fn host_render_targets_clear_and_bind_roundtrip() {
    use crate::backend::{ClearRect, HostCommands, HostGpu, HostMemory, HostRenderTargets};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);

    const W: u32 = 4;
    const H: u32 = 4;
    const ROW_PITCH: u32 = 256;
    let default_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let color_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(W),
        Height: H,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let depth_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(W),
        Height: H,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_D32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    let mut color_tex: Option<ID3D12Resource> = None;
    let mut depth_tex: Option<ID3D12Resource> = None;
    // SAFETY: valid 4x4 render-target and depth-stencil textures.
    unsafe {
        host.device
            .CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &color_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut color_tex,
            )
            .unwrap();
        host.device
            .CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &depth_desc,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                None,
                &mut depth_tex,
            )
            .unwrap();
    }
    let (color_tex, depth_tex) = (color_tex.unwrap(), depth_tex.unwrap());
    let rtv = host.rtv(&color_tex, None);
    let dsv = host.dsv(&depth_tex, None);

    let bytes = u64::from(ROW_PITCH) * u64::from(H);
    let (readback, readback_ptr) = host.readback_buffer(bytes).expect("readback buffer");

    let list = host.new_list().expect("new list");
    list.set_render_targets(&[rtv], Some(&dsv));
    list.clear_render_target_view(&rtv, [1.0, 0.0, 0.0, 1.0], &[]);
    list.clear_render_target_view(
        &rtv,
        [0.0, 1.0, 0.0, 1.0],
        &[ClearRect {
            left: 0,
            top: 0,
            right: 2,
            bottom: 2,
        }],
    );
    list.clear_depth_stencil_view(&dsv, D3D12_CLEAR_FLAG_DEPTH.0 as u32, 0.5, 0, &[]);

    // SAFETY: an open list; live textures and readback footprint.
    unsafe {
        list.list.ResourceBarrier(&[super::transition(
            &color_tex,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: W,
                        Height: H,
                        Depth: 1,
                        RowPitch: ROW_PITCH,
                    },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&color_tex),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    HostCommands::close(&list);
    host.execute(&[&list]);

    for y in 0..H {
        for x in 0..W {
            // SAFETY: `host.execute` waited for completion; offset is within `bytes`.
            let got = unsafe {
                std::slice::from_raw_parts(readback_ptr.add((y * ROW_PITCH + x * 4) as usize), 4)
            };
            let expected = if x < 2 && y < 2 {
                [0, 255, 0, 255]
            } else {
                [255, 0, 0, 255]
            };
            assert_eq!(got, &expected, "pixel ({x}, {y})");
        }
    }
}

#[test]
fn host_execution_heaps_and_resolve_roundtrip() {
    use crate::backend::{HostCommands, HostExecution, HostGpu, HostMemory};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);

    const W: u32 = 4;
    const H: u32 = 4;
    const ROW_PITCH: u32 = 256;
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 1,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: valid 1-slot shader-visible CBV/SRV/UAV descriptor heap.
    let heap: ID3D12DescriptorHeap =
        unsafe { host.device.CreateDescriptorHeap(&heap_desc) }.expect("descriptor heap");

    let default_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let msaa_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(W),
        Height: H,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 4,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let dst_desc = D3D12_RESOURCE_DESC {
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..msaa_desc
    };
    let mut msaa: Option<ID3D12Resource> = None;
    let mut dst: Option<ID3D12Resource> = None;
    // SAFETY: valid 4x MSAA and resolved 4x4 RGBA8 textures.
    unsafe {
        host.device
            .CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &msaa_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut msaa,
            )
            .unwrap();
        host.device
            .CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &dst_desc,
                D3D12_RESOURCE_STATE_RESOLVE_DEST,
                None,
                &mut dst,
            )
            .unwrap();
    }
    let (msaa, dst) = (msaa.unwrap(), dst.unwrap());
    let rtv = host.rtv(&msaa, None);

    let bytes = u64::from(ROW_PITCH) * u64::from(H);
    let (readback, readback_ptr) = host.readback_buffer(bytes).expect("readback buffer");

    let list = host.new_list().expect("new list");
    list.set_descriptor_heaps(&[&heap]);
    // SAFETY: an open command list and valid RTV/resolve resources.
    unsafe {
        list.list
            .ClearRenderTargetView(rtv, &[0.0, 1.0, 0.0, 1.0], None);
        list.list.ResourceBarrier(&[super::transition(
            &msaa,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        )]);
    }
    list.resolve_subresource(&dst, 0, &msaa, 0, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, None);
    // SAFETY: readback copy from resolved texture.
    unsafe {
        list.list.ResourceBarrier(&[super::transition(
            &dst,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: W,
                        Height: H,
                        Depth: 1,
                        RowPitch: ROW_PITCH,
                    },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&dst),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    HostCommands::close(&list);
    host.execute(&[&list]);

    for y in 0..H {
        for x in 0..W {
            // SAFETY: `host.execute` waited for completion; offset is within `bytes`.
            let got = unsafe {
                std::slice::from_raw_parts(readback_ptr.add((y * ROW_PITCH + x * 4) as usize), 4)
            };
            assert_eq!(got, &[0, 255, 0, 255], "pixel ({x}, {y})");
        }
    }
}

#[test]
fn host_graphics_bindings_and_tables_roundtrip() {
    use crate::backend::{
        BufferState, HostCommands, HostCompute, HostExecution, HostGpu, HostGraphics,
        HostGraphicsBindings, HostMemory, HostRect, Viewport,
    };
    use crate::compute::{Param, pipeline, root_signature, srv, uav};
    use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::s;

    let Some(host) = super::host() else {
        return;
    };
    let _mode = super::ModeGuard::new(false, false);

    // Compute pass using `set_compute_descriptor_table` + root constants:
    // reads `t0` from slot 0 and writes `src[0] + addend` into `u0` at slot 1.
    let cs_table = [srv(0, 1), uav(0, 1)];
    let Ok((cs_root, cs_pso)) = pipeline(
        r#"
cbuffer C : register(b0) { uint addend; uint u0_pad; uint u1_pad; uint u2_pad; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {
dst.Store(0, src.Load(0) + addend);
}
"#,
        s!("host_compute_table_roundtrip"),
        0,
        &[
            Param::Constants {
                register: 0,
                count: 4,
            },
            Param::Table(&cs_table),
        ],
    ) else {
        return;
    };

    let (cs_src, cs_src_ptr) = host.upload_buffer(64).expect("cs upload");
    let (cs_dst, _) = host.shared_buffer(64).expect("cs shared");
    let (cs_rb, cs_rb_ptr) = host.readback_buffer(64).expect("cs readback");
    // SAFETY: mapped upload and readback buffers owned by this test.
    unsafe {
        cs_src_ptr.cast::<u32>().write_volatile(30);
        std::ptr::write_bytes(cs_rb_ptr, 0, 16);
    }

    // Graphics pass exercising root signature, root constants, root CBV/SRV/UAV,
    // and graphics descriptor table via a full-screen 1x1 triangle draw.
    const GFX_HLSL: &str = r#"
cbuffer RootConst : register(b0) { uint k0; uint k1; uint k2; uint k3; };
cbuffer RootCbv : register(b1) { uint cbv_val; uint cbv1; uint cbv2; uint cbv3; };
ByteAddressBuffer root_srv : register(t0);
ByteAddressBuffer table_srv : register(t1);
RWByteAddressBuffer root_uav : register(u0);

float4 vs(uint vid : SV_VertexID) : SV_Position {
float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
return float4(p, 0.0, 1.0);
}

void ps() {
root_uav.Store(0, k0 + cbv_val + root_srv.Load(0) + table_srv.Load(0));
}
"#;
    let compile = |entry: windows::core::PCSTR, target: windows::core::PCSTR| {
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: static strings and entry names outlive the call.
        unsafe {
            D3DCompile(
                GFX_HLSL.as_ptr().cast(),
                GFX_HLSL.len(),
                s!("host_gfx_bindings"),
                None,
                None,
                entry,
                target,
                0,
                0,
                &mut blob,
                None,
            )
        }
        .ok()
        .and(blob)
    };
    let (Some(vs), Some(ps)) = (
        compile(s!("vs"), s!("vs_5_1")),
        compile(s!("ps"), s!("ps_5_1")),
    ) else {
        return;
    };
    let gfx_table = [srv(1, 1)];
    let Ok(gfx_root) = root_signature(
        &host.device,
        &[
            Param::Constants {
                register: 0,
                count: 4,
            },
            Param::Cbv {
                register: 1,
                space: 0,
            },
            Param::Srv {
                register: 0,
                space: 0,
            },
            Param::Uav { register: 0 },
            Param::Table(&gfx_table),
        ],
    ) else {
        return;
    };
    // SAFETY: blobs own their bytecode.
    let bytecode = |b: &ID3DBlob| unsafe {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.GetBufferPointer(),
            BytecodeLength: b.GetBufferSize(),
        }
    };
    let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: borrowed for the call.
        pRootSignature: unsafe { std::mem::transmute_copy(&gfx_root) },
        VS: bytecode(&vs),
        PS: bytecode(&ps),
        SampleMask: u32::MAX,
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 0,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    // SAFETY: valid graphics pipeline description with no render targets (UAV output).
    let gfx_pso: ID3D12PipelineState =
        unsafe { host.device.CreateGraphicsPipelineState(&pso_desc) }
            .expect("CreateGraphicsPipelineState");

    let (gfx_cbv, gfx_cbv_ptr) = host.upload_buffer(256).expect("gfx cbv");
    let (gfx_srv, gfx_srv_ptr) = host.upload_buffer(64).expect("gfx srv");
    let (gfx_tbl, gfx_tbl_ptr) = host.upload_buffer(64).expect("gfx table srv");
    let (gfx_uav, _) = host.shared_buffer(64).expect("gfx uav");
    let (gfx_rb, gfx_rb_ptr) = host.readback_buffer(64).expect("gfx readback");
    // SAFETY: mapped upload and readback buffers owned by this test.
    unsafe {
        gfx_cbv_ptr.cast::<u32>().write_volatile(200);
        gfx_srv_ptr.cast::<u32>().write_volatile(3000);
        gfx_tbl_ptr.cast::<u32>().write_volatile(40000);
        std::ptr::write_bytes(gfx_rb_ptr, 0, 16);
    }

    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 3,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: valid shader-visible CBV/SRV/UAV descriptor heap with 3 slots.
    let heap: ID3D12DescriptorHeap =
        unsafe { host.device.CreateDescriptorHeap(&heap_desc) }.expect("descriptor heap");
    // SAFETY: live device and heap.
    let (step, cpu0, gpu0) = unsafe {
        (
            host.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize,
            heap.GetCPUDescriptorHandleForHeapStart(),
            heap.GetGPUDescriptorHandleForHeapStart(),
        )
    };
    let cpu = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: cpu0.ptr + slot * step,
    };
    let gpu = |slot: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: gpu0.ptr + (slot * step) as u64,
    };
    let raw_srv = |bytes: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: bytes / 4,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: 16,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };
    // SAFETY: live buffers and descriptor slots within the 3-slot heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&cs_src, Some(&raw_srv(64)), cpu(0));
        host.device
            .CreateUnorderedAccessView(&cs_dst, None, Some(&raw_uav), cpu(1));
        host.device
            .CreateShaderResourceView(&gfx_tbl, Some(&raw_srv(64)), cpu(2));
    }

    // SAFETY: live buffers owned by this test.
    let (cbv_va, srv_va, uav_va) = unsafe {
        (
            gfx_cbv.GetGPUVirtualAddress(),
            gfx_srv.GetGPUVirtualAddress(),
            gfx_uav.GetGPUVirtualAddress(),
        )
    };

    let list = host.new_list().expect("new list");
    list.set_descriptor_heaps(&[&heap]);

    // Compute table dispatch.
    list.buffer_barrier(&cs_dst, BufferState::Common, BufferState::UnorderedAccess);
    list.set_compute_root_signature(&cs_root);
    list.set_pipeline_state(&cs_pso);
    list.set_compute_constants(0, &[12, 0, 0, 0], 0);
    list.set_compute_descriptor_table(1, &gpu(0));
    list.dispatch(1, 1, 1);
    list.buffer_barrier(
        &cs_dst,
        BufferState::UnorderedAccess,
        BufferState::CopySource,
    );
    list.copy_buffer(&cs_rb, 0, &cs_dst, 0, 64);

    // Graphics root bindings and table draw.
    list.buffer_barrier(&gfx_uav, BufferState::Common, BufferState::UnorderedAccess);
    list.set_graphics_root_signature(&gfx_root);
    list.set_pipeline_state(&gfx_pso);
    list.set_graphics_constants(0, &[10, 0, 0, 0], 0);
    list.set_graphics_cbv(1, cbv_va);
    list.set_graphics_srv(2, srv_va);
    list.set_graphics_uav(3, uav_va);
    list.set_graphics_descriptor_table(4, &gpu(2));
    list.set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32);
    list.set_viewports(&[Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 1.0,
        height: 1.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }]);
    list.set_scissor_rects(&[HostRect {
        left: 0,
        top: 0,
        right: 1,
        bottom: 1,
    }]);
    list.draw_instanced(3, 1, 0, 0);
    list.buffer_barrier(
        &gfx_uav,
        BufferState::UnorderedAccess,
        BufferState::CopySource,
    );
    list.copy_buffer(&gfx_rb, 0, &gfx_uav, 0, 64);

    HostCommands::close(&list);
    host.execute(&[&list]);

    // SAFETY: `host.execute` waited for completion.
    let cs_got = unsafe { cs_rb_ptr.cast::<u32>().read_volatile() };
    // SAFETY: `host.execute` waited for completion.
    let gfx_got = unsafe { gfx_rb_ptr.cast::<u32>().read_volatile() };
    assert_eq!(cs_got, 42);
    assert_eq!(gfx_got, 43210);
}

#[test]
fn host_b5g5r5a1_srv_load_preserves_channel_order() {
    use crate::backend::{
        HostCompute, HostExecution, HostGraphicsBindings, HostTextures, TextureCopyLocation,
        TextureFootprint, TextureState,
    };
    use crate::compute::{Param, pipeline, srv};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::s;

    let require_gpu = std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_some();
    let Some(host) = super::host() else {
        assert!(!require_gpu, "the packed texture test requires a host GPU");
        return;
    };
    if let Ok(expected) = std::env::var("MANGROVE_EXPECT_D3D12_BACKEND") {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        use windows::core::w;

        // SAFETY: the live host has loaded d3d12.dll. Only query the export.
        let is_metal = unsafe {
            let module = GetModuleHandleW(w!("d3d12.dll")).expect("loaded d3d12.dll");
            GetProcAddress(module, s!("MangrovePipelineArchiveWrite")).is_some()
        };
        let actual = if is_metal { "metal" } else { "system" };
        assert_eq!(actual, expected, "packed texture D3D12 backend");
        eprintln!("packed texture backend={actual}");
    }
    let _mode = super::ModeGuard::new(false, false);

    const FORMAT: DXGI_FORMAT = DXGI_FORMAT_B5G5R5A1_UNORM;
    const WIDTH: u32 = 4;
    const ROW_PITCH: u32 = 256;
    const OUTPUT_BYTES: usize = WIDTH as usize * std::mem::size_of::<[u32; 4]>();
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: FORMAT,
        ..Default::default()
    };
    // SAFETY: the live device receives the matching writable format feature structure.
    let supported = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            std::mem::size_of_val(&support) as u32,
        )
    }
    .is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0 != 0;
    if !supported {
        assert!(!require_gpu, "B5G5R5A1 shader loads are required");
        return;
    }

    let make_resource = |desc: &D3D12_RESOURCE_DESC, state| {
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: valid default-heap resource description and owned out-pointer.
        unsafe {
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                None,
                &mut resource,
            )
        }
        .expect("packed texture test resource");
        resource.expect("packed texture test resource")
    };
    let texture = make_resource(
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(WIDTH),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let output = make_resource(
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: OUTPUT_BYTES as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let (upload, upload_ptr) = host
        .upload_buffer(u64::from(ROW_PITCH))
        .expect("upload buffer");
    let (readback, readback_ptr) = host
        .readback_buffer(OUTPUT_BYTES as u64)
        .expect("readback buffer");
    let packed = [0x8000u16, 0x7c00, 0x03e0, 0x001f];
    // SAFETY: the mapped upload row can hold all four little-endian texels.
    unsafe {
        upload_ptr
            .cast::<[u16; 4]>()
            .write_unaligned(packed.map(u16::to_le));
    }

    // SAFETY: the live device receives a valid one-slot shader-visible heap description.
    let heap: ID3D12DescriptorHeap = unsafe {
        host.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
    }
    .expect("packed texture descriptor heap");
    // SAFETY: the live heap has a slot for the texture's default SRV.
    let (srv_handle, output_address) = unsafe {
        host.device.CreateShaderResourceView(
            &texture,
            None,
            heap.GetCPUDescriptorHandleForHeapStart(),
        );
        (
            heap.GetGPUDescriptorHandleForHeapStart(),
            output.GetGPUVirtualAddress(),
        )
    };
    let (root, pso) = pipeline(
        r#"
Texture2D<float4> src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float4 rgba = src.Load(int3(id.x, 0, 0));
    dst.Store4(id.x * 16u, uint4(round(rgba * float4(31.0, 31.0, 31.0, 1.0))));
}
"#,
        s!("host_b5g5r5a1_srv_load"),
        0,
        &[Param::Table(&[srv(0, 1)]), Param::Uav { register: 0 }],
    )
    .expect("packed texture sampling pipeline");

    let footprint = TextureFootprint {
        offset: 0,
        format: FORMAT.0 as u32,
        width: WIDTH,
        height: 1,
        depth: 1,
        row_pitch: ROW_PITCH,
    };
    let list = host.new_list().expect("packed texture command list");
    list.copy_texture_region(
        &TextureCopyLocation::Subresource {
            resource: &texture,
            index: 0,
        },
        0,
        0,
        0,
        &TextureCopyLocation::PlacedFootprint {
            resource: &upload,
            footprint,
        },
        None,
    );
    list.texture_barrier(
        &texture,
        TextureState::COPY_DEST,
        TextureState::NON_PIXEL_SHADER_RESOURCE,
    );
    list.set_descriptor_heaps(&[&heap]);
    list.set_compute_root_signature(&root);
    list.set_pipeline_state(&pso);
    list.set_compute_descriptor_table(0, &srv_handle);
    list.set_compute_uav(1, output_address);
    list.dispatch(1, 1, 1);
    list.buffer_barrier(
        &output,
        BufferState::UnorderedAccess,
        BufferState::CopySource,
    );
    list.copy_buffer(&readback, 0, &output, 0, OUTPUT_BYTES as u64);
    HostCommands::close(&list);
    host.execute(&[&list]);
    // SAFETY: execution completed and the mapped readback covers four uint4 values.
    let actual = unsafe {
        host.device
            .GetDeviceRemovedReason()
            .expect("live packed texture device");
        readback_ptr.cast::<[[u32; 4]; 4]>().read_unaligned()
    };
    assert_eq!(
        actual,
        [[0, 0, 0, 1], [31, 0, 0, 0], [0, 31, 0, 0], [0, 0, 31, 0]],
        "B5G5R5A1 texels must isolate alpha, red, green, and blue"
    );
}
