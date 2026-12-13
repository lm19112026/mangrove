use super::*;

/// The tests share [`HOOKS`] (a `OnceLock`) and the address space, so they
/// run one at a time and keep to addresses of their own.
static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A table of our own: the page's bytes by its address.
static FAKE: std::sync::Mutex<Option<std::collections::HashMap<usize, Vec<u8>>>> =
    std::sync::Mutex::new(None);

fn fake_read_write(title: usize, host: *mut u8, len: usize, write: bool) -> bool {
    let mut fake = FAKE.lock().unwrap();
    let Some(page) = fake
        .get_or_insert_with(Default::default)
        .get_mut(&(title - title % PAGE))
    else {
        return false;
    };
    let within = title % PAGE;
    // SAFETY: the caller's `len` bytes.
    let host = unsafe { std::slice::from_raw_parts_mut(host, len) };
    if write {
        page[within..within + len].copy_from_slice(host);
    } else {
        host.copy_from_slice(&page[within..within + len]);
    }
    true
}

fn fake_fault(_: usize, _: bool, _: usize) -> bool {
    false
}

/// Sets the hooks, and returns the guard that makes the caller the only one
/// of these tests running: the table's counts ([`soft_counts`]) are
/// global, so a test that counts must not see another's copies (a guard
/// dropped inside this function let `soft_counts_count_what_the_table_did`
/// read 3 where it had made 1 read, the 2 others from
/// `a_copy_around_a_hole_reads_the_table_pages_beside_it`).
fn hooks() -> std::sync::MutexGuard<'static, ()> {
    let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _ = HOOKS.set(SoftHooks {
        read_write: fake_read_write,
        fault: fake_fault,
    });
    one
}

#[test]
fn the_bits_follow_the_table() {
    let _one = hooks();
    // Far from the other tests' addresses.
    let base = 0x7c00_0000_0000usize;
    assert!(!any(base, base + 4 * PAGE));
    title_memory_soft(base + PAGE, 2 * PAGE, true);
    assert!(any(base, base + 2 * PAGE));
    assert!(any(base + 2 * PAGE, base + 3 * PAGE));
    assert!(!any(base + 3 * PAGE, base + 4 * PAGE));
    title_memory_soft(base + PAGE, 2 * PAGE, false);
    assert!(!any(base, base + 4 * PAGE));
}

#[test]
fn through_copies_the_tables_pages_and_the_others_plain() {
    let _one = hooks();
    let base = 0x7c10_0000_0000usize;
    for (k, byte) in [(1, 3u8), (2, 4u8)] {
        FAKE.lock()
            .unwrap()
            .get_or_insert_with(Default::default)
            .insert(base + k * PAGE, vec![byte; PAGE]);
        title_memory_soft(base + k * PAGE, PAGE, true);
    }
    // Page 0 and page 3 are not the table's: the plain copy fills them.
    let mut plain_from = |at: usize, host: *mut u8, len: usize| -> bool {
        // SAFETY: the caller's `len` bytes at `host`.
        let host = unsafe { std::slice::from_raw_parts_mut(host, len) };
        for b in host.iter_mut() {
            *b = if at == base { 9 } else { 8 };
        }
        true
    };
    let mut out = vec![0xffu8; 4 * PAGE];
    let ok = through(base, out.as_mut_ptr(), 4 * PAGE, false, &mut plain_from);
    assert_eq!(ok, Some(true));
    assert!(out[..PAGE].iter().all(|&b| b == 9));
    assert!(out[PAGE..2 * PAGE].iter().all(|&b| b == 3));
    assert!(out[2 * PAGE..3 * PAGE].iter().all(|&b| b == 4));
    assert!(out[3 * PAGE..].iter().all(|&b| b == 8));
    // Writes go through the table too.
    let src = vec![7u8; PAGE];
    let ok = through(
        base + PAGE,
        src.as_ptr() as *mut u8,
        PAGE,
        true,
        |_, _, _| true,
    );
    assert_eq!(ok, Some(true));
    assert!(
        FAKE.lock().unwrap().as_ref().unwrap()[&(base + PAGE)]
            .iter()
            .all(|&b| b == 7)
    );
    for k in [1, 2] {
        title_memory_soft(base + k * PAGE, PAGE, false);
    }
}

#[test]
fn through_is_none_where_no_page_is_the_tables() {
    let _one = hooks();
    let base = 0x7c20_0000_0000usize;
    let mut out = vec![0u8; PAGE];
    let ok = through(base, out.as_mut_ptr(), PAGE, false, |_, _, _| true);
    assert_eq!(ok, None, "no page of the range is the table's");
}

#[test]
fn a_copy_around_a_hole_reads_the_table_pages_beside_it() {
    let _one = hooks();
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    // Four pages reserved: a hole, two the table shows, a hole. The table's
    // pages lie in reserved memory too, and must be read through it, not
    // taken for holes and filled with zeros.
    // SAFETY: a plain reservation of our own.
    let base =
        unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    for (k, byte) in [(1, 3u8), (2, 4u8)] {
        FAKE.lock()
            .unwrap()
            .get_or_insert_with(Default::default)
            .insert(base + k * PAGE, vec![byte; PAGE]);
        title_memory_soft(base + k * PAGE, PAGE, true);
    }
    let mut out = vec![0xffu8; 4 * PAGE];
    crate::host::copy_mapped(out.as_mut_ptr(), base as *const u8, 4 * PAGE, false);
    assert!(
        out[..PAGE].iter().all(|&b| b == 0),
        "the hole reads as zeros"
    );
    assert!(
        out[PAGE..2 * PAGE].iter().all(|&b| b == 3),
        "a table page beside a hole is read through the table"
    );
    assert!(out[2 * PAGE..3 * PAGE].iter().all(|&b| b == 4));
    assert!(out[3 * PAGE..].iter().all(|&b| b == 0));
    for k in [1, 2] {
        title_memory_soft(base + k * PAGE, PAGE, false);
    }
    // SAFETY: our reservation.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

#[test]
fn soft_counts_count_what_the_table_did() {
    let _one = hooks();
    let base = 0x7c30_0000_0000usize;
    FAKE.lock()
        .unwrap()
        .get_or_insert_with(Default::default)
        .insert(base, vec![1u8; PAGE]);
    title_memory_soft(base, PAGE, true);
    let mut out = vec![0u8; PAGE];
    soft_counts(); // what the other tests' copies did goes
    through(base, out.as_mut_ptr(), PAGE, false, |_, _, _| true);
    let [read, ..] = soft_counts();
    assert_eq!(read, 1, "the read went through the table");
    title_memory_soft(base, PAGE, false);
}

#[test]
fn coming_marks_the_pages_bytes_come_into() {
    let _one = hooks();
    // Far from the other tests' addresses.
    let base = 0x7c40_0000_0000usize;
    assert!(!coming(base, base + 2 * PAGE));
    let seq0 = coming_seq();
    let guard = title_memory_coming(&[(base, 2 * PAGE)]);
    assert!(coming(base, base + 2 * PAGE));
    assert!(
        !coming(base + 2 * PAGE, base + 3 * PAGE),
        "a page beside it"
    );
    assert!(coming_seq() > seq0);
    // While it lives, a read of a coming page counts as one.
    soft_counts();
    read_coming(base, PAGE);
    read_coming(base + 2 * PAGE, PAGE);
    let [_, _, _, _, _, coming_reads, ..] = soft_counts();
    assert_eq!(coming_reads, 1, "only the coming page counts");
    drop(guard);
    assert!(!coming(base, base + 2 * PAGE));
    // A span that began while a read ran is seen by `coming_since` even
    // after it is done: the ring of recent spans remembers it, so a texture
    // that read half of it uploads it again.
    let before = coming_seq();
    let guard = title_memory_coming(&[(base, PAGE)]);
    assert!(coming_since(base, base + PAGE, before));
    drop(guard);
    assert!(
        coming_since(base, base + PAGE, before),
        "the ring remembers"
    );
    assert!(!coming_since(base + PAGE, base + 2 * PAGE, before));
}

/// A texture's tracker over pages the table shows must take them as pages
/// to read (through the table), not as unmapped ones that read as zeros
/// (the black picture of MANGROVE_SOFT_PAGES=1: the guards could not
/// protect a page with no view at its address and took it for a hole). A
/// change of the table or a fault that maps the page marks it changed
/// again, and the read through the remapped address sees the new bytes.
#[test]
fn a_tracker_over_the_tables_pages_takes_them_to_read_not_as_zeros() {
    let _one = hooks();
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    // Three reserved pages: the table's, the table's, a hole.
    // SAFETY: a plain reservation of our own.
    let base =
        unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    assert_eq!(base % PAGE, 0);
    let set = |k: usize, byte: u8| {
        FAKE.lock()
            .unwrap()
            .get_or_insert_with(Default::default)
            .insert(base + k * PAGE, vec![byte; PAGE]);
    };
    set(0, 5);
    set(1, 6);
    title_memory_soft(base, 2 * PAGE, true);
    let tracked = crate::watch::track(base, 3 * PAGE, true).expect("tracked");
    let (copy, zero) = tracked.take_split(base, base + 3 * PAGE);
    assert_eq!(
        copy,
        vec![(base, base + 2 * PAGE)],
        "the table's pages are read, through the table"
    );
    assert_eq!(zero, vec![(base + 2 * PAGE, base + 3 * PAGE)], "the hole");
    let mut out = vec![0u8; 2 * PAGE];
    crate::host::copy_mapped(out.as_mut_ptr(), base as *const u8, 2 * PAGE, false);
    assert!(out[..PAGE].iter().all(|&b| b == 5));
    assert!(out[PAGE..].iter().all(|&b| b == 6));
    assert!(tracked.clean(), "taken");
    // The table shows another page at the first address: the runtime tells
    // as of a mapping, and the tracker holds it changed again.
    set(0, 9);
    crate::watch::title_memory_remapped(base, PAGE);
    assert!(!tracked.clean());
    let (copy, zero) = tracked.take_split(base, base + 3 * PAGE);
    assert_eq!(copy, vec![(base, base + PAGE)], "only the changed page");
    assert!(zero.is_empty());
    crate::host::copy_mapped(out.as_mut_ptr(), base as *const u8, PAGE, false);
    assert!(
        out[..PAGE].iter().all(|&b| b == 9),
        "the new page's bytes through the same address"
    );
    drop(tracked);
    title_memory_soft(base, 2 * PAGE, false);
    // SAFETY: our reservation.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

/// `all` is true only where every page of the range is the table's: a hole,
/// a range running past the last page, and an empty range are not.
#[test]
fn all_needs_every_page_of_the_range() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let base = 0x7a00_0000_0000usize;
    title_memory_soft(base, 4 * PAGE, true);
    title_memory_soft(base + 5 * PAGE, 2 * PAGE, true);
    assert!(all(base, base + 4 * PAGE));
    assert!(all(base + PAGE, base + 2 * PAGE));
    assert!(!all(base, base + 5 * PAGE), "page 4 is a hole");
    assert!(!all(base + 3 * PAGE, base + 7 * PAGE));
    assert!(all(base + 5 * PAGE, base + 7 * PAGE));
    assert!(
        !all(base + 6 * PAGE, base + 8 * PAGE),
        "page 7 is not shown"
    );
    assert!(!all(base, base), "empty");
    // 64 pages and more cross word boundaries.
    title_memory_soft(base + 64 * PAGE, 130 * PAGE, true);
    assert!(all(base + 64 * PAGE, base + 194 * PAGE));
    assert!(!all(base + 63 * PAGE, base + 194 * PAGE));
    title_memory_soft(base, 200 * PAGE, false);
    assert!(!all(base, base + PAGE));
}
