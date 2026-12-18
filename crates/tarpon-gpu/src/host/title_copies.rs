//! Tests of `copy_mapped` and `write_mapped` over title memory with unmapped blocks.

use super::{copy_mapped, write_mapped};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    VirtualAlloc, VirtualFree, VirtualProtect,
};

const BLOCK: usize = 64 << 10;

/// Three reserved blocks, the first and the last committed and filled
/// with `fill`: title memory with an unmapped block in it.
fn holed(fill: u8) -> *mut u8 {
    // SAFETY: a fresh reservation; the committed blocks are ours to fill.
    unsafe {
        let base =
            VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!base.is_null());
        for block in [0, 2] {
            let at = base.add(block * BLOCK);
            assert!(!VirtualAlloc(at.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(fill, BLOCK);
        }
        base
    }
}

fn block<'a>(base: *const u8, n: usize) -> &'a [u8] {
    // SAFETY: tests ask for committed blocks only.
    unsafe { std::slice::from_raw_parts(base.add(n * BLOCK), BLOCK) }
}

fn release(base: *mut u8) {
    // SAFETY: a reservation of `holed`.
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
}

fn pattern() -> Vec<u8> {
    (0..3 * BLOCK).map(|i| (i % 251) as u8 + 1).collect()
}

#[test]
fn title_copies_reach_mapped_destinations_and_stop_at_unmapped_pages() {
    let from = pattern();
    // All mapped: copied, through a destination that was never asked.
    let to = holed(0xee);
    copy_mapped(to, from.as_ptr(), BLOCK, true);
    assert_eq!(block(to, 0), &from[..BLOCK]);
    release(to);
    // An unmapped block in the destination: nothing faults, and nothing
    // arrives from that block on.
    let to = holed(0xee);
    copy_mapped(to, from.as_ptr(), 3 * BLOCK, true);
    assert!(block(to, 2).iter().all(|&b| b == 0xee));
    release(to);
    // An unmapped block in the source reads as zeros.
    let holes = holed(7);
    let mut to = vec![0xeeu8; 3 * BLOCK];
    copy_mapped(to.as_mut_ptr(), holes, 3 * BLOCK, true);
    assert!(to[..BLOCK].iter().all(|&b| b == 7));
    assert!(to[BLOCK..2 * BLOCK].iter().all(|&b| b == 0));
    assert!(to[2 * BLOCK..].iter().all(|&b| b == 7));
    release(holes);
}

#[test]
fn long_unmapped_stretches_read_as_zeros() {
    // 64 reserved blocks: the first and 8 KiB of the second committed,
    // and the last: a hole starting inside a block and spanning many.
    const N: usize = 64;
    let commit = |at: *mut u8, len: usize, fill: u8| {
        // SAFETY: inside the reservation below, ours to fill.
        unsafe {
            assert!(!VirtualAlloc(at.cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(fill, len);
        }
    };
    // SAFETY: a fresh reservation, released below.
    let base = unsafe { VirtualAlloc(std::ptr::null(), N * BLOCK, MEM_RESERVE, PAGE_NOACCESS) };
    let base = base.cast::<u8>();
    assert!(!base.is_null());
    commit(base, BLOCK + (8 << 10), 7);
    // SAFETY: the last block of the reservation.
    commit(unsafe { base.add((N - 1) * BLOCK) }, BLOCK, 9);
    // Neither end aligned.
    let mut to = vec![0xeeu8; N * BLOCK - 200];
    // SAFETY: inside the reservation.
    copy_mapped(
        to.as_mut_ptr(),
        unsafe { base.add(100) },
        N * BLOCK - 200,
        false,
    );
    let (hole, last) = (BLOCK + (8 << 10) - 100, (N - 1) * BLOCK - 100);
    assert!(to[..hole].iter().all(|&b| b == 7));
    assert!(to[hole..last].iter().all(|&b| b == 0));
    assert!(to[last..].iter().all(|&b| b == 9));
    release(base);
}

#[test]
fn protected_holes_inside_a_copy_preserve_the_readable_bytes() {
    const PAGE: usize = 4 << 10;
    // SAFETY: a fresh allocation, filled and protected by this test.
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4 * BLOCK,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
        .cast::<u8>()
    };
    assert!(!base.is_null());
    let mut old = 0;
    // SAFETY: these are pages of the allocation above.
    unsafe {
        base.write_bytes(7, 4 * BLOCK);
        for offset in [3 * PAGE, BLOCK + PAGE] {
            assert_ne!(
                VirtualProtect(base.add(offset).cast(), PAGE, PAGE_NOACCESS, &mut old),
                0
            );
        }
    }
    let mut to = vec![0xee; 4 * BLOCK - 200];
    copy_mapped(to.as_mut_ptr(), base.wrapping_add(100), to.len(), false);
    for (i, byte) in to.into_iter().enumerate() {
        let page = (i + 100) / PAGE;
        let expected = if [3, BLOCK / PAGE + 1].contains(&page) {
            0
        } else {
            7
        };
        assert_eq!(byte, expected, "byte {i:#x}");
    }
    release(base);
}

#[test]
fn copy_back_writes_mapped_pages_only() {
    let from = pattern();
    let to = holed(0xee);
    write_mapped(to, from.as_ptr(), 3 * BLOCK);
    assert_eq!(block(to, 0), &from[..BLOCK]);
    assert_eq!(block(to, 2), &from[2 * BLOCK..]);
    release(to);
    // Neither aligned nor whole: the bytes around the range stay.
    let to = holed(0xee);
    // SAFETY: inside the first block.
    write_mapped(unsafe { to.add(100) }, from.as_ptr(), BLOCK - 300);
    let first = block(to, 0);
    assert_eq!(first[100..BLOCK - 200], from[..BLOCK - 300]);
    let around = first[..100].iter().chain(&first[BLOCK - 200..]);
    assert!(around.into_iter().all(|&b| b == 0xee));
    // A page that is mapped but not writable is not written either
    // (guarded title blocks are opened before they are copied back).
    let mut old = 0;
    // SAFETY: a committed block of ours.
    let protected =
        unsafe { VirtualProtect(to.add(2 * BLOCK).cast(), BLOCK, PAGE_READONLY, &mut old) };
    assert_ne!(protected, 0);
    // SAFETY: the third block.
    write_mapped(unsafe { to.add(2 * BLOCK) }, from.as_ptr(), BLOCK);
    assert!(block(to, 2).iter().all(|&b| b == 0xee));
    release(to);
}
