//! The global allocator of Mangrove's Windows binaries (`mangrove.exe` and
//! our `d3d12.dll`): mimalloc, or the Windows heap when `MANGROVE_ALLOC=system`
//! is set as the process starts.
//!
//! Without it every Rust allocation goes through the Windows heap, which
//! under Wine is `RtlAllocateHeap`/`RtlFreeHeap` translated by Rosetta, and
//! a block of about 1 MiB or more is a `VirtualAlloc` and `VirtualFree` of
//! its own, each under Wine's one virtual-memory lock (which every page
//! fault of fault tracking takes too). mimalloc keeps its free blocks per
//! thread and its pages in reservations it reuses.
//!
//! The choice is made at the first allocation and kept: a block always goes
//! back to the allocator that made it. Each binary that installs [`Alloc`]
//! has a mimalloc of its own, so a block may never be freed by another
//! binary: nothing in Mangrove hands a `Box`, `Vec` or `String` across the
//! boundaries between `mangrove.exe`, our DLLs, the title and Wine (objects
//! go across as COM objects or with a release callback into their owner;
//! system-made strings go back with `LocalFree`, and `CoTaskMemAlloc`
//! memory with `CoTaskMemFree`).
//!
//! mimalloc reads its own `MIMALLOC_*` variables (`MIMALLOC_SHOW_STATS=1`,
//! `MIMALLOC_PURGE_DELAY=<ms>`, `MIMALLOC_ARENA_RESERVE=<size>`, ...).

#[cfg(windows)]
mod imp {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::AtomicU8;
    use std::sync::atomic::Ordering::Relaxed;

    use mimalloc::MiMalloc;

    /// mimalloc, or the Windows heap with `MANGROVE_ALLOC=system`.
    pub struct Alloc;

    const UNDECIDED: u8 = 0;
    const MIMALLOC: u8 = 1;
    const SYSTEM: u8 = 2;

    static CHOICE: AtomicU8 = AtomicU8::new(UNDECIDED);

    /// Whether blocks come from mimalloc. Decided once; threads that race to
    /// decide read the same environment and decide alike.
    #[inline(always)]
    fn mimalloc() -> bool {
        match CHOICE.load(Relaxed) {
            MIMALLOC => true,
            SYSTEM => false,
            _ => decide(),
        }
    }

    #[cold]
    #[inline(never)]
    fn decide() -> bool {
        let system = system_asked();
        CHOICE.store(if system { SYSTEM } else { MIMALLOC }, Relaxed);
        !system
    }

    /// `MANGROVE_ALLOC=system` (any case), read without allocating.
    fn system_asked() -> bool {
        use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
        const NAME: [u16; 15] = {
            let s = b"MANGROVE_ALLOC\0";
            let mut w = [0u16; 15];
            let mut i = 0;
            while i < s.len() {
                w[i] = s[i] as u16;
                i += 1;
            }
            w
        };
        let mut value = [0u16; 16];
        // SAFETY: a NUL-terminated name and a buffer of `value.len()` units.
        let n = unsafe {
            GetEnvironmentVariableW(NAME.as_ptr(), value.as_mut_ptr(), value.len() as u32)
        } as usize;
        n == 6
            && value[..6]
                .iter()
                .zip(b"system")
                .all(|(&c, &want)| c < 0x80 && (c as u8).eq_ignore_ascii_case(&want))
    }

    /// Which allocator blocks come from: "mimalloc" or "system" (deciding
    /// now if nothing was allocated yet).
    pub fn name() -> &'static str {
        if mimalloc() { "mimalloc" } else { "system" }
    }

    // SAFETY: every call goes unchanged to one of two allocators, the same
    // one for the life of the process, so each block is freed and resized by
    // the allocator that made it. Counting (mangrove_core::heapcount, for the
    // memory minute) counts the blocks that were made, on either allocator;
    // a failed allocation is not counted.
    unsafe impl GlobalAlloc for Alloc {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: the caller's layout, passed on.
            let ptr = unsafe {
                if mimalloc() {
                    MiMalloc.alloc(layout)
                } else {
                    System.alloc(layout)
                }
            };
            if !ptr.is_null() {
                mangrove_core::heapcount::grow(layout.size());
            }
            ptr
        }

        #[inline]
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: as above.
            let ptr = unsafe {
                if mimalloc() {
                    MiMalloc.alloc_zeroed(layout)
                } else {
                    System.alloc_zeroed(layout)
                }
            };
            if !ptr.is_null() {
                mangrove_core::heapcount::grow(layout.size());
            }
            ptr
        }

        #[inline]
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: a block of this allocator, which made it with the
            // same choice.
            unsafe {
                if mimalloc() {
                    MiMalloc.dealloc(ptr, layout)
                } else {
                    System.dealloc(ptr, layout)
                }
            }
            if !ptr.is_null() {
                mangrove_core::heapcount::shrink(layout.size());
            }
        }

        #[inline]
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            // SAFETY: as above.
            let new_ptr = unsafe {
                if mimalloc() {
                    MiMalloc.realloc(ptr, layout, new_size)
                } else {
                    System.realloc(ptr, layout, new_size)
                }
            };
            if !ptr.is_null() {
                mangrove_core::heapcount::shrink(layout.size());
            }
            if !new_ptr.is_null() {
                mangrove_core::heapcount::grow(new_size);
            }
            new_ptr
        }
    }
}

#[cfg(windows)]
pub use imp::{Alloc, name};

#[cfg(all(test, windows))]
mod tests {
    use std::alloc::{GlobalAlloc, Layout};

    use super::{Alloc, name};

    #[global_allocator]
    static TEST_ALLOC: Alloc = Alloc;

    #[test]
    fn mimalloc_unless_the_heap_is_asked_for() {
        let asked = std::env::var("MANGROVE_ALLOC").is_ok_and(|v| v.eq_ignore_ascii_case("system"));
        assert_eq!(name(), if asked { "system" } else { "mimalloc" });
    }

    #[test]
    fn blocks_of_every_size_and_alignment_keep_their_bytes() {
        for shift in 0..27 {
            for align in [1, 8, 16, 64, 4096, 1 << 16] {
                let size = (1usize << shift) + shift;
                let layout = Layout::from_size_align(size, align).unwrap();
                // SAFETY: a non-zero layout; the block is ours until freed.
                unsafe {
                    let p = Alloc.alloc_zeroed(layout);
                    assert!(
                        !p.is_null() && (p as usize).is_multiple_of(align),
                        "{size} {align}"
                    );
                    assert!(std::slice::from_raw_parts(p, size).iter().all(|&b| b == 0));
                    p.write_bytes(0xa5, size);
                    let q = Alloc.realloc(p, layout, 2 * size);
                    assert!(!q.is_null() && (q as usize).is_multiple_of(align));
                    assert!(
                        std::slice::from_raw_parts(q, size)
                            .iter()
                            .all(|&b| b == 0xa5)
                    );
                    Alloc.dealloc(q, Layout::from_size_align(2 * size, align).unwrap());
                }
            }
        }
    }

    #[test]
    fn blocks_go_back_from_other_threads_and_after_their_thread_ended() {
        // Made on threads that then end, freed here; made here, freed there.
        let made: Vec<Vec<Box<[u8]>>> = (0..8)
            .map(|t| {
                std::thread::spawn(move || {
                    (0..2_000)
                        .map(|i| vec![t as u8; 1 + (i * 37) % 70_000].into_boxed_slice())
                        .collect()
                })
                .join()
                .unwrap()
            })
            .collect();
        for (t, blocks) in made.iter().enumerate() {
            assert!(blocks.iter().all(|b| b.iter().all(|&x| x == t as u8)));
        }
        drop(made);
        let here: Vec<Vec<u64>> = (0..4_000).map(|i| vec![i; 1 + i as usize % 500]).collect();
        std::thread::scope(|s| {
            for chunk in here.chunks(1_000) {
                let chunk = chunk.to_vec();
                s.spawn(move || drop(chunk));
            }
        });
        drop(here);
    }
}
