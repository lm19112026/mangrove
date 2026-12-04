//! The heap syncs' side of the descriptor store hooks
//! (`MANGROVE_DESCRIPTOR_STORES`, `crate::port_descriptors`; after
//! lobomfz's xmem fork 37bb30f96): which placed view heap is adopted, and
//! its marked slots made at each sync instead of its written pages.

use super::{Heap, SHADER_HEAPS, SyncStat, host, increment, sync_stat};

/// The token of the adoption of a heap at `start` of `count` slots, if it is
/// `eligible` (a placed shader-visible view heap) and adopted.
pub(super) fn adopt(eligible: bool, start: u64, count: u32) -> Option<u64> {
    if !eligible || !crate::port_descriptors::asked() {
        return None;
    }
    crate::port_descriptors::adopt(start, count)
}

/// Bytes read at once: a 64 KiB page, as the page syncs read.
const PAGE: usize = crate::watch::PAGE;
/// What a read that failed is retried by (a part of the page unmapped).
const SUB_PAGE: usize = 4 << 10;

thread_local! {
    static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// At a heap sync ([`super::sync_heaps`], after it took the other heaps'
/// written ranges): the adopted heap's marked slots taken and made, by
/// 64 KiB page, each page's span of them read once. `batch_slots`: as the
/// page syncs gather (0: not gathered).
pub(super) fn sync_marked(batch_slots: usize) {
    let Some(adopted) = crate::port_descriptors::adopted_start() else {
        return;
    };
    let found = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps.iter().find_map(|&(start, _, at)| {
            // SAFETY: registered heaps are live (removed when dropped).
            let heap = unsafe { &*(at as *const Heap) };
            // As the page syncs: taken only once the heap has its host heap,
            // so marks before that are not lost.
            (start == adopted && heap.told.is_some() && matches!(heap.host.get(), Some(Some(_))))
                .then_some((start, at, heap.desc.count))
        })
    };
    let Some((start, at, count)) = found else {
        return;
    };
    let Some(runs) = crate::port_descriptors::take(start) else {
        return;
    };
    if runs.is_empty() {
        return;
    }
    let step = u64::from(increment(super::VIEWS_KIND).unwrap_or(32));
    // Records mode (`crate::records`): the round is told of the marked
    // slots; the title slots themselves are made no more (programs read the
    // records in place), unless they are checked.
    if crate::records::on() {
        let made = crate::records::title_slots_made();
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if heaps.iter().any(|&(s, _, h)| (s, h) == (start, at)) {
            let telling = std::time::Instant::now();
            for &(first, n) in &runs {
                if !made {
                    sync_stat(SyncStat::Slots, u64::from(n));
                }
                crate::records::tell(at, start, count, first, n);
            }
            sync_stat(SyncStat::CheckUs, telling.elapsed().as_micros() as u64);
        }
        drop(heaps);
        if !made {
            return;
        }
    }
    let batched = batch_slots > 0;
    let mut gathered: Vec<(u32, [u32; 3])> = Vec::new();
    let mut buf = BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    // A page's span of slots ends at most a slot past the page.
    buf.resize(PAGE + 64, 0);
    let pieces = by_page(start, step, count, &runs);
    let mut i = 0;
    while i < pieces.len() {
        // The pieces of one page: its span read once.
        let page = pieces[i].0;
        let mut j = i;
        while j < pieces.len() && pieces[j].0 == page {
            j += 1;
        }
        let group = &pieces[i..j];
        i = j;
        let (from, to) = (
            start + u64::from(group[0].1) * step,
            start + u64::from(group[group.len() - 1].2) * step,
        );
        let len = (to - from) as usize;
        sync_stat(SyncStat::Pages, 1);
        let reading = std::time::Instant::now();
        let read = crate::host::read_into(from as *const u8, &mut buf[..len]);
        sync_stat(SyncStat::ReadUs, reading.elapsed().as_micros() as u64);
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if !heaps.iter().any(|&(s, _, h)| (s, h) == (start, at)) {
            // Gone: what it gathered goes with it.
            return;
        }
        // SAFETY: listed under the lock we hold, so not yet dropped.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(Some(host)) = heap.host.get() else {
            return;
        };
        let checking = std::time::Instant::now();
        for &(_, first, end) in group {
            sync_stat(SyncStat::Slots, u64::from(end - first));
            if read {
                sync_slots(
                    host,
                    batched,
                    first,
                    end,
                    start,
                    step,
                    from,
                    &buf[..len],
                    &mut gathered,
                );
                continue;
            }
            // In parts: a part of the page is not mapped.
            let (a, b) = (
                start + u64::from(first) * step,
                start + u64::from(end) * step,
            );
            let mut sub = a;
            while sub < b {
                let next = ((sub / SUB_PAGE as u64 + 1) * SUB_PAGE as u64).min(b);
                let n = (next - sub) as usize;
                if crate::host::read_into(sub as *const u8, &mut buf[..n]) {
                    let (f, e) = (
                        ((sub - start) / step) as u32,
                        ((next - start).div_ceil(step)) as u32,
                    );
                    sync_slots(
                        host,
                        batched,
                        f,
                        e,
                        start,
                        step,
                        sub,
                        &buf[..n],
                        &mut gathered,
                    );
                }
                sub = next;
            }
        }
        if batched && gathered.len() >= batch_slots {
            host.make_gathered_with_gpu(&mut gathered, start, step, heap.gpu_records_va());
        }
        sync_stat(SyncStat::CheckUs, checking.elapsed().as_micros() as u64);
        drop(heaps);
    }
    if !gathered.is_empty() {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if heaps.iter().any(|&(s, _, h)| (s, h) == (start, at)) {
            // SAFETY: listed under the lock we hold, so not yet dropped.
            let heap = unsafe { &*(at as *const Heap) };
            if let Some(Some(host)) = heap.host.get() {
                let checking = std::time::Instant::now();
                host.make_gathered_with_gpu(&mut gathered, start, step, heap.gpu_records_va());
                sync_stat(SyncStat::CheckUs, checking.elapsed().as_micros() as u64);
            }
        }
    }
    BUF.with(|b| *b.borrow_mut() = buf);
}

/// Slots `[first, end)` checked from `bytes` (read at `from`), made at once
/// or gathered, as the page syncs check theirs.
#[allow(clippy::too_many_arguments)] // the page syncs' own
fn sync_slots(
    host: &host::HostHeap,
    batched: bool,
    first: u32,
    end: u32,
    start: u64,
    step: u64,
    from: u64,
    bytes: &[u8],
    gathered: &mut Vec<(u32, [u32; 3])>,
) {
    if batched {
        host.sync_slots_bytes_gathered(first, end, start, step, from, bytes, gathered);
    } else {
        host.sync_slots_bytes(first, end, start, step, from, bytes);
    }
}

/// `runs` of slots (sorted) of the heap of `count` slots at `start` (`step`
/// bytes a slot), cut at 64 KiB pages of memory: `(page, first, end)`, in
/// order.
fn by_page(start: u64, step: u64, count: u32, runs: &[(u32, u32)]) -> Vec<(u64, u32, u32)> {
    let mut out = Vec::new();
    for &(first, n) in runs {
        let end = first.saturating_add(n).min(count);
        let mut at = first;
        while at < end {
            let page = (start + u64::from(at) * step) / PAGE as u64;
            // The first slot whose first byte lies on the next page.
            let next = ((page + 1) * PAGE as u64 - start).div_ceil(step);
            let stop = (next.min(u64::from(end)) as u32).max(at + 1);
            out.push((page, at, stop));
            at = stop;
        }
    }
    out
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::*;
    use super::by_page;
    use crate::object::{S_OK, slot};

    #[test]
    fn runs_are_cut_at_pages() {
        let page = crate::watch::PAGE as u64;
        let start = 10 * page;
        // 2048 slots a page.
        assert_eq!(
            by_page(start, 32, 10_000, &[(0, 3), (2047, 2), (5000, 4200)]),
            [
                (10, 0, 3),
                (10, 2047, 2048),
                (11, 2048, 2049),
                (12, 5000, 6144),
                (13, 6144, 8192),
                (14, 8192, 9200)
            ]
        );
        // A heap off the pages' alignment: a slot over a page's end is the
        // page's it starts on.
        let start = 11 * page - 16;
        assert_eq!(by_page(start, 32, 100, &[(0, 3)]), [(10, 0, 1), (11, 1, 3)]);
    }

    /// A test's heap, released when dropped (also when the test fails, so
    /// that its adoption does not outlive it).
    struct Owned(This);

    impl Drop for Owned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
            }
        }
    }

    /// What a test writes into both heaps alike.
    #[repr(C)]
    pub(in crate::descriptor) struct Extended(HeapDesc, Placement);

    pub(in crate::descriptor) fn create(
        desc: HeapDesc,
        placement: Placement,
        out: &mut This,
    ) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    /// `mov to, from` (64 bits).
    fn mov(to: u8, from: u8) -> [u8; 3] {
        [
            0x48 | (from >> 3) << 2 | (to >> 3),
            0x89,
            0xc0 | (from & 7) << 3 | (to & 7),
        ]
    }

    fn executable(len: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        // SAFETY: fresh memory of our own, freed with the process.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);
        at
    }

    /// The title's table copier's own `memcpy`, for the test's image.
    extern "system" fn title_memcpy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
        // SAFETY: the test's buffers.
        unsafe { std::ptr::copy(from, to, n) };
        to
    }

    /// The writers of the title's records, as an image of the test's: the
    /// first record store's window, the 128-byte copy's window, a `memcpy`
    /// call's window; hooked by `mangrove_loader::descriptor_sites::apply`
    /// to mark in `port_descriptors`'s cells, or as they are.
    pub(in crate::descriptor) struct Writers {
        pub(in crate::descriptor) store: Store,
        pub(in crate::descriptor) copy_128: Copy128,
        pub(in crate::descriptor) copy: CopyFn,
    }

    pub(in crate::descriptor) type Store =
        unsafe extern "system" fn(u64, *mut u8, *const u8, *mut u8) -> u64;
    pub(in crate::descriptor) type Copy128 =
        unsafe extern "system" fn(*mut u8, *const u8, u64) -> u64;
    pub(in crate::descriptor) type CopyFn =
        unsafe extern "system" fn(*mut u8, *const u8, usize) -> *mut u8;

    pub(in crate::descriptor) fn writers(hooked: bool) -> Writers {
        use mangrove_loader::descriptor_sites::{COPY_128, CallSite, Hooked, SITES, Site, apply};
        let place = executable(0x10000);
        let site = SITES[0];
        // fn(offset: rcx, table: rdx, record: r8, scratch: r9): the window
        // with rcx the offset, rsi the table, rax the record, rdi what its
        // movzx reads.
        let mut store: Vec<u8> = vec![0x56, 0x57]; // push rsi ; push rdi
        store.extend(mov(6, 2)); // rsi = table
        store.extend(mov(0, 8)); // rax = record
        store.extend(mov(7, 9)); // rdi = scratch
        let store_window = 0x1000 + store.len();
        store.extend(site.bytes);
        store.extend([0x5f, 0x5e, 0xc5, 0xf8, 0x77, 0xc3]); // pop rdi ; pop rsi ; vzeroupper ; ret
        // fn(table: rcx, records: rdx, r15: r8) -> rcx as the window leaves it.
        let mut copy_128: Vec<u8> = vec![0x41, 0x57, 0x53, 0x56]; // push r15 ; push rbx ; push rsi
        copy_128.extend([0x48, 0x89, 0xcb, 0x4d, 0x89, 0xc7]); // mov rbx, rcx ; mov r15, r8
        copy_128.extend([0xc5, 0xfc, 0x10, 0x02, 0xc5, 0xfc, 0x10, 0x4a, 0x20]); // ymm0, ymm1 = [rdx], [rdx+20h]
        copy_128.extend([0xc5, 0xfc, 0x10, 0x52, 0x40, 0xc5, 0xfc, 0x10, 0x5a, 0x60]); // ymm2, ymm3
        let copy_window = 0x2000 + copy_128.len();
        copy_128.extend(COPY_128.bytes);
        copy_128.extend([
            0x48, 0x89, 0xc8, 0x5e, 0x5b, 0x41, 0x5f, 0xc5, 0xf8, 0x77, 0xc3,
        ]); // mov rax, rcx ; pops ; ret
        // fn(to: rcx, from: rdx, n: r8) through `mov rcx, rbx ; mov rdx, r12
        // ; mov r8, r14 ; call memcpy` (memcpy at 0x800).
        let mut call: Vec<u8> = vec![0x53, 0x41, 0x54, 0x41, 0x56, 0x48, 0x83, 0xec, 0x20]; // pushes ; sub rsp, 32
        call.extend([0x48, 0x89, 0xcb, 0x49, 0x89, 0xd4, 0x4d, 0x89, 0xc6]); // rbx, r12, r14 = rcx, rdx, r8
        let call_window = 0x3000 + call.len();
        let rel = (0x800i64 - (call_window as i64 + 9 + 5)) as i32;
        let mut call_bytes = vec![0x48, 0x89, 0xd9, 0x4c, 0x89, 0xe2, 0x4d, 0x89, 0xf0, 0xe8];
        call_bytes.extend(rel.to_le_bytes());
        call.extend(&call_bytes);
        call.extend([0x48, 0x83, 0xc4, 0x20, 0x41, 0x5e, 0x41, 0x5c, 0x5b, 0xc3]); // add rsp, 32 ; pops ; ret
        // SAFETY: fresh memory of ours, changed before it runs.
        unsafe {
            // The title's memcpy: a jump to ours (when not hooked).
            let thunk = (place + 0x800) as *mut u8;
            thunk.write(0x48);
            thunk.add(1).write(0xb8);
            std::ptr::copy_nonoverlapping(
                (title_memcpy as *const () as usize as u64)
                    .to_le_bytes()
                    .as_ptr(),
                thunk.add(2),
                8,
            );
            thunk.add(10).write(0xff);
            thunk.add(11).write(0xe0);
            std::ptr::copy_nonoverlapping(store.as_ptr(), (place + 0x1000) as *mut u8, store.len());
            std::ptr::copy_nonoverlapping(
                copy_128.as_ptr(),
                (place + 0x2000) as *mut u8,
                copy_128.len(),
            );
            std::ptr::copy_nonoverlapping(call.as_ptr(), (place + 0x3000) as *mut u8, call.len());
            if hooked {
                let call_bytes: &'static [u8] = Box::leak(call_bytes.into_boxed_slice());
                let hook =
                    crate::port_descriptors::title_copy_hook(title_memcpy as *const () as usize);
                let done = apply(
                    place,
                    0x10000,
                    crate::port_descriptors::marks_address(),
                    hook,
                    &[Site {
                        window: store_window as u32,
                        ..site
                    }],
                    &[CallSite {
                        window: call_window as u32,
                        call: 9,
                        bytes: call_bytes,
                    }],
                    &Site {
                        window: copy_window as u32,
                        ..COPY_128
                    },
                    0x800,
                );
                assert_eq!(done, [Hooked::Done; 3]);
            }
            Writers {
                store: std::mem::transmute::<usize, Store>(place + 0x1000),
                copy_128: std::mem::transmute::<usize, Copy128>(place + 0x2000),
                copy: std::mem::transmute::<usize, CopyFn>(place + 0x3000),
            }
        }
    }

    /// The exactness of the hooks: a placed view heap tracked by its pages
    /// (as without the switch) and one adopted (marked by the patched
    /// stores, the 128-byte copy, the title's `memcpy` call, the C runtime's
    /// copies, our calls), written alike, hold the same views slot for slot
    /// after each sync, across rounds that write, overwrite and clear
    /// records; the adopted heap's pages are not watched.
    #[test]
    fn marked_syncs_make_exactly_what_page_syncs_make() {
        let _one = crate::port_descriptors::tests::SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if crate::host::host().is_none() {
            eprintln!("skipped: no host GPU");
            return;
        }
        const COUNT: u32 = 4096; // two 64 KiB pages of slots
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: COUNT,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let bytes = COUNT as usize * 32;
        let pages = bytes / crate::watch::PAGE;
        let (tracked_at, told_at) = (
            crate::watch::tests::pool(pages),
            crate::watch::tests::pool(pages),
        );
        let (mut tracked, mut told) = (std::ptr::null(), std::ptr::null());
        assert_eq!(
            create(
                desc,
                Placement {
                    address: tracked_at as u64,
                    size: bytes as u64
                },
                &mut tracked
            ),
            S_OK
        );
        {
            let _on = crate::port_descriptors::tests::ModeFor::on();
            assert_eq!(
                create(
                    desc,
                    Placement {
                        address: told_at as u64,
                        size: bytes as u64
                    },
                    &mut told
                ),
                S_OK
            );
        }
        let owners = (Owned(tracked), Owned(told));
        assert!(heap(tracked).told.is_none() && heap(tracked).written.is_some());
        assert!(heap(told).told.is_some(), "adopted");
        assert!(heap(told).written.is_none(), "its pages not watched");
        let (Some(a), Some(b)) = (heap(tracked).host(), heap(told).host()) else {
            panic!("host heaps");
        };
        let plain = writers(false);
        let hooked = writers(true);
        // Records of ours: constant views over a buffer, made elsewhere.
        let buffer = crate::watch::tests::pool(1);
        let mut records = vec![[0u8; 32]; 64];
        for (k, r) in records.iter_mut().enumerate() {
            let address = buffer as u64 + 256 * k as u64;
            create_cbv(
                std::ptr::null(),
                &[address as u32, (address >> 32) as u32, 256, 0],
                r.as_mut_ptr() as u64,
            );
        }
        let other = [0x5au8; 32];
        let scratch = [0u8; 64];
        // `sync_heaps` is global: another test's sync may have taken pages or
        // marks of these heaps and be making their slots still; a difference
        // that stays is the heaps'.
        let compare = |round: usize| {
            for _ in 0..200 {
                sync_heaps();
                if (0..COUNT).all(|i| a.made_key(i) == b.made_key(i)) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let mut made = 0;
            for i in 0..COUNT {
                assert_eq!(a.made_key(i), b.made_key(i), "round {round}: slot {i}");
                made += usize::from(a.made(i));
            }
            made
        };
        let at = |base: usize, slot: u32| (base + slot as usize * 32) as *mut u8;
        compare(0);
        for round in 1..=4usize {
            let pick = |k: usize| &records[(k * 7 + round * 13) % records.len()];
            // SAFETY: the writers' arguments are slots of the two heaps and
            // our records; each writes 32 or 128 bytes there.
            unsafe {
                // Record stores: a table at a slot, the offset its window masks.
                for (k, &(table, offset)) in [
                    (10u32, 0x20u64),
                    (2040, 0x60),
                    (2047, 0x20),
                    (3000, 0x7fe0 / 4),
                ]
                .iter()
                .enumerate()
                {
                    let offset = offset & 0x7fe0;
                    (plain.store)(
                        offset,
                        at(tracked_at, table),
                        pick(k).as_ptr(),
                        scratch.as_ptr().cast_mut(),
                    );
                    (hooked.store)(
                        offset,
                        at(told_at, table),
                        pick(k).as_ptr(),
                        scratch.as_ptr().cast_mut(),
                    );
                }
                // 128-byte tables, one over the pages' boundary.
                let four: Vec<u8> = (0..4).flat_map(|k| *pick(10 + k)).collect();
                for table in [100u32 + round as u32, 2046] {
                    (plain.copy_128)(at(tracked_at, table), four.as_ptr(), 0);
                    (hooked.copy_128)(at(told_at, table), four.as_ptr(), 0);
                }
                // Tables of other sizes by the title's memcpy.
                let five: Vec<u8> = (0..5).flat_map(|k| *pick(20 + k)).collect();
                (plain.copy)(at(tracked_at, 500), five.as_ptr(), 5 * 32);
                (hooked.copy)(at(told_at, 500), five.as_ptr(), 5 * 32);
                // The C runtime's copies (`mangrove_hle`'s wrappers): a record,
                // other bytes over one, zeros over one.
                let zeros = [0u8; 32];
                for (base, told) in [(tracked_at, false), (told_at, true)] {
                    for (slot, src) in [
                        (700 + round as u32, pick(30).as_ptr()),
                        (701, other.as_ptr()),
                        (11, zeros.as_ptr()),
                    ] {
                        std::ptr::copy_nonoverlapping(src, at(base, slot), 32);
                        if told {
                            crate::port_descriptors::copied(at(base, slot) as usize, 32);
                        }
                    }
                }
            }
            // Our calls: a view made, and copied between slots.
            for base in [tracked_at, told_at] {
                let address = buffer as u64 + 4096 + 256 * round as u64;
                create_cbv(
                    std::ptr::null(),
                    &[address as u32, (address >> 32) as u32, 512, 0],
                    at(base, 1000) as u64,
                );
                copy_simple(
                    std::ptr::null(),
                    2,
                    at(base, 1500) as u64,
                    at(base, 10) as u64,
                    VIEWS_KIND,
                );
            }
            let made = compare(round);
            assert!(made > 10, "round {round}: views made ({made})");
        }
        drop(owners);
        assert!(!crate::port_descriptors::any(), "let go of with its heap");
        crate::watch::tests::free(tracked_at);
        crate::watch::tests::free(told_at);
        crate::watch::tests::free(buffer);
    }

    /// `MANGROVE_PREP_OVERLAP` (`crate::prep_overlap`): the adopted heap's
    /// marks taken by syncs on another thread, as `mangrove-prep-next` makes
    /// them while the title writes; each sync of the worker's after the
    /// writes finds every slot made from the last record written to it.
    #[test]
    fn marked_slots_synced_ahead_are_made_from_their_last_records() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let _one = crate::port_descriptors::tests::SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if crate::host::host().is_none() {
            eprintln!("skipped: no host GPU");
            return;
        }
        let _serial = crate::prep_overlap::test_serial();
        let _gate = crate::prep_overlap::test_gate();
        let _going = crate::prep_overlap::test_keep_going();
        const COUNT: u32 = 4096; // two 64 KiB pages of slots
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: COUNT,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let bytes = COUNT as usize * 32;
        let told_at = crate::watch::tests::pool(bytes / crate::watch::PAGE);
        let mut told = std::ptr::null();
        {
            let _on = crate::port_descriptors::tests::ModeFor::on();
            assert_eq!(
                create(
                    desc,
                    Placement {
                        address: told_at as u64,
                        size: bytes as u64
                    },
                    &mut told
                ),
                S_OK
            );
        }
        let owned = Owned(told);
        assert!(heap(told).told.is_some(), "adopted");
        let Some(host) = heap(told).host() else {
            panic!("host heap");
        };
        // Records of ours: constant views over a buffer, made elsewhere.
        let buffer = crate::watch::tests::pool(1);
        let mut records = vec![[0u8; 32]; 64];
        for (k, r) in records.iter_mut().enumerate() {
            let address = buffer as u64 + 256 * k as u64;
            create_cbv(
                std::ptr::null(),
                &[address as u32, (address >> 32) as u32, 256, 0],
                r.as_mut_ptr() as u64,
            );
        }
        records.push([0; 32]);
        let key = |rec: &[u8; 32]| {
            let word = |i: usize| {
                u64::from(u32::from_le_bytes(
                    rec[4 * i..4 * i + 4].try_into().unwrap(),
                ))
            };
            word(2) << 32 | word(1)
        };
        let done = AtomicBool::new(false);
        let mut seed = 0x9e37_79b9_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let ahead = std::thread::scope(|s| {
            let ahead = s.spawn(|| {
                let mut n = 0u64;
                while !done.load(Ordering::Acquire) {
                    n += u64::from(crate::prep_overlap::sync_once());
                    std::thread::yield_now();
                }
                n
            });
            for round in 0..200 {
                let mut last = std::collections::HashMap::new();
                for _ in 0..1 + next() % 64 {
                    let i = (next() % COUNT as usize) as u32;
                    let rec = &records[next() % records.len()];
                    let at = told_at + i as usize * 32;
                    // SAFETY: slot `i` of the adopted heap's memory, ours
                    // (not guarded: the copies mark what they wrote).
                    unsafe { std::ptr::copy_nonoverlapping(rec.as_ptr(), at as *mut u8, 32) };
                    crate::port_descriptors::copied(at, 32);
                    last.insert(i, key(rec));
                }
                sync_heaps();
                for (&i, &k) in &last {
                    assert_eq!(
                        host.made_key(i),
                        Some(k),
                        "round {round}: slot {i} made from its last record"
                    );
                }
            }
            done.store(true, Ordering::Release);
            ahead.join().unwrap()
        });
        assert!(ahead > 0, "syncs ran ahead");
        drop(owned);
        assert!(!crate::port_descriptors::any(), "let go of with its heap");
        crate::watch::tests::free(told_at);
        crate::watch::tests::free(buffer);
    }
}
