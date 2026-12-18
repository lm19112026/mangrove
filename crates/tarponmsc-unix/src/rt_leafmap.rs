//! The reflection hit map on the GPU: fills the flat leaf table of `tarpon_shader::rtrefl` from a
//! bottom-level structure the GPU builder wrote into title memory. One thread per leaf slot reads the leaf's
//! `+48` (geometry word), `+52`/`+56` (primitives) and `+60` (id word) through the host's [`Segments`] and
//! writes the leaf pointer at `prim_base[geometry] + primitive` of the table, exactly as
//! `LeafDirectory::scan` does on the CPU (the reference the tests compare against). Nothing is traversed.
//!
//! Safety: every title address goes through the segment resolver (a range not wholly inside one segment is
//! refused, never read); a header that is not a triangle structure, a leaf count above the caller's bound, a
//! leaf naming a geometry or primitive the descriptor does not have, or two leaves for one triangle only set
//! bits of `status` (the table is then not to be used), never write outside the table.

use std::ffi::c_void;
use std::time::Duration;

use crate::objc::Id;
use crate::rt::{Pending, RtError, as_bytes, nsstring, release_all, shared_buffer};
use crate::rt_gather::{COMMON, Segments, dispatch2d, use_arena};

/// `status` bits.
pub mod status {
    /// The header does not resolve.
    pub const HEADER_UNRESOLVED: u32 = 1;
    /// Not a triangle structure, leaves not at 64, or more leaves than the caller's bound.
    pub const HEADER_BAD: u32 = 2;
    /// A leaf slot does not resolve.
    pub const LEAF_UNRESOLVED: u32 = 4;
    /// A leaf names a geometry or primitive outside the descriptor's counts.
    pub const OUT_OF_RANGE: u32 = 8;
    /// Two leaves claim the same (geometry, primitive).
    pub const DUPLICATE: u32 = 16;
}

/// A leaf directory whose buffers are made and whose dispatches are not yet encoded
/// ([`LeafArena::prepare_blas`]).
pub struct BlasPrep {
    seg_buf: Id,
    fill: Id,
    first_buf: Id,
    geo_buf: Id,
    par_buf: Id,
    status: Id,
    holds: Vec<Id>,
    words: u32,
    max_leaves: u32,
}

/// No leaf for this entry.
pub const NO_LEAF: u32 = u32::MAX;

const KERNELS: &str = r#"
kernel void leaf_fill(device atomic_uint *table [[buffer(0)]], constant uint *p [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p[0]) atomic_store_explicit(&table[i], 0xFFFFFFFFu, memory_order_relaxed);
}
// p: blas va lo, hi, max leaves, geometry count, table length. geoms: (base, count) per geometry.
kernel void leaf_table(constant uint *segs [[buffer(0)]], constant uint *p [[buffer(1)]],
                       constant uint *geoms [[buffer(2)]], device atomic_uint *table [[buffer(3)]],
                       device atomic_uint *status [[buffer(4)]], uint k [[thread_position_in_grid]]) {
    ulong va = u64(p[0], p[1]);
    ulong h = resolve(segs, va, 64);
    if (h == 0) { if (k == 0) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed); return; }
    device const uchar *hp = (device const uchar *)h;
    uint flags = rd32(hp), leaves = rd32(hp + 12), first = rd32(hp + 52);
    if ((flags & 0x80000000u) == 0 || first != 64 || leaves > p[2]) {
        if (k == 0) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    if (k >= leaves) return;
    ulong a = resolve(segs, va + 64 + (ulong)k * 64, 64);
    if (a == 0) { atomic_fetch_or_explicit(status, 4u, memory_order_relaxed); return; }
    device const uchar *n = (device const uchar *)a;
    uint word = rd32(n + 48), p0 = rd32(n + 52), p1 = rd32(n + 56), ids = rd32(n + 60);
    if (ids == 0 || p0 == 0xFFFFFFFFu) return;
    uint g = word >> 8;
    uint ptr = (64u + k * 64u) / 8u;
    for (uint t = 0; t < 2; t++) {
        uint prim = t == 0 ? p0 : p1;
        if (t == 1 && ((word & 128u) == 0 || p1 == 0xFFFFFFFFu)) break;
        if (g >= p[3] || prim >= geoms[g * 2 + 1]) { atomic_fetch_or_explicit(status, 8u, memory_order_relaxed); continue; }
        uint at = geoms[g * 2] + prim;
        if (at >= p[4]) { atomic_fetch_or_explicit(status, 8u, memory_order_relaxed); continue; }
        uint old = atomic_exchange_explicit(&table[at], ptr | t, memory_order_relaxed);
        if (old != 0xFFFFFFFFu) atomic_fetch_or_explicit(status, 16u, memory_order_relaxed);
    }
}
"#;

const ARENA_KERNELS: &str = r#"
// A directory's first words: one per geometry of the Metal structure, the word offset of that geometry's entries
// (`firsts`, absolute); then the entries, empty.
kernel void dir_fill(device atomic_uint *arena [[buffer(0)]], constant uint *p [[buffer(1)]],
                     constant uint *firsts [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    // p: directory start, Metal geometry count, total words.
    if (i >= p[2]) return;
    uint v = i < p[1] ? firsts[i] : 0xFFFFFFFFu;
    atomic_store_explicit(&arena[p[0] + i], v, memory_order_relaxed);
}
// One thread an instance: the word offset of its bottom level's directory (0: unknown bottom level).
// p: instances va lo, hi, count, region base word, map count. map: (va lo, va hi, directory) per bottom level, sorted.
kernel void instance_dirs(constant uint *segs [[buffer(0)]], constant uint *p [[buffer(1)]],
                          constant uint *map [[buffer(2)]], device atomic_uint *arena [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p[2]) return;
    ulong a = resolve(segs, u64(p[0], p[1]) + (ulong)i * 64, 64);
    uint d = 0;
    if (a != 0) {
        ulong blas = u64(rd32((device const uchar *)a + 56), rd32((device const uchar *)a + 60));
        uint lo = 0, hi = p[4];
        while (lo < hi) {
            uint mid = (lo + hi) / 2;
            if (u64(map[mid * 3], map[mid * 3 + 1]) < blas) lo = mid + 1; else hi = mid;
        }
        if (lo < p[4] && u64(map[lo * 3], map[lo * 3 + 1]) == blas) d = map[lo * 3 + 2];
    }
    atomic_store_explicit(&arena[p[3] + i], d, memory_order_relaxed);
}
// A buffer-view heap entry (address, 0, size) at each slot.
kernel void bind_leaf(constant ulong *slots [[buffer(0)]], constant ulong *entry [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    device ulong *e = (device ulong *)slots[i];
    e[0] = entry[0]; e[1] = 0; e[2] = entry[1];
}
"#;

pub struct LeafPipelines {
    fill: Id,
    table: Id,
    dir_fill: Id,
    instance_dirs: Id,
    bind: Id,
}

impl LeafPipelines {
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn new(device: Id) -> Result<Self, RtError> {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let c = std::ffi::CString::new(format!("{COMMON}{KERNELS}{ARENA_KERNELS}"))
                .map_err(|_| RtError::Failed("source".into()))?;
            let mut error: Id = std::ptr::null_mut();
            let lib = send!(device, c"newLibraryWithSource:options:error:",
                nsstring(&c) => Id, std::ptr::null_mut::<c_void>() => Id, &raw mut error => *mut Id; -> Id);
            if lib.is_null() {
                return Err(RtError::Failed("leaf map kernels do not compile".into()));
            }
            let mut make = |name: &std::ffi::CStr| -> Result<Id, RtError> {
                let f = send!(lib, c"newFunctionWithName:", nsstring(name) => Id; -> Id);
                let p = send!(device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
                if p.is_null() {
                    Err(RtError::Failed(format!("pipeline {name:?}")))
                } else {
                    Ok(p)
                }
            };
            Ok(Self {
                fill: make(c"leaf_fill")?,
                table: make(c"leaf_table")?,
                dir_fill: make(c"dir_fill")?,
                instance_dirs: make(c"instance_dirs")?,
                bind: make(c"bind_leaf")?,
            })
        }
    }
}

/// The filled table and what it was made from.
pub struct LeafMap {
    /// u32 per (geometry, primitive): leaf pointer relative to the structure's base, or [`NO_LEAF`].
    pub table: Id,
    pub status: Id,
    /// Each geometry's first entry.
    pub base: Vec<u32>,
    pub len: u32,
}

impl Drop for LeafMap {
    fn drop(&mut self) {
        // SAFETY: buffers we made.
        unsafe { release_all(&[self.table, self.status]) }
    }
}

impl LeafMap {
    /// The table's entries and the status word (after the command buffer completed).
    ///
    /// # Safety
    /// The table was filled by a completed command buffer.
    pub unsafe fn read(&self) -> (Vec<u32>, u32) {
        // SAFETY: shared buffers of the sizes made in `leaf_table`.
        unsafe {
            let t = send!(self.table, c"contents"; -> *const u32);
            let s = send!(self.status, c"contents"; -> *const u32);
            (
                std::slice::from_raw_parts(t, self.len as usize).to_vec(),
                *s,
            )
        }
    }
}

/// Fills the leaf table of the bottom-level structure at title address `blas_va`, which holds at most
/// `max_leaves` leaves (the title's prebuild bound), for geometries with `prim_counts` primitives.
///
/// # Safety
/// `device`, `queue` live; `arena` holds the buffers `segments` points into.
#[allow(clippy::too_many_arguments)]
pub unsafe fn leaf_table(
    p: &LeafPipelines,
    device: Id,
    queue: Id,
    segments: &Segments,
    arena: &[Id],
    blas_va: u64,
    max_leaves: u32,
    prim_counts: &[u32],
    budget: Duration,
) -> Result<LeafMap, RtError> {
    let mut base = Vec::with_capacity(prim_counts.len());
    let mut len = 0u32;
    for c in prim_counts {
        base.push(len);
        len = len
            .checked_add(*c)
            .filter(|&l| l <= 1 << 28)
            .ok_or_else(|| RtError::Unsupported("leaf table too large".into()))?;
    }
    if len == 0 || max_leaves == 0 {
        return Err(RtError::Unsupported("empty leaf table".into()));
    }
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let seg_buf = shared_buffer(device, as_bytes(&segments.words()));
        let params = [
            blas_va as u32,
            (blas_va >> 32) as u32,
            max_leaves,
            prim_counts.len() as u32,
            len,
        ];
        let par_buf = shared_buffer(device, as_bytes(&params));
        let geoms: Vec<u32> = base
            .iter()
            .zip(prim_counts)
            .flat_map(|(b, c)| [*b, *c])
            .collect();
        let geo_buf = shared_buffer(device, as_bytes(&geoms));
        let fill_buf = shared_buffer(device, as_bytes(&[len]));
        let table = send!(device, c"newBufferWithLength:options:", u64::from(len) * 4 => u64, 0u64 => u64; -> Id);
        let status = shared_buffer(device, as_bytes(&[0u32]));
        let all = [seg_buf, par_buf, geo_buf, fill_buf, table, status];
        if all.iter().any(|b| b.is_null()) {
            release_all(&all);
            return Err(RtError::Failed("leaf map buffers not made".into()));
        }
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
        send!(enc, c"setBuffer:offset:atIndex:", table => Id, 0u64 => u64, 0u64 => u64; -> ());
        send!(enc, c"setBuffer:offset:atIndex:", fill_buf => Id, 0u64 => u64, 1u64 => u64; -> ());
        dispatch2d(enc, p.fill, u64::from(len), 1);
        // The fill must land before the scatter: a barrier on the buffers.
        send!(enc, c"memoryBarrierWithScope:", 1u64 => u64; -> ());
        for (i, b) in [seg_buf, par_buf, geo_buf, table, status]
            .into_iter()
            .enumerate()
        {
            send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, i as u64 => u64; -> ());
        }
        use_arena(enc, arena);
        dispatch2d(enc, p.table, u64::from(max_leaves), 1);
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![seg_buf, par_buf, geo_buf, fill_buf],
            finished: false,
        };
        if let Err(e) = pending.wait("leaf map", budget) {
            return Err(e);
        }
        Ok(LeafMap {
            table,
            status,
            base,
            len,
        })
    }
}

// ------------------------------------------------------------------ the arena the candidate loop reads

/// The contract with the translated programs (`tarpon_shader::rtslots`): per top-level slot the instance words
/// `slot * INSTANCE_CAP + instance`, then the key directory, then the bottom-level directories.
pub use tarpon_shader::rtslots::{DIR_BASE, INSTANCE_CAP, KEYS_BASE, SLOTS as TLAS_SLOTS};
/// Words of the arena (146 MiB; shared memory, pages are touched as they are used).
pub const ARENA_WORDS: u32 = DIR_BASE + tarpon_shader::rtslots::DIR_WORDS;
/// Words of the buffer: the arena, then the read counters (`rtslots::COUNT_BASE`).
const BUFFER_WORDS: u32 = tarpon_shader::rtslots::ARENA_TOTAL_WORDS;

struct Flight {
    cmdbuf: Id,
    holds: Vec<Id>,
    status: Id,
    since: std::time::Instant,
    /// The pre-encode (its command buffer's handle) this flight belongs to until it is adopted, 0: none.
    spec: u64,
}

/// The one table the candidate loop reads (`emit::LEAF_TABLE_VIEW`): instance words, then the bottom levels'
/// directories (bump allocated; a rebuild with the same shape reuses its place; when it is full ray
/// tracing's leaf table is off and `encode_*` fail, which the caller turns into the fallback).
pub struct LeafArena {
    pipes: LeafPipelines,
    buffer: Id,
    /// The directories, the next free word and the key table (the host's own copy of the key directory:
    /// slot -> key of the structures whose key was written); journaled.
    book: crate::rt_journal::LeafBook,
    flights: Vec<Flight>,
    /// Status bits seen on completed tables (or'ed), for the log.
    pub seen: u32,
    /// The undo lists of the outstanding pre-encodes (by command buffer).
    spec_undo: Vec<(u64, crate::rt_journal::LeafUndos)>,
}

// SAFETY: Metal objects used under the caller's lock.
unsafe impl Send for LeafArena {}

impl LeafArena {
    pub(crate) fn book(&self) -> &crate::rt_journal::LeafBook {
        &self.book
    }

    /// Test view: the arena's words from 0 to the end of the directories written so far (after every command
    /// buffer that wrote them completed).
    #[cfg(test)]
    pub(crate) unsafe fn words_so_far(&self) -> Vec<u32> {
        // SAFETY: the arena buffer is shared memory of ARENA_WORDS words.
        unsafe {
            let p = send!(self.buffer, c"contents"; -> *const u32);
            std::slice::from_raw_parts(p, self.book.next() as usize).to_vec()
        }
    }

    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn new(device: Id) -> Result<Self, RtError> {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let pipes = LeafPipelines::new(device)?;
            let buffer = send!(device, c"newBufferWithLength:options:", u64::from(BUFFER_WORDS) * 4 => u64, 0u64 => u64; -> Id);
            if buffer.is_null() {
                return Err(RtError::Failed("leaf arena not made".into()));
            }
            let mut book = crate::rt_journal::LeafBook::new(DIR_BASE, TLAS_SLOTS as usize);
            if crate::rt_journal::recording() != 0 {
                book.begin();
            }
            Ok(Self { pipes, buffer, book, flights: Vec::new(), seen: 0, spec_undo: Vec::new() })
        }
    }

    /// The buffer's GPU address and size in bytes (the heap entry's content), and the buffer to make resident.
    ///
    /// # Safety
    /// The arena is live.
    pub unsafe fn binding(&self) -> (u64, u64, Id) {
        // SAFETY: gpuAddress of our live buffer.
        (
            unsafe { send!(self.buffer, c"gpuAddress"; -> u64) },
            u64::from(BUFFER_WORDS) * 4,
            self.buffer,
        )
    }

    /// The structures the translated candidate loop marked read (`TARPON_RT_READ_COUNT`): the bottom levels'
    /// destinations (through their directories' hashed counter words) and the top-level slots.
    ///
    /// # Safety
    /// The arena is live (shared memory the GPU writes: a plain read of words that only go from 0 to 1).
    pub unsafe fn read_marks(&self) -> (Vec<u64>, Vec<u32>) {
        use tarpon_shader::rtslots::{COUNT_BASE, COUNT_SLOTS_BASE, count_index};
        // SAFETY: the buffer holds BUFFER_WORDS words.
        unsafe {
            let words = send!(self.buffer, c"contents"; -> *const u32);
            let blas = self
                .book
                .dirs()
                .iter()
                .filter(|(_, (d, _))| {
                    words.add((COUNT_BASE + count_index(*d)) as usize).read_volatile() != 0
                })
                .map(|(va, _)| *va)
                .collect();
            let slots = (0..TLAS_SLOTS)
                .filter(|s| words.add((COUNT_SLOTS_BASE + s) as usize).read_volatile() != 0)
                .collect();
            (blas, slots)
        }
    }

    /// The slot holding `key`, if any structure with that key has been placed.
    pub fn slot_of_key(&self, key: u32) -> Option<u32> {
        self.book.slot_of_key(key)
    }

    /// Bottom levels that have a directory.
    pub fn directories(&self) -> usize {
        self.book.dirs().len()
    }

    /// Frees what completed command buffers held and or's their statuses; false once one failed.
    ///
    /// # Safety
    /// Our flights.
    pub unsafe fn sweep(&mut self) -> bool {
        let mut ok = true;
        let mut i = 0;
        // SAFETY: our retained command buffers and holds.
        unsafe {
            while i < self.flights.len() {
                let st = send!(self.flights[i].cmdbuf, c"status"; -> u64);
                if st == 4 || st == 5 {
                    let f = self.flights.swap_remove(i);
                    if st == 5 {
                        ok = false; // leaked: the GPU may still use them
                    } else {
                        let c = send!(f.status, c"contents"; -> *const u32);
                        self.seen |= *c;
                        release_all(&f.holds);
                        release_all(&[f.status]);
                    }
                    send!(f.cmdbuf, c"release"; -> ());
                    continue;
                }
                if crate::rt_journal::overdue(self.flights[i].spec != 0, self.flights[i].since, Duration::from_secs(5)) {
                    ok = false;
                }
                i += 1;
            }
        }
        ok
    }

    unsafe fn flight(&mut self, cmdbuf: Id, holds: Vec<Id>, status: Id) {
        // SAFETY: retain a command buffer we keep until it completes.
        unsafe {
            send!(cmdbuf, c"retain"; -> Id);
        }
        self.flights.push(Flight {
            cmdbuf,
            holds,
            status,
            since: std::time::Instant::now(),
            spec: crate::rt_journal::recording(),
        });
    }

    /// A pre-encode starts being recorded.
    pub fn begin_spec(&mut self) {
        self.book.begin();
    }

    /// The recorded pre-encode `id` ended.
    pub fn end_spec(&mut self, id: u64) {
        let u = self.book.end();
        self.spec_undo.push((id, u));
    }

    /// The pre-encode `id` stands: its flights count against the timeout from now.
    pub fn adopt(&mut self, id: u64) {
        self.spec_undo.retain(|(i, _)| *i != id);
        for f in self.flights.iter_mut().filter(|f| f.spec == id) {
            f.spec = 0;
            f.since = std::time::Instant::now();
        }
    }

    /// The pre-encode `id` is dropped (never committed): its flights go, newest first, and the book and the
    /// key words of the buffer are what they were.
    ///
    /// # Safety
    /// Our flights; the command buffers were never committed; the arena buffer is live.
    pub unsafe fn abort(&mut self, id: u64) {
        let mut i = self.flights.len();
        while i > 0 {
            i -= 1;
            if self.flights[i].spec != id {
                continue;
            }
            let f = self.flights.remove(i);
            // SAFETY: the retain this flight took and its buffers; nothing ran.
            unsafe {
                send!(f.cmdbuf, c"release"; -> ());
                release_all(&f.holds);
                release_all(&[f.status]);
            }
        }
        let Some(k) = self.spec_undo.iter().position(|(i, _)| *i == id) else {
            return;
        };
        let (_, undos) = self.spec_undo.remove(k);
        for (slot, key) in self.book.undo(undos) {
            // SAFETY: the arena buffer is shared memory of ARENA_WORDS words.
            unsafe {
                let at = (send!(self.buffer, c"contents"; -> *mut u32))
                    .add(tarpon_shader::rtslots::key_word(slot) as usize);
                at.write_volatile(key);
            }
        }
    }

    /// Releases the buffers of a prepared directory that will not be encoded.
    ///
    /// # Safety
    /// `p` was made by [`Self::prepare_blas`] and nothing used it.
    pub unsafe fn drop_prepared(p: BlasPrep) {
        // SAFETY: by the caller.
        unsafe {
            release_all(&p.holds);
            release_all(&[p.status]);
        }
    }

    /// The buffers and the arena slice of the directory of the bottom level at `blas_va` (at most `max_leaves`
    /// leaves; `prim_counts` primitives per title geometry), not yet encoded.
    ///
    /// # Safety
    /// `device` live.
    pub unsafe fn prepare_blas(
        &mut self,
        device: Id,
        segments: &Segments,
        blas_va: u64,
        max_leaves: u32,
        prim_counts: &[u32],
    ) -> Result<BlasPrep, RtError> {
        // `prim_counts` are per TITLE geometry index; the Metal structure holds only the geometries with
        // triangles, in order, so its geometry ids count those (`firsts[i]` is the i-th such geometry's entries).
        let g = prim_counts.iter().filter(|&&c| c > 0).count() as u32;
        let total: u64 = prim_counts.iter().map(|&c| u64::from(c)).sum();
        let words = u64::from(g) + total;
        if g == 0 || max_leaves == 0 || words > 1 << 26 || prim_counts.len() > 1 << 16 {
            return Err(RtError::Unsupported("leaf directory shape".into()));
        }
        let words = words as u32;
        let d = self
            .book
            .directory(blas_va, words, ARENA_WORDS)
            .ok_or_else(|| RtError::Unsupported("leaf arena full".into()))?;
        // SAFETY: Metal calls with their methods' signatures on live objects.
        unsafe {
            let mut base = d + g;
            let mut geoms = Vec::with_capacity(prim_counts.len() * 2);
            let mut firsts = Vec::with_capacity(g as usize);
            for c in prim_counts {
                geoms.extend_from_slice(&[base, *c]);
                if *c > 0 {
                    firsts.push(base);
                }
                base += *c;
            }
            let seg_buf = shared_buffer(device, as_bytes(&segments.words()));
            let fill = shared_buffer(device, as_bytes(&[d, g, words]));
            let first_buf = shared_buffer(device, as_bytes(&firsts));
            let geo_buf = shared_buffer(device, as_bytes(&geoms));
            let params = [
                blas_va as u32,
                (blas_va >> 32) as u32,
                max_leaves,
                prim_counts.len() as u32,
                ARENA_WORDS,
            ];
            let par_buf = shared_buffer(device, as_bytes(&params));
            let status = shared_buffer(device, as_bytes(&[0u32]));
            let holds = vec![seg_buf, fill, geo_buf, par_buf, first_buf];
            if holds.iter().chain([&status]).any(|b| b.is_null()) {
                release_all(&holds);
                release_all(&[status]);
                return Err(RtError::Failed("leaf directory buffers not made".into()));
            }
            Ok(BlasPrep {
                seg_buf,
                fill,
                first_buf,
                geo_buf,
                par_buf,
                status,
                holds,
                words,
                max_leaves,
            })
        }
    }

    /// The two dispatches of a prepared directory into an open compute encoder.
    ///
    /// # Safety
    /// `enc` is an open compute encoder (after the caller's fence wait; the caller updates the fence); the
    /// arena buffers were declared to it.
    pub unsafe fn encode_prepared(&self, enc: Id, p: &BlasPrep) {
        // SAFETY: Metal calls with their methods' signatures on live objects.
        unsafe {
            send!(enc, c"setBuffer:offset:atIndex:", self.buffer => Id, 0u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", p.fill => Id, 0u64 => u64, 1u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", p.first_buf => Id, 0u64 => u64, 2u64 => u64; -> ());
            dispatch2d(enc, self.pipes.dir_fill, u64::from(p.words), 1);
            send!(enc, c"memoryBarrierWithScope:", 1u64 => u64; -> ());
            for (i, b) in [p.seg_buf, p.par_buf, p.geo_buf, self.buffer, p.status]
                .into_iter()
                .enumerate()
            {
                send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, i as u64 => u64; -> ());
            }
            dispatch2d(enc, self.pipes.table, u64::from(p.max_leaves), 1);
        }
    }

    /// Encodes into `cmdbuf` (no encoder open) the directory of the bottom level at `blas_va` (at most
    /// `max_leaves` leaves; `prim_counts` primitives per geometry), behind `fence`. Nothing waits.
    ///
    /// # Safety
    /// `device`, `cmdbuf` live; `arena_bufs` hold the buffers `segments` points into.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_blas(
        &mut self,
        device: Id,
        cmdbuf: Id,
        fence: Id,
        segments: &Segments,
        arena_bufs: &[Id],
        blas_va: u64,
        max_leaves: u32,
        prim_counts: &[u32],
    ) -> Result<(), RtError> {
        // SAFETY: as the contract above.
        unsafe {
            let p = self.prepare_blas(device, segments, blas_va, max_leaves, prim_counts)?;
            let enc = crate::rt_stage::compute(cmdbuf, "leaf directory");
            crate::rt_gather::fence_wait(enc, fence);
            use_arena(enc, arena_bufs);
            self.encode_prepared(enc, &p);
            crate::rt_gather::fence_update(enc, fence);
            send!(enc, c"endEncoding"; -> ());
            self.flight(cmdbuf, p.holds, p.status);
        }
        Ok(())
    }

    /// The directories of several bottom levels of one command buffer in ONE compute encoder.
    ///
    /// # Safety
    /// As [`Self::encode_blas`]; `arena_bufs` holds the union of the buffers the segments point into.
    pub unsafe fn encode_blas_many(
        &mut self,
        cmdbuf: Id,
        fence: Id,
        arena_bufs: &[Id],
        preps: Vec<BlasPrep>,
    ) {
        if preps.is_empty() {
            return;
        }
        // SAFETY: as the contract above.
        unsafe {
            let enc = crate::rt_stage::compute(cmdbuf, "leaf directories");
            crate::rt_gather::fence_wait(enc, fence);
            use_arena(enc, arena_bufs);
            for p in &preps {
                self.encode_prepared(enc, p);
            }
            crate::rt_gather::fence_update(enc, fence);
            send!(enc, c"endEncoding"; -> ());
            for p in preps {
                self.flight(cmdbuf, p.holds, p.status);
            }
        }
    }

    /// Encodes the instance words of the top level whose description array is at `instances_va` (`count`
    /// instances, `tlas_slot` its `tlas_slot_index`), and, with `slots`, the heap entries that bind the table.
    ///
    /// # Safety
    /// As [`Self::encode_blas`]; `slots` are GPU addresses of live heap entries.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_instances(
        &mut self,
        device: Id,
        cmdbuf: Id,
        fence: Id,
        segments: &Segments,
        arena_bufs: &[Id],
        instances_va: u64,
        count: u32,
        tlas_slot: u32,
        key: u32,
        slots: &[u64],
        kept_map: bool,
    ) -> Result<(), RtError> {
        // `count` 0: only the table's heap binding (before any structure exists).
        if count > INSTANCE_CAP || (count > 0 && tlas_slot >= TLAS_SLOTS) {
            return Err(RtError::Unsupported(format!(
                "{count} instances in slot {tlas_slot}"
            )));
        }
        // The key word of the slot, before anything uses the slot (it never changes once set: `rtslots`).
        // SAFETY: the arena buffer is shared memory of ARENA_WORDS words.
        if count > 0 {
            unsafe {
                let at = (send!(self.buffer, c"contents"; -> *mut u32))
                    .add(tarpon_shader::rtslots::key_word(tlas_slot) as usize);
                let have = self.book.key(tlas_slot);
                if key == 0
                    || (have != 0 && have != key && !tarpon_shader::rtslots::resolve_by_hash())
                {
                    return Err(RtError::Failed(format!(
                        "slot {tlas_slot} holds key {have:#x}, not {key:#x}"
                    )));
                }
                self.book.set_key(tlas_slot, key);
                at.write_volatile(key);
            }
        }
        // `TARPON_RT_LEAF_KEPT_MAP`: the persistent table (the same words, sorted by address), not a rebuild.
        let (map_len, words) = if kept_map {
            let m = self.book.dmap_enable();
            (m.len(), Vec::new())
        } else {
            let mut map: Vec<(u64, u32)> = self.book.dirs().iter().map(|(va, (d, _))| (*va, *d)).collect();
            map.sort_unstable();
            let mut words = Vec::with_capacity(map.len() * 3 + 3);
            for (va, d) in &map {
                words.extend_from_slice(&[*va as u32, (*va >> 32) as u32, *d]);
            }
            (map.len(), words)
        };
        // SAFETY: Metal calls with their methods' signatures on live objects.
        unsafe {
            let seg_buf = shared_buffer(device, as_bytes(&segments.words()));
            let map_buf = if kept_map {
                self.book.dmap_enable().buffer_retained(device)
            } else {
                shared_buffer(device, as_bytes(&words))
            };
            #[cfg(test)]
            crate::rt_gather::capture_dir_map(map_buf, map_len * 3);
            let params = [
                instances_va as u32,
                (instances_va >> 32) as u32,
                count,
                tlas_slot * INSTANCE_CAP,
                map_len as u32,
            ];
            let par_buf = shared_buffer(device, as_bytes(&params));
            let status = shared_buffer(device, as_bytes(&[0u32]));
            let mut holds = vec![seg_buf, map_buf, par_buf];
            let slot_buf = if slots.is_empty() {
                std::ptr::null_mut()
            } else {
                shared_buffer(device, as_bytes(slots))
            };
            let entry = shared_buffer(device, as_bytes(&[self.binding().0, self.binding().1]));
            holds.push(entry);
            if !slot_buf.is_null() {
                holds.push(slot_buf);
            }
            if holds.iter().chain([&status]).any(|b| b.is_null()) {
                release_all(&holds);
                release_all(&[status]);
                return Err(RtError::Failed("instance word buffers not made".into()));
            }
            let enc = crate::rt_stage::compute(cmdbuf, "instance words");
            crate::rt_gather::fence_wait(enc, fence);
            for (i, b) in [seg_buf, par_buf, map_buf, self.buffer]
                .into_iter()
                .enumerate()
            {
                send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, i as u64 => u64; -> ());
            }
            // Buffer indices of the kernel: segs 0, params 1, map 2, arena 3.
            use_arena(enc, arena_bufs);
            if count > 0 {
                dispatch2d(enc, self.pipes.instance_dirs, u64::from(count), 1);
            }
            crate::rt_gather::fence_update(enc, fence);
            send!(enc, c"endEncoding"; -> ());
            if !slot_buf.is_null() {
                let enc = crate::rt_stage::compute(cmdbuf, "instance heap entry");
                crate::rt_gather::fence_wait(enc, fence);
                send!(enc, c"setBuffer:offset:atIndex:", slot_buf => Id, 0u64 => u64, 0u64 => u64; -> ());
                send!(enc, c"setBuffer:offset:atIndex:", entry => Id, 0u64 => u64, 1u64 => u64; -> ());
                dispatch2d(enc, self.pipes.bind, slots.len() as u64, 1);
                crate::rt_gather::fence_update(enc, fence);
                send!(enc, c"endEncoding"; -> ());
            }
            self.flight(cmdbuf, holds, status);
        }
        Ok(())
    }
}
