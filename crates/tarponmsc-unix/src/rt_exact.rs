//! The exact AMD-format BVH at the title's own structure addresses, written by `rt_gpubuild` behind the Metal
//! builds (`TARPON_RT_EXACT_BVH=1`, which also needs the ray-query path). Nothing traverses these bytes: Metal's
//! structures do; the title's code only READS leaf and instance nodes at hit decode, at the pointers
//! `tarpon_shader::rtrefl` maps Metal's hits to. Refits are used where the title asks for updates and the
//! triangle count still matches; any other update is a full build at the same place (a stale tree is never left).
//!
//! Every dispatch is encoded into the title's own command buffer behind its fence; nothing waits. Scratch comes
//! from a pool by size class and returns to it when the command buffer completed. Every store is bounded by the
//! destination size the title's prebuild answer gave (the builder refuses below its bound).

use std::collections::HashMap;
use std::time::Duration;

use tarpon_shader::rtbvh::Format;

use crate::objc::Id;
use crate::rt::{RtError, release_all};
use crate::rt_gather::{GatherJob, Segments};
use crate::rt_gpubuild::{
    TopReq, BuildItem, BuilderScratch, Dest, Encoded as BuildEncoded, Flat, FlattenIn, GpuBuilder, Layout,
    RefitItem, Sidecar,
};

/// The most builds (or refits) of one grouped exact call.
pub const MAX_GROUP_ITEMS: u32 = 64;
/// The most triangles one grouped exact call takes together (scratch is about 330 bytes a triangle).
pub const MAX_GROUP_TRIANGLES: u64 = 1 << 19;

/// The most triangles one exact build takes (the scratch pool is sized by the largest).
pub const MAX_EXACT_TRIANGLES: u64 = 1 << 21;

struct Flight {
    cmdbuf: Id,
    scratch: Option<(u32, bool, BuilderScratch)>,
    _flat: Vec<Flat>,
    _enc: Option<BuildEncoded>,
    _sidecars: Vec<Sidecar>,
    /// The sidecar each destination had before this flight's build replaced it (None: none), to put back if
    /// the flight is aborted; dropped with the flight otherwise (a refit encoded earlier may still read it).
    displaced: Vec<(u64, Option<Sidecar>)>,
    holds: Vec<Id>,
    since: std::time::Instant,
    /// The pre-encode (its command buffer's handle) this flight belongs to until it is adopted, 0: none.
    spec: u64,
}

/// Counts for the log line.
#[derive(Default, Debug, Clone, Copy)]
pub struct Tally {
    pub builds: u64,
    pub refits: u64,
    pub tops: u64,
    pub rebuilt_for_update: u64,
    pub skipped_small_dest: u64,
    pub skipped_big: u64,
    pub triangles: u64,
    pub scratch_made: u64,
}

/// One bottom-level request of a group ([`Exact::encode_bottoms`]).
pub struct BottomItem<'a> {
    pub dest: u64,
    pub dest_size: u64,
    pub update: bool,
    pub jobs: &'a [GatherJob],
    pub places: &'a [(u32, u32)],
    pub geometry: &'a [u32],
    pub vertices: Id,
    pub indices: Id,
    pub transforms: Id,
    /// The destination's buffer and offset in the request's arena.
    pub target: Dest,
}

pub struct Exact {
    /// `TARPON_RT_EXACT_LEAVES=1`: the leaf-only form (header and leaves, no box nodes; see `encode_leaves`).
    leaves: bool,
    /// A small buffer the leaf-only kernels are given as the order words (they never touch them).
    dummy_order: Id,
    device: Id,
    builder: GpuBuilder,
    layout: Layout,
    /// Scratch by (size class, instances).
    free: HashMap<(u32, bool), Vec<BuilderScratch>>,
    /// Sidecars of built bottom levels by title destination, for refits.
    kept: HashMap<u64, Sidecar>,
    flights: Vec<Flight>,
    pub tally: Tally,
    /// The tally when the recorded pre-encode began, and what each outstanding one added.
    spec_base: Option<Tally>,
    spec_tally: Vec<(u64, Tally)>,
}

// SAFETY: Metal objects used under the caller's lock.
unsafe impl Send for Exact {}

/// The Metal buffer holding GPU address `gpu` (of `arena`) and the offset in it.
pub(crate) unsafe fn locate(arena: &[Id], gpu: u64, len: u64) -> Option<(Id, u64)> {
    // SAFETY: gpuAddress/length of live buffers.
    unsafe {
        for &b in arena {
            let base = send!(b, c"gpuAddress"; -> u64);
            let size = send!(b, c"length"; -> u64);
            if gpu >= base && gpu + len <= base + size {
                return Some((b, gpu - base));
            }
        }
    }
    None
}

impl Exact {
    /// # Safety
    /// `device` and `queue` are live Metal objects of one device.
    pub unsafe fn new(device: Id, queue: Id) -> Result<Self, RtError> {
        // SAFETY: forwarded.
        let builder = unsafe { GpuBuilder::new(device, queue, 2.0, Duration::from_secs(2))? };
        // SAFETY: a buffer on our live device.
        let dummy_order = unsafe {
            send!(device, c"newBufferWithLength:options:", 256u64 => u64, 0u64 => u64; -> Id)
        };
        Ok(Self {
            leaves: std::env::var("TARPON_RT_EXACT_LEAVES").is_ok_and(|v| v.trim() == "1"),
            dummy_order,
            device,
            builder,
            layout: Layout::from_format(Format::default())?,
            free: HashMap::new(),
            kept: HashMap::new(),
            flights: Vec::new(),
            tally: Tally::default(),
            spec_base: None,
            spec_tally: Vec::new(),
        })
    }

    /// Flights in the air, and the sidecars kept (tests).
    #[cfg(test)]
    pub(crate) fn debug_counts(&self) -> (usize, usize) {
        (self.flights.len(), self.kept.len())
    }

    /// Whether the leaf-only form is on.
    pub fn leaves_only(&self) -> bool {
        self.leaves
    }

    /// Frees what completed command buffers held; false once one failed or has not run in 5 s.
    ///
    /// # Safety
    /// Our flights.
    pub unsafe fn sweep(&mut self) -> bool {
        let mut ok = true;
        let mut i = 0;
        // SAFETY: our retained command buffers.
        unsafe {
            while i < self.flights.len() {
                let st = send!(self.flights[i].cmdbuf, c"status"; -> u64);
                if st == 4 || st == 5 {
                    let mut f = self.flights.swap_remove(i);
                    send!(f.cmdbuf, c"release"; -> ());
                    if st == 4 {
                        release_all(&f.holds);
                        if let Some((class, inst, sc)) = f.scratch.take() {
                            self.free.entry((class, inst)).or_default().push(sc);
                        }
                    } else {
                        ok = false;
                        // leaked: the GPU may still use them
                        std::mem::forget(f);
                    }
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

    /// A pre-encode (`id`, its command buffer) starts being recorded.
    pub fn begin_spec(&mut self) {
        self.spec_base = Some(self.tally);
    }

    /// The recorded pre-encode `id` ended: what it added to the tally.
    pub fn end_spec(&mut self, id: u64) {
        let base = self.spec_base.take().unwrap_or_default();
        let t = self.tally;
        self.spec_tally.push((
            id,
            Tally {
                builds: t.builds - base.builds,
                refits: t.refits - base.refits,
                tops: t.tops - base.tops,
                rebuilt_for_update: t.rebuilt_for_update - base.rebuilt_for_update,
                skipped_small_dest: t.skipped_small_dest - base.skipped_small_dest,
                skipped_big: t.skipped_big - base.skipped_big,
                triangles: t.triangles - base.triangles,
                scratch_made: t.scratch_made - base.scratch_made,
            },
        ));
    }

    /// The pre-encode `id` stands: its flights count against the timeout from now.
    pub fn adopt(&mut self, id: u64) {
        self.spec_tally.retain(|(i, _)| *i != id);
        for f in self.flights.iter_mut().filter(|f| f.spec == id) {
            f.spec = 0;
            f.since = std::time::Instant::now();
        }
    }

    /// The pre-encode `id` is dropped (its command buffer was never committed): its flights go, newest
    /// first, scratch back to the pool, the sidecars it replaced back in place.
    ///
    /// # Safety
    /// Our flights; the command buffers were never committed.
    pub unsafe fn abort(&mut self, id: u64) {
        let mut i = self.flights.len();
        while i > 0 {
            i -= 1;
            if self.flights[i].spec != id {
                continue;
            }
            let mut f = self.flights.remove(i);
            // SAFETY: the retain this flight took; nothing ran.
            unsafe {
                send!(f.cmdbuf, c"release"; -> ());
                release_all(&f.holds);
            }
            if let Some((class, inst, sc)) = f.scratch.take() {
                self.free.entry((class, inst)).or_default().push(sc);
            }
            for (dest, old) in std::mem::take(&mut f.displaced).into_iter().rev() {
                // The sidecar the aborted build made is dropped (its buffer released), the old one stands.
                match old {
                    Some(o) => drop(self.kept.insert(dest, o)),
                    None => drop(self.kept.remove(&dest)),
                }
            }
        }
        if let Some(k) = self.spec_tally.iter().position(|(i, _)| *i == id) {
            let (_, d) = self.spec_tally.remove(k);
            let t = &mut self.tally;
            t.builds -= d.builds;
            t.refits -= d.refits;
            t.tops -= d.tops;
            t.rebuilt_for_update -= d.rebuilt_for_update;
            t.skipped_small_dest -= d.skipped_small_dest;
            t.skipped_big -= d.skipped_big;
            t.triangles -= d.triangles;
            t.scratch_made -= d.scratch_made;
        }
    }

    unsafe fn scratch(
        &mut self,
        n: u32,
        instances: bool,
    ) -> Result<(u32, BuilderScratch), RtError> {
        let class = n.max(4096).next_power_of_two();
        if let Some(sc) = self.free.get_mut(&(class, instances)).and_then(Vec::pop) {
            return Ok((class, sc));
        }
        self.tally.scratch_made += 1;
        // SAFETY: a live device.
        let sc = unsafe { BuilderScratch::new(self.device, class, MAX_GROUP_ITEMS, instances)? };
        Ok((class, sc))
    }

    /// Encodes the exact bottom-level build (or the refit of an update) of the geometry the gather of this
    /// request encoded (`vertices`, `indices`, `places`, `jobs`), at title address `dest` of `dest_size`
    /// bytes. `geometry[j]` is job j's `GeometryIndex << 8 | opaque`.
    ///
    /// # Safety
    /// `cmdbuf` is open with no encoder; the buffers live until it completes; `arena` holds the buffers
    /// `segments` points into.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_bottom(
        &mut self,
        cmdbuf: Id,
        fence: Id,
        segments: &Segments,
        arena: &[Id],
        dest: u64,
        dest_size: u64,
        update: bool,
        jobs: &[GatherJob],
        places: &[(u32, u32)],
        geometry: &[u32],
        vertices: Id,
        indices: Id,
        transforms: Id,
    ) -> Result<(), RtError> {
        let gpu = segments
            .resolve(dest, dest_size)
            .ok_or_else(|| RtError::Unsupported("exact BVH destination not in memory".into()))?;
        // SAFETY: arena buffers are live.
        let (buffer, offset) = unsafe { locate(arena, gpu, dest_size) }
            .ok_or_else(|| RtError::Unsupported("exact BVH destination not in a buffer".into()))?;
        let d = Dest {
            buffer,
            offset,
            size: dest_size,
        };
        if fence.is_null() {
            return Err(RtError::Unsupported(
                "exact BVH without the title's fence".into(),
            ));
        }
        // Scratch is about 330 bytes a triangle: the largest structures are left to the Metal path alone
        // (their leaves are then missing from the leaf table: rays that hit them read no leaf).
        let total: u64 = jobs.iter().map(|j| u64::from(j.triangles())).sum();
        if total > MAX_EXACT_TRIANGLES {
            self.tally.skipped_big += 1;
            return Ok(());
        }
        self.builder.set_fence(fence);
        self.builder.stage = "exact BVH (single)";
        // SAFETY: Metal calls on live objects; everything made here is kept in the flight.
        unsafe {
            let flat = self.builder.encode_flatten(
                cmdbuf, jobs, places, geometry, vertices, indices, transforms,
            )?;
            let n = flat.count;
            let (class, sc) = self.scratch(n, false)?;
            let refit = update && self.kept.get(&dest).is_some_and(|k| k.triangles == n);
            if update && !refit {
                self.tally.rebuilt_for_update += 1;
            }
            let sidecars = Vec::new();
            let mut displaced = Vec::new();
            let enc;
            if refit {
                let side = self
                    .kept
                    .get(&dest)
                    .ok_or_else(|| RtError::Failed("sidecar".into()))?;
                enc = self.builder.encode_refit(
                    cmdbuf,
                    &sc,
                    &[RefitItem {
                        moved: &flat,
                        dest: d,
                        sidecar: side,
                    }],
                    &self.layout,
                )?;
                self.tally.refits += 1;
            } else {
                let (e, mut sc_out) = self.builder.encode_build(
                    cmdbuf,
                    &sc,
                    &[BuildItem {
                        flat: &flat,
                        dest: d,
                    }],
                    &self.layout,
                )?;
                enc = e;
                if let Some(side) = sc_out.pop() {
                    // The old sidecar of this destination is dropped with its flight's completion (a refit
                    // encoded earlier may still read it): keep it in this flight.
                    displaced.push((dest, self.kept.insert(dest, side)));
                }
                self.tally.builds += 1;
            }
            self.tally.triangles += u64::from(n);
            send!(cmdbuf, c"retain"; -> Id);
            let holds = self.builder.take_holds();
            self.flights.push(Flight {
                cmdbuf,
                scratch: Some((class, false, sc)),
                _flat: vec![flat],
                _enc: Some(enc),
                _sidecars: sidecars,
                displaced,
                holds,
                since: std::time::Instant::now(),
                spec: crate::rt_journal::recording(),
            });
        }
        Ok(())
    }

    /// The exact bottom levels of several requests of one command buffer, encoded together: ONE compute
    /// encoder (one fence wait and update) for all their flattens, then the new builds as batches of the
    /// builder (one dispatch per stage over their concatenated triangles) and the refits as batches, instead of
    /// a flatten, a build and ~170 dispatches per request. The destinations must be distinct (a build and a
    /// refit of one destination follow each other, not share a batch).
    ///
    /// # Safety
    /// As [`Self::encode_bottom`] for every item.
    pub unsafe fn encode_bottoms(
        &mut self,
        cmdbuf: Id,
        fence: Id,
        items: &[BottomItem],
    ) -> Result<(), RtError> {
        if fence.is_null() {
            return Err(RtError::Unsupported(
                "exact BVH without the title's fence".into(),
            ));
        }
        let mut take: Vec<&BottomItem> = Vec::new();
        for it in items {
            let total: u64 = it.jobs.iter().map(|j| u64::from(j.triangles())).sum();
            if total > MAX_EXACT_TRIANGLES {
                self.tally.skipped_big += 1;
            } else if total > 0 {
                take.push(it);
            }
        }
        if take.is_empty() {
            return Ok(());
        }
        self.builder.set_fence(fence);
        // SAFETY: Metal calls on live objects; everything made here is kept in the flights.
        unsafe {
            self.builder.stage = "exact flatten";
            let ins: Vec<FlattenIn> = take
                .iter()
                .map(|it| FlattenIn {
                    jobs: it.jobs,
                    places: it.places,
                    geometry: it.geometry,
                    vertices: it.vertices,
                    indices: it.indices,
                    transforms: it.transforms,
                })
                .collect();
            let mut flats: Vec<Option<Flat>> = self
                .builder
                .encode_flatten_many(cmdbuf, &ins)?
                .into_iter()
                .map(Some)
                .collect();
            let holds_flat = self.builder.take_holds();
            // Which are refits of a kept sidecar of the same triangle count.
            let mut is_refit = Vec::new();
            for (k, it) in take.iter().enumerate() {
                let n = flats[k].as_ref().map_or(0, |f| f.count);
                let refit = !self.leaves
                    && it.update
                    && self.kept.get(&it.dest).is_some_and(|s| s.triangles == n);
                if it.update && !refit && !self.leaves {
                    self.tally.rebuilt_for_update += 1;
                }
                is_refit.push(refit);
            }
            let mut first = true;
            for refit_pass in [false, true] {
                self.builder.stage = if self.leaves {
                    "exact leaves"
                } else if refit_pass {
                    "exact refit"
                } else {
                    "exact build"
                };
                let mut idx: Vec<usize> = (0..take.len())
                    .filter(|&k| is_refit[k] == refit_pass)
                    .collect();
                while !idx.is_empty() {
                    // One call: up to MAX_GROUP_ITEMS items and MAX_GROUP_TRIANGLES triangles (one item may exceed).
                    let (mut tris, mut n) = (0u64, 0usize);
                    while n < idx.len() && (n as u32) < MAX_GROUP_ITEMS {
                        let t = u64::from(flats[idx[n]].as_ref().map_or(0, |f| f.count));
                        if n > 0 && tris + t > MAX_GROUP_TRIANGLES {
                            break;
                        }
                        tris += t;
                        n += 1;
                    }
                    let chunk: Vec<usize> = idx.drain(..n).collect();
                    let (class, sc) = self.scratch(tris as u32, false)?;
                    let sidecars = Vec::new();
                    let mut displaced = Vec::new();
                    let enc;
                    if refit_pass {
                        let sides: Vec<&Sidecar> = chunk
                            .iter()
                            .map(|&k| self.kept.get(&take[k].dest))
                            .collect::<Option<_>>()
                            .ok_or_else(|| RtError::Failed("sidecar".into()))?;
                        let refits: Vec<RefitItem> = chunk
                            .iter()
                            .zip(sides)
                            .map(|(&k, side)| RefitItem {
                                moved: flats[k].as_ref().expect("flat"),
                                dest: take[k].target,
                                sidecar: side,
                            })
                            .collect();
                        enc = self.builder.encode_refit(cmdbuf, &sc, &refits, &self.layout)?;
                        self.tally.refits += chunk.len() as u64;
                    } else {
                        let builds: Vec<BuildItem> = chunk
                            .iter()
                            .map(|&k| BuildItem {
                                flat: flats[k].as_ref().expect("flat"),
                                dest: take[k].target,
                            })
                            .collect();
                        let sc_out = if self.leaves {
                            enc = self.builder.encode_leaves(
                                cmdbuf,
                                &sc,
                                &builds,
                                &self.layout,
                                self.dummy_order,
                            )?;
                            Vec::new()
                        } else {
                            let (e, sc_out) =
                                self.builder.encode_build(cmdbuf, &sc, &builds, &self.layout)?;
                            enc = e;
                            sc_out
                        };
                        for (&k, side) in chunk.iter().zip(sc_out) {
                            // The old sidecar of this destination is dropped with its flight's completion (a
                            // refit encoded earlier may still read it): keep it in this flight.
                            displaced.push((take[k].dest, self.kept.insert(take[k].dest, side)));
                        }
                        self.tally.builds += chunk.len() as u64;
                    }
                    let mut mine = Vec::new();
                    for &k in &chunk {
                        self.tally.triangles += u64::from(flats[k].as_ref().map_or(0, |f| f.count));
                        mine.extend(flats[k].take());
                    }
                    send!(cmdbuf, c"retain"; -> Id);
                    let mut holds = self.builder.take_holds();
                    if first {
                        holds.extend(holds_flat.iter().copied());
                        first = false;
                    }
                    self.flights.push(Flight {
                        cmdbuf,
                        scratch: Some((class, false, sc)),
                        _flat: mine,
                        _enc: Some(enc),
                        _sidecars: sidecars,
                        displaced,
                        holds,
                        since: std::time::Instant::now(),
                        spec: crate::rt_journal::recording(),
                    });
                }
            }
            if first {
                // (nothing was encoded after the flattens: they still need their job tables released)
                send!(cmdbuf, c"retain"; -> Id);
                self.flights.push(Flight {
                    cmdbuf,
                    scratch: None,
                    _flat: Vec::new(),
                    _enc: None,
                    _sidecars: Vec::new(),
                    displaced: Vec::new(),
                    holds: holds_flat,
                    since: std::time::Instant::now(),
                    spec: crate::rt_journal::recording(),
                });
            }
        }
        Ok(())
    }

    /// Encodes the exact top-level build over the instance descriptions at `instances_va`, at `dest`.
    ///
    /// # Safety
    /// As [`Self::encode_bottom`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_top(
        &mut self,
        cmdbuf: Id,
        fence: Id,
        segments: &Segments,
        arena: &[Id],
        dest: u64,
        dest_size: u64,
        instances_va: u64,
        count: u32,
        flat: bool,
    ) -> Result<(), RtError> {
        let gpu = segments
            .resolve(dest, dest_size)
            .ok_or_else(|| RtError::Unsupported("exact TLAS destination not in memory".into()))?;
        // SAFETY: arena buffers are live.
        let (buffer, offset) = unsafe { locate(arena, gpu, dest_size) }
            .ok_or_else(|| RtError::Unsupported("exact TLAS destination not in a buffer".into()))?;
        let d = Dest {
            buffer,
            offset,
            size: dest_size,
        };
        let layout = self.layout.for_instances()?;
        if fence.is_null() {
            return Err(RtError::Unsupported(
                "exact BVH without the title's fence".into(),
            ));
        }
        self.builder.set_fence(fence);
        // The sorted tree's instance nodes are in Morton order, not the instance order the hit decode reads them in
        // (`64 + 128 * instance`): a top level of more than one instance is always the flat form.
        if !flat && count > 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| eprintln!("tarponmsc rt: exact top levels of more than one instance are written flat (instance order); the sorted tree is not in the order the hit decode reads"));
        }
        let flat = flat || count > 1;
        self.builder.stage = if flat { "exact TLAS flat" } else { "exact TLAS" };
        // SAFETY: as above.
        unsafe {
            let (class, sc) = self.scratch(count, true)?;
            let (enc, side) = if flat {
                self.builder.encode_top_flat(
                    cmdbuf, &sc, segments, arena, instances_va, count, d, &layout,
                )?
            } else {
                self.builder.encode_top(
                    cmdbuf,
                    &sc,
                    segments,
                    arena,
                    instances_va,
                    count,
                    d,
                    &layout,
                )?
            };
            self.tally.tops += 1;
            send!(cmdbuf, c"retain"; -> Id);
            let holds = self.builder.take_holds();
            self.flights.push(Flight {
                cmdbuf,
                scratch: Some((class, true, sc)),
                _flat: Vec::new(),
                _enc: Some(enc),
                _sidecars: vec![side],
                displaced: Vec::new(),
                holds,
                since: std::time::Instant::now(),
                spec: crate::rt_journal::recording(),
            });
        }
        Ok(())
    }
    /// Encodes the exact top-level builds of `tops` ((destination, size, instance array address, instance
    /// count) each, as [`Self::encode_top`] takes them) as batches of at most [`MAX_GROUP_ITEMS`] builds and
    /// [`MAX_GROUP_TRIANGLES`] instances: one dispatch chain per batch, every destination getting the bytes its own
    /// build would have written.
    ///
    /// # Safety
    /// As [`Self::encode_top`].
    pub unsafe fn encode_top_batch(
        &mut self,
        cmdbuf: Id,
        fence: Id,
        segments: &Segments,
        arena: &[Id],
        tops: &[(u64, u64, u64, u32)],
    ) -> Result<(), RtError> {
        let layout = self.layout.for_instances()?;
        if fence.is_null() {
            return Err(RtError::Unsupported(
                "exact BVH without the title's fence".into(),
            ));
        }
        let mut reqs = Vec::new();
        for &(dest, dest_size, source, count) in tops {
            let gpu = segments
                .resolve(dest, dest_size)
                .ok_or_else(|| RtError::Unsupported("exact TLAS destination not in memory".into()))?;
            // SAFETY: arena buffers are live.
            let (buffer, offset) = unsafe { locate(arena, gpu, dest_size) }
                .ok_or_else(|| RtError::Unsupported("exact TLAS destination not in a buffer".into()))?;
            reqs.push(TopReq {
                instances_va: source,
                count,
                dest: Dest {
                    buffer,
                    offset,
                    size: dest_size,
                },
            });
        }
        self.builder.set_fence(fence);
        self.builder.stage = "exact TLAS flat";
        let mut at = 0;
        while at < reqs.len() {
            let (mut end, mut total) = (at, 0u64);
            while end < reqs.len()
                && (end - at) < MAX_GROUP_ITEMS as usize
                && (end == at || total + u64::from(reqs[end].count) <= MAX_GROUP_TRIANGLES)
            {
                total += u64::from(reqs[end].count);
                end += 1;
            }
            let chunk = &reqs[at..end];
            // SAFETY: as above.
            unsafe {
                let (class, sc) = self.scratch(total as u32, true)?;
                let (enc, sides) = self
                    .builder
                    .encode_top_flat_batch(cmdbuf, &sc, segments, arena, chunk, &layout)?;
                self.tally.tops += chunk.len() as u64;
                send!(cmdbuf, c"retain"; -> Id);
                let holds = self.builder.take_holds();
                self.flights.push(Flight {
                    cmdbuf,
                    scratch: Some((class, true, sc)),
                    _flat: Vec::new(),
                    _enc: Some(enc),
                    _sidecars: sides,
                    displaced: Vec::new(),
                    holds,
                    since: std::time::Instant::now(),
                    spec: crate::rt_journal::recording(),
                });
            }
            at = end;
        }
        Ok(())
    }
}
