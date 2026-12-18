//! `TARPON_DEFER_RECORD=1`: a title list's calls are only written down on
//! the title's thread (the call and its arguments, a few words each) and
//! translated into its host lists later, when the list is closed, on a
//! pool of threads of ours, one list per thread (`tarpon-translate`).
//!
//! The translation is the one every call made at once before: each
//! recorded call is replayed, in order, through the same method. Only what
//! the title may change or free right after the call returns is taken when
//! the call is made:
//!
//! - arguments the title passes by pointer (root constants, viewports,
//!   scissors, blend factor, vertex and index buffer views, barriers and
//!   barrier groups, copy locations and boxes, clear values and
//!   rectangles), copied into the list's own memory ([`Arena`]);
//! - descriptors read through CPU handles, which D3D12 and the console read
//!   when the call is made: the render target and depth records of
//!   `OMSetRenderTargets` and of the clears, and the view an unordered
//!   access clear names; the replay reads the copies;
//! - pipelines: Grand Theft Auto VI releases some before it submits the
//!   lists that use them, so each one a list sets holds a reference from
//!   the call until its translation is done.
//!
//! What the GPU reads when it runs the list on the console is read at the
//! translation instead, which is later and so closer to it: the slots of
//! shader-visible descriptor heaps, title memory (constants, vertices,
//! indirect arguments: brought up to date at submission as before), the
//! textures placed in memory.
//!
//! The translation of a list is done before anything reads its host lists:
//! `ExecuteCommandLists` (before the queues' lock), `Reset` and the last
//! `Release` wait for it, and run it themselves if no thread of the pool
//! has started it ([`settle`]). Whoever else asks for a list's host list
//! while it is open (a host library recording into it, tests) has what was
//! written down so far translated first, on its own thread.
#![allow(clippy::too_many_arguments)]

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use super::{Barrier, CopyLocation, List, Rect, This};
use crate::draw::{IndexView, VertexView};

/// Off, on, not read yet.
static MODE: AtomicU8 = AtomicU8::new(0);

/// Whether lists made or reset from now on defer their translation
/// (`TARPON_DEFER_RECORD=1`).
pub(crate) fn on() -> bool {
    match MODE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = crate::switch::on("TARPON_DEFER_RECORD");
            MODE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Tests: lists made from now on defer (or not), whatever the environment says.
#[cfg(test)]
pub(crate) fn force_on(on: bool) {
    MODE.store(if on { 2 } else { 1 }, Relaxed);
}

/// Not read yet, off, verdicts, emission, check.
static REPLAY: AtomicU8 = AtomicU8::new(0);

/// `TARPON_LIST_REPLAY`: `1` judges every closed recording against the
/// kept one and counts (verdicts only); `2` is the replay emission, which
/// is not built (it runs as `1` and says so once); `check` judges, and on
/// a hit also compares what the fresh translation left in the host lists
/// with what the kept one left, field by field, and logs every mismatch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ReplayMode {
    Off,
    Verdicts,
    Emit,
    Check,
}

fn replay_mode_from(value: Option<&str>) -> ReplayMode {
    match value.map(str::trim) {
        Some("1") => ReplayMode::Verdicts,
        Some("2") => ReplayMode::Emit,
        Some("check") => ReplayMode::Check,
        _ => ReplayMode::Off,
    }
}

fn replay_mode() -> ReplayMode {
    match REPLAY.load(Relaxed) {
        1 => ReplayMode::Off,
        2 => ReplayMode::Verdicts,
        3 => ReplayMode::Emit,
        4 => ReplayMode::Check,
        _ => {
            let mode = replay_mode_from(std::env::var("TARPON_LIST_REPLAY").ok().as_deref());
            REPLAY.store(
                match mode {
                    ReplayMode::Off => 1,
                    ReplayMode::Verdicts => 2,
                    ReplayMode::Emit => 3,
                    ReplayMode::Check => 4,
                },
                Relaxed,
            );
            if mode == ReplayMode::Emit {
                tracing::warn!(
                    "TARPON_LIST_REPLAY=2: the replay emission is not built; judging only, as =1"
                );
            }
            mode
        }
    }
}

/// Whether closed lists are judged against the kept ones
/// (`TARPON_LIST_REPLAY` set): a recording whose translation is kept
/// re-translates only where it differs, once the emission exists.
pub(crate) fn replay_on() -> bool {
    replay_mode() != ReplayMode::Off
}

/// A title call written down: its arguments, those passed by pointer as
/// pointers into the list's [`Arena`].
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Cmd {
    Draw(u32, u32, u32, u32),
    DrawIndexed(u32, u32, u32, i32, u32),
    Dispatch(u32, u32, u32),
    DispatchX(u32, u32, u32, u32),
    DispatchMesh(u32, u32, u32),
    DispatchMeshX(u32, u64, u64, u64),
    Indirect {
        signature: This,
        max: u32,
        arguments: This,
        offset: u64,
        count: This,
        count_offset: u64,
    },
    /// Compute (or graphics), root parameter, table.
    Table(bool, u32, u64),
    /// Compute, root parameter, value, offset.
    Constant(bool, u32, u32, u32),
    /// Compute, root parameter, values and their count, offset.
    Constants(bool, u32, *const u32, u32, u32),
    View(bool, u32, u64),
    Pipeline(This),
    Heaps(u32, *const This),
    IndexBuffer(*const IndexView),
    /// First slot, count, views (null: the slots are cleared).
    VertexBuffers(u32, u32, *const VertexView),
    Topology(u32),
    Viewports(u32, *const D3D12_VIEWPORT),
    Scissors(u32, *const RECT),
    BlendFactor(*const [f32; 4]),
    StencilRef(u32),
    DepthBounds(f32, f32),
    /// The copies of the render target records, and of the depth record
    /// (or 0), by their addresses.
    Targets(u32, *const u64, u64),
    Barrier(u32, *const Barrier),
    BarrierGroups(u32, *const u8),
    CopyBuffer(This, u64, This, u64, u64),
    CopyTexture(
        *const CopyLocation,
        [u32; 3],
        *const CopyLocation,
        *const [u32; 6],
    ),
    CopyResource(This, This),
    Resolve(This, u32, This, u32, u32),
    /// The record's copy, color, rectangles.
    ClearRtv(u64, *const [f32; 4], u32, *const Rect),
    ClearDsv(u64, u32, f32, u8, u32, *const Rect),
    /// Float, GPU handle, the view record's copy, resource, values, rectangles.
    ClearUav(bool, u64, u64, This, *const [u32; 4], u32, *const RECT),
    CopyMemory(u64, u64, u64, u32),
    Write32(u64, u32, u32, u32),
    Write64(u64, u64, u32, u32),
    Wait32(u64, u32, u32, u32, u32),
    Wait64(u64, u32, u64, u32),
    ResolveQueries(This, u32, u32, u32, This, u64),
    /// Host work a library records into the list (`TARPON_DEFER_RT_WORK=1`,
    /// [`crate::external::record_metal_work`]): the words of its
    /// `tarpon_metal::external::Work` (`run`, `release`, `ctx`, `label`),
    /// replayed in list order. The list owns the context until then.
    MetalWork([usize; 4]),
}

/// The title methods [`Cmd`]s stand for, by [`Cmd::code`] (the watchdog's
/// report; [`crate::translate_prof`]'s line too).
pub(crate) const NAMES: [&str; 35] = [
    "DrawInstanced",
    "DrawIndexedInstanced",
    "Dispatch",
    "DispatchX",
    "DispatchMesh",
    "DispatchMeshX",
    "ExecuteIndirect",
    "Set*RootDescriptorTable",
    "Set*Root32BitConstants",
    "Set*RootView",
    "SetPipelineState",
    "SetDescriptorHeaps",
    "IASetIndexBuffer",
    "IASetVertexBuffers",
    "IASetPrimitiveTopology",
    "RSSetViewports",
    "RSSetScissorRects",
    "OMSetBlendFactor",
    "OMSetStencilRef",
    "OMSetDepthBounds",
    "OMSetRenderTargets",
    "ResourceBarrier",
    "BarrierX",
    "CopyBufferRegion",
    "CopyTextureRegion",
    "CopyResource",
    "ResolveSubresource",
    "ClearRenderTargetView",
    "ClearDepthStencilView",
    "ClearUnorderedAccessView",
    "CopyMemoryX",
    "WriteValueBottomOfPipe",
    "WaitBitValueX",
    "ResolveQueryData",
    "MetalWork",
];

impl Cmd {
    fn code(&self) -> u8 {
        match self {
            Cmd::Draw(..) => 0,
            Cmd::DrawIndexed(..) => 1,
            Cmd::Dispatch(..) => 2,
            Cmd::DispatchX(..) => 3,
            Cmd::DispatchMesh(..) => 4,
            Cmd::DispatchMeshX(..) => 5,
            Cmd::Indirect { .. } => 6,
            Cmd::Table(..) => 7,
            Cmd::Constant(..) | Cmd::Constants(..) => 8,
            Cmd::View(..) => 9,
            Cmd::Pipeline(..) => 10,
            Cmd::Heaps(..) => 11,
            Cmd::IndexBuffer(..) => 12,
            Cmd::VertexBuffers(..) => 13,
            Cmd::Topology(..) => 14,
            Cmd::Viewports(..) => 15,
            Cmd::Scissors(..) => 16,
            Cmd::BlendFactor(..) => 17,
            Cmd::StencilRef(..) => 18,
            Cmd::DepthBounds(..) => 19,
            Cmd::Targets(..) => 20,
            Cmd::Barrier(..) => 21,
            Cmd::BarrierGroups(..) => 22,
            Cmd::CopyBuffer(..) => 23,
            Cmd::CopyTexture(..) => 24,
            Cmd::CopyResource(..) => 25,
            Cmd::Resolve(..) => 26,
            Cmd::ClearRtv(..) => 27,
            Cmd::ClearDsv(..) => 28,
            Cmd::ClearUav(..) => 29,
            Cmd::CopyMemory(..) => 30,
            Cmd::Write32(..) | Cmd::Write64(..) => 31,
            Cmd::Wait32(..) | Cmd::Wait64(..) => 32,
            Cmd::ResolveQueries(..) => 33,
            Cmd::MetalWork(..) => 34,
        }
    }
}

/// The key a recording's translation is kept under (D9 step 2): the
/// pipelines the list sets, in order, and the tables it binds — compute
/// or graphics, at which slot, in order. The same rendering pass records
/// the same key every frame; a table's handle is data (patched, see
/// [`same_recording`]), not key.
#[derive(PartialEq, Eq, Debug)]
pub(super) struct Key {
    pipelines: Vec<This>,
    tables: Vec<(bool, u32)>,
}

/// The key of `cmds` (D9 step 2).
fn key(cmds: &[Cmd]) -> Key {
    let mut pipelines = Vec::new();
    let mut tables = Vec::new();
    for cmd in cmds {
        match cmd {
            Cmd::Pipeline(pipeline) => pipelines.push(*pipeline),
            Cmd::Table(compute, slot, _) => tables.push((*compute, *slot)),
            _ => {}
        }
    }
    Key { pipelines, tables }
}

/// One side of a hit comparison's arena: the blocks' addresses — what
/// the commands' pointers name — and their bytes. A kept snapshot's
/// blocks are the copies taken at close (the next recording reuses the
/// arena's blocks in place, [`Arena::reset`]); a live recording's are
/// the arena's own.
struct ArenaSide<'a> {
    bases: Vec<usize>,
    blocks: &'a [Box<[u64]>],
}

impl<'a> ArenaSide<'a> {
    /// The live arena's own blocks, at their addresses.
    fn live(blocks: &'a [Box<[u64]>]) -> Self {
        ArenaSide {
            bases: blocks.iter().map(|block| block.as_ptr() as usize).collect(),
            blocks,
        }
    }
}

/// Whether `new` and `kept` are the same recording for the translation
/// (D9 step 2's hit): the same commands in the same order, every
/// command's bytes the translation reads compared field by field — the
/// structural fields exactly, the patchable ones free to differ, as they
/// are patched into the kept host list instead of translating again: a
/// table's handle, a root constant's value, a view's address. The
/// recordings' arenas hold the commands' payload bytes; a pointer
/// compares where it points in its own arena, never at its address.
fn same_recording(new: &[Cmd], na: &ArenaSide, kept: &[Cmd], nb: &ArenaSide) -> bool {
    new.len() == kept.len()
        && new
            .iter()
            .zip(kept)
            .all(|(new, kept)| same_cmd(new, kept, na, nb))
}

/// The bytes at `at` in `side`, and how many follow it, if `at` names
/// one of its blocks.
fn bytes_at(side: &ArenaSide, at: *const u8) -> Option<(*const u8, usize)> {
    let at = at as usize;
    side.bases.iter().enumerate().find_map(|(k, &base)| {
        let len = side.blocks[k].len() * size_of::<u64>();
        (at >= base && at < base + len).then(|| {
            let offset = at - base;
            (
                // SAFETY: `offset` is inside the block (checked just above).
                unsafe { (side.blocks[k].as_ptr() as *const u8).add(offset) },
                len - offset,
            )
        })
    })
}

/// Whether the payload bytes two commands' pointers name are equal:
/// both null, or both in their arenas with equal bytes. The lengths
/// compare too — one command's payload is another's only at equal size.
fn same_bytes(
    a: *const u8,
    la: usize,
    b: *const u8,
    lb: usize,
    na: &ArenaSide,
    nb: &ArenaSide,
) -> bool {
    if a.is_null() || b.is_null() {
        return a.is_null() && b.is_null();
    }
    let Some((pa, ca)) = bytes_at(na, a) else {
        return false;
    };
    let Some((pb, cb)) = bytes_at(nb, b) else {
        return false;
    };
    if la != lb || ca < la || cb < lb {
        return false;
    }
    // SAFETY: `la` bytes lie at `pa` and `pb` in their blocks (`ca >= la`,
    // `cb >= lb`, from `bytes_at`).
    unsafe { std::slice::from_raw_parts(pa, la) == std::slice::from_raw_parts(pb, lb) }
}

/// The enhanced barrier groups of two recordings: every group's kind
/// and count compare, and the barriers each group points to compare at
/// their arena copies (the group's pointer word is the arena's, not a
/// value the translation reads).
fn same_groups(
    na: u32,
    pa: *const u8,
    nb: u32,
    pb: *const u8,
    aa: &ArenaSide,
    ab: &ArenaSide,
) -> bool {
    if na != nb {
        return false;
    }
    if pa.is_null() || pb.is_null() {
        return pa.is_null() && pb.is_null();
    }
    // SAFETY: the groups are `count` words of four, copied into the
    // arena (their barriers at their copies, [`barrier_groups`]).
    let ga = unsafe { std::slice::from_raw_parts(pa.cast::<[u32; 4]>(), na as usize) };
    // SAFETY: as above, for the other recording's groups.
    let gb = unsafe { std::slice::from_raw_parts(pb.cast::<[u32; 4]>(), nb as usize) };
    ga.iter()
        .zip(gb)
        .all(|([ka, numa, loa, hia], [kb, numb, lob, hib])| {
            ka == kb
                && numa == numb
                && same_group_barriers(
                    (u64::from(*loa) | u64::from(*hia) << 32) as *const u8,
                    *numa,
                    (u64::from(*lob) | u64::from(*hib) << 32) as *const u8,
                    *numb,
                    *kb,
                    aa,
                    ab,
                )
        })
}

/// The barriers one enhanced-barrier group points to, compared with
/// another's: the strides are the group's kind's (as in
/// [`barrier_groups`]), the counts and the kinds already equal.
fn same_group_barriers(
    pa: *const u8,
    numa: u32,
    pb: *const u8,
    numb: u32,
    kind: u32,
    aa: &ArenaSide,
    ab: &ArenaSide,
) -> bool {
    if numa == 0 && numb == 0 {
        return true;
    }
    let stride = match kind {
        0 => 16,
        1 => 64,
        _ => 40,
    };
    same_bytes(
        pa,
        stride * numa as usize,
        pb,
        stride * numb as usize,
        aa,
        ab,
    )
}

/// Whether two commands are the same recording for the translation:
/// the same kind, every field the translation reads compared — with the
/// patchable root parameters free to differ (a table's handle, a root
/// constant's value, a view's address) and the arena payload bytes
/// compared where the commands' pointers name them.
fn same_cmd(a: &Cmd, b: &Cmd, side_a: &ArenaSide, side_b: &ArenaSide) -> bool {
    match (a, b) {
        (Cmd::Table(ca, sa, _), Cmd::Table(cb, sb, _)) => ca == cb && sa == sb,
        (Cmd::Constant(ca, sa, _, oa), Cmd::Constant(cb, sb, _, ob)) => {
            ca == cb && sa == sb && oa == ob
        }
        (Cmd::Constants(ca, sa, _, na, oa), Cmd::Constants(cb, sb, _, nb, ob)) => {
            ca == cb && sa == sb && na == nb && oa == ob
        }
        (Cmd::View(ca, sa, _), Cmd::View(cb, sb, _)) => ca == cb && sa == sb,
        (Cmd::Heaps(na, pa), Cmd::Heaps(nb, pb)) => {
            na == nb
                && same_bytes(
                    pa.cast(),
                    (*na as usize) * size_of::<This>(),
                    pb.cast(),
                    (*nb as usize) * size_of::<This>(),
                    side_a,
                    side_b,
                )
        }
        (Cmd::IndexBuffer(va), Cmd::IndexBuffer(vb)) => same_bytes(
            va.cast(),
            size_of::<IndexView>(),
            vb.cast(),
            size_of::<IndexView>(),
            side_a,
            side_b,
        ),
        (Cmd::VertexBuffers(sa, na, va), Cmd::VertexBuffers(sb, nb, vb)) => {
            sa == sb
                && na == nb
                && same_bytes(
                    va.cast(),
                    (*na as usize) * size_of::<VertexView>(),
                    vb.cast(),
                    (*nb as usize) * size_of::<VertexView>(),
                    side_a,
                    side_b,
                )
        }
        (Cmd::Viewports(na, pa), Cmd::Viewports(nb, pb)) => {
            na == nb
                && same_bytes(
                    pa.cast(),
                    (*na as usize) * size_of::<D3D12_VIEWPORT>(),
                    pb.cast(),
                    (*nb as usize) * size_of::<D3D12_VIEWPORT>(),
                    side_a,
                    side_b,
                )
        }
        (Cmd::Scissors(na, pa), Cmd::Scissors(nb, pb)) => {
            na == nb
                && same_bytes(
                    pa.cast(),
                    (*na as usize) * size_of::<RECT>(),
                    pb.cast(),
                    (*nb as usize) * size_of::<RECT>(),
                    side_a,
                    side_b,
                )
        }
        (Cmd::BlendFactor(pa), Cmd::BlendFactor(pb)) => same_bytes(
            pa.cast(),
            size_of::<[f32; 4]>(),
            pb.cast(),
            size_of::<[f32; 4]>(),
            side_a,
            side_b,
        ),
        (Cmd::Targets(na, ca, da), Cmd::Targets(nb, cb, db)) => {
            na == nb
                && same_bytes(
                    ca.cast(),
                    (*na as usize) * size_of::<u64>(),
                    cb.cast(),
                    (*nb as usize) * size_of::<u64>(),
                    side_a,
                    side_b,
                )
                && da == db
        }
        (Cmd::Barrier(na, pa), Cmd::Barrier(nb, pb)) => {
            na == nb
                && same_bytes(
                    pa.cast(),
                    (*na as usize) * size_of::<Barrier>(),
                    pb.cast(),
                    (*nb as usize) * size_of::<Barrier>(),
                    side_a,
                    side_b,
                )
        }
        (Cmd::BarrierGroups(na, pa), Cmd::BarrierGroups(nb, pb)) => {
            same_groups(*na, *pa, *nb, *pb, side_a, side_b)
        }
        (Cmd::CopyTexture(l1, t1, l2, b1), Cmd::CopyTexture(m1, t2, m2, b2)) => {
            t1 == t2
                && b1 == b2
                && same_bytes(
                    l1.cast(),
                    size_of::<CopyLocation>(),
                    m1.cast(),
                    size_of::<CopyLocation>(),
                    side_a,
                    side_b,
                )
                && same_bytes(
                    l2.cast(),
                    size_of::<CopyLocation>(),
                    m2.cast(),
                    size_of::<CopyLocation>(),
                    side_a,
                    side_b,
                )
                && same_bytes(
                    b1.cast(),
                    size_of::<[u32; 6]>(),
                    b2.cast(),
                    size_of::<[u32; 6]>(),
                    side_a,
                    side_b,
                )
        }
        (Cmd::ClearRtv(ra, ca, na, pa), Cmd::ClearRtv(rb, cb, nb, pb)) => {
            ra == rb
                && same_bytes(
                    ca.cast(),
                    size_of::<[f32; 4]>(),
                    cb.cast(),
                    size_of::<[f32; 4]>(),
                    side_a,
                    side_b,
                )
                && na == nb
                && same_bytes(
                    pa.cast(),
                    (*na as usize) * size_of::<Rect>(),
                    pb.cast(),
                    (*nb as usize) * size_of::<Rect>(),
                    side_a,
                    side_b,
                )
        }
        (Cmd::ClearDsv(ra, fa, da, sa, na, pa), Cmd::ClearDsv(rb, fb, db, sb, nb, pb)) => {
            ra == rb
                && fa == fb
                && da == db
                && sa == sb
                && na == nb
                && same_bytes(
                    pa.cast(),
                    (*na as usize) * size_of::<Rect>(),
                    pb.cast(),
                    (*nb as usize) * size_of::<Rect>(),
                    side_a,
                    side_b,
                )
        }
        (
            Cmd::ClearUav(fla, ga, ra, xa, va, na, pa),
            Cmd::ClearUav(flb, gb, rb, xb, vb, nb, pb),
        ) => {
            fla == flb
                && ga == gb
                && xa == xb
                && ra == rb
                && same_bytes(
                    va.cast(),
                    size_of::<[u32; 4]>(),
                    vb.cast(),
                    size_of::<[u32; 4]>(),
                    side_a,
                    side_b,
                )
                && na == nb
                && same_bytes(
                    pa.cast(),
                    (*na as usize) * size_of::<RECT>(),
                    pb.cast(),
                    (*nb as usize) * size_of::<RECT>(),
                    side_a,
                    side_b,
                )
        }
        // Host work owns a context that is gone once it ran, and another
        // piece may take its address: never the same recording.
        (Cmd::MetalWork(..), _) | (_, Cmd::MetalWork(..)) => false,
        // Everything else is scalars and object pointers: every byte
        // compares, the commands' own words included.
        _ => a == b,
    }
}

/// A translated recording kept for the next time the title records the
/// same one (`TARPON_LIST_REPLAY=1`): the commands, the arena bytes
/// they name, and the key.
struct Kept {
    key: Key,
    cmds: Vec<Cmd>,
    bases: Vec<usize>,
    blocks: Vec<Box<[u64]>>,
    /// What its translation left in the host lists (`check` mode).
    prints: Option<Vec<[u64; 9]>>,
}

// SAFETY: the commands' pointers in a kept recording are only compared
// as words or read through the snapshot's own blocks, never dereferenced
// where they point.
unsafe impl Send for Kept {}
// SAFETY: as above.
unsafe impl Sync for Kept {}

/// How many recordings are kept (the oldest key's goes first).
const KEPT_MAX: usize = 4096;

/// The kept recordings by the key's hash.
static KEPT: Mutex<Option<std::collections::HashMap<u64, Arc<Kept>>>> = Mutex::new(None);

fn key_hash(key: &Key) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key.pipelines.hash(&mut h);
    key.tables.hash(&mut h);
    h.finish()
}

/// What the kept recordings say about a closed one.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// Nothing kept under its key.
    Cold,
    /// A recording is kept under the key, but some command differs in a
    /// field the translation reads (not patchable).
    Shape,
    /// The same recording; `patched` commands differ only in a table's
    /// handle, a root constant's value or a view's address.
    Hit { patched: u32 },
}

/// Whether the commands that `same_recording` lets differ really do:
/// the number of commands of `new` that need a patch in the kept host
/// list (a table's handle, a view's address, a root constant's bytes).
fn patched(new: &[Cmd], na: &ArenaSide, kept: &[Cmd], nb: &ArenaSide) -> u32 {
    new.iter()
        .zip(kept)
        .filter(|(new, kept)| match (new, kept) {
            (Cmd::Table(_, _, a), Cmd::Table(_, _, b)) => a != b,
            (Cmd::View(_, _, a), Cmd::View(_, _, b)) => a != b,
            (Cmd::Constant(_, _, a, _), Cmd::Constant(_, _, b, _)) => a != b,
            (Cmd::Constants(_, _, a, n, _), Cmd::Constants(_, _, b, _, _)) => {
                !same_bytes(a.cast(), *n as usize * 4, b.cast(), *n as usize * 4, na, nb)
            }
            _ => false,
        })
        .count() as u32
}

/// The verdict on `cmds` (recorded with `arena`) against what is kept.
fn judge(cmds: &[Cmd], arena: &Arena, kept: Option<&Kept>) -> Verdict {
    let Some(kept) = kept else {
        return Verdict::Cold;
    };
    let new = ArenaSide::live(&arena.blocks);
    let old = ArenaSide {
        bases: kept.bases.clone(),
        blocks: &kept.blocks,
    };
    if key(cmds) == kept.key && same_recording(cmds, &new, &kept.cmds, &old) {
        Verdict::Hit {
            patched: patched(cmds, &new, &kept.cmds, &old),
        }
    } else {
        Verdict::Shape
    }
}

// The replay counters: recordings judged, cold, shape misses, hits,
// commands in hits, commands patched in hits, commands in all recordings.
const R_LISTS: usize = 0;
const R_COLD: usize = 1;
const R_SHAPE: usize = 2;
const R_HITS: usize = 3;
const R_HIT_CMDS: usize = 4;
const R_PATCHED: usize = 5;
const R_NS: usize = 6;
const R_CHECKED: usize = 7;
const R_CHECKED_EXACT: usize = 8;
const R_MISMATCH_EXACT: usize = 9;
const R_MISMATCH_PATCHED: usize = 10;
static REPLAY_STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// A closed recording judged before its translation, and what to keep
/// of it after.
struct Judged {
    verdict: Verdict,
    hash: u64,
    found: Option<Arc<Kept>>,
    fresh: Kept,
}

/// `TARPON_LIST_REPLAY` set, on a closed recording about to be translated
/// (`this`'s arena holds what its commands name): judges it against the
/// recording kept under its key and counts the verdict. The translation
/// itself is the same either way; [`keep_after`] keeps the recording for
/// the next one.
fn judge_before(this: This, cmds: &[Cmd]) -> Judged {
    let started = Instant::now();
    // SAFETY: the list is closed; the title's thread does not record into
    // it until its `Reset`, which waits for this translation.
    let arena = unsafe { &(*deferred(this).recorder.get()).arena };
    let k = key(cmds);
    let hash = key_hash(&k);
    let found = KEPT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&hash).cloned());
    let verdict = judge(cmds, arena, found.as_deref());
    let (bases, blocks) = arena.snapshot();
    REPLAY_STATS[R_LISTS].fetch_add(1, Relaxed);
    REPLAY_STATS[R_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    match verdict {
        Verdict::Cold => REPLAY_STATS[R_COLD].fetch_add(1, Relaxed),
        Verdict::Shape => REPLAY_STATS[R_SHAPE].fetch_add(1, Relaxed),
        Verdict::Hit { patched } => {
            REPLAY_STATS[R_HITS].fetch_add(1, Relaxed);
            REPLAY_STATS[R_HIT_CMDS].fetch_add(cmds.len() as u64, Relaxed);
            REPLAY_STATS[R_PATCHED].fetch_add(u64::from(patched), Relaxed)
        }
    };
    Judged {
        verdict,
        hash,
        found,
        fresh: Kept {
            key: k,
            cmds: cmds.to_vec(),
            bases,
            blocks,
            prints: None,
        },
    }
}

/// What a translation left in the host lists, from the counts before it
/// and after: per host list, the counts' differences. Equal for two
/// translations of one recording into fresh lists.
fn prints_delta(before: &[[u64; 9]], after: &[[u64; 9]]) -> Vec<[u64; 9]> {
    after
        .iter()
        .enumerate()
        .map(|(k, a)| {
            let b = before.get(k).copied().unwrap_or_default();
            std::array::from_fn(|i| a[i].wrapping_sub(b[i]))
        })
        .collect()
}

/// The first place two sets of counts differ: (host list, field), the
/// field `usize::MAX` where the lists differ in number.
fn prints_diff(a: &[[u64; 9]], b: &[[u64; 9]]) -> Option<(usize, usize)> {
    if a.len() != b.len() {
        return Some((a.len().min(b.len()), usize::MAX));
    }
    a.iter().zip(b).enumerate().find_map(|(k, (x, y))| {
        x.iter()
            .zip(y)
            .position(|(x, y)| x != y)
            .map(|field| (k, field))
    })
}

/// How many mismatches are logged one by one.
const MISMATCH_LOGGED: u64 = 500;

/// After the translation: in `check` mode, on a hit, compares what it left
/// in the host lists (`prints`) with what the kept one left; then keeps the
/// recording (with its prints) for the next one.
fn keep_after(judged: Judged, prints: Option<Vec<[u64; 9]>>) {
    let Judged {
        verdict,
        hash,
        found,
        mut fresh,
    } = judged;
    if let (Verdict::Hit { patched }, Some(kept), Some(now)) = (
        verdict,
        found.as_deref().and_then(|f| f.prints.as_ref()),
        &prints,
    ) {
        REPLAY_STATS[R_CHECKED].fetch_add(1, Relaxed);
        if patched == 0 {
            REPLAY_STATS[R_CHECKED_EXACT].fetch_add(1, Relaxed);
        }
        if let Some((list, field)) = prints_diff(kept, now) {
            REPLAY_STATS[if patched == 0 {
                R_MISMATCH_EXACT
            } else {
                R_MISMATCH_PATCHED
            }]
            .fetch_add(1, Relaxed);
            if REPLAY_STATS[R_MISMATCH_EXACT].load(Relaxed)
                + REPLAY_STATS[R_MISMATCH_PATCHED].load(Relaxed)
                <= MISMATCH_LOGGED
            {
                tracing::warn!(
                    key = format_args!("{hash:016x}"),
                    pipelines = fresh.key.pipelines.len(),
                    first_pipeline = format_args!(
                        "{:#x}",
                        fresh.key.pipelines.first().copied().unwrap_or(std::ptr::null_mut()) as usize
                    ),
                    tables = fresh.key.tables.len(),
                    calls = fresh.cmds.len(),
                    patched,
                    list,
                    field,
                    kept = ?kept.get(list),
                    fresh = ?now.get(list),
                    "list replay check: a hit's fresh translation left other host list state than the kept one"
                );
            }
        }
    }
    fresh.prints = prints;
    let mut map = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(Default::default);
    if map.len() >= KEPT_MAX
        && !map.contains_key(&hash)
        && let Some(&first) = map.keys().next()
    {
        map.remove(&first);
    }
    map.insert(hash, Arc::new(fresh));
}

/// The replay line for the frame report (`TARPON_LIST_REPLAY=1`): how
/// many recordings a replay would have taken from the kept ones.
pub(crate) fn replay_line(frames: f64) -> Option<String> {
    if !replay_on() {
        return None;
    }
    let [
        lists,
        cold,
        shape,
        hits,
        hit_cmds,
        patched,
        ns,
        checked,
        checked_exact,
        bad_exact,
        bad_patched,
    ] = std::array::from_fn(|i| REPLAY_STATS[i].swap(0, Relaxed));
    if lists == 0 {
        return None;
    }
    Some(
        format!(
            "list replay verdicts (TARPON_LIST_REPLAY=1), per frame: {:.1} lists: {:.1} hits ({:.0}%, {:.0} calls, {:.0} of them patched), {:.1} differ in a field the translation reads, {:.1} cold; {:.2} ms judging and keeping",
            lists as f64 / frames,
            hits as f64 / frames,
            100.0 * hits as f64 / lists as f64,
            hit_cmds as f64 / frames,
            patched as f64 / frames,
            shape as f64 / frames,
            cold as f64 / frames,
            ns as f64 / 1e6 / frames,
        ) + &if replay_mode() == ReplayMode::Check {
            format!(
                "; check: {checked} hits compared ({checked_exact} with no patch), {bad_exact} of the no-patch ones and {bad_patched} of the patched ones left other host list state (must be 0 for the no-patch ones; each is logged with its key)"
            )
        } else {
            String::new()
        },
    )
}

/// Memory of a list's own for what its calls pass by pointer: blocks that
/// never move while the list records (a draw state keeps the addresses of
/// the render target copies for the list's next segment), all reused once
/// the list is reset.
#[derive(Default)]
pub(super) struct Arena {
    blocks: Vec<Box<[u64]>>,
    /// The block being filled and the words of it taken.
    block: usize,
    used: usize,
}

/// Words in a block (64 KiB).
const BLOCK: usize = 8192;

impl Arena {
    /// A copy of `bytes` bytes at `from`, 8-byte aligned.
    fn copy_bytes(&mut self, from: *const u8, bytes: usize) -> *const u8 {
        let words = bytes.div_ceil(8).max(1);
        loop {
            match self.blocks.get(self.block) {
                Some(b) if self.used + words <= b.len() => break,
                // The next block, if this one is full (or too small).
                Some(_) => (self.block, self.used) = (self.block + 1, 0),
                // Past the last block: a new one.
                None => {
                    self.blocks
                        .push(vec![0u64; BLOCK.max(words)].into_boxed_slice());
                    break;
                }
            }
        }
        let at = self.blocks[self.block][self.used..]
            .as_mut_ptr()
            .cast::<u8>();
        self.used += words;
        // SAFETY: `bytes` readable at `from` (the caller's), `words * 8`
        // writable at `at`; distinct memory.
        unsafe { std::ptr::copy_nonoverlapping(from, at, bytes) };
        at
    }

    /// A copy of `items`, or null for none.
    fn copy<T: Copy>(&mut self, items: &[T]) -> *const T {
        const { assert!(align_of::<T>() <= 8) };
        if items.is_empty() {
            return std::ptr::null();
        }
        self.copy_bytes(items.as_ptr().cast(), size_of_val(items))
            .cast()
    }

    /// A copy of `count` items at `at` (null or none: null).
    pub(super) fn values<T: Copy>(&mut self, at: *const T, count: u32) -> *const T {
        if at.is_null() || count == 0 {
            return std::ptr::null();
        }
        // SAFETY: the title passes `count` items at `at`.
        self.copy(unsafe { std::slice::from_raw_parts(at, count as usize) })
    }

    fn reset(&mut self) {
        (self.block, self.used) = (0, 0);
    }

    /// The arena's used words, copied: the blocks' addresses (what the
    /// commands' pointers name) and their bytes, which stay as they were
    /// when the next recording reuses the blocks.
    fn snapshot(&self) -> (Vec<usize>, Vec<Box<[u64]>>) {
        let last = self.block.min(self.blocks.len().saturating_sub(1));
        let used = &self.blocks[..self.blocks.len().min(last + 1)];
        let bases = used.iter().map(|b| b.as_ptr() as usize).collect();
        let copies = used
            .iter()
            .enumerate()
            .map(|(k, b)| {
                let words = if k == self.block { self.used } else { b.len() };
                b[..words.min(b.len())].to_vec().into_boxed_slice()
            })
            .collect();
        (bases, copies)
    }
}

/// What a list records into on the title's thread.
#[derive(Default)]
pub(super) struct Recorder {
    cmds: Vec<Cmd>,
    arena: Arena,
    /// Pipelines the calls named, held until the translation.
    pins: Vec<usize>,
}

/// A list's deferred recording: written by the one thread recording into
/// the list (D3D12's rule), read by the translation once the list is
/// closed.
pub(super) struct Deferred {
    /// Whether this recording defers (decided when the list is made or
    /// reset, so a recording is never half one way).
    deferring: AtomicBool,
    /// The thread replaying the list's calls ([`me`], 0 for none): its calls
    /// into the list run at once, and other threads that ask for the list's
    /// host lists wait for the translation.
    replaying: std::sync::atomic::AtomicUsize,
    recorder: UnsafeCell<Recorder>,
    /// The translation of the closed recording, kept once done for the
    /// memory it hands back.
    job: Mutex<Option<Arc<Job>>>,
}

impl Default for Deferred {
    fn default() -> Self {
        Deferred {
            deferring: AtomicBool::new(on()),
            replaying: std::sync::atomic::AtomicUsize::new(0),
            recorder: UnsafeCell::default(),
            job: Mutex::new(None),
        }
    }
}

fn deferred<'a>(this: This) -> &'a Deferred {
    // SAFETY: the title passes one of our lists.
    unsafe { &(*this.cast::<List>()).defer }
}

/// Writes the call `f` makes down instead of translating it, if the list
/// defers: true then.
#[inline]
pub(super) fn record(this: This, f: impl FnOnce(&mut Arena) -> Cmd) -> bool {
    if this.is_null() {
        return false;
    }
    let d = deferred(this);
    if !d.deferring.load(Relaxed) || d.replaying.load(Relaxed) != 0 {
        return false;
    }
    // SAFETY: only the thread recording into the list touches its recorder
    // (D3D12: one at a time), and no translation of it runs (`replaying`).
    let r = unsafe { &mut *d.recorder.get() };
    let cmd = f(&mut r.arena);
    r.cmds.push(cmd);
    true
}

/// Writes host work (the words of a `tarpon_metal::external::Work`) down at
/// the list's current position, if the list defers: true then, and the
/// list owns the work's context until it is replayed
/// ([`crate::external::replay_metal_work`]). False (nothing written) when
/// the list does not defer or is being translated: the caller records the
/// work at once, as before.
pub(crate) fn record_external(this: This, words: [usize; 4]) -> bool {
    record(this, |_| Cmd::MetalWork(words))
}

/// Holds a reference on `pipeline` until the recording is translated.
pub(super) fn pin(this: This, pipeline: This) {
    let d = deferred(this);
    if pipeline.is_null() || !d.deferring.load(Relaxed) || d.replaying.load(Relaxed) != 0 {
        return;
    }
    if crate::object::try_add_ref(pipeline) {
        // SAFETY: as in `record`.
        unsafe { &mut *d.recorder.get() }
            .pins
            .push(pipeline as usize);
    }
}

thread_local! {
    static ME: u8 = const { 0 };
}

/// This thread, as the list's `replaying` names it (never 0).
fn me() -> usize {
    ME.with(|m| std::ptr::from_ref(m) as usize)
}

/// The record copy of a CPU descriptor handle's (0 stays 0).
pub(super) fn record_copy(arena: &mut Arena, handle: u64, bytes: usize) -> u64 {
    if handle == 0 {
        return 0;
    }
    arena.copy_bytes(handle as *const u8, bytes) as u64
}

const RECORD: usize = size_of::<crate::descriptor::RtvRecord>();
/// A view record's bytes (`crate::descriptor::view` reads 12).
const VIEW_RECORD: usize = 16;

pub(super) fn targets(
    arena: &mut Arena,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) -> Cmd {
    let mut copies = [0u64; 8];
    let n = (count as usize).min(copies.len());
    if !handles.is_null() {
        for (i, c) in copies.iter_mut().enumerate().take(n) {
            let h = if one_range != 0 {
                // SAFETY: the title passes the first handle.
                (unsafe { *handles }) + 128 * i as u64
            } else {
                // SAFETY: the title passes `count` handles.
                unsafe { *handles.add(i) }
            };
            *c = record_copy(arena, h, RECORD);
        }
    }
    let n = if handles.is_null() { 0 } else { n };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    Cmd::Targets(
        n as u32,
        arena.copy(&copies[..n]),
        record_copy(arena, depth, RECORD),
    )
}

pub(super) fn clear_rtv(
    arena: &mut Arena,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) -> Cmd {
    Cmd::ClearRtv(
        record_copy(arena, handle, RECORD),
        arena.values(color, 1),
        count,
        arena.values(rects, count),
    )
}

pub(super) fn clear_dsv(
    arena: &mut Arena,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) -> Cmd {
    Cmd::ClearDsv(
        record_copy(arena, handle, RECORD),
        flags,
        depth,
        stencil,
        count,
        arena.values(rects, count),
    )
}

pub(super) fn clear_uav(
    arena: &mut Arena,
    float: bool,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const RECT,
) -> Cmd {
    Cmd::ClearUav(
        float,
        gpu,
        record_copy(arena, cpu, VIEW_RECORD),
        resource,
        arena.values(values, 1),
        count,
        arena.values(rects, count),
    )
}

/// The groups of an enhanced barrier call, with the barriers each points
/// to, copied: each copied group points to its copied barriers.
pub(super) fn barrier_groups(arena: &mut Arena, count: u32, groups: *const u8) -> Cmd {
    if groups.is_null() || count == 0 {
        return Cmd::BarrierGroups(count, std::ptr::null());
    }
    // SAFETY: the title passes `count` groups of 16 bytes.
    let mut copied: Vec<[u32; 4]> =
        unsafe { std::slice::from_raw_parts(groups.cast::<[u32; 4]>(), count as usize) }.to_vec();
    for g in &mut copied {
        let [kind, num, lo, hi] = *g;
        let at = (u64::from(lo) | u64::from(hi) << 32) as *const u8;
        if at.is_null() || num == 0 {
            continue;
        }
        // Global, texture, buffer barriers.
        let stride = match kind {
            0 => 16,
            1 => 64,
            _ => 40,
        };
        let copy = arena.copy_bytes(at, stride * num as usize) as u64;
        (g[2], g[3]) = (copy as u32, (copy >> 32) as u32);
    }
    Cmd::BarrierGroups(count, arena.copy(&copied).cast())
}

pub(super) fn copy_texture(
    arena: &mut Arena,
    dst: *const CopyLocation,
    at: [u32; 3],
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) -> Cmd {
    Cmd::CopyTexture(
        arena.values(dst, 1),
        at,
        arena.values(src, 1),
        arena.values(source_box, 1),
    )
}

/// Replays `cmds` into the list, in order, through the methods the title
/// called.
fn replay(this: This, cmds: &[Cmd], progress: &watchdog::Progress) {
    use super::state;
    for (at, &cmd) in cmds.iter().enumerate() {
        progress.at.store(at as u32, Relaxed);
        let code = cmd.code();
        progress.cmd.store(code, Relaxed);
        // `TARPON_TRANSLATE_PROFILE=1`: the command's translation, timed
        // by its kind (`crate::translate_prof`).
        let _timed = crate::translate_prof::time(code);
        #[cfg(test)]
        if !matches!(cmd, Cmd::MetalWork(..)) {
            crate::external::trace(|| format!("{:#x} cmd {code}", this as usize));
        }
        match cmd {
            Cmd::Draw(v, i, f, fi) => state::draw(this, v, i, f, fi),
            Cmd::DrawIndexed(n, i, f, b, fi) => state::draw_indexed(this, n, i, f, b, fi),
            Cmd::Dispatch(x, y, z) => state::dispatch(this, x, y, z),
            Cmd::DispatchX(x, y, z, flags) => super::dispatch_x(this, x, y, z, flags),
            Cmd::DispatchMesh(x, y, z) => state::dispatch_mesh(this, x, y, z),
            Cmd::DispatchMeshX(x, flags, indirect, payload) => {
                state::dispatch_mesh_x(this, x, flags, indirect, payload)
            }
            Cmd::Indirect {
                signature,
                max,
                arguments,
                offset,
                count,
                count_offset,
            } => {
                super::execute_indirect(
                    this,
                    signature,
                    max,
                    arguments,
                    offset,
                    count,
                    count_offset,
                );
            }
            Cmd::Table(true, slot, handle) => state::compute_table(this, slot, handle),
            Cmd::Table(false, slot, handle) => state::graphics_table(this, slot, handle),
            Cmd::Constant(true, slot, value, offset) => {
                state::compute_constant(this, slot, value, offset)
            }
            Cmd::Constant(false, slot, value, offset) => {
                state::graphics_constant(this, slot, value, offset)
            }
            Cmd::Constants(true, slot, values, count, offset) => {
                state::compute_constants(this, slot, count, values, offset)
            }
            Cmd::Constants(false, slot, values, count, offset) => {
                state::graphics_constants(this, slot, count, values, offset)
            }
            Cmd::View(true, slot, address) => state::compute_view(this, slot, address),
            Cmd::View(false, slot, address) => state::graphics_view(this, slot, address),
            Cmd::Pipeline(p) => super::set_pipeline(this, p),
            Cmd::Heaps(count, heaps) => state::heaps(this, count, heaps),
            Cmd::IndexBuffer(view) => state::index_buffer(this, view),
            Cmd::VertexBuffers(start, count, views) => {
                state::vertex_buffers(this, start, count, views)
            }
            Cmd::Topology(t) => state::topology(this, t),
            Cmd::Viewports(count, v) => state::viewports(this, count, v),
            Cmd::Scissors(count, r) => state::scissors(this, count, r),
            Cmd::BlendFactor(f) => state::blend_factor(this, f),
            Cmd::StencilRef(s) => state::stencil_ref(this, s),
            Cmd::DepthBounds(min, max) => super::depth_bounds(this, min, max),
            Cmd::Targets(count, copies, depth) => {
                let handles = if copies.is_null() {
                    &[][..]
                } else {
                    // SAFETY: `count` copies in the arena.
                    unsafe { std::slice::from_raw_parts(copies, count as usize) }
                };
                super::with_state(this, |list, s| s.set_targets(list, handles, depth));
            }
            Cmd::Barrier(count, barriers) => {
                super::with_span_ahead(span_ahead(&cmds[at + 1..]), || {
                    super::barrier(this, count, barriers);
                });
            }
            Cmd::BarrierGroups(count, groups) => {
                super::with_span_ahead(span_ahead(&cmds[at + 1..]), || {
                    super::barrier_groups(this, count, groups);
                });
            }
            Cmd::CopyBuffer(dst, dst_offset, src, src_offset, len) => {
                super::copy_buffer_region(this, dst, dst_offset, src, src_offset, len);
            }
            Cmd::CopyTexture(dst, [x, y, z], src, source_box) => {
                super::copy_texture_region(this, dst, x, y, z, src, source_box);
            }
            Cmd::CopyResource(dst, src) => super::copy_resource(this, dst, src),
            Cmd::Resolve(dst, dst_sub, src, src_sub, format) => {
                super::resolve(this, dst, dst_sub, src, src_sub, format)
            }
            Cmd::ClearRtv(handle, color, count, rects) => {
                super::clear_rtv(this, handle, color, count, rects)
            }
            Cmd::ClearDsv(handle, flags, depth, stencil, count, rects) => {
                super::clear_dsv(this, handle, flags, depth, stencil, count, rects);
            }
            Cmd::ClearUav(false, gpu, cpu, resource, values, count, rects) => {
                state::clear_unordered_uint(this, gpu, cpu, resource, values, count, rects);
            }
            Cmd::ClearUav(true, gpu, cpu, resource, values, count, rects) => {
                state::clear_unordered_float(this, gpu, cpu, resource, values, count, rects);
            }
            Cmd::CopyMemory(dst, src, len, flags) => super::copy_memory(this, dst, src, len, flags),
            Cmd::Write32(address, value, flush, flags) => {
                super::write32(this, address, value, flush, flags)
            }
            Cmd::Write64(address, value, flush, flags) => {
                super::write64(this, address, value, flush, flags)
            }
            Cmd::Wait32(address, comparison, reference, mask, flags) => {
                super::wait32(this, address, comparison, reference, mask, flags);
            }
            Cmd::Wait64(address, comparison, reference, flags) => {
                super::wait64(this, address, comparison, reference, flags)
            }
            Cmd::ResolveQueries(heap, kind, first, count, buffer, offset) => {
                super::resolve_queries(this, heap, kind, first, count, buffer, offset);
            }
            Cmd::MetalWork(words) => crate::external::replay_metal_work(this, words),
        }
    }
}

/// For a title barrier being replayed, with clamp group passes seated at
/// the start of a span (`crate::indirect::span_gate_enabled`): the records
/// of the indirect executions in `after` (the calls after it) up to the
/// span's end that a group pass could take (`super::groupable_records`).
fn span_ahead(after: &[Cmd]) -> Option<Vec<(u64, u64)>> {
    if !crate::indirect::span_gate_enabled() || !crate::indirect::groups_enabled() {
        return None;
    }
    Some(
        span_indirects(after)
            .filter_map(|(signature, max, arguments, offset, count)| {
                super::groupable_records(signature, max, arguments, offset, count)
            })
            .collect(),
    )
}

/// The indirect executions (signature, max, arguments, offset, count) of
/// `cmds` up to the end of the span they start in: the next barrier, or a
/// wait (which starts a host list of its own, `super::wait`).
fn span_indirects(cmds: &[Cmd]) -> impl Iterator<Item = (This, u32, This, u64, This)> + '_ {
    cmds.iter()
        .take_while(|c| {
            !matches!(
                c,
                Cmd::Barrier(..) | Cmd::BarrierGroups(..) | Cmd::Wait32(..) | Cmd::Wait64(..)
            )
        })
        .filter_map(|c| match *c {
            Cmd::Indirect {
                signature,
                max,
                arguments,
                offset,
                count,
                ..
            } => Some((signature, max, arguments, offset, count)),
            _ => None,
        })
}

/// What a translation replays: the calls and the pipelines they hold.
struct Work {
    cmds: Vec<Cmd>,
    pins: Vec<usize>,
    /// The recording closed before this one on the same thread, translated
    /// first (`TARPON_DEFER_ORDER`); let go once it is.
    after: Option<Arc<Job>>,
}

/// A closed recording's translation.
pub(super) struct Job {
    list: usize,
    /// Taken by the thread that runs it; the calls' memory, emptied, after.
    work: UnsafeCell<Work>,
    /// Queued, running, done.
    state: AtomicU8,
    done: (Mutex<bool>, Condvar),
    closed: Instant,
    /// `TARPON_DEFER_ORDER=thread`: the recording its thread closed next,
    /// given to the pool once this one is done, so that no thread of the
    /// pool waits for this one.
    next: Mutex<Option<Arc<Job>>>,
}

// SAFETY: `work` is touched by the one thread that won `state` (queued to
// running), then, once done, by the list's own thread after `settle`; the
// arena's pointers in it stay valid until the list is reset, which waits.
unsafe impl Send for Job {}
// SAFETY: as above.
unsafe impl Sync for Job {}

const QUEUED: u8 = 0;
const RUNNING: u8 = 1;
const DONE: u8 = 2;

impl Job {
    /// Runs it if no one has started it: true then.
    fn try_run(&self, by_pool: bool) -> bool {
        if self
            .state
            .compare_exchange(QUEUED, RUNNING, AcqRel, Acquire)
            .is_err()
        {
            return false;
        }
        // SAFETY: this thread won `state`.
        let work = unsafe { &mut *self.work.get() };
        // What the title recorded before on this thread is translated first,
        // as it was recorded first: a list's translation may look at what
        // an earlier one did (a texture it wrote, a copy it made in place).
        if let Some(before) = work.after.take() {
            before.wait_for(ORDER_WAITS);
        }
        let this = self.list as This;
        let started = Instant::now();
        STATS[WAITED_QUEUED].fetch_add((started - self.closed).as_nanos() as u64, Relaxed);
        let n = work.cmds.len();
        let judged = replay_on().then(|| judge_before(this, &work.cmds));
        let before = (replay_mode() == ReplayMode::Check).then(|| crate::list::host_prints(this));
        translate(this, &work.cmds, &mut work.pins, true);
        if let Some(judged) = judged {
            let prints = before.map(|b| prints_delta(&b, &crate::list::host_prints(this)));
            keep_after(judged, prints);
        }
        work.cmds.clear();
        let ns = started.elapsed().as_nanos() as u64;
        STATS[LISTS].fetch_add(1, Relaxed);
        STATS[COMMANDS].fetch_add(n as u64, Relaxed);
        STATS[TRANSLATE_NS].fetch_add(ns, Relaxed);
        STATS[LONGEST_NS].fetch_max(ns, Relaxed);
        if !by_pool {
            STATS[RUN_BY_JOINER].fetch_add(1, Relaxed);
        }
        self.state.store(DONE, Release);
        let mut done = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.done.1.notify_all();
        drop(done);
        // The thread's next recording may go now.
        let next = self.next.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(next) = next {
            pool::push(next);
        }
        true
    }

    /// Gives the pool `next` once this one is done (thread order): false if
    /// it is done already.
    fn chain(&self, next: &Arc<Job>) -> bool {
        let mut slot = self.next.lock().unwrap_or_else(|e| e.into_inner());
        // `try_run` marks it done before it takes `next`.
        if self.state.load(Acquire) == DONE {
            return false;
        }
        *slot = Some(next.clone());
        true
    }

    fn wait(&self) {
        self.wait_for(JOIN_WAITS);
    }

    /// Waits until it is done (or runs it), counted at `stat` and the one
    /// after (waits, nanoseconds).
    fn wait_for(&self, stat: usize) {
        if self.try_run(false) || self.state.load(Acquire) == DONE {
            return;
        }
        let started = Instant::now();
        let mut done = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            let (guard, timed_out) = self
                .done
                .1
                .wait_timeout(done, watchdog::REPORT)
                .unwrap_or_else(|e| e.into_inner());
            done = guard;
            if timed_out.timed_out() && !*done {
                watchdog::waiting(self.list, self.state.load(Acquire), started.elapsed());
            }
        }
        STATS[stat].fetch_add(1, Relaxed);
        STATS[stat + 1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// Replays `cmds` into the list with its calls running at once (and
/// closes it, at the title's `Close`), then lets the pipelines go.
fn translate(this: This, cmds: &[Cmd], pins: &mut Vec<usize>, close: bool) {
    let d = deferred(this);
    d.replaying.store(me(), Release);
    let progress = watchdog::begin(this, cmds.len(), close);
    replay(this, cmds, &progress);
    progress.at.store(cmds.len() as u32, Relaxed);
    if close {
        super::close_now(this);
    }
    d.replaying.store(0, Release);
    unpin(pins);
}

fn unpin(pins: &mut Vec<usize>) {
    for p in pins.drain(..) {
        crate::object::release_ref(p as This);
    }
}

/// At the title's `Close`: the recording goes to the pool (true), if the
/// list defers.
pub(super) fn close(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let d = deferred(this);
    if !d.deferring.load(Relaxed) || d.replaying.load(Relaxed) == me() {
        return false;
    }
    // A recording closed before (twice without a reset) is translated first.
    wait_job(d);
    // SAFETY: as in `record`.
    let r = unsafe { &mut *d.recorder.get() };
    let spare = d.job.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut cmds = spare
        // SAFETY: done (`wait_job`), so no thread runs it.
        .map(|j| std::mem::take(unsafe { &mut (*j.work.get()).cmds }))
        .unwrap_or_default();
    std::mem::swap(&mut cmds, &mut r.cmds);
    let before = order_by_thread()
        .then(|| LAST.with(|l| l.replace(None)))
        .flatten();
    let job = Arc::new(Job {
        list: this as usize,
        work: UnsafeCell::new(Work {
            cmds,
            pins: std::mem::take(&mut r.pins),
            after: before.clone(),
        }),
        state: AtomicU8::new(QUEUED),
        done: (Mutex::new(false), Condvar::new()),
        closed: Instant::now(),
        next: Mutex::new(None),
    });
    if order_by_thread() {
        LAST.with(|l| l.set(Some(job.clone())));
    }
    *d.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(job.clone());
    // In thread order it goes to the pool once the thread's recording
    // before it is translated.
    let chained = before.is_some_and(|b| b.chain(&job));
    if !chained {
        pool::push(job);
    }
    true
}

thread_local! {
    /// The last recording this thread closed (`TARPON_DEFER_ORDER`).
    static LAST: std::cell::Cell<Option<Arc<Job>>> = const { std::cell::Cell::new(None) };
}

/// `TARPON_DEFER_ORDER`: `thread` (the default) translates the lists one
/// thread closed in the order it closed them, as they were recorded before;
/// `any` lets them go in any order, all at once. What a list's translation
/// decides may follow from an earlier one's on the same thread (whether a
/// buffer goes in place, the textures the GPU writes at an address); the
/// tests find no difference, but in Grand Theft Auto VI a run in any order
/// hung in the loading screen with every thread waiting, which the tests do
/// not show yet, so `thread` stays the default until that is found (the
/// watchdog reports a translation that does not end, and where it is).
fn order_by_thread() -> bool {
    static THREAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *THREAD.get_or_init(|| std::env::var("TARPON_DEFER_ORDER").map_or(true, |v| v != "any"))
}

fn wait_job(d: &Deferred) {
    let job = d.job.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(job) = job {
        job.wait();
    }
}

/// Everything the list recorded is translated: its closed recording's
/// translation is waited for (or run here), and calls written down since
/// are replayed here. Nothing while the list replays (its own methods ask).
pub(crate) fn settle(this: This) {
    if this.is_null() {
        return;
    }
    let d = deferred(this);
    // Asked by the list's own replay: it is being translated, here. Any
    // other thread waits for the translation below.
    if d.replaying.load(Acquire) == me() {
        return;
    }
    wait_job(d);
    // SAFETY: called by the thread recording into the list, or with no
    // thread recording into it (a submission, a release).
    let r = unsafe { &mut *d.recorder.get() };
    if r.cmds.is_empty() {
        return;
    }
    // After what this thread closed before (`TARPON_DEFER_ORDER`).
    if order_by_thread() {
        let last = LAST.with(|l| {
            let last = l.take();
            l.set(last.clone());
            last
        });
        if let Some(last) = last {
            last.wait_for(ORDER_WAITS);
        }
    }
    // The pipelines stay held until the recording is closed (later calls
    // may draw with them) or the list reset.
    let mut cmds = std::mem::take(&mut r.cmds);
    STATS[FLUSHES].fetch_add(1, Relaxed);
    STATS[FLUSHED].fetch_add(cmds.len() as u64, Relaxed);
    translate(this, &cmds, &mut Vec::new(), false);
    cmds.clear();
    // SAFETY: as above; the replay wrote nothing down (`replaying`).
    unsafe { &mut *d.recorder.get() }.cmds = cmds;
}

/// At the title's `Reset` (after [`settle`]): the arena is reused, and the
/// new recording defers if the switch says so now.
pub(super) fn restart(this: This) {
    let d = deferred(this);
    // SAFETY: settled; the list's own thread.
    let r = unsafe { &mut *d.recorder.get() };
    // A recorded piece of host work was replayed (it owns a context).
    debug_assert!(!r.cmds.iter().any(|c| matches!(c, Cmd::MetalWork(..))));
    r.arena.reset();
    unpin(&mut r.pins);
    if let Some(job) = d.job.lock().unwrap_or_else(|e| e.into_inner()).take()
        && r.cmds.capacity() == 0
    {
        // SAFETY: done (`settle` waited).
        r.cmds = std::mem::take(unsafe { &mut (*job.work.get()).cmds });
    }
    d.deferring.store(on(), Relaxed);
}

/// At the list's last `Release` (after [`settle`]): what it held goes.
pub(super) fn forget(this: This) {
    let d = deferred(this);
    // SAFETY: settled, and the last reference.
    unpin(&mut unsafe { &mut *d.recorder.get() }.pins);
    d.job.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// The translation pool: `TARPON_DEFER_WORKERS` threads (default: half
/// the processors, 2 to 8), started with the first closed recording. A
/// thread done with a list looks for the next one for
/// `TARPON_DEFER_SPIN_US` (default 200) before it sleeps: the title closes
/// lists in bursts, and waking a sleeping thread takes a millisecond or two
/// under Wine (a list waited 1.7-2.8 ms in the queue in the list bench).
mod pool {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static QUEUE: (Mutex<std::collections::VecDeque<Arc<Job>>>, Condvar) = (
        Mutex::new(std::collections::VecDeque::new()),
        Condvar::new(),
    );
    /// Jobs in the queue, read without its lock by threads looking for one.
    static QUEUED: AtomicUsize = AtomicUsize::new(0);
    /// Threads asleep on the queue (changed under its lock).
    static ASLEEP: AtomicUsize = AtomicUsize::new(0);

    fn env(name: &str) -> Option<usize> {
        std::env::var(name).ok().and_then(|v| v.parse().ok())
    }

    /// Jobs queued and threads asleep now (the watchdog's report).
    pub(super) fn state() -> (usize, usize) {
        (QUEUED.load(Relaxed), ASLEEP.load(Relaxed))
    }

    pub(super) fn workers() -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            env("TARPON_DEFER_WORKERS")
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map_or(4, |n| n.get() / 2)
                        .clamp(2, 8)
                })
                .max(1)
        })
    }

    fn spin() -> std::time::Duration {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        std::time::Duration::from_micros(
            *US.get_or_init(|| env("TARPON_DEFER_SPIN_US").map_or(200, |n| n as u64)),
        )
    }

    pub(super) fn push(job: Arc<Job>) {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let n = workers();
            tracing::info!(
                threads = n,
                "deferred list recording: translation on a pool of threads"
            );
            for k in 0..n {
                let _ = std::thread::Builder::new()
                    .name(format!("tarpon-translate-{k}"))
                    .spawn(|| {
                        // `TARPON_HOST_QOS`: raised with the submit worker.
                        crate::cores::started(crate::cores::Role::Translate);
                        work()
                    });
            }
        });
        let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
        queue.push_back(job);
        QUEUED.fetch_add(1, Release);
        // A thread looking for work finds it without being woken.
        let wake = ASLEEP.load(Relaxed) > 0;
        drop(queue);
        if wake {
            QUEUE.1.notify_one();
        }
    }

    fn take() -> Arc<Job> {
        let looking = Instant::now();
        let spin = spin();
        loop {
            if QUEUED.load(Acquire) > 0 || looking.elapsed() >= spin {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(job) = queue.pop_front() {
                        QUEUED.fetch_sub(1, Relaxed);
                        return job;
                    }
                    if looking.elapsed() < spin {
                        break;
                    }
                    ASLEEP.fetch_add(1, Relaxed);
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                    ASLEEP.fetch_sub(1, Relaxed);
                }
            }
            std::hint::spin_loop();
        }
    }

    fn work() {
        loop {
            take().try_run(true);
        }
    }
}

/// Translations that take long, reported (`TARPON_DEFER_RECORD`): a list
/// translated or a wait for one that lasts [`watchdog::REPORT`] or longer is
/// logged with the list, the call being replayed, the thread, and the pool,
/// and again at every multiple of it, so a translation that never ends says
/// where it is.
mod watchdog {
    use super::*;

    /// A translation under way.
    pub(super) struct Progress {
        list: usize,
        calls: usize,
        close: bool,
        started: Instant,
        thread: String,
        /// The call being replayed (its index) and its method ([`NAMES`]).
        pub(super) at: std::sync::atomic::AtomicU32,
        pub(super) cmd: AtomicU8,
        /// Reports made of it.
        reported: std::sync::atomic::AtomicU32,
    }

    /// How long a translation or a wait for one runs before it is reported.
    pub(super) const REPORT: std::time::Duration = std::time::Duration::from_secs(5);

    static RUNNING: Mutex<Vec<Arc<Progress>>> = Mutex::new(Vec::new());

    /// A translation of `calls` calls of `list` begins on this thread;
    /// dropped, it is over.
    pub(super) fn begin(list: This, calls: usize, close: bool) -> Running {
        start();
        let p = Arc::new(Progress {
            list: list as usize,
            calls,
            close,
            started: Instant::now(),
            thread: thread_name(),
            at: std::sync::atomic::AtomicU32::new(0),
            cmd: AtomicU8::new(u8::MAX),
            reported: std::sync::atomic::AtomicU32::new(0),
        });
        RUNNING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(p.clone());
        Running(p)
    }

    pub(super) struct Running(Arc<Progress>);

    impl std::ops::Deref for Running {
        type Target = Progress;
        fn deref(&self) -> &Progress {
            &self.0
        }
    }

    impl Drop for Running {
        fn drop(&mut self) {
            let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
            running.retain(|p| !Arc::ptr_eq(p, &self.0));
            drop(running);
            let reported = self.0.reported.load(Relaxed);
            if reported > 0 {
                tracing::warn!(
                    list = format_args!("{:#x}", self.0.list),
                    secs = self.0.started.elapsed().as_secs_f64(),
                    "a list's translation reported as long ended"
                );
            }
        }
    }

    fn thread_name() -> String {
        let name = std::thread::current().name().unwrap_or("").to_owned();
        // SAFETY: no arguments.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        format!("{tid:#x} {name}")
    }

    /// A wait of this thread for `list`'s translation (in `state`) has
    /// lasted `waited`.
    pub(super) fn waiting(list: usize, state: u8, waited: std::time::Duration) {
        tracing::warn!(
            list = format_args!("{list:#x}"),
            state = ["queued", "running", "done"]
                .get(usize::from(state))
                .copied()
                .unwrap_or("?"),
            thread = thread_name(),
            secs = waited.as_secs_f64(),
            "a wait for a list's translation is long (TARPON_DEFER_RECORD)"
        );
        report();
    }

    fn start() {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("tarpon-translate-watch".into())
                .spawn(|| {
                    loop {
                        std::thread::sleep(std::time::Duration::from_secs(1));
                        report();
                    }
                });
        });
    }

    /// Logs the translations running for [`REPORT`] or longer, once per
    /// [`REPORT`] each, and the pool's state with them.
    fn report() {
        let running: Vec<Arc<Progress>> = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut any = false;
        for p in &running {
            let took = p.started.elapsed();
            let due = (took.as_secs() / REPORT.as_secs()) as u32;
            if due == 0 || p.reported.fetch_max(due, Relaxed) >= due {
                continue;
            }
            any = true;
            let at = p.at.load(Relaxed);
            let cmd = NAMES
                .get(usize::from(p.cmd.load(Relaxed)))
                .copied()
                .unwrap_or("none yet");
            tracing::warn!(
                list = format_args!("{:#x}", p.list),
                thread = %p.thread,
                secs = took.as_secs_f64(),
                call = at,
                calls = p.calls,
                method = cmd,
                closing = p.close && at as usize >= p.calls,
                "a list's translation is long (TARPON_DEFER_RECORD): where it is"
            );
        }
        if any {
            let (queued, asleep) = pool::state();
            tracing::warn!(
                translating = running.len(),
                threads = pool::workers(),
                queued,
                asleep,
                "the translation pool now"
            );
        }
    }
}

const LISTS: usize = 0;
const COMMANDS: usize = 1;
const TRANSLATE_NS: usize = 2;
const LONGEST_NS: usize = 3;
const RUN_BY_JOINER: usize = 4;
const JOIN_WAITS: usize = 5;
const JOIN_WAIT_NS: usize = 6;
const WAITED_QUEUED: usize = 7;
const FLUSHES: usize = 8;
const FLUSHED: usize = 9;
const ORDER_WAITS: usize = 10;
const ORDER_WAIT_NS: usize = 11;
// `Job::wait_for` counts the time in the counter after the waits'.
const _: () = assert!(JOIN_WAIT_NS == JOIN_WAITS + 1 && ORDER_WAIT_NS == ORDER_WAITS + 1);
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// The deferred translations since the last call: lists, commands,
/// nanoseconds translating, the longest list's, lists the joiner ran,
/// joins that waited and how long, nanoseconds lists waited in the queue,
/// open lists translated where asked and their commands, waits for the
/// list closed before on the same thread and how long.
pub(crate) fn take_stats() -> [u64; 12] {
    std::array::from_fn(|i| STATS[i].swap(0, Relaxed))
}

/// One line for the frame report, if any list deferred.
pub(crate) fn line(frames: f64) -> Option<String> {
    let [
        lists,
        cmds,
        ns,
        longest,
        joiner,
        waits,
        wait_ns,
        queued_ns,
        flushes,
        flushed,
        order_waits,
        order_ns,
    ] = take_stats();
    if lists == 0 && flushes == 0 {
        return None;
    }
    let ms = |ns: u64| ns as f64 / 1e6;
    let per = |a: u64, n: u64| if n == 0 { 0.0 } else { a as f64 / n as f64 };
    let (work, refused) = crate::external::take_work_counts();
    let work = if work + refused > 0 {
        format!(
            "; host work written down (TARPON_DEFER_RT_WORK=1) {:.1} (refused at replay {:.1})",
            work as f64 / frames,
            refused as f64 / frames
        )
    } else {
        String::new()
    };
    Some(format!(
        "deferred list recording (TARPON_DEFER_RECORD=1, {} threads), per frame: {:.1} lists, {:.0} calls translated in {:.1} ms ({:.0} us a list, {:.2} us a call, longest list {:.1} ms), {:.1} lists run by the thread that waited for them, {:.1} waits for a translation {:.2} ms, {:.0} us a list queued before its translation, {:.1} waits for the thread's list before {:.2} ms; open lists translated where asked {:.1} ({:.0} calls){}",
        pool::workers(),
        lists as f64 / frames,
        cmds as f64 / frames,
        ms(ns) / frames,
        per(ns, lists) / 1e3,
        per(ns, cmds) / 1e3,
        ms(longest),
        joiner as f64 / frames,
        waits as f64 / frames,
        ms(wait_ns) / frames,
        per(queued_ns, lists) / 1e3,
        order_waits as f64 / frames,
        ms(order_ns) / frames,
        flushes as f64 / frames,
        flushed as f64 / frames,
        work,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arena_keeps_its_copies_where_they_are_and_reuses_them_after_a_reset() {
        let mut arena = Arena::default();
        let first = arena.copy(&[1u32, 2, 3]);
        let mut kept = Vec::new();
        for i in 0..3 * BLOCK as u64 {
            kept.push((i, arena.copy(&[i])));
        }
        let big: Vec<u64> = (0..2 * BLOCK as u64).collect();
        let at = arena.copy(&big);
        // SAFETY: copies in the arena, which has not been reset.
        unsafe {
            assert_eq!(std::slice::from_raw_parts(first, 3), &[1, 2, 3]);
            for (i, p) in &kept {
                assert_eq!(**p, *i);
            }
            assert_eq!(std::slice::from_raw_parts(at, big.len()), &big[..]);
        }
        let blocks = arena.blocks.len();
        arena.reset();
        for i in 0..3 * BLOCK as u64 {
            arena.copy(&[i]);
        }
        arena.copy(&big);
        assert_eq!(arena.blocks.len(), blocks, "the blocks are reused");
        assert!(arena.copy::<u32>(&[]).is_null());
    }

    #[test]
    fn recorded_host_work_is_never_the_same_recording() {
        let work = Cmd::MetalWork([1, 2, 3, 4]);
        let arena = Arena::default();
        let side = ArenaSide::live(&arena.blocks);
        assert!(!same_cmd(&work, &Cmd::MetalWork([1, 2, 3, 4]), &side, &side));
        assert!(!same_cmd(&work, &Cmd::Dispatch(1, 1, 1), &side, &side));
        assert_eq!(usize::from(work.code()) + 1, NAMES.len());
        assert_eq!(NAMES[usize::from(work.code())], "MetalWork");
    }

    #[test]
    fn a_call_is_a_few_words() {
        assert!(size_of::<Cmd>() <= 56, "{}", size_of::<Cmd>());
    }

    /// A span's indirect executions, for a clamp group pass seated at its
    /// start, are those before the next barrier or wait, in order.
    #[test]
    fn a_span_ends_at_the_next_barrier_or_wait() {
        let indirect = |offset: u64| Cmd::Indirect {
            signature: std::ptr::null(),
            max: 1,
            arguments: std::ptr::null(),
            offset,
            count: std::ptr::null(),
            count_offset: 0,
        };
        let offsets = |cmds: &[Cmd]| -> Vec<u64> {
            span_indirects(cmds).map(|(_, _, _, at, _)| at).collect()
        };
        let ends = [
            Cmd::Barrier(0, std::ptr::null()),
            Cmd::BarrierGroups(0, std::ptr::null()),
            Cmd::Wait32(0, 0, 0, 0, 0),
            Cmd::Wait64(0, 0, 0, 0),
        ];
        for end in ends {
            let cmds = [
                indirect(0),
                Cmd::Draw(3, 1, 0, 0),
                Cmd::Dispatch(1, 1, 1),
                indirect(12),
                end,
                indirect(24),
            ];
            assert_eq!(offsets(&cmds), [0, 12]);
            assert_eq!(
                offsets(&cmds[4..]),
                [] as [u64; 0],
                "one starts with its end"
            );
            assert_eq!(offsets(&cmds[5..]), [24]);
        }
        assert_eq!(offsets(&[]), [] as [u64; 0]);
        // Not looked at with the switch off.
        crate::indirect::with_span_gate(false, || {
            assert!(span_ahead(&[indirect(0)]).is_none());
        });
    }

    /// The key (D9 step 2): the pipelines in order, the tables' compute
    /// flag and slot in order; a table's handle is data, not key.
    #[test]
    fn the_key_names_the_pipelines_and_the_tables() {
        let p1 = 0x11 as This;
        let p2 = 0x22 as This;
        let cmds = [
            Cmd::Pipeline(p1),
            Cmd::Table(true, 3, 0xAA),
            Cmd::Draw(1, 1, 1, 1),
            Cmd::Pipeline(p2),
            Cmd::Table(false, 0, 0xBB),
            Cmd::Table(true, 3, 0xCC),
        ];
        assert_eq!(
            key(&cmds),
            Key {
                pipelines: vec![p1, p2],
                tables: vec![(true, 3), (false, 0), (true, 3)],
            }
        );
        // Other handles: the same key (the hit compares the handles).
        let other = [
            Cmd::Pipeline(p1),
            Cmd::Table(true, 3, 0xDD),
            Cmd::Draw(1, 1, 1, 1),
            Cmd::Pipeline(p2),
            Cmd::Table(false, 0, 0xEE),
            Cmd::Table(true, 3, 0xFF),
        ];
        assert_eq!(key(&other), key(&cmds));
        assert_eq!(key(&[]), key(&[]));
    }

    /// The hit (D9 step 2): every command's bytes the translation reads
    /// compare field by field. The patchable ones (a table's handle, a
    /// root constant's value, a view's address) may differ; the payload
    /// bytes the commands name compare in their arenas, at equal sizes.
    #[test]
    fn a_hit_compares_every_command_byte() {
        let mut arena = Arena::default();
        let vp = arena.copy(&[1u32; size_of::<D3D12_VIEWPORT>() / 4]).cast();
        let other_vp = arena.copy(&[9u32; size_of::<D3D12_VIEWPORT>() / 4]).cast();
        let constants = arena.copy(&[1u32, 2, 3, 4]);
        let other_constants = arena.copy(&[9u32, 0, 0, 0]);
        let bases = ArenaSide::live(&arena.blocks).bases;
        let blocks = arena.blocks.clone();
        let cmds = [
            Cmd::Viewports(1, vp),
            Cmd::Constants(false, 2, constants, 1, 0),
            Cmd::Table(true, 0, 0x1234),
            Cmd::View(true, 1, 0x5678),
            Cmd::Dispatch(1, 1, 1),
        ];
        assert!(same_recording(
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        // The patchable fields differ: still the same recording.
        let patched = [
            Cmd::Viewports(1, vp),
            Cmd::Constants(false, 2, constants, 1, 0),
            Cmd::Table(true, 0, 0x9999),
            Cmd::View(true, 1, 0xAAAA),
            Cmd::Dispatch(1, 1, 1),
        ];
        assert!(same_recording(
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &patched,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        // A constant's value differs: patchable, still the same recording.
        let revalued = [
            Cmd::Viewports(1, vp),
            Cmd::Constants(false, 2, other_constants, 1, 0),
            Cmd::Table(true, 0, 0x1234),
            Cmd::View(true, 1, 0x5678),
            Cmd::Dispatch(1, 1, 1),
        ];
        assert!(same_recording(
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &revalued,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        // A viewport's bytes differ: the payload bytes differ.
        let other_viewport = [Cmd::Viewports(1, other_vp)];
        assert!(!same_recording(
            &[Cmd::Viewports(1, vp)],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &other_viewport,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        assert!(same_recording(
            &other_viewport,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &other_viewport,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        // A structural field differs: not the same recording.
        let other_slot = [Cmd::Constants(false, 3, constants, 1, 0)];
        assert!(!same_recording(
            &[Cmd::Constants(false, 2, constants, 1, 0)],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &other_slot,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        let shorter = [
            Cmd::Constants(false, 2, constants, 1, 0),
            Cmd::Dispatch(1, 1, 1),
        ];
        assert!(!same_recording(
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &shorter,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        // Two arenas, the same bytes at different addresses: equal —
        // a pointer compares where it points, never at its address.
        let mut other_arena = Arena::default();
        let filler = other_arena.copy(&[0u64; 8]);
        assert!(!filler.is_null());
        let vp2 = other_arena
            .copy(&[1u32; size_of::<D3D12_VIEWPORT>() / 4])
            .cast();
        let vp2s = other_arena
            .copy(&[9u32; size_of::<D3D12_VIEWPORT>() / 4])
            .cast();
        let bases2 = ArenaSide::live(&other_arena.blocks).bases;
        let blocks2 = other_arena.blocks.clone();
        let same = [Cmd::Viewports(1, vp), Cmd::Viewports(1, vp2)];
        assert!(same_recording(
            &same[..1],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &same[1..],
            &ArenaSide {
                bases: bases2.clone(),
                blocks: &blocks2
            }
        ));
        let different = [Cmd::Viewports(1, vp), Cmd::Viewports(1, vp2s)];
        assert!(!same_recording(
            &different[..1],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &different[1..],
            &ArenaSide {
                bases: bases2.clone(),
                blocks: &blocks2
            }
        ));
        // Nulls on both sides are equal; one null is not.
        assert!(same_recording(
            &[Cmd::Viewports(0, std::ptr::null())],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &[Cmd::Viewports(0, std::ptr::null())],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        assert!(!same_recording(
            &[Cmd::Viewports(0, std::ptr::null())],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &[Cmd::Viewports(1, vp)],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
    }

    /// The enhanced barrier groups compare their kinds, counts and the
    /// barriers each points to at their arena copies — the same bytes
    /// in another arena at another address are the same groups; a
    /// group's pointer word itself is not compared.
    #[test]
    fn the_groups_compare_their_barriers_not_their_pointer_words() {
        let mut arena = Arena::default();
        let barriers = arena.copy(&[0x55u32; 4]);
        let at = barriers as *const u8 as u64;
        let group = |at: u64| [0u32, 1, at as u32, (at >> 32) as u32];
        let groups = arena.copy(&[group(at)]);
        let bases = ArenaSide::live(&arena.blocks).bases;
        let blocks = arena.blocks.clone();
        let cmds = [Cmd::BarrierGroups(1, groups.cast())];
        assert!(same_recording(
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        // The same barrier bytes in another arena: the same groups.
        let mut other_arena = Arena::default();
        let filler = other_arena.copy(&[0u64; 8]);
        assert!(!filler.is_null());
        let barriers2 = other_arena.copy(&[0x55u32; 4]);
        let groups2 = other_arena.copy(&[group(barriers2 as *const u8 as u64)]);
        let other_barriers = other_arena.copy(&[0x56u32; 4]);
        let groups3 = other_arena.copy(&[group(other_barriers as *const u8 as u64)]);
        let bases2 = ArenaSide::live(&other_arena.blocks).bases;
        let blocks2 = other_arena.blocks.clone();
        let across = [
            Cmd::BarrierGroups(1, groups.cast()),
            Cmd::BarrierGroups(1, groups2.cast()),
        ];
        assert!(same_recording(
            &across[..1],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &across[1..],
            &ArenaSide {
                bases: bases2.clone(),
                blocks: &blocks2
            }
        ));
        // Different barrier bytes: not the same groups.
        let different = [
            Cmd::BarrierGroups(1, groups.cast()),
            Cmd::BarrierGroups(1, groups3.cast()),
        ];
        assert!(!same_recording(
            &different[..1],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &different[1..],
            &ArenaSide {
                bases: bases2.clone(),
                blocks: &blocks2
            }
        ));
        // A group's count differs: not the same groups.
        let counted = [Cmd::BarrierGroups(2, groups.cast())];
        assert!(!same_recording(
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &counted,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        // Nulls on both sides are equal; one null is not.
        assert!(same_recording(
            &[Cmd::BarrierGroups(0, std::ptr::null())],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &[Cmd::BarrierGroups(0, std::ptr::null())],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
        assert!(!same_recording(
            &[Cmd::BarrierGroups(1, std::ptr::null())],
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            },
            &cmds,
            &ArenaSide {
                bases: bases.clone(),
                blocks: &blocks
            }
        ));
    }

    /// The verdict a closed recording gets against the kept one: cold with
    /// nothing kept, a hit with its patches counted when only a table, a
    /// view or a root constant differs, a shape miss when a field the
    /// translation reads differs. The kept side is the snapshot, which
    /// survives the arena's reuse.
    #[test]
    fn the_verdict_counts_the_patches_and_names_the_misses() {
        let record = |value: u32, table: u64, slot: u32, groups: u32| {
            let mut arena = Arena::default();
            let constants = arena.copy(&[value, 2, 3, 4]);
            let cmds = vec![
                Cmd::Pipeline(0x11 as This),
                Cmd::Table(true, slot, table),
                Cmd::Constants(true, 1, constants, 4, 0),
                Cmd::Dispatch(groups, 1, 1),
            ];
            (cmds, arena)
        };
        let keep = |cmds: &[Cmd], arena: &Arena| {
            let (bases, blocks) = arena.snapshot();
            Kept {
                key: key(cmds),
                cmds: cmds.to_vec(),
                bases,
                blocks,
                prints: None,
            }
        };
        let (first, arena) = record(1, 0xA0, 0, 8);
        assert_eq!(judge(&first, &arena, None), Verdict::Cold);
        let kept = keep(&first, &arena);
        // The same recording, in another arena at other addresses.
        let (same, same_arena) = record(1, 0xA0, 0, 8);
        assert_eq!(
            judge(&same, &same_arena, Some(&kept)),
            Verdict::Hit { patched: 0 }
        );
        // Another table and another constant: two patches.
        let (moved, other) = record(7, 0xB0, 0, 8);
        assert_eq!(
            judge(&moved, &other, Some(&kept)),
            Verdict::Hit { patched: 2 }
        );
        // Another slot changes the key's layout: a miss.
        let (slot, other) = record(1, 0xA0, 5, 8);
        assert_eq!(judge(&slot, &other, Some(&kept)), Verdict::Shape);
        // Another dispatch size is a field the translation reads: a miss.
        let (size, other) = record(1, 0xA0, 0, 9);
        assert_eq!(judge(&size, &other, Some(&kept)), Verdict::Shape);
        // The kept side survives its arena being reset and reused.
        let mut arena = arena;
        arena.reset();
        arena.copy(&[99u32; 4]);
        assert_eq!(
            judge(&same, &same_arena, Some(&kept)),
            Verdict::Hit { patched: 0 }
        );
    }

    /// The switch's values: `1` verdicts, `2` the emission, `check`.
    #[test]
    fn the_replay_switch_reads_its_modes() {
        assert_eq!(replay_mode_from(None), ReplayMode::Off);
        assert_eq!(replay_mode_from(Some("0")), ReplayMode::Off);
        assert_eq!(replay_mode_from(Some("1")), ReplayMode::Verdicts);
        assert_eq!(replay_mode_from(Some("2")), ReplayMode::Emit);
        assert_eq!(replay_mode_from(Some("check")), ReplayMode::Check);
        assert_eq!(replay_mode_from(Some("yes")), ReplayMode::Off);
    }

    /// The side state a translation left: the counts' differences, per
    /// host list, and the first place two of them differ.
    #[test]
    fn the_side_state_of_two_translations_compares_field_by_field() {
        let before = [[10, 4, 0, 0, 0, 0, 0, 0, 0]];
        let after = [[13, 5, 7, 1, 2, 1, 3, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1]];
        let kept = prints_delta(&before, &after);
        assert_eq!(kept[0], [3, 1, 7, 1, 2, 1, 3, 0, 0]);
        // A second list starts from nothing.
        assert_eq!(kept[1], [1; 9]);
        // The same recording into a list that started at other epochs.
        let before2 = [[100, 40, 0, 0, 0, 0, 0, 0, 0]];
        let after2 = [[103, 41, 7, 1, 2, 1, 3, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1]];
        assert_eq!(prints_diff(&kept, &prints_delta(&before2, &after2)), None);
        // One more deferred step: field 2 of list 0.
        let mut other = prints_delta(&before2, &after2);
        other[0][2] += 1;
        assert_eq!(prints_diff(&kept, &other), Some((0, 2)));
        // A twin in the second list: field 7 of list 1.
        let mut twin = prints_delta(&before2, &after2);
        twin[1][7] += 1;
        assert_eq!(prints_diff(&kept, &twin), Some((1, 7)));
        // Another number of host lists.
        assert_eq!(prints_diff(&kept, &kept[..1]), Some((1, usize::MAX)));
    }

    /// `keep_after` keeps the recording with its prints, so the next hit
    /// compares against them; a hit with equal prints is not a mismatch.
    #[test]
    fn a_kept_recording_carries_its_prints_to_the_next_hit() {
        let record = |value: u32| {
            let mut arena = Arena::default();
            let constants = arena.copy(&[value, 2, 3, 4]);
            let cmds = vec![
                Cmd::Pipeline(0x7711 as This),
                Cmd::Table(true, 9, 0xA0),
                Cmd::Constants(true, 1, constants, 4, 0),
                Cmd::Dispatch(3, 1, 1),
            ];
            (cmds, arena)
        };
        let prints = vec![[1, 1, 2, 0, 1, 1, 0, 0, 0]];
        let (cmds, arena) = record(1);
        let hash = key_hash(&key(&cmds));
        let (bases, blocks) = arena.snapshot();
        let judged = Judged {
            verdict: Verdict::Cold,
            hash,
            found: None,
            fresh: Kept {
                key: key(&cmds),
                cmds: cmds.clone(),
                bases,
                blocks,
                prints: None,
            },
        };
        keep_after(judged, Some(prints.clone()));
        let found = KEPT.lock().unwrap().as_ref().unwrap().get(&hash).cloned();
        let found = found.expect("kept");
        assert_eq!(found.prints.as_ref(), Some(&prints));
        // The next recording of it: a hit with one patch.
        let (next, next_arena) = record(5);
        assert_eq!(
            judge(&next, &next_arena, Some(&found)),
            Verdict::Hit { patched: 1 }
        );
    }
}
