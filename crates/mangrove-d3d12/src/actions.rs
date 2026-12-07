//! Store actions of render passes. Each attachment of a pass stores its
//! touched tiles at the pass's end (`draw::pass_info`); with the load at a
//! pass's start that is most of what a pass costs the GPU past its draws at
//! 4K (a pass opened again behind a dispatch: 148-354 us at 2560x1440 with
//! six RGBA8 targets and a depth on our fork's bench, `tests/passes.rs`). The load side of a
//! discard is `draw::discards` (`MANGROVE_D3D12_DISCARDS`).
//!
//! With `MANGROVE_D3D12_DISCARD_STORES=1` (off by default) an attachment of
//! a draw pass stores nothing (`MTLStoreActionDontCare`) where, after the
//! pass's last draw, the submission's lists discard its texture
//! (`DiscardResource`, `Cmd::Discard`) or clear all of what it attaches
//! before anything could read it ([`next_overwrite`]). Draws, dispatches,
//! indirect work and recorded Metal work could read any texture; copies
//! from the texture and UAV clears of it read or keep it; a clear-only pass
//! loads the plane it leaves (a depth clear of a depth-stencil texture, the
//! stencil). The look goes on through state, barriers, heap translations,
//! copies into the texture and other textures' clears, copies and
//! discards, through the submission's later lists, and gives up after
//! [`SCAN_MAX`] commands. D3D12 orders a list's clears and draws of the
//! same targets and the lists of a submission; another queue reads what a
//! pass wrote only behind a fence signalled after the submission, by when
//! the discard or clear has replaced it. A kept clear
//! (`MANGROVE_D3D12_CLEARS_AHEAD`) still replaces it before anything that
//! could read it.
//!
//! The pass's encoder is made only where the pass ends
//! (`submit::Batch::pass_encoder`), so that the store actions are decided
//! knowing what came after its last draw; its draws and fence commands are
//! kept for it until then, which takes `MANGROVE_D3D12_LEAN=2` (an
//! encoder's commands kept until it ends). A pass whose encoder a draw
//! needs at once (a geometry pipeline's draw, draws not kept with the
//! others where `MANGROVE_D3D12_LEAN` is below 2, labelled work) stores as
//! before, and so do clear-only passes (a kept clear's pass is made later
//! than its command).
//!
//! With the switch or `MANGROVE_FRAME_BUDGET=1`, each present prints what
//! the frame's passes loaded and stored, the stores the switch leaves out
//! (or would), stencil planes no draw of their pass tests or writes,
//! multisampled passes and resolves ([`log_frame`]; once a second where
//! nothing presents).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;
use mangrove_metal::render::{self as rm, RenderPassInfo};
use submit::{Batch, Open};

/// Whether an attachment that nothing reads before its texture is
/// discarded or cleared stores nothing (`MANGROVE_D3D12_DISCARD_STORES=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MANGROVE_D3D12_DISCARD_STORES").is_some_and(|v| v == "1");
        if on {
            eprintln!(
                "mangrove-d3d12: an attachment nothing reads before its texture is discarded or cleared \
                 stores nothing (MANGROVE_D3D12_DISCARD_STORES=1)"
            );
        }
        on
    })
}

/// Whether passes' attachments are counted ([`on`] or [`memoryless`] or
/// `MANGROVE_FRAME_BUDGET=1`).
pub(crate) fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on() || memoryless() || std::env::var_os("MANGROVE_FRAME_BUDGET").is_some_and(|v| v != "0")
    })
}

/// Whether a render target nothing reads after the pass that writes it is
/// made memoryless (`MANGROVE_D3D12_MEMORYLESS=1`, off by default; D4 step
/// 2 of `plan-four-developments-2026-12-06.md`). A memoryless texture has no
/// device memory of its own ([`mangrove_metal::STORAGE_MEMORYLESS`]): it is
/// an attachment of a render pass and nothing else, its contents living and
/// dying with the pass. This decides which textures qualify (the decision
/// half); making one a memoryless attachment is the follow-up.
pub(crate) fn memoryless() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MANGROVE_D3D12_MEMORYLESS").is_some_and(|v| v == "1");
        if on {
            eprintln!(
                "mangrove-d3d12: a render target nothing reads after its pass is decided memoryless \
                 (MANGROVE_D3D12_MEMORYLESS=1)"
            );
        }
        on
    })
}

/// Textures whose reads were looked for, by their base handle: whether any
/// copy of the submission's lists names them. The first frame's proof, cached
/// by identity (the plan's "per-texture decision at the first frame, cached
/// by texture identity"). A descriptor naming one later only takes it out
/// again ([`is_memoryless`] asks [`crate::maybe_viewed`] live; the bit is
/// never cleared).
static UNREAD: Mutex<Option<std::collections::HashMap<Handle, bool>>> = Mutex::new(None);

/// Whether a command of the lists names `base` in a copy (its source, or the
/// texture a copy writes into): a copy needs the texture's device memory, so
/// a texture any copy names is no memoryless candidate.
fn named_in_a_copy(c: &Cursor, base: Handle) -> bool {
    let hits = |h: Handle| h != 0 && textures::base_of(h) == base;
    c.lists
        .iter()
        .flat_map(|recorded| recorded.cmds.iter())
        .any(|cmd| match cmd {
            Cmd::TextureToBuffer { src, .. } => hits(*src),
            Cmd::TextureToTexture { src, dst, .. } => hits(*src) || hits(*dst),
            Cmd::BufferToTexture { dst, .. } => hits(*dst),
            _ => false,
        })
}

/// The proof behind [`is_memoryless`]: no descriptor ever names `base` (an
/// SRV or UAV samples or writes it; [`crate::maybe_viewed`], asked live — the
/// bit is never cleared) and no copy of the submission's lists takes or fills
/// it ([`named_in_a_copy`], looked for once and cached, [`UNREAD`]). The
/// read/write sets of D2 step 2 refine this with what a dispatch reaches; a
/// texture a descriptor names is already out.
fn unread(c: &Cursor, base: Handle) -> bool {
    if crate::maybe_viewed(base) {
        return false;
    }
    let mut decided = UNREAD.lock().unwrap_or_else(|e| e.into_inner());
    let decided = decided.get_or_insert_with(std::collections::HashMap::new);
    if let Some(&copy_free) = decided.get(&base) {
        return copy_free;
    }
    let copy_free = !named_in_a_copy(c, base);
    decided.insert(base, copy_free);
    copy_free
}

/// Whether `base` is a memoryless candidate: nothing reads it after the pass
/// that writes it ([`unread`]), where [`memoryless`] is on.
pub(crate) fn is_memoryless(c: &Cursor, base: Handle) -> bool {
    memoryless() && base != 0 && unread(c, base)
}

/// Commands [`next_overwrite`] looks at, at most, after a pass.
pub(crate) const SCAN_MAX: usize = 4096;

/// The plane an attachment is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plane {
    Color,
    Depth,
    Stencil,
}

/// An attachment's subresources: its texture (not a view's), level,
/// slices, plane.
#[derive(Clone, Copy, Debug)]
struct Att {
    texture: Handle,
    level: u32,
    slice: u32,
    count: u32,
    plane: Plane,
}

impl Att {
    fn of(t: &views::Target, plane: Plane) -> Att {
        Att {
            texture: textures::base_of(t.texture),
            level: u32::from(t.level),
            slice: u32::from(t.slice),
            count: u32::from(t.count.max(1)),
            plane,
        }
    }

    /// Whether a clear of `t` (each of its slices) covers all of it.
    fn cleared_by(&self, t: &views::Target) -> bool {
        let t = Att::of(t, self.plane);
        t.texture == self.texture
            && t.level == self.level
            && t.slice <= self.slice
            && self.slice + self.count <= t.slice + t.count
    }

    /// Whether a clear of `t` attaches any of its subresources.
    fn touched_by(&self, t: &views::Target) -> bool {
        let t = Att::of(t, self.plane);
        t.texture == self.texture
            && t.level == self.level
            && t.slice < self.slice + self.count
            && self.slice < t.slice + t.count
    }
}

/// Where an attachment's actions are in a pass's description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Color(usize),
    Depth,
    Stencil,
}

/// A pass's attachments: where, what, its plane's index in the counts
/// (colour, depth, stencil), and the bytes of all of it.
fn attachments(
    colors: &[views::Target],
    depth: Option<&views::Target>,
    info: &RenderPassInfo,
) -> Vec<(Slot, Att, usize, u64)> {
    let mut out = Vec::with_capacity(colors.len() + 2);
    for (i, t) in colors.iter().enumerate().take(8) {
        let bpp = color_bytes(u32::from(t.format));
        out.push((Slot::Color(i), Att::of(t, Plane::Color), 0, bytes(t, bpp)));
    }
    if let Some(t) = depth {
        let bpp = if u32::from(t.format) == 250 { 2 } else { 4 };
        out.push((Slot::Depth, Att::of(t, Plane::Depth), 1, bytes(t, bpp)));
        if info.stencil.texture != 0 {
            out.push((Slot::Stencil, Att::of(t, Plane::Stencil), 2, bytes(t, 1)));
        }
    }
    out
}

/// Bytes of all of `t` at `bpp` a sample.
fn bytes(t: &views::Target, bpp: u64) -> u64 {
    u64::from(t.width)
        * u64::from(t.height)
        * u64::from(t.count.max(1))
        * u64::from(t.samples.max(1))
        * bpp
}

/// Bytes a texel of a colour `MTLPixelFormat` takes (4 where not known).
fn color_bytes(metal: u32) -> u64 {
    match metal {
        1 | 10..=14 => 1,
        20..=25 | 30..=34 | 40..=43 => 2,
        103..=105 | 110..=115 => 8,
        123..=125 => 16,
        _ => 4,
    }
}

fn load_of(info: &RenderPassInfo, s: Slot) -> u32 {
    match s {
        Slot::Color(i) => info.colors[i].load_action,
        Slot::Depth => info.depth.load_action,
        Slot::Stencil => info.stencil.load_action,
    }
}

fn store_of(info: &mut RenderPassInfo, s: Slot) -> &mut u32 {
    match s {
        Slot::Color(i) => &mut info.colors[i].store_action,
        Slot::Depth => &mut info.depth.store_action,
        Slot::Stencil => &mut info.stencil.store_action,
    }
}

/// `MTLStoreActionDontCare`.
pub(crate) const STORE_DONT_CARE: u32 = 0;

/// Where the submission's lists are being encoded: its lists, the one
/// being run and its command (`exec::run`). Kept only where [`counting`].
#[derive(Default)]
pub(crate) struct Cursor {
    pub lists: Vec<Arc<Recorded>>,
    pub list: usize,
    pub at: usize,
}

impl Cursor {
    /// The command being run: (list, command).
    pub(crate) fn here(&self) -> (usize, usize) {
        (self.list, self.at)
    }

    /// Starts on `lists` (the submission's).
    pub(crate) fn lists(&mut self, lists: &[Arc<Recorded>]) {
        if counting() {
            self.lists = lists.to_vec();
        }
    }
}

/// Why an attachment's contents are not needed after its pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    Discarded,
    Cleared,
}

/// How the contents of `a` are next replaced after command `from` of the
/// lists, before anything could read them: its texture discarded or all
/// of it cleared; `None` where something could read them first, or the
/// lists end.
fn next_overwrite(c: &Cursor, from: (usize, usize), a: &Att) -> Option<Why> {
    let mut left = SCAN_MAX;
    let (list, at) = from;
    for (k, recorded) in c.lists.iter().enumerate().skip(list) {
        let start = if k == list { at + 1 } else { 0 };
        for cmd in recorded.cmds.iter().skip(start) {
            left -= 1;
            if left == 0 {
                return None;
            }
            match cmd {
                Cmd::Heaps(_)
                | Cmd::Pipeline(_)
                | Cmd::Constants { .. }
                | Cmd::Table { .. }
                | Cmd::RootView { .. }
                | Cmd::Targets { .. }
                | Cmd::Topology(_)
                | Cmd::Viewports(_)
                | Cmd::Scissors(_)
                | Cmd::VertexBuffers { .. }
                | Cmd::IndexBuffer(_)
                | Cmd::BlendFactor(_)
                | Cmd::StencilRef(_)
                | Cmd::Barrier { .. }
                | Cmd::Translate(_)
                | Cmd::Queue(_)
                | Cmd::CopyBuffer { .. }
                | Cmd::BufferToTexture { .. } => {}
                Cmd::TextureToBuffer { src, .. } | Cmd::TextureToTexture { src, .. } => {
                    if textures::base_of(*src) == a.texture {
                        return None;
                    }
                }
                Cmd::ClearUav { resource, .. } => {
                    if resource::of(Some(resource)).is_some_and(|r| r.texture == a.texture) {
                        return None;
                    }
                }
                Cmd::ClearColor { target, .. } => {
                    // Rectangles clear the whole view here
                    // (`ClearRenderTargetView`).
                    if a.plane == Plane::Color && a.cleared_by(target) {
                        return Some(Why::Cleared);
                    }
                }
                Cmd::ClearDepth {
                    target,
                    depth,
                    stencil,
                } => {
                    if a.plane != Plane::Color && a.touched_by(target) {
                        let clears = if a.plane == Plane::Depth {
                            depth.is_some()
                        } else {
                            stencil.is_some()
                        };
                        // Its clear-only pass loads the plane it leaves.
                        if !clears {
                            return None;
                        }
                        if a.cleared_by(target) {
                            return Some(Why::Cleared);
                        }
                    }
                }
                Cmd::Discard { texture } => {
                    if *texture == a.texture {
                        return Some(Why::Discarded);
                    }
                }
                Cmd::Draw { .. }
                | Cmd::DrawIndexed { .. }
                | Cmd::DispatchMesh(_)
                | Cmd::Indirect { .. }
                | Cmd::Dispatch(_)
                | Cmd::Metal(_) => return None,
            }
        }
    }
    None
}

/// Where a pass opens, with its load actions taken (`draw::open`): what it
/// loads, counted.
pub(crate) fn opened(
    info: &RenderPassInfo,
    colors: &[views::Target],
    depth: Option<&views::Target>,
    clear: bool,
) {
    if !counting() {
        return;
    }
    add(C::PASSES, 1);
    if clear {
        add(C::CLEAR_PASSES, 1);
    }
    if colors.iter().chain(depth).any(|t| t.samples > 1) {
        add(C::MULTISAMPLED, 1);
    }
    for (slot, _, k, size) in attachments(colors, depth, info) {
        add(C::ATTACHMENTS[k], 1);
        match load_of(info, slot) {
            rm::LOAD => {
                add(C::LOADS[k], 1);
                add(C::LOAD_BYTES, size);
            }
            rm::LOAD_DONT_CARE => add(C::NOT_LOADED[k], 1),
            _ => {}
        }
    }
}

/// A draw went to the open pass (`draw::draw`): its last write so far.
pub(crate) fn drew(batch: &mut Batch, stencil: bool) {
    if !counting() {
        return;
    }
    let here = batch.cursor.here();
    if let Open::Render(pass) = &mut batch.open {
        pass.last = here;
        pass.stencil_used |= stencil;
    }
}

/// How a pass's store actions are taken where it ends ([`ended`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum End {
    /// Its encoder is made now: what nothing reads is left unstored
    /// ([`on`]).
    Now,
    /// Its encoder put off was made before (a draw needed it): counted.
    Early,
    /// Its encoder was made where it opened: counted.
    Counted,
}

/// Where a pass ends: its attachments that nothing reads before they are
/// discarded or cleared, counted, and left unstored where its encoder is
/// made now ([`End::Now`]).
pub(crate) fn ended(c: &Cursor, pass: &draw::Pass, info: &mut RenderPassInfo, end: End) {
    if !counting() {
        return;
    }
    if pass.scratch {
        add(C::SCRATCH_DEPTH, 1);
    }
    if info.stencil.texture != 0 && !pass.stencil_used && info.stencil.load_action != rm::LOAD_CLEAR
    {
        add(C::STENCIL_IDLE, 1);
    }
    if end == End::Early {
        add(C::EARLY, 1);
    }
    for (slot, a, k, size) in attachments(&pass.colors, pass.depth.as_ref(), info) {
        // D4 step 2: a texture nothing reads after its pass is a memoryless
        // candidate (decided once, cached by identity); counted per plane.
        if memoryless() && is_memoryless(c, a.texture) {
            add(C::MEMORYLESS, 1);
            add(C::MEMORYLESS_BYTES, size);
        }
        // Clear-only passes store (a kept clear's pass is made later than
        // its command); our scratch depth is in no list.
        let why = if pass.clear_only || c.lists.is_empty() {
            None
        } else {
            next_overwrite(c, pass.last, &a)
        };
        if let Some(why) = why {
            add(
                if why == Why::Discarded {
                    C::STORES_DISCARDED[k]
                } else {
                    C::STORES_CLEARED[k]
                },
                1,
            );
            add(C::UNNEEDED_BYTES, size);
            UNNEEDED.fetch_add(1, Relaxed);
            if end == End::Now && on() {
                *store_of(info, slot) = STORE_DONT_CARE;
                add(C::NOT_STORED[k], 1);
                LEFT_OUT.fetch_add(1, Relaxed);
                continue;
            }
        }
        add(C::STORES[k], 1);
        add(C::STORE_BYTES, size);
    }
}

/// Attachments so far whose stores nothing needed, and of them those left
/// out, never reset (`test_stores_unneeded`).
static UNNEEDED: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn totals() -> (u64, u64) {
    (UNNEEDED.load(Relaxed), LEFT_OUT.load(Relaxed))
}

/// A `ResolveSubresource` (not implemented here, `stubs`).
pub(crate) fn resolve() {
    add(C::RESOLVES, 1);
}

// ---------------------------------------------------------------------------
// The counts.

/// Indices in [`COUNTS`]; by plane (colour, depth, stencil) where three.
mod c {
    pub const PASSES: usize = 0;
    pub const CLEAR_PASSES: usize = 1;
    pub const MULTISAMPLED: usize = 2;
    pub const SCRATCH_DEPTH: usize = 3;
    pub const STENCIL_IDLE: usize = 4;
    pub const EARLY: usize = 5;
    pub const RESOLVES: usize = 6;
    pub const LOAD_BYTES: usize = 7;
    pub const STORE_BYTES: usize = 8;
    pub const UNNEEDED_BYTES: usize = 9;
    pub const ATTACHMENTS: [usize; 3] = [10, 11, 12];
    pub const LOADS: [usize; 3] = [13, 14, 15];
    pub const NOT_LOADED: [usize; 3] = [16, 17, 18];
    pub const STORES: [usize; 3] = [19, 20, 21];
    pub const STORES_DISCARDED: [usize; 3] = [22, 23, 24];
    pub const STORES_CLEARED: [usize; 3] = [25, 26, 27];
    pub const NOT_STORED: [usize; 3] = [28, 29, 30];
    pub const MEMORYLESS: usize = 31;
    pub const MEMORYLESS_BYTES: usize = 32;
    pub const N: usize = 33;
}
use c as C;

static COUNTS: [AtomicU64; C::N] = [const { AtomicU64::new(0) }; C::N];

fn add(c: usize, n: u64) {
    COUNTS[c].fetch_add(n, Relaxed);
}

/// The counts since the last line, as a line over `per` frames or seconds.
fn line(per: f64, unit: &str) -> String {
    let v: Vec<u64> = COUNTS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let n = |c: usize| v[c] as f64 / per;
    let three = |c: [usize; 3]| {
        format!(
            "{:.1} ({:.1} color, {:.1} depth, {:.1} stencil)",
            n(c[0]) + n(c[1]) + n(c[2]),
            n(c[0]),
            n(c[1]),
            n(c[2])
        )
    };
    let mb = |c: usize| v[c] as f64 / per / 1e6;
    format!(
        "mangrove-d3d12 attachments per {unit} (MANGROVE_D3D12_DISCARD_STORES {}, \
         MANGROVE_D3D12_MEMORYLESS {}): {:.1} render passes \
         ({:.1} clear-only, {:.1} multisampled, {:.1} on a scratch depth); attachments {}; loaded {} \
         ({:.1} MB if whole), not loaded {}; stored {} ({:.1} MB if whole); stores nothing reads before \
         a discard {} or a clear {} ({:.1} MB if whole), left out {}; memoryless candidates {} \
         ({:.1} MB if whole); stencil planes in passes that \
         neither test nor write nor clear stencil {:.1}; passes whose encoder a draw needed before their \
         end {:.1}; resolves {:.1} (not implemented)",
        if on() { "on" } else { "off" },
        if memoryless() { "on" } else { "off" },
        n(C::PASSES),
        n(C::CLEAR_PASSES),
        n(C::MULTISAMPLED),
        n(C::SCRATCH_DEPTH),
        three(C::ATTACHMENTS),
        three(C::LOADS),
        mb(C::LOAD_BYTES),
        three(C::NOT_LOADED),
        three(C::STORES),
        mb(C::STORE_BYTES),
        three(C::STORES_DISCARDED),
        three(C::STORES_CLEARED),
        mb(C::UNNEEDED_BYTES),
        three(C::NOT_STORED),
        n(C::MEMORYLESS),
        mb(C::MEMORYLESS_BYTES),
        n(C::STENCIL_IDLE),
        n(C::EARLY),
        n(C::RESOLVES),
    )
}

/// At a present ([`counting`]): the frame's line.
pub(crate) fn log_frame() {
    if counting() {
        eprintln!("{}", line(1.0, "frame"));
    }
}

/// Once a second (`submit::report`) where nothing presented in it (a
/// test): the second's line.
pub(crate) fn log_second(presents: u64, secs: f64) {
    if counting() && presents == 0 && COUNTS[C::PASSES].load(Relaxed) > 0 {
        eprintln!("{}", line(secs, "second"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(texture: Handle, slice: u16, count: u16) -> views::Target {
        views::Target {
            texture,
            level: 0,
            samples: 1,
            slice,
            format: 70,
            count,
            width: 8,
            height: 8,
        }
    }

    #[test]
    fn a_clear_covers_the_slices_it_views_of_the_same_level() {
        let a = Att::of(&target(0x10, 1, 1), Plane::Color);
        assert!(a.cleared_by(&target(0x10, 0, 4)));
        assert!(a.cleared_by(&target(0x10, 1, 1)));
        assert!(!a.cleared_by(&target(0x10, 2, 2)));
        assert!(!a.cleared_by(&target(0x20, 0, 4)));
        let two = Att::of(&target(0x10, 1, 2), Plane::Color);
        assert!(!two.cleared_by(&target(0x10, 1, 1)));
        assert!(two.touched_by(&target(0x10, 2, 1)));
        assert!(!two.touched_by(&target(0x10, 3, 1)));
    }

    fn ttt(src: Handle, dst: Handle) -> Cmd {
        Cmd::TextureToTexture {
            src,
            src_level: 0,
            src_slice: 0,
            src_origin: [0; 3],
            size: [8, 8, 1],
            dst,
            dst_level: 0,
            dst_slice: 0,
            dst_origin: [0; 3],
            via: 0,
            src_block: 0,
            dst_size: [8, 8, 1],
        }
    }

    fn btt(dst: Handle) -> Cmd {
        Cmd::BufferToTexture {
            src: 0x99,
            offset: 0,
            row: 32,
            image: 256,
            size: [8, 8, 1],
            dst,
            level: 0,
            slice: 0,
            origin: [0; 3],
        }
    }

    fn cursor(cmds: Vec<Cmd>) -> Cursor {
        Cursor {
            lists: vec![std::sync::Arc::new(Recorded {
                cmds,
                ..Default::default()
            })],
            list: 0,
            at: 0,
        }
    }

    /// A copy names the texture it reads or fills, so that texture is no
    /// memoryless candidate; one no copy names is ([`named_in_a_copy`]).
    #[test]
    fn a_copy_takes_a_texture_out_of_the_memoryless_set() {
        let (tex, other) = (0x1234_0000u64, 0x5678_0000u64);
        // A texture-to-texture copy names both its source and its destination.
        let c = cursor(vec![ttt(tex, other)]);
        assert!(named_in_a_copy(&c, tex));
        assert!(named_in_a_copy(&c, other));
        // A buffer-to-texture copy names its destination.
        let c = cursor(vec![btt(tex)]);
        assert!(named_in_a_copy(&c, tex));
        // A texture a copy never names is a candidate, and one in no list.
        let c = cursor(vec![ttt(other, 0x9abc_0000)]);
        assert!(!named_in_a_copy(&c, tex));
        assert!(!named_in_a_copy(&cursor(vec![]), tex));
    }

    /// The proof ([`unread`]): a texture no descriptor and no copy names is
    /// a memoryless candidate; a descriptor naming it or a copy naming it is
    /// not; and the copy decision is cached by identity.
    #[test]
    fn a_texture_nothing_reads_is_a_memoryless_candidate() {
        let (free, copied, viewed) = (0x1111_0000u64, 0x2222_0000u64, 0x3333_0000u64);
        note_viewed(viewed);
        let c = cursor(vec![ttt(copied, 0x4444_0000)]);
        assert!(unread(&c, free), "nothing reads it");
        assert!(!unread(&c, copied), "a copy names it");
        assert!(!unread(&c, viewed), "a descriptor names it");
        // The decision is cached by identity: the same handle stays decided.
        assert!(unread(&c, free));
        assert!(!unread(&c, viewed));
    }
}
