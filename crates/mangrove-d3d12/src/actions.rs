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
        let on = std::env::var_os("MANGROVE_D3D12_DISCARD_STORES").is_some_and(|v| v == "1")
            || pass_actions() == PassActions::On;
        if on {
            eprintln!(
                "mangrove-d3d12: an attachment nothing reads before its texture is discarded or cleared \
                 stores nothing (MANGROVE_D3D12_DISCARD_STORES=1)"
            );
        }
        on
    })
}

/// Whether the submission's lists are walked in order for the passes'
/// attachments' sake: [`counting`] but for `MANGROVE_FRAME_BUDGET=1` alone,
/// which only adds up what passes there are (no command waits for another
/// part's, so the lists may be encoded in parts).
pub(crate) fn counting_in_order() -> bool {
    on() || memoryless()
        || g3_count()
        || pass_actions() != PassActions::Off
        || pass_merge() != PassActions::Off
}

/// Whether passes' attachments are counted ([`on`] or [`memoryless`] or
/// [`g3_count`] or `MANGROVE_FRAME_BUDGET=1`).
pub(crate) fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on() || memoryless()
            || g3_count()
            || pass_actions() != PassActions::Off
            || pass_merge() != PassActions::Off
            || std::env::var_os("MANGROVE_FRAME_BUDGET").is_some_and(|v| v != "0")
    })
}

/// `MANGROVE_G3_COUNT=1` (off by default): the frame line also says why the
/// frame's render passes ended, why passes were opened again, why kept clears
/// became passes, and per pass what it loaded and stored. It changes no
/// pass.
pub(crate) fn g3_count() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_G3_COUNT").is_some_and(|v| v == "1"))
}

/// `MANGROVE_PASS_ACTIONS` (G3, off by default).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PassActions {
    Off,
    /// Count what `1` would do (kept clears nothing reads before they are
    /// replaced), and the frame line shows the passes' load and store
    /// counts; nothing changes.
    Check,
    On,
}

/// `MANGROVE_PASS_MERGE=check|1` (G3, off by default): render passes kept
/// whole across what the title interleaves. Barriers do not end a pass (an
/// open render pass takes them as memory barriers inside it; `submit::
/// Batch::order_barrier`); what ends it is another encoder kind, other
/// targets, a clear and our kernels, and a pass opened again behind a
/// compute encoder is what costs a store and a load of every attachment.
/// `1` is the two switches that move that compute out of the pass:
/// `MANGROVE_D3D12_GROUPS_AHEAD=1` and `MANGROVE_D3D12_DISPATCHES_AHEAD=3`
/// (each also by its own variable, which wins for the dispatches' level);
/// the frame line (with `MANGROVE_G3_COUNT=1`) says what still ends passes
/// and how many next passes are on a subset of the targets of the one before
/// (the candidates for one pass over both). `check` counts only.
pub(crate) fn pass_merge() -> PassActions {
    static ON: OnceLock<PassActions> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MANGROVE_PASS_MERGE").as_deref() {
        Ok("1") => {
            eprintln!("mangrove-d3d12: render passes kept whole (MANGROVE_PASS_MERGE=1)");
            PassActions::On
        }
        Ok("check") => {
            eprintln!("mangrove-d3d12: render pass merging counted (MANGROVE_PASS_MERGE=check)");
            PassActions::Check
        }
        _ => PassActions::Off,
    })
}

/// A pass on a subset of the targets of the pass before it opened
/// (`MANGROVE_PASS_MERGE`): `n` of them, in the frame line.
pub(crate) fn subset_next() {
    if g3_count() || pass_merge() != PassActions::Off {
        add(C::SUBSET_NEXT, 1);
    }
}

/// `MANGROVE_PASS_ACTIONS=check|1` (off by default): every load and store
/// action a proof of ours justifies, as one switch. `1` is
/// `MANGROVE_D3D12_DISCARD_STORES=1`, `MANGROVE_D3D12_DISCARDS=1`,
/// `MANGROVE_D3D12_MEMORYLESS=1` and `MANGROVE_D3D12_MEMPROOF=1` (each also
/// set by its own variable; the stores need `MANGROVE_D3D12_LEAN=2` and
/// unlabelled work, as before), and a clear kept for the next pass
/// (`MANGROVE_D3D12_CLEARS_AHEAD`) is dropped where the submission's lists
/// replace what it clears (a clear of all of it, a discard of its texture)
/// before anything could read it ([`clear_is_dead`]): a dead clear is no pass
/// and no load action. `check` only counts the drops.
pub(crate) fn pass_actions() -> PassActions {
    static ON: OnceLock<PassActions> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MANGROVE_PASS_ACTIONS").as_deref() {
        Ok("1") => {
            eprintln!("mangrove-d3d12: load and store actions by proof (MANGROVE_PASS_ACTIONS=1)");
            PassActions::On
        }
        Ok("check") => {
            eprintln!(
                "mangrove-d3d12: load and store actions counted (MANGROVE_PASS_ACTIONS=check)"
            );
            PassActions::Check
        }
        _ => PassActions::Off,
    })
}

/// Whether the kept clear `to` of `t`, at the command being run, is dead:
/// each plane it clears is replaced before anything could read it, in the
/// submission's lists ([`next_overwrite`]). Counted, and where
/// [`pass_actions`] is `check` not acted on.
pub(crate) fn clear_is_dead(c: &Cursor, t: &views::Target, to: &draw::Clear) -> bool {
    if pass_actions() == PassActions::Off || c.lists.is_empty() {
        return false;
    }
    let dead = match to {
        draw::Clear::Color(_) => next_overwrite(c, c.here(), &Att::of(t, Plane::Color)).is_some(),
        draw::Clear::Depth(d, s) => {
            let stencil = u32::from(t.format) == formats::DEPTH32_STENCIL8;
            (d.is_some() || s.is_some())
                && (d.is_none() || next_overwrite(c, c.here(), &Att::of(t, Plane::Depth)).is_some())
                && (s.is_none()
                    || !stencil
                    || next_overwrite(c, c.here(), &Att::of(t, Plane::Stencil)).is_some())
        }
    };
    if dead {
        add(C::CLEARS_DEAD, 1);
    }
    dead && pass_actions() == PassActions::On
}

static DROPPED_EVER: AtomicU64 = AtomicU64::new(0);

/// A dead clear was dropped ([`clear_is_dead`]).
pub(crate) fn clear_dropped() {
    DROPPED_EVER.fetch_add(1, Relaxed);
}

/// Tests: kept clears dropped so far.
pub(crate) fn dropped_ever() -> u64 {
    DROPPED_EVER.load(Relaxed)
}

/// Why an encoder ended (set by what ends it, `submit::Batch::end_why`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EndWhy {
    /// Not named.
    Other,
    /// A resource barrier, or the order of encoders (a join of what ran
    /// beside it).
    Barrier,
    /// A compute encoder opened.
    Compute,
    /// A copy opened a blit encoder (a readback, an upload, a texture
    /// copy).
    Copy,
    /// Another pass opened, on other targets or after this one's.
    Target,
    /// A clear-only pass opened.
    Clear,
    /// The pass was a clear-only one and is done.
    ClearOnly,
    /// A kernel or record of ours was encoded.
    Ours,
    /// The command buffer or the batch ended.
    Submit,
    /// Recorded Metal work, a present, a join.
    External,
}

impl EndWhy {
    const ALL: [(EndWhy, &'static str); 10] = [
        (EndWhy::Other, "other"),
        (EndWhy::Barrier, "barrier"),
        (EndWhy::Compute, "compute"),
        (EndWhy::Copy, "copy"),
        (EndWhy::Target, "next pass"),
        (EndWhy::Clear, "next clear"),
        (EndWhy::ClearOnly, "clear done"),
        (EndWhy::Ours, "our kernel"),
        (EndWhy::Submit, "submit"),
        (EndWhy::External, "external"),
    ];
}

/// Render passes that ended, by [`EndWhy`], never zeroed (tests).
static ENDS_EVER: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Tests: the render passes that ended so far by [`EndWhy`] in the order of
/// [`EndWhy::ALL`] (counted where `MANGROVE_G3_COUNT=1`).
pub(crate) fn ends_ever() -> [u64; 10] {
    std::array::from_fn(|i| ENDS_EVER[i].load(Relaxed))
}

/// A render pass ended for `why` (`MANGROVE_G3_COUNT`).
pub(crate) fn pass_ended(why: EndWhy) {
    if g3_count() {
        ENDS_EVER[why as usize].fetch_add(1, Relaxed);
        add(C::END_WHY + why as usize, 1);
    }
}

/// A pass opened again on the targets of the one before it, which ended for
/// `prev`.
pub(crate) fn reopened(prev: EndWhy) {
    if g3_count() {
        add(C::REOPEN_WHY + prev as usize, 1);
    }
}

/// `n` kept clears became passes of their own, for `why`.
pub(crate) fn clears_settled(why: EndWhy, n: usize) {
    if g3_count() {
        add(C::SETTLE_WHY + why as usize, n as u64);
    }
}

fn by_why(v: &[u64], base: usize, per: f64) -> String {
    EndWhy::ALL
        .iter()
        .map(|(w, name)| format!("{name} {:.1}", v[base + *w as usize] as f64 / per))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Whether a render target nothing reads after the pass that writes it is
/// left unstored (`MANGROVE_D3D12_MEMORYLESS=1`, off by default; D4 step 2 of
/// `plan-four-developments-2026-12-06.md`). Such a texture lives and dies in
/// the pass's tiles, as a `MTLStorageModeMemoryless` one would
/// ([`mangrove_metal::STORAGE_MEMORYLESS`]); a texture's storage mode cannot
/// change and the title makes its textures before anything is known of their
/// reads, so the texture keeps its device memory and the pass leaves its
/// tiles unstored (`MTLStoreActionDontCare`), which is the same tile traffic.
/// [`is_memoryless`] is the proof; the lists must be kept for it, and the
/// pass's encoder is put off to its end, as for `MANGROVE_D3D12_DISCARD_STORES`.
pub(crate) fn memoryless() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MANGROVE_D3D12_MEMORYLESS").is_some_and(|v| v == "1")
            || pass_actions() == PassActions::On;
        if on {
            eprintln!(
                "mangrove-d3d12: a render target nothing reads after its pass is decided memoryless \
                 (MANGROVE_D3D12_MEMORYLESS=1)"
            );
        }
        on
    })
}

/// What [`MANGROVE_D3D12_MEMPROOF`](memproof) says (off by default; with
/// `MANGROVE_D3D12_MEMORYLESS=1`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Memproof {
    Off,
    /// Count and log where the cheap proof would decide differently; the old
    /// proof decides.
    Check,
    On,
}

/// `MANGROVE_D3D12_MEMPROOF=1|check` (off by default; P-D1 of
/// `plan-30fps-2026-12-07.md`, with `MANGROVE_D3D12_MEMORYLESS=1`): what the
/// memoryless proof costs. [`note_copies`] walks every command of a
/// submission's lists at its start to build the sticky [`Proof::copied`] set
/// — a copy of any submission so far takes a texture out for good — and
/// [`targeted_later`] walks up to [`SCAN_MAX`] more commands per candidate.
/// The cheap proof marks the copies where the list replays
/// ([`note_copy`], in `exec::run`'s walk, which passes every command anyway)
/// and asks one forward walk per attachment at its pass's end
/// ([`next_event`], which has the later pass and the copies after the pass in
/// it); the proof reaches the same textures the same way (a copy before a
/// pass read what an earlier pass wrote, and is marked when the replay meets
/// it). `1` decides with the cheap proof; `check` decides with the old one
/// and logs per attachment where the cheap one would differ.
pub(crate) fn memproof() -> Memproof {
    static ON: OnceLock<Memproof> = OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("MANGROVE_D3D12_MEMPROOF").as_deref() {
            Ok("1") => {
                let line = "mangrove-d3d12: the memoryless proof is the cheap one \
                            (MANGROVE_D3D12_MEMPROOF=1): copies are marked where the list \
                            replays, one forward walk per attachment at its pass's end";
                eprintln!("{line}");
                tracing::info!("{line}");
                Memproof::On
            }
            Ok("check") => {
                let line = "mangrove-d3d12: the memoryless proof is the cheap one \
                            (check: MANGROVE_D3D12_MEMPROOF=check — the old proof decides, \
                            the differences are logged)";
                eprintln!("{line}");
                tracing::info!("{line}");
                Memproof::Check
            }
            _ if pass_actions() == PassActions::On => Memproof::On,
            _ => Memproof::Off,
        },
    )
}

/// What the memoryless proof keeps per texture, by its base handle.
#[derive(Default)]
struct Proof {
    /// Textures any copy of any submission seen so far names (as its source
    /// or the texture it fills): a copy needs the texture's contents.
    copied: std::collections::HashSet<Handle>,
    /// Textures a render pass of ours has ended on.
    ended: std::collections::HashSet<Handle>,
    /// Textures a later pass opened loading what an earlier one wrote: the
    /// contents between passes matter, so they are never left unstored.
    reloaded: std::collections::HashSet<Handle>,
}

static PROOF: Mutex<Option<Proof>> = Mutex::new(None);

fn with_proof<R>(f: impl FnOnce(&mut Proof) -> R) -> R {
    let mut p = PROOF.lock().unwrap_or_else(|e| e.into_inner());
    f(p.get_or_insert_with(Proof::default))
}

/// The textures a copy of `lists` names, as base handles: a copy needs the
/// texture's device memory, so a texture any copy names is no memoryless
/// candidate.
fn copied_by(lists: &[Arc<Recorded>]) -> Vec<Handle> {
    let mut out = Vec::new();
    for cmd in lists.iter().flat_map(|r| r.cmds.iter()) {
        copy_names(cmd, &mut |h| out.push(h));
    }
    out
}

/// The base handles of the textures a copy command names (its source and
/// the texture it fills); none for any other command.
fn copy_names(cmd: &Cmd, put: &mut impl FnMut(Handle)) {
    let mut put = |h: Handle| {
        if h != 0 {
            put(textures::base_of(h));
        }
    };
    match cmd {
        Cmd::TextureToBuffer { src, .. } => put(*src),
        Cmd::TextureToTexture { src, dst, .. } => {
            put(*src);
            put(*dst);
        }
        Cmd::BufferToTexture { dst, .. } => put(*dst),
        _ => {}
    }
}

/// Takes a submission's copies into the proof (every submission, where
/// [`memoryless`]: a copy in a later one still takes its texture out, from
/// then on).
fn note_copies(lists: &[Arc<Recorded>]) {
    let named = copied_by(lists);
    if !named.is_empty() {
        with_proof(|p| p.copied.extend(named));
    }
}

/// Whether a later command of the lists, after `from`, sets `base` as a
/// target, or a draw follows in the pass's list before any rebinding (the
/// next draw opens a pass again on the same targets); a pass that may load
/// what the pass at `from` wrote. Also where the look gives up
/// ([`SCAN_MAX`]), since it is then not known.
fn targeted_later(c: &Cursor, from: (usize, usize), base: Handle) -> bool {
    let named = |t: &views::Target| textures::base_of(t.texture) == base;
    let mut left = SCAN_MAX;
    let (list, at) = from;
    for (k, recorded) in c.lists.iter().enumerate().skip(list) {
        let start = if k == list { at + 1 } else { 0 };
        // Until the first rebinding of the pass's own list, a draw opens
        // the pass again on the targets still bound (it loads what the
        // pass wrote).
        let mut bound = k == list;
        for cmd in recorded.cmds.iter().skip(start) {
            left -= 1;
            if left == 0 {
                return true;
            }
            match cmd {
                Cmd::Targets { colors, depth } => {
                    bound = false;
                    if colors.iter().any(named) || depth.as_ref().is_some_and(named) {
                        return true;
                    }
                }
                Cmd::Draw { .. }
                | Cmd::DrawIndexed { .. }
                | Cmd::DispatchMesh(_)
                | Cmd::Indirect { .. }
                | Cmd::Metal(_)
                    if bound =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

/// Whether `base` is a memoryless candidate: nothing reads it after the pass
/// that writes it, where [`memoryless`] is on. No descriptor ever names it
/// (an SRV or UAV samples or writes it; [`crate::maybe_viewed`], asked live,
/// the bit never cleared), no copy of any submission so far takes or fills it
/// ([`note_copies`]) and no pass has opened loading it
/// ([`reloaded`](Proof::reloaded)). The read/write sets of D2 step 2 would
/// refine this with what a dispatch reaches. A reader that appears later
/// takes the texture out from then on; what an earlier pass left unstored is
/// not recovered, so the first frame(s) can show it.
pub(crate) fn is_memoryless(base: Handle) -> bool {
    memoryless()
        && base != 0
        && !crate::maybe_viewed(base)
        && with_proof(|p| !p.copied.contains(&base) && !p.reloaded.contains(&base))
}

/// One command of a replaying list: a copy of a texture takes it out of the
/// memoryless set from here on ([`Proof::copied`]). Where [`memproof`] is not
/// off, the set is built here — `exec::run`'s walk passes every command
/// anyway, so a copy before a pass's end is in the set when the pass ends and
/// a copy after it is [`next_event`]'s `Copy` — instead of
/// [`note_copies`]'s walk of the submission's lists at its start.
pub(crate) fn note_copy(cmd: &Cmd) {
    copy_names(cmd, &mut |h| {
        with_proof(|p| p.copied.insert(h));
    });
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
    /// What the lists name, built at the first question of the cheap proof.
    index: std::cell::OnceCell<Index>,
}

impl Cursor {
    /// The submission's [`Index`].
    fn index(&self) -> &Index {
        self.index.get_or_init(|| Index::build(&self.lists))
    }

    /// The command being run: (list, command).
    pub(crate) fn here(&self) -> (usize, usize) {
        (self.list, self.at)
    }

    /// Starts on `lists` (the submission's).
    pub(crate) fn lists(&mut self, lists: &[Arc<Recorded>]) {
        if counting() {
            self.lists = lists.to_vec();
            self.index = std::cell::OnceCell::new();
            // Where the cheap proof runs, the copies are marked where the
            // list replays (`note_copy`), not walked at the submission's
            // start.
            if memoryless() && memproof() != Memproof::On {
                note_copies(lists);
            }
        }
    }
}

/// Why an attachment's contents are not needed after its pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    Discarded,
    Cleared,
}

/// What the lists hold after a pass's last draw, for one of its
/// attachments ([`next_event`]): the three answers the old proof gives with
/// its three walks ([`next_overwrite`], [`targeted_later`] and the sticky
/// copy set), kept apart so that none hides another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Next {
    /// How its contents are replaced before anything could read them
    /// ([`next_overwrite`]).
    overwrite: Option<Why>,
    /// A later pass of the lists targets it again (that pass could load what
    /// this one wrote: one set by a `Targets` command, or the next draw that
    /// opens the pass again before the next rebinding), or the look gives up ([`SCAN_MAX`]), as
    /// [`targeted_later`] takes the unknown for a target. A clear or a draw
    /// after the later pass does not hide it.
    retarget: bool,
    /// A copy anywhere in the submission reads it or fills it: its contents
    /// matter (the old proof's sticky [`Proof::copied`] has it from the
    /// submission's start; the replay marks it only as it meets it, and a
    /// clear-only pass's `last` can be ahead of the replay). A fill still does
    /// not stop the scan for an overwrite: it writes the texture and reads
    /// nothing.
    copied: bool,
}

/// A submission's commands that name a texture, by texture, in order, and
/// where its draws are: what [`next_event`] asks instead of walking the
/// lists again for every attachment. Built once per submission, on the
/// first question ([`Cursor::index`]); a question costs a search and the
/// commands that name the texture.
#[derive(Default)]
pub(crate) struct Index {
    /// The ordinal (over all lists) of each list's first command.
    starts: Vec<usize>,
    /// Commands in all lists.
    total: usize,
    /// Ordinals of the draws, dispatches and recorded Metal work.
    draws: Vec<usize>,
    /// Ordinals of what can draw into the bound targets: the draws, mesh
    /// dispatches, indirect commands and recorded Metal work (not the
    /// compute dispatches).
    drawing: Vec<usize>,
    /// Ordinals of every `Targets` command (a rebinding), and each list's
    /// end is one as well: a list starts with nothing bound.
    rebinds: Vec<usize>,
    /// Textures a copy of the submission names.
    copied: std::collections::HashSet<Handle>,
    /// (ordinal, list, command) of each command naming the texture.
    named: std::collections::HashMap<Handle, Vec<(usize, usize, usize)>>,
}

impl Index {
    fn build(lists: &[Arc<Recorded>]) -> Index {
        let mut ix = Index::default();
        for (l, recorded) in lists.iter().enumerate() {
            ix.starts.push(ix.total);
            for (i, cmd) in recorded.cmds.iter().enumerate() {
                let at = (ix.total + i, l, i);
                let mut put = |h: Handle| {
                    if h != 0 {
                        ix.named.entry(h).or_default().push(at);
                    }
                };
                copy_names(cmd, &mut |h| {
                    ix.copied.insert(h);
                });
                match cmd {
                    Cmd::TextureToBuffer { src, .. } => put(textures::base_of(*src)),
                    Cmd::TextureToTexture { src, dst, .. } => {
                        put(textures::base_of(*src));
                        if textures::base_of(*dst) != textures::base_of(*src) {
                            put(textures::base_of(*dst));
                        }
                    }
                    Cmd::BufferToTexture { dst, .. } => put(textures::base_of(*dst)),
                    Cmd::ClearUav { resource, .. } => {
                        if let Some(r) = resource::of(Some(resource)) {
                            put(r.texture);
                        }
                    }
                    Cmd::ClearColor { target, .. } | Cmd::ClearDepth { target, .. } => {
                        put(textures::base_of(target.texture));
                    }
                    Cmd::Discard { texture } => put(*texture),
                    Cmd::Targets { colors, depth } => {
                        ix.rebinds.push(at.0);
                        let mut seen: Vec<Handle> = Vec::new();
                        for t in colors.iter().chain(depth.as_ref()) {
                            let h = textures::base_of(t.texture);
                            if !seen.contains(&h) {
                                seen.push(h);
                                put(h);
                            }
                        }
                    }
                    Cmd::Draw { .. }
                    | Cmd::DrawIndexed { .. }
                    | Cmd::DispatchMesh(_)
                    | Cmd::Indirect { .. }
                    | Cmd::Metal(_) => {
                        ix.draws.push(at.0);
                        ix.drawing.push(at.0);
                    }
                    Cmd::Dispatch(_) => ix.draws.push(at.0),
                    _ => {}
                }
            }
            ix.total += recorded.cmds.len();
        }
        add(C::MEMPROOF_INDEXED, ix.total as u64);
        ix
    }
}

/// What the lists hold after command `from`, for the attachment `a`
/// ([`Next`]): what [`next_overwrite`], [`targeted_later`] and the copy set
/// answer together, from the submission's [`Index`] (the cheap proof,
/// [`memproof`]). The old walks look at the next [`SCAN_MAX`] commands
/// (`next_overwrite` stops at the first draw too); the copies are the whole
/// submission's, as the old set had them.
fn next_event(c: &Cursor, from: (usize, usize), a: &Att) -> Next {
    let ix = c.index();
    add(C::MEMPROOF_QUERIES, 1);
    let mut next = Next {
        copied: ix.copied.contains(&a.texture),
        ..Next::default()
    };
    let from_ord = ix.starts.get(from.0).copied().unwrap_or(ix.total) + from.1;
    // The old walks give up at their SCAN_MAX-th command.
    let end = from_ord + SCAN_MAX;
    let first_draw = ix
        .draws
        .get(ix.draws.partition_point(|&d| d <= from_ord))
        .copied()
        .unwrap_or(usize::MAX);
    let overwrite_end = first_draw.min(end);
    // A pass that ended for another reason than a rebinding (a copy, a
    // dispatch, a barrier between draws) is opened again by the next draw
    // while the same targets stay bound, loading what this one stored.
    let list_end = ix.starts.get(from.0 + 1).copied().unwrap_or(ix.total);
    let rebound = ix
        .rebinds
        .get(ix.rebinds.partition_point(|&r| r <= from_ord));
    let bound_until = rebound.copied().unwrap_or(list_end).min(list_end);
    if ix
        .drawing
        .get(ix.drawing.partition_point(|&d| d <= from_ord))
        .is_some_and(|&d| d < bound_until)
    {
        next.retarget = true;
    }
    let mut deciding = true;
    if let Some(events) = ix.named.get(&a.texture) {
        for &(ord, l, i) in &events[events.partition_point(|e| e.0 <= from_ord)..] {
            add(C::MEMPROOF_STEPS, 1);
            let cmd = &c.lists[l].cmds[i];
            if matches!(cmd, Cmd::Targets { .. }) && ord < end {
                next.retarget = true;
            }
            if deciding && ord < overwrite_end {
                match cmd {
                    Cmd::TextureToBuffer { src, .. } | Cmd::TextureToTexture { src, .. } => {
                        if textures::base_of(*src) == a.texture {
                            deciding = false;
                        }
                    }
                    Cmd::ClearUav { .. } => deciding = false,
                    Cmd::ClearColor { target, .. } => {
                        if a.plane == Plane::Color && a.cleared_by(target) {
                            next.overwrite = Some(Why::Cleared);
                            deciding = false;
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
                                deciding = false;
                            } else if a.cleared_by(target) {
                                next.overwrite = Some(Why::Cleared);
                                deciding = false;
                            }
                        }
                    }
                    Cmd::Discard { texture } if *texture == a.texture => {
                        next.overwrite = Some(Why::Discarded);
                        deciding = false;
                    }
                    _ => {}
                }
            }
            if !deciding && next.retarget {
                break;
            }
        }
    }
    // Past the look: not known, taken for a target.
    if ix.total > end {
        next.retarget = true;
        // The old overwrite walk gave up too, before any decision beyond.
    }
    next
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
                | Cmd::Event(_)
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
    for (slot, a, k, size) in attachments(colors, depth, info) {
        add(C::ATTACHMENTS[k], 1);
        match load_of(info, slot) {
            rm::LOAD => {
                add(C::LOADS[k], 1);
                add(C::LOAD_BYTES, size);
                // A pass loading what an earlier one of ours ended on: its
                // contents between passes matter ([`Proof::reloaded`]).
                if memoryless()
                    && with_proof(|p| p.ended.contains(&a.texture) && p.reloaded.insert(a.texture))
                {
                    add(C::MEMORYLESS_RELOADED, 1);
                }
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
    let memproof = memproof();
    for (slot, a, k, size) in attachments(&pass.colors, pass.depth.as_ref(), info) {
        // Clear-only passes store (a kept clear's pass is made later than
        // its command); our scratch depth is in no list.
        let (why, next) = if c.lists.is_empty() || (pass.clear_only && memproof != Memproof::On) {
            (None, Next::default())
        } else {
            match memproof {
                Memproof::Off => (next_overwrite(c, pass.last, &a), Next::default()),
                Memproof::Check => (
                    next_overwrite(c, pass.last, &a),
                    next_event(c, pass.last, &a),
                ),
                Memproof::On => {
                    // A clear-only pass stores whatever follows, but a copy
                    // after it still takes its texture out of the candidates
                    // (the old proof's set has it).
                    let n = next_event(c, pass.last, &a);
                    (if pass.clear_only { None } else { n.overwrite }, n)
                }
            }
        };
        // The cheap proof has the copies after the pass here (`Next::copied`)
        // where the old one's set had them from the submission's start.
        let candidate =
            memoryless() && is_memoryless(a.texture) && !(memproof == Memproof::On && next.copied);
        if candidate {
            add(C::MEMORYLESS, 1);
            add(C::MEMORYLESS_BYTES, size);
            MEMORYLESS_SEEN.fetch_add(1, Relaxed);
            with_proof(|p| p.ended.insert(a.texture));
        } else if memoryless() && a.texture != 0 {
            with_proof(|p| p.ended.insert(a.texture));
        }
        // D4 step 2: where nothing replaces it, a candidate that no pass
        // after this one in the lists targets again is left unstored: no
        // pass loads it, no descriptor or copy reads it. Not of a
        // multisampled pass (its resolves are not ours to judge). The old
        // proof asks [`targeted_later`] beside [`next_overwrite`]; the cheap
        // one's walk has the later pass in it (`Next::retarget`), and the
        // copies after the pass in it (`Next::copied`).
        let gated = end == End::Now
            && !pass.clear_only
            && !c.lists.is_empty()
            && !pass
                .colors
                .iter()
                .chain(pass.depth.as_ref())
                .any(|t| t.samples > 1);
        let unstored = match memproof {
            Memproof::Off => {
                gated && why.is_none() && candidate && !targeted_later(c, pass.last, a.texture)
            }
            Memproof::Check => {
                let old =
                    gated && why.is_none() && candidate && !targeted_later(c, pass.last, a.texture);
                let new = gated
                    && next.overwrite.is_none()
                    && !next.retarget
                    && !next.copied
                    && candidate;
                if next.overwrite != why {
                    add(C::MEMPROOF_DIFF, 1);
                    eprintln!(
                        "mangrove-d3d12: memproof check: texture {:#x}: the old proof says {why:?}, \
                         the cheap one {:?}",
                        a.texture, next.overwrite,
                    );
                }
                if old != new {
                    add(C::MEMPROOF_DIFF, 1);
                    eprintln!(
                        "mangrove-d3d12: memproof check: texture {:#x}: the old proof {}, the \
                         cheap one {}",
                        a.texture,
                        if old {
                            "leaves it unstored"
                        } else {
                            "stores it"
                        },
                        if new {
                            "would leave it unstored"
                        } else {
                            "would store it"
                        },
                    );
                }
                old
            }
            Memproof::On => gated && why.is_none() && !next.retarget && !next.copied && candidate,
        };
        if unstored {
            *store_of(info, slot) = STORE_DONT_CARE;
            add(C::MEMORYLESS_NOT_STORED, 1);
            MEMORYLESS_LEFT.fetch_add(1, Relaxed);
            add(C::MEMORYLESS_NOT_STORED_BYTES, size);
            continue;
        }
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
    if g3_count() {
        // The pass's tile traffic, after every decision.
        let (mut load, mut store) = (0u64, 0u64);
        for (slot, _, _, size) in attachments(&pass.colors, pass.depth.as_ref(), info) {
            if load_of(info, slot) == rm::LOAD {
                load += size;
            }
            if *store_of(info, slot) != STORE_DONT_CARE {
                store += size;
            }
        }
        if load.max(store) >= 8 << 20 {
            add(C::BIG_PASSES, 1);
            add(C::BIG_LOAD_BYTES, load);
            add(C::BIG_STORE_BYTES, store);
        }
    }
}

/// Attachments so far whose stores nothing needed, and of them those left
/// out, never reset (`test_stores_unneeded`).
static UNNEEDED: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// Memoryless candidates and those left unstored so far, never reset.
pub(crate) fn memoryless_totals() -> (u64, u64) {
    (MEMORYLESS_SEEN.load(Relaxed), MEMORYLESS_LEFT.load(Relaxed))
}

static MEMORYLESS_SEEN: AtomicU64 = AtomicU64::new(0);
static MEMORYLESS_LEFT: AtomicU64 = AtomicU64::new(0);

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
    pub const MEMORYLESS_RELOADED: usize = 33;
    pub const MEMORYLESS_NOT_STORED: usize = 34;
    pub const MEMORYLESS_NOT_STORED_BYTES: usize = 35;
    pub const MEMPROOF_DIFF: usize = 36;
    pub const MEMPROOF_INDEXED: usize = 37;
    pub const MEMPROOF_QUERIES: usize = 38;
    pub const MEMPROOF_STEPS: usize = 39;
    pub const END_WHY: usize = 40;
    pub const REOPEN_WHY: usize = 50;
    pub const SETTLE_WHY: usize = 60;
    pub const BIG_PASSES: usize = 70;
    pub const BIG_LOAD_BYTES: usize = 71;
    pub const BIG_STORE_BYTES: usize = 72;
    pub const CLEARS_DEAD: usize = 74;
    pub const SUBSET_NEXT: usize = 75;
    pub const N: usize = 80;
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
    let g3 = if g3_count() || pass_merge() != PassActions::Off || pass_actions() != PassActions::Off
    {
        format!(
            "; G3 (MANGROVE_G3_COUNT): passes ended by {}; passes opened again after a pass that ended by {}; \
             kept clears made passes at {}; kept clears dead before anything read them {:.1} (MANGROVE_PASS_ACTIONS), next passes on a subset of the targets of the pass before {:.1} (MANGROVE_PASS_MERGE); passes loading or storing 8 MB or more {:.1} (load {:.1} MB, store \
             {:.1} MB of them)",
            by_why(&v, C::END_WHY, per),
            by_why(&v, C::REOPEN_WHY, per),
            by_why(&v, C::SETTLE_WHY, per),
            n(C::CLEARS_DEAD),
            n(C::SUBSET_NEXT),
            n(C::BIG_PASSES),
            mb(C::BIG_LOAD_BYTES),
            mb(C::BIG_STORE_BYTES),
        )
    } else {
        String::new()
    };
    format!(
        "mangrove-d3d12 attachments per {unit} (MANGROVE_D3D12_DISCARD_STORES {}, \
         MANGROVE_D3D12_MEMORYLESS {}): {:.1} render passes \
         ({:.1} clear-only, {:.1} multisampled, {:.1} on a scratch depth); attachments {}; loaded {} \
         ({:.1} MB if whole), not loaded {}; stored {} ({:.1} MB if whole); stores nothing reads before \
         a discard {} or a clear {} ({:.1} MB if whole), left out {}; memoryless candidates {} \
         ({:.1} MB if whole), of them left unstored {} ({:.1} MB if whole), taken out again by a \
         later load {}; decisions where the cheap proof differs (check) {:.1}; the cheap proof \
         indexed {:.1} commands, asked {:.1} times, looked at {:.1} commands; stencil planes in \
         passes that \
         neither test nor write nor clear stencil {:.1}; passes whose encoder a draw needed before their \
         end {:.1}; resolves {:.1} (not implemented){}",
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
        n(C::MEMORYLESS_NOT_STORED),
        mb(C::MEMORYLESS_NOT_STORED_BYTES),
        n(C::MEMORYLESS_RELOADED),
        n(C::MEMPROOF_DIFF),
        n(C::MEMPROOF_INDEXED),
        n(C::MEMPROOF_QUERIES),
        n(C::MEMPROOF_STEPS),
        n(C::STENCIL_IDLE),
        n(C::EARLY),
        n(C::RESOLVES),
        g3,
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
            index: Default::default(),
        }
    }

    /// A copy names the texture it reads or fills, so that texture is no
    /// memoryless candidate; one no copy names is ([`copied_by`]).
    #[test]
    fn a_copy_takes_a_texture_out_of_the_memoryless_set() {
        let (tex, other) = (0x1234_0000u64, 0x5678_0000u64);
        // A texture-to-texture copy names both its source and its destination.
        let c = cursor(vec![ttt(tex, other)]);
        assert!(copied_by(&c.lists).contains(&tex));
        assert!(copied_by(&c.lists).contains(&other));
        // A buffer-to-texture copy names its destination.
        let c = cursor(vec![btt(tex)]);
        assert!(copied_by(&c.lists).contains(&tex));
        // A texture a copy never names is a candidate, and one in no list.
        let c = cursor(vec![ttt(other, 0x9abc_0000)]);
        assert!(!copied_by(&c.lists).contains(&tex));
        assert!(!copied_by(&cursor(vec![]).lists).contains(&tex));
    }

    /// The proof ([`is_memoryless`]): a texture no descriptor and no copy
    /// names and no pass reloads is a memoryless candidate; a descriptor
    /// naming it, a copy of any submission naming it or a pass loading it
    /// after another ended on it is not.
    #[test]
    fn a_texture_nothing_reads_is_a_memoryless_candidate() {
        let (free, copied, viewed, reloaded) = (
            0x1111_0000u64,
            0x2222_0000u64,
            0x3333_0000u64,
            0x5555_0000u64,
        );
        note_viewed(viewed);
        note_copies(&cursor(vec![ttt(copied, 0x4444_0000)]).lists);
        with_proof(|p| {
            p.ended.insert(reloaded);
            p.reloaded.insert(reloaded);
        });
        // The switch is read once from the environment; the proof itself is
        // what is asked here.
        let proof = |t: Handle| {
            !crate::maybe_viewed(t)
                && with_proof(|p| !p.copied.contains(&t) && !p.reloaded.contains(&t))
        };
        assert!(proof(free), "nothing reads it");
        assert!(!proof(copied), "a copy names it");
        assert!(!proof(viewed), "a descriptor names it");
        assert!(!proof(reloaded), "a pass loaded it");
        // A copy in a later submission takes a texture out from then on.
        note_copies(&cursor(vec![btt(free)]).lists);
        assert!(!proof(free));
    }

    fn targets(t: Handle) -> Cmd {
        Cmd::Targets {
            colors: vec![views::Target {
                texture: t,
                ..Default::default()
            }],
            depth: None,
        }
    }

    /// A pass is left unstored only where no later command of the lists sets
    /// its texture as a target (that pass could load it).
    #[test]
    fn a_later_pass_over_the_texture_keeps_its_store() {
        let (a, b) = (0x6666_0000u64, 0x7777_0000u64);
        let c = cursor(vec![ttt(1, 2), targets(b), targets(a)]);
        assert!(targeted_later(&c, (0, 0), a), "set again later");
        assert!(!targeted_later(&c, (0, 2), a), "nothing after it");
        assert!(!targeted_later(&c, (0, 0), 0x8888_0000), "never set");
        assert!(targeted_later(&c, (0, 0), b));
    }

    fn draw() -> Cmd {
        Cmd::Draw {
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        }
    }

    fn clear(t: Handle) -> Cmd {
        Cmd::ClearColor {
            target: target(t, 0, 1),
            color: [0.0; 4],
        }
    }

    /// The cheap proof's walk ([`next_event`]): a copy after the pass, a
    /// later pass over the texture, a discard, a clear, a draw or the end of
    /// the lists, and the give-up. `from` is the pass's last draw; the walk
    /// starts after it. The answers are kept apart: none hides another.
    #[test]
    fn the_lists_after_a_pass_bind_its_contents() {
        let (t, other) = (0x1234_0000u64, 0x5678_0000u64);
        let a = Att::of(&target(t, 0, 1), Plane::Color);
        let after = |cmd: Cmd| cursor(vec![draw(), cmd]);
        let ask = |cmds: Vec<Cmd>| next_event(&cursor(cmds), (0, 0), &a);
        let open = Next::default();
        // A copy after the pass reads or fills it: its contents matter.
        for cmds in [
            vec![draw(), ttt(t, other)],
            vec![draw(), ttt(other, t)],
            vec![draw(), btt(t)],
        ] {
            assert_eq!(
                ask(cmds),
                Next {
                    copied: true,
                    ..open
                }
            );
        }
        // A later pass over the texture could load what the pass wrote.
        assert_eq!(
            next_event(&after(targets(t)), (0, 0), &a),
            Next {
                retarget: true,
                ..open
            }
        );
        // A discard replaces the contents before anything reads them.
        assert_eq!(
            next_event(&after(Cmd::Discard { texture: t }), (0, 0), &a).overwrite,
            Some(Why::Discarded)
        );
        // A draw while the same targets stay bound opens the pass again on
        // them, loading what it stored; after a rebinding or at the end of
        // the lists nothing does.
        let reopened = Next {
            retarget: true,
            ..open
        };
        assert_eq!(ask(vec![draw(), draw()]), reopened);
        assert_eq!(ask(vec![draw(), btt(other), draw()]), reopened);
        assert_eq!(ask(vec![draw()]), open);
        assert_eq!(
            ask(vec![draw(), Cmd::Dispatch([1, 1, 1]), btt(other)]),
            open
        );
        assert_eq!(ask(vec![draw(), targets(other), draw(), draw()]), open);
        assert_eq!(ask(vec![]), open);
        // A copy before the pass's last draw is the submission's too: the
        // replay may not have met it where a pass's `last` is ahead of it.
        assert_eq!(
            next_event(&cursor(vec![btt(t), draw()]), (0, 1), &a),
            Next {
                copied: true,
                ..open
            }
        );
        // The look gives up: as [`targeted_later`] takes it, for a target.
        let many: Vec<Cmd> = (0..=SCAN_MAX).map(|_| targets(other)).collect();
        assert_eq!(
            ask(many),
            Next {
                retarget: true,
                ..open
            }
        );
    }

    /// A fill of the texture after the pass writes it and reads nothing: a
    /// clear behind it still replaces the contents (what the old proof says),
    /// and the fill still takes the texture out of the candidates.
    #[test]
    fn a_fill_does_not_stop_the_overwrite_scan() {
        let t = 0x1234_0000u64;
        let a = Att::of(&target(t, 0, 1), Plane::Color);
        let n = next_event(&cursor(vec![draw(), btt(t), clear(t)]), (0, 0), &a);
        assert_eq!(n.overwrite, Some(Why::Cleared));
        assert!(n.copied);
        // A read does stop it.
        let n = next_event(&cursor(vec![draw(), ttt(t, 0x99), clear(t)]), (0, 0), &a);
        assert_eq!(n.overwrite, None);
        assert!(n.copied);
    }

    /// A later pass over the texture does not hide a clear behind it, and a
    /// draw does not stop the look for the later pass or the copy.
    #[test]
    fn a_later_pass_hides_neither_the_clear_nor_is_hidden_by_a_draw() {
        let (t, other) = (0x1234_0000u64, 0x5678_0000u64);
        let a = Att::of(&target(t, 0, 1), Plane::Color);
        let n = next_event(&cursor(vec![draw(), targets(t), clear(t)]), (0, 0), &a);
        assert_eq!(n.overwrite, Some(Why::Cleared));
        assert!(n.retarget);
        // The draw ends the overwrite scan only.
        let n = next_event(
            &cursor(vec![
                draw(),
                draw(),
                targets(other),
                draw(),
                targets(t),
                clear(t),
            ]),
            (0, 0),
            &a,
        );
        assert_eq!(n.overwrite, None);
        assert!(n.retarget, "the pass after the draw loads it");
        let n = next_event(&cursor(vec![draw(), draw(), ttt(t, other)]), (0, 0), &a);
        assert!(n.copied, "a copy behind a draw");
    }

    /// The cheap proof answers what the old walks answer ([`next_overwrite`],
    /// [`targeted_later`], the copies of the lists) on random lists.
    #[test]
    fn the_cheap_proof_agrees_with_the_old_walks_on_random_lists() {
        let (t, other, third) = (0x1234_0000u64, 0x5678_0000u64, 0x9abc_0000u64);
        let a = Att::of(&target(t, 0, 1), Plane::Color);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for round in 0..4000 {
            let len = 1 + rnd(if round % 50 == 0 { 9000 } else { 14 }) as usize;
            let mut lists: Vec<Vec<Cmd>> = vec![Vec::new()];
            for _ in 0..len {
                let h = [t, other, third][rnd(3) as usize];
                let cmd = match rnd(14) {
                    0 | 1 => draw(),
                    2 => targets(h),
                    3 => ttt(h, [t, other][rnd(2) as usize]),
                    4 => btt(h),
                    5 => Cmd::Discard { texture: h },
                    6 | 7 => clear(h),
                    8 => Cmd::Dispatch([1, 1, 1]),
                    9 => Cmd::Targets {
                        colors: Vec::new(),
                        depth: None,
                    },
                    _ => Cmd::BlendFactor([0.0; 4]),
                };
                if rnd(40) == 0 {
                    lists.push(Vec::new());
                }
                lists.last_mut().unwrap().push(cmd);
            }
            let c = Cursor {
                lists: lists
                    .into_iter()
                    .map(|cmds| {
                        std::sync::Arc::new(Recorded {
                            cmds,
                            ..Default::default()
                        })
                    })
                    .collect(),
                ..Default::default()
            };
            let l = rnd(c.lists.len() as u64) as usize;
            if c.lists[l].cmds.is_empty() {
                continue;
            }
            let from = (l, rnd(c.lists[l].cmds.len() as u64) as usize);
            let n = next_event(&c, from, &a);
            assert_eq!(n.overwrite, next_overwrite(&c, from, &a), "round {round}");
            assert_eq!(n.retarget, targeted_later(&c, from, t), "round {round}");
            assert_eq!(n.copied, copied_by(&c.lists).contains(&t), "round {round}");
        }
    }

    /// The cheap proof's copy marking ([`note_copy`]): a copy of a texture
    /// takes it out of the memoryless set where the replay meets it, as
    /// [`note_copies`] takes it out at a submission's start.
    #[test]
    fn a_copy_marks_its_textures_out_where_the_replay_meets_it() {
        let (t, other) = (0x9abc_0000u64, 0xdef0_0000u64);
        note_copy(&btt(t));
        note_copy(&ttt(t, other));
        let marked = |h: Handle| with_proof(|p| p.copied.contains(&h));
        assert!(marked(t), "a fill names its destination");
        assert!(marked(other), "a texture-to-texture copy names both");
        assert!(!marked(0x1234_5678u64), "a copy names nothing else");
    }
}
