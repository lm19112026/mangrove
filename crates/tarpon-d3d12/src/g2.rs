//! G2: fewer GPU bubbles between the compute dispatches of one encoder.
//!
//! Three switches, all off by default, all bit-exact against the default:
//!
//! - `TARPON_G2_COUNT=1`: counters for the frame line (dispatches per
//!   compute encoder, why encoders end, how many of the memory barriers
//!   between dispatches the dispatches' real accesses call for).
//! - `TARPON_COMPUTE_CONCURRENT=check|1`: the dispatches of one compute
//!   encoder may overlap (`MTLDispatchTypeConcurrent`, and a Metal 4 run's
//!   encoder is concurrent anyway), with a memory barrier before a dispatch
//!   only where it reads or writes what a dispatch since the last barrier
//!   wrote, or writes what one read. What a dispatch reaches comes from the
//!   pipeline's root signature (root views by kind, descriptor tables by
//!   their ranges) and the bound heaps' slots; anything not named (a root
//!   view no buffer of ours holds, a table no bound heap holds, a root
//!   signature that indexes the heaps directly, GPU-written heaps, an
//!   indirect command buffer) is "unknown" and puts a barrier before the
//!   dispatch. The title's own resource barriers do not decide: the
//!   result is the serial order's, as with a barrier before every dispatch.
//!   `check` only counts what `1` would do.
//! - `TARPON_BARRIER_PRECISE=check|1`: on a Metal 4 run, the barrier
//!   between two dispatches of one encoder is a dispatch-to-dispatch stage
//!   barrier instead of one over every stage the encoder has (copies and
//!   acceleration structure builds are ordered by the encoders' fences, not
//!   by it).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use exec::{RootRef, Roots};

/// What a switch asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Check,
    On,
}

fn mode_of(name: &str) -> Mode {
    match std::env::var(name).as_deref() {
        Ok("1") => Mode::On,
        Ok("check") => Mode::Check,
        _ => Mode::Off,
    }
}

/// `TARPON_G2_COUNT=1`.
pub(crate) fn count() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_G2_COUNT").is_ok_and(|v| v == "1"))
}

/// `TARPON_COMPUTE_CONCURRENT=check|1`.
pub(crate) fn concurrent() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| mode_of("TARPON_COMPUTE_CONCURRENT"))
}

/// `TARPON_BARRIER_PRECISE=check|1`.
pub(crate) fn precise() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| mode_of("TARPON_BARRIER_PRECISE"))
}

/// Whether dispatches' accesses are worked out at all.
pub(crate) fn tracking() -> bool {
    count() || concurrent() != Mode::Off || crate::depgraph::on()
}

/// `CmdMemoryBarrier::scope` bit, set only on a Metal 4 run's encoder:
/// the barrier is dispatch to dispatch (`tarponmsc-unix`'s `mtl4`).
pub(crate) const DISPATCH_ONLY: u8 = 0x10;

// ---------------------------------------------------------------- counters

#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum C {
    EndComputeBarrier,
    EndComputeSwitch,
    EndComputeOther,
    EndBlitBarrier,
    EndBlitSwitch,
    EndBlitOther,
    EndRenderBarrier,
    EndRenderSwitch,
    EndRenderOther,
    Disp1,
    Disp2To3,
    Disp4To7,
    Disp8To15,
    Disp16Plus,
    Dispatches,
    Encoders,
    Second,
    Needed,
    Unneeded,
    Missing,
    Independent,
    Forced,
    Overlapped,
    ConcurrentEncoders,
    Narrowed,
    Unknown,
    N,
}

static COUNTS: [AtomicU64; C::N as usize] = [const { AtomicU64::new(0) }; C::N as usize];

static EVER: [AtomicU64; C::N as usize] = [const { AtomicU64::new(0) }; C::N as usize];

fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
    EVER[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// What ended an encoder, derived by `submit::Batch::end_encoder` from the
/// one cause the ending code names (`actions::EndWhy`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Why {
    Other,
    /// A resource barrier (or work that waits for everything before it).
    Barrier,
    /// The next piece of work is of another kind of encoder.
    Switch,
}

/// An encoder of `kind` (0 compute, 1 blit, 2 render) ended, with
/// `dispatches` dispatches where compute.
pub(crate) fn ended(kind: usize, dispatches: u32, w: Why) {
    if !count() {
        return;
    }
    let base = [C::EndComputeBarrier, C::EndBlitBarrier, C::EndRenderBarrier][kind] as usize;
    let at = base
        + match w {
            Why::Barrier => 0,
            Why::Switch => 1,
            Why::Other => 2,
        };
    COUNTS[at].fetch_add(1, Ordering::Relaxed);
    EVER[at].fetch_add(1, Ordering::Relaxed);
    if kind == 0 {
        add(C::Encoders, 1);
        add(C::Dispatches, u64::from(dispatches));
        add(
            match dispatches {
                0 | 1 => C::Disp1,
                2..=3 => C::Disp2To3,
                4..=7 => C::Disp4To7,
                8..=15 => C::Disp8To15,
                _ => C::Disp16Plus,
            },
            1,
        );
    }
}

/// A compute encoder was opened concurrent by [`concurrent`].
pub(crate) fn opened_concurrent() {
    if count() {
        add(C::ConcurrentEncoders, 1);
    }
}

/// A barrier a Metal 4 run narrowed ([`precise`]).
pub(crate) fn narrowed() {
    add(C::Narrowed, 1);
}

/// The counters line, once a second beside the frame line.
pub(crate) fn report(per: f64, unit: &str) {
    if !count() {
        return;
    }
    let v: Vec<u64> = COUNTS
        .iter()
        .map(|a| a.swap(0, Ordering::Relaxed))
        .collect();
    let n = |c: C| v[c as usize] as f64 / per;
    let line = format!(
        "tarpon-d3d12: G2 per {unit}: compute encoders {:.1} with {:.1} dispatches (1: {:.1}, 2-3: {:.1}, 4-7: {:.1}, \
         8-15: {:.1}, 16+: {:.1}); encoders ended by a barrier / a switch of kind / other: compute {:.1}/{:.1}/{:.1}, \
         blit {:.1}/{:.1}/{:.1}, render {:.1}/{:.1}/{:.1}; dispatches after the first of an encoder {:.1}: barrier before \
         it and its accesses call for it {:.1}, barrier before it and not called for {:.1}, none before it and called for \
         {:.1}, none and not called for {:.1}; of the called for, by our own work or an unknown access {:.1} / {:.1}; \
         dispatches that overlap the one before (TARPON_COMPUTE_CONCURRENT {:?}) {:.1}, concurrent encoders {:.1}, \
         barriers narrowed to dispatch to dispatch (TARPON_BARRIER_PRECISE {:?}) {:.1}",
        n(C::Encoders),
        n(C::Dispatches),
        n(C::Disp1),
        n(C::Disp2To3),
        n(C::Disp4To7),
        n(C::Disp8To15),
        n(C::Disp16Plus),
        n(C::EndComputeBarrier),
        n(C::EndComputeSwitch),
        n(C::EndComputeOther),
        n(C::EndBlitBarrier),
        n(C::EndBlitSwitch),
        n(C::EndBlitOther),
        n(C::EndRenderBarrier),
        n(C::EndRenderSwitch),
        n(C::EndRenderOther),
        n(C::Second),
        n(C::Needed),
        n(C::Unneeded),
        n(C::Missing),
        n(C::Independent),
        n(C::Forced),
        n(C::Unknown),
        concurrent(),
        n(C::Overlapped),
        n(C::ConcurrentEncoders),
        precise(),
        n(C::Narrowed),
    );
    tracing::info!("{line}");
    eprintln!("{line}");
}

/// A test's view: the counters since the start of the process.
pub(crate) fn snapshot() -> Vec<u64> {
    EVER.iter().map(|a| a.load(Ordering::Relaxed)).collect()
}

// ------------------------------------------------------------ root access

/// One root parameter's way of reaching resources.
#[derive(Clone, Debug)]
enum Param {
    /// Constants.
    Plain,
    /// A root view: a buffer by address.
    View { write: bool },
    /// A descriptor table's ranges.
    Table(Vec<Range>),
}

#[derive(Clone, Copy, Debug)]
struct Range {
    write: bool,
    sampler: bool,
    from: u64,
    /// `u64::MAX`: unbounded (to the heap's end).
    count: u64,
}

/// A root signature's parameters, for working out what a dispatch reaches.
#[derive(Clone, Debug, Default)]
pub(crate) struct RootAccess {
    /// The heaps are indexed directly: any slot may be reached.
    direct: bool,
    params: Vec<Param>,
    /// Made from a root signature (a pipeline of ours without one is
    /// unknown).
    known: bool,
}

/// `desc`'s accesses.
pub(crate) fn root_access(root: &root::Parsed) -> RootAccess {
    // CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED and SAMPLER_HEAP_DIRECTLY_INDEXED.
    let direct = root.flags.0 & (0x400 | 0x800) != 0;
    let mut params = Vec::new();
    for p in &root.params {
        // SAFETY: the union member the type names.
        let param = unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => Param::Plain,
                D3D12_ROOT_PARAMETER_TYPE_CBV | D3D12_ROOT_PARAMETER_TYPE_SRV => {
                    Param::View { write: false }
                }
                D3D12_ROOT_PARAMETER_TYPE_UAV => Param::View { write: true },
                _ => {
                    let t = &p.Anonymous.DescriptorTable;
                    let ranges = root::slice(t.pDescriptorRanges, t.NumDescriptorRanges);
                    let mut at = 0u64;
                    let mut out = Vec::new();
                    for r in ranges {
                        let from = if r.OffsetInDescriptorsFromTableStart == 0xffff_ffff {
                            at
                        } else {
                            u64::from(r.OffsetInDescriptorsFromTableStart)
                        };
                        let count = if r.NumDescriptors == u32::MAX {
                            u64::MAX
                        } else {
                            u64::from(r.NumDescriptors)
                        };
                        at = from.saturating_add(count);
                        out.push(Range {
                            write: r.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                            sampler: r.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                            from,
                            count,
                        });
                    }
                    Param::Table(out)
                }
            }
        };
        params.push(param);
    }
    RootAccess {
        direct,
        params,
        known: true,
    }
}

// ----------------------------------------------------------- backing views

/// Texture views of buffers (typed buffer views), by the buffer they view.
static BACKING: Mutex<Option<HashMap<Handle, Handle>>> = Mutex::new(None);

/// `view` is a texture over `buffer`'s bytes.
pub(crate) fn note_backing(view: Handle, buffer: Handle) {
    if !tracking() || view == buffer || view == 0 {
        return;
    }
    BACKING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(view, buffer);
}

/// The views `gone` and every view of `buffer` are let go: a new object at
/// a released one's address must not read as a view of the buffer before it
/// (it would join unrelated buffers in the tracker, or hide a conflict).
pub(crate) fn forget_backing(gone: &[Handle], buffer: Handle) {
    let mut map = BACKING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = map.as_mut() {
        for v in gone {
            m.remove(v);
        }
        if buffer != 0 {
            m.retain(|_, b| *b != buffer);
        }
    }
}

// ---------------------------------------------------------------- accesses

/// What one dispatch reaches.
#[derive(Clone, Debug, Default)]
pub(crate) struct Access {
    reads: Vec<Handle>,
    writes: Vec<Handle>,
    /// Anything may be reached.
    unknown: bool,
}

impl Access {
    /// What it reads.
    pub(crate) fn reads(&self) -> &[Handle] {
        &self.reads
    }
    /// What it writes.
    pub(crate) fn writes(&self) -> &[Handle] {
        &self.writes
    }
    /// Whether anything may be reached.
    pub(crate) fn is_unknown(&self) -> bool {
        self.unknown
    }
    #[cfg(test)]
    pub(crate) fn unknown() -> Access {
        Access {
            unknown: true,
            ..Default::default()
        }
    }
    /// Reads `h`.
    pub(crate) fn read(&mut self, h: Handle) {
        if h != 0 {
            self.reads.push(h);
        }
    }
    /// Writes (and may read) `h`.
    pub(crate) fn write(&mut self, h: Handle) {
        if h != 0 {
            self.writes.push(h);
        }
    }
}

/// The dispatch's accesses by the pipeline's root signature, the bound
/// roots and the bound heaps.
pub(crate) fn access(
    p: &Pipeline,
    roots: &Roots,
    heaps: &[(D3D12_DESCRIPTOR_HEAP_TYPE, Handle, &'static Slots)],
    indirect: Option<Handle>,
    icb: bool,
) -> Access {
    let mut a = Access::default();
    if icb || !p.access.known || p.access.direct || patches::on() {
        a.unknown = true;
        return a;
    }
    let backing = BACKING.lock().unwrap_or_else(|e| e.into_inner());
    let norm = |h: Handle| -> Handle {
        backing
            .as_ref()
            .and_then(|m| m.get(&h).copied())
            .unwrap_or_else(|| textures::base_of(h))
    };
    roots.for_each(|param, root| {
        let RootRef::Va(va) = root else {
            return;
        };
        match p.access.params.get(param as usize) {
            Some(Param::Plain) | None => {
                // A bound address the signature has no use for: not ours to
                // reason about.
                if p.access.params.get(param as usize).is_none() {
                    a.unknown = true;
                }
            }
            Some(Param::View { write }) => match buffer_span(va) {
                Some((h, _)) => {
                    if *write {
                        a.write(norm(h));
                    } else {
                        a.read(norm(h));
                    }
                }
                None => a.unknown = true,
            },
            Some(Param::Table(ranges)) => {
                let Some(&(_, _, slots)) = heaps.iter().find(|(kind, _, s)| {
                    *kind != D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
                        && s.gpu != 0
                        && va >= s.gpu
                        && va < s.gpu + (s.count * ENTRY) as u64
                }) else {
                    a.unknown = true;
                    return;
                };
                let first = ((va - slots.gpu) / ENTRY as u64) as usize;
                for r in ranges.iter().filter(|r| !r.sampler) {
                    let from = first.saturating_add(r.from.min(usize::MAX as u64) as usize);
                    let to = if r.count == u64::MAX {
                        slots.count
                    } else {
                        from.saturating_add(r.count as usize).min(slots.count)
                    };
                    for i in from..to {
                        let h = slots.resources.get(i);
                        if h == 0 {
                            continue;
                        }
                        if r.write {
                            a.write(norm(h));
                        } else {
                            a.read(norm(h));
                        }
                    }
                }
            }
        }
    });
    drop(backing);
    if let Some(b) = indirect {
        a.read(b);
    }
    a.reads.sort_unstable();
    a.reads.dedup();
    a.writes.sort_unstable();
    a.writes.dedup();
    a
}

/// The accesses of the dispatches since the last memory barrier.
#[derive(Default)]
pub(crate) struct Tracker {
    reads: HashSet<Handle>,
    writes: HashSet<Handle>,
    unknown: bool,
}

impl Tracker {
    pub(crate) fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.unknown = false;
    }

    /// Whether `a` reads or writes what was written, or writes what was
    /// read, since the last memory barrier.
    pub(crate) fn conflicts(&self, a: &Access) -> bool {
        a.unknown
            || self.unknown
            || a.reads
                .iter()
                .chain(&a.writes)
                .any(|h| self.writes.contains(h))
            || a.writes.iter().any(|h| self.reads.contains(h))
    }

    fn absorb(&mut self, a: &Access) {
        self.unknown |= a.unknown;
        self.reads.extend(a.reads.iter().copied());
        self.writes.extend(a.writes.iter().copied());
    }

    /// An aliasing barrier or other work the dispatches' accesses do not
    /// show: everything since is unknown.
    pub(crate) fn poison(&mut self) {
        self.unknown = true;
    }

    /// The decision for a dispatch with `before` dispatches before it in its
    /// encoder: whether a memory barrier stands before it. `title` is what
    /// the title's barriers and the switches ask for today; `forced` a
    /// barrier our own work needs.
    pub(crate) fn decide(&mut self, a: &Access, before: u32, title: bool, forced: bool) -> bool {
        if before == 0 {
            self.clear();
        }
        let called_for = before > 0 && (forced || self.conflicts(a));
        if count() && before > 0 {
            add(C::Second, 1);
            match (title, called_for) {
                (true, true) => add(C::Needed, 1),
                (true, false) => add(C::Unneeded, 1),
                (false, true) => add(C::Missing, 1),
                (false, false) => add(C::Independent, 1),
            }
            if called_for {
                if forced {
                    add(C::Forced, 1);
                } else if a.unknown || self.unknown {
                    add(C::Unknown, 1);
                }
            }
        }
        if called_for {
            self.clear();
        }
        self.absorb(a);
        let emit = if concurrent() == Mode::On {
            called_for
        } else {
            title
        };
        if concurrent() == Mode::On && before > 0 && !called_for && count() {
            add(C::Overlapped, 1);
        }
        emit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn acc(reads: &[Handle], writes: &[Handle]) -> Access {
        let mut a = Access::default();
        reads.iter().for_each(|&h| a.read(h));
        writes.iter().for_each(|&h| a.write(h));
        a
    }

    #[test]
    fn a_released_view_is_not_taken_for_a_view_of_its_buffer_again() {
        let (view, buffer) = (0x7f00_1000u64, 0x7f00_2000u64);
        BACKING
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .insert(view, buffer);
        forget_backing(&[view], 0);
        assert!(
            BACKING
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .get(&view)
                .is_none()
        );
        BACKING
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .insert(view, buffer);
        forget_backing(&[], buffer);
        assert!(
            BACKING
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .get(&view)
                .is_none()
        );
    }

    #[test]
    fn a_read_after_a_write_and_a_write_after_a_read_are_called_for() {
        let mut t = Tracker::default();
        assert!(!t.conflicts(&acc(&[], &[1])));
        t.decide(&acc(&[2], &[1]), 0, true, false);
        assert!(t.conflicts(&acc(&[1], &[])), "read after write");
        assert!(t.conflicts(&acc(&[], &[1])), "write after write");
        assert!(t.conflicts(&acc(&[], &[2])), "write after read");
        assert!(!t.conflicts(&acc(&[2], &[3])), "read after read");
        assert!(!t.conflicts(&acc(&[4], &[5])), "disjoint");
    }

    #[test]
    fn unknown_conflicts_with_everything_before_and_after() {
        let mut t = Tracker::default();
        assert!(t.conflicts(&Access::unknown()));
        t.decide(&Access::unknown(), 0, true, false);
        assert!(t.conflicts(&acc(&[9], &[])));
        // A barrier forgets it.
        assert!(t.decide(&acc(&[9], &[]), 1, true, false));
        assert!(!t.conflicts(&acc(&[8], &[])));
    }

    #[test]
    fn a_new_encoder_forgets_and_a_barrier_clears() {
        let mut t = Tracker::default();
        t.decide(&acc(&[], &[1]), 0, true, false);
        assert!(t.conflicts(&acc(&[1], &[])));
        t.decide(&acc(&[1], &[]), 1, true, false);
        // After the barrier only the dispatch that stood behind it is held.
        assert!(!t.conflicts(&acc(&[1], &[])), "read after read");
        assert!(t.conflicts(&acc(&[], &[1])), "write after read");
        t.decide(&acc(&[], &[7]), 0, true, false);
        assert!(!t.conflicts(&acc(&[1], &[1])), "a new encoder");
    }

    #[test]
    fn forced_always_stands() {
        let mut t = Tracker::default();
        t.decide(&acc(&[], &[1]), 0, true, false);
        assert!(t.decide(&acc(&[5], &[6]), 1, true, true));
    }
}
