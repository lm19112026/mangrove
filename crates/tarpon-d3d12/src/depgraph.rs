//! The frame dependency graph, first step: what freedom the title's own
//! work leaves a scheduler (`TARPON_DEPGRAPH=1`, check only: nothing about
//! the encoding changes; implies the per-encoder GPU times of
//! [`crate::submit::enctime`]).
//!
//! Every encoder is a node with the time it ran, what it reads and writes
//! (the union over its dispatches of [`crate::g2::Access`], which comes from
//! the root signature and the bound heaps, "unknown" where a shader indexes
//! the heaps directly or reaches unbound memory) and its kind. Per frame the
//! nodes are scheduled as early as their accesses allow, on unlimited
//! hardware, in the order they were submitted:
//!
//! - a node starts after the writers of what it reads and after the readers
//!   and writers of what it writes;
//! - a node with unknown reads starts after every writer before it; one with
//!   unknown writes after every node before it; and every node starts after
//!   the unknown writers before it (it may read what they wrote), and a write
//!   waits for unknown readers.
//!
//! The longest chain is the critical path. The difference between the sum of
//! the nodes' times and it bounds what any reorder or overlap could win
//! (loosely: two kernels that each fill the GPU gain nothing by overlapping;
//! what is won is the time of starved nodes, which this does not know). The
//! more useful numbers are the shares: how much of the GPU time sits in
//! nodes whose accesses are known at all, by kind, and how many nodes could
//! start earlier than the one before them. Those say whether a reach
//! analysis is worth building, and which encoders it must cover first.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// `TARPON_DEPGRAPH=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_DEPGRAPH").is_ok_and(|v| v == "1"))
}

/// What the dispatches of the open encoder reach, together.
#[derive(Clone, Debug, Default)]
pub(crate) struct Union {
    reads: Vec<Handle>,
    writes: Vec<Handle>,
    unknown: bool,
    /// Whether a dispatch was noted at all.
    pub(crate) any: bool,
}

impl Union {
    /// Adds one dispatch's access.
    pub(crate) fn add(&mut self, a: &crate::g2::Access) {
        self.any = true;
        self.unknown |= a.is_unknown();
        self.reads.extend_from_slice(a.reads());
        self.writes.extend_from_slice(a.writes());
    }

    /// The node for an encoder of `kind` that ran `ns`: known only for a
    /// compute encoder whose dispatches were all noted.
    pub(crate) fn node(self, kind: &str, ns: u64) -> Node {
        let known = kind == "compute" && self.any && !self.unknown;
        let (mut reads, mut writes) = (self.reads, self.writes);
        reads.sort_unstable();
        reads.dedup();
        writes.sort_unstable();
        writes.dedup();
        Node {
            kind: kind.to_owned(),
            ns,
            reads,
            writes,
            known,
            frame: FRAME.load(Ordering::Relaxed),
        }
    }
}

/// The presents so far.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// One encoder's place in the graph.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub kind: String,
    pub ns: u64,
    pub reads: Vec<Handle>,
    pub writes: Vec<Handle>,
    /// Reads and writes are complete; else it may reach anything.
    pub known: bool,
    /// The frame it was committed in.
    pub frame: u64,
}

/// The result of scheduling one frame's nodes.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Schedule {
    /// The sum of the nodes' times.
    pub total: u64,
    /// The longest chain.
    pub critical: u64,
    pub nodes: u64,
    /// Nodes that start before the end of the node submitted just before.
    pub early: u64,
    /// Time in nodes whose accesses are known.
    pub known_ns: u64,
}

/// Schedules `nodes` (in submission order) as early as their accesses
/// allow, on unlimited hardware.
pub(crate) fn schedule(nodes: &[Node]) -> Schedule {
    let mut s = Schedule::default();
    // The time the last writer / the latest reader of a resource finishes.
    let mut wfin: HashMap<Handle, u64> = HashMap::new();
    let mut rfin: HashMap<Handle, u64> = HashMap::new();
    let (mut all_w, mut all_any) = (0u64, 0u64);
    let (mut unk_w, mut unk_r) = (0u64, 0u64);
    let mut prev_end = 0u64;
    for n in nodes {
        let mut start = unk_w;
        if n.known {
            for r in &n.reads {
                start = start.max(wfin.get(r).copied().unwrap_or(0));
            }
            for w in &n.writes {
                start = start.max(wfin.get(w).copied().unwrap_or(0));
                start = start.max(rfin.get(w).copied().unwrap_or(0));
            }
            if !n.writes.is_empty() {
                start = start.max(unk_r);
            }
        } else {
            // Unknown reads: after every writer; unknown writes: after
            // every node.
            start = start.max(all_any);
        }
        let end = start + n.ns;
        if start < prev_end {
            s.early += 1;
        }
        prev_end = end;
        s.total += n.ns;
        s.nodes += 1;
        if n.known {
            s.known_ns += n.ns;
            for r in &n.reads {
                let e = rfin.entry(*r).or_default();
                *e = (*e).max(end);
            }
            for w in &n.writes {
                let e = wfin.entry(*w).or_default();
                *e = (*e).max(end);
                all_w = all_w.max(end);
            }
        } else {
            unk_w = unk_w.max(end);
            unk_r = unk_r.max(end);
            all_w = all_w.max(end);
        }
        all_any = all_any.max(end);
        s.critical = s.critical.max(end);
    }
    let _ = all_w;
    s
}

struct State {
    /// Nodes by the frame they were committed in, until it is complete.
    nodes: std::collections::BTreeMap<u64, Vec<Node>>,
    /// Per frame schedules since the last report.
    #[allow(clippy::type_complexity)]
    sums: Vec<(Schedule, HashMap<String, (u64, u64)>)>,
}

static STATE: Mutex<State> = Mutex::new(State {
    nodes: std::collections::BTreeMap::new(),
    sums: Vec::new(),
});

/// A present ended a frame.
pub(crate) fn present() {
    if on() {
        FRAME.fetch_add(1, Ordering::Relaxed);
    }
}

/// A command buffer that held one encoder is done: its node.
pub(crate) fn note(node: Node) {
    if !on() {
        return;
    }
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .nodes
        .entry(node.frame)
        .or_default()
        .push(node);
}

/// Schedules the frames that must be complete by now (older than the
/// frame before the present one: command buffers finish after the present
/// that follows them).
fn settle(st: &mut State) {
    let now = FRAME.load(Ordering::Relaxed);
    let done: Vec<u64> = st.nodes.keys().copied().filter(|f| f + 3 <= now).collect();
    for f in done {
        let nodes = st.nodes.remove(&f).unwrap_or_default();
        if nodes.is_empty() {
            continue;
        }
        let sched = schedule(&nodes);
        let mut by: HashMap<String, (u64, u64)> = HashMap::new();
        for n in &nodes {
            let e = by
                .entry(format!("{} {}", n.kind, if n.known { "known" } else { "unknown" }))
                .or_default();
            e.0 += 1;
            e.1 += n.ns;
        }
        st.sums.push((sched, by));
    }
}

static LINES: AtomicU64 = AtomicU64::new(0);

/// The line for the frame report: means over the frames since the last.
pub(crate) fn report() -> Option<String> {
    if !on() {
        return None;
    }
    let sums = {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        settle(&mut st);
        std::mem::take(&mut st.sums)
    };
    if sums.is_empty() {
        return None;
    }
    let f = sums.len() as f64;
    let ms = |v: u64| v as f64 / 1e6 / f;
    let total: u64 = sums.iter().map(|s| s.0.total).sum();
    let critical: u64 = sums.iter().map(|s| s.0.critical).sum();
    let known: u64 = sums.iter().map(|s| s.0.known_ns).sum();
    let nodes: u64 = sums.iter().map(|s| s.0.nodes).sum();
    let early: u64 = sums.iter().map(|s| s.0.early).sum();
    let mut by: HashMap<String, (u64, u64)> = HashMap::new();
    for (_, m) in &sums {
        for (k, v) in m {
            let e = by.entry(k.clone()).or_default();
            e.0 += v.0;
            e.1 += v.1;
        }
    }
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by_key(|a| std::cmp::Reverse(a.1.1));
    let kinds = by
        .iter()
        .map(|(k, (n, ns))| format!("{k} {:.1} ms in {:.0} nodes", ms(*ns), *n as f64 / f))
        .collect::<Vec<_>>()
        .join(", ");
    LINES.fetch_add(1, Ordering::Relaxed);
    Some(format!(
        "tarpon-d3d12: dependency graph (TARPON_DEPGRAPH, over {f:.0} frames, per frame): {:.1} ms of GPU time in {:.0} encoders, \
         critical path {:.1} ms on unlimited hardware ({:.1} ms of freedom), accesses known for {:.1} ms ({:.0} %), \
         {:.0} encoders could start before the one before ended; by kind: {kinds}",
        ms(total),
        nodes as f64 / f,
        ms(critical),
        ms(total.saturating_sub(critical)),
        ms(known),
        100.0 * known as f64 / total.max(1) as f64,
        early as f64 / f,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(reads: &[Handle], writes: &[Handle], ns: u64, known: bool) -> Node {
        Node {
            kind: "compute".into(),
            ns,
            reads: reads.to_vec(),
            writes: writes.to_vec(),
            known,
            frame: 0,
        }
    }

    #[test]
    fn independent_nodes_overlap_dependent_ones_chain() {
        // a writes 1, b writes 2, c reads 1 and 2.
        let s = schedule(&[
            node(&[], &[1], 10, true),
            node(&[], &[2], 10, true),
            node(&[1, 2], &[3], 5, true),
        ]);
        assert_eq!((s.total, s.critical, s.early), (25, 15, 1));
        assert_eq!(s.known_ns, 25);
    }

    #[test]
    fn a_write_waits_for_earlier_readers_and_writers() {
        let s = schedule(&[
            node(&[1], &[], 10, true),
            node(&[], &[1], 10, true),
            node(&[], &[1], 10, true),
        ]);
        assert_eq!(s.critical, 30);
    }

    #[test]
    fn unknown_accesses_are_barriers_in_both_directions() {
        // unknown writer, then known nodes: they wait for it.
        let s = schedule(&[
            node(&[], &[], 10, false),
            node(&[1], &[2], 10, true),
            node(&[3], &[4], 10, true),
        ]);
        assert_eq!(s.critical, 20, "the two known ones overlap after it");
        // known nodes first, then an unknown one: it waits for all.
        let s = schedule(&[
            node(&[], &[1], 10, true),
            node(&[], &[2], 20, true),
            node(&[], &[], 5, false),
        ]);
        assert_eq!(s.critical, 25);
        assert_eq!(s.known_ns, 30);
    }

    #[test]
    fn a_union_is_known_only_for_a_compute_encoder_with_known_dispatches() {
        let mut u = Union::default();
        assert!(!u.clone().node("compute", 1).known, "no dispatch noted");
        u.any = true;
        assert!(u.clone().node("compute", 1).known);
        assert!(!u.clone().node("pass", 1).known);
        u.unknown = true;
        assert!(!u.node("compute", 1).known);
    }
}
