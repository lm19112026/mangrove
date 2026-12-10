//! A compute program's reads of buffer views, proven in bounds by the
//! program itself ([`super::super::BoundsProof`], `MANGROVE_BOUNDS_PROOF`).
//!
//! The Metal Shader Converter makes every read of a heap buffer view
//! robust: a pointer select per read, the view's size loaded from its
//! descriptor and compared with the read's offset, so that a read past the
//! view's end or through a null view reads zero, as D3D12 says. The select
//! gives each run of reads a pointer of its own, which the GPU's compiler
//! keeps in registers: the biggest of the title's programs spill most of
//! their registers to the stack for it, and without the checks they spill
//! half as much.
//!
//! A program cannot leave the checks out for good: an out-of-bounds read of
//! a view that is not mapped past its end faults the device. So the checks
//! leave one of two pipelines of the program (the converter is told by a
//! marker in the module, `mangrove.bounds_proven`), and a test at the entry
//! decides, for the dispatch, which of the two does the work: the test holds
//! where every constant-offset read of a heap buffer view lies inside its
//! view (the sizes the descriptors give, read at the entry from copies of
//! the handles' computations) and, in the program that is to run without
//! checks, where every other read through a heap view is its own robust
//! form: its offset clamped and its dwords zeroed where the converter's check
//! would have failed ([`Lower::bounds_clamp`]). The unchecked program runs
//! where the test holds and leaves where it does not, the checked program
//! the other way round; the host runs both for each dispatch, one of them
//! does nothing. Where the test holds, every read of the unchecked program
//! is one the converter's check passes, so it reads what the checked
//! program reads; a program with any other access through a heap view
//! (a store, an atomic, a structured or typed read, a read at an offset
//! that is not constant) has no pair.

use super::*;
use super::super::BoundsProof;

/// What a handle a call uses is.
enum Handle {
    /// A heap view: its props (first dword).
    Heap(u32),
    /// A root descriptor's or the user data's, which the converter does not
    /// check.
    Root,
    Other,
}

impl Lower<'_> {
    /// The offset and zeroing condition of a read of the raw view of
    /// `bytes` bytes at byte offset `at` as the converter's check makes it
    /// (`(at >> 2) < (bytes >> 2)`, else the pointer is null and the read
    /// gives zero): the program that runs without the check makes it
    /// itself, reading the first dword where the check fails and zeroing
    /// the result. The other forms read at `at` unchanged.
    pub(super) fn bounds_clamp(&mut self, at: V, bytes: V) -> (V, Option<V>) {
        if self.x.bounds_proof != BoundsProof::Unchecked {
            return (at, None);
        }
        let c = self.cur;
        let two = self.s.m.i32(2);
        let dwords = self.s.m.bin(c, Bin::LShr, at, two);
        let limit = self.s.m.bin(c, Bin::LShr, bytes, two);
        let ok = self.s.m.cmp(c, pred::IULT, dwords, limit);
        let zero = self.s.m.i32(0);
        (self.s.m.select(c, ok, at, zero), Some(ok))
    }

    /// Notes that call `r` reads through a heap view with a form of its own
    /// ([`Lower::bounds_clamp`]; `ok` its condition): it needs no proof, and
    /// its dwords are zero where `ok` fails.
    pub(super) fn bounds_register(&mut self, r: V, ok: Option<V>) {
        if self.x.bounds_proof == BoundsProof::Off {
            return;
        }
        self.bounds_safe.push(r);
        if let Some(ok) = ok {
            self.s.m.zeroed.insert(r, [Some(ok); 4]);
        }
    }

    fn handle_kind(&self, h: V) -> Handle {
        let m = &self.s.m;
        let Some((name, args)) = m.call_parts(h) else {
            return Handle::Other;
        };
        if name != "dx.op.annotateHandle" || args.len() < 3 {
            return Handle::Other;
        }
        let props = m
            .aggregate_ints(args[2])
            .and_then(|p| p.first().copied())
            .map_or(0, |p| p as u32);
        match m.call_parts(args[1]).map(|(n, _)| n) {
            Some("dx.op.createHandleFromHeap") => Handle::Heap(props),
            Some("dx.op.createHandleFromBinding") => Handle::Root,
            _ => Handle::Other,
        }
    }

    /// The end of the proof's block: for the program of a pair, tests every
    /// constant-offset read of a heap buffer view, puts the test first, and
    /// branches on it (see the module notes). `Err` names why the program
    /// has no pair.
    pub(super) fn bounds_guard(&mut self) -> Result<(), &'static str> {
        let mode = self.x.bounds_proof;
        if mode == BoundsProof::Off {
            return Ok(());
        }
        if self.s.threads.is_none() || self.s.mesh.is_some() || self.s.gs.is_some() {
            return Err("not a compute program");
        }
        // What the program reads through heap views.
        let mut need: Vec<(V, u32)> = Vec::new();
        for call in self.s.m.live_calls() {
            let Some((name, args)) = self.s.m.call_parts(call) else {
                continue;
            };
            let (name, args) = (name.to_owned(), args.to_vec());
            let memory = name.starts_with("dx.op.rawBufferLoad")
                || name.starts_with("dx.op.rawBufferStore")
                || name.starts_with("dx.op.bufferLoad")
                || name.starts_with("dx.op.bufferStore")
                || name.starts_with("dx.op.bufferUpdateCounter")
                || name.starts_with("dx.op.atomic")
                || name.starts_with("dx.op.cbufferLoad");
            if !memory || args.len() < 2 {
                continue;
            }
            let props = match self.handle_kind(args[1]) {
                Handle::Root => continue,
                Handle::Other => return Err("a buffer access through a handle of unknown kind"),
                Handle::Heap(props) => props,
            };
            if !name.starts_with("dx.op.rawBufferLoad") {
                return Err("a store, atomic, typed or constant-buffer access through a heap view");
            }
            if self.bounds_safe.contains(&call) {
                continue;
            }
            // A raw view read at a constant byte offset.
            if props & 0xFF != 11 || args.len() < 6 {
                return Err("a read of a heap view that is not raw");
            }
            let (Some(at), Some(mask)) = (self.s.m.int_sum(args[2]), self.s.m.int_value(args[4]))
            else {
                return Err("a read of a heap view at an offset that is not constant");
            };
            let end = u32::try_from(at)
                .ok()
                .and_then(|at| at.checked_add(4 * (8 - (mask as u8).leading_zeros())))
                .ok_or("a read at an offset past 4 GiB")?;
            match need.iter_mut().find(|n| n.0 == args[1]) {
                Some(n) => n.1 = n.1.max(end),
                None => need.push((args[1], end)),
            }
        }
        if need.is_empty() {
            return Err("no constant-offset read of a heap view to prove");
        }
        // The copies of the handles' computations, in the block that will
        // run first.
        let strides: Vec<V> = self.s.root_srvs.iter().map(|r| r.1).collect();
        let call_ok = move |name: &str, args: &[V]| match name {
            "dx.op.createHandleFromHeap"
            | "dx.op.createHandleFromBinding"
            | "dx.op.annotateHandle"
            | "dx.op.cbufferLoadLegacy.i32" => true,
            // The view-stride table, which no program writes.
            "dx.op.rawBufferLoad.f32" => args.get(1).is_some_and(|h| strides.contains(h)),
            _ => false,
        };
        let mut memo = Map::default();
        let body = self.s.m.move_entry_down();
        let mut copies = Vec::new();
        for &(h, end) in &need {
            let Some(copy) = self.s.m.copy_computation(h, 0, &mut memo, &call_ok) else {
                // Put the entry back as it was: the caller drops the module.
                return Err("a heap view whose handle depends on the lane or on memory");
            };
            copies.push((copy, end));
        }
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let iu = self.s.m.undef(i32t);
        let mut proven: Option<V> = None;
        for (h, end) in copies {
            let d = self
                .s
                .op(0, "getDimensions", Attr::ReadOnly, dims, 72, &[h, iu]);
            let size = self.s.m.extract(0, d, 0);
            let end = self.s.m.i32(end);
            let inside = self.s.m.cmp(0, pred::IUGE, size, end);
            proven = Some(match proven {
                Some(p) => self.s.m.bin(0, Bin::And, p, inside),
                None => inside,
            });
        }
        let proven = proven.expect("a proof");
        let done = self.s.m.new_block();
        self.s.m.terminate(done, Term::Ret);
        let (taken, other) = match mode {
            BoundsProof::Unchecked => (body, done),
            _ => (done, body),
        };
        self.s.m.terminate(0, Term::CondBr(proven, taken, other));
        if mode == BoundsProof::Unchecked {
            self.s.bounds_proven = true;
        }
        Ok(())
    }
}
