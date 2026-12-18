//! Rendezvous of the two 32-lane halves of each console wave in a group of
//! several console waves, in whole-wave halves ([`super::retry`]).
//!
//! A group barrier needs every thread of the group, and a console wave64
//! takes its own path: a program whose waves run different branches (one
//! wave walks a list while another does other work, say) has no block all
//! of them run together to pass values between the halves in. Each half
//! waits for the other on group-shared memory instead, as the rendezvous of
//! `lower::meet` does: a host wave only ever waits for the other half of
//! its own console wave, which is resident in the group whenever it is.
//!
//! The console wave takes one path through whole-wave halves: its branches
//! test votes over both halves and scalars each half computes alike, so the
//! halves run the same exchanges in the same order. That order is the
//! pairing: the `n`th exchange of one half is the `n`th of the other, with
//! no site to name. Each host wave counts its exchanges (`count`), publishes
//! its words in the copy of the `n`th's parity, then its `arrive` word
//! (`n`), and waits for the other half's to reach `n`. Two copies are all
//! it takes: a half cannot reach exchange `n + 1` before the other has
//! arrived at `n`, which it does only after it read the half's words of
//! exchange `n - 1`, the other copy.
//!
//! Where the group's waves are together ([`Lower::pair_here`]) the group
//! barriers of [`Lower::exchange_halves`] serve as before. The wait is
//! bounded ([`MEET_SPINS`]): a half that waits that long reads the other's
//! words as they are (a stand-in, never a hang of the device).
//!
//! The words are zeroed in the entry block, before one group barrier:
//! group-shared memory starts undefined.

use super::*;

/// Console lanes per host wave in halves.
const HALF: u32 = 32;

/// How many times a half polls the other's arrival before it goes on with a
/// stand-in. Small on purpose: a half only ever waits for a host wave that
/// is resident (a threadgroup's waves all are) and a moment behind, so the
/// wait is some microseconds; a pairing that is out of step (the halves do
/// not run the same exchanges) must end in about a millisecond a wait, not
/// stall the device until its watchdog.
const PAIR_SPINS: u32 = if cfg!(test) { 1 << 14 } else { 1 << 12 };

/// The group-shared dwords a D3D12 compute program may declare, at most.
const GROUP_SHARED_DWORDS: u32 = 8192;

/// The group-shared words of the rendezvous.
#[derive(Clone, Copy)]
pub(super) struct PairWords {
    /// Per host wave: the exchanges it has made.
    count: V,
    /// Per host wave: the exchange whose words it has published last.
    arrive: V,
    /// Three payload dwords, two copies of a dword per host wave each.
    data: [V; 3],
}

/// Why an exchange cannot wait for the other half where it is.
const PAIR_AWAY: Why = "a rendezvous between 32-lane halves away from the block being lowered";
const PAIR_ROOM: Why = "no group-shared memory left to pass values between 32-lane halves";

impl Lower<'_> {
    /// Whether the exchange being lowered waits for the other half on
    /// group-shared words: halves of several console waves, in a block the
    /// group's waves do not all run together.
    pub(super) fn pair_here(&self) -> bool {
        self.pair_on && !self.group_step.get(self.cur_ir).copied().unwrap_or(false)
    }

    /// The rendezvous words, zeroed by every thread in the entry block
    /// before a group barrier; none where no wave pairs.
    pub(super) fn pair_prologue(&mut self) {
        if !self.pair_on {
            return;
        }
        let group: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        let slots = group.div_ceil(HALF);
        let used = self.s.lds_dwords + slots * 8;
        if used > GROUP_SHARED_DWORDS {
            // No room: a pair exchange will say so where it is needed.
            return;
        }
        let i32t = self.s.t.i32;
        let make = |l: &mut Self, name: &str, len: u32| {
            let arr = l.s.m.array(len, i32t);
            l.s.m.global(name, arr, 3)
        };
        let count = make(self, "pair_count", slots);
        let arrive = make(self, "pair_arrive", slots);
        let data = [
            make(self, "pair_data0", 2 * slots),
            make(self, "pair_data1", 2 * slots),
            make(self, "pair_data2", 2 * slots),
        ];
        let c = self.cur;
        let f = self.relabelled_flat();
        let zero = self.s.m.i32(0);
        for (words, len) in [
            (count, slots),
            (arrive, slots),
            (data[0], 2 * slots),
            (data[1], 2 * slots),
            (data[2], 2 * slots),
        ] {
            // A thread zeroes the word of its own flat id, or the last one
            // where it is past them: every word has a thread (the group is
            // at least as large as the words).
            let n = self.s.m.i32(len);
            let last = self.s.m.i32(len - 1);
            let inside = self.s.m.cmp(c, pred::IULT, f, n);
            let at = self.s.m.select(c, inside, f, last);
            let ptr = self.s.m.element(c, words, at);
            self.s.m.store(c, ptr, zero);
        }
        self.group_barrier();
        self.pair_words = Some(PairWords {
            count,
            arrive,
            data,
        });
    }

    /// What each half of this lane's console wave gives as `own` (a dword
    /// the same in every lane of a host wave, `N` of them): (lower half's,
    /// upper half's), the other's `missing` where the console wave has no
    /// upper half. Waits for the other half at [`Lower::cur`], which moves
    /// past the wait.
    pub(super) fn pair_payload<const N: usize>(
        &mut self,
        own: [V; N],
        missing: [V; N],
        at: usize,
    ) -> Result<[[V; N]; 2], Why> {
        // The block `at` names may have moved on past an earlier wait.
        if self.s.m.end_of(at) != self.cur || N > 3 {
            return Err(PAIR_AWAY);
        }
        let words = self.pair_words.ok_or(PAIR_ROOM)?;
        #[cfg(test)]
        super::PAIR_WAITS.with(|c| c.set(c.get() + 1));
        let group: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        let slots = group.div_ceil(HALF);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let f = self.relabelled_flat();
        let (k5, one, zero) = (self.s.m.i32(5), self.s.m.i32(1), self.s.m.i32(0));
        let slot = self.s.m.bin(c, Bin::LShr, f, k5);
        let other = self.s.m.bin(c, Bin::Xor, slot, one);
        let mine = self.s.m.element(c, words.count, slot);
        let loaded = self.s.m.load(c, mine);
        // One value for every lane of the host wave, and every lane has
        // loaded it before any lane goes on to the stores below.
        self.s.flags |= super::flags::WAVE_OPS;
        let n = self.s.op(
            c,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[loaded],
        );
        let n1 = self.s.m.bin(c, Bin::Add, n, one);
        let parity = self.s.m.bin(c, Bin::And, n, one);
        let size = self.s.m.i32(slots);
        let base = self.s.m.bin(c, Bin::Mul, parity, size);
        let own_at = self.s.m.bin(c, Bin::Add, base, slot);
        for (j, value) in own.into_iter().enumerate() {
            let ptr = self.s.m.element(c, words.data[j], own_at);
            self.s.m.store(c, ptr, value);
        }
        self.meet_fence(c);
        let arrived = self.s.m.element(c, words.arrive, slot);
        self.s.m.atomic(c, Rmw::Xchg, arrived, n1);
        // A console wave with no upper half waits for nothing.
        let ragged = !group.is_multiple_of(2 * HALF);
        let gone = ragged.then(|| {
            let first = self.s.m.bin(c, Bin::Shl, other, k5);
            let total = self.s.m.i32(group);
            self.s.m.cmp(c, pred::IUGE, first, total)
        });
        let head = self.s.m.new_block();
        let after = self.s.m.new_block();
        self.s.m.terminate(c, Term::Br(head));
        let spins = self.s.m.phi(head, i32t);
        let there = self.s.m.element(head, words.arrive, other);
        let seen = self.s.m.atomic(head, Rmw::Or, there, zero);
        self.meet_fence(head);
        let got = self.s.m.cmp(head, pred::IUGE, seen, n1);
        let next = self.s.m.bin(head, Bin::Add, spins, one);
        let bound = self.s.m.i32(PAIR_SPINS);
        let spent = self.s.m.cmp(head, pred::IUGE, next, bound);
        let mut stop = self.s.m.bin(head, Bin::Or, got, spent);
        if let Some(gone) = gone {
            stop = self.s.m.bin(head, Bin::Or, stop, gone);
        }
        self.s.m.terminate(head, Term::CondBr(stop, after, head));
        self.s.m.set_phi(spins, vec![(zero, c), (next, head)]);
        self.meet_fence(after);
        let k_not_one = self.s.m.i32(!1);
        let low = self.s.m.bin(after, Bin::And, slot, k_not_one);
        let high = self.s.m.bin(after, Bin::Or, slot, one);
        let present = ragged.then(|| {
            let first = self.s.m.bin(after, Bin::Shl, high, k5);
            let total = self.s.m.i32(group);
            self.s.m.cmp(after, pred::IULT, first, total)
        });
        let high = present.map_or(high, |p| self.s.m.select(after, p, high, low));
        let low_at = self.s.m.bin(after, Bin::Add, base, low);
        let high_at = self.s.m.bin(after, Bin::Add, base, high);
        let mut lo = own;
        let mut hi = own;
        for j in 0..N {
            let p = self.s.m.element(after, words.data[j], low_at);
            lo[j] = self.s.m.load(after, p);
            let p = self.s.m.element(after, words.data[j], high_at);
            let v = self.s.m.load(after, p);
            hi[j] = match present {
                Some(present) => self.s.m.select(after, present, v, missing[j]),
                None => v,
            };
        }
        let done = self.s.m.element(after, words.count, slot);
        self.s.m.store(after, done, n1);
        // What the lowering adds to `c` from here on goes after the wait,
        // whoever holds the block.
        self.s.m.forward(c, after);
        self.cur = after;
        if self.level == c {
            self.level = after;
        }
        Ok([lo, hi])
    }
}
