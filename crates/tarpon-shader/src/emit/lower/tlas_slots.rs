//! Which bound top-level structure a walk's base address names (`crate::rtslots`): the shader's half of the
//! open addressing the host places keys by.

use super::Lower;
use crate::emit::bitcode::{Bin, V, pred};
use crate::rtslots::{KEYS_BASE, PROBES, SLOTS};

impl Lower<'_> {
    /// `(slot, found)` for the key `base` (`va >> 8`, low 32 bits): probes `(hash + j) & (SLOTS - 1)` of the key
    /// directory in the leaf table, each equal to the key (found) until an empty word ends the search; `slot` is
    /// 0 when not found. Branch free: the eight words are loaded and combined (the table is read-only here and
    /// the words stay in cache).
    pub(super) fn tlas_resolve(&mut self, base: V) -> (V, V) {
        let c = self.cur;
        let table_slot = self.s.m.i32(crate::emit::LEAF_TABLE_VIEW);
        let table = self.s.heap_handle(c, table_slot, false, false, (11, 0));
        let c = self.cur;
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        // hash(key): `k = key >> 8; (k ^ k >> 5 ^ k >> 10 ^ k >> 15) & (SLOTS - 1)`.
        let k8 = self.s.m.i32(8);
        let k = self.s.m.bin(c, Bin::LShr, base, k8);
        let mut h = k;
        for sh in [5, 10, 15] {
            let n = self.s.m.i32(sh);
            let x = self.s.m.bin(c, Bin::LShr, k, n);
            h = self.s.m.bin(c, Bin::Xor, h, x);
        }
        let mask = self.s.m.i32(SLOTS - 1);
        let home = self.s.m.bin(c, Bin::And, h, mask);
        // `TARPON_RT_SLOT_RESOLVE=hash` (diagnostic): the home slot, no key check (the host then places a structure
        // at its home slot too): the first scheme's behaviour over 128 slots, to tell a key mismatch from the rest.
        if crate::rtslots::resolve_by_hash() {
            let yes = self.s.m.bool(true);
            return (home, yes);
        }
        let (mut alive, mut found, mut slot) = (one, zero, zero);
        for j in 0..PROBES {
            let c = self.cur;
            let jv = self.s.m.i32(j);
            let sum = self.s.m.bin(c, Bin::Add, home, jv);
            let s = self.s.m.bin(c, Bin::And, sum, mask);
            let keys = self.s.m.i32(KEYS_BASE);
            let word_at = self.s.m.bin(c, Bin::Add, keys, s);
            let w = self.leaf_word(table, word_at);
            let c = self.cur;
            let eq = self.s.m.cmp(c, pred::EQ, w, base);
            let hit = self.s.m.select(c, eq, alive, zero);
            let is_hit = self.s.m.cmp(c, pred::NE, hit, zero);
            slot = self.s.m.select(c, is_hit, s, slot);
            found = self.s.m.bin(c, Bin::Or, found, hit);
            // An empty word ends the search; so does a hit.
            let nonzero = self.s.m.cmp(c, pred::NE, w, zero);
            alive = self.s.m.select(c, nonzero, alive, zero);
            alive = self.s.m.select(c, is_hit, zero, alive);
        }
        let c = self.cur;
        let found = self.s.m.cmp(c, pred::NE, found, zero);
        (slot, found)
    }
}
