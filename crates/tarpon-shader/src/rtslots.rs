//! The contract between the host and the translated ray-tracing programs for binding MANY top-level structures
//! at once: which heap entry holds which structure, and where the shader finds the leaf table's words for it.
//! Both sides use the constants and functions here (`tarpon-gpu`, `tarponmsc-unix` and the emitter), so they cannot
//! drift. Plain std; no dependencies.
//!
//! # Why
//! The title builds about 32 top-level structures per frame (each at its own address, rebuilt every frame). A hash of
//! the address into 32 slots (the first scheme) collided: the shader read whichever structure was built last into
//! its slot, and the leaf table was indexed the same way. Now the slot is assigned by the host, by open addressing
//! in a table the shader can read and VERIFY, so a collision can never give a walk another structure's data.
//!
//! # The key
//! A structure is named by `key = (va >> 8) as u32` (the low 32 bits of its address `>> 8`; structures sit at
//! 256-byte aligned addresses). It is what a walk carries as its base register (`rtlower::tlas_key_read`). Key 0 is
//! reserved for "empty" (the host refuses a structure whose key is 0).
//!
//! # Slots
//! [`SLOTS`] = 128. Slot `s` has
//! * its heap entry (an acceleration-structure view) at resource-heap index `emit::TLAS_VIEW - s`;
//! * its instance words at leaf-table words `s * INSTANCE_CAP .. (s + 1) * INSTANCE_CAP`: word `instance` holds
//!   the directory offset `d` of the instance (`word[d + geometry]` = offset `o`, `word[o + primitive]` = leaf
//!   pointer relative to the bottom level's base: the reflection pass's layout, unchanged);
//! * its key at leaf-table word [`KEYS_BASE`]` + s` (0 = free).
//!
//! # Resolving a key (shader and host, the same function)
//! `home = hash(key)`; probe `j = 0, 1, .. PROBES-1`: slot `(home + j) & (SLOTS - 1)`. At each probe read the key
//! word: equal to `key` -> that slot; 0 -> stop, not found; anything else -> next probe. After [`PROBES`] probes: not
//! found. The host inserts with the same order into the first free probe, writes the key word BEFORE it records
//! anything that uses the slot, never removes or moves a key (a slot is reused only by the same key), and refuses
//! (turns ray tracing off, logged) a structure that finds no free probe. Keys are therefore stable for the run: a
//! shader may read them without any ordering against the host's writes (a key becomes visible at the latest with
//! the first build into its slot; a program that runs before sees "not found").
//!
//! # Miss
//! Not found = no hit: the translated query is traced with an extent of 0 (against slot 0's entry, which the host
//! keeps valid), so a walk with an unknown base never sees another structure; the leaf table is not read.
//!
//! # Leaf-table layout (words)
//! `[0, SLOTS * INSTANCE_CAP)` instance words; `[KEYS_BASE, KEYS_BASE + SLOTS)` keys; `[DIR_BASE, ..)` the bottom
//! levels' directories (bump allocated). An instance index at or above [`INSTANCE_CAP`] is refused by the host.
//!
//! # Requirement
//! Whenever `TARPON_RT_QUERY` is on, the leaf table must be bound (even before the first build: all words 0, so
//! every key is "not found") and every heap entry `TLAS_VIEW - s` must hold a valid structure (the host fills
//! unclaimed ones with any built structure) - a query is encoded against slot 0 even for a miss.

/// `TARPON_RT_SLOT_RESOLVE=hash` (diagnostic, off by default): a walk takes the heap entry and instance words of its
/// key's HOME slot without checking the key directory, and the host places each structure in its home slot (a
/// colliding one replaces the earlier). Read once; both the translation and the host follow it.
pub fn resolve_by_hash() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_RT_SLOT_RESOLVE").is_ok_and(|v| v.trim() == "hash"))
}

/// Top-level slots.
pub const SLOTS: u32 = 128;
/// Probes of the open addressing.
pub const PROBES: u32 = 8;
/// Instances a structure may have in the leaf table.
pub const INSTANCE_CAP: u32 = 1 << 15;
/// First word of the key directory.
pub const KEYS_BASE: u32 = SLOTS * INSTANCE_CAP;
/// First word of the bottom levels' directories.
pub const DIR_BASE: u32 = KEYS_BASE + SLOTS;

/// Words the bottom levels' directories may take (the host's arena bound).
pub const DIR_WORDS: u32 = 32 << 20;
/// First word of the read counters (`TARPON_RT_READ_COUNT=1`): [`COUNT_WORDS`] one per hashed directory, then
/// one per top-level slot ([`SLOTS`]). A candidate hit sets the word of its directory and of its slot (an or of
/// 1; the shader loads first and writes only a zero word).
pub const COUNT_BASE: u32 = DIR_BASE + DIR_WORDS;
/// Counter words of the bottom levels.
pub const COUNT_WORDS: u32 = 1 << 16;
/// First counter word of the top-level slots.
pub const COUNT_SLOTS_BASE: u32 = COUNT_BASE + COUNT_WORDS;
/// All words of the arena (the table's size).
pub const ARENA_TOTAL_WORDS: u32 = COUNT_SLOTS_BASE + SLOTS;

/// The counter word (relative to [`COUNT_BASE`]) of the directory at word `d`: a multiplicative hash (a collision
/// only marks another structure read too).
pub const fn count_index(d: u32) -> u32 {
    d.wrapping_mul(0x9E37_79B1) >> 16
}

/// `TARPON_RT_READ_COUNT=1` or `TARPON_RT_EXACT_SKIP=1`: the translated candidate loop counts its hits.
pub fn read_count() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        ["TARPON_RT_READ_COUNT", "TARPON_RT_EXACT_SKIP"]
            .iter()
            .any(|k| std::env::var(k).is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0"))
    })
}

/// The key of a structure at `va`.
pub const fn key_of(va: u64) -> u32 {
    (va >> 8) as u32
}

/// The first probe of a key: `k = key >> 8` (address bits 16..40), `k ^ k >> 5 ^ k >> 10 ^ k >> 15`, 7 bits.
pub const fn hash(key: u32) -> u32 {
    let k = key >> 8;
    (k ^ (k >> 5) ^ (k >> 10) ^ (k >> 15)) & (SLOTS - 1)
}

/// The slot of probe `j` of `key`.
pub const fn probe(key: u32, j: u32) -> u32 {
    (hash(key) + j) & (SLOTS - 1)
}

/// The leaf-table word holding instance `instance` of slot `slot`.
pub const fn instance_word(slot: u32, instance: u32) -> u32 {
    slot * INSTANCE_CAP + instance
}

/// The leaf-table word holding slot `slot`'s key.
pub const fn key_word(slot: u32) -> u32 {
    KEYS_BASE + slot
}

/// The slot a key is bound in, reading `table` (the whole leaf table, or at least its key words at
/// [`KEYS_BASE`]): the reference of what the shader does.
pub fn resolve(table: &[u32], key: u32) -> Option<u32> {
    for j in 0..PROBES {
        let s = probe(key, j);
        let w = table[key_word(s) as usize];
        if w == key {
            return Some(s);
        }
        if w == 0 {
            return None;
        }
    }
    None
}

/// Why a key could not be placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceError {
    /// Key 0 names nothing.
    ZeroKey,
    /// No free probe: ray tracing's multi-structure binding is off for the run.
    Full,
}

/// Places `key` (the host): the slot it already has, else the first free probe, written into `table`.
pub fn insert(table: &mut [u32], key: u32) -> Result<u32, PlaceError> {
    if key == 0 {
        return Err(PlaceError::ZeroKey);
    }
    for j in 0..PROBES {
        let s = probe(key, j);
        let w = table[key_word(s) as usize];
        if w == key {
            return Ok(s);
        }
        if w == 0 {
            table[key_word(s) as usize] = key;
            return Ok(s);
        }
    }
    Err(PlaceError::Full)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Vec<u32> {
        vec![0; (KEYS_BASE + SLOTS) as usize]
    }

    #[test]
    fn layout_is_ordered_and_sized() {
        assert!(SLOTS.is_power_of_two() && PROBES <= SLOTS);
        assert_eq!(KEYS_BASE, SLOTS * INSTANCE_CAP);
        assert_eq!(DIR_BASE, KEYS_BASE + SLOTS);
        assert_eq!(instance_word(SLOTS - 1, INSTANCE_CAP - 1) + 1, KEYS_BASE);
        // 16 MiB of instance words.
        assert_eq!(u64::from(KEYS_BASE) * 4, 16 << 20);
    }

    #[test]
    fn the_run_titles_32_structures_never_collide_into_one_entry() {
        // The addresses of the 32 top levels the title rebuilt every frame in rtall5 (distinct, 256-aligned).
        let vas: Vec<u64> = (0..32u64)
            .map(|k| 0x7000_0000_0000 / 0x1000 * 0x1000 + k * 0x3a_7d00 + 0x4b_4f00)
            .collect();
        let mut t = table();
        let mut slots = std::collections::HashSet::new();
        for &va in &vas {
            let s = insert(&mut t, key_of(va)).expect("placed");
            assert!(slots.insert(s), "two keys in one slot");
            assert_eq!(resolve(&t, key_of(va)), Some(s));
        }
        // Idempotent.
        for &va in &vas {
            assert_eq!(
                insert(&mut t, key_of(va)),
                resolve(&t, key_of(va)).ok_or(PlaceError::Full)
            );
        }
        assert_eq!(resolve(&t, key_of(0x7000_dead_0000)), None);
    }

    #[test]
    fn colliding_homes_probe_on_and_the_shader_order_finds_them() {
        let mut t = table();
        // Keys with one home slot.
        let home = 5;
        let keys: Vec<u32> = (1u32..)
            .filter(|&k| hash(k << 8) == home)
            .take(PROBES as usize)
            .map(|k| k << 8)
            .collect();
        for (n, &k) in keys.iter().enumerate() {
            assert_eq!(insert(&mut t, k), Ok((home + n as u32) & (SLOTS - 1)));
        }
        for (n, &k) in keys.iter().enumerate() {
            assert_eq!(resolve(&t, k), Some((home + n as u32) & (SLOTS - 1)));
        }
        // One more with the same home: no free probe.
        let extra = (1u32..)
            .map(|k| k << 8).find(|&k| hash(k) == home && !keys.contains(&k))
            .unwrap();
        assert_eq!(insert(&mut t, extra), Err(PlaceError::Full));
        assert_eq!(resolve(&t, extra), None, "never another structure's slot");
        assert_eq!(insert(&mut t, 0), Err(PlaceError::ZeroKey));
    }

    #[test]
    fn a_resolve_stops_at_the_first_empty_probe() {
        let mut t = table();
        let k = 0x1234_5600;
        let s = probe(k, 0);
        // An unrelated key sits in the home slot, the next is empty: k is not found even if it were further on.
        t[key_word(s) as usize] = 0x9999_0100;
        t[key_word((s + 2) & (SLOTS - 1)) as usize] = k;
        assert_eq!(resolve(&t, k), None);
        t[key_word((s + 1) & (SLOTS - 1)) as usize] = 0x7777_0100;
        assert_eq!(resolve(&t, k), Some((s + 2) & (SLOTS - 1)));
    }
}
