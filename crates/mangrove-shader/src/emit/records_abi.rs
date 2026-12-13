//! Records mode (`MANGROVE_RECORDS=1`, off by default; after lobomfz's xmem fork
//! 37bb30f96): what translated programs and the host share. Kept the same, byte
//! for byte, in the branches that build records mode (the shader's reads and the
//! host's records core); the reasons are in the records ABI note.
//!
//! A program translated with records mode reads a view from the record the
//! title's heap holds where the program would take a descriptor
//! (`[RECORD_TAG, first, second, hint]`, `crate::descriptor::record` on the
//! host), through slots the host keeps past [`HEAP_VIEWS`] in every
//! shader-visible view heap of its own:
//!
//! | heap index | what |
//! |---|---|
//! | [`RECORDS_CANON`] + s | canonical slot s (1 to [`RECORD_SLOTS`] − 1): one view per distinct record, made once |
//! | [`RECORDS_TWINS`] + s | the unsigned twin of slot s's typed buffer view (16-bit halves), or the same view |
//! | [`RECORDS_BASE`] + [`RECORDS_VIEW`] | raw view over the bound title view heap's own memory, in place |
//! | [`RECORDS_BASE`] + [`RECORDS_ROWS`] | raw view over the rows table |
//! | [`RECORDS_BASE`] + [`RECORDS_PLACES`] | raw view over the places table |
//!
//! | [`RECORDS_BASE`] + [`RECORDS_CELLS`] | raw view over the bound title view heap's cells (records v2) |
//!
//! The host passes [`RECORDS_BASE`] as user-data dword [`USER_RECORDS`].
//!
//! **Records v2** (`MANGROVE_RECORDS=2`, [`records_v2`]; the records v2 note):
//! what a view costs is paid per draw, not per shader invocation.
//! - A view at a fixed place of a table (root parameters alone give its
//!   descriptor's address) is read at the heap index the host passes in a
//!   user-data dword of its own, `RootType::Other(`[`USER_RECORD_VIEW`]`)`
//!   (`UserData::slot`: the table's root parameter; `UserData::dword`: the
//!   descriptor's dword offset in the table): the canonical slot of a
//!   texture or typed buffer view (its twin's where the program moves halves
//!   there, `HostShader::half_views`), a slot the host made for the draw for
//!   a raw, structured or constant buffer view, 0 for no view. The program
//!   reads it as it reads a host slot without records: no record, place or
//!   row is loaded, and a buffer is read through its view, not by address.
//! - A texture or typed buffer view picked by data (from the heap itself,
//!   or at a computed place of a table) is found in one load: dword
//!   `locator / 32` of the cells view, [`RECORD_CELL_INDEX`] the heap index
//!   of the canonical slot the host's last round saw the title slot name (0:
//!   none) and [`RECORD_CELL_TWIN`] whether the slot has a twin
//!   ([`RECORD_SLOTS`] further on). A cell holds what the last round was
//!   told, as a host slot holds what the last heap sync made: a title slot
//!   rewritten since reads the view it named before until the next round.
//!   Buffers picked by data are read as with `MANGROVE_RECORDS=1` (record,
//!   row and title memory by address).

use super::shader::HEAP_VIEWS;

/// `RootType::Other` code of the user-data dword the host fills with the
/// first reserved slot of the bound view heap ([`RECORDS_BASE`]); a program
/// that asks for it reads its views by record.
pub const USER_RECORDS: u32 = 0x107;
/// Records v2: `RootType::Other` code of the user-data dword of one view at
/// a fixed place of a table: the heap index to read it at (0: no view).
/// `UserData::slot` is the table's root parameter, `UserData::dword` the
/// descriptor's dword offset in the table.
pub const USER_RECORD_VIEW: u32 = 0x108;
/// A record's first word.
pub const RECORD_TAG: u32 = u32::from_le_bytes(*b"vVIE");
/// Canonical slots: numbers 1 to `RECORD_SLOTS - 1` (0 is no slot).
pub const RECORD_SLOTS: u32 = 1 << 20;
/// The heap index of canonical slot 0; slot `s` is at `RECORDS_CANON + s`.
pub const RECORDS_CANON: u32 = HEAP_VIEWS;
/// The heap index of slot 0's twin; slot `s`'s twin is at `RECORDS_TWINS + s`.
pub const RECORDS_TWINS: u32 = RECORDS_CANON + RECORD_SLOTS;
/// The first reserved slot ([`USER_RECORDS`]): past every canonical slot.
pub const RECORDS_BASE: u32 = RECORDS_TWINS + RECORD_SLOTS;
/// Reserved slot (from [`RECORDS_BASE`]): the raw view over the title heap.
pub const RECORDS_VIEW: u32 = 0;
/// Reserved slot (from [`RECORDS_BASE`]): the raw view over the rows table.
pub const RECORDS_ROWS: u32 = 1;
/// Reserved slot (from [`RECORDS_BASE`]): the raw view over the places table.
pub const RECORDS_PLACES: u32 = 2;
/// Reserved slot (from [`RECORDS_BASE`]), records v2: the raw view over the
/// bound title view heap's cells, one dword a title slot.
pub const RECORDS_CELLS: u32 = 3;
/// A cell's heap index of the canonical slot its title slot names (0: none).
pub const RECORD_CELL_INDEX: u32 = RECORDS_BASE - 1;
/// A cell's bit for a canonical slot that has a twin.
pub const RECORD_CELL_TWIN: u32 = 1 << 31;
/// Reserved slots in all (the rest null).
pub const RECORDS_RESERVED: u32 = 16;
/// Slots of a view heap of the host's in records mode.
pub const RECORDS_HEAP_VIEWS: u32 = RECORDS_BASE + RECORDS_RESERVED;
/// Rows of table entries (kind 0 records); the last stays all zeros.
pub const RECORDS_ENTRIES: u32 = 1 << 20;
/// Shape numbers a record can carry (kind 2): rows past the entries'. The
/// host may make fewer shape rows; reads past the table give zeros.
pub const RECORDS_SHAPES: u32 = 1 << 22;
/// Rows a record can name.
pub const RECORDS_ROWS_COUNT: u32 = RECORDS_ENTRIES + RECORDS_SHAPES;
/// Bytes per row: `[w0, w1, len, check]`.
pub const RECORD_ROW_BYTES: u32 = 16;
/// Row word `w1`: bits 0-15 the address's bits 32-47, then the stride.
pub const RECORD_ROW_STRIDE_SHIFT: u32 = 16;
/// The largest stride a row holds (14 bits).
pub const RECORD_ROW_STRIDE_MAX: u32 = (1 << 14) - 1;
/// Places in the places table.
pub const RECORD_PLACES: u32 = 1 << 22;
/// Bytes per place: `[first, second, slot, twin]`.
pub const RECORD_PLACE_BYTES: u32 = 16;
/// [`record_places`]: a hash's top 22 bits.
pub const RECORD_PLACE_SHIFT: u32 = 10;
/// [`record_places`]' multipliers.
pub const RECORD_PLACE_MIX: [u32; 6] = [
    0x9E37_79B1,
    0x85EB_CA77,
    0x2C1B_3C6D,
    0x7FEB_352D,
    0x846C_A68B,
    0xC2B2_AE3D,
];

/// The two places (below [`RECORD_PLACES`]) a record's key `(first,
/// second)` may sit in.
pub fn record_places(first: u32, second: u32) -> [u32; 2] {
    let [a, b, c, d, e, f] = RECORD_PLACE_MIX;
    let x = first.wrapping_mul(a) ^ second.wrapping_mul(b);
    let x = (x ^ x >> 15).wrapping_mul(c);
    let y = (first ^ first >> 16)
        .wrapping_mul(d)
        .wrapping_add(second.wrapping_mul(e));
    let y = (y ^ y >> 15).wrapping_mul(f);
    [x >> RECORD_PLACE_SHIFT, y >> RECORD_PLACE_SHIFT]
}

/// Records mode for this process: unset (0), off (1), on (2).
static RECORDS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether programs translated from now on read their views by record
/// (`MANGROVE_RECORDS=1`; off by default), unless [`set_records_on`] chose.
pub fn records_on() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match RECORDS.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("MANGROVE_RECORDS").is_some_and(|v| v != "0");
            let _ = RECORDS.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed);
            RECORDS.load(Relaxed) == 2
        }
    }
}

/// Chooses records mode for this process, whatever `MANGROVE_RECORDS` says
/// (tests).
pub fn set_records_on(on: bool) {
    RECORDS.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Records v2 for this process: unset (0), off (1), on (2).
static RECORDS_V2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether programs translated from now on read their views as records v2
/// does (`MANGROVE_RECORDS=2`, with [`records_on`]), unless
/// [`set_records_v2`] chose: another translation than `MANGROVE_RECORDS=1`'s,
/// with a cache key of its own.
pub fn records_v2() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let asked = match RECORDS_V2.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("MANGROVE_RECORDS").is_some_and(|v| v == "2");
            let _ = RECORDS_V2.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed);
            RECORDS_V2.load(Relaxed) == 2
        }
    };
    asked && records_on()
}

/// Chooses records v2 for this process, whatever `MANGROVE_RECORDS` says
/// (tests); it takes records mode on ([`set_records_on`]).
pub fn set_records_v2(v2: bool) {
    RECORDS_V2.store(if v2 { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_leaves_the_slot_route_alone() {
        assert_eq!(RECORDS_CANON, 1 << 21);
        assert_eq!(RECORDS_BASE, 1 << 22);
        const { assert!(RECORDS_CANON >= HEAP_VIEWS) };
        const { assert!(RECORDS_TWINS + RECORD_SLOTS <= RECORDS_BASE) };
    }

    #[test]
    fn a_cell_holds_any_canonical_index_and_the_reserved_slots_fit() {
        const {
            assert!(
                (RECORDS_CANON + RECORD_SLOTS - 1) & RECORD_CELL_INDEX
                    == RECORDS_CANON + RECORD_SLOTS - 1
            )
        };
        const { assert!(RECORD_CELL_INDEX & RECORD_CELL_TWIN == 0) };
        const { assert!(RECORDS_CELLS < RECORDS_RESERVED) };
        const { assert!(RECORDS_CELLS > RECORDS_PLACES) };
    }

    #[test]
    fn places_are_in_the_table() {
        for (first, second) in [
            (0, 1),
            (7, 1 << 30),
            (u32::MAX, u32::MAX),
            (12345, 2 << 30 | 99),
        ] {
            for p in record_places(first, second) {
                assert!(p < RECORD_PLACES);
            }
        }
    }
}
