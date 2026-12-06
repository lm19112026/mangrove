//! Records mode (`MANGROVE_RECORDS=1`, off by default; [`records_on`]): views
//! read by the title's own view records, in place, instead of by the host
//! slots a heap sync makes. A port by concept of lobomfz's xmem fork
//! 37bb30f96 (`emit/lower.rs` `view_handle` and its helpers, with the
//! per-dword clamp of 245c4a7ba); the contract is `emit::records_abi` and the
//! records ABI note.
//!
//! Where a translation takes a descriptor from a table or the resource heap,
//! it has its locator: the byte offset of the descriptor's 32-byte title slot
//! in the bound title view heap (a table's user dword, or 0 for the heap,
//! plus the load's offset). The host's view `base + RECORDS_VIEW`
//! ([`USER_RECORDS`]) is that heap's memory in place, so the shader reads the
//! record `[RECORD_TAG, first, second, hint]` the title's view call (or a copy
//! of its bytes) left there:
//! - a texture or a typed buffer view is the canonical view the host made for
//!   the record's key `(first, second)`: one of its two places in the places
//!   table names its heap slot (and, for 16-bit halves, its unsigned twin's);
//! - a raw, structured or constant buffer is title memory: the record (named
//!   whole) or its row (a table entry's, a placed view's shape's) gives the
//!   address and length, and every access goes through the title-memory page
//!   table ([`Lower::memory`]), each of its dwords reading 0 past the view's
//!   end, as the console checks each dword.
//!
//! Anything the record does not name (another tag: zeros or the title's own
//! bytes; a stale generation; a key without a place) reads as a null view.
//! Samplers, root views and title memory by address are as without records.
//!
//! Records v2 (`MANGROVE_RECORDS=2`, [`v2`]; `emit::records_abi`): a view at a
//! fixed place of a table is read at the heap index the host passes for it in
//! a user-data dword of its own ([`Lower::user_view_handle`]), as a host slot
//! is read without records: nothing is loaded for it, and a buffer is read
//! through its view. A texture or typed buffer view picked by data is found
//! in one load, from the title heap's cells ([`Lower::cell_slot`]).

use super::super::{
    HEAP_VIEWS, NULL_BUFFER_VIEW, RECORD_CELL_INDEX, RECORD_PLACE_MIX, RECORD_PLACE_SHIFT,
    RECORD_ROW_STRIDE_SHIFT, RECORD_SLOTS, RECORD_TAG, RECORDS_CANON, RECORDS_CELLS,
    RECORDS_ENTRIES, RECORDS_PLACES, RECORDS_ROWS, RECORDS_VIEW, USER_RECORD_VIEW, USER_RECORDS,
    records_on, records_v2,
};
use super::*;

/// What a translation in records mode keeps of the records it read.
#[derive(Default)]
pub(super) struct Records {
    /// [`USER_RECORDS`], read in the entry block.
    base: Option<V>,
    /// The reserved views (records, rows, places, cells), made in the entry
    /// block.
    reserved: [Option<V>; 4],
    /// The next user-data dword records mode asks for (past the program's
    /// own).
    next: Option<u32>,
    /// Records v2: the heap indices of views at fixed places of tables
    /// (root parameter, dword offset in its table), each a user-data dword
    /// read in the entry block.
    user_views: HashMap<(usize, u32), V>,
    /// Locators of descriptors at fixed places, made in the entry block.
    fixed: HashMap<(EntryAddress, u8), V>,
    /// Locators of descriptors chosen by control flow, made at the join.
    joins: HashMap<String, V>,
    /// A record's words by block and locator.
    words: HashMap<(usize, V), [V; 4]>,
    /// A buffer's range by block and locator.
    ranges: HashMap<(usize, V), Range>,
    /// A view's canonical slot and twin by block and locator.
    slots: HashMap<(usize, V), [V; 2]>,
    /// Handles of title memory read through a record: the offset the
    /// access starts at and the bytes from there to the view's end.
    clamps: HashMap<V, (V, V)>,
    /// The handle being made is a typed buffer view's that the host makes
    /// raw (`MANGROVE_TYPED_AS_RAW`, `Lower::typed_raw_handle`): a canonical
    /// view like any typed one, annotated as a raw buffer.
    pub(super) typed_raw: bool,
}

/// A buffer view a record names: its title address, length in bytes (0:
/// null) and byte stride.
#[derive(Clone, Copy)]
pub(super) struct Range {
    lo: V,
    hi: V,
    len: V,
    stride: V,
}

/// Whether translations read views by their records: [`records_on`] (in a
/// test, its thread's own choice first, [`with_records`]).
pub(crate) fn active() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RECORDS.get() {
        return on;
    }
    records_on()
}

#[cfg(test)]
thread_local! {
    static TEST_RECORDS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_V2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether translations are records v2's ([`records_v2`]; in a test, its
/// thread's own choice first, [`with_records_v2`]): only with [`active`].
pub(crate) fn v2() -> bool {
    #[cfg(test)]
    if let Some(v2) = TEST_V2.get() {
        return v2 && active();
    }
    active() && records_v2()
}

/// Views at fixed places of tables one program reads through user-data
/// dwords of their own (records v2): a program with more is refused. Of the
/// title's 26,180 programs 1,137 have more than 48 (peds with eight decals).
// shortcut: a D3D12 root signature holds 64 dwords, and a stage's user data
// is root constants; the host's own D3D12 does not hold us to that. A host
// that does needs the indices in a buffer instead.
const USER_VIEWS_MAX: usize = 1024;

/// Runs `f` with records mode on and [`v2`] answering `v2` on this thread.
#[cfg(test)]
pub(crate) fn with_records_v2<R>(v2: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_V2.set(self.0);
        }
    }
    let _restore = Restore(TEST_V2.replace(Some(v2)));
    with_records(true, f)
}

/// Runs `f` with [`active`] answering `on` on this thread.
#[cfg(test)]
pub(crate) fn with_records<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_RECORDS.set(self.0);
        }
    }
    let _restore = Restore(TEST_RECORDS.replace(Some(on)));
    f()
}

impl Lower<'_> {
    /// In records mode, for a view (not a sampler) whose descriptor lies at
    /// byte `addr` of a table or the heap: its locator, the byte offset of
    /// its title slot (made in `block`). None otherwise: the caller makes the
    /// heap index.
    pub(super) fn locator(&mut self, block: usize, addr: V, sampler: bool) -> Option<V> {
        if sampler || !active() {
            return None;
        }
        let whole = self.s.m.i32(!31);
        Some(self.s.m.bin(block, Bin::And, addr, whole))
    }

    /// The handle of descriptor `src` at `index` (a heap index; in records
    /// mode a view's locator).
    pub(super) fn view_handle(
        &mut self,
        src: &Source,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        if sampler || !active() {
            return Ok(self
                .s
                .heap_handle(self.cur, index, sampler, nonuniform, props));
        }
        // A typed buffer view the host makes raw (`MANGROVE_TYPED_AS_RAW`):
        // the canonical view of its record like any typed view, read as the
        // raw buffer it is, its format in the view-stride word at the
        // canonical slot (`lower::typed_raw`). No twin: the shader takes
        // the halves from the same bytes.
        let typed_raw = props.0 & 0xFF == 11 && self.rec.typed_raw;
        // Records v2: a raw or structured buffer view picked from the heap
        // itself is read at its canonical slot.
        let picked = (11..=12).contains(&(props.0 & 0xFF)) && self.heap_picked(src);
        match props.0 & 0xFF {
            11 | 12 if !typed_raw && !picked => {
                Err("records: a raw or structured buffer read through a handle")
            }
            13 => Err("records: a constant buffer read as one"),
            kind => {
                let typed = kind == 10 || typed_raw || picked;
                let [slot, twin] = self.record_slot(index);
                let c = self.cur;
                let half = kind == 10 && props.1 == TYPED_U32_PROPS;
                let index = if half { twin } else { slot };
                let zero = self.s.m.i32(0);
                let found = self.s.m.cmp(c, pred::NE, index, zero);
                // The host's null slots, as for a slot it never made.
                let null = if typed {
                    NULL_BUFFER_VIEW - u32::from(props.0 & 0x1000 != 0)
                } else {
                    HEAP_VIEWS - 1
                };
                let null = self.s.m.i32(null);
                let mut index = self.s.m.select(c, found, index, null);
                if typed && self.is_heap_direct(src) {
                    // A slot the program picks by data may be a texture's.
                    let stride = self.view_word(index);
                    let none = self.s.m.cmp(c, pred::EQ, stride, zero);
                    index = self.s.m.select(c, none, null, index);
                }
                let h = self.records_heap_handle(c, index, nonuniform, props);
                if typed_raw || picked && kind == 11 && super::super::typed_as_raw() {
                    // A typed view the host makes raw: its word is read by
                    // this index (`raw_view_word`).
                    super::super::features::note(super::super::Features::TYPED_RAW);
                    self.s.view_index.insert(h, index);
                }
                // A texture shader view's read mark (`emit` "Read marks") is
                // its canonical slot's number, 0 for none: the host makes
                // the views it left null once a program reads them through
                // the heap itself (`Lower::handle_access`).
                if (1..=9).contains(&kind) && props.0 & 0x1000 == 0 {
                    let first = self.s.m.i32(RECORDS_CANON);
                    let number = self.s.m.bin(c, Bin::Sub, slot, first);
                    let mark = self.s.m.select(c, found, number, zero);
                    self.s.texture_index.insert(h, mark);
                }
                Ok(h)
            }
        }
    }

    /// Records v2: the place of descriptor `src` where it lies at a fixed
    /// place of a table (root parameters alone give its address, and it is
    /// no lane's own): the table's root parameter (its place in the layout)
    /// and the descriptor's dword offset in the table. The host passes the
    /// heap index to read such a view at ([`Lower::user_view_index`]).
    pub(super) fn fixed_table(&self, src: &Source) -> Option<(usize, u32)> {
        let Source::Loaded { load, first } = src else {
            return None;
        };
        self.fixed_table_at(*load, *first)
    }

    /// [`Lower::fixed_table`] of the descriptor at dword `first` of what the
    /// scalar load at `load` reads.
    pub(super) fn fixed_table_at(&self, load: Site, first: u8) -> Option<(usize, u32)> {
        if !v2() {
            return None;
        }
        let (param, offset) = self.entry_address(load)?;
        if self.x.native.layout.get(param)?.root != RootType::Table {
            return None;
        }
        Some((param, (offset.wrapping_add(4 * u32::from(first)) & !31) / 4))
    }

    /// Records v2: whether descriptor `src` is chosen by control flow among
    /// views at fixed places of tables, each of which the host passes a
    /// heap index for: the choice is then one of those indices
    /// (`Lower::uniform_heap_index`), read as without records. (131 buffer
    /// accesses of the title's programs; one such compute program ran 241
    /// times a frame in mt477, by address.)
    pub(super) fn fixed_chosen(&self, src: &Source) -> bool {
        if !v2() || !matches!(src, Source::Phi { .. }) {
            return false;
        }
        let leaves = src.leaves();
        !leaves.is_empty() && leaves.iter().all(|l| self.fixed_table(l).is_some())
    }

    /// Records v2: whether descriptor `src` is picked from the resource heap
    /// itself on every path (no table). Such a buffer view is read at its
    /// canonical slot, which the title heap's cells name
    /// ([`Lower::cell_slot`]), as a texture or typed view is: the host
    /// keeps raw and structured buffer views in canonical slots too (not
    /// constant buffer views, whose records name an address each).
    // shortcut: a constant buffer view picked from the heap itself and read
    // as a raw buffer reads the null view (the slot route reads its bytes).
    pub(super) fn heap_picked(&self, src: &Source) -> bool {
        if !v2() {
            return false;
        }
        let leaves = src.leaves();
        !leaves.is_empty()
            && leaves.iter().all(|l| match l {
                Source::Loaded { load, .. } | Source::Fetched { load, .. } => self
                    .scalar
                    .get(load)
                    .and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| p.root == RootType::ResourceHeap),
                _ => false,
            })
    }

    /// Records v2: the heap index of the canonical slot the title slot at
    /// `locator` names (0: none), for what the slot route reads at a heap
    /// index it computes (`Lower::view_stride`).
    pub(super) fn picked_index(&mut self, locator: V) -> V {
        self.record_slot(locator)[0]
    }

    /// Records v2: the heap index of the view at `place` of a table
    /// ([`Lower::fixed_table`]), a user-data dword of its own
    /// ([`USER_RECORD_VIEW`]) read in the entry block: 0 for no view.
    pub(super) fn user_view_index(&mut self, place: (usize, u32)) -> Result<V, Why> {
        if let Some(&index) = self.rec.user_views.get(&place) {
            return Ok(index);
        }
        if self.rec.user_views.len() >= USER_VIEWS_MAX {
            return Err(
                "records: more views at fixed places of tables than a program's user data holds",
            );
        }
        let index = self.records_user_index();
        let slot = self.x.native.layout[place.0].slot;
        let v = self.user_at(UserData {
            index,
            slot,
            root: RootType::Other(USER_RECORD_VIEW),
            dword: place.1,
        });
        self.rec.user_views.insert(place, v);
        Ok(v)
    }

    /// Records v2: the handle of the view at `place` of a table, made in the
    /// entry block (the current one) at the heap index the host passes for
    /// it: a canonical slot, or a slot made for the draw. The program reads
    /// it as it reads a host slot without records; the host's null slots
    /// stand in where the title's slot holds no view.
    pub(super) fn user_view_handle(
        &mut self,
        place: (usize, u32),
        props: (u32, u32),
    ) -> Result<V, Why> {
        if props.0 & 0xFF == 13 {
            return Err("records: a constant buffer read as one");
        }
        let index = self.user_view_index(place)?;
        self.index_view_handle(index, props)
    }

    /// Records v2: the handle, made in the current block, of a view at heap
    /// index `index` as the host passes one (0: no view, the null slots).
    pub(super) fn index_view_handle(&mut self, index: V, props: (u32, u32)) -> Result<V, Why> {
        let kind = props.0 & 0xFF;
        if kind == 13 {
            return Err("records: a constant buffer read as one");
        }
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let found = self.s.m.cmp(c, pred::NE, index, zero);
        let null = if (10..=12).contains(&kind) {
            NULL_BUFFER_VIEW - u32::from(props.0 & 0x1000 != 0)
        } else {
            HEAP_VIEWS - 1
        };
        let null = self.s.m.i32(null);
        let index = self.s.m.select(c, found, index, null);
        let h = self.records_heap_handle(c, index, false, props);
        // A typed view the host makes raw: its word is read by this index
        // (`raw_view_word`).
        if kind == 11 && super::super::typed_as_raw() {
            super::super::features::note(super::super::Features::TYPED_RAW);
            self.s.view_index.insert(h, index);
        }
        Ok(h)
    }

    /// Whether descriptor `src` is read by its record: in records mode, one
    /// taken from a table or the resource heap on every path.
    pub(super) fn by_record(&self, src: &Source) -> bool {
        // (Records v2: a view at a fixed place of a table is read at a heap
        // index, as without records; so is a buffer view picked from the
        // heap itself, at its canonical slot.)
        if !active()
            || self.fixed_table(src).is_some()
            || self.heap_picked(src)
            || self.fixed_chosen(src)
        {
            return false;
        }
        let leaves = src.leaves();
        !leaves.is_empty()
            && leaves.iter().all(|l| match l {
                Source::Loaded { load, .. } | Source::Fetched { load, .. } => self
                    .scalar
                    .get(load)
                    .and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| matches!(p.root, RootType::Table | RootType::ResourceHeap)),
                _ => false,
            })
    }

    /// A raw access of `bytes` bytes at byte `off` of the buffer descriptor
    /// `src` names, read by its record ([`Lower::by_record`]): the title
    /// memory handle and offset [`Lower::memory`] gives for its address.
    /// An access whose first dword lies past the view reads the null view
    /// and marks no miss; a read's later dwords past the view read 0
    /// ([`Lower::record_clamp`]). A store or atomic is dropped unless all of
    /// it is inside.
    // shortcut: a store that straddles the view's end is dropped whole; the
    // console drops only its dwords past the end.
    pub(super) fn record_raw(
        &mut self,
        src: &Source,
        off: V,
        bytes: u32,
        write: bool,
        active: Option<V>,
    ) -> Result<(V, V), Why> {
        if self.is_heap_direct(src) {
            self.heap[0] = true;
            self.heap[1] |= write;
        }
        let range = self.record_range_of(src)?;
        let c = self.cur;
        let reach = if write { bytes } else { bytes.min(4) }.max(1) - 1;
        let room = self.s.m.bin(c, Bin::Sub, range.len, off);
        let in_view = self.s.m.cmp(c, pred::IULT, off, range.len);
        let reach = self.s.m.i32(reach);
        let fits = self.s.m.cmp(c, pred::IULT, reach, room);
        let inside = self.s.m.bin(c, Bin::And, in_view, fits);
        let (lo, hi) = self.add64(range.lo, range.hi, off, false);
        let mask = self.s.m.i32(0xFFFF);
        let hi = self.s.m.bin(self.cur, Bin::And, hi, mask);
        let (hi, active) = self.root_bounded(Some(inside), hi, active);
        let (h, at) = self.memory(lo, hi, bytes, write, active);
        if !write && bytes > 4 {
            self.rec.clamps.insert(h, (at, room));
        }
        Ok((h, at))
    }

    /// After a raw load `r` of `args` (handle, offset, _, mask, _): where the
    /// handle reads title memory through a record ([`Lower::record_raw`]),
    /// each loaded dword past the view's end reads 0 (fork 245c4a7ba: the
    /// console checks each dword, so those before the end still read).
    pub(super) fn record_clamp(&mut self, block: usize, args: &[V], r: V) {
        let Some(&(start, room)) = self.rec.clamps.get(&args[0]) else {
            return;
        };
        let moved = if args[1] == start {
            self.s.m.i32(0)
        } else {
            self.s.m.bin(block, Bin::Sub, args[1], start)
        };
        let fields = self.s.m.int_value(args[3]).map_or(0xF, |mask| mask as u8);
        let mut inside = [None; 4];
        for (k, field) in inside.iter_mut().enumerate() {
            if fields >> k & 1 == 0 {
                continue;
            }
            let last = self.s.m.i32(4 * k as u32 + 3);
            let end = self.s.m.bin(block, Bin::Add, moved, last);
            *field = Some(self.s.m.cmp(block, pred::IULT, end, room));
        }
        self.s.m.zeroed.insert(r, inside);
    }

    /// The byte stride of the buffer view descriptor `src` names, from its
    /// record (a buffer read by element without a used-resource entry).
    pub(super) fn record_stride(&mut self, src: &Source) -> Result<V, Why> {
        Ok(self.record_range_of(src)?.stride)
    }

    /// In records mode, a buffer read by element through a record is read as
    /// raw bytes at the element times the stride plus `off`
    /// ([`Lower::record_raw`]): the stride of the used-resource entry, or the
    /// record's. Returns the index left to read by (none then).
    pub(super) fn record_elements(
        &mut self,
        src: &Source,
        index: Option<V>,
        used: Option<&UsedResource>,
        typed: bool,
        off: &mut V,
    ) -> Result<Option<V>, Why> {
        let Some(i) = index else {
            return Ok(None);
        };
        if typed || !self.by_record(src) {
            return Ok(Some(i));
        }
        let stride = match used {
            Some(_) => {
                let s = Self::structured_stride(used)?;
                self.s.m.i32(s)
            }
            None => self.record_stride(src)?,
        };
        let c = self.cur;
        let row = self.s.m.bin(c, Bin::Mul, i, stride);
        *off = self.s.m.bin(c, Bin::Add, row, *off);
        Ok(None)
    }

    /// In records mode, the record count of the raw (bytes) or structured
    /// (elements of `props.1` bytes) buffer descriptor `src` names, from its
    /// record: what the program reads out of the descriptor's dword 2.
    /// None for other views and descriptors (a typed buffer's view is
    /// canonical and answers itself).
    pub(super) fn record_count(
        &mut self,
        src: &Source,
        props: (u32, u32),
    ) -> Result<Option<V>, Why> {
        let kind = props.0 & 0xFF;
        if !matches!(kind, 11 | 12) || !self.by_record(src) {
            return Ok(None);
        }
        let len = self.record_range_of(src)?.len;
        if kind == 11 {
            return Ok(Some(len));
        }
        let stride = self.s.m.i32(props.1.max(1));
        Ok(Some(self.s.m.bin(self.cur, Bin::UDiv, len, stride)))
    }

    /// Writes a buffer descriptor's record count `n` into the dword of the
    /// scalar load `inst` (of `count` dwords from dword `first` of the
    /// descriptor on) that holds dword 2; the others are no number known.
    pub(super) fn record_count_words(
        &mut self,
        inst: &Inst,
        code: u8,
        count: u32,
        first: u8,
        n: V,
    ) {
        for k in 0..count {
            if k.wrapping_sub(u32::from(first)) == 2 {
                self.write(inst, Reg::S(code + k as u8), n, None);
            } else if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                self.vals.insert(
                    v,
                    Val::Missing("a descriptor's address or format read as data"),
                );
            }
        }
    }

    /// In records mode, the dwords of a descriptor that the scalar load
    /// `inst` at `site` (of `count` dwords) reads only as numbers
    /// (`Lower::view_addresses`). An image descriptor loaded whole: dwords
    /// 0-3 from the host's view addresses (`t1` in `MEMORY_SPACE`, the
    /// layout of `emit` "View addresses") at the canonical slot its record's
    /// key names, which the host fills for canonical slots as for title
    /// slots (an unknown key reads the null header). A buffer descriptor: its
    /// title address from its record (dword 0, and dword 1's bits 0-15).
    // shortcut: a buffer's record count (dword 2) comes from no record: the
    // row's length is in bytes and a raw view's count is too, a structured
    // view's in elements, which the row does not tell apart. A program that
    // reads it is refused in records mode.
    pub(super) fn record_view_addresses(
        &mut self,
        inst: &Inst,
        site: Site,
        code: u8,
        count: u32,
    ) -> Result<(), Why> {
        let a = *self
            .scalar
            .get(&site)
            .ok_or("a descriptor read only as data")?;
        let image = count == 8 && a.offset.is_multiple_of(32);
        // Records v2: a descriptor at a fixed place of a table has its
        // dwords from the view addresses at the heap index the host passes
        // for it, as without records at its slot's (`Lower::view_addresses`:
        // the host fills them for canonical slots and for slots made for a
        // draw as for title slots).
        if self.fixed_table_at(site, 0).is_some() {
            let known = if image { 4 } else { 2 };
            let aligned = self.record_word_aligned(a);
            let views = self.s.view_addresses_handle();
            let total = self.s.m.i32(12);
            let slots = self.raw_dword(views, total);
            for k in 0..count {
                let word = (a.offset / 4 + k) % 8;
                let val = if word < known || (word == 2 && aligned) {
                    let place = self
                        .fixed_table_at(site, k as u8)
                        .ok_or("a descriptor read only as data")?;
                    let index = self.user_view_index(place)?;
                    let c = self.cur;
                    // (Index 0, no view, reads title slot 0's entry: the
                    // null header's instead.)
                    let zero = self.s.m.i32(0);
                    let found = self.s.m.cmp(c, pred::NE, index, zero);
                    let inside = self.s.m.cmp(c, pred::IULT, index, slots);
                    let valid = self.s.m.bin(c, Bin::And, found, inside);
                    let four = self.s.m.i32(4);
                    let at = self.s.m.bin(c, Bin::Shl, index, four);
                    let w = self.s.m.i32(16 + 4 * word);
                    let at = self.s.m.bin(c, Bin::Add, at, w);
                    let at = self.s.m.select(c, valid, at, zero);
                    Val::I32(self.raw_dword(views, at))
                } else {
                    Val::Missing("a descriptor read only as data")
                };
                if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                    self.vals.insert(v, val);
                }
            }
            return Ok(());
        }
        for k in 0..count {
            let word = (a.offset / 4 + k) % 8;
            let val = if image && word < 4 {
                let at = self.heap_index(site, k as u8, false)?;
                let [slot, _] = self.record_slot(at);
                let views = self.s.view_addresses_handle();
                let c = self.cur;
                let total = self.s.m.i32(12);
                let slots = self.raw_dword(views, total);
                let zero = self.s.m.i32(0);
                let found = self.s.m.cmp(c, pred::NE, slot, zero);
                let inside = self.s.m.cmp(c, pred::IULT, slot, slots);
                let valid = self.s.m.bin(c, Bin::And, found, inside);
                let four = self.s.m.i32(4);
                let at = self.s.m.bin(c, Bin::Shl, slot, four);
                let w = self.s.m.i32(16 + 4 * word);
                let at = self.s.m.bin(c, Bin::Add, at, w);
                let at = self.s.m.select(c, valid, at, zero);
                Val::I32(self.raw_dword(views, at))
            } else if !image && word < 2 {
                let at = self.heap_index(site, k as u8, false)?;
                let range = self.record_range(at);
                let x = match word {
                    0 => range.lo,
                    _ => {
                        let low16 = self.s.m.i32(0xFFFF);
                        self.s.m.bin(self.cur, Bin::And, range.hi, low16)
                    }
                };
                Val::I32(x)
            } else {
                Val::Missing("records: a buffer descriptor's record count read as a number")
            };
            if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                self.vals.insert(v, val);
            }
        }
        Ok(())
    }

    /// The locator of descriptor `src` (read by record), where its heap
    /// index would be made.
    fn record_locator(&mut self, src: &Source) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } if let Some(address) = self.entry_address(*load) => {
                let key = (address, *first);
                if let Some(&at) = self.rec.fixed.get(&key) {
                    return Ok(at);
                }
                let at = self.entry_heap_index(address, *first, false);
                self.rec.fixed.insert(key, at);
                Ok(at)
            }
            Source::Loaded { load, first } => self.heap_index(*load, *first, false),
            Source::Phi { block, .. } => {
                let key = format!("{src:?}");
                if let Some(&at) = self.rec.joins.get(&key) {
                    return Ok(at);
                }
                let join = self.block[*block].ok_or("a descriptor chosen by control flow")?;
                let here = std::mem::replace(&mut self.cur, join);
                let at = self.uniform_heap_index(src, false);
                self.cur = here;
                let at = at?;
                self.rec.joins.insert(key, at);
                Ok(at)
            }
            Source::Select { scc, args } => {
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Err("SCC without a value"),
                };
                let set = self.heap_index(a, fa, false)?;
                let clear = self.heap_index(b, fb, false)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                self.lane_heap_index(src, false)
            }
            _ => Err("records: a buffer descriptor from neither a table nor the heap"),
        }
    }

    /// [`Lower::record_range`] of descriptor `src`: one at a fixed place is
    /// read once, in the entry block.
    fn record_range_of(&mut self, src: &Source) -> Result<Range, Why> {
        let fixed =
            matches!(src, Source::Loaded { load, .. } if self.entry_address(*load).is_some());
        let at = self.record_locator(src)?;
        if !fixed {
            return Ok(self.record_range(at));
        }
        let here = std::mem::replace(&mut self.cur, self.s.entry);
        let range = self.record_range(at);
        self.cur = here;
        Ok(range)
    }

    /// The next user-data dword of records mode's own: past every user SGPR
    /// and the dispatch's thread count (`thread_limits`), one after another.
    fn records_user_index(&mut self) -> u32 {
        let index = match self.rec.next {
            Some(next) => next,
            None => {
                let ends = self
                    .x
                    .native
                    .layout
                    .iter()
                    .map(|e| u32::from(e.user_data) + e.sgprs);
                let cs = match self.x.native.io {
                    StageIo::Cs(cs) => u32::from(cs.user_sgprs()),
                    _ => 0,
                };
                ends.chain([cs]).max().unwrap_or(0) + 1
            }
        };
        self.rec.next = Some(index + 1);
        index
    }

    /// The user-data dword [`USER_RECORDS`]: the first reserved slot, one
    /// of records mode's own dwords ([`Lower::records_user_index`]).
    fn records_base(&mut self) -> V {
        if let Some(base) = self.rec.base {
            return base;
        }
        let index = self.records_user_index();
        let base = self.user_at(UserData {
            index,
            slot: 0,
            root: RootType::Other(USER_RECORDS),
            dword: 0,
        });
        self.rec.base = Some(base);
        base
    }

    /// The raw view at `base + n` (records, rows, places), made in the entry
    /// block.
    fn reserved(&mut self, n: u32) -> V {
        if let Some(h) = self.rec.reserved[n as usize] {
            return h;
        }
        let base = self.records_base();
        let entry = self.s.entry;
        let k = self.s.m.i32(n);
        let at = self.s.m.bin(entry, Bin::Add, base, k);
        let h = self.records_heap_handle(entry, at, false, (11, 0));
        self.rec.reserved[n as usize] = Some(h);
        h
    }

    /// [`Shader::heap_handle`] for a slot records mode checked itself (a
    /// reserved or canonical slot, below the base, or a null slot): not
    /// clamped below [`HEAP_VIEWS`]. A texture's read mark is set by the
    /// caller ([`Lower::view_handle`]: its canonical slot's number). Writes
    /// through typed buffer views are marked by the slot's view-mark entry,
    /// as through a title slot.
    fn records_heap_handle(
        &mut self,
        block: usize,
        index: V,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.s.flags |= flags::RESOURCE_HEAP;
        self.s.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.s.m.bool(false), self.s.m.bool(nonuniform));
        let h = self.s.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.s.t.handle,
            218,
            &[index, s, n],
        );
        let h = self.s.annotate(block, h, props.0, props.1);
        let kind = props.0 & 0xFF;
        if kind == 10 || props.0 & 0x1000 != 0 && (11..=12).contains(&kind) {
            self.s.view_index.insert(h, index);
        }
        h
    }

    /// Four dwords at byte `at` of raw view `h`, one load (places and rows
    /// are written whole, 16 bytes at once).
    fn records_row(&mut self, h: V, at: V) -> [V; 4] {
        let c = self.cur;
        let (u, mask, align) = (
            self.s.m.undef(self.s.t.i32),
            self.s.m.i8(15),
            self.s.m.i32(16),
        );
        let r = self.raw_op(c, &[h, at, u, mask, align]);
        [0, 1, 2, 3].map(|k| {
            let x = self.s.m.extract(c, r, k);
            self.as_int(x)
        })
    }

    /// The record at `locator`: tag, first, second, hint.
    fn record_words(&mut self, locator: V) -> [V; 4] {
        let key = (self.cur, locator);
        if let Some(&words) = self.rec.words.get(&key) {
            return words;
        }
        let h = self.reserved(RECORDS_VIEW);
        let words = self.records_row(h, locator);
        self.rec.words.insert(key, words);
        words
    }

    /// The canonical slot of the view the record at `locator` names, and its
    /// twin's: from the first of its two places that holds its words (a key
    /// moved holds the same in both). 0 for a slot that is not there: another
    /// tag, no place, or none below the base.
    fn record_slot(&mut self, locator: V) -> [V; 2] {
        let key = (self.cur, locator);
        if let Some(&slots) = self.rec.slots.get(&key) {
            return slots;
        }
        if v2() {
            let slots = self.cell_slot(locator);
            self.rec.slots.insert(key, slots);
            return slots;
        }
        let [tag, first, second, _] = self.record_words(locator);
        let places = self.reserved(RECORDS_PLACES);
        let base = self.records_base();
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let [ma, mb, mc, md, me, mf] = RECORD_PLACE_MIX.map(|v| k(self, v));
        let (k15, k16, k4, shift, zero) = (
            k(self, 15),
            k(self, 16),
            k(self, 4),
            k(self, RECORD_PLACE_SHIFT),
            k(self, 0),
        );
        // `record_places`, as the host computes it.
        let x = self.s.m.bin(c, Bin::Mul, first, ma);
        let t = self.s.m.bin(c, Bin::Mul, second, mb);
        let x = self.s.m.bin(c, Bin::Xor, x, t);
        let t = self.s.m.bin(c, Bin::LShr, x, k15);
        let x = self.s.m.bin(c, Bin::Xor, x, t);
        let x = self.s.m.bin(c, Bin::Mul, x, mc);
        let t = self.s.m.bin(c, Bin::LShr, first, k16);
        let y = self.s.m.bin(c, Bin::Xor, first, t);
        let y = self.s.m.bin(c, Bin::Mul, y, md);
        let t = self.s.m.bin(c, Bin::Mul, second, me);
        let y = self.s.m.bin(c, Bin::Add, y, t);
        let t = self.s.m.bin(c, Bin::LShr, y, k15);
        let y = self.s.m.bin(c, Bin::Xor, y, t);
        let y = self.s.m.bin(c, Bin::Mul, y, mf);
        let (mut slot, mut twin) = (zero, zero);
        for hash in [x, y] {
            let place = self.s.m.bin(c, Bin::LShr, hash, shift);
            let at = self.s.m.bin(c, Bin::Shl, place, k4);
            let [held_first, held_second, held, held_twin] = self.records_row(places, at);
            let a = self.s.m.cmp(c, pred::EQ, held_first, first);
            let b = self.s.m.cmp(c, pred::EQ, held_second, second);
            let same = self.s.m.bin(c, Bin::And, a, b);
            let s = self.s.m.select(c, same, held, zero);
            let t = self.s.m.select(c, same, held_twin, zero);
            slot = self.s.m.bin(c, Bin::Or, slot, s);
            twin = self.s.m.bin(c, Bin::Or, twin, t);
        }
        let tag_k = k(self, RECORD_TAG);
        let valid = self.s.m.cmp(c, pred::EQ, tag, tag_k);
        let slots = [slot, twin].map(|s| {
            let below = self.s.m.cmp(c, pred::IULT, s, base);
            let ok = self.s.m.bin(c, Bin::And, valid, below);
            self.s.m.select(c, ok, s, zero)
        });
        self.rec.slots.insert(key, slots);
        slots
    }

    /// Records v2: the canonical slot and its twin's that the title slot at
    /// `locator` names, from the title heap's cells (`emit::records_abi`):
    /// one dword, which the host's rounds write. 0 for a slot that names
    /// none (its cell is 0; past the heap the view reads 0).
    fn cell_slot(&mut self, locator: V) -> [V; 2] {
        let cells = self.reserved(RECORDS_CELLS);
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // Byte `locator / 32 * 4` (a locator is a multiple of 32).
        let three = k(self, 3);
        let at = self.s.m.bin(c, Bin::LShr, locator, three);
        let cell = self.raw_dword(cells, at);
        let bits = k(self, RECORD_CELL_INDEX);
        let slot = self.s.m.bin(c, Bin::And, cell, bits);
        // The twin: `RECORD_SLOTS` further on where the cell's top bit says
        // the slot has one (the bit moved down to that distance).
        let down = k(self, 31 - RECORD_SLOTS.trailing_zeros());
        let step = self.s.m.bin(c, Bin::LShr, cell, down);
        let one = k(self, RECORD_SLOTS);
        let step = self.s.m.bin(c, Bin::And, step, one);
        let twin = self.s.m.bin(c, Bin::Add, slot, step);
        [slot, twin]
    }

    /// The buffer view the record at `locator` names: a table entry's
    /// through its row (null unless the row is at the record's generation),
    /// a constant buffer view's from the record, a placed view's from the
    /// record's address and its shape's row. Length 0 for a record of another
    /// tag, or a row that names no buffer.
    fn record_range(&mut self, locator: V) -> Range {
        let key = (self.cur, locator);
        if let Some(&range) = self.rec.ranges.get(&key) {
            return range;
        }
        let [tag, first, second, _] = self.record_words(locator);
        let rows = self.reserved(RECORDS_ROWS);
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k30, k8, k4, k15, zero, one, two) = (
            k(self, 30),
            k(self, 8),
            k(self, 4),
            k(self, 15),
            k(self, 0),
            k(self, 1),
            k(self, 2),
        );
        let kind = self.s.m.bin(c, Bin::LShr, second, k30);
        let entry = self.s.m.cmp(c, pred::EQ, kind, zero);
        let constant = self.s.m.cmp(c, pred::EQ, kind, one);
        let placed = self.s.m.cmp(c, pred::EQ, kind, two);
        // The row: an entry's own (the last row, all zeros, past the rows),
        // a shape's, or the last row for a constant buffer view.
        let none = k(self, RECORDS_ENTRIES - 1);
        let named = self.s.m.cmp(c, pred::IULT, first, none);
        let named = self.s.m.select(c, named, first, none);
        let shapes = k(self, 0x3F_FFFF);
        let shape = self.s.m.bin(c, Bin::LShr, second, k8);
        let shape = self.s.m.bin(c, Bin::And, shape, shapes);
        let entries = k(self, RECORDS_ENTRIES);
        let shape = self.s.m.bin(c, Bin::Add, shape, entries);
        let row = self.s.m.select(c, entry, named, none);
        let row = self.s.m.select(c, placed, shape, row);
        let at = self.s.m.bin(c, Bin::Shl, row, k4);
        let [w0, w1, row_len, check] = self.records_row(rows, at);
        // The address: an entry's row's, or the record's plus a shape's
        // delta.
        let (low15, low8, low16) = (k(self, 0x7FFF), k(self, 0xFF), k(self, 0xFFFF));
        let base_lo = self.s.m.select(c, entry, zero, first);
        let constant_hi = self.s.m.bin(c, Bin::And, second, low15);
        let placed_hi = self.s.m.bin(c, Bin::And, second, low8);
        let base_hi = self.s.m.select(c, placed, placed_hi, zero);
        let base_hi = self.s.m.select(c, constant, constant_hi, base_hi);
        let d_lo = self.s.m.select(c, constant, zero, w0);
        let d_hi = self.s.m.bin(c, Bin::And, w1, low16);
        let d_hi = self.s.m.select(c, constant, zero, d_hi);
        let lo = self.s.m.bin(c, Bin::Add, base_lo, d_lo);
        let wrapped = self.s.m.cmp(c, pred::IULT, lo, base_lo);
        let carry = self.s.m.cast(c, Cast::ZExt, wrapped, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::Add, base_hi, d_hi);
        let hi = self.s.m.bin(c, Bin::Add, hi, carry);
        // The length: a constant buffer view's size code (bytes below 16
        // KiB, else units of 256), else the row's.
        let code = self.s.m.bin(c, Bin::LShr, second, k15);
        let code = self.s.m.bin(c, Bin::And, code, low15);
        let (small, low14) = (k(self, 0x4000), k(self, 0x3FFF));
        let plain = self.s.m.cmp(c, pred::IULT, code, small);
        let units = self.s.m.bin(c, Bin::And, code, low14);
        let wide = self.s.m.bin(c, Bin::Shl, units, k8);
        let constant_len = self.s.m.select(c, plain, code, wide);
        let len = self.s.m.select(c, constant, constant_len, row_len);
        // Null for another tag, a stale entry, or kind 3.
        let tag_k = k(self, RECORD_TAG);
        let tagged = self.s.m.cmp(c, pred::EQ, tag, tag_k);
        let current = self.s.m.cmp(c, pred::EQ, check, second);
        let t = self.s.m.bool(true);
        let not_entry = self.s.m.bin(c, Bin::Xor, entry, t);
        let current = self.s.m.bin(c, Bin::Or, not_entry, current);
        let three = k(self, 3);
        let known = self.s.m.cmp(c, pred::NE, kind, three);
        let valid = self.s.m.bin(c, Bin::And, tagged, current);
        let valid = self.s.m.bin(c, Bin::And, valid, known);
        let len = self.s.m.select(c, valid, len, zero);
        // The stride: 4 for a constant buffer view (a raw view of it).
        let (shift, bits) = (k(self, RECORD_ROW_STRIDE_SHIFT), k(self, 0x3FFF));
        let stride = self.s.m.bin(c, Bin::LShr, w1, shift);
        let stride = self.s.m.bin(c, Bin::And, stride, bits);
        let stride = self.s.m.select(c, constant, k4, stride);
        let range = Range {
            lo,
            hi,
            len,
            stride,
        };
        self.rec.ranges.insert(key, range);
        range
    }
}
