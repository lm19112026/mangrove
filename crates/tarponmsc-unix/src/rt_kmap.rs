//! `TARPON_RT_TOP_KEPT_MAP=1`: the table a top-level build's conversion kernel reads (the title address of each kept
//! bottom level and the Metal resource id of the structure built for it, sorted by address) kept ready between
//! calls, so that a top-level call does no work proportional to the number of kept bottom levels.
//!
//! The sorted entries and their words are updated in place by every change of the kept set (binary search, one
//! insert or remove) and a generation counter says when the content changed. The shared Metal buffer made from the
//! words is immutable once made: a call that finds the generation it was made at reuses it, and a changed
//! generation makes a new buffer (an earlier call's command buffer may still read the old one, which it holds
//! until it completes).

use crate::objc::Id;

/// One kept bottom level: title address, Metal resource id, the structure (what `useResources` lists).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub va: u64,
    pub id: u64,
    pub structure: Id,
}

pub(crate) struct KeptMap {
    /// Sorted by address.
    entries: Vec<Entry>,
    /// `[count, 0, (va lo, va hi, id lo, id hi) per entry]`: what `rt_gather::instance_map_words` makes.
    words: Vec<u32>,
    structures: Vec<Id>,
    generation: u64,
    /// The buffer made from `words` at `generation` (the map's own reference), null if none yet.
    buffer: Id,
    buffer_generation: u64,
    pub buffers_made: u64,
    pub buffer_hits: u64,
}

// SAFETY: Metal objects; the unix side's lock serialises every use (as for `State`).
unsafe impl Send for KeptMap {}

impl Default for KeptMap {
    fn default() -> Self {
        KeptMap {
            entries: Vec::new(),
            words: vec![0, 0],
            structures: Vec::new(),
            generation: 1,
            buffer: std::ptr::null_mut(),
            buffer_generation: 0,
            buffers_made: 0,
            buffer_hits: 0,
        }
    }
}

// Test hooks of this thread: a replace of an existing entry does not bump the generation, and a map leaves its
// buffer unreleased when dropped (the negative cases); the buffers made (each retained once more for the test).
#[cfg(test)]
thread_local! {
    pub(crate) static SKIP_BUMP_ON_REPLACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static SKIP_DROP_RELEASE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static MADE: std::cell::RefCell<Vec<Id>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl KeptMap {
    /// Made from the whole kept set (any order).
    pub fn from_entries(mut entries: Vec<Entry>) -> KeptMap {
        entries.sort_unstable_by_key(|e| e.va);
        let mut m = KeptMap::default();
        m.words[0] = entries.len() as u32;
        for e in &entries {
            m.words.extend_from_slice(&word4(e));
            m.structures.push(e.structure);
        }
        m.entries = entries;
        m.generation = 1;
        m
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The kept structures in map order (what a top level lists with `useResources` without the residency set).
    pub fn structures(&self) -> &[Id] {
        &self.structures
    }

    /// `va` is now `to` (None: no longer kept). Bumps the generation when the content changed.
    pub fn set(&mut self, va: u64, to: Option<(u64, Id)>) {
        let at = self.entries.binary_search_by_key(&va, |e| e.va);
        match (at, to) {
            (Ok(i), Some((id, structure))) => {
                let new = Entry { va, id, structure };
                if self.entries[i] == new {
                    return;
                }
                self.entries[i] = new;
                self.words[2 + i * 4..6 + i * 4].copy_from_slice(&word4(&new));
                self.structures[i] = structure;
                #[cfg(test)]
                if SKIP_BUMP_ON_REPLACE.with(|c| c.get()) {
                    return;
                }
                self.generation += 1;
            }
            (Err(i), Some((id, structure))) => {
                let new = Entry { va, id, structure };
                self.entries.insert(i, new);
                self.words.splice(2 + i * 4..2 + i * 4, word4(&new));
                self.words[0] = self.entries.len() as u32;
                self.structures.insert(i, structure);
                self.generation += 1;
            }
            (Ok(i), None) => {
                self.entries.remove(i);
                self.words.drain(2 + i * 4..6 + i * 4);
                self.words[0] = self.entries.len() as u32;
                self.structures.remove(i);
                self.generation += 1;
            }
            (Err(_), None) => {}
        }
    }

    /// The immutable shared buffer of the current words. The map keeps its own reference; a caller that uses the
    /// buffer in a command buffer retains it for that (and releases it when the command buffer completes).
    ///
    /// # Safety
    /// `device` is a live `MTLDevice`.
    pub unsafe fn buffer(&mut self, device: Id) -> Id {
        // SAFETY: Metal calls on live objects.
        unsafe {
            if !self.buffer.is_null() && self.buffer_generation == self.generation {
                self.buffer_hits += 1;
                return self.buffer;
            }
            let fresh = crate::rt::shared_buffer(device, crate::rt::as_bytes(&self.words));
            if fresh.is_null() {
                return fresh;
            }
            if !self.buffer.is_null() {
                send!(self.buffer, c"release"; -> ());
            }
            #[cfg(test)]
            {
                send!(fresh, c"retain"; -> Id);
                MADE.with(|m| m.borrow_mut().push(fresh));
            }
            self.buffer = fresh;
            self.buffer_generation = self.generation;
            self.buffers_made += 1;
            fresh
        }
    }

    /// Test view: the buffer and the generation it was made at.
    #[cfg(test)]
    pub fn buffer_view(&self) -> (Id, u64) {
        (self.buffer, self.buffer_generation)
    }
}

impl Drop for KeptMap {
    fn drop(&mut self) {
        #[cfg(test)]
        if SKIP_DROP_RELEASE.with(|c| c.get()) {
            return;
        }
        if !self.buffer.is_null() {
            // SAFETY: the map's own reference to a buffer it made.
            unsafe { send!(self.buffer, c"release"; -> ()) };
        }
    }
}

fn word4(e: &Entry) -> [u32; 4] {
    [e.va as u32, (e.va >> 32) as u32, e.id as u32, (e.id >> 32) as u32]
}

/// `TARPON_RT_LEAF_KEPT_MAP`: the sorted `(title address, directory offset)` table the instance-word kernel reads
/// (`rt_leafmap::encode_instances`), kept between calls like [`KeptMap`]: updated in place by every change of the
/// leaf book (insert, replace, undo), a generation counter, and one immutable shared buffer per generation.
pub(crate) struct DirMap {
    /// Sorted by address.
    entries: Vec<(u64, u32)>,
    /// Three words per entry: address low, address high, directory offset (what the old path builds per call).
    words: Vec<u32>,
    generation: u64,
    buffer: Id,
    buffer_generation: u64,
    pub buffers_made: u64,
    pub buffer_hits: u64,
}

// SAFETY: Metal objects; the unix side's lock serialises every use.
unsafe impl Send for DirMap {}

impl DirMap {
    pub fn from_entries(mut entries: Vec<(u64, u32)>) -> DirMap {
        entries.sort_unstable();
        let words = entries.iter().flat_map(|&(va, d)| [va as u32, (va >> 32) as u32, d]).collect();
        DirMap {
            entries,
            words,
            generation: 1,
            buffer: std::ptr::null_mut(),
            buffer_generation: 0,
            buffers_made: 0,
            buffer_hits: 0,
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn entries(&self) -> &[(u64, u32)] {
        &self.entries
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// `va` now has directory offset `to` (None: it has none). Bumps the generation when the content changed.
    pub fn set(&mut self, va: u64, to: Option<u32>) {
        let at = self.entries.binary_search_by_key(&va, |e| e.0);
        match (at, to) {
            (Ok(i), Some(d)) => {
                if self.entries[i].1 == d {
                    return;
                }
                self.entries[i].1 = d;
                self.words[i * 3 + 2] = d;
                #[cfg(test)]
                if SKIP_BUMP_ON_REPLACE.with(|c| c.get()) {
                    return;
                }
                self.generation += 1;
            }
            (Err(i), Some(d)) => {
                self.entries.insert(i, (va, d));
                self.words.splice(i * 3..i * 3, [va as u32, (va >> 32) as u32, d]);
                self.generation += 1;
            }
            (Ok(i), None) => {
                self.entries.remove(i);
                self.words.drain(i * 3..i * 3 + 3);
                self.generation += 1;
            }
            (Err(_), None) => {}
        }
    }

    /// The immutable shared buffer of the current words, with one reference more for the caller (who gives it back
    /// with the rest of its holds); the map keeps its own.
    ///
    /// # Safety
    /// `device` is a live `MTLDevice`.
    pub unsafe fn buffer_retained(&mut self, device: Id) -> Id {
        // SAFETY: Metal calls on live objects.
        unsafe {
            if !self.buffer.is_null() && self.buffer_generation == self.generation {
                self.buffer_hits += 1;
            } else {
                let fresh = crate::rt::shared_buffer(device, crate::rt::as_bytes(&self.words));
                if fresh.is_null() {
                    return fresh;
                }
                if !self.buffer.is_null() {
                    send!(self.buffer, c"release"; -> ());
                }
                #[cfg(test)]
                {
                    send!(fresh, c"retain"; -> Id);
                    MADE.with(|m| m.borrow_mut().push(fresh));
                }
                self.buffer = fresh;
                self.buffer_generation = self.generation;
                self.buffers_made += 1;
            }
            send!(self.buffer, c"retain"; -> Id);
            self.buffer
        }
    }
}

impl Drop for DirMap {
    fn drop(&mut self) {
        #[cfg(test)]
        if SKIP_DROP_RELEASE.with(|c| c.get()) {
            return;
        }
        if !self.buffer.is_null() {
            // SAFETY: the map's own reference to a buffer it made.
            unsafe { send!(self.buffer, c"release"; -> ()) };
        }
    }
}
