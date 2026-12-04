//! Commands for one winemetal encode call, written one after another into a
//! buffer kept from call to call, where `submit::lean`: a draw's or
//! dispatch's commands take no allocation of their own (winemetal's
//! `Chain` boxes each command, and a draw had ten or so, a frame ten
//! thousand draws and dispatches, each allocation going through Wine's
//! heap).

use std::any::Any;

use mangrove_metal::render::{Chain, Command};
use mangrove_metal::{CmdBase, ConstMemoryPointer};

/// Commands in one buffer of 8-byte words, linked when they are encoded.
#[derive(Default)]
pub(crate) struct Cmds {
    words: Vec<u64>,
    /// Where each command starts, in words.
    at: Vec<usize>,
    /// What commands point to.
    kept: Vec<Box<dyn Any>>,
}

/// Saved position in a [`Cmds`] buffer so a draw that bails out early can
/// roll back any state commands it already pushed.
#[derive(Clone, Copy)]
pub(crate) struct Mark {
    words: usize,
    at: usize,
    kept: usize,
}

impl Cmds {
    /// Records the current end of the buffer for a possible [`Cmds::rewind`].
    #[inline]
    pub fn mark(&self) -> Mark {
        Mark {
            words: self.words.len(),
            at: self.at.len(),
            kept: self.kept.len(),
        }
    }

    /// Discards commands pushed since `mark`, keeping the buffer's capacity.
    #[inline]
    pub fn rewind(&mut self, mark: Mark) {
        self.words.truncate(mark.words);
        self.at.truncate(mark.at);
        self.kept.truncate(mark.kept);
    }

    /// Adds `c` after the others.
    pub fn push<C: Command + 'static>(&mut self, c: C) {
        const {
            assert!(align_of::<C>() <= 8 && !std::mem::needs_drop::<C>());
        }
        let at = self.words.len();
        self.words.resize(at + size_of::<C>().div_ceil(8), 0);
        // SAFETY: the words just added are as large as a `C` and 8-byte
        // aligned, which is enough for it; nothing needs dropping.
        unsafe { self.words.as_mut_ptr().add(at).cast::<C>().write(c) };
        self.at.push(at);
    }

    /// Keeps `items` until cleared, for a command to point to.
    pub fn keep<T: 'static>(&mut self, items: Vec<T>) -> ConstMemoryPointer {
        let ptr = items.as_ptr().cast();
        self.kept.push(Box::new(items));
        ConstMemoryPointer { ptr }
    }

    /// Commands in it.
    pub fn len(&self) -> usize {
        self.at.len()
    }

    /// Links the commands in order and returns the first, valid until it is
    /// pushed to or cleared.
    pub fn link(&mut self) -> Option<*const CmdBase> {
        let base = self.words.as_mut_ptr();
        for (i, &at) in self.at.iter().enumerate() {
            let next = self.at.get(i + 1).map_or(std::ptr::null(), |&n| {
                // SAFETY: a command's start, inside the words.
                unsafe { base.add(n) }.cast_const().cast()
            });
            // SAFETY: every command starts with its base (`Command`).
            unsafe { (*base.add(at).cast::<CmdBase>()).next = ConstMemoryPointer { ptr: next } };
        }
        // SAFETY: as above.
        self.at
            .first()
            .map(|&at| unsafe { base.add(at) }.cast_const().cast())
    }

    /// Empties it, keeping its memory.
    pub fn clear(&mut self) {
        self.words.clear();
        self.at.clear();
        self.kept.clear();
    }
}

/// Where a draw or dispatch puts its commands: a chain of its own, or
/// (where lean) a buffer kept for them.
pub(crate) enum Out<'a> {
    Chain(Chain),
    Cmds(&'a mut Cmds),
}

impl Out<'_> {
    pub fn push<C: Command + 'static>(&mut self, c: C) {
        match self {
            Out::Chain(chain) => chain.push(c),
            Out::Cmds(cmds) => cmds.push(c),
        }
    }

    pub fn keep<T: 'static>(&mut self, items: Vec<T>) -> ConstMemoryPointer {
        match self {
            Out::Chain(chain) => chain.keep(items),
            Out::Cmds(cmds) => cmds.keep(items),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mangrove_metal::render::{self as rm, cmd};

    #[test]
    fn commands_in_one_buffer_are_linked_in_order_with_what_they_keep() {
        let mut cmds = Cmds::default();
        for round in 0..2u64 {
            cmds.clear();
            cmds.push(rm::SetPso {
                base: CmdBase::new(cmd::SET_PSO),
                pso: 7 + round,
            });
            let viewports = cmds.keep(vec![rm::Viewport {
                width: 64.0,
                ..Default::default()
            }]);
            cmds.push(rm::SetViewports {
                base: CmdBase::new(cmd::SET_VIEWPORTS),
                viewports,
                viewport_count: 1,
            });
            // Enough to move the buffer while pushing.
            for i in 0..100 {
                cmds.push(rm::SetBuffer {
                    base: CmdBase::new(cmd::SET_VERTEX_BUFFER),
                    buffer: i,
                    offset: i * 16,
                    index: 4,
                });
            }
            assert_eq!(cmds.len(), 102);
            let mut at = cmds.link().expect("commands");
            let mut seen = 0;
            while !at.is_null() {
                // SAFETY: linked commands of the buffer, each starting with
                // its base.
                let base = unsafe { &*at };
                match seen {
                    0 => {
                        assert_eq!(base.kind, cmd::SET_PSO);
                        // SAFETY: a `SetPso`, by its kind.
                        assert_eq!(unsafe { &*at.cast::<rm::SetPso>() }.pso, 7 + round);
                    }
                    1 => {
                        assert_eq!(base.kind, cmd::SET_VIEWPORTS);
                        // SAFETY: a `SetViewports`, by its kind; it points
                        // to what the buffer keeps.
                        let v = unsafe { &*at.cast::<rm::SetViewports>() };
                        // SAFETY: the first of the viewports it points to.
                        let first = unsafe { &*v.viewports.ptr.cast::<rm::Viewport>() };
                        assert_eq!(first.width, 64.0);
                    }
                    n => {
                        assert_eq!(base.kind, cmd::SET_VERTEX_BUFFER);
                        // SAFETY: a `SetBuffer`, by its kind.
                        let b = unsafe { &*at.cast::<rm::SetBuffer>() };
                        assert_eq!((b.buffer, b.offset), (n - 2, (n - 2) * 16));
                    }
                }
                seen += 1;
                at = base.next.ptr.cast();
            }
            assert_eq!(seen, 102);
        }
    }
}
