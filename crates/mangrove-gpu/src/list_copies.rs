//! The host textures a host list's title textures had when the list last
//! asked (`crate::host::HostList::host_copy`): every texture read of every
//! draw asks, two or three times, and asking the resource takes its lock
//! and a reference on the shared host texture, which title threads
//! recording at once fight over. A list asks its own copy instead, which
//! stands while the resource's host texture generation
//! (`crate::resource::host_gen`) is the one it was read at.
//!
//! The list holds each host texture it was given until it is reset, as it
//! holds every texture it moves between states anyway: an answer it hands
//! out stays alive while the list records.

use std::sync::Arc;

use crate::object::This;
use crate::resource::HostTexture;

/// `MANGROVE_LIST_FAST=1` (off by default): lists keep their own answers,
/// and `crate::resource::alias_source` looks at its counts before its
/// lock. Off, the resources are asked every time, as before (the answers
/// are the same either way).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_LIST_FAST");
        if on {
            tracing::info!("title threads record with fewer shared locks (MANGROVE_LIST_FAST=1)");
        }
        on
    })
}

/// A multiplicative hash of words (the keys are resource addresses, or an
/// address and a resource description).
#[derive(Default)]
pub(crate) struct PtrHasher(u64);

impl PtrHasher {
    fn mix(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl std::hash::Hasher for PtrHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            self.mix(u64::from_le_bytes(*w));
        }
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.mix(u64::from_le_bytes(last));
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.mix(u64::from(n));
    }
    fn write_u64(&mut self, n: u64) {
        self.mix(n);
    }
    fn write_usize(&mut self, n: usize) {
        self.mix(n as u64);
    }
}

type Hasher = std::hash::BuildHasherDefault<PtrHasher>;

/// One list's answers.
#[derive(Default)]
pub(crate) struct Copies {
    /// By title resource: the host texture generation read before asking,
    /// and the answer (held in `held`).
    by_title: std::collections::HashMap<usize, (u64, *const HostTexture), Hasher>,
    /// Every host texture handed out since the reset, kept alive.
    held: Vec<Arc<HostTexture>>,
}

/// A host texture the list holds until it is reset: an `Arc` that takes
/// no reference of its own (or, without `MANGROVE_LIST_FAST`, one that does).
pub(crate) enum CopyRef<'a> {
    Held(
        std::mem::ManuallyDrop<Arc<HostTexture>>,
        std::marker::PhantomData<&'a ()>,
    ),
    Own(Arc<HostTexture>),
}

impl std::ops::Deref for CopyRef<'_> {
    type Target = Arc<HostTexture>;

    fn deref(&self) -> &Arc<HostTexture> {
        match self {
            CopyRef::Held(copy, _) => copy,
            CopyRef::Own(copy) => copy,
        }
    }
}

impl Copies {
    /// `resource`'s host texture ([`crate::resource::host_copy`]), the
    /// list's answer if the resource's host texture did not change since.
    ///
    /// # Safety
    ///
    /// The answer must not be used after [`Copies::clear`].
    pub(crate) unsafe fn get<'a>(&mut self, resource: This) -> Option<CopyRef<'a>> {
        if resource.is_null() {
            return None;
        }
        if !on() {
            return crate::resource::host_copy(resource).map(CopyRef::Own);
        }
        let generation = crate::resource::host_gen(resource);
        let at = match self.by_title.get(&(resource as usize)) {
            Some(&(seen, at)) if seen == generation => at,
            _ => {
                let copy = crate::resource::host_copy(resource)?;
                let at = Arc::as_ptr(&copy);
                if !self
                    .held
                    .iter()
                    .rev()
                    .take(8)
                    .any(|h| Arc::ptr_eq(h, &copy))
                {
                    self.held.push(copy);
                }
                self.by_title.insert(resource as usize, (generation, at));
                at
            }
        };
        // SAFETY: `held` keeps one reference until `clear`, which the
        // caller does not outlive; this `Arc` gives none back.
        let copy = std::mem::ManuallyDrop::new(unsafe { Arc::from_raw(at) });
        Some(CopyRef::Held(copy, std::marker::PhantomData))
    }

    /// The list's answer for `resource` if it has one that still stands,
    /// without asking the resource.
    ///
    /// # Safety
    ///
    /// As for [`Copies::get`].
    pub(crate) unsafe fn held<'a>(&self, resource: This) -> Option<CopyRef<'a>> {
        let &(seen, at) = self.by_title.get(&(resource as usize))?;
        if seen != crate::resource::host_gen(resource) {
            return None;
        }
        // SAFETY: as in `get`.
        let copy = std::mem::ManuallyDrop::new(unsafe { Arc::from_raw(at) });
        Some(CopyRef::Held(copy, std::marker::PhantomData))
    }

    /// The list is reset: what it held goes.
    pub(crate) fn clear(&mut self) {
        self.by_title.clear();
        self.held.clear();
    }
}
