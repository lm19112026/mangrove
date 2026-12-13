//! Root views of programs that use title memory: a root SRV or UAV is
//! title memory at its address (`emit`, "Title memory"), and with
//! `MANGROVE_BVH_BOUNDS` ([`super::super::root_bounds`]) accesses far from
//! that address and acceleration structure sizes that cannot be are read
//! as 0.

use super::*;

impl Lower<'_> {
    /// In a program that uses title memory, the address of the root SRV or
    /// UAV a descriptor `src` is built around: `(lo, hi)`, `hi` cut to bits
    /// 32-47. None for other descriptors and programs.
    pub(super) fn root_address(&mut self, src: &Source) -> Option<(V, V)> {
        let Source::Built { address, .. } = src else {
            return None;
        };
        let rp = self.x.native.layout.get(address.param)?;
        let cbv = self
            .used_kind(src)
            .is_some_and(|u| u.kind == ResourceType::Cbv);
        if !self.root_memory || rp.root != RootType::Descriptor || cbv {
            return None;
        }
        let lo = self.user_dword(address.param, 0);
        let hi = self.user_dword(address.param, 1);
        let mask = self.s.m.i32(0xFFFF);
        Some((lo, self.s.m.bin(self.s.entry, Bin::And, hi, mask)))
    }

    /// A raw view `src` at byte offset `off` (`props` as [`Self::handle`]
    /// takes them): its handle and the offset in it. A root view of a
    /// program that uses title memory is title memory at the root address
    /// plus the offset ([`Self::memory`]: `bytes` accessed, `write`, the
    /// `active` lanes), so the access is bounds-checked (host root views
    /// have no bounds) and sees the copies the program's other accesses see.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn raw_view(
        &mut self,
        site: Site,
        src: &Source,
        off: V,
        bytes: u32,
        props: (u32, u32),
        write: bool,
        active: Option<V>,
    ) -> Result<(V, V), Why> {
        if self.by_record(src) {
            return self.record_raw(src, off, bytes, write, active);
        }
        let Some((lo, hi)) = self.root_address(src) else {
            let read_end = (!write && bytes >= 4)
                .then(|| self.s.m.int_value(off))
                .flatten()
                .and_then(|off| u32::try_from(off).ok())
                .filter(|off| off.is_multiple_of(4))
                .and_then(|off| off.checked_add(bytes));
            let h = self.handle_access(site, src, false, props, read_end)?;
            let off = match self.root_view_offset(src) {
                Some(at) => self.s.m.bin(self.cur, Bin::Add, off, at),
                None => off,
            };
            return Ok((h, off));
        };
        let near = self.root_near(off);
        // The hardware adds the 32-bit offset to the 48-bit base.
        let (lo, hi) = self.add64(lo, hi, off, false);
        let mask = self.s.m.i32(0xFFFF);
        let hi = self.s.m.bin(self.cur, Bin::And, hi, mask);
        let (hi, active) = self.root_bounded(near, hi, active);
        Ok(self.memory(lo, hi, bytes, write, active))
    }

    /// With [`super::super::root_bounds`]: whether byte offset `off` from a root
    /// view's address is near it (from 16 MiB before to 64 MiB after).
    pub(super) fn root_near(&mut self, off: V) -> Option<V> {
        // Title memory through a root view: `MANGROVE_BVH_BOUNDS` bounds it.
        super::super::features::note(super::super::Features::ROOT_VIEW);
        if !super::super::root_bounds() {
            return None;
        }
        let c = self.cur;
        let (below, all) = (self.s.m.i32(16 << 20), self.s.m.i32(80 << 20));
        let at = self.s.m.bin(c, Bin::Add, off, below);
        Some(self.s.m.cmp(c, pred::IULT, at, all))
    }

    /// An access through a root view, bounded by [`Self::root_near`]'s
    /// `near`: lanes whose offset is far take an address past every region
    /// a page table names (bits 32-47 above 255), which [`Self::memory`]
    /// finds in the null view (reads 0, stores dropped), and leave the
    /// lanes that mark, so they count as no miss. `hi` and the `active`
    /// lanes as they go to [`Self::memory`].
    pub(super) fn root_bounded(
        &mut self,
        near: Option<V>,
        hi: V,
        active: Option<V>,
    ) -> (V, Option<V>) {
        let Some(near) = near else {
            return (hi, active);
        };
        let c = self.cur;
        let far = self.s.m.i32(0xFFFF);
        let hi = self.s.m.select(c, near, hi, far);
        let active = match active {
            Some(a) => self.s.m.bin(c, Bin::And, a, near),
            None => near,
        };
        (hi, Some(active))
    }

    /// With [`super::super::root_bounds`]: a structure's size, the second
    /// dword of its header (loaded whole from a root SRV), which the
    /// builder's copy of it loops over. No structure holds 2^20 nodes
    /// (64 MiB): the size of one that was written over counts as none.
    pub(super) fn header_size(&mut self, x: V) -> V {
        let c = self.cur;
        let (most, zero) = (self.s.m.i32(1 << 20), self.s.m.i32(0));
        let sane = self.s.m.cmp(c, pred::IULT, x, most);
        self.s.m.select(c, sane, x, zero)
    }
}
