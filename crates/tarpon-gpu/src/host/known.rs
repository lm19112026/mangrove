//! Which flights' landing writes are known before they run
//! (`TARPON_PREP_AHEAD=ranges`), with the rules that make more of them
//! known ([`flight::Known`]).

use super::{Deferred, HostList, Step, flight};

impl HostList {
    /// [`Self::defer_after`] for the page write-back of programs using title
    /// memory through a page table (`crate::memory::bind`).
    pub(crate) fn defer_copy_back(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.after_copy_back += 1;
        deferred.after.push(Box::new(work));
    }

    /// A program of the list uses title memory through a page table (it
    /// binds the page bitmap); `stores`: it stores there
    /// (`HostShader::memory_stores`), else it only reads. Noted as a
    /// command that may write any title buffer, as before; with
    /// `TARPON_MEMORY_READS_KNOWN` a list whose only such note is from
    /// programs that only read writes nothing unknown
    /// ([`Self::unknown_writes`]).
    pub(crate) fn note_memory_program(&self, stores: bool) {
        let was = {
            let mut clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
            let was = clamps.hazard.unknown;
            clamps.note_unknown();
            was
        };
        let mut d = self.deferred();
        // Unknown before the first such program: something else said so
        // (too many write ranges to keep, which leaves no other trace).
        if was && !d.memory_noted {
            d.unknown_other = true;
        }
        d.memory_noted = true;
        d.memory_stores |= stores;
    }

    /// Whether programs using title memory through page tables are all
    /// the list has and none of them stores there, as their pipelines tell
    /// (with `TARPON_MEMORY_READS_KNOWN`): its shaders write no title
    /// buffer through a page table, its page bitmap takes the pages they
    /// missed only, and their copy-back after it puts nothing back.
    pub(super) fn memory_reads_only(d: &Deferred) -> bool {
        d.memory_noted && !d.memory_stores && flight::Known::MemoryReads.on()
    }

    /// Whether an earlier command of the list may write title buffers at
    /// addresses not known before it runs, given whether one was noted
    /// (`unknown`, [`Self::note_unknown_gpu_write`]): not when only
    /// programs reading title memory said so ([`Self::memory_reads_only`]).
    pub(super) fn unknown_writes(unknown: bool, d: &Deferred) -> bool {
        unknown && (d.unknown_other || !Self::memory_reads_only(d))
    }

    /// Adds what the list's landing writes to `w`
    /// (`TARPON_PREP_AHEAD=ranges`); why not if that is not known before it
    /// runs: work after it, read-backs, table textures, or a bottom-of-pipe
    /// write into a host copy (shaders after it would read the copy's older
    /// bytes until a refresh).
    ///
    /// Known with their rules on ([`flight::Known`]): the page write-back
    /// after programs using title memory none of which stores there
    /// (`TARPON_MEMORY_READS_KNOWN`: it puts nothing back; the flight reads
    /// the page tables, which no preparation behind it rewrites), a texture
    /// read back into a title buffer (`TARPON_READ_BACK_KNOWN`) and a
    /// bottom-of-pipe write into a host copy (`TARPON_BOTTOM_OF_PIPE_KNOWN`):
    /// writes of known bytes the landing makes on the CPU
    /// ([`Self::known_landing_write`]).
    ///
    /// With direct title memory (`crate::direct`), the title-memory
    /// programs' copy-backs count as known writes: the copies their page
    /// tables name go whole, and after-work that is only copy-backs does
    /// not keep the next preparation after the flight.
    ///
    /// With `spec` (`TARPON_SPEC_PREP=1`) none is: what is not known is
    /// taken as writes at addresses known only at the landing
    /// ([`flight::Writes::unknown_for`]), and the copies the page tables of
    /// its storing title-memory programs name count whole (their shaders
    /// write them; the copy-back after it puts them back).
    pub(crate) fn ahead_writes(
        &self,
        w: &mut flight::Writes,
        spec: bool,
    ) -> Result<(), flight::Unknown> {
        self.ahead_writes_as(w, spec, super::overlap::on(), false)
    }

    /// [`Self::ahead_writes`], with bottom-of-pipe writes into memory read in
    /// place known (`in_place`, `TARPON_FLIGHTS_OVERLAP=1`): their bytes
    /// are a span, the host copies over them that are not read in place are
    /// held as for any known landing write, and `w` says that a flight
    /// behind it waits for its landing on the GPU ([`flight::Writes::in_place`]).
    /// `dry`: nothing is held (`TARPON_FLIGHTS_OVERLAP=check` asks what
    /// would have been known).
    pub(crate) fn ahead_writes_as(
        &self,
        w: &mut flight::Writes,
        spec: bool,
        in_place: bool,
        dry: bool,
    ) -> Result<(), flight::Unknown> {
        use flight::{Known, NotQuiet as N, Unknown};
        let reasons = self.not_quiet_reasons();
        let marks = self.marks_writes();
        let mut d = self.deferred();
        // What is not known: taken as unknown with `spec`, else the reason.
        let unknown = |why: Unknown, w: &mut flight::Writes| {
            if spec {
                w.unknown_for(why);
                Ok(())
            } else {
                Err(why)
            }
        };
        // `TARPON_TEXTURE_BACK_KNOWN=1`: a list's texture read-backs, once
        // it is closed (`back_wanted` empty), write their title ranges at the
        // landing, bytes known as for a footprint read-back (below).
        let backs_known = d.back_wanted.is_empty() && flight::texture_back_known();
        if reasons & (1 << N::ReadBack as u8) != 0 && !backs_known {
            flight::ledger::note_back_hold(if d.back_wanted.is_empty() { 1 } else { 0 });
            unknown(Unknown::TextureBacks, w)?;
        }
        if reasons & (1 << N::After as u8) != 0 {
            // With direct title memory (`crate::direct`) every copy-back
            // counts as known (the copies of direct ranges have nothing to
            // copy back), not only a read-only list's.
            let copy_backs = if Self::memory_reads_only(&d) || crate::direct::enabled() {
                d.after_copy_back
            } else {
                0
            };
            let backs = if Known::ReadBack.on() {
                d.footprint_backs.len()
            } else {
                0
            };
            if copy_backs + backs < d.after.len() {
                let stores = copy_backs < d.after_copy_back;
                unknown(
                    if stores {
                        Unknown::MemoryStores
                    } else if backs < d.footprint_backs.len() {
                        Unknown::ReadBack
                    } else {
                        Unknown::After
                    },
                    w,
                )?;
                if stores {
                    for &key in &d.memory_keys {
                        crate::memory::copies(key, |copy| {
                            w.copy_whole(std::sync::Arc::as_ptr(copy) as usize);
                        });
                    }
                }
            }
        }
        if marks {
            w.marks();
        }
        if !d.memory_keys.is_empty() {
            w.tables();
        }
        // With direct title memory (`crate::direct`), the copies its
        // title-memory programs' page tables name go whole: the copy-backs
        // after the list put the marked pages back into them at the landing,
        // known bytes the next preparation keeps its refreshes off
        // (`flight::conflicts_refresh`).
        if crate::direct::enabled() && d.after_copy_back > 0 {
            for &key in &d.memory_keys {
                crate::memory::copies(key, |copy| {
                    let (start, len) = copy.range();
                    w.whole(
                        std::sync::Arc::as_ptr(copy) as usize,
                        start as usize,
                        (start + len) as usize,
                    );
                    w.tag(
                        start as usize,
                        (start + len) as usize,
                        crate::landfirst::tag::COPY_BACK_WHOLE,
                    );
                });
            }
        }
        let d = &mut *d;
        // `dry`: nothing is held.
        let mut holds = (!dry).then_some(&mut d.landing_holds);
        if backs_known && !d.texture_backs.is_empty() {
            // `TARPON_FLIGHT_LEDGER`: a read-back into memory the GPU reads
            // in place (direct title memory, the ocean's maps) is a known
            // landing write the flight behind waits for on the GPU, as a
            // bottom-of-pipe write there is; else it is unknown, as before.
            let back_in_place = in_place && flight::ledger::active();
            let known = d.texture_backs.iter().all(|b| {
                let (from, to) = b.range();
                match Self::known_landing_write(holds.as_deref_mut(), from, to, w, back_in_place) {
                    Ok(None) => {
                        w.tag(from, to, crate::landfirst::tag::TEXTURE_BACK);
                        true
                    }
                    Ok(Some(_)) => {
                        w.in_place();
                        w.tag(from, to, crate::landfirst::tag::TEXTURE_BACK);
                        true
                    }
                    Err(why) => {
                        flight::ledger::note_back_hold(match why {
                            super::overlap::InPlace::Copy { .. } => 2,
                            _ => 3,
                        });
                        false
                    }
                }
            });
            if !known {
                unknown(Unknown::TextureBacks, w)?;
            }
        }
        if !d.footprint_backs.is_empty() {
            let known = d.footprint_backs.iter().all(|&(from, to)| {
                w.tag(from, to, crate::landfirst::tag::FOOTPRINT_BACK);
                Self::known_landing_write(holds.as_deref_mut(), from, to, w, false).is_ok()
            });
            if !known {
                unknown(Unknown::ReadBack, w)?;
            }
        }
        let bottom_of_pipe = Known::BottomOfPipe.on();
        for &(at, what, bytes) in &d.writes {
            let to = at.saturating_add(bytes);
            if bottom_of_pipe {
                match Self::known_landing_write(holds.as_deref_mut(), at, to, w, in_place) {
                    Ok(None) => w.tag(at, to, crate::landfirst::tag::BOP_VALUE),
                    Ok(Some(why)) => {
                        // Read in place, taken as known: the flight behind
                        // waits for this landing on the GPU.
                        w.in_place();
                        w.tag(at, to, crate::landfirst::tag::BOP_IN_PLACE);
                        if !dry {
                            super::overlap::note_in_place(at, bytes, what, why);
                        }
                    }
                    Err(why) => {
                        if !dry {
                            super::overlap::note_in_place(at, bytes, what, why);
                        }
                        w.tag(at, to, crate::landfirst::tag::BOP_VALUE);
                        unknown(Unknown::BottomOfPipe, w)?;
                        w.span(at, to);
                    }
                }
                continue;
            }
            if crate::shadow::find(at as u64, bytes as u64).is_some() {
                unknown(Unknown::BottomOfPipe, w)?;
            }
            w.span(at, to);
        }
        for &step_idx in &d.gpu_write_steps {
            if let Some(Step::GpuWrite(shadow, address, len, marked, _)) =
                d.copies.get(step_idx as usize)
            {
                let (copy, (start, size)) =
                    (std::sync::Arc::as_ptr(shadow) as usize, shadow.range());
                if shadow.is_aliased() && !shadow.has_widened() {
                    if *marked {
                        w.span_tag(
                            start as usize,
                            (start + size) as usize,
                            super::flight::gpustage_census::TAG_INPLACE_MARKED,
                        );
                        w.tag(
                            start as usize,
                            (start + size) as usize,
                            crate::landfirst::tag::MARKED_COPY,
                        );
                    } else {
                        w.span_tag(
                            *address,
                            address.saturating_add(*len),
                            super::flight::gpustage_census::TAG_INPLACE_DECLARED,
                        );
                        w.tag(
                            *address,
                            address.saturating_add(*len),
                            crate::landfirst::tag::DECLARED,
                        );
                    }
                } else if *marked {
                    w.whole(copy, start as usize, (start + size) as usize);
                    w.tag(
                        start as usize,
                        (start + size) as usize,
                        crate::landfirst::tag::MARKED_COPY,
                    );
                } else {
                    w.declared(copy, *address, address.saturating_add(*len));
                    w.tag(
                        *address,
                        address.saturating_add(*len),
                        crate::landfirst::tag::DECLARED,
                    );
                }
            }
        }
        Ok(())
    }

    /// Adds a write the list's landing makes on the CPU into title memory
    /// `[from, to)` (`TARPON_READ_BACK_KNOWN`, `TARPON_BOTTOM_OF_PIPE_KNOWN`)
    /// to `w` as one of known bytes: those bytes, and every host copy holding
    /// any of them as one it writes, held as written in `holds` until the
    /// list is reset (`crate::watch::landing_writes`). No preparation then
    /// passes such a copy by as clean before the write lands (a refresh
    /// ask, a heap's, slot's or page table's scan): each asks for a refresh,
    /// which lands the flight first where it meets the bytes
    /// (`flight::conflicts_refresh`), as for declared writes. A copy made
    /// after this starts with every page changed and is asked the same way;
    /// memory that is not tracked is never clean. The write marks its page
    /// changed when it lands.
    ///
    /// Pages showing the same memory at other addresses
    /// (`crate::watch::alias_pages`) are written too: their copies are held
    /// and their pages added whole, so a copy over another address of the
    /// memory is no copy passed by as clean either.
    ///
    /// Err where memory read in place holds any of the bytes: shaders
    /// launched behind it would read the title's bytes, which only the
    /// landing changes. With `in_place` (`TARPON_FLIGHTS_OVERLAP=1`) such
    /// bytes are known too, `Ok(Some(why))`: the flight behind waits for
    /// the landing on the GPU, so its shaders read what it wrote; the host
    /// copies over them that are not read in place are held as for any
    /// other known write, and the copies read in place are not (nothing
    /// refreshes them).
    /// `holds` none: nothing is held (a dry run).
    fn known_landing_write(
        mut holds: Option<&mut Vec<crate::shadow::LandingHold>>,
        from: usize,
        to: usize,
        w: &mut flight::Writes,
        in_place: bool,
    ) -> Result<Option<super::overlap::InPlace>, super::overlap::InPlace> {
        use super::overlap::InPlace;
        let page = crate::watch::PAGE;
        let aliases = crate::watch::alias_pages(from, to.saturating_sub(from));
        let (first, written) = (from, to);
        let ranges = std::iter::once((from, to)).chain(aliases.into_iter().map(|p| {
            (
                p.saturating_mul(page),
                p.saturating_add(1).saturating_mul(page),
            )
        }));
        let mut read_in_place = None;
        for (from, to) in ranges {
            let elsewhere = (from, to) != (first, written);
            if crate::shadow::has_aliased_overlap(from as u64, to as u64) {
                let why = InPlace::Overlap {
                    elsewhere,
                    region: crate::shadow::find_aliased_covering(from as u64, to as u64)
                        .map(|c| c.range()),
                };
                if !in_place {
                    return Err(why);
                }
                read_in_place.get_or_insert(why);
            }
            for copy in crate::shadow::over(from, to) {
                if copy.is_aliased() {
                    let why = InPlace::Copy {
                        elsewhere,
                        copy: copy.range(),
                    };
                    if !in_place {
                        return Err(why);
                    }
                    read_in_place.get_or_insert(why);
                    continue;
                }
                if let Some(holds) = holds.as_deref_mut()
                    && !holds.iter().any(|h| h.holds(&copy))
                    && let Some(hold) = copy.hold_for_landing()
                {
                    holds.push(hold);
                }
                w.landing_write(std::sync::Arc::as_ptr(&copy) as usize);
            }
            w.span(from, to);
        }
        Ok(read_in_place)
    }

    /// Whether the list's landing changes nothing a later submission's
    /// preparation reads: no ranges or texels go back to title memory, no
    /// shader marks, no work after it or bottom-of-pipe writes, and no
    /// staging of its own uploads still read (`TARPON_PREP_AHEAD`).
    pub(crate) fn quiet_at_landing(&self) -> bool {
        let marks = self.marks_writes();
        let d = self.deferred();
        !marks
            && d.after.is_empty()
            && d.writes.is_empty()
            && d.texture_backs.is_empty()
            && d.back_wanted.is_empty()
            && !d.has_gpu_writes
            && !d.has_textures
    }

    /// Why the list is not [`Self::quiet_at_landing`], as [`flight::NotQuiet`]
    /// bits (the `TARPON_PREP_AHEAD` probe).
    pub(crate) fn not_quiet_reasons(&self) -> u8 {
        use flight::NotQuiet as N;
        let marks = self.marks_writes();
        let d = self.deferred();
        let mut bits = 0;
        let mut set = |r: N, on: bool| bits |= u8::from(on) << r as u8;
        set(
            N::Declared,
            d.gpu_write_steps.iter().any(|&i| {
                matches!(
                    d.copies.get(i as usize),
                    Some(Step::GpuWrite(_, _, _, false, _))
                )
            }),
        );
        // With direct title memory (`crate::direct`): the copies of direct
        // ranges have nothing to copy back, the rest are known: the
        // title-memory programs' copy-backs count as known writes (the
        // copies their page tables name go whole in [`Self::ahead_writes`]),
        // not as after-work at unknown addresses; the next submission does
        // not settle for them.
        let copy_back = crate::direct::enabled() && d.after_copy_back > 0;
        set(N::Marks, marks || copy_back);
        set(
            N::After,
            d.after.len() > if copy_back { d.after_copy_back } else { 0 },
        );
        set(N::BottomOfPipe, !d.writes.is_empty());
        set(
            N::ReadBack,
            !d.texture_backs.is_empty() || !d.back_wanted.is_empty(),
        );
        set(N::Textures, d.has_textures);
        bits
    }

    /// Whether shaders of the list may write direct title memory shown at
    /// two addresses (`crate::direct`): writes it knows only by their marks
    /// or not at all ([`HostList::marks_writes`]) while some page is shown
    /// twice, a program using title memory through a page table, or a
    /// declared write over such pages.
    pub(crate) fn writes_shared_direct(&self) -> bool {
        if !crate::direct::any_shared() {
            return false;
        }
        if self.marks_writes() {
            return true;
        }
        let d = self.deferred();
        d.copies.iter().any(|s| match s {
            Step::GpuWrite(_, at, len, _, _) => crate::direct::shares(*at, *len),
            Step::Memory(_) => true,
            _ => false,
        })
    }

    /// Whether the list's shaders may mark what they write in the view
    /// write bitmaps, which every landing takes
    /// ([`crate::shadow::copy_back_marks`]).
    /// With `TARPON_MEMORY_READS_KNOWN`, programs using title memory that
    /// only read there mark nothing ([`Self::memory_reads_only`]): their
    /// bitmap is the list's own and takes the pages they missed, which are
    /// not written.
    pub(crate) fn marks_writes(&self) -> bool {
        let unknown = self
            .clamps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hazard
            .unknown;
        let d = self.deferred();
        Self::unknown_writes(unknown, &d)
            || d.marks
            || !d.missed.is_empty() && !Self::memory_reads_only(&d)
            || d.gpu_write_steps.iter().any(|&i| {
                matches!(
                    d.copies.get(i as usize),
                    Some(Step::GpuWrite(_, _, _, true, _))
                )
            })
    }

    /// The copies a marked shader write this list declares reaches that are
    /// not memory read in place with no widened views, with how each is
    /// reached (for `TARPON_MARKS_BEHIND`'s report of what keeps flights
    /// from flying behind each other).
    pub(crate) fn host_copy_reach(
        &self,
        out: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, &'static str)>,
    ) {
        let d = self.deferred();
        for &i in &d.gpu_write_steps {
            if let Some(Step::GpuWrite(copy, _, _, true, _)) = d.copies.get(i as usize)
                && !(copy.is_aliased() && !copy.has_widened())
            {
                out.push((copy.clone(), "declared by a list"));
            }
        }
    }

    /// The copies the page tables of the list's programs using title memory
    /// name, that are not memory read in place with no widened views
    /// (`TARPON_MARKS_LAND_TABLES`): what such programs may write.
    pub(crate) fn table_copy_reach(
        &self,
        out: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, &'static str)>,
    ) {
        let keys = self.deferred().memory_keys.clone();
        for key in keys {
            crate::memory::copies(key, |copy| {
                if !(copy.is_aliased() && !copy.has_widened()) {
                    out.push((copy.clone(), "named by a page table"));
                }
            });
        }
    }

    /// Whether a program of the list writes through a heap's own views.
    pub(crate) fn writes_through_heap(&self) -> bool {
        self.deferred().unknown_other
    }

    /// `TARPON_MARKS_BEHIND`: whether the copies the list's marked writes
    /// can reach, as far as the list itself tells, are memory read in place
    /// with no widened views: every copy it declared a marked shader write
    /// of (`Err(HostCopy)` otherwise), and none with programs using title
    /// memory (`Err(TitleMemory)`: their marks and withheld writes are by
    /// landing). `Ok(true)` if a program writes through a heap's own views,
    /// whose unordered views the caller checks ([`flight::marks_in_place`]).
    pub(crate) fn marks_in_place(&self) -> Result<bool, flight::NotBehind> {
        let d = self.deferred();
        if !d.missed.is_empty() || !d.memory_keys.is_empty() || d.memory_marks {
            return Err(flight::NotBehind::TitleMemory);
        }
        let host_copy = d.gpu_write_steps.iter().any(|&i| {
            matches!(d.copies.get(i as usize), Some(Step::GpuWrite(copy, _, _, true, _))
                if !(copy.is_aliased() && !copy.has_widened()))
        });
        if host_copy {
            return Err(flight::NotBehind::HostCopy);
        }
        Ok(d.unknown_other)
    }
}
