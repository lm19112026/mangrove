//! Title copies on the GPU in their lists' order
//! (`MANGROVE_GPU_TITLE_COPIES=1`, and always on direct title memory,
//! `crate::direct`): a title copy into title memory read in place becomes
//! a `CopyBufferRegion` where the title recorded it, and fills, snapshots
//! and footprint uploads of bytes such a copy wrote are copied on the GPU
//! after it ([`HostList::gpu_title_copy`], [`HostList::copy_in_place`]).

use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D12::*;

use super::{Host, HostList, global_barrier, uav_barrier};

/// Whether the host D3D12 is Mangrove's own on Metal (`crates/mangrove-d3d12`,
/// `MANGROVE_HOST=metal`): its `d3d12.dll` exports `MangrovePresentReadback`.
pub(crate) fn ours() -> bool {
    static OURS: OnceLock<bool> = OnceLock::new();
    *OURS.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain module queries with NUL-terminated names.
        unsafe {
            let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
            !module.is_null()
                && GetProcAddress(module, c"MangrovePresentReadback".as_ptr().cast()).is_some()
        }
    })
}

/// Whether our D3D12 gives a compute queue a Metal queue of its own
/// (`MANGROVE_ASYNC_QUEUE=1`, off by default; read by `mangrove_d3d12` too,
/// whose `lanes` hold a queue's `Wait` for a fence the other Metal queue's
/// queue signalled on the GPU). With it, the second host queue of
/// `MANGROVE_ASYNC_COMPUTE=1` is made a compute queue on our D3D12, so its
/// work runs beside the direct queue's instead of behind it on one Metal
/// queue; a direct queue shares the first. D3DMetal's queues of either type
/// already run side by side.
pub(crate) fn async_queue() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ours() && crate::switch::on("MANGROVE_ASYNC_QUEUE"))
}

/// Whether the title's buffer copies into title memory read in place run on
/// the GPU in their list's order (`MANGROVE_GPU_TITLE_COPIES=1`, off by
/// default; our D3D12 with in-place title memory,
/// [`HostList::gpu_title_copy`]) instead of on the CPU while the submission
/// is prepared, which lands the flight in the air first (its shaders may
/// read those bytes) and cuts the list (the copy must follow the list's
/// work before it). Grand Theft Auto VI spent 234 ms of a 564 ms frame so,
/// for 0.1 MB of copies.
pub(crate) fn gpu_title_copies() -> bool {
    #[cfg(test)]
    if GPU_TITLE_COPIES_TEST.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on =
            crate::switch::on("MANGROVE_GPU_TITLE_COPIES") && ours() && crate::alias::enabled();
        if on {
            tracing::info!(
                "title copies into title memory read in place run on the GPU in their lists' order (MANGROVE_GPU_TITLE_COPIES=1)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`gpu_title_copies`] on for the test on this thread.
    pub(crate) static GPU_TITLE_COPIES_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`gpu_title_copies_bytes`] for the test on this thread (`None`: as
    /// the environment says).
    pub(crate) static GPU_TITLE_COPIES_BYTES_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `MANGROVE_GPU_TITLE_COPIES_BYTES=1` (off by default; with
/// [`gpu_title_copies`]): a tracker other than a host copy's (a texture's
/// staging, a descriptor heap's) keeps a title copy on the CPU only if it
/// tracks one of the bytes the copy writes, not merely a 64 KiB page they
/// are on.
///
/// Such a tracker reads its bytes of title memory while the submission is
/// prepared (a texture's upload, a heap's sync), so a copy on the GPU into
/// them would come after that read, and stays on the CPU. Bytes it does not
/// track it never reads: its page sharing them with the copy changes
/// nothing it holds. What the copy writes there is declared as the list's
/// shaders' write, as for any copy on the GPU, so a tracker that learns of
/// it at the landing takes the page as changed and reads its own bytes
/// again, which are as they were.
///
/// Grand Theft Auto VI makes two tiny copies a frame in about a third of
/// its runs that the page check leaves on the CPU: each lands the flight in
/// the air and splits its submission (7 host submissions a frame instead of
/// 4, 20-30 ms a frame). The copies left on the CPU, and the first moved to
/// the GPU, are logged with the trackers over them.
pub(crate) fn gpu_title_copies_bytes() -> bool {
    #[cfg(test)]
    if let Some(on) = GPU_TITLE_COPIES_BYTES_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = gpu_title_copies() && crate::switch::on("MANGROVE_GPU_TITLE_COPIES_BYTES");
        if on {
            tracing::info!(
                "title copies on a page a texture's staging or a heap holds run on the GPU unless they write its bytes (MANGROVE_GPU_TITLE_COPIES_BYTES=1)"
            );
        }
        on
    })
}

/// Logs a title copy whose destination's pages another tracker holds: what
/// it copies and the trackers over it (their bytes, a heap's or not, and
/// whether they share one with the copy), the first 16 of each outcome.
fn log_tracked_copy(
    dst: usize,
    src: usize,
    len: usize,
    trackers: &[(usize, usize, bool, bool)],
    on_gpu: bool,
) {
    static LOGGED: [std::sync::atomic::AtomicU32; 2] =
        [const { std::sync::atomic::AtomicU32::new(0) }; 2];
    if LOGGED[usize::from(on_gpu)].fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    let trackers: Vec<String> = trackers
        .iter()
        .map(|&(start, end, heap, hit)| {
            format!(
                "{start:#x}..{end:#x} ({} bytes, {}{})",
                end - start,
                if heap {
                    "a descriptor heap"
                } else {
                    "a texture's staging"
                },
                if hit {
                    ", the copy writes its bytes"
                } else {
                    ", only a page shared"
                }
            )
        })
        .collect();
    tracing::info!(
        dst = format_args!("{dst:#x}"),
        src = format_args!("{src:#x}"),
        len,
        on_gpu,
        trackers = %trackers.join("; "),
        "a title copy into title memory read in place whose pages another tracker holds"
    );
}

/// Title copies since the last frame-rate line ([`gpu_title_copies`], and
/// direct title memory's): run on the GPU and their bytes; left on the CPU
/// because the ranges overlap, the destination is not read in place, or
/// something on the CPU holds its bytes (a widened view's copy of them, a
/// tracker of its pages: a texture's staging, another address showing
/// them), or there is no source; reads of bytes a copy on the GPU wrote
/// earlier in the list copied on the GPU too, and those left on the CPU;
/// host copies of the destination brought up to date on the GPU with the
/// copy.
static GPU_COPIES: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];
pub(super) const GPU_COPIED: usize = 0;
pub(super) const GPU_COPIED_BYTES: usize = 1;
pub(super) const CPU_OVERLAP: usize = 2;
pub(super) const CPU_NOT_IN_PLACE: usize = 3;
pub(super) const CPU_WIDENED: usize = 4;
pub(super) const CPU_NO_SOURCE: usize = 5;
pub(super) const READS_ON_GPU: usize = 6;
pub(super) const READS_STALE: usize = 7;
pub(super) const CPU_TRACKED: usize = 8;
pub(super) const CPU_SHOWN: usize = 9;
pub(super) const HOST_COPIES_TOO: usize = 10;
/// Of those run on the GPU: on a page a tracker other than a host copy's
/// holds, none of whose bytes it tracks ([`gpu_title_copies_bytes`]).
pub(super) const GPU_PAGE_SHARED: usize = 11;

fn gpu_copies_add(what: usize, n: u64) {
    GPU_COPIES[what].fetch_add(n, Ordering::Relaxed);
}

/// The counts since the last call ([`GPU_COPIES`]).
pub(crate) fn take_gpu_copies() -> [u64; 12] {
    GPU_COPIES.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// The list scratch fills and snapshots go into, `len` bytes: upload
/// memory, except with direct title memory on D3DMetal. Fills and
/// snapshots of direct memory are GPU copies into scratch
/// ([`HostList::copy_in_place`]), and D3DMetal's GPU writes no upload
/// memory (D3D12 has it write none): there its scratch is CPU-visible
/// memory shaders read and write.
pub(super) fn scratch_buffer(host: &Host, len: u64) -> Option<(ID3D12Resource, *mut u8)> {
    use crate::backend::HostMemory;
    if !ours() && crate::direct::enabled() {
        host.shared_buffer(len)
    } else {
        host.upload_buffer(len)
    }
}

/// The frame report's line for title copies on the GPU over
/// `report_frames` frames, if any ran or stayed on the CPU for them.
pub(super) fn log_frame(report_frames: f64) {
    let per = |n: u64| n as f64 / report_frames;
    let mb = |b: u64| b as f64 / 1e6 / report_frames;
    let g = take_gpu_copies();
    if g.iter().any(|&n| n != 0) {
        tracing::info!(
            "title copies on the GPU per frame (MANGROVE_GPU_TITLE_COPIES=1, direct title memory): \
             {:.1} ({:.2} MB); host copies of their destination brought up to date with them {:.1}; \
             left on the CPU: ranges overlapping {:.1}, destination not read in place {:.1}, a \
             widened view over it {:.1}, its pages tracked (a texture's staging) {:.1}, shown at \
             another address {:.1}, no source {:.1}; their bytes read later in the list copied on \
             the GPU {:.1}, read before them {:.1}; on the GPU on a page a tracker holds none of \
             whose bytes it writes (MANGROVE_GPU_TITLE_COPIES_BYTES=1) {:.1}",
            per(g[GPU_COPIED]),
            mb(g[GPU_COPIED_BYTES]),
            per(g[HOST_COPIES_TOO]),
            per(g[CPU_OVERLAP]),
            per(g[CPU_NOT_IN_PLACE]),
            per(g[CPU_WIDENED]),
            per(g[CPU_TRACKED]),
            per(g[CPU_SHOWN]),
            per(g[CPU_NO_SOURCE]),
            per(g[READS_ON_GPU]),
            per(g[READS_STALE]),
            per(g[GPU_PAGE_SHARED]),
        );
    }
}

impl HostList {
    /// The title's copy of `len` bytes from `src` to `dst` runs on the GPU
    /// here, in the list's order, instead of on the CPU while the submission
    /// is prepared (where it must land the flight in the air first, as that
    /// flight's shaders may read title memory read in place, and cut the
    /// list, as the copy must follow what the list's work before it wrote):
    /// with `MANGROVE_GPU_TITLE_COPIES=1` ([`gpu_title_copies`]), and always
    /// into direct title memory (`crate::direct`), where a copy on the CPU
    /// would write what earlier work still in the air reads. On our D3D12
    /// every encoder waits for the one before it (one `MTLFence`), so the
    /// copy follows the work before it, the flights before included, and the
    /// work after it follows the copy ([`HostList::copy_barrier`]).
    ///
    /// Only into title memory read in place whose bytes no widened view
    /// copies, no tracker holds the pages of (a texture's staging; with
    /// [`gpu_title_copies_bytes`] only one whose own bytes it writes) and no
    /// other address shows: what the GPU writes there, the title reads once
    /// the list has run, and nothing at submission would read it early. A
    /// host copy of those bytes (a view's own bytes of in-place memory) is
    /// brought up to date on the GPU with them, as a write of its shaders.
    /// The source is read in place, or from its host copy brought up to date
    /// at submission (after what the list's shaders before it wrote there, on
    /// the GPU). Ranges that overlap stay on the CPU (`memmove`). The write is
    /// declared as a shader write ([`crate::shadow::Shadow::gpu_writes`]):
    /// flights behind this one wait for it before reading those bytes on the
    /// CPU, and trackers of them learn of it at the landing. A fill or
    /// snapshot of those bytes later in the list is copied on the GPU too
    /// ([`HostList::copy_in_place`]). Whether the copy was recorded so.
    pub(crate) fn gpu_title_copy(
        &self,
        dst: usize,
        src: usize,
        len: usize,
        overlapping: bool,
    ) -> bool {
        if !(gpu_title_copies() || crate::direct::covers(dst, len)) || len == 0 {
            return false;
        }
        // What earlier commands wrote into copies over direct memory goes
        // to the spans first (`HostList::flush_direct_backs`).
        self.flush_direct_backs();
        if overlapping {
            gpu_copies_add(CPU_OVERLAP, 1);
            return false;
        }
        let (dst64, src64, len64) = (dst as u64, src as u64, len as u64);
        let Some(to) =
            crate::shadow::find(dst64, len64).filter(|s| s.is_aliased() && s.left(dst64) >= len64)
        else {
            gpu_copies_add(CPU_NOT_IN_PLACE, 1);
            return false;
        };
        // What on the CPU holds the destination's bytes, which would read
        // them at submission, before the copy ran: a widened view's copy of
        // them (16-byte elements, made again from title memory), a tracker
        // of their pages (a texture's staging), another address showing
        // them. The shadow's own `has_widened` is any widened view of the
        // whole in-place allocation (the title's GPU heap): only one over
        // these bytes counts.
        let end = dst.saturating_add(len);
        if !crate::shadow::widened_in(dst, end).is_empty() {
            gpu_copies_add(CPU_WIDENED, 1);
            return false;
        }
        if crate::watch::aliased(dst, len) {
            gpu_copies_add(CPU_SHOWN, 1);
            return false;
        }
        if crate::watch::tracked_by_others(dst, len) {
            let trackers = crate::watch::others_over(dst, len);
            // `MANGROVE_GPU_TITLE_COPIES_BYTES=1`: only a tracker of the
            // bytes it writes keeps it on the CPU.
            let page_only = gpu_title_copies_bytes() && !trackers.iter().any(|t| t.3);
            log_tracked_copy(dst, src, len, &trackers, page_only);
            if !page_only {
                gpu_copies_add(CPU_TRACKED, 1);
                return false;
            }
            gpu_copies_add(GPU_PAGE_SHARED, 1);
        }
        // Host copies of these bytes (a view's own bytes of in-place
        // memory) are brought up to date on the GPU after it.
        let copies: Vec<std::sync::Arc<crate::shadow::Shadow>> = crate::shadow::over(dst, end)
            .into_iter()
            .filter(|s| !s.is_aliased())
            .collect();
        let Some(from) = crate::shadow::find(src64, len64).filter(|s| s.left(src64) >= len64)
        else {
            gpu_copies_add(CPU_NO_SOURCE, 1);
            return false;
        };
        if !from.is_aliased() {
            from.refresh(self, src64, len64);
        }
        #[cfg(feature = "diagnostics")]
        self.note_op(|| format!("title copy on the GPU {src:#x} -> {dst:#x} ({len} bytes)"));
        self.copy_barrier();
        // SAFETY: an open list; live buffers holding both ranges (checked).
        unsafe {
            self.list.CopyBufferRegion(
                &to.buffer,
                to.offset(dst64),
                &from.buffer,
                from.offset(src64),
                len64,
            );
        }
        self.copy_barrier();
        for copy in copies {
            let (start, size) = copy.range();
            let (a, b) = (dst64.max(start), (dst64 + len64).min(start + size));
            if a >= b {
                continue;
            }
            // SAFETY: an open list; live buffers holding both ranges.
            unsafe {
                self.list.CopyBufferRegion(
                    &copy.buffer,
                    copy.offset(a),
                    &from.buffer,
                    from.offset(src64 + (a - dst64)),
                    b - a,
                );
            }
            // Declared as the copy's shaders' write: no refresh copies the
            // bytes from before it over it until it lands, and flights
            // behind it do not refresh it early.
            copy.gpu_writes(self, a, b - a, false);
            self.keep(&copy.buffer);
            self.defer_keep(copy);
            gpu_copies_add(HOST_COPIES_TOO, 1);
        }
        self.copy_barrier();
        self.keep(&to.buffer);
        self.keep(&from.buffer);
        to.gpu_writes(self, dst64, len64, false);
        self.defer_keep(to);
        self.defer_keep(from);
        {
            let mut deferred = self.deferred();
            deferred.gpu_copied.push((dst, dst + len));
            // Fills and snapshots taken before it are of the bytes before it.
            deferred.filled_scratch.clear();
            deferred.snapshots.clear();
        }
        self.changed_deferred();
        gpu_copies_add(GPU_COPIED, 1);
        gpu_copies_add(GPU_COPIED_BYTES, len64);
        true
    }

    /// The barrier around a title copy, fill or snapshot on the GPU
    /// ([`HostList::gpu_title_copy`], [`HostList::copy_in_place`]): a UAV
    /// barrier, which on our D3D12 (one `MTLFence` between encoders) orders
    /// the copy with the shaders around it. Direct title memory on another
    /// host (D3DMetal) also gets a global barrier where the list has
    /// enhanced barriers: there a UAV barrier does not order a copy with
    /// the dispatches around it.
    pub(crate) fn copy_barrier(&self) {
        // SAFETY: an open list.
        unsafe { self.list.ResourceBarrier(&[uav_barrier()]) };
        if !ours()
            && crate::direct::active()
            && let Some(cmd7) = &self.list7
        {
            // SAFETY: an open list.
            unsafe {
                global_barrier(
                    cmd7,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COMMON,
                );
            }
        }
    }

    /// Copies `len` bytes of title memory at `src` into `buffer` at `at` on
    /// the GPU, here in the list's order, if a title copy on the GPU earlier
    /// in the list wrote any of them ([`HostList::gpu_title_copy`]), or if
    /// they lie in direct title memory (`crate::direct`): a fill or snapshot
    /// at submission would read them before that copy ran, or before earlier
    /// work still in the air wrote them. Whether it did.
    pub(crate) fn copy_in_place(
        &self,
        buffer: &ID3D12Resource,
        at: u64,
        src: usize,
        len: usize,
    ) -> bool {
        // What earlier commands wrote into copies over direct memory goes
        // to the spans first (`HostList::flush_direct_backs`).
        self.flush_direct_backs();
        // On D3DMetal into scratch shaders write (`HostList::scratch_in`).
        let direct = crate::direct::covers(src, len);
        if !direct && !self.gpu_copied_over(src, len) {
            return false;
        }
        let (src64, len64) = (src as u64, len as u64);
        let Some(from) =
            crate::shadow::find(src64, len64).filter(|s| s.is_aliased() && s.left(src64) >= len64)
        else {
            // Partly outside the memory read in place: read at submission,
            // before the copy (counted).
            if !direct {
                gpu_copies_add(READS_STALE, 1);
            }
            return false;
        };
        self.copy_barrier();
        // SAFETY: an open list; live buffers holding both ranges.
        unsafe {
            self.list
                .CopyBufferRegion(buffer, at, &from.buffer, from.offset(src64), len64);
        }
        self.copy_barrier();
        self.keep(buffer);
        self.keep(&from.buffer);
        self.defer_keep(from);
        gpu_copies_add(READS_ON_GPU, 1);
        true
    }

    /// Whether a title copy on the GPU earlier in the list wrote any of the
    /// `len` bytes of title memory at `src` ([`HostList::copy_in_place`]).
    pub(crate) fn gpu_copied_over(&self, src: usize, len: usize) -> bool {
        let end = src.saturating_add(len);
        self.deferred()
            .gpu_copied
            .iter()
            .any(|&(from, to)| from < end && src < to)
    }

    /// The draw being recorded would expand rectangles on the CPU, at
    /// submission, from vertices a title copy on the GPU wrote earlier in
    /// this list, so before that copy ran.
    /// It is recorded into the title list's next segment instead, which is
    /// prepared once this one ran ([`HostList::order_as_title_copy`]).
    pub(crate) fn ask_rects_cut(&self) {
        self.deferred().rects_cut = true;
    }

    /// Whether [`HostList::ask_rects_cut`] was asked since, cleared.
    pub(crate) fn take_rects_cut(&self) -> bool {
        std::mem::take(&mut self.deferred().rects_cut)
    }

    /// A segment cut from its title list for host work that reads title
    /// memory a title copy on the GPU in a segment before it wrote
    /// ([`HostList::ask_rects_cut`]): prepared as one that holds a CPU title
    /// copy, once the segments before it in its submission ran
    /// (`crate::queue`'s ordered parts).
    pub(crate) fn order_as_title_copy(&self) {
        self.deferred().has_title_copy = true;
        self.changed_deferred();
    }
}
