//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees, `external` host
//! libraries recording into title lists. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod alias;
#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod ambient_estimate;
#[cfg(windows)]
mod alias_write;
mod back_split;
#[cfg(windows)]
mod gap_prof;
mod gap_trace;
#[cfg(windows)]
mod backend;
pub mod bench;
mod blank_probe;
mod mem_census;
// Plain std (with Windows exports for our D3D12's epochs), so its tests run everywhere.
mod filter_local;
// Sampler filtering the title's settings had no field for (`TARPON_ANISO`, `TARPON_MIP_BIAS`); plain std.
mod sampler_quality;
#[cfg(windows)]
mod memline;
#[cfg(windows)]
mod memtel;
mod refresh_cost;
#[cfg(windows)]
mod protect_probe;
mod refresh_split;
#[cfg(any(windows, test))]
mod release_exact;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_estimate_set;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_set;
mod batch;
#[cfg(windows)]
mod bindless;
#[cfg(windows)]
mod slot_group;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod slot_set;
// Plain std, so its tests run everywhere.
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
pub mod frame_note;
#[cfg(windows)]
mod hud_info;
#[cfg(windows)]
pub mod hud_native;
#[cfg(any(windows, test))]
mod slot_table;
#[cfg(windows)]
mod stall;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod caption;
#[cfg(any(all(windows, feature = "diagnostics"), test))]
mod capture_after;
// Metal's GPU capture of presented frames, off without the switch. Public:
// the end-to-end test (`tests/gpu_capture.rs`) asks its own proof of it.
pub mod gpu_capture;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod census_fast;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod census_maps;
// The page-mapping copies' churn counters (TARPON_MAP_POOL); plain std,
// and the queues' non-Windows path maps pages too. The xmem side
// (tarpon-hle) pushes through it.
pub mod churn;
#[cfg(windows)]
mod composite;
#[cfg(windows)]
mod compute;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(windows)]
pub mod external;
pub mod fence;
pub mod frame;
#[cfg(windows)]
mod framegen;
pub mod gpu_access;
// Diagnostics: the frame's host steps on the d3d12 line's clock (`TARPON_FLIGHT_TIMELINE`).
#[cfg(windows)]
mod mvfg;
#[cfg(windows)]
mod timeline;
// A fork-join pool for the heap sync's parts (`TARPON_POOL_WAITS`,
// `TARPON_SYNC_PARTS`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod fork;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod fresh;
// The word table and counts are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod guard_fast;
mod hang;
#[cfg(any(windows, test))]
mod heap_fit;
#[cfg(windows)]
mod heap_worker;
pub use hang::add_reporter as add_hang_reporter;
pub use hang::add_stack_reporter as add_hang_stack_reporter;
#[cfg(any(windows, test))]
mod hdr_probe;
// HDR presentation (`TARPON_PRESENT_HDR`); the display module of
// tarpon-hle asks it what to tell the title.
mod hold;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) mod metal;
pub mod present_hdr;
#[cfg(any(windows, test))]
mod slice;
#[cfg(windows)]
pub(crate) mod drain_prep;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod land_why;
// `TARPON_LANDFIRST_WHY=1`: why each land-first happens, ranked (plain std core, so its tests run everywhere).
#[cfg(any(windows, test))]
pub mod landfirst;
pub mod list;
// Pipelined landing (`TARPON_PIPELAND`): decisions and counters are plain std, so their tests run everywhere.
#[cfg(all(windows, test))]
mod list_bench;
#[cfg(windows)]
mod list_copies;
#[cfg(windows)]
mod mac_pressure;
#[cfg(windows)]
mod memory;
pub mod object;
#[cfg_attr(not(windows), allow(dead_code))]
mod pipeland;
pub mod pipeline;
// The title's descriptor record writers mark their slots
// (`TARPON_DESCRIPTOR_STORES`, off by default).
pub mod pipeline_filter;
#[cfg(windows)]
mod placement;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ranges;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ray_skip;
// Plain std, so its tests run everywhere.
mod read_mostly;
#[cfg(any(windows, test))]
mod recent;
// Records mode (`TARPON_RECORDS=1`, off by default).
#[cfg(windows)]
mod records;
// The capture format is plain std: read, and tested, everywhere.
pub mod replay;
pub mod resource;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod refresh_kinds;
#[cfg(any(windows, test))]
mod rewritten;
pub mod root;
#[cfg(windows)]
mod sampler;
pub mod shader2;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod shadow;
#[cfg(any(windows, test))]
mod slow_frames;
// `TARPON_HITCH_PROF` / `TARPON_HITCH_FIX`: the heavy scene's streaming
// hitches (per-second CPU time by category; texture refresh batches).
pub mod hitch;
// `TARPON_HITCH_FIX=3`: the views the runtime mapped, answered without
// asking Wine in the tracker take's runtime-page filter.
pub(crate) mod views;
// The software page table of streamed memory (`TARPON_SOFT_PAGES`, on by
// default): the queue's page-mapping copies go into a table of ours, pages
// mapped when touched (ReVIctory, victory-hle xmem soft).
#[cfg(windows)]
mod direct;
pub mod signature;
#[cfg(windows)]
mod soft;
#[cfg(windows)]
mod tiled;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod pending_landing;
mod refresh_verify;
mod warm;
mod spec_prep;
mod ab;
mod switch;
// `TARPON_SYNC_PARALLEL=<n>`: a heap sync's slots made on several threads.
#[cfg(windows)]
mod sync_parallel;
#[cfg(windows)]
mod tdr;
#[cfg(any(windows, test))]
mod texback;
#[cfg(windows)]
mod texture;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod timing_cuts;
// Counting only (TARPON_TITLE_SPLIT=1); its hooks are in Windows-only code.
#[cfg_attr(not(windows), allow(dead_code))]
mod title_split;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod title_waits;
// The title's threads on the fast cores (TARPON_TITLE_PRIORITY=n, D5
// step 3); its hooks are in title_split and the queue's execute. Its own
// `#![allow(dead_code)]` covers the Mac too (a second one here repeated
// it, and a repeated attribute is an error).
mod title_priority;
// The title's threads' classes by role (TARPON_THREAD_QOS, D5 / P-A3);
// applied where title_priority looks at a thread.
mod thread_qos;
// Per-thread CPU a frame and names for the title's threads
// (TARPON_THREAD_CENSUS=1, TARPON_THREAD_NAMES=1; D5 step 1).
#[cfg_attr(not(windows), allow(dead_code))]
mod thread_census;
pub use thread_census::current_name as current_thread_name;
// Which kinds of core our busy threads run on, from the Mac's kernel, and
// the submit worker raised onto the fastest (`TARPON_CORES`).
pub mod cores;
// The Mac's kernel asked from inside the process: its cores by perf level
// and each thread's time on them (`TARPON_CORES`).
#[cfg(windows)]
mod census;
pub mod darwin;
// `TARPON_PREP_OVERLAP=1`: the next preparation's heap sync beside the rest
// of this one, and the gate that keeps heap syncs one at a time.
#[cfg(windows)]
mod prep_overlap;
#[cfg(windows)]
mod twin;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod widened;
// Whether the host opens heaps over process memory (ignored by default).
#[cfg(all(windows, test))]
mod inplace_probe;
// Which `footprint` rows hold D3DMetal's memory (ignored by default).
#[cfg(all(windows, test))]
mod footprint_probe;
// `TARPON_TRANSLATE_PROFILE=1`: the deferred translation's time by call
// kind, one line per frame (D9 step 1).
#[cfg(windows)]
mod translate_prof;

#[cfg(all(windows, feature = "diagnostics"))]
pub use copystat::CountingAlloc;

/// With the `mimalloc` feature this crate's own test binaries allocate as
/// `tarpon.exe` does.
#[cfg(all(windows, test, feature = "mimalloc"))]
#[global_allocator]
static TEST_ALLOC: tarpon_alloc::Alloc = tarpon_alloc::Alloc;
#[cfg(windows)]
pub use alias::{PhysicalHeap, Tile, physical_heap, physical_tiles};
#[cfg(windows)]
pub use alias::{
    Unaliased, alias_region, enabled as alias_buffers, note_unaliased, unalias_region,
};
#[cfg(windows)]
pub use direct::{
    back as direct_back, decommitting as direct_decommitting, foreign as direct_foreign,
    not_direct as direct_refused, released as direct_released, span as direct_span,
};
#[cfg(windows)]
pub use tiled::{on_physical_tiles, physical_retiled};

/// Whether direct title memory is on (`TARPON_DIRECT_MEMORY=1`, `crate::direct`).
#[cfg(windows)]
pub fn direct_memory() -> bool {
    direct::enabled()
}
#[cfg(windows)]
pub use host::{MeshSupport, host_mesh_support, on_failure};
#[cfg(windows)]
pub use memline::use_memory_path;
#[cfg(windows)]
pub use shadow::on_physical_runs;
#[cfg(windows)]
pub use shadow::title_memory_committed;
#[cfg(all(windows, feature = "diagnostics"))]
pub use shadow::{PhysicalCopyExtent, on_physical_copy_extents};
#[cfg(windows)]
pub use alias_write::{AliasHooks, use_alias_writes};
#[cfg(windows)]
pub use soft::line as soft_line;
#[cfg(windows)]
pub use soft::{
    Coming, SoftHooks, any as soft_any, fault as soft_fault, soft_counts, soft_pages_level,
    soft_told, through as soft_through, title_memory_coming, title_memory_soft,
    title_memory_soft_mapped, use_soft_pages,
};
pub use views::title_view_mapped;
#[cfg(windows)]
pub use watch::{
    Writing as KernelWrite, fault_tracking, rosetta, stores_need_patching, title_memory_aliased,
    title_memory_remapped, title_memory_unmapping, writing as kernel_will_write,
};

/// [`shader_cache::under_wine`], asked once: it looks `wine_get_version` up
/// in ntdll, which takes Wine's loader lock, and draws ask it per descriptor,
/// barrier and heap write. Not in `shader_cache`, whose bytes key the
/// translation caches.
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WINE.get_or_init(shader_cache::under_wine)
}

/// `TARPON_NO_VOLUME_QUERY=1` (off by default): the pipeline workers'
/// file calls that Wine answers through its mount manager
/// (`File::metadata`, `fs::metadata`, `Path::is_file`, `fs::read`'s size
/// hint, `canonicalize`) are replaced by ones that are not (a seek for the
/// length, an open, no size hint). Such a call's completion runs as a system
/// APC inside Wine's virtual memory lock; under Rosetta a thread was paused
/// there by SIGUSR1 with the lock held, and every other thread then waited
/// on it for good (#50; seen again in n128-spikes-s3-a: `tarpon-pipelines-0`
/// in `NtQueryVolumeInformationFile`, nine threads on `virtual_mutex`).
pub fn no_volume_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_NO_VOLUME_QUERY").is_some_and(|v| v != "0"))
}

/// `file`'s length: its metadata, or with [`no_volume_query`] a seek to the
/// end and back (the file's position is kept).
pub fn file_len(file: &mut std::fs::File) -> std::io::Result<u64> {
    use std::io::{Seek, SeekFrom};
    if !no_volume_query() {
        return file.metadata().map(|m| m.len());
    }
    let here = file.stream_position()?;
    let end = file.seek(SeekFrom::End(0))?;
    if end != here {
        file.seek(SeekFrom::Start(here))?;
    }
    Ok(end)
}

/// A whole file, read without asking for its size or other metadata.
/// `std::fs::read` and `read_to_end` call `File::metadata()`, which Wine
/// answers with `NtQueryVolumeInformationFile`: an ioctl to its mount
/// manager whose completion runs as a system APC inside Wine's virtual
/// memory lock. Under Rosetta a thread was paused there by SIGUSR1 with
/// the lock held, and every other thread then waited on it for good (#50).
/// The shader cache read files this way on the pipeline workers.
pub fn read_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut out = Vec::new();
    let mut chunk = vec![0u8; 1 << 16];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(out),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

#[cfg(windows)]
pub use tarpon_pipeline::make_dir;

/// Tests: a GPU test that cannot run here (no compiler for its shader, no
/// such host) says so loudly, counted, and fails instead with
/// `TARPON_TEST_NO_SKIP=1`: a skipped test must not read as one that ran.
#[cfg(test)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn skipped_gpu_test(why: &str) {
    static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let test = std::thread::current().name().unwrap_or("?").to_string();
    eprintln!("SKIPPED GPU TEST #{n} {test}: {why}");
    if std::env::var("TARPON_TEST_NO_SKIP").is_ok_and(|v| v == "1") {
        panic!("{test} skipped ({why}) with TARPON_TEST_NO_SKIP=1");
    }
}

/// Tests: whether this host is D3D12 on Metal (Wine with D3DMetal), the host
/// the runtime is built for. A test of what only that host does (its queue
/// and tile behaviour, state transitions its driver does not check, work a
/// software adapter refuses with `DXGI_ERROR_INVALID_CALL`) asks first and
/// returns where it is not there, such as a CI runner with the software
/// adapter (WARP). It says `skipped: no Metal device`, counted as
/// [`skipped_gpu_test`] does (and failing with `TARPON_TEST_NO_SKIP=1`).
/// `TARPON_TEST_ANY_ADAPTER=1` runs such a test on any adapter, to see
/// what it does there.
#[cfg(test)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn needs_metal(what: &str) -> bool {
    #[cfg(windows)]
    if under_wine() || std::env::var("TARPON_TEST_ANY_ADAPTER").is_ok_and(|v| v == "1") {
        return true;
    }
    skipped_gpu_test(&format!("skipped: no Metal device ({what})"));
    false
}

#[cfg(test)]
mod read_file_tests {
    #[test]
    fn whole_files_come_back_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        for len in [0usize, 1, 65_535, 65_536, 65_537, 300_000] {
            let path = dir.path().join(format!("f{len}"));
            let data: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
            std::fs::write(&path, &data).unwrap();
            assert_eq!(super::read_file(&path).unwrap(), data, "{len} bytes");
        }
        assert!(super::read_file(&dir.path().join("missing")).is_err());
    }

    /// `file_len` by seeking keeps the position and reports the length (the
    /// switch is read once per process, so the seek path is run directly).
    #[test]
    fn a_seek_length_keeps_the_position() {
        use std::io::{Read, Seek, SeekFrom};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        std::fs::write(&path, b"0123456789").unwrap();
        let mut file = std::fs::File::open(&path).unwrap();
        file.seek(SeekFrom::Start(3)).unwrap();
        let end = file.seek(SeekFrom::End(0)).unwrap();
        file.seek(SeekFrom::Start(3)).unwrap();
        assert_eq!(end, super::file_len(&mut file).unwrap());
        let mut rest = String::new();
        file.read_to_string(&mut rest).unwrap();
        assert_eq!(rest, "3456789");
    }
}
