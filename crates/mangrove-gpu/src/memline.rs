//! The memory minute (`MANGROVE_MEMORY_CSV`): a row a minute of where the
//! process's memory is, ported from ReVIctory's memory stack
//! (skornuta/victory-memory-stack, patches 04/05/17) and re-adapted to what
//! this tree tracks. A sampler on a thread of its own (every 30 s a pass,
//! every other pass the minute) names what we track — the Rust heap
//! ([`mangrove_core::heapcount`], counted by the global allocators), our
//! CPU-visible D3D12 buffers by kind and call site ([`crate::memtel`]) — and
//! tells the rest from what is left: `unattributed_private` is the private
//! memory no category names (the title's memory, the driver's own command
//! memory and the like among it). Beside the counts: the kernel's memory
//! pressure ([`crate::mac_pressure`], which Wine's free-memory figure does
//! not show) and the card's two memory segments as the system's memory
//! manager sees them ([`crate::host::video_memory_bytes`]).
//!
//! `MANGROVE_MEMORY_CSV` unset: the minute does not run at all. `=0`: the
//! log line, no file. `=<path>`: the rows to that file. `=1` (or `on`): the
//! default — what `use_memory_path` set (`apps/mangrove` passes
//! `<cache_dir>/memory.csv`), else the temp dir. The file is made with a
//! header (the run's `MANGROVE_` switches, then [`COLUMNS`]).
//!
//! Not ported, on purpose, of their columns: the title's memory by kind and
//! the mapped regions (our xmem counts map calls and pages, no live bytes;
//! the title's memory is unattributed here), `host_buffer_cpu`/
//! `host_window_cpu`/`texture_staging` (our staging buffers come from
//! `upload_buffer` and the host copies from `shared_buffer`, so `d3d12_*`
//! already names them), `snapshot_pool` (no counter yet), the host lists,
//! idle lists and list scratch (no list pool and no global scratch counter
//! here; `preludes_made`, the allocators renewed and the prelude pool's
//! counts come with the host.rs wins commit), the texture registry and the
//! detile rings (later ports of the memory stack), and `vram_commit_backing`
//! /`residual_private` (they answer an NVIDIA charge — the card's memory
//! cost the process commit about 1:1 — that a unified memory does not have;
//! the card's segments carry the card's memory). Theirs measured the charge
//! on the RTX 5080 (`memtel`'s card test); ours says what it costs here.
//!
//! Of the slot eviction's columns (patch 06): `slot_evicted`,
//! `slot_evicted_mb`, `slot_came_back`, `slot_came_back_2s` and
//! `slot_evicting` are ours as `evictions`, `evicted_mb`, `remade`,
//! `remade_soon` and `evicting` over this tree's own counters (a made again
//! within `SOON_FRAMES` frames instead of within 2 s), and the frame report
//! already logged them; `slot_given_up` is `evictions` (one counter here,
//! not two); `slot_slots_reset` has no column (the frame report's `GIVE_UPS`
//! counts the work); `slot_candidates`, `slot_kept_seen` and `slot_blocked`
//! belong to their table-stamp rule, which this tree does not have (shader
//! read marks stamp every frame, so an on-screen texture is never idle-
//! looking; the commit body says why).
//!
//! Of the bindless feedback's columns (patches 09-12): their copies-landed
//! and read-back counters belong to a GPU feedback buffer copied down for
//! read-back, which this tree does not have (the read-mark sweep is the read
//! evidence); `slots_parked` and `slots_unparked` are ours over
//! [`crate::descriptor::host::PARKED_SLOTS`].

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Where the memory minute's rows go by default (`apps/mangrove` passes
/// `<cache_dir>/memory.csv`). `MANGROVE_MEMORY_CSV=<path>` names another,
/// `=0` writes none (the log line stays), unset the minute does not run.
static MEMORY_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Points the memory minute's rows at `path`. Call before the title starts.
pub fn use_memory_path(path: PathBuf) {
    let _ = MEMORY_PATH.set(path);
}

/// What the environment asks of the minute.
#[derive(Debug, PartialEq, Eq)]
enum Csv {
    /// Unset: the minute does not run.
    None,
    /// `=0`: the log line, no file.
    Log,
    /// `=<path>`, or `=1`/`on` the default: the rows to a file.
    File(PathBuf),
}

/// The environment's decision about the CSV, from `MANGROVE_MEMORY_CSV` and
/// the default `use_memory_path` set.
fn csv(env: Option<&std::ffi::OsStr>, default: Option<&Path>) -> Csv {
    match env {
        None => Csv::None,
        Some(v) if v == "0" => Csv::Log,
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") => Csv::File(
            default
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("mangrove-memory.csv")),
        ),
        Some(v) => Csv::File(PathBuf::from(v)),
    }
}

/// Starts the sampler, from the host's creation: every 30 s a pass, every
/// other pass the memory minute. Unset, no thread and nothing changes.
pub fn start() {
    if csv(
        std::env::var_os("MANGROVE_MEMORY_CSV").as_deref(),
        MEMORY_PATH.get().map(PathBuf::as_path),
    ) == Csv::None
    {
        return;
    }
    // The thread lives with the process, as the release thread does.
    let _ = std::thread::Builder::new()
        .name("mangrove-memory".into())
        .spawn(|| {
            let mut passes = 0u64;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(30));
                passes += 1;
                if passes.is_multiple_of(2) {
                    minute();
                }
            }
        });
}

/// The memory minute's columns, in megabytes unless named otherwise
/// (`mac_pressure`: 0 normal, 1 warn, 2 critical, 3 the kernel did not say).
const COLUMNS: &str = "unix_s,frame,\
proc_private,proc_peak_private,proc_working_set,sys_avail_phys,sys_commit,sys_commit_limit,\
vram_budget,vram_used,sysmem_gpu_budget,sysmem_gpu_used,mac_pressure,\
rust_heap,d3d12_upload,d3d12_readback,d3d12_shared,sysmem_gpu_untracked,unattributed_private,\
preludes_made,alloc_renewed,prelude_alloc_renewed,prelude_pool_alive,prelude_pool_made,\\\
evictions,evicted_mb,remade,remade_soon,evicting,slots_parked,slots_unparked";

/// The two derived counts: what the system counts of the process's memory
/// shared with the card beyond our buffers, and the private memory no
/// category names. Both saturate: never below what our own buffers and the
/// Rust heap name.
fn derived(private: u64, heap: u64, buffers: u64, sysmem_used: u64) -> (u64, u64) {
    let untracked = sysmem_used.saturating_sub(buffers);
    let unattributed = private.saturating_sub(heap + buffers);
    (untracked, unattributed)
}

/// Once a minute, from the sampler's thread: one row of the memory
/// breakdown into the memory CSV, and the same in two log lines (our
/// buffers by call site, then the breakdown).
fn minute() {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
        PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mb = |v: u64| v >> 20;
    // Our CPU-visible D3D12 buffers alive, by the code that asked for them.
    let sites: Vec<String> = crate::memtel::by_site()
        .iter()
        .take(14)
        .map(|(s, b, n)| format!("{s} {} MB/{n}", b >> 20))
        .collect();
    if !sites.is_empty() {
        tracing::info!("memory minute: our buffers by site: {}", sites.join(", "));
    }
    let mut c = PROCESS_MEMORY_COUNTERS_EX {
        cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure (the extended form, as
    // `cb` says).
    unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&raw mut c).cast::<PROCESS_MEMORY_COUNTERS>(),
            c.cb,
        )
    };
    let mut p = PERFORMANCE_INFORMATION {
        cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure.
    unsafe { K32GetPerformanceInfo(&mut p, p.cb) };
    let page = p.PageSize as u64;
    // [(use, budget)]: the card's segment (local), then the system memory
    // the GPU reads (non-local), as the system's memory manager sees them.
    let card = crate::host::video_memory_bytes().unwrap_or([(0, 0), (0, 0)]);
    let ev = crate::resource::evictions_for_minute();
    let pk = crate::descriptor::host::parking_for_minute();
    let heap = mangrove_core::heapcount::sample();
    let d3d = crate::memtel::alive();
    let pressure = match crate::mac_pressure::now() {
        Some(crate::mac_pressure::Pressure::Normal) => 0,
        Some(crate::mac_pressure::Pressure::Warn) => 1,
        Some(crate::mac_pressure::Pressure::Critical) => 2,
        None => 3,
    };
    // Our CPU-visible buffers are all of them in the PC's memory (the
    // readback heap included), so all three are subtracted from the shared
    // count.
    let buffers = d3d[0] + d3d[1] + d3d[2];
    let (untracked, unattributed) = derived(c.PrivateUsage as u64, heap, buffers, card[1].0);
    let row: Vec<u64> = vec![
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        crate::frame::current(),
        mb(c.PrivateUsage as u64),
        mb(c.PeakPagefileUsage as u64),
        mb(c.WorkingSetSize as u64),
        mb(p.PhysicalAvailable as u64 * page),
        mb(p.CommitTotal as u64 * page),
        mb(p.CommitLimit as u64 * page),
        mb(card[0].1),
        mb(card[0].0),
        mb(card[1].1),
        mb(card[1].0),
        pressure,
        mb(heap),
        mb(d3d[0]),
        mb(d3d[1]),
        mb(d3d[2]),
        mb(untracked),
        mb(unattributed),
        crate::host::PRELUDES_MADE.load(std::sync::atomic::Ordering::Relaxed),
        crate::host::ALLOCATOR_TRIMS[0].load(std::sync::atomic::Ordering::Relaxed),
        crate::host::ALLOCATOR_TRIMS[1].load(std::sync::atomic::Ordering::Relaxed),
        crate::host::PRELUDE_POOL_STATS[0].load(std::sync::atomic::Ordering::Relaxed),
        crate::host::PRELUDE_POOL_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
        ev[0],
        mb(ev[1]),
        ev[2],
        ev[3],
        ev[4],
        pk[0],
        pk[1],
    ];
    tracing::info!(
        "memory minute: private {} MB (peak {} MB), working set {} MB, PC free {} MB, system commit {} of {} MB; \
         card {} of {} MB, shared with the card {} MB; the kernel says memory pressure {}; \
         rust heap {} MB; our D3D12 buffers {} MB upload + {} MB readback + {} MB shared; \
         not ours in the shared count {} MB; unattributed private {} MB; \
         preludes made {}; allocators renewed {} (+ {} in preludes); the prelude pool holds {} of {} made; \
         host textures given up {} ({} MB), made again {} ({} within {} frames); the capped sweep evicting {}; slots parked {}; brought back {};",
        row[2],
        row[3],
        row[4],
        row[5],
        row[6],
        row[7],
        row[9],
        row[8],
        row[11],
        pressure,
        row[13],
        row[14],
        row[15],
        row[16],
        row[17],
        row[18],
        row[19],
        row[20],
        row[21],
        row[22],
        row[23],
        row[24],
        row[25],
        row[26],
        row[27],
        crate::resource::SOON_FRAMES,
        row[28],
        pk[0],
        pk[1],
    );
    write_row(&row);
}

/// Appends `row` to the memory CSV, made with a header (the switches the run
/// was started with, then [`COLUMNS`]) on the first row.
fn write_row(row: &[u64]) {
    use std::io::Write;
    static FILE: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);
    let path = match csv(
        std::env::var_os("MANGROVE_MEMORY_CSV").as_deref(),
        MEMORY_PATH.get().map(PathBuf::as_path),
    ) {
        Csv::None | Csv::Log => return,
        Csv::File(path) => path,
    };
    let mut file = FILE.lock().unwrap_or_else(|e| e.into_inner());
    if file.is_none() {
        let Ok(mut made) = std::fs::File::create(&path) else {
            tracing::warn!(path = %path.display(), "memory minute: the CSV could not be made");
            return;
        };
        let mut switches: Vec<String> = std::env::vars()
            .filter(|(k, _)| k.starts_with("MANGROVE_"))
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        switches.sort();
        let _ = writeln!(made, "# switches: {}", switches.join(" "));
        let _ = writeln!(made, "{COLUMNS}");
        tracing::info!(path = %path.display(), "memory minute: a row a minute");
        *file = Some(made);
    }
    if let Some(f) = file.as_mut() {
        let text: Vec<String> = row.iter().map(u64::to_string).collect();
        let _ = writeln!(f, "{}", text.join(","));
        let _ = f.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The environment's decision: unset, no minute; `=0`, the log line
    /// only; `=1`/`on`, the default; anything else, that path.
    #[test]
    fn the_environment_decides_what_the_minute_writes() {
        use std::ffi::OsStr;
        let default = Some(Path::new("/cache/memory.csv"));
        assert_eq!(csv(None, default), Csv::None);
        assert_eq!(csv(Some(OsStr::new("0")), default), Csv::Log);
        assert_eq!(
            csv(Some(OsStr::new("1")), default),
            Csv::File(PathBuf::from("/cache/memory.csv"))
        );
        assert_eq!(
            csv(Some(OsStr::new("on")), default),
            Csv::File(PathBuf::from("/cache/memory.csv"))
        );
        assert_eq!(
            csv(Some(OsStr::new("/tmp/x.csv")), default),
            Csv::File(PathBuf::from("/tmp/x.csv"))
        );
        // Without a default, `1` falls back to the temp dir.
        assert!(matches!(csv(Some(OsStr::new("1")), None), Csv::File(_)));
    }

    /// The derived counts saturate: the shared count and the private memory
    /// never go below what our own buffers and the Rust heap name.
    #[test]
    fn the_derived_counts_saturate() {
        assert_eq!(derived(1000, 100, 300, 800), (500, 600));
        assert_eq!(
            derived(100, 300, 300, 100),
            (0, 0),
            "saturating, not wrapping"
        );
        assert_eq!(derived(0, 0, 0, 0), (0, 0));
    }
}
