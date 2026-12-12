//! Finding the GPU work that faults or hangs (#221: GTA's page faults and
//! hangs restart the GPU, which makes the whole display flicker). With
//! `MANGROVE_D3D12_GPU_DEBUG` on (the default; `0` turns it off), every
//! command buffer records its encoders' execution status, dispatches, passes
//! and copies are labelled with a running number and what they run, and
//! every draw is a debug group naming its pipeline, vertex and index buffers
//! and root views with the buffers their addresses fall in. A failed command
//! buffer then reports which encoder faulted and the draw it was in.
//! Pipelines are logged as they are made, by the DXIL digests of their
//! stages, so the next line of Mangrove's log names their shaders.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// Whether GPU work is labelled and command buffers record encoder status.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_D3D12_GPU_DEBUG").map_or(true, |v| v != "0"))
}

/// mangrovemsc, where labelling is on and it can.
pub(crate) fn msc(gpu: &Gpu) -> Option<&'static Msc> {
    gpu.msc.filter(|_| on())
}

/// mangrovemsc for command buffers that report their encoders' execution
/// status ([`msc`], or `MANGROVE_FAULT_TRACE` with batching as it is): only
/// for making command buffers and reading their errors, nothing else.
pub(crate) fn status_msc(gpu: &Gpu) -> Option<&'static Msc> {
    gpu.msc
        .filter(|_| on() || mangrove_metal::va_ledger::tracing())
}

/// With `MANGROVE_D3D12_DUMP` naming a folder, each shader converted for a
/// pipeline is written there by its digest ([`digest`]): `<digest>.in` as
/// the pipeline was given it (DXIL, or shader model 5 bytecode, which
/// mangrovemsc converts to DXIL first), `<digest>.metallib` and
/// `<digest>.json` (the converter's reflection), to look at outside the
/// game (`xcrun metal-objdump -d <digest>.metallib` shows its AIR).
pub(crate) fn dump(input: &[u8], converted: &mangrove_metal::Converted) {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| std::env::var_os("MANGROVE_D3D12_DUMP").map(Into::into))
    else {
        return;
    };
    let name = digest(input);
    let _ = std::fs::write(dir.join(format!("{name}.in")), input);
    let _ = std::fs::write(dir.join(format!("{name}.metallib")), &converted.metallib);
    let _ = std::fs::write(dir.join(format!("{name}.json")), &converted.reflection);
}

/// The next number of GPU work.
pub(crate) fn next() -> u64 {
    static N: AtomicU64 = AtomicU64::new(1);
    N.fetch_add(1, Ordering::Relaxed)
}

/// The first 8 bytes of a DXIL container's digest, in hex.
pub(crate) fn digest(dxil: &[u8]) -> String {
    dxil.get(4..12)
        .unwrap_or_default()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `va` and the live buffer it falls in: `0x…(+offset of length)`, or that
/// it falls in none.
pub(crate) fn place(va: u64) -> String {
    let buffers = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    match buffers.range(..=va).next_back() {
        Some((&start, &(len, _))) if va < start + len.max(1) => {
            format!("{va:#x}(+{:#x} of {len:#x})", va - start)
        }
        _ => format!("{va:#x}(in no buffer)"),
    }
}

/// The root views in `roots`, with where their addresses fall.
pub(crate) fn roots(roots: &exec::Roots) -> String {
    let mut out = Vec::new();
    roots.for_each(|param, r| {
        if let exec::RootRef::Va(va) = r {
            out.push(format!("r{param}={}", place(va)));
        }
    });
    out.join(" ")
}

/// Whether a failure report is GPU recovery discarding innocent work.
pub(crate) fn victim(report: &str) -> bool {
    report.contains("InnocentVictim")
}

/// The root constants in `roots`, by parameter.
pub(crate) fn constants(roots: &exec::Roots) -> String {
    let mut out = Vec::new();
    roots.for_each(|param, r| {
        if let exec::RootRef::Constants(v) = r {
            out.push(format!("c{param}={v:x?}"));
        }
    });
    out.join(" ")
}

/// The buffer entries (raw, structured and typed) of the descriptor heap
/// `slots` that do not lie inside a live buffer: their address falls in
/// none (stale or never written), or their bytes run past its end. How
/// many, and the first few as `slot:address+bytes`.
pub(crate) fn stray_entries(slots: &Slots) -> String {
    // SAFETY: the heap's entries, `count` of them from `cpu`, live while the
    // heap is bound; read only.
    let entries = unsafe {
        std::slice::from_raw_parts(
            slots.cpu as *const mangrove_metal::DescriptorEntry,
            slots.count,
        )
    };
    let buffers = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let inside = |va: u64, len: u64| {
        buffers
            .range(..=va)
            .next_back()
            .is_some_and(|(&start, &(have, _))| va + len <= start + have.max(1))
    };
    let (mut n, mut first) = (0usize, Vec::new());
    for (slot, e) in entries.iter().enumerate() {
        // A typed buffer's entry has its address and the typed bit; a
        // texture's has no address, a sampler's only in a sampler heap.
        let typed = e.metadata >> 63 != 0;
        let raw = e.texture_view_id == 0;
        let len = e.metadata & 0xffff_ffff;
        if e.gpu_va != 0 && (raw || typed) && !inside(e.gpu_va, len) {
            n += 1;
            if first.len() < 8 {
                first.push(format!(
                    "{slot}:{:#x}+{len:#x}{}",
                    e.gpu_va,
                    if typed { " typed" } else { "" }
                ));
            }
        }
    }
    format!(
        "{n} of {} heap buffer entries outside a live buffer {first:?}",
        slots.count
    )
}

/// With `MANGROVE_D3D12_SERIAL=1`, one list runs at a time across all queues
/// (`ExecuteCommandLists` holds this), so the command buffer in flight when
/// the GPU restarts is the one that made it restart, even where Metal names
/// it only a victim.
pub(crate) fn serial() -> Option<std::sync::MutexGuard<'static, ()>> {
    static ONE: Mutex<()> = Mutex::new(());
    serial_on().then(|| ONE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether one list runs at a time (`MANGROVE_D3D12_SERIAL=1`, [`serial`]).
pub(crate) fn serial_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_D3D12_SERIAL").is_ok_and(|v| v == "1"))
}

/// Whether work of `kind` (`dispatch`, `draw`, `indexed`, `mesh`) is left
/// out: `MANGROVE_D3D12_SKIP` lists the kinds, comma-separated, to find
/// which kind of work restarts the GPU by leaving each out in turn.
pub(crate) fn skip(kind: &'static str) -> bool {
    static SKIP: OnceLock<Vec<String>> = OnceLock::new();
    let skip = SKIP.get_or_init(|| {
        let kinds: Vec<String> = std::env::var("MANGROVE_D3D12_SKIP")
            .unwrap_or_default()
            .split(',')
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .collect();
        if !kinds.is_empty() {
            eprintln!("mangrove-d3d12: MANGROVE_D3D12_SKIP leaves out {kinds:?}");
        }
        kinds
    });
    skip.iter().any(|k| k == kind)
}

/// The heap entries a Mangrove shader most likely reached: its tables start
/// at slot `constant / 32` (Mangrove's user data holds a table's heap
/// address, 32 bytes a slot), so for each non-zero root constant, the four
/// entries from there, each with where its address falls.
pub(crate) fn entries_near(slots: &Slots, roots: &exec::Roots) -> String {
    // SAFETY: as in `stray_entries`.
    let entries = unsafe {
        std::slice::from_raw_parts(
            slots.cpu as *const mangrove_metal::DescriptorEntry,
            slots.count,
        )
    };
    let mut out = Vec::new();
    roots.for_each(|_, r| {
        let exec::RootRef::Constants(words) = r else {
            return;
        };
        for &w in words.iter().filter(|&&w| w != 0) {
            let base = (w / 32) as usize;
            if base + 4 > entries.len() || out.len() >= 8 {
                continue;
            }
            let shown: Vec<String> = entries[base..base + 4]
                .iter()
                .map(|e| {
                    if e.gpu_va == 0 {
                        format!("tex {:#x}", e.texture_view_id)
                    } else {
                        format!(
                            "{}+{:#x}{}",
                            place(e.gpu_va),
                            e.metadata & 0xffff_ffff,
                            if e.metadata >> 63 != 0 { " typed" } else { "" }
                        )
                    }
                })
                .collect();
            out.push(format!("slots {base}..: [{}]", shown.join(", ")));
        }
    });
    out.join("; ")
}
