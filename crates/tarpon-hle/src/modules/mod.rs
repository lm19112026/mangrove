//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `tarpon census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `thread` (TLS callbacks for title threads), `xaudio2`.

#[cfg(windows)]
pub mod apu;
pub mod audio;
pub mod bink;
#[cfg(windows)]
pub mod crt;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(windows)]
pub mod dstorage;
#[cfg(windows)]
pub mod fidelityfx;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
pub mod gameinput_script;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
pub mod mp;
#[cfg(windows)]
pub mod net;
pub mod read_stats;
pub mod rpcrt4;
pub mod rt_metal;
pub mod rt_metal_build;
pub mod speech;
pub mod storage;
#[cfg(windows)]
pub mod title_poll;
#[cfg(windows)]
pub mod wait_hooks;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use std::sync::{Mutex, MutexGuard};

use crate::HleModule;

/// Locks `mutex`, taking the data even if a thread panicked holding it.
pub(crate) fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn all() -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    #[cfg(windows)]
    all.push(apu::module());
    #[cfg(windows)]
    all.push(audio::silent::module());
    #[cfg(windows)]
    all.push(media::module());
    #[cfg(windows)]
    all.push(dstorage::module());
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(windows)]
    all.push(lifecycle::module());
    #[cfg(windows)]
    all.push(net::module());
    all.push(rpcrt4::module());
    #[cfg(windows)]
    all.push(xmem::module());
    #[cfg(windows)]
    all.push(xmem::virtual_free_module());
    #[cfg(windows)]
    all.push(xsystem::module());
    // `TARPON_WAIT_SITES=1|spin`: the title's blocking calls are timed.
    #[cfg(windows)]
    if crate::wait_sites::enabled() {
        all.push(wait_hooks::module());
    }
    // `TARPON_DESCRIPTOR_STORES`: the title's memcpy, memmove and memset
    // mark the slots of the adopted descriptor heap they write.
    #[cfg(windows)]
    if crt::enabled() {
        all.push(crt::module());
    }
    #[cfg(windows)]
    if fidelityfx::serving() {
        all.push(fidelityfx::module());
    }
    // `TARPON_MWAITX_WAKE=1` (with `TARPON_PATCH_AMD`): the patched fence
    // waits sleep until a fence value is written.
    #[cfg(windows)]
    if tarpon_loader::amd::wake_mode() || title_poll::wanted() {
        tarpon_gpu::fence::on_moved(tarpon_loader::amd::fence_moved);
    }
    // `TARPON_TITLE_WAITS=1`: the frame report takes the title's waits from the loader.
    #[cfg(windows)]
    if tarpon_loader::amd::title_waits_on() {
        tarpon_gpu::title_waits::set_source(title_waits_snapshot);
    }
    all
}

/// The loader's patched waits since the last call, for `TARPON_TITLE_WAITS=1`.
#[cfg(windows)]
fn title_waits_snapshot() -> tarpon_gpu::title_waits::Snapshot {
    let book = tarpon_loader::amd::take_waits();
    let (events, dropped) = tarpon_loader::amd::take_wait_events();
    tarpon_gpu::title_waits::Snapshot {
        book,
        events: events
            .into_iter()
            .map(|e| tarpon_gpu::title_waits::WaitEvent {
                tid: e.tid,
                line: e.line,
                target: e.target,
                start: e.start,
                end: e.end,
                woken: e.woken,
                kind: e.kind,
            })
            .collect(),
        dropped,
    }
}
