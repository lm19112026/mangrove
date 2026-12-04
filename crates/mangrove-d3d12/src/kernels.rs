//! Our own Metal kernels (`build.rs`: presentation's `present_convert`, the
//! `ExecuteIndirect` count, heap patches and translations, views). Their
//! library is the metallib `build.rs` compiled where Apple's Metal compiler
//! was (`mangrove_present_kernel`), else their source compiled at run time
//! by mangrovemsc (`newLibraryWithSource:`), which needs no Xcode (#1016).
//! `MANGROVE_D3D12_KERNELS=source` takes the source even with a metallib.

use super::*;

/// The kernels' source, as `build.rs` wrote it.
static SOURCE: &str = concat!(
    include_str!(concat!(env!("OUT_DIR"), "/present.metal")),
    "\0"
);

/// The kernels compiled by `build.rs`.
#[cfg(mangrove_present_kernel)]
static METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/present.metallib"));

/// The kernels' library, made once, or why there is none.
pub(crate) fn library() -> Result<Handle, &'static str> {
    static LIBRARY: OnceLock<Result<Handle, String>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            let gpu = gpu().ok_or("no Metal device")?;
            let from_source = std::env::var("MANGROVE_D3D12_KERNELS").is_ok_and(|v| v == "source");
            #[cfg(mangrove_present_kernel)]
            if !from_source {
                return gpu
                    .wm
                    .library(gpu.device, METALLIB)
                    .map_err(|e| e.to_string());
            }
            let _ = from_source;
            let msc = gpu.msc.ok_or("no mangrovemsc to compile them")?;
            let source = std::ffi::CStr::from_bytes_with_nul(SOURCE.as_bytes())
                .map_err(|_| "a NUL inside their source")?;
            msc.library_from_source(gpu.device, source)
        })
        .as_ref()
        .copied()
        .map_err(String::as_str)
}

/// The pipeline of our kernel `name`, or `None` (and why, once per kernel,
/// on stderr).
pub(crate) fn pipeline(gpu: &Gpu, name: &'static std::ffi::CStr) -> Option<Handle> {
    let made = library().and_then(|library| gpu.wm.compute_pipeline_in(gpu.device, library, name));
    made.inspect_err(|e| eprintln!("mangrove-d3d12: {name:?}: {e}"))
        .ok()
}
