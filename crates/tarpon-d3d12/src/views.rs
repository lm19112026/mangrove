//! Views: each a converter descriptor entry written at its CPU handle, and
//! the Metal resource it names noted beside the heap, for the resources a
//! dispatch must make resident.

use super::*;
use tarpon_metal::DescriptorEntry;

/// Writes `entry` at the CPU handle `at`, naming `resource`.
pub(crate) fn write(at: usize, entry: DescriptorEntry, resource: Handle) {
    if at == 0 {
        return;
    }
    if trace_on() {
        eprintln!(
            "tarpon-d3d12 trace: view at {at:#x}: {:#x} {:#x} {:#x}, resource {resource:#x}",
            entry.gpu_va, entry.texture_view_id, entry.metadata
        );
    }
    // SAFETY: a CPU descriptor handle the caller got from one of our heaps.
    let put = || unsafe { (at as *mut DescriptorEntry).write_unaligned(entry) };
    // `TARPON_D3D12_NAMED_BARRIERS`: shaders may reach it through a heap.
    note_viewed(resource);
    match slot_of(at) {
        Some((slots, i)) => {
            slots.written(i, 1, put);
            slots.resources.set(i, resource);
        }
        None => put(),
    }
}

/// Bytes of one element of a buffer view in `format` (raw and structured
/// views say theirs).
fn element(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> u64 {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match format {
        DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R32G32B32A32_UINT
        | DXGI_FORMAT_R32G32B32A32_SINT => 16,
        DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UINT => 8,
        DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R16_SINT => 2,
        DXGI_FORMAT_R8_UINT | DXGI_FORMAT_R8_UNORM => 1,
        _ => 4,
    }
}

/// A buffer view over `r` from `first` for `count` elements of `stride`
/// bytes (or of the format's size), cut to the elements that lie in `r`
/// ([`within`]).
fn buffer_view(
    r: &Resource,
    first: u64,
    count: u32,
    stride: u32,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    raw: bool,
) -> (DescriptorEntry, Handle) {
    // A typed view: the converter reads it through a texture-buffer view,
    // whose elements are the format's (as `typed_buffer` counts them).
    if !raw && stride == 0 && format != windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN
    {
        let elem = formats::of(format).map_or_else(|| element(format), |f| u64::from(f.bytes));
        let count = within(r, first, count, elem);
        return textures::typed_buffer(r, format, first * elem, count);
    }
    let size = if raw {
        4
    } else if stride != 0 {
        u64::from(stride)
    } else {
        element(format)
    };
    let count = within(r, first, count, size);
    (
        DescriptorEntry::buffer(r.gpu + first * size, count * size),
        r.buffer,
    )
}

/// How many of `count` elements of `elem` bytes from element `first` lie
/// in `r`. D3D12 wants a buffer view inside its resource. Here the bytes
/// past a resource are other memory or none (each resource is a Metal
/// buffer of its own, and one over title memory ends where that memory
/// does), and the converter's bounds checks, which go by the entry's size,
/// and a texture-buffer view as long as the view would let shaders reach
/// them. A view cut short is reported (the first ones, then every 1,000th).
fn within(r: &Resource, first: u64, count: u32, elem: u64) -> u64 {
    let start = first.saturating_mul(elem);
    let have = r.desc.Width.saturating_sub(start) / elem.max(1);
    let n = u64::from(count).min(have);
    if n < u64::from(count) {
        static CUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let k = CUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if k < 16 || k.is_multiple_of(1000) {
            eprintln!(
                "tarpon-d3d12: a buffer view cut to its resource ({} so far): {count} elements of {elem} bytes from element {first} of a {:#x}-byte buffer at {:#x}, kept {n}",
                k + 1,
                r.desc.Width,
                r.gpu
            );
        }
    }
    n
}

pub(crate) fn srv(
    resource: Option<&ID3D12Resource>,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    at: usize,
) {
    // A ray-tracing acceleration structure view has no resource: its location
    // is what the ray-query path (`tarpon-shader`'s `rtlower`) gives it, the
    // address of the header that names the Metal structure (`RtParams`'s
    // `header_va`), which the converter's shaders read through the entry.
    if let Some(d) = desc
        && d.ViewDimension == windows::Win32::Graphics::Direct3D12::D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
    {
        // SAFETY: the union member the dimension names.
        let location = unsafe { d.Anonymous.RaytracingAccelerationStructure.Location };
        // (diagnostic) the first locations the title binds, for comparing with the structures built there: a walk's
        // base register is this address >> 8.
        {
            use std::sync::{Mutex, OnceLock};
            static SEEN: OnceLock<Mutex<std::collections::HashSet<u64>>> = OnceLock::new();
            let mut seen = SEEN.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 64 && seen.insert(location) {
                eprintln!(
                    "tarpon-d3d12: acceleration structure view at {location:#x} (a walk's key {:#x})",
                    (location >> 8) as u32
                );
            }
        }
        return write(
            at,
            DescriptorEntry {
                gpu_va: location,
                texture_view_id: 0,
                metadata: 0,
            },
            0,
        );
    }
    let Some(r) = resource::of(resource) else {
        return write(at, DescriptorEntry::default(), 0);
    };
    match desc {
        Some(d) if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER => {
            // SAFETY: the union member the dimension names.
            let b = unsafe { d.Anonymous.Buffer };
            let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
            let (entry, res) = buffer_view(
                r,
                b.FirstElement,
                b.NumElements,
                b.StructureByteStride,
                d.Format,
                raw,
            );
            write(at, entry, res);
        }
        None if r.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => {
            write(at, DescriptorEntry::buffer(r.gpu, r.desc.Width), r.buffer);
        }
        _ => write(at, textures::srv(r, desc), r.texture),
    }
}

pub(crate) fn uav(
    resource: Option<&ID3D12Resource>,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    at: usize,
) {
    let Some(r) = resource::of(resource) else {
        return write(at, DescriptorEntry::default(), 0);
    };
    match desc {
        Some(d) if d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER => {
            // SAFETY: the union member the dimension names.
            let b = unsafe { d.Anonymous.Buffer };
            let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
            let (entry, res) = buffer_view(
                r,
                b.FirstElement,
                b.NumElements,
                b.StructureByteStride,
                d.Format,
                raw,
            );
            write(at, entry, res);
        }
        None if r.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => {
            write(at, DescriptorEntry::buffer(r.gpu, r.desc.Width), r.buffer);
        }
        _ => write(at, textures::uav(r, desc), r.texture),
    }
}

/// Copies runs of descriptors (`dst`, `src`, `n` each) in order, as
/// [`copy`] of each, with the heaps they lie in looked up once for all and
/// each heap's resources locked once a run of runs in it: a host heap
/// sync copies thousands of single descriptors in one `CopyDescriptors`
/// (from its templates and null views), each of which took the heaps' lock
/// twice, both heaps' resource locks and an allocation (`TARPON_HOST=metal`:
/// 4.5 ms of a world frame's heap syncs). Runs whose sources lie in a heap
/// that runs write are copied one at a time, in order, as before.
pub(crate) fn copy_all(runs: &[(usize, usize, usize)]) {
    let filtered: std::borrow::Cow<'_, [(usize, usize, usize)]> = if runs
        .iter()
        .all(|&(dst, src, n)| dst != 0 && src != 0 && n != 0)
    {
        std::borrow::Cow::Borrowed(runs)
    } else {
        std::borrow::Cow::Owned(
            runs.iter()
                .copied()
                .filter(|&(dst, src, n)| dst != 0 && src != 0 && n != 0)
                .collect(),
        )
    };
    let runs: &[(usize, usize, usize)] = &filtered;
    if runs.len() < 2 {
        for &(dst, src, n) in runs {
            copy(dst, src, n);
        }
        return;
    }
    let heaps: Vec<&'static Slots> = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // The heap a run's handle lies in: most often the last one's.
    let inside = |s: &Slots, ptr: usize| ptr >= s.cpu && ptr < s.cpu + s.count * ENTRY;
    let find = |last: &mut Option<&'static Slots>, ptr: usize| {
        let s = match *last {
            Some(s) if inside(s, ptr) => s,
            _ => *heaps.iter().find(|s| inside(s, ptr))?,
        };
        *last = Some(s);
        Some((s, (ptr - s.cpu) / ENTRY))
    };
    let (mut last_src, mut last_dst) = (None, None);
    type Ends = (
        Option<(&'static Slots, usize)>,
        Option<(&'static Slots, usize)>,
    );
    let at: Vec<Ends> = runs
        .iter()
        .map(|&(dst, src, _)| (find(&mut last_src, src), find(&mut last_dst, dst)))
        .collect();
    // A source in a heap written here: in order, one at a time. (The heaps
    // written, a few, told apart first: a heap sync's call has hundreds of
    // runs.)
    let mut written: Vec<&'static Slots> = Vec::new();
    for (_, to) in &at {
        if let Some((t, _)) = to
            && !written.iter().any(|w| std::ptr::eq(*w, *t))
        {
            written.push(t);
        }
    }
    if at
        .iter()
        .any(|(from, _)| from.is_some_and(|(f, _)| written.iter().any(|w| std::ptr::eq(*w, f))))
    {
        for &(dst, src, n) in runs {
            copy(dst, src, n);
        }
        return;
    }
    // A heap written in GPU order is held while its runs are written (the
    // runs of one call most often write one heap).
    let mut dirty: Option<(
        &'static Slots,
        std::sync::MutexGuard<'static, patches::Dirty>,
    )> = None;
    for (&(dst, src, n), (_, to)) in runs.iter().zip(&at) {
        if trace_on() {
            eprintln!("tarpon-d3d12 trace: copy {n} descriptors {src:#x} -> {dst:#x}");
        }
        let patched = (*to).filter(|(t, _)| t.patched.is_some());
        if let Some((t, _)) = patched
            && !dirty.as_ref().is_some_and(|(h, _)| std::ptr::eq(*h, t))
        {
            drop(dirty.take());
            dirty = t.patched.as_ref().map(|p| (t, p.lock()));
        }
        // SAFETY: handles of our heaps with room for `n` entries each, and
        // the check above guarantees source and destination heaps are disjoint.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n * ENTRY) };
        if let (Some((_, j)), Some((_, d))) = (patched, dirty.as_mut()) {
            d.mark(j, n);
        }
    }
    drop(dirty);
    // What the sources view, put down beside the copies. No source lies in
    // a heap written here (else the runs went one at a time above), so each
    // run's are read and written in place, without a list of them all and
    // one of each run's (a host heap sync's copy is thousands of runs of
    // one descriptor).
    for (&(_, _, n), (from, to)) in runs.iter().zip(&at) {
        if let (Some((f, i)), Some((t, j))) = (from, to) {
            for k in 0..n {
                t.resources.set(j + k, f.resources.get(i + k));
            }
        }
    }
}

/// Copies `n` descriptors from the CPU handle `src` to `dst`.
pub(crate) fn copy(dst: usize, src: usize, n: usize) {
    if dst == 0 || src == 0 || n == 0 {
        return;
    }
    if trace_on() {
        eprintln!("tarpon-d3d12 trace: copy {n} descriptors {src:#x} -> {dst:#x}");
    }
    // SAFETY: handles of our heaps with room for `n` entries each.
    let put = || unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, n * ENTRY) };
    let (from, to) = (slot_of(src), slot_of(dst));
    match (from, to) {
        // Within a heap a translation wrote: made again on the GPU.
        (Some((f, i)), Some((t, j))) if std::ptr::eq(f, t) => t.copied_within(j, i, n, put),
        (_, Some((t, j))) => t.written(j, n, put),
        _ => put(),
    }
    if let (Some((from, i)), Some((to, j))) = (from, to) {
        let moved: Vec<Handle> = from.resources.range(i, n);
        for (k, handle) in moved.into_iter().enumerate() {
            to.resources.set(j + k, handle);
        }
    }
}

/// A render target or depth-stencil view as its (CPU-only) descriptor
/// holds it: the texture to attach (a view where the format differs), its
/// level, its texture's samples and its slice, its Metal format, and its
/// size at that level.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct Target {
    pub texture: Handle,
    pub level: u8,
    /// The texture's samples (1, or 2 to 8 for a multisampled one), which a
    /// render pass and every attachment in it must agree on.
    pub samples: u8,
    pub slice: u16,
    pub format: u16,
    /// The slices from `slice` it views (an array's or a volume's), 1 or
    /// more: a clear clears them all.
    pub count: u16,
    pub width: u32,
    pub height: u32,
}

const _: () = assert!(size_of::<Target>() == ENTRY);

/// A target over `r` as `format` (the resource's own if unknown), at
/// `level`, of `count` slices from `slice` (cut to the texture's, at least
/// one); a depth target where `depth`.
pub(crate) fn target(
    r: &Resource,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    level: u32,
    slice: u32,
    count: u32,
    depth: bool,
) -> Target {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
    let format = if format == DXGI_FORMAT_UNKNOWN {
        r.desc.Format
    } else {
        format
    };
    let (texture, metal) = if depth {
        (r.texture, formats::depth(format).unwrap_or(r.format))
    } else {
        (
            textures::as_format(r, format),
            formats::of(format).map_or(r.format, |f| f.metal),
        )
    };
    Target {
        texture,
        level: level as u8,
        samples: r.desc.SampleDesc.Count.clamp(1, 255) as u8,
        slice: slice as u16,
        format: metal as u16,
        count: count.min(r.slices.saturating_sub(slice)).max(1) as u16,
        width: ((r.desc.Width as u32) >> level).max(1),
        height: (r.desc.Height >> level).max(1),
    }
}

/// Writes `t` at the CPU descriptor handle `at`.
pub(crate) fn write_target(at: usize, t: Target) {
    if at != 0 {
        // SAFETY: a CPU descriptor handle the caller got from one of our
        // heaps: an entry's worth of memory.
        unsafe { (at as *mut Target).write_unaligned(t) };
    }
}

/// The target at the CPU descriptor handle `at`, if one was written there.
pub(crate) fn read_target(at: usize) -> Option<Target> {
    if at == 0 {
        return None;
    }
    // SAFETY: as in `write_target`.
    let t = unsafe { (at as *const Target).read_unaligned() };
    (t.texture != 0).then_some(t)
}
