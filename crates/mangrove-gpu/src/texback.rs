//! GPU-to-CPU tiled texture readback (`MANGROVE_TEXTURE_BACK`, on by default
//! for the ocean's four maps).
//!
//! On unified-memory consoles, textures written by GPU shaders (compute UAVs
//! or render targets) reside directly in CPU-visible tiled memory. On a
//! discrete or translated host, GPU writes remain in the texture's host copy.
//! The title's ocean is one such texture set: its wave passes write a
//! 256x256 height map (R32_FLOAT) and displacement maps (R32G32_FLOAT), and
//! its CPU code samples them, which is what boats float on. Without the copy
//! back the CPU reads memory nothing wrote, and boats sink (#1149, #1207;
//! The xmem fork runs this module always on for that reason).
//!
//! Command lists that write 2D textures of the kinds in [`active`] copy them
//! into a host readback buffer at `HostList::close()`, and after the host GPU
//! fence completes, tile the texels back into the texture's title CPU memory
//! in the console's native tiled layout. `MANGROVE_TEXTURE_BACK=0` turns it
//! off.
//!
//! Each pending readback carries an allocation [`Ticket`] invalidated if the
//! title releases the texture, replaces the allocation with a new texture, or
//! maps, remaps or unmaps the underlying title memory range before the
//! readback lands: the ticket is the version of the mapping the list was
//! recorded against, per range (BareMetalVI's `mapped_at`). Only matching
//! allocations are invalidated; unrelated pending readbacks still land
//! cleanly. A snapshot of the title bytes that cannot read every page is
//! refused rather than written back with holes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

#[cfg(windows)]
use std::sync::atomic::AtomicU64;
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

#[cfg(windows)]
use crate::backend::{HostTextures, TextureCopyLocation, TextureFootprint};
#[cfg(windows)]
use crate::object::This;

/// The ocean's four compute-written maps, `(width, height, dxgi_format)`:
/// the 256x256 R32_FLOAT height map, the 256x256 and 64x64 R32G32_FLOAT
/// displacement maps and the 128x128 R16G16_UINT map. Found by the Windows
/// line's CPU read watch; BareMetalVI and the xmem fork copy the same four.
const WATER: [(u64, u32, u32); 4] = [(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)];

/// The phone camera's photo target: a 960x536 linear RGBA8 render target
/// whose title memory the title's CPU encodes into the gallery JPEG
/// (the xmem fork #202). Only with `MANGROVE_TEXTURE_BACK=1,photo`.
const PHOTO: (u64, u32, u32) = (960, 536, 28);

/// What `MANGROVE_TEXTURE_BACK` copies back.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Spec {
    /// Textures of these kinds, written by shaders or drawn into.
    kinds: Vec<(u64, u32, u32)>,
    /// The phone camera's photo target ([`PHOTO`]), when it is a linear
    /// render target ([`render_target_wanted`]).
    photo: bool,
}

/// Parses `MANGROVE_TEXTURE_BACK` (`None`: unset). Unset, `1` or `water`: the
/// ocean's four maps ([`WATER`]). `0` or empty: nothing. Otherwise a comma
/// list of `water`, `photo` ([`PHOTO`]) and `<width>x<height>f<format>`.
pub(crate) fn parse_spec(value: Option<&str>) -> Spec {
    let Some(value) = value.map(str::trim) else {
        return Spec {
            kinds: WATER.to_vec(),
            photo: false,
        };
    };
    let mut spec = Spec::default();
    if value == "0" {
        return spec;
    }
    for entry in value.split(',').map(str::trim) {
        match entry {
            "1" | "water" => spec.kinds.extend(WATER),
            "photo" => spec.photo = true,
            _ => {
                let kind = entry.split_once('f').and_then(|(size, format)| {
                    let (w, h) = size.split_once('x')?;
                    Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
                });
                spec.kinds.extend(kind);
            }
        }
    }
    let mut unique = Vec::with_capacity(spec.kinds.len());
    for kind in spec.kinds {
        if !unique.contains(&kind) {
            unique.push(kind);
        }
    }
    spec.kinds = unique;
    spec
}

#[cfg(test)]
static TEST_SPEC: Mutex<Option<&'static Spec>> = Mutex::new(None);
#[cfg(test)]
static TEST_SPEC_LOCK: Mutex<()> = Mutex::new(());

/// What is copied back: `MANGROVE_TEXTURE_BACK`, read once. Asked for every
/// draw target and unordered view a list binds, so it hands out a reference.
fn active() -> &'static Spec {
    #[cfg(test)]
    if let Some(overridden) = *TEST_SPEC.lock().unwrap_or_else(|e| e.into_inner()) {
        return overridden;
    }
    static SPEC: OnceLock<Spec> = OnceLock::new();
    SPEC.get_or_init(|| {
        let spec = parse_spec(std::env::var("MANGROVE_TEXTURE_BACK").ok().as_deref());
        if spec == Spec::default() {
            tracing::info!(
                "no GPU-written texture is copied back into title memory (MANGROVE_TEXTURE_BACK=0)"
            );
        } else {
            tracing::info!(
                kinds = ?spec.kinds,
                photo = spec.photo,
                "GPU-written 2D textures of these kinds are copied back into title memory (MANGROVE_TEXTURE_BACK; =0 turns it off)"
            );
        }
        spec
    })
}

/// Whether title texture `resource` matches an enabled readback kind.
#[cfg(windows)]
pub(crate) fn wanted(resource: This) -> bool {
    let spec = active();
    !spec.kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| spec.kinds.contains(&k))
}

/// Whether render target `resource`, drawn into or cleared, is the phone
/// camera's photo target with `photo` in `MANGROVE_TEXTURE_BACK`: a
/// single-sample, one-level, one-slice linear RGBA8 960x536 texture. In
/// The xmem fork's phone-gallery reproduction the saved JPEG of that size was
/// black: nothing had copied the drawn texels back.
#[cfg(windows)]
pub(crate) fn render_target_wanted(resource: This) -> bool {
    active().photo && crate::resource::linear_render_target_kind(resource) == Some(PHOTO)
}

/// The end of the title addresses the GPU's by-address directory reaches
/// (2^21 pages of 64 KiB: 128 GiB; the runtime's `TITLE_TOP_BITS`). The
/// runtime places a pool above it only when none fits below, and logs that
/// once (#218): shaders that reach memory there by address read zeros.
#[cfg(windows)]
const BY_ADDRESS_REACH: usize = 1 << 37;

/// addrlib's name of a swizzle mode (`ADDR_SW_*` without the prefix), for
/// the log.
#[cfg(windows)]
fn swizzle_name(swizzle: mangrove_formats::texture::Swizzle) -> &'static str {
    const NAMES: [&str; 28] = [
        "LINEAR",
        "SW_256B_S",
        "SW_256B_D",
        "SW_256B_R",
        "SW_4KB_Z",
        "SW_4KB_S",
        "SW_4KB_D",
        "SW_4KB_R",
        "SW_64KB_Z",
        "SW_64KB_S",
        "SW_64KB_D",
        "SW_64KB_R",
        "reserved",
        "reserved",
        "reserved",
        "reserved",
        "SW_64KB_Z_T",
        "SW_64KB_S_T",
        "SW_64KB_D_T",
        "SW_64KB_R_T",
        "SW_4KB_Z_X",
        "SW_4KB_S_X",
        "SW_4KB_D_X",
        "SW_4KB_R_X",
        "SW_64KB_Z_X",
        "SW_64KB_S_X",
        "SW_64KB_D_X",
        "SW_64KB_R_X",
    ];
    NAMES.get(swizzle.0 as usize).copied().unwrap_or("other")
}

/// The base of the host allocation holding `at` (0 if none).
#[cfg(windows)]
fn allocation_base(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if n == 0 {
        0
    } else {
        info.AllocationBase as usize
    }
}

/// Once per texture kind copied back: its swizzle mode, where its title
/// memory is, and whether that lies above the by-address reach (#218), for
/// the boat test of #1149. A mode `Layout::tile` cannot address (the XOR
/// modes) is said here too: such a texture is never copied back.
#[cfg(windows)]
fn note_kind(
    kind: (u64, u32, u32),
    layout: &mangrove_formats::texture::Layout,
    at: usize,
    end: usize,
) {
    static SEEN: Mutex<Vec<(u64, u32, u32)>> = Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.contains(&kind) {
            return;
        }
        seen.push(kind);
    }
    let swizzle = layout.desc.swizzle;
    tracing::info!(
        width = kind.0,
        height = kind.1,
        format = kind.2,
        swizzle = swizzle_name(swizzle),
        swizzle_mode = swizzle.0,
        retiles = layout.addressable(),
        at = format_args!("{at:#x}"),
        bytes = end - at,
        allocation = format_args!("{:#x}", allocation_base(at)),
        above_reach = end > BY_ADDRESS_REACH,
        "a texture kind copied back into title memory: its layout and title memory \
         (above_reach: in the allocation above the by-address reach, #218)"
    );
}

/// An outstanding readback targeting a specific title allocation `[at, end)`.
/// Resource release, replacement, or memory remap invalidates only tickets
/// matching the changed allocation.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    /// The base of the host allocation holding `at` when the ticket was
    /// made: freeing that allocation whole ([`unmapping`] with no length)
    /// drops the readback without asking the host on each free.
    #[cfg_attr(not(windows), allow(dead_code))]
    base: usize,
    valid: AtomicBool,
    landed: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    #[cfg(windows)]
    let base = allocation_base(at);
    #[cfg(not(windows))]
    let base = 0;
    let ticket = Arc::new(Ticket {
        owner,
        at,
        end,
        base,
        valid: AtomicBool::new(true),
        landed: AtomicBool::new(false),
    });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Release);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Acquire) {
        return;
    }
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| {
        let Some(ticket) = weak.upgrade() else {
            return false;
        };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

/// Invalidates pending texture readbacks owned by the released title resource.
#[cfg(any(windows, test))]
pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

/// Invalidates pending texture readbacks whose title allocation is replaced or
/// overlapped by a newly created texture at `[at, at + len)`.
#[cfg(any(windows, test))]
pub(crate) fn replaced(at: usize, len: usize) {
    if len == 0 {
        invalidate(|ticket| ticket.at == at);
    } else {
        let end = at.saturating_add(len);
        invalidate(|ticket| ticket.at == at || (at < ticket.end && ticket.at < end));
    }
}

/// Invalidates pending texture readbacks overlapping a remapped or unmapped
/// title memory region `[at, at + len)`.
#[cfg(any(windows, test))]
pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

/// Before title memory `[at, at + len)` is unmapped or freed (`len` 0: the
/// whole allocation at `at`, as `VirtualFree` with `MEM_RELEASE` frees):
/// pending readbacks into it are invalidated while it is still mapped.
/// A readback landing meanwhile holds [`TICKETS`], so this waits for it, and
/// none writes into the range once it returns: not into whatever is mapped
/// or allocated there next (BareMetalVI #339). Mappings report only once
/// they are made ([`remapped`]), and the address may be another
/// allocation's at once after a free, so this has to be told before.
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn unmapping(at: usize, len: usize) {
    if at == 0 || !TRACKING.load(Ordering::Acquire) {
        return;
    }
    if len == 0 {
        invalidate(|ticket| ticket.base == at);
    } else {
        remapped(at, len);
    }
}

/// Returns the sorted, coalesced title-memory destination ranges `[start, end)`
/// for all currently valid, unlanded texture readbacks. Async or late
/// submissions can query this to keep CPU reads/writes coherent with in-flight
/// readbacks.
#[allow(dead_code)]
pub(crate) fn pending_ranges() -> Vec<(usize, usize)> {
    if !TRACKING.load(Ordering::Acquire) {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| {
        let Some(ticket) = weak.upgrade() else {
            return false;
        };
        if ticket.valid.load(Ordering::Acquire) && !ticket.landed.load(Ordering::Acquire) {
            ranges.push((ticket.at, ticket.end));
        }
        true
    });
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

/// A texture scheduled to be copied into a readback buffer when its command
/// list closes.
#[cfg(windows)]
pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: mangrove_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

#[cfg(windows)]
impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        if let Some(kind) = crate::resource::texture_kind(resource) {
            note_kind(kind, &layout, at, end);
        }
        let copy = crate::resource::host_copy(resource)?;
        let ticket = track(resource as usize, at, end);
        Some(Self {
            copy,
            layout,
            ticket,
        })
    }

    pub(crate) fn owner(&self) -> usize {
        self.ticket.owner
    }

    pub(crate) fn is_valid(&self) -> bool {
        self.ticket.valid.load(Ordering::Acquire)
    }
}

/// Maximum number of idle readback buffers retained in the pool.
#[cfg(any(windows, test))]
const MAX_IDLE_BUFFERS: usize = 64;
/// Maximum total bytes of idle readback buffers retained in the pool (16 MiB).
#[cfg(any(windows, test))]
const MAX_IDLE_BYTES: u64 = 16 << 20;
/// Readback buffer size alignment (64 KiB, matching D3D12 default placement alignment).
#[cfg(any(windows, test))]
const READBACK_ALIGNMENT: u64 = 64 << 10;
#[cfg(windows)]
const _: () = assert!(READBACK_ALIGNMENT == D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64);

/// Rounds a readback allocation request up to [`READBACK_ALIGNMENT`].
#[cfg(any(windows, test))]
fn align_readback_bytes(bytes: u64) -> Option<u64> {
    bytes.max(1).checked_next_multiple_of(READBACK_ALIGNMENT)
}

#[cfg(any(windows, test))]
struct IdleEntry<T> {
    resource: T,
    bytes: u64,
}

/// Bounded best-fit pool of idle readback buffers.
#[cfg(any(windows, test))]
struct IdlePool<T> {
    entries: Vec<IdleEntry<T>>,
    total_bytes: u64,
}

#[cfg(any(windows, test))]
impl<T> IdlePool<T> {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
        }
    }

    /// Takes the smallest idle buffer in `[aligned, 2 * aligned]` so small
    /// readbacks never hijack idle multi-megabyte buffers.
    fn take(&mut self, aligned: u64) -> Option<(T, u64)> {
        let max_bytes = aligned.saturating_mul(2);
        let best = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.bytes >= aligned && entry.bytes <= max_bytes)
            .min_by_key(|(_, entry)| entry.bytes)
            .map(|(idx, _)| idx)?;
        let entry = self.entries.swap_remove(best);
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        Some((entry.resource, entry.bytes))
    }

    /// Stores `resource` if within count and byte caps; otherwise returns it
    /// to the caller for deferred retirement outside the pool lock.
    fn put(&mut self, resource: T, bytes: u64) -> Option<T> {
        if self.entries.len() < MAX_IDLE_BUFFERS
            && self
                .total_bytes
                .checked_add(bytes)
                .is_some_and(|next| next <= MAX_IDLE_BYTES)
        {
            self.total_bytes += bytes;
            self.entries.push(IdleEntry { resource, bytes });
            None
        } else {
            Some(resource)
        }
    }

    /// Drains all idle entries and resets tracked pool bytes to zero.
    fn drain(&mut self) -> Vec<T> {
        self.total_bytes = 0;
        self.entries.drain(..).map(|entry| entry.resource).collect()
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, u64) {
        (self.entries.len(), self.total_bytes)
    }
}

#[cfg(windows)]
static IDLE: Mutex<IdlePool<ID3D12Resource>> = Mutex::new(IdlePool::new());

/// Pooled `D3D12_HEAP_TYPE_READBACK` buffer paired with its aligned capacity.
#[cfg(windows)]
struct Readback {
    resource: ID3D12Resource,
    bytes: u64,
}

#[cfg(windows)]
impl Readback {
    /// Acquires a pooled readback buffer using bounded best-fit, or allocates
    /// a fresh 64 KiB-aligned readback buffer on a pool miss.
    fn acquire(host: &crate::host::Host, bytes: u64) -> Option<Self> {
        let aligned = align_readback_bytes(bytes)?;
        if let Some((resource, capacity)) =
            IDLE.lock().unwrap_or_else(|e| e.into_inner()).take(aligned)
        {
            return Some(Self {
                resource,
                bytes: capacity,
            });
        }
        let resource = host.read_back_buffer(aligned)?;
        Some(Self {
            resource,
            bytes: aligned,
        })
    }

    /// Returns this buffer to the idle pool if within caps, else retires it
    /// through [`crate::host::retire`] so D3DMetal `bury_lag` is respected.
    fn recycle(self) {
        let overflow = IDLE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(self.resource, self.bytes);
        if let Some(resource) = overflow {
            crate::host::retire(resource);
        }
    }

    fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }
}

/// Drains idle pooled readback buffers and retires them through
/// [`crate::host::retire_all`] so D3DMetal `bury_lag` is respected.
#[cfg(windows)]
pub(crate) fn trim_idle() {
    let evicted = IDLE.lock().unwrap_or_else(|e| e.into_inner()).drain();
    crate::host::retire_all(evicted);
}

/// Immutable D3D layout of a host texture. A pending readback can keep this
/// metadata after the texture has been released, without retaining its COM resource.
#[cfg(windows)]
pub(crate) struct Footprints {
    layouts: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    bytes: u64,
}

#[cfg(windows)]
impl Footprints {
    fn for_texture(
        host: &crate::host::Host,
        copy: &crate::resource::HostTexture,
    ) -> Option<Arc<Self>> {
        // An unrepresentable pitched range also depends only on the immutable description.
        copy.readback_footprints
            .get_or_init(|| Self::query(host, &copy.texture).map(Arc::new))
            .clone()
    }

    fn query(host: &crate::host::Host, texture: &ID3D12Resource) -> Option<Self> {
        // SAFETY: the caller holds a live host texture.
        let desc = unsafe { texture.GetDesc() };
        let mips = u32::from(desc.MipLevels.max(1));
        let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
        let n = subresources as usize;
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
        let mut rows = vec![0u32; n];
        let mut total = 0u64;
        // SAFETY: `footprints` and `rows` have `n == subresources` elements.
        unsafe {
            host.device.GetCopyableFootprints(
                &desc,
                0,
                subresources,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut total),
            );
        }
        // Ensure the readback buffer includes full row-end padding for the final
        // subresource so `Layout::tile` can read pitched slices safely.
        for (footprint, &row_count) in footprints.iter().zip(&rows) {
            let f = footprint.Footprint;
            let pitched = u64::from(f.RowPitch)
                .checked_mul(u64::from(row_count))?
                .checked_mul(u64::from(f.Depth))?;
            total = total.max(footprint.Offset.checked_add(pitched)?);
        }
        Some(Self {
            layouts: footprints,
            rows,
            mips,
            bytes: total,
        })
    }
}

/// Recorded host readback buffer and console layout metadata for one texture.
#[cfg(windows)]
pub(crate) struct Back {
    buffer: Readback,
    plan: Arc<Footprints>,
    layout: mangrove_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

#[cfg(windows)]
impl Back {
    /// Destination title-memory byte range `[start, end)`.
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }

    /// Whether the destination allocation is still valid (not released,
    /// replaced, or remapped).
    #[allow(dead_code)]
    pub(crate) fn is_valid(&self) -> bool {
        self.ticket.valid.load(Ordering::Acquire)
    }

    /// Returns the readback buffer to the idle pool (or retires it on cap
    /// overflow). Call only after the command list has finished executing and
    /// its allocator and list have been reset.
    pub(crate) fn recycle(self) {
        self.buffer.recycle();
    }

    #[cfg(test)]
    pub(crate) fn raw_resource_ptr(&self) -> usize {
        windows::core::Interface::as_raw(self.buffer.resource()) as usize
    }
}

/// Converts a placed D3D12 subresource footprint into a host-independent [`TextureFootprint`].
#[cfg(windows)]
fn to_texture_footprint(footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> TextureFootprint {
    TextureFootprint {
        offset: footprint.Offset,
        format: footprint.Footprint.Format.0 as u32,
        width: footprint.Footprint.Width,
        height: footprint.Footprint.Height,
        depth: footprint.Footprint.Depth,
        row_pitch: footprint.Footprint.RowPitch,
    }
}

/// Records subresource readback copies from `target.copy` (already transitioned
/// to `D3D12_RESOURCE_STATE_COPY_SOURCE`) into a pooled or newly allocated
/// host readback buffer through [`HostTextures`].
#[cfg(windows)]
pub(crate) fn record<L: HostTextures<Resource = ID3D12Resource>>(
    list: &L,
    target: Target,
) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    let plan = Footprints::for_texture(host, &target.copy)?;
    let buffer = Readback::acquire(host, plan.bytes)?;
    for (i, &footprint) in plan.layouts.iter().enumerate() {
        let dst = TextureCopyLocation::PlacedFootprint {
            resource: buffer.resource(),
            footprint: to_texture_footprint(footprint),
        };
        let src = TextureCopyLocation::Subresource {
            resource: texture,
            index: i as u32,
        };
        list.copy_texture_region(&dst, 0, 0, 0, &src, None);
    }
    Some(Back {
        buffer,
        plan,
        layout: target.layout,
        ticket: target.ticket,
    })
}

/// After the host GPU fence completes, retiles the readback buffer into the
/// texture's title CPU allocation unless that allocation was invalidated.
#[cfg(windows)]
pub(crate) fn land(back: &Back) {
    // Lock order: `TICKETS` strictly before `watch::guards()` (acquired inside
    // `host::copy_mapped` via `watch::writing`). `watch::title_memory_remapped`
    // and `watch::title_memory_unmapping` call `texback::remapped` and
    // `texback::unmapping` before locking `guards()`, preserving this DAG.
    static HANG: crate::hang::Label =
        crate::hang::Label("TICKETS (a texture readback landing into title memory)");
    let _ticket_guard = crate::hang::lock(&TICKETS, &HANG);
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(
                skipped,
                "skipping stale texture readback whose title allocation changed"
            );
        }
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    let mut tiled = vec![0u8; size];
    // Preserve title bytes outside the tiled subresource footprint (tail
    // padding). A snapshot missing a page is refused, not written back with
    // zeros in the hole (BareMetalVI `ba2fa6d9`).
    if !crate::host::read_into(at as *const u8, &mut tiled) {
        let refused = PARTIAL.fetch_add(1, Ordering::Relaxed) + 1;
        if refused.is_power_of_two() {
            tracing::info!(
                refused,
                at = format_args!("{at:#x}"),
                bytes = size,
                "texture readback refused: not every page of its title memory could be read"
            );
        }
        return;
    }
    let mut data = std::ptr::null_mut();
    // SAFETY: our readback buffer written by the completed GPU submission.
    unsafe {
        if back
            .buffer
            .resource()
            .Map(0, None, Some(&mut data))
            .is_err()
            || data.is_null()
        {
            return;
        }
    }
    for (i, (footprint, &row_count)) in back.plan.layouts.iter().zip(&back.plan.rows).enumerate() {
        let (mip, slice) = (i as u32 % back.plan.mips, i as u32 / back.plan.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * row_count as usize * f.Depth as usize;
        // SAFETY: subresource slice within the mapped readback buffer.
        let linear = unsafe {
            std::slice::from_raw_parts(data.cast::<u8>().add(footprint.Offset as usize), len)
        };
        if let Err(e) = back.layout.tile(
            &mut tiled,
            mip,
            slice,
            linear,
            pitch,
            pitch * row_count as usize,
        ) {
            // Counted, not said once (the xmem fork): a texture that never
            // lands is one the title's CPU keeps reading stale, every list
            // that writes it. The XOR modes (`_X`, `_T`) have no addressing
            // in `Layout::tile` yet (#1207).
            let failed = UNTILED.fetch_add(1, Ordering::Relaxed) + 1;
            if failed.is_power_of_two() {
                let d = &back.layout.desc;
                tracing::warn!(
                    ?e,
                    failed,
                    mip,
                    slice,
                    swizzle = swizzle_name(d.swizzle),
                    swizzle_mode = d.swizzle.0,
                    width = d.width,
                    height = d.height,
                    element_bytes = d.element_bytes,
                    "texture readback could not be retiled; title memory keeps what it had"
                );
            }
            // SAFETY: mapped above.
            unsafe { back.buffer.resource().Unmap(0, None) };
            return;
        }
    }
    // SAFETY: mapped above.
    unsafe { back.buffer.resource().Unmap(0, None) };
    // `copy_mapped(..., true)` guards the destination range with
    // `watch::writing` so write-watched pages stay coherent without faulting.
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
    back.ticket.landed.store(true, Ordering::Release);
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(
            copied,
            bytes = size,
            swizzle = swizzle_name(back.layout.desc.swizzle),
            stale = STALE.load(Ordering::Relaxed),
            refused = PARTIAL.load(Ordering::Relaxed),
            not_tiled = UNTILED.load(Ordering::Relaxed),
            "texture readback landed"
        );
    }
}

/// Readbacks landed in title memory.
#[cfg(windows)]
static COPIED: AtomicU64 = AtomicU64::new(0);
/// Readbacks skipped: their title allocation changed since the list was
/// recorded.
#[cfg(windows)]
static STALE: AtomicU64 = AtomicU64::new(0);
/// Readbacks refused: a page of their title memory could not be read.
#[cfg(windows)]
static PARTIAL: AtomicU64 = AtomicU64::new(0);
/// Readbacks whose texels could not be tiled into the console layout.
#[cfg(windows)]
static UNTILED: AtomicU64 = AtomicU64::new(0);

/// `(landed, stale, refused partial, not tiled)` so far, for tests.
#[cfg(all(windows, test))]
fn counts() -> [u64; 4] {
    [&COPIED, &STALE, &PARTIAL, &UNTILED].map(|n| n.load(Ordering::Relaxed))
}

/// Tests of other modules: a closed list that reads one 64x64 R32_FLOAT
/// texture back into title memory (the ocean's kind), with the kind wanted
/// while it lives.
#[cfg(all(test, windows))]
pub(crate) struct TestOcean {
    pub(crate) list: Arc<crate::host::HostList>,
    pub(crate) backing: Vec<u8>,
    res: This,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(all(test, windows))]
pub(crate) fn test_ocean(host: &crate::host::Host) -> TestOcean {
    let lock = TEST_SPEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let spec: &'static Spec = Box::leak(Box::new(Spec {
        kinds: vec![(64, 64, 41)],
        photo: false,
    }));
    *TEST_SPEC.lock().unwrap_or_else(|e| e.into_inner()) = Some(spec);
    let mut backing = vec![0xCCu8; 64 * 1024];
    let mut res: This = std::ptr::null();
    let hr = crate::resource::create_placed_2d_for_test(
        backing.as_mut_ptr(),
        64,
        64,
        41,
        0x4,
        0,
        &mut res,
    );
    assert_eq!(hr, crate::object::S_OK, "a placed 2D texture");
    let list = Arc::new(crate::backend::HostGpu::new_list(host).expect("host list"));
    list.texture_written(res);
    list.close();
    assert!(list.has_texture_backs(), "the list reads the texture back");
    TestOcean {
        list,
        backing,
        res,
        _lock: lock,
    }
}

#[cfg(all(test, windows))]
impl Drop for TestOcean {
    fn drop(&mut self) {
        *TEST_SPEC.lock().unwrap_or_else(|e| e.into_inner()) = None;
        type Release = extern "system" fn(This) -> u32;
        crate::object::slot::<Release>(self.res, 0x10)(self.res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use crate::backend::{HostGpu, HostMemory};

    struct KindGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl KindGuard {
        fn set(kinds: Vec<(u64, u32, u32)>) -> Self {
            Self::spec(Spec {
                kinds,
                photo: false,
            })
        }

        fn spec(spec: Spec) -> Self {
            let lock = TEST_SPEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // A few small specs a test run: kept for good.
            let spec: &'static Spec = Box::leak(Box::new(spec));
            *TEST_SPEC.lock().unwrap_or_else(|e| e.into_inner()) = Some(spec);
            Self { _lock: lock }
        }
    }

    impl Drop for KindGuard {
        fn drop(&mut self) {
            *TEST_SPEC.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    #[cfg(windows)]
    fn footprint_texture(
        host: &crate::host::Host,
        width: u64,
        height: u32,
        mips: u16,
        slices: u16,
    ) -> crate::resource::HostTexture {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_SAMPLE_DESC};
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: slices,
            MipLevels: mips,
            Format: DXGI_FORMAT_R32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut texture = None;
        // SAFETY: valid texture array, private output pointer.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            )
        }
        .expect("create texture array");
        crate::resource::HostTexture::new(
            texture.unwrap(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            Vec::new(),
        )
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a D3D12 device"]
    fn readback_footprints_match_the_driver_and_follow_the_host_resource() {
        let host = crate::host::host().expect("D3D12 device");
        let first = footprint_texture(host, 67, 17, 3, 2);
        let plan = Footprints::for_texture(host, &first).unwrap();
        assert!(Arc::ptr_eq(
            &plan,
            &Footprints::for_texture(host, &first).unwrap()
        ));
        // Compare every mip and array slice against an independent device query.
        let mut layouts = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 6];
        let mut rows = [0; 6];
        let mut total = 0;
        // SAFETY: live resource and space for all six subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                &first.texture.GetDesc(),
                0,
                6,
                0,
                Some(layouts.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut total),
            );
        }
        assert_eq!(plan.layouts.as_slice(), &layouts);
        assert_eq!(plan.rows.as_slice(), &rows);
        assert_eq!(plan.mips, 3);
        let last = layouts.last().unwrap();
        let pitched_end = last.Offset + u64::from(last.Footprint.RowPitch) * u64::from(rows[5]);
        assert!(last.Footprint.RowPitch > last.Footprint.Width * 4);
        assert_eq!(plan.bytes, total.max(pitched_end));

        drop(first);
        let replacement = footprint_texture(host, 99, 17, 3, 2);
        let next = Footprints::for_texture(host, &replacement).unwrap();
        assert!(!Arc::ptr_eq(&plan, &next));
        assert_eq!(next.layouts[0].Footprint.Width, 99);
        assert_eq!(plan.layouts[0].Footprint.Width, 67);
        let observed = Arc::downgrade(&plan);
        drop(plan);
        assert!(observed.upgrade().is_none());
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "D3D12 component benchmark; run with --nocapture"]
    fn compare_fresh_and_cached_readback_footprints() {
        use std::hint::black_box;
        use std::time::Instant;
        let host = crate::host::host().expect("D3D12 device");
        let textures = [
            footprint_texture(host, 256, 256, 1, 1),
            footprint_texture(host, 64, 64, 1, 1),
            footprint_texture(host, 67, 17, 3, 2),
            footprint_texture(host, 129, 95, 5, 3),
        ];
        for texture in &textures {
            Footprints::for_texture(host, texture).unwrap();
        }
        // Touch both arrays and the padded allocation size. Neither arm records
        // a GPU copy; this measures only the CPU time to obtain these inputs.
        let consume = |plan: &Footprints| {
            let last = plan.layouts.len() - 1;
            black_box(plan.bytes + plan.layouts[last].Offset + u64::from(plan.rows[last]))
        };
        const REPEATS: usize = 2048;
        let measure = |cached| {
            let start = Instant::now();
            let mut checksum: u64 = 0;
            for _ in 0..REPEATS {
                for texture in black_box(&textures) {
                    let value = if cached {
                        consume(&Footprints::for_texture(host, texture).unwrap())
                    } else {
                        consume(&Footprints::query(host, &texture.texture).unwrap())
                    };
                    checksum = checksum.wrapping_add(value);
                }
            }
            (start.elapsed(), black_box(checksum))
        };
        assert_eq!(measure(false).1, measure(true).1);
        let queries = REPEATS * textures.len();
        for pair in 0..8 {
            let stock_first = pair % 2 == 0;
            let (first, second) = (measure(!stock_first), measure(stock_first));
            assert_eq!(first.1, second.1);
            let (stock, warm) = if stock_first {
                (first.0, second.0)
            } else {
                (second.0, first.0)
            };
            println!(
                "footprints pair={pair} stock_first={stock_first} requests_per_arm={queries} fresh_driver_queries={queries} warm_driver_queries=0 fresh_ns={} warm_ns={}",
                stock.as_nanos(),
                warm.as_nanos(),
            );
        }
    }

    #[test]
    fn env_spec_parsing_and_defaults() {
        // Unset: the ocean's four maps, on by default (#1207).
        assert_eq!(
            parse_spec(None),
            Spec {
                kinds: vec![(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)],
                photo: false,
            }
        );
        assert_eq!(parse_spec(Some("1")), parse_spec(None));
        assert_eq!(parse_spec(Some(" water ")), parse_spec(None));
        assert_eq!(parse_spec(Some("water,1")), parse_spec(None));
        assert_eq!(parse_spec(Some("0")), Spec::default());
        assert_eq!(parse_spec(Some("")), Spec::default());
        assert_eq!(
            parse_spec(Some(" 64x64f41 , bad , 128x32f16 ")).kinds,
            vec![(64, 64, 41), (128, 32, 16)]
        );
        let _off = KindGuard::set(Vec::new());
        assert_eq!(active(), &Spec::default());
        drop(_off);
        let _on = KindGuard::spec(parse_spec(None));
        assert_eq!(active().kinds.len(), 4);
    }

    /// Ported from BareMetalVI `ba2fa6d9` (`theappartment`, GPL-3.0),
    /// `water_readback_selects_the_four_windows_texture_kinds`: the default
    /// selects the four kinds of the Windows line's read watch, and no other
    /// shape or format.
    #[test]
    fn water_readback_selects_the_four_windows_texture_kinds() {
        let water = parse_spec(None);
        for kind in [(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)] {
            assert!(water.kinds.contains(&kind), "{kind:?}");
            assert!(!parse_spec(Some("0")).kinds.contains(&kind), "{kind:?}");
        }
        for kind in [(256, 256, 28), (256, 128, 41), (64, 64, 41), PHOTO] {
            assert!(!water.kinds.contains(&kind), "{kind:?}");
        }
        assert!(!water.photo);
    }

    /// Ported from the xmem fork `cca86c9` (`Spel0`, GPL-3.0), where the
    /// photo is copied back always; here only with `photo` in the switch.
    #[test]
    fn the_phone_photo_target_is_copied_back_when_asked() {
        let both = parse_spec(Some("1,photo"));
        assert!(both.photo);
        assert_eq!(both.kinds, parse_spec(None).kinds);
        let photo = parse_spec(Some("photo"));
        assert!(photo.photo && photo.kinds.is_empty());
        assert!(!parse_spec(None).photo);
        assert!(!parse_spec(Some("1")).photo);
    }

    #[cfg(windows)]
    #[test]
    fn swizzle_modes_are_named_as_addrlib_names_them() {
        use mangrove_formats::texture::Swizzle;
        assert_eq!(swizzle_name(Swizzle::LINEAR), "LINEAR");
        assert_eq!(swizzle_name(Swizzle::SW_4KB_S), "SW_4KB_S");
        assert_eq!(swizzle_name(Swizzle::SW_64KB_D), "SW_64KB_D");
        assert_eq!(swizzle_name(Swizzle::SW_64KB_S_T), "SW_64KB_S_T");
        assert_eq!(swizzle_name(Swizzle::SW_4KB_R_X), "SW_4KB_R_X");
        assert_eq!(swizzle_name(Swizzle::SW_64KB_D_X), "SW_64KB_D_X");
        assert_eq!(swizzle_name(Swizzle::SW_64KB_R_X), "SW_64KB_R_X");
        assert_eq!(swizzle_name(Swizzle(99)), "other");
    }

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(901, 0x10_0000, 0x10_1000);
        let next = track(902, 0x10_1000, 0x10_2000);
        let overlap = track(903, 0x10_2000, 0x10_4000);
        let far = track(904, 0x10_8000, 0x10_9000);

        let pending = pending_ranges();
        assert!(pending.contains(&(0x10_0000, 0x10_4000)));
        assert!(pending.contains(&(0x10_8000, 0x10_9000)));

        // Remap overlaps only `first`.
        remapped(0x0f_ff00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        assert!(overlap.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        // Exact-start replacement invalidates only `next`.
        replaced(0x10_1000, 0);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(overlap.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        // Overlapping range replacement invalidates `overlap` without touching `far`.
        replaced(0x10_3000, 0x1000);
        assert!(!overlap.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        // Release invalidates `far` while a freshly tracked ticket stays valid.
        released(904);
        assert!(!far.valid.load(Ordering::Acquire));
        let fresh = track(905, 0x10_1000, 0x10_2000);
        assert!(fresh.valid.load(Ordering::Acquire));
        let pending_after = pending_ranges();
        assert!(pending_after.contains(&(0x10_1000, 0x10_2000)));
        assert!(
            !pending_after
                .iter()
                .any(|&(a, b)| a <= 0x10_8000 && 0x10_9000 <= b)
        );
    }

    #[cfg(windows)]
    fn make_placed_2d_r32f(width: u64, height: u32, backing: *mut u8) -> This {
        make_placed_2d(width, height, 41, 0x4, 0, backing)
    }

    /// As [`make_placed_2d_r32f`], in the console layout `layout` (`0x100 |
    /// swizzle mode`; 0 the layout library's pick).
    #[cfg(windows)]
    fn make_placed_2d_r32f_in(width: u64, height: u32, layout: u32, backing: *mut u8) -> This {
        make_placed_2d(width, height, 41, 0x4, layout, backing)
    }

    /// A 2D texture of DXGI `format` with `flags` (4: unordered access, 1:
    /// render target) in console layout `layout`, placed at `backing`.
    #[cfg(windows)]
    fn make_placed_2d(
        width: u64,
        height: u32,
        format: u32,
        flags: u32,
        layout: u32,
        backing: *mut u8,
    ) -> This {
        let mut out: This = std::ptr::null();
        let hr = crate::resource::create_placed_2d_for_test(
            backing, width, height, format, flags, layout, &mut out,
        );
        assert_eq!(
            hr,
            crate::object::S_OK,
            "create placed 2D texture of format {format}"
        );
        out
    }

    #[cfg(windows)]
    fn release_resource(res: This) {
        type Release = extern "system" fn(This) -> u32;
        crate::object::slot::<Release>(res, 0x10)(res);
    }

    #[cfg(windows)]
    fn record_gpu_fill_r32f(
        host: &crate::host::Host,
        list: &crate::host::HostList,
        res: This,
        pixels: &[f32],
    ) {
        let bytes: Vec<u8> = pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
        record_gpu_fill(host, list, res, &bytes);
    }

    /// Records a GPU copy of `texels` (rows of the texture's width, no
    /// padding) into `res`'s host texture: what a shader or draw would leave.
    #[cfg(windows)]
    fn record_gpu_fill(
        host: &crate::host::Host,
        list: &crate::host::HostList,
        res: This,
        texels: &[u8],
    ) {
        let copy = crate::resource::host_copy(res).expect("host copy");
        // SAFETY: live host texture.
        let desc = unsafe { copy.texture.GetDesc() };
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0u32;
        let mut total = 0u64;
        // SAFETY: single subresource footprint query.
        unsafe {
            host.device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut fp),
                Some(&mut rows),
                None,
                Some(&mut total),
            );
        }
        let pitch = fp.Footprint.RowPitch as usize;
        let h = desc.Height as usize;
        let row = texels.len() / h;
        assert!(row <= pitch);
        let (upload, ptr) = host.upload_buffer(total).expect("upload buffer");
        // SAFETY: `ptr` points to `total` mapped bytes of `upload`.
        unsafe {
            for y in 0..h {
                let row_dst = ptr.add(fp.Offset as usize + y * pitch);
                std::ptr::copy_nonoverlapping(
                    texels[y * row..(y + 1) * row].as_ptr(),
                    row_dst,
                    row,
                );
            }
        }
        if let Some(barrier) = list.move_texture(&copy, 0x400 /* COPY_DEST */) {
            // SAFETY: open list, valid barrier.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
        }
        let dst_loc = TextureCopyLocation::Subresource {
            resource: &copy.texture,
            index: 0,
        };
        let src_loc = TextureCopyLocation::PlacedFootprint {
            resource: &upload,
            footprint: to_texture_footprint(fp),
        };
        list.copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
        list.keep_upload_for_test(upload);
    }

    #[cfg(windows)]
    #[test]
    fn gpu_written_tiled_texture_lands_exact_texels_in_title_memory() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::set(vec![(64, 64, 41)]);
        let mut backing = vec![0xCCu8; 64 * 1024];
        let res = make_placed_2d_r32f(64, 64, backing.as_mut_ptr());
        let (layout, at, size) = crate::resource::title_texture(res).expect("title texture layout");
        assert_eq!(at, backing.as_ptr() as usize);
        assert!(size <= backing.len());

        let expected: Vec<f32> = (0..64 * 64).map(|i| (i as f32) * 0.25 + 1.5).collect();
        let list = host.new_list().expect("new list");
        record_gpu_fill_r32f(host, &list, res, &expected);
        list.texture_written(res);
        list.close();

        assert!(list.has_texture_backs());
        assert_eq!(list.texture_back_ranges(), vec![(at, at + size)]);
        assert!(
            pending_ranges()
                .iter()
                .any(|&(a, b)| a <= at && at + size <= b)
        );

        host.execute(&[&list]);

        let mut detiled = vec![0u8; 64 * 64 * 4];
        layout
            .detile(&backing[..size], 0, 0, &mut detiled, 64 * 4, 64 * 64 * 4)
            .expect("detile landed title memory");
        let got: Vec<f32> = detiled
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got, expected);

        list.reset();
        release_resource(res);
    }

    /// The ocean's height map in the layout of BareMetalVI's water read-back
    /// test (ba2fa6d9 by theappartment): a 256x256 R32_FLOAT texture in
    /// `SW_64KB_D_X`, a pipe and bank XOR mode. Until the XOR modes had
    /// addresses its read-back was dropped ("texture readback could not be
    /// retiled"); now the GPU's texels land in title memory in that layout.
    #[cfg(windows)]
    #[test]
    fn gpu_written_texture_in_an_xor_mode_lands_in_title_memory() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::set(vec![(256, 256, 41)]);
        // Four 64 KiB blocks, at a 64 KiB boundary inside the buffer.
        let mut buffer = vec![0xCCu8; 5 << 16];
        let skip = buffer.as_ptr().align_offset(1 << 16);
        let backing = &mut buffer[skip..][..4 << 16];
        let res = make_placed_2d_r32f_in(256, 256, 0x11a, backing.as_mut_ptr());
        let (layout, at, size) = crate::resource::title_texture(res).expect("title texture layout");
        assert_eq!(
            layout.desc.swizzle,
            mangrove_formats::texture::Swizzle::SW_64KB_D_X
        );
        assert_eq!((at, size), (backing.as_ptr() as usize, 4 << 16));

        let expected: Vec<f32> = (0..256 * 256)
            .map(|i| (i % 256) as f32 / 255.0 + (i / 256) as f32)
            .collect();
        let list = host.new_list().expect("new list");
        record_gpu_fill_r32f(host, &list, res, &expected);
        list.texture_written(res);
        list.close();
        assert!(list.has_texture_backs());
        assert_eq!(list.texture_back_ranges(), vec![(at, at + size)]);

        host.execute(&[&list]);

        let mut detiled = vec![0u8; 256 * 256 * 4];
        layout
            .detile(&backing[..size], 0, 0, &mut detiled, 256 * 4, 256 * 256 * 4)
            .expect("detile landed title memory");
        let got: Vec<f32> = detiled
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got, expected);
        // Texel (x, y) is where the layout's equations put it.
        for (x, y) in [(1u32, 0u32), (0, 1), (77, 201)] {
            let o = layout.offset(0, x, y, 0).unwrap() as usize;
            let want = expected[(y * 256 + x) as usize].to_le_bytes();
            assert_eq!(backing[o..o + 4], want, "({x},{y})");
        }

        list.reset();
        release_resource(res);
    }

    #[cfg(windows)]
    #[test]
    fn stale_texture_readback_is_skipped_without_dropping_unrelated_readback() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::set(vec![(64, 64, 41)]);

        let mut buf_released = vec![0xAAu8; 64 * 1024];
        let mut buf_replaced = vec![0xDDu8; 64 * 1024];
        let mut buf_remapped = vec![0xBBu8; 64 * 1024];
        let mut buf_live = vec![0xCCu8; 64 * 1024];

        let tex_released = make_placed_2d_r32f(64, 64, buf_released.as_mut_ptr());
        let tex_replaced = make_placed_2d_r32f(64, 64, buf_replaced.as_mut_ptr());
        let tex_remapped = make_placed_2d_r32f(64, 64, buf_remapped.as_mut_ptr());
        let tex_live = make_placed_2d_r32f(64, 64, buf_live.as_mut_ptr());
        let (layout_live, _, size_live) =
            crate::resource::title_texture(tex_live).expect("live texture layout");

        let pat_a: Vec<f32> = (0..64 * 64).map(|i| (i as f32) + 10.0).collect();
        let pat_b: Vec<f32> = (0..64 * 64).map(|i| (i as f32) + 20.0).collect();
        let pat_c: Vec<f32> = (0..64 * 64).map(|i| (i as f32) + 30.0).collect();
        let pat_live: Vec<f32> = (0..64 * 64).map(|i| (i as f32) * 0.5 + 3.25).collect();

        let list = host.new_list().expect("new list");
        record_gpu_fill_r32f(host, &list, tex_released, &pat_a);
        list.texture_written(tex_released);
        record_gpu_fill_r32f(host, &list, tex_replaced, &pat_b);
        list.texture_written(tex_replaced);
        record_gpu_fill_r32f(host, &list, tex_remapped, &pat_c);
        list.texture_written(tex_remapped);
        record_gpu_fill_r32f(host, &list, tex_live, &pat_live);
        list.texture_written(tex_live);
        list.close();
        assert_eq!(list.texture_back_ranges().len(), 4);

        // Invalidate the first three (release, replacement, remap) before GPU execution lands.
        release_resource(tex_released);
        let tex_replacement = make_placed_2d_r32f(64, 64, buf_replaced.as_mut_ptr());
        crate::watch::title_memory_remapped(buf_remapped.as_ptr() as usize, buf_remapped.len());

        host.execute(&[&list]);

        // Stale destinations were skipped cleanly; unrelated live texture landed.
        assert!(buf_released.iter().all(|&b| b == 0xAA));
        assert!(buf_replaced.iter().all(|&b| b == 0xDD));
        assert!(buf_remapped.iter().all(|&b| b == 0xBB));

        let mut detiled = vec![0u8; 64 * 64 * 4];
        layout_live
            .detile(
                &buf_live[..size_live],
                0,
                0,
                &mut detiled,
                64 * 4,
                64 * 64 * 4,
            )
            .expect("detile live texture");
        let got: Vec<f32> = detiled
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got, pat_live);

        list.reset();
        release_resource(tex_replacement);
        release_resource(tex_replaced);
        release_resource(tex_remapped);
        release_resource(tex_live);
    }

    #[cfg(windows)]
    #[test]
    fn switched_off_does_not_record_readbacks() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::set(Vec::new());
        let mut backing = vec![0u8; 64 * 1024];
        let res = make_placed_2d_r32f(64, 64, backing.as_mut_ptr());
        let list = host.new_list().expect("new list");
        list.texture_written(res);
        list.close();
        assert!(!list.has_texture_backs());
        assert!(list.texture_back_ranges().is_empty());
        list.reset();
        release_resource(res);
    }

    #[test]
    fn idle_pool_bounded_best_fit_caps_and_drain() {
        assert_eq!(align_readback_bytes(0), Some(64 << 10));
        assert_eq!(align_readback_bytes(1), Some(64 << 10));
        assert_eq!(align_readback_bytes(64 << 10), Some(64 << 10));
        assert_eq!(align_readback_bytes((64 << 10) + 1), Some(128 << 10));
        assert_eq!(align_readback_bytes(u64::MAX), None);

        let mut pool = IdlePool::<u32>::new();
        assert_eq!(pool.put(1, 4 << 20), None);
        assert_eq!(pool.stats(), (1, 4 << 20));

        // A 64 KiB request must NOT hijack an idle 4 MiB buffer.
        assert_eq!(pool.take(64 << 10), None);
        assert_eq!(pool.stats(), (1, 4 << 20));

        // Bounded best-fit picks the smallest entry in [aligned, 2 * aligned].
        assert_eq!(pool.put(2, 128 << 10), None);
        assert_eq!(pool.put(3, 64 << 10), None);
        assert_eq!(pool.put(4, 256 << 10), None);
        assert_eq!(pool.take(64 << 10), Some((3, 64 << 10)));
        assert_eq!(pool.take(64 << 10), Some((2, 128 << 10)));
        // 256 KiB exceeds 2 * 64 KiB, so a third 64 KiB request misses.
        assert_eq!(pool.take(64 << 10), None);
        // 192 KiB matches 256 KiB (256 KiB <= 2 * 192 KiB).
        assert_eq!(pool.take(192 << 10), Some((4, 256 << 10)));
        // 3 MiB matches the 4 MiB buffer (4 MiB <= 2 * 3 MiB).
        assert_eq!(pool.take(3 << 20), Some((1, 4 << 20)));
        assert_eq!(pool.stats(), (0, 0));

        // Count cap (`MAX_IDLE_BUFFERS = 64`): 65th entry overflows.
        for i in 0..MAX_IDLE_BUFFERS as u32 {
            assert_eq!(pool.put(i, 64 << 10), None);
        }
        assert_eq!(pool.put(999, 64 << 10), Some(999));
        let drained = pool.drain();
        assert_eq!(drained.len(), MAX_IDLE_BUFFERS);
        assert_eq!(pool.stats(), (0, 0));

        // Byte cap (`MAX_IDLE_BYTES = 16 MiB`): 5th 4 MiB entry overflows.
        for i in 0..4u32 {
            assert_eq!(pool.put(i, 4 << 20), None);
        }
        assert_eq!(pool.put(100, 64 << 10), Some(100));
        assert_eq!(pool.drain().len(), 4);
        assert_eq!(pool.stats(), (0, 0));
    }

    #[cfg(windows)]
    fn idle_stats() -> (usize, u64) {
        IDLE.lock().unwrap_or_else(|e| e.into_inner()).stats()
    }

    #[cfg(windows)]
    #[test]
    fn readback_buffer_is_reused_after_list_reset_across_distinct_fills() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::set(vec![(64, 64, 41)]);
        trim_idle();
        assert_eq!(idle_stats(), (0, 0));

        let mut backing = vec![0xCCu8; 64 * 1024];
        let res = make_placed_2d_r32f(64, 64, backing.as_mut_ptr());
        let (layout, _, size) = crate::resource::title_texture(res).expect("title texture layout");

        let fill_a: Vec<f32> = (0..64 * 64).map(|i| (i as f32) * 0.25 + 1.5).collect();
        let fill_b: Vec<f32> = (0..64 * 64).map(|i| 10_000.0 - (i as f32) * 0.75).collect();

        let list = host.new_list().expect("new list");

        // Pass 1: allocates a 64 KiB readback buffer and lands fill A.
        record_gpu_fill_r32f(host, &list, res, &fill_a);
        list.texture_written(res);
        list.close();
        let ptrs_a = list.texture_back_raw_ptrs_for_test();
        assert_eq!(ptrs_a.len(), 1);
        assert_eq!(idle_stats(), (0, 0));

        host.execute(&[&list]);
        let mut detiled = vec![0u8; 64 * 64 * 4];
        layout
            .detile(&backing[..size], 0, 0, &mut detiled, 64 * 4, 64 * 64 * 4)
            .expect("detile pass 1");
        let got_a: Vec<f32> = detiled
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got_a, fill_a);
        // Buffer stays owned by the list until `reset()` completes.
        assert_eq!(idle_stats(), (0, 0));

        list.reset();
        assert_eq!(idle_stats(), (1, READBACK_ALIGNMENT));

        // Pass 2: reuses the exact same pooled readback buffer and lands fill B.
        record_gpu_fill_r32f(host, &list, res, &fill_b);
        list.texture_written(res);
        list.close();
        let ptrs_b = list.texture_back_raw_ptrs_for_test();
        assert_eq!(ptrs_b, ptrs_a, "expected pooled readback buffer reuse");
        assert_eq!(idle_stats(), (0, 0));

        host.execute(&[&list]);
        detiled.fill(0);
        layout
            .detile(&backing[..size], 0, 0, &mut detiled, 64 * 4, 64 * 64 * 4)
            .expect("detile pass 2");
        let got_b: Vec<f32> = detiled
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got_b, fill_b);

        list.reset();
        assert_eq!(idle_stats(), (1, READBACK_ALIGNMENT));
        trim_idle();
        assert_eq!(idle_stats(), (0, 0));
        release_resource(res);
    }

    #[cfg(windows)]
    #[test]
    fn bounded_best_fit_does_not_hand_4mib_idle_buffer_to_64kib_request() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::set(Vec::new());
        trim_idle();
        assert_eq!(idle_stats(), (0, 0));

        let big = Readback::acquire(host, 4 << 20).expect("4 MiB readback");
        let big_ptr = windows::core::Interface::as_raw(big.resource()) as usize;
        assert_eq!(big.bytes, 4 << 20);
        big.recycle();
        assert_eq!(idle_stats(), (1, 4 << 20));

        let small = Readback::acquire(host, 64 << 10).expect("64 KiB readback");
        let small_ptr = windows::core::Interface::as_raw(small.resource()) as usize;
        assert_ne!(
            small_ptr, big_ptr,
            "64 KiB request must not hijack 4 MiB buffer"
        );
        assert_eq!(small.bytes, 64 << 10);
        assert_eq!(idle_stats(), (1, 4 << 20));

        // A 3 MiB request is within 2x of 4 MiB, so it reuses the idle 4 MiB buffer.
        let reused_big = Readback::acquire(host, 3 << 20).expect("3 MiB readback");
        let reused_ptr = windows::core::Interface::as_raw(reused_big.resource()) as usize;
        assert_eq!(reused_ptr, big_ptr);
        assert_eq!(reused_big.bytes, 4 << 20);
        assert_eq!(idle_stats(), (0, 0));

        small.recycle();
        reused_big.recycle();
        trim_idle();
        assert_eq!(idle_stats(), (0, 0));
    }

    #[cfg(windows)]
    #[test]
    fn trim_idle_empties_readback_pool_cleanly() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::set(Vec::new());
        trim_idle();
        assert_eq!(idle_stats(), (0, 0));

        let a = Readback::acquire(host, 32 << 10).expect("64 KiB aligned readback");
        let b = Readback::acquire(host, 100 << 10).expect("128 KiB aligned readback");
        assert_eq!(a.bytes, 64 << 10);
        assert_eq!(b.bytes, 128 << 10);
        a.recycle();
        b.recycle();
        assert_eq!(idle_stats(), (2, 192 << 10));

        trim_idle();
        assert_eq!(idle_stats(), (0, 0));

        // Idempotent when already empty.
        trim_idle();
        assert_eq!(idle_stats(), (0, 0));
    }

    /// Title memory of our own (`VirtualAlloc` with `protect`), released
    /// when dropped.
    #[cfg(windows)]
    struct Memory {
        at: *mut u8,
        len: usize,
    }

    #[cfg(windows)]
    impl Memory {
        fn new(len: usize, protect: u32, fill: u8) -> Self {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
            // SAFETY: a fresh allocation of our own.
            let at =
                unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, protect) };
            assert!(!at.is_null(), "VirtualAlloc with protection {protect:#x}");
            let at = at.cast::<u8>();
            // SAFETY: `len` committed, writable bytes.
            unsafe { at.write_bytes(fill, len) };
            Self { at, len }
        }

        fn bytes(&self) -> &[u8] {
            // SAFETY: committed, readable while `self` lives.
            unsafe { std::slice::from_raw_parts(self.at, self.len) }
        }

        /// Changes the protection of `[offset, offset + len)`.
        fn protect(&self, offset: usize, len: usize, protect: u32) {
            use windows_sys::Win32::System::Memory::VirtualProtect;
            let mut old = 0;
            // SAFETY: pages of our own allocation.
            let done =
                unsafe { VirtualProtect(self.at.add(offset).cast(), len, protect, &mut old) };
            assert_ne!(done, 0, "VirtualProtect to {protect:#x}");
        }
    }

    #[cfg(windows)]
    impl Drop for Memory {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: our own allocation, released once.
            unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
        }
    }

    /// Mip 0 of `tiled` in `layout`, as rows of `row` bytes.
    #[cfg(windows)]
    fn detiled(
        layout: &mangrove_formats::texture::Layout,
        tiled: &[u8],
        row: usize,
        rows: usize,
    ) -> Vec<u8> {
        let mut out = vec![0u8; row * rows];
        layout
            .detile(tiled, 0, 0, &mut out, row, row * rows)
            .expect("detile title memory");
        out
    }

    /// A height map's texels: distinct, as R32_FLOAT.
    #[cfg(windows)]
    fn heights(width: usize, height: usize, seed: f32) -> Vec<f32> {
        (0..width * height)
            .map(|i| (i % width) as f32 / 255.0 - (i / width) as f32 * 0.5 + seed)
            .collect()
    }

    #[cfg(windows)]
    fn as_floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    /// The ocean's 256x256 R32_FLOAT height map, written on the GPU, lands in
    /// title memory with the switch unset (#1207): in the layout a UAV gets
    /// by default (SW_4KB_S), linear, and the 64 KiB modes `Layout::tile`
    /// addresses. After BareMetalVI `ba2fa6d9` (`theappartment`, GPL-3.0),
    /// whose water case is this shape.
    #[cfg(windows)]
    #[test]
    fn a_gpu_written_256x256_r32_float_ocean_map_lands_in_title_memory() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::spec(parse_spec(None));
        for (n, layout) in [0, 0x100, 0x109, 0x10a].into_iter().enumerate() {
            let mut backing = vec![0xCCu8; 512 << 10];
            let res = make_placed_2d(256, 256, 41, 0x4, layout, backing.as_mut_ptr());
            let (tiles, at, size) = crate::resource::title_texture(res).expect("title layout");
            assert!(size <= backing.len(), "{layout:#x}");
            let want = heights(256, 256, n as f32);
            let landed = counts()[0];
            let list = host.new_list().expect("new list");
            record_gpu_fill_r32f(host, &list, res, &want);
            list.texture_written(res);
            list.close();
            assert_eq!(
                list.texture_back_ranges(),
                vec![(at, at + size)],
                "{layout:#x}"
            );
            host.execute(&[&list]);
            let got = as_floats(&detiled(&tiles, &backing[..size], 256 * 4, 256));
            assert!(
                got == want,
                "layout {layout:#x}: title memory is not the GPU's texels"
            );
            assert!(counts()[0] > landed, "{layout:#x}");
            // The title's bytes past the texture stay.
            assert!(backing[size..].iter().all(|&b| b == 0xCC), "{layout:#x}");
            list.reset();
            release_resource(res);
        }
    }

    /// BareMetalVI's water case is `SW_64KB_D_X`, an XOR mode (#1207 item
    /// 2). With the XOR modes' addresses (`mangrove_formats::texture_xor`)
    /// it is tiled like the others: the GPU's texels land in title memory at
    /// the layout's addresses, and nothing is counted as not tiled. (Without
    /// those addresses the readback was counted as not tiled and the title
    /// memory kept what it had.)
    #[cfg(windows)]
    #[test]
    fn an_xor_mode_ocean_map_lands_in_title_memory_in_its_layout() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::spec(parse_spec(None));
        // Four 64 KiB blocks at a 64 KiB boundary inside the buffer, and
        // bytes of the title's after them.
        let mut buffer = vec![0xCCu8; 6 << 16];
        let skip = buffer.as_ptr().align_offset(1 << 16);
        let backing = &mut buffer[skip..][..5 << 16];
        let res = make_placed_2d(256, 256, 41, 0x4, 0x11a, backing.as_mut_ptr());
        let (tiles, at, size) = crate::resource::title_texture(res).expect("title layout");
        assert_eq!(
            tiles.desc.swizzle,
            mangrove_formats::texture::Swizzle::SW_64KB_D_X
        );
        assert!(tiles.addressable());
        assert_eq!((at, size), (backing.as_ptr() as usize, 4 << 16));
        let want = heights(256, 256, 3.0);
        let before = counts();
        let list = host.new_list().expect("new list");
        record_gpu_fill_r32f(host, &list, res, &want);
        list.texture_written(res);
        list.close();
        assert_eq!(list.texture_back_ranges(), vec![(at, at + size)]);
        host.execute(&[&list]);
        let after = counts();
        assert!(after[0] > before[0], "not counted as landed");
        assert_eq!(after[3], before[3], "counted as not tiled");
        let got = as_floats(&detiled(&tiles, &backing[..size], 256 * 4, 256));
        assert!(got == want, "title memory is not the GPU's texels");
        assert!(
            backing[size..].iter().all(|&b| b == 0xCC),
            "the title's bytes past it changed"
        );
        list.reset();
        release_resource(res);
    }

    /// A snapshot of the title bytes that cannot read every page is refused:
    /// nothing is written, rather than the readable pages with zeros in the
    /// hole (BareMetalVI `ba2fa6d9`: "refuse a partial snapshot (which would
    /// fill holes with zero)").
    #[cfg(windows)]
    #[test]
    fn a_partial_snapshot_is_refused_and_title_memory_keeps_what_it_had() {
        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE};
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::spec(parse_spec(None));
        let memory = Memory::new(512 << 10, PAGE_READWRITE, 0xCC);
        let res = make_placed_2d(256, 256, 41, 0x4, 0, memory.at);
        let (_, at, size) = crate::resource::title_texture(res).expect("title layout");
        assert_eq!(at, memory.at as usize);
        let before = counts();
        let list = host.new_list().expect("new list");
        record_gpu_fill_r32f(host, &list, res, &heights(256, 256, 1.0));
        list.texture_written(res);
        list.close();
        assert_eq!(list.texture_back_ranges(), vec![(at, at + size)]);
        // One page in the middle of the map cannot be read when it lands.
        memory.protect(64 << 10, 4 << 10, PAGE_NOACCESS);
        host.execute(&[&list]);
        memory.protect(64 << 10, 4 << 10, PAGE_READWRITE);
        let after = counts();
        assert!(after[2] > before[2], "the partial snapshot was not refused");
        assert!(
            memory.bytes().iter().all(|&b| b == 0xCC),
            "title memory changed"
        );
        list.reset();
        release_resource(res);
    }

    /// After BareMetalVI `ba2fa6d9`: a readback goes only into the mapping
    /// its list was recorded against.
    /// - One map's range is unmapped and mapped again while the list is in
    ///   flight, to the same memory with every byte the same: skipped.
    /// - Another map's allocation is freed whole (`VirtualFree` with
    ///   `MEM_RELEASE` tells its base and no length): skipped.
    /// - The 64 KiB next to a third map is remapped: that map still lands.
    #[cfg(windows)]
    #[test]
    fn a_readback_into_a_range_remapped_since_recording_is_skipped() {
        use windows_sys::Win32::System::Memory::PAGE_READWRITE;
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::spec(parse_spec(None));
        let mut remapped = vec![0xAAu8; 512 << 10];
        let freed = Memory::new(512 << 10, PAGE_READWRITE, 0xDD);
        let mut neighbour = vec![0xBBu8; 512 << 10];
        let gap = 64 << 10;
        // SAFETY: inside each buffer, with room for the 256 KiB map.
        let (freed_at, neighbour_at) =
            unsafe { (freed.at.add(gap), neighbour.as_mut_ptr().add(gap)) };
        let tex_remapped = make_placed_2d_r32f(256, 256, remapped.as_mut_ptr());
        let tex_freed = make_placed_2d_r32f(256, 256, freed_at);
        let tex_neighbour = make_placed_2d_r32f(256, 256, neighbour_at);
        let (tiles, _, size) = crate::resource::title_texture(tex_neighbour).expect("title layout");
        let want = heights(256, 256, 2.0);
        let list = host.new_list().expect("new list");
        for (res, seed) in [
            (tex_remapped, 0.25),
            (tex_freed, 1.25),
            (tex_neighbour, 2.0),
        ] {
            record_gpu_fill_r32f(host, &list, res, &heights(256, 256, seed));
            list.texture_written(res);
        }
        list.close();
        assert_eq!(list.texture_back_ranges().len(), 3);

        let at = remapped.as_ptr() as usize;
        drop(crate::watch::title_memory_unmapping(at, remapped.len()));
        crate::watch::title_memory_remapped(at, remapped.len());
        drop(crate::watch::title_memory_unmapping(freed.at as usize, 0));
        let before_neighbour = neighbour.as_ptr() as usize;
        drop(crate::watch::title_memory_unmapping(before_neighbour, gap));
        crate::watch::title_memory_remapped(before_neighbour, gap);
        let before = counts();
        host.execute(&[&list]);

        assert!(
            counts()[1] >= before[1] + 2,
            "two readbacks skipped as stale"
        );
        assert!(
            remapped.iter().all(|&b| b == 0xAA),
            "wrote into a range remapped since"
        );
        assert!(
            freed.bytes().iter().all(|&b| b == 0xDD),
            "wrote into a freed allocation"
        );
        assert!(neighbour[..gap].iter().all(|&b| b == 0xBB));
        let got = as_floats(&detiled(&tiles, &neighbour[gap..gap + size], 256 * 4, 256));
        assert!(
            got == want,
            "the map next to the remapped range did not land"
        );
        list.reset();
        for res in [tex_remapped, tex_freed, tex_neighbour] {
            release_resource(res);
        }
    }

    /// Ported from BareMetalVI's `linear_mapping_version_changes_only_for_remapped_bytes`
    /// (`ba2fa6d9`, `theappartment`, GPL-3.0), for our tickets: a mapping
    /// change next to a range keeps its readback, one overlapping it or
    /// freeing its allocation drops it, and nothing else.
    #[cfg(windows)]
    #[test]
    fn unmapping_invalidates_only_readbacks_into_the_memory_going() {
        use windows_sys::Win32::System::Memory::PAGE_READWRITE;
        let memory = Memory::new(256 << 10, PAGE_READWRITE, 0);
        let other = Memory::new(256 << 10, PAGE_READWRITE, 0);
        let (base, elsewhere_at) = (memory.at as usize, other.at as usize);
        let inside = track(921, base + 0x1_0000, base + 0x2_0000);
        let elsewhere = track(922, elsewhere_at + 0x1_0000, elsewhere_at + 0x2_0000);
        let ranged = track(923, base + 0x3_0000, base + 0x3_1000);

        unmapping(base + 0x3_1000, 0x1000);
        assert!(
            ranged.valid.load(Ordering::Acquire),
            "unmapping the bytes after it"
        );
        unmapping(base + 0x2_f000, 0x1000);
        assert!(
            ranged.valid.load(Ordering::Acquire),
            "unmapping the bytes before it"
        );
        unmapping(base + 0x3_0800, 0x1000);
        assert!(
            !ranged.valid.load(Ordering::Acquire),
            "unmapping part of it"
        );
        assert!(inside.valid.load(Ordering::Acquire));

        // A whole allocation, as `VirtualFree` with `MEM_RELEASE` frees.
        unmapping(base, 0);
        assert!(!inside.valid.load(Ordering::Acquire));
        assert!(
            elsewhere.valid.load(Ordering::Acquire),
            "another allocation's readback"
        );
    }

    /// The ocean maps sit in write-combined memory, as did all 302
    /// GPU-written textures of a BareMetalVI interior run: a copy-back that
    /// picks memory by kind drops them (BareMetalVI `ed8e083b`, reverted in
    /// `ce3d18dc`). Ours picks by shape alone.
    #[cfg(windows)]
    #[test]
    fn an_ocean_map_in_write_combined_memory_is_copied_back() {
        use windows_sys::Win32::System::Memory::{PAGE_READWRITE, PAGE_WRITECOMBINE};
        let Some(host) = crate::host::host() else {
            return;
        };
        let _guard = KindGuard::spec(parse_spec(None));
        let memory = Memory::new(512 << 10, PAGE_READWRITE | PAGE_WRITECOMBINE, 0xCC);
        let res = make_placed_2d_r32f(256, 256, memory.at);
        let (tiles, _, size) = crate::resource::title_texture(res).expect("title layout");
        let want = heights(256, 256, 3.0);
        let list = host.new_list().expect("new list");
        record_gpu_fill_r32f(host, &list, res, &want);
        list.texture_written(res);
        list.close();
        host.execute(&[&list]);
        let got = as_floats(&detiled(&tiles, &memory.bytes()[..size], 256 * 4, 256));
        assert!(got == want, "a map in write-combined memory did not land");
        list.reset();
        release_resource(res);
    }

    /// The render-target path of the xmem fork `cca86c9` (`Spel0`, GPL-3.0):
    /// with `photo`, a draw into the phone camera's 960x536 linear RGBA8
    /// target is copied back; a tiled target of that kind, or a UAV write,
    /// does not take the photo path, and without `photo` nothing does.
    #[cfg(windows)]
    #[test]
    fn the_phone_photo_target_drawn_into_lands_with_photo() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let guard = KindGuard::spec(parse_spec(Some("1,photo")));
        let (width, height) = (960usize, 536usize);
        let mut backing = vec![0x11u8; 4 << 20];
        let mut other = vec![0x22u8; 4 << 20];
        let photo = make_placed_2d(960, 536, 28, 0x1, 0x100, backing.as_mut_ptr());
        let tiled = make_placed_2d(960, 536, 28, 0x1, 0, other.as_mut_ptr());
        let (layout, at, size) = crate::resource::title_texture(photo).expect("title layout");
        assert!(size <= backing.len());

        let list = host.new_list().expect("new list");
        list.texture_written(photo);
        list.render_target_written(tiled);
        list.close();
        assert!(
            !list.has_texture_backs(),
            "only a linear target drawn into takes the photo path"
        );
        list.reset();

        let texels: Vec<u8> = (0..width * height)
            .flat_map(|i| [(i % width) as u8, (i / width) as u8, 64, 255])
            .collect();
        record_gpu_fill(host, &list, photo, &texels);
        list.render_target_written(photo);
        list.close();
        assert_eq!(list.texture_back_ranges(), vec![(at, at + size)]);
        host.execute(&[&list]);
        let got = detiled(&layout, &backing[..size], width * 4, height);
        assert!(got == texels, "the photo did not land in title memory");
        assert!(other.iter().all(|&b| b == 0x22));
        list.reset();
        drop(guard);

        let _water = KindGuard::spec(parse_spec(None));
        list.render_target_written(photo);
        list.close();
        assert!(
            !list.has_texture_backs(),
            "the photo is copied back only with `photo`"
        );
        list.reset();
        release_resource(photo);
        release_resource(tiled);
    }
}
