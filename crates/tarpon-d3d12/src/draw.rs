//! Draws on winemetal's render encoder. D3D12 has no render passes (short
//! of `BeginRenderPass`), so a pass opens at the first draw to a set of
//! targets and stays open while draws keep to them; anything else (a
//! dispatch, a copy, a clear, the end of the submission) ends it
//! (`submit::Batch`).
//!
//! Each draw gets its own top-level argument buffer, cut from an arena that
//! lives as long as the command buffer, bound at the converter's index for
//! every stage the pipeline has, with the descriptor heaps beside it and
//! the converter's draw parameters for the vertex stage. A draw of
//! `ExecuteIndirect` takes its counts from the record on the GPU, and the
//! record is the converter's draw parameters too.

use std::collections::HashMap;

use super::*;
use cmds::{Cmds, Out};
use submit::{Batch, Open};
use tarpon_metal::render::{
    self as rm, Chain, ColorAttachment, DepthAttachment, RenderPassInfo, StencilAttachment, cmd,
    stage,
};
use tarpon_metal::{CmdBase, Size, USAGE_READ, USAGE_SAMPLE, USAGE_WRITE, bind};

/// The converter's draw-argument and draw-uniform buffer indices
/// (`kIRArgumentBufferDrawArgumentsBindPoint`, `...UniformsBindPoint`).
const DRAW_ARGUMENTS: u8 = 4;
const DRAW_UNIFORMS: u8 = 5;

/// The graphics state a list sets.
#[derive(Default)]
pub(crate) struct Gfx {
    pub colors: Vec<views::Target>,
    pub depth: Option<views::Target>,
    pub topology: D3D_PRIMITIVE_TOPOLOGY,
    pub viewports: Vec<D3D12_VIEWPORT>,
    pub scissors: Vec<RECT>,
    vbs: [Option<D3D12_VERTEX_BUFFER_VIEW>; 32],
    vbs_mask: u32,
    pub ib: Option<D3D12_INDEX_BUFFER_VIEW>,
    pub blend: [f32; 4],
    pub stencil_ref: u32,
    pub roots: exec::Roots,
    /// The roots' generation (`Batch::next_generation`).
    pub roots_generation: u64,
}

impl Gfx {
    #[inline]
    pub(crate) fn set_vb(&mut self, slot: u32, view: D3D12_VERTEX_BUFFER_VIEW) {
        if let Some(entry) = self.vbs.get_mut(slot as usize) {
            *entry = Some(view);
            self.vbs_mask |= 1u32 << slot;
        }
    }

    #[inline]
    pub(crate) fn vb(&self, slot: u32) -> Option<&D3D12_VERTEX_BUFFER_VIEW> {
        self.vbs.get(slot as usize).and_then(Option::as_ref)
    }

    pub(crate) fn reset(&mut self, roots_generation: u64) {
        self.colors.clear();
        self.depth = None;
        self.topology = D3D_PRIMITIVE_TOPOLOGY(0);
        self.viewports.clear();
        self.scissors.clear();
        let mut mask = self.vbs_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.vbs[slot] = None;
        }
        self.vbs_mask = 0;
        self.ib = None;
        self.blend = [1.0; 4];
        self.stencil_ref = 0;
        self.roots.clear();
        self.roots_generation = roots_generation;
    }
}

/// What a render encoder was given by the draws so far, where
/// `submit::lean`: a draw leaves out what is the same. Nothing is known
/// at first, nor after a geometry pipeline's draw, which sets buffers of
/// its own.
pub(crate) struct Bound {
    on: bool,
    pso: Option<Handle>,
    dsso: Option<(Handle, u8)>,
    raster: Option<(u8, u8, u8, u8, u32, u32, u32)>,
    blend: Option<([u32; 4], u8)>,
    viewports: Option<(Vec<D3D12_VIEWPORT>, Vec<RECT>)>,
    /// By stage (`cmd::SET_VERTEX_BUFFER` and the rest, [`stage_of`]) and
    /// index: buffer and offset.
    buffers: [[Option<(Handle, u64)>; BUFFER_SLOTS]; 4],
    /// The last pipeline variant: (pipeline, strides and how many, its
    /// Metal pipeline).
    variant: Option<(usize, [u32; 32], usize, Handle)>,
}

const BUFFER_SLOTS: usize = 48;

/// A render stage's place in [`Bound::buffers`], by its set-buffer command.
fn stage_of(kind: u16) -> usize {
    match kind {
        cmd::SET_VERTEX_BUFFER => 0,
        cmd::SET_FRAGMENT_BUFFER => 1,
        cmd::SET_MESH_BUFFER => 2,
        _ => 3,
    }
}

impl Bound {
    fn new() -> Bound {
        Bound {
            on: submit::lean() && residency::active(),
            pso: None,
            dsso: None,
            raster: None,
            blend: None,
            viewports: None,
            buffers: [[None; BUFFER_SLOTS]; 4],
            variant: None,
        }
    }

    fn reset(&mut self) {
        self.reset_with(submit::lean() && residency::active());
    }

    fn reset_with(&mut self, on: bool) {
        self.on = on;
        self.pso = None;
        self.dsso = None;
        self.raster = None;
        self.blend = None;
        self.viewports = None;
        self.buffers = [[None; BUFFER_SLOTS]; 4];
        self.variant = None;
    }

    /// Whether `value` must be given (not known to be there), which it
    /// then is.
    fn wants<T: PartialEq>(on: bool, known: &mut Option<T>, value: T) -> bool {
        if on && known.as_ref() == Some(&value) {
            return false;
        }
        *known = Some(value);
        true
    }

    /// Forgets the last pipeline variant (named by its pipeline object's
    /// address, which another may take once its list is done).
    pub(crate) fn forget_variant(&mut self) {
        self.variant = None;
    }

    /// Pushes a set-buffer command unless the encoder has that buffer at
    /// that offset already.
    fn set_buffer(&mut self, chain: &mut Out, kind: u16, buffer: Handle, offset: u64, index: u8) {
        if let Some(known) = self.buffers[stage_of(kind)].get_mut(usize::from(index))
            && !Bound::wants(self.on, known, (buffer, offset))
        {
            return;
        }
        set_buffer(chain, kind, buffer, offset, index);
    }
}

/// A shared Metal buffer an arena hands out in pieces: (buffer, CPU
/// address, bytes).
pub(crate) struct Chunk(Handle, *mut u8, u64);

/// Shared memory handed out in pieces, given back together once the GPU is
/// done with all of them ([`recycle`]).
#[derive(Default)]
pub(crate) struct Arena {
    chunks: Vec<Chunk>,
    used: u64,
}

const CHUNK: u64 = 64 << 10;

/// Chunks of [`CHUNK`] bytes the GPU is done with, for arenas to take
/// again rather than make new buffers.
struct Free(Vec<Chunk>);

// SAFETY: the buffers are Metal objects; their CPU addresses are only
// written by the arena that takes one.
unsafe impl Send for Free {}

static FREE: Mutex<Free> = Mutex::new(Free(Vec::new()));

/// At most this many free chunks are kept (16 MiB).
const FREE_MAX: usize = 256;

impl Arena {
    /// `len` zeroed bytes, 256-byte aligned: (buffer, offset, CPU address).
    pub fn take(&mut self, gpu: &Gpu, len: u64) -> Option<(Handle, u64, *mut u8)> {
        let len = len.max(16).next_multiple_of(256);
        let fits = self.chunks.last().is_some_and(|c| self.used + len <= c.2);
        if !fits {
            let _t = prof::time(prof::P::NewChunk);
            let reused = (len <= CHUNK)
                .then(|| FREE.lock().unwrap_or_else(|e| e.into_inner()).0.pop())
                .flatten();
            let chunk = match reused {
                Some(c) => c,
                None => {
                    let size = len.max(CHUNK);
                    let (b, _, cpu) = gpu.wm.new_buffer(
                        gpu.device,
                        size,
                        tarpon_metal::STORAGE_SHARED | crate::untracked(),
                    )?;
                    // A Metal 4 encoder reads what its argument table names
                    // only through the residency sets (D6): the chunk joins
                    // the set where every other allocation joins it, or a
                    // run's kernels read none of it.
                    residency::add(b);
                    Chunk(b, cpu, size)
                }
            };
            self.chunks.push(chunk);
            self.used = 0;
        }
        let c = self.chunks.last()?;
        let (b, cpu) = (c.0, c.1);
        let offset = self.used;
        self.used += len;
        // SAFETY: inside the chunk (offset + len <= its size).
        let at = unsafe { cpu.add(offset as usize) };
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(at, 0, len as usize) };
        Some((b, offset, at))
    }

    /// The chunks handed out so far, for [`recycle`] once the GPU is done
    /// with them; the arena starts again empty.
    pub fn take_chunks(&mut self) -> Vec<Chunk> {
        self.used = 0;
        std::mem::take(&mut self.chunks)
    }

    /// Whether it has handed out memory since its chunks were last taken.
    pub fn holds(&self) -> bool {
        !self.chunks.is_empty()
    }
}

/// Keeps `chunks` (the GPU is done with them) for arenas to take again, or
/// releases them.
pub(crate) fn recycle(gpu: &Gpu, chunks: Vec<Chunk>) {
    let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
    for c in chunks {
        if c.2 == CHUNK && free.0.len() < FREE_MAX {
            free.0.push(c);
        } else {
            // The chunk leaves the set here: `residency::release` takes the
            // arena's reference with it and gives the buffer back once the
            // work sent before is done (a chunk kept in `FREE` stays in the
            // set for the next take).
            residency::release(gpu, c.0);
        }
    }
}

/// An open render pass.
pub(crate) struct Pass {
    /// Its encoder; 0 while it is put off (`actions`), until the pass ends
    /// or a draw needs it (`submit::Batch::pass_encoder`).
    pub encoder: Handle,
    /// Its description while its encoder is put off, or (counted) until
    /// it ends.
    pub info: Option<Box<RenderPassInfo>>,
    /// Its encoder put off was made before its end (a draw needed it).
    pub early: bool,
    /// The command of the lists (`actions::Cursor`) that last wrote it: its
    /// last draw, or where it opened.
    pub last: (usize, usize),
    /// A draw in it tests or writes stencil (`actions`, counted).
    pub stencil_used: bool,
    /// Its depth is our scratch depth (`scratch_depth`).
    pub scratch: bool,
    /// It only clears (`clear`, `clear_now`).
    pub clear_only: bool,
    pub(crate) colors: Vec<views::Target>,
    pub(crate) depth: Option<views::Target>,
    width: u32,
    height: u32,
    /// Its label, where GPU work is labelled (`debug`).
    pub label: Option<String>,
    /// Draws encoded in it so far.
    pub draws: u32,
    /// The first and the latest draws' descriptions, where GPU work is
    /// labelled, for the report of a pass that fails.
    pub notes: Vec<String>,
    /// Its first draw's pipeline, where `submit::profile`.
    pub first: Option<String>,
    /// What its draws gave it so far.
    pub bound: Box<Bound>,
}

/// Gives the render encoder `encoder` the draws kept for it in `pending`
/// (`submit::batched`).
pub(crate) fn flush(gpu: &Gpu, encoder: Handle, pending: &mut Cmds) {
    if let Some(head) = pending.link() {
        let _t = prof::time(prof::P::DrawMetal);
        // SAFETY: a winemetal call on the pass's encoder; the commands and
        // what they point to live until it returns.
        unsafe { (gpu.wm.MTLRenderCommandEncoder_encodeCommands)(encoder, head) };
    }
    pending.clear();
}

impl Pass {
    /// Its targets' sizes and formats, for the profile.
    pub fn targets(&self) -> String {
        let mut t = format!("{}x{}", self.width, self.height);
        for c in &self.colors {
            t += &format!(" f{}", c.format);
        }
        if let Some(d) = &self.depth {
            t += &format!(" ds f{}", d.format);
        }
        t
    }
}

/// The bits of each channel of an integer `MTLPixelFormat`, and whether it
/// is signed; `None` for the others.
fn integer_channels(metal: u32) -> Option<([u32; 4], bool)> {
    Some(match metal {
        13 | 33 | 73 => ([8; 4], false),
        14 | 34 | 74 => ([8; 4], true),
        23 | 63 | 113 => ([16; 4], false),
        24 | 64 | 114 => ([16; 4], true),
        53 | 103 | 123 => ([32; 4], false),
        54 | 104 | 124 => ([32; 4], true),
        91 => ([10, 10, 10, 2], false),
        _ => return None,
    })
}

/// D3D12's clear colour as Metal's for a target of `metal`: on an integer
/// format each channel converts as D3D12 converts it, saturating (NaN to
/// 0, infinity to the largest value), as Metal leaves values out of range
/// (or not numbers) undefined. GTA clears a 32-bit unsigned target to
/// infinity before keeping minimums in it; Metal cleared it to 0, and
/// nothing was ever smaller.
fn clear_value(metal: u32, c: [f32; 4]) -> [f64; 4] {
    let Some((bits, signed)) = integer_channels(metal) else {
        return c.map(f64::from);
    };
    let mut out = [0.0; 4];
    for (i, v) in c.iter().enumerate() {
        let (lo, hi) = if signed {
            (
                -(2f64.powi(bits[i] as i32 - 1)),
                2f64.powi(bits[i] as i32 - 1) - 1.0,
            )
        } else {
            (0.0, 2f64.powi(bits[i] as i32) - 1.0)
        };
        out[i] = if v.is_nan() {
            0.0
        } else {
            f64::from(*v).clamp(lo, hi).trunc()
        };
    }
    out
}

/// The samples of a pass over `colors` and `depth`: their textures'
/// (which D3D12 has agree), 1 without attachments.
pub(crate) fn pass_samples(colors: &[views::Target], depth: Option<&views::Target>) -> u8 {
    colors
        .iter()
        .chain(depth)
        .map(|t| t.samples.max(1))
        .max()
        .unwrap_or(1)
}

/// The Metal render pass over `colors` and `depth`, loading (or clearing
/// to `clear`) and storing them, and its size: `area` where there is no
/// attachment (a draw that only writes UAVs rasterizes its viewport).
pub(crate) fn pass_info(
    colors: &[views::Target],
    depth: Option<views::Target>,
    clear: Option<&Clear>,
    area: Option<(u32, u32)>,
) -> (RenderPassInfo, u32, u32) {
    let mut info = RenderPassInfo::default();
    let (mut width, mut height) = (u32::MAX, u32::MAX);
    for (i, t) in colors.iter().enumerate().take(8) {
        let mut a = ColorAttachment {
            texture: t.texture,
            load_action: rm::LOAD,
            store_action: rm::STORE,
            level: u16::from(t.level),
            slice: t.slice,
            ..Default::default()
        };
        if let Some(Clear::Color(c)) = clear {
            a.load_action = rm::LOAD_CLEAR;
            let [r, g, b, alpha] = clear_value(u32::from(t.format), *c);
            a.clear_color = rm::ClearColor { r, g, b, a: alpha };
        }
        info.colors[i] = a;
        width = width.min(t.width);
        height = height.min(t.height);
    }
    if let Some(t) = depth {
        let (depth_load, stencil_load, value, stencil) = match clear {
            Some(Clear::Depth(d, s)) => (
                if d.is_some() {
                    rm::LOAD_CLEAR
                } else {
                    rm::LOAD
                },
                if s.is_some() {
                    rm::LOAD_CLEAR
                } else {
                    rm::LOAD
                },
                d.unwrap_or(0.0),
                s.unwrap_or(0),
            ),
            _ => (rm::LOAD, rm::LOAD, 0.0, 0),
        };
        info.depth = DepthAttachment {
            texture: t.texture,
            load_action: depth_load,
            store_action: rm::STORE,
            level: u16::from(t.level),
            slice: t.slice,
            depth_plane: 0,
            clear_depth: value,
        };
        if u32::from(t.format) == formats::DEPTH32_STENCIL8 {
            info.stencil = StencilAttachment {
                texture: t.texture,
                load_action: stencil_load,
                store_action: rm::STORE,
                level: u16::from(t.level),
                slice: t.slice,
                depth_plane: 0,
                clear_stencil: stencil,
            };
        }
        width = width.min(t.width);
        height = height.min(t.height);
    }
    if width == u32::MAX {
        (width, height) = area.unwrap_or((1, 1));
    }
    info.render_target_width = width;
    info.render_target_height = height;
    // The attachments' samples: a pass of multisampled targets declared as
    // one of a single sample (as it was) disagrees with its attachments.
    info.default_raster_sample_count = pass_samples(colors, depth.as_ref());
    if info.default_raster_sample_count <= 1
        && let Some((tw, th)) = pass_tile(width, height)
    {
        info.tile_width = tw;
        info.tile_height = th;
    }
    // Views over several slices render layered: a shader's
    // SV_RenderTargetArrayIndex picks the slice (from each view's first).
    let layers = colors
        .iter()
        .chain(depth.as_ref())
        .map(|t| t.count)
        .min()
        .unwrap_or(1);
    if layers > 1 {
        info.render_target_array_length = layers.min(u16::from(u8::MAX)) as u8;
    }
    (info, width, height)
}

/// `TARPON_PASS_TILE=16x16` (off by default; `TARPON_PASS_TILE_PIXELS=n` sets the largest target it applies to,
/// default 65536 = 256x256): the tile of a render pass over a small target. Metal's default tile of 32x32 puts an
/// 80x45 target into six tiles, so a pass whose pixels run long dependent chains lands on a handful of cores; with
/// 16x16 it spreads over 15 tiles (synthetic pass on the M5 Max: 4.2 ms -> 1.2 ms for 2400 dependent loads per
/// pixel, the speed of a compute dispatch). The tile does not change what the pass renders. Metal accepts only
/// 16x16, 32x16 and 32x32 here (others fail validation), so only those are taken.
pub(crate) fn pass_tile(width: u32, height: u32) -> Option<(u8, u8)> {
    static SPEC: std::sync::OnceLock<Option<((u8, u8), u64)>> = std::sync::OnceLock::new();
    let spec = SPEC.get_or_init(|| {
        let tile = parse_tile(std::env::var("TARPON_PASS_TILE").ok().as_deref())?;
        let limit = std::env::var("TARPON_PASS_TILE_PIXELS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(65_536);
        Some((tile, limit))
    });
    let &((tw, th), limit) = spec.as_ref()?;
    pixels_within(width, height, limit).then_some((tw, th))
}

fn pixels_within(width: u32, height: u32, limit: u64) -> bool {
    u64::from(width) * u64::from(height) <= limit
}

/// `16x16`, `32x16` or `32x32`, the tiles Metal accepts for a pass; anything else (and an unset variable) is no tile.
fn parse_tile(value: Option<&str>) -> Option<(u8, u8)> {
    match value? {
        "16x16" => Some((16, 16)),
        "32x16" => Some((32, 16)),
        "32x32" => Some((32, 32)),
        _ => None,
    }
}

/// Opens a pass over `colors` and `depth` in `batch`, loading (or clearing
/// to `clear`) and storing them, of `area` without them; whether it opened.
fn open(
    gpu: &Gpu,
    batch: &mut Batch,
    colors: &[views::Target],
    depth: Option<views::Target>,
    clear: Option<&Clear>,
    area: Option<(u32, u32)>,
    scratch: bool,
) -> bool {
    let (mut info, width, height) = pass_info(colors, depth, clear, area);
    // `TARPON_D3D12_CLEARS_AHEAD`: the clears kept of this pass's
    // attachments become their load actions; the others are passes of
    // their own first (this pass's draws may read what they clear).
    if !batch.pending_clears.is_empty() {
        let kept = std::mem::take(&mut batch.pending_clears);
        let mut folded = Vec::new();
        for (t, c) in kept {
            if clear.is_none()
                && area.is_none()
                && folds(&t, colors, depth.as_ref(), (width, height))
            {
                folded.push((t, c));
            } else {
                clear_now(gpu, batch, &t, c);
            }
        }
        for (t, c) in &folded {
            fold_clear(&mut info, colors, depth.as_ref(), t, c);
            submit::add_kept(submit::S::ClearsFolded, 1);
        }
    }
    // Attachments the title discarded whole since anything else could
    // write them (`discards`).
    if !batch.discarded.is_empty() {
        take_discards(batch, &mut info, colors, depth.as_ref(), (width, height));
    }
    actions::opened(&info, colors, depth.as_ref(), clear.is_some());
    // A draw pass's encoder put off to its end, where its store actions
    // are known (`actions`): only where its draws are kept for it until
    // then.
    batch.end_why = Some(if clear.is_some() {
        actions::EndWhy::Clear
    } else {
        actions::EndWhy::Target
    });
    let later = clear.is_none()
        && (actions::on() || actions::memoryless())
        && batch.batching_encoders()
        && debug::msc(gpu).is_none();
    let encoder = if later {
        if !batch.render_later(&info) {
            return false;
        }
        0
    } else {
        let Some(encoder) = batch.render(&mut info) else {
            eprintln!("tarpon-d3d12: Metal refused a render pass");
            return false;
        };
        encoder
    };
    batch.note_pass(colors, depth, clear.is_some());
    if labels::on() {
        batch.names.begin_encoder("pass", debug::next());
    }
    batch.trace_open(encoder, "pass");
    // With `TARPON_FAULT_TRACE` too: a faulted pass names its attachments
    // (texture handles, as the trace's `new texture h=` lines).
    let label = debug::status_msc(gpu).map(|m| {
        let target = |t: &views::Target| {
            format!(
                "{:#x} {}x{} f{} l{} s{}",
                t.texture, t.width, t.height, t.format, t.level, t.slice
            )
        };
        let mut label = format!("pass {} {width}x{height}", debug::next());
        for (i, t) in colors.iter().enumerate() {
            label += &format!(" rt{i}={}", target(t));
        }
        if let Some(t) = &depth {
            label += &format!(" ds={}", target(t));
        }
        if clear.is_some() {
            label += " (clear)";
        }
        m.label(encoder, &label);
        label
    });
    let bound = match batch.bound_pool.take() {
        Some(mut b) => {
            b.reset();
            b
        }
        None => Box::new(Bound::new()),
    };
    batch.open = Open::Render(Pass {
        encoder,
        info: (later || actions::counting()).then(|| Box::new(info)),
        early: false,
        last: batch.cursor.here(),
        stencil_used: false,
        scratch,
        clear_only: clear.is_some(),
        colors: colors.to_vec(),
        depth,
        width,
        height,
        label,
        draws: 0,
        notes: Vec::new(),
        first: None,
        bound,
    });
    true
}

/// `TARPON_D3D12_DISCARDS=1` (off by default): an attachment the title
/// discarded whole (`DiscardResource`) is not loaded by the next render
/// pass that has it attached at its size (`MTLLoadActionDontCare`), where
/// nothing else came between that could write it: no compute or blit
/// encoder, no barrier (`Batch::discarded`), and no draw into it in a pass
/// open across the discard. D3D12 leaves a discarded resource's contents
/// undefined until they are written; a tile-based GPU otherwise loads every
/// touched tile of it.
pub(crate) fn discards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_D3D12_DISCARDS").is_ok_and(|v| v == "1")
            || actions::pass_actions() == actions::PassActions::On
    })
}

/// The pass over `colors` and `depth` of `size` in `info`: its attachments
/// discarded whole and not cleared are not loaded (where [`discards`]),
/// and leave [`Batch::discarded`].
fn take_discards(
    batch: &mut Batch,
    info: &mut RenderPassInfo,
    colors: &[views::Target],
    depth: Option<&views::Target>,
    size: (u32, u32),
) {
    let whole = |t: &views::Target| (t.width, t.height) == size && t.count <= 1 && t.level == 0;
    let mut take = |texture: Handle, t: &views::Target| -> bool {
        let base = textures::base_of(texture);
        let Some(i) = batch.discarded.iter().position(|&d| d == base) else {
            return false;
        };
        if !whole(t) {
            return false;
        }
        batch.discarded.swap_remove(i);
        submit::add(submit::S::DiscardLoads, 1);
        discards()
    };
    for (i, t) in colors.iter().enumerate().take(8) {
        if info.colors[i].load_action == rm::LOAD && take(t.texture, t) {
            info.colors[i].load_action = rm::LOAD_DONT_CARE;
        }
    }
    if let Some(t) = depth {
        let stencil = info.stencil.texture != 0;
        let loads = info.depth.load_action == rm::LOAD
            && (!stencil || info.stencil.load_action == rm::LOAD);
        if loads && take(t.texture, t) {
            info.depth.load_action = rm::LOAD_DONT_CARE;
            if stencil {
                info.stencil.load_action = rm::LOAD_DONT_CARE;
            }
        }
    }
}

/// `TARPON_D3D12_CLEARS_AHEAD=1` (off by default): a clear of a whole
/// target is not made a render pass of its own at once but kept
/// ([`Batch::pending_clears`]) and taken by the next render pass that has
/// the target as an attachment, as that attachment's load action: the same
/// texels, without the clear pass's store and the draw pass's load of them
/// (a tile-based GPU stores and loads whole attachments per pass; Grand
/// Theft Auto VI clears 34 targets a frame). Anything else that could read
/// the target comes behind the clear as before: a kept clear is made a
/// pass of its own before any compute or blit encoder, before a render
/// pass that does not take it (other targets, another size, a view over
/// several slices), before recorded Metal work and at the batch's end; and
/// no encoder stays open across a clear, so no draw of an open pass runs
/// between a clear and its pass. `2` also makes the kept clears that become
/// passes share them ([`flush_clears`]).
pub(crate) fn clears_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_D3D12_CLEARS_AHEAD").is_ok_and(|v| v == "1" || v == "2")
    })
}

/// Whether a pass over `colors` and `depth` of `size` takes a kept clear of
/// `t` as a load action: `t` is one of its attachments, viewed as one
/// slice, and the pass is as large as it.
fn folds(
    t: &views::Target,
    colors: &[views::Target],
    depth: Option<&views::Target>,
    size: (u32, u32),
) -> bool {
    (t.width, t.height) == size
        && colors.iter().chain(depth).all(|a| a.count <= 1)
        && colors.iter().take(8).chain(depth).any(|a| same_view(a, t))
}

/// The same texels of the same texture.
fn same_view(a: &views::Target, b: &views::Target) -> bool {
    a.texture == b.texture && a.level == b.level && a.slice == b.slice && a.format == b.format
}

/// Makes a kept clear `c` of `t` the load action of `t`'s attachment in
/// `info`, the pass over `colors` and `depth` ([`folds`]).
fn fold_clear(
    info: &mut RenderPassInfo,
    colors: &[views::Target],
    depth: Option<&views::Target>,
    t: &views::Target,
    c: &Clear,
) {
    match c {
        Clear::Color(color) => {
            for (i, a) in colors.iter().enumerate().take(8) {
                if same_view(a, t) {
                    info.colors[i].load_action = rm::LOAD_CLEAR;
                    let [r, g, b, alpha] = clear_value(u32::from(a.format), *color);
                    info.colors[i].clear_color = rm::ClearColor { r, g, b, a: alpha };
                }
            }
        }
        Clear::Depth(d, s) => {
            if depth.is_some_and(|a| same_view(a, t)) {
                if let Some(d) = d {
                    info.depth.load_action = rm::LOAD_CLEAR;
                    info.depth.clear_depth = *d;
                }
                if let Some(s) = s
                    && u32::from(t.format) == formats::DEPTH32_STENCIL8
                {
                    info.stencil.load_action = rm::LOAD_CLEAR;
                    info.stencil.clear_stencil = *s;
                }
            }
        }
    }
}

/// Keeps a clear `to` of `t` for the next pass: over one of the same
/// texels kept before, it takes its place (a depth clear only for the
/// planes it clears).
fn keep_clear(kept: &mut Kept, t: views::Target, to: Clear) {
    for (k, c) in kept.iter_mut() {
        if !same_view(k, &t) {
            continue;
        }
        match (c, to) {
            (Clear::Color(c), Clear::Color(to)) => *c = to,
            (Clear::Depth(d, s), Clear::Depth(to_d, to_s)) => {
                *d = to_d.or(*d);
                *s = to_s.or(*s);
            }
            _ => continue,
        }
        return;
    }
    kept.push((t, to));
}

/// The clears kept become passes of their own, in the order they came;
/// with `TARPON_D3D12_CLEARS_AHEAD=2`, those of targets of one size and
/// sample count share a pass (up to eight colour targets and one depth, no
/// texture twice): each its attachment's load action, as a pass that takes
/// them would. They clear different textures, in any order alike.
pub(crate) fn flush_clears(batch: &mut Batch) {
    let gpu = batch.gpu;
    let mut kept = std::mem::take(&mut batch.pending_clears);
    if clears_merged() {
        while !kept.is_empty() {
            let (group, rest) = merge_clears(kept);
            kept = rest;
            if let [(t, c)] = group[..] {
                clear_now(gpu, batch, &t, c);
                continue;
            }
            submit::add_kept(submit::S::ClearsMerged, group.len() as u64);
            let colors: Vec<views::Target> = group
                .iter()
                .filter(|(_, c)| matches!(c, Clear::Color(_)))
                .map(|(t, _)| *t)
                .collect();
            let depth = group
                .iter()
                .find(|(_, c)| matches!(c, Clear::Depth(..)))
                .map(|(t, _)| *t);
            // The pass takes every one as its attachment's load action.
            batch.pending_clears = group;
            if open(gpu, batch, &colors, depth, None, None, false) {
                // It only clears: it stores what it cleared
                // (`TARPON_D3D12_DISCARD_STORES`), whatever read the
                // targets settled it.
                if let Open::Render(p) = &mut batch.open {
                    p.clear_only = true;
                }
                batch.end_why = Some(actions::EndWhy::ClearOnly);
                batch.end();
            }
            // Any it did not take (none: they are its attachments, at its
            // size) as passes of their own.
            for (t, c) in std::mem::take(&mut batch.pending_clears) {
                clear_now(gpu, batch, &t, c);
            }
        }
        return;
    }
    for (t, c) in kept {
        clear_now(gpu, batch, &t, c);
    }
}

/// Clears kept for the next pass, in order ([`Batch::pending_clears`]).
type Kept = Vec<(views::Target, Clear)>;

/// Of `kept`, the clears that share a pass with the first
/// ([`flush_clears`]): of targets of its size and sample count, one slice
/// each, up to eight colour targets and one depth, no texture twice; and
/// the rest, in their order.
fn merge_clears(kept: Kept) -> (Kept, Kept) {
    let Some(&(first, _)) = kept.first() else {
        return (Vec::new(), Vec::new());
    };
    let key = (first.width, first.height, first.samples);
    let (mut colors, mut depth) = (0, false);
    let mut textures: Vec<Handle> = Vec::new();
    let (mut group, mut rest) = (Vec::new(), Vec::new());
    for (t, c) in kept {
        let fits =
            (t.width, t.height, t.samples) == key && t.count <= 1 && !textures.contains(&t.texture);
        let taken = fits
            && match c {
                Clear::Color(_) if colors < 8 => {
                    colors += 1;
                    true
                }
                Clear::Depth(..) if !depth => {
                    depth = true;
                    true
                }
                _ => false,
            };
        if taken {
            textures.push(t.texture);
            group.push((t, c));
        } else {
            rest.push((t, c));
        }
    }
    (group, rest)
}

/// `TARPON_D3D12_CLEARS_AHEAD=2`: [`clears_ahead`], and the kept clears
/// made passes share them ([`flush_clears`]).
fn clears_merged() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_CLEARS_AHEAD").is_ok_and(|v| v == "2"))
}

/// A kept clear of one target as a pass of its own.
fn clear_now(gpu: &Gpu, batch: &mut Batch, t: &views::Target, c: Clear) {
    let opened = match c {
        Clear::Color(_) => open(
            gpu,
            batch,
            std::slice::from_ref(t),
            None,
            Some(&c),
            None,
            false,
        ),
        Clear::Depth(..) => open(gpu, batch, &[], Some(*t), Some(&c), None, false),
    };
    if opened {
        batch.end_why = Some(actions::EndWhy::ClearOnly);
        batch.end();
    }
}

/// What a clear-only pass clears its targets to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Clear {
    Color([f32; 4]),
    Depth(Option<f32>, Option<u8>),
}

/// Clears `colors` or `depth` in a pass of its own, every slice of a view
/// over several (one pass each).
pub(crate) fn clear(
    gpu: &Gpu,
    batch: &mut Batch,
    colors: &[views::Target],
    depth: Option<views::Target>,
    to: Clear,
) {
    let count = colors
        .iter()
        .chain(depth.as_ref())
        .map(|t| t.count)
        .max()
        .unwrap_or(1);
    // `TARPON_PASS_ACTIONS=1`: a clear of one target, one slice, that the
    // lists replace before anything reads it is no pass at all.
    if let ([t], None) | ([], Some(t)) = (colors, depth.as_ref())
        && t.count <= 1
        && actions::clear_is_dead(&batch.cursor, t, &to)
    {
        actions::clear_dropped();
        return;
    }
    if clears_ahead() {
        // One target, one slice: kept for the next pass, with nothing open
        // that could draw between the clear and that pass.
        let one = match (colors, depth.as_ref()) {
            ([t], None) | ([], Some(t)) if t.count <= 1 => Some(*t),
            _ => None,
        };
        if let Some(t) = one {
            batch.end();
            keep_clear(&mut batch.pending_clears, t, to);
            return;
        }
        // Not kept: behind those that are.
        flush_clears(batch);
    }
    for k in 0..count.max(1) {
        let one = |t: &views::Target| views::Target {
            slice: t.slice + k.min(t.count.saturating_sub(1)),
            count: 1,
            ..*t
        };
        let colors: Vec<views::Target> = colors.iter().map(one).collect();
        if open(
            gpu,
            batch,
            &colors,
            depth.as_ref().map(one),
            Some(&to),
            None,
            false,
        ) {
            batch.end_why = Some(actions::EndWhy::ClearOnly);
            batch.end();
        }
    }
}

/// A depth texture for pipelines that test or write depth while no
/// depth-stencil view is set (D3D12 drops what they write; Metal wants an
/// attachment of the pipeline's format), of the color targets' `samples`.
fn scratch_depth(
    gpu: &Gpu,
    format: u32,
    width: u32,
    height: u32,
    samples: u8,
) -> Option<views::Target> {
    type Made = HashMap<(u32, u32, u32, u8), Handle>;
    static MADE: Mutex<Option<Made>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    let samples = samples.max(1);
    let key = (format, width, height, samples);
    let texture = match made.get(&key) {
        Some(&t) => t,
        None => {
            let mut info = tarpon_metal::TextureInfo {
                pixel_format: format,
                width,
                height,
                depth: 1,
                array_length: 1,
                bits: tarpon_metal::TextureInfo::bits(
                    if samples > 1 {
                        tarpon_metal::texture_type::D2_MS
                    } else {
                        tarpon_metal::texture_type::D2
                    },
                    1,
                    u32::from(samples),
                    tarpon_metal::texture_usage::RENDER_TARGET,
                ),
                options: tarpon_metal::STORAGE_PRIVATE | crate::untracked(),
                ..Default::default()
            };
            // SAFETY: a winemetal call; `info` outlives it.
            let t = unsafe { (gpu.wm.MTLDevice_newTexture)(gpu.device, &mut info) };
            if t == 0 {
                return None;
            }
            made.insert(key, t);
            t
        }
    };
    Some(views::Target {
        texture,
        level: 0,
        samples,
        slice: 0,
        format: format as u16,
        count: 1,
        width,
        height,
    })
}

/// The size a pass with no attachment takes: what its viewports and
/// scissors reach, at least one texel, at most Metal's 16384.
fn attachmentless_area(gfx: &Gfx) -> (u32, u32) {
    let (mut w, mut h) = (1u32, 1u32);
    for v in &gfx.viewports {
        w = w.max((v.TopLeftX + v.Width).ceil().clamp(1.0, 16384.0) as u32);
        h = h.max((v.TopLeftY + v.Height).ceil().clamp(1.0, 16384.0) as u32);
    }
    for r in &gfx.scissors {
        w = w.max(r.right.clamp(1, 16384) as u32);
        h = h.max(r.bottom.clamp(1, 16384) as u32);
    }
    (w, h)
}

/// One draw's kind and counts.
pub(crate) enum Kind {
    Draw {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    Mesh([u32; 3]),
}

/// `WMTPrimitiveType` of a D3D topology, or `None` for those Metal lacks
/// (adjacency, patches).
fn primitive(t: D3D_PRIMITIVE_TOPOLOGY) -> Option<u8> {
    match t {
        D3D_PRIMITIVE_TOPOLOGY_POINTLIST => Some(0),
        D3D_PRIMITIVE_TOPOLOGY_LINELIST => Some(1),
        D3D_PRIMITIVE_TOPOLOGY_LINESTRIP => Some(2),
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST => Some(3),
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP => Some(4),
        _ => None,
    }
}

fn set_buffer(chain: &mut Out, kind: u16, buffer: Handle, offset: u64, index: u8) {
    chain.push(rm::SetBuffer {
        base: CmdBase::new(kind),
        buffer,
        offset,
        index,
    });
}

/// Whether draws of `pipeline` can take their counts from a buffer on the
/// GPU (a geometry pipeline works out its groups from them on the CPU).
pub(crate) fn counts_on_gpu(pipeline: Option<&ID3D12PipelineState>) -> bool {
    pipeline
        .and_then(|p| p.cast_object_ref::<Pipeline>().ok())
        .and_then(|p| p.graphics.as_deref())
        .is_some_and(|g| g.geometry.is_none())
}

/// A geometry pipeline's geometry, if `pipeline` is one.
pub(crate) fn geometry_of(pipeline: Option<&ID3D12PipelineState>) -> Option<&graphics::Geometry> {
    pipeline
        .and_then(|p| p.cast_object_ref::<Pipeline>().ok())
        .and_then(|p| p.graphics.as_deref())
        .and_then(|g| g.geometry.as_ref())
}

/// Encodes one draw of the list's pipeline with `gfx`, into the batch's
/// pass (opened or reopened for the targets as needed). With `indirect`,
/// the draw's counts are the record at that buffer and offset (D3D12's
/// arguments of the draw's kind), and those of `kind` are not used; a
/// geometry pipeline's draw then also takes its groups from `groups`
/// ([`exec`]'s kernel's: three words, then for a draw that is not indexed
/// the record again, which it takes as its arguments).
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw(
    gpu: &Gpu,
    batch: &mut Batch,
    pipeline: Option<&ID3D12PipelineState>,
    heaps: &[(D3D12_DESCRIPTOR_HEAP_TYPE, Handle, &'static Slots)],
    gfx: &Gfx,
    kind: Kind,
    indirect: Option<(Handle, u64)>,
    groups: Option<(Handle, u64)>,
) {
    let Some(p) = pipeline.and_then(|p| p.cast_object_ref::<Pipeline>().ok()) else {
        stub("a draw without a pipeline");
        return;
    };
    let what = match kind {
        Kind::Draw { .. } => "draw",
        Kind::Indexed { .. } => "indexed",
        Kind::Mesh(_) => "mesh",
    };
    if debug::skip(what) {
        return;
    }
    let Some(g) = p.graphics.as_deref() else {
        stub("a draw with a compute pipeline");
        return;
    };
    if g.mesh != matches!(kind, Kind::Mesh(_)) {
        stub("a draw of a pipeline of the other kind (mesh or vertex)");
        return;
    }
    // Targets: the scratch depth where the pipeline wants depth and none is set.
    let mut depth = gfx.depth;
    if depth.is_none() && g.depth != 0 {
        let (w, h) = gfx.colors.first().map_or_else(
            || {
                gfx.viewports.first().map_or((1, 1), |v| {
                    (
                        (v.TopLeftX + v.Width).max(1.0) as u32,
                        (v.TopLeftY + v.Height).max(1.0) as u32,
                    )
                })
            },
            |t| (t.width, t.height),
        );
        depth = scratch_depth(gpu, g.depth, w, h, pass_samples(&gfx.colors, None));
    }
    // With no attachment, the pass is as large as the viewports and
    // scissors reach (it was one texel, so a draw that writes only UAVs, as
    // a light's tiles are marked, rasterized one pixel).
    let area = (gfx.colors.is_empty() && depth.is_none()).then(|| attachmentless_area(gfx));
    let same = matches!(&batch.open, Open::Render(o)
        if o.colors == gfx.colors && o.depth == depth && area.is_none_or(|a| (o.width, o.height) == a));
    let scratch = gfx.depth.is_none() && depth.is_some();
    if !same && !open(gpu, batch, &gfx.colors, depth, None, area, scratch) {
        return;
    }
    actions::drew(batch, g.stencil);
    // A discard of what the pass draws into is spent (`discards`), also
    // where the pass was open before the discard: a later pass on it loads
    // what this draw wrote.
    if !batch.discarded.is_empty()
        && let Open::Render(p) = &batch.open
    {
        let drawn: Vec<Handle> = p
            .colors
            .iter()
            .chain(p.depth.as_ref())
            .map(|t| textures::base_of(t.texture))
            .collect();
        batch.discarded.retain(|d| !drawn.contains(d));
    }
    // A draw not kept for the pass's end needs its encoder now (`actions`).
    if matches!(&batch.open, Open::Render(p) if p.encoder == 0)
        && !(submit::batched()
            && debug::msc(gpu).is_none()
            && g.geometry.is_none()
            && matches!(&batch.open, Open::Render(p) if p.bound.on))
        && batch.pass_encoder(false) == 0
    {
        return;
    }
    if indirect.is_some() && g.geometry.is_some() && groups.is_none() {
        stub("a geometry pipeline's draw of counts on the GPU without its groups");
        return;
    }
    let variant_t = prof::time(prof::P::Variant);
    let mut strides = [0u32; 32];
    let mut n = 0;
    for slot in g.slots() {
        if n < strides.len() {
            strides[n] = gfx.vb(slot).map_or(0, |v| v.StrideInBytes);
        }
        n += 1;
    }
    let strides = &strides[..n.min(32)];
    let pipeline_key = std::ptr::from_ref(p) as usize;
    let known = match &batch.open {
        Open::Render(pass) if pass.bound.on => pass
            .bound
            .variant
            .as_ref()
            .filter(|(key, s, n, _)| *key == pipeline_key && &s[..*n] == strides)
            .map(|v| v.3),
        _ => None,
    };
    let mut compile_started = None;
    let variant = match known {
        Some(pso) => Ok((pso, false)),
        None => {
            compile_started = Some(std::time::Instant::now());
            submit::phase(submit::Phase::PipelineVariant);
            let variant = g.variant_made(gpu, strides);
            submit::phase(submit::Phase::Encoding);
            if let (Ok((pso, _)), Open::Render(pass)) = (&variant, &mut batch.open)
                && pass.bound.on
            {
                let mut kept = [0; 32];
                kept[..strides.len()].copy_from_slice(strides);
                pass.bound.variant = Some((pipeline_key, kept, strides.len(), *pso));
            }
            variant
        }
    };
    drop(variant_t);
    let (pso, made) = match variant {
        Ok(v) => v,
        Err(why) => {
            eprintln!("tarpon-d3d12: no Metal pipeline for these vertex strides: {why}");
            return;
        }
    };
    if made {
        submit::add(submit::S::DrawCompiles, 1);
        if let Some(started) = compile_started {
            submit::add(
                submit::S::DrawCompileUs,
                started.elapsed().as_micros() as u64,
            );
        }
    }
    batch.drew();
    let Batch {
        open: Open::Render(pass),
        arena,
        args: last_args,
        indirect_params,
        render_pending: pending,
        render_scratch: scratch,
        ..
    } = batch
    else {
        return;
    };
    let pass_lean = pass.bound.on;
    // A geometry pipeline's draw sets buffers of its own: nothing is left
    // out of it (`pass.bound.on = false`), and nothing is known after it
    // (below), while its Metal commands still batch into `render_pending`
    // when `pass_lean` instead of flushing mid-pass through a boxed `Chain`.
    if g.geometry.is_some() {
        pass.bound.reset_with(false);
    }
    let on = pass.bound.on;

    // The top-level argument buffer: where lean, the last one again for the
    // same pipeline and roots.
    let arguments = prof::time(prof::P::Arguments);
    let key = (pipeline_key, gfx.roots_generation);
    let mut used: Vec<(Handle, u32)> = Vec::new();
    let (top, top_offset) = match last_args[0] {
        Some((pipeline, generation, top, offset)) if pass_lean && (pipeline, generation) == key => {
            (top, offset)
        }
        _ => {
            let Some((top, top_offset, cpu)) = arena.take(gpu, p.args_len) else {
                if g.geometry.is_some() {
                    pass.bound.reset();
                }
                return;
            };
            exec::write_roots(cpu, p, &gfx.roots, (!pass_lean).then_some(&mut used));
            if pass_lean {
                last_args[0] = Some((key.0, key.1, top, top_offset));
            }
            (top, top_offset)
        }
    };
    drop(arguments);
    let building = prof::time(prof::P::DrawState);

    // What the bound state notes from here on holds only once the
    // commands are encoded: a draw given up below rewinds `pending` and
    // forgets `pass.bound`. Where `pass_lean`, commands go into the pass's
    // buffers (kept for the next draws where batched), else a chain of
    // their own.
    let batching = submit::batched() && debug::msc(gpu).is_none() && pass_lean;
    let mark = batching.then(|| pending.mark());
    let mut chain = if !pass_lean {
        Out::Chain(Chain::default())
    } else if batching {
        Out::Cmds(pending)
    } else {
        scratch.clear();
        Out::Cmds(scratch)
    };
    let abort = |chain: &mut Out, bound: &mut Bound| {
        if let (Some(m), Out::Cmds(cmds)) = (mark, chain) {
            cmds.rewind(m);
        }
        bound.reset();
    };
    if Bound::wants(on, &mut pass.bound.pso, pso) {
        chain.push(rm::SetPso {
            base: CmdBase::new(cmd::SET_PSO),
            pso,
        });
    }
    let stencil_ref = gfx.stencil_ref as u8;
    if Bound::wants(on, &mut pass.bound.dsso, (g.dsso, stencil_ref)) {
        chain.push(rm::SetDsso {
            base: CmdBase::new(cmd::SET_DSSO),
            dsso: g.dsso,
            stencil_ref,
        });
    }
    let r = &g.raster;
    let raster = (
        r.fill_mode,
        r.cull_mode,
        r.depth_clip_mode,
        r.winding,
        r.depth_bias.to_bits(),
        r.slope_scale.to_bits(),
        r.depth_bias_clamp.to_bits(),
    );
    if Bound::wants(on, &mut pass.bound.raster, raster) {
        chain.push(rm::SetRasterizerState {
            base: CmdBase::new(cmd::SET_RASTERIZER_STATE),
            fill_mode: r.fill_mode,
            cull_mode: r.cull_mode,
            depth_clip_mode: r.depth_clip_mode,
            winding: r.winding,
            depth_bias: r.depth_bias,
            slope_scale: r.slope_scale,
            depth_bias_clamp: r.depth_bias_clamp,
        });
    }
    let [red, green, blue, alpha] = gfx.blend;
    if Bound::wants(
        on,
        &mut pass.bound.blend,
        (gfx.blend.map(f32::to_bits), stencil_ref),
    ) {
        chain.push(rm::SetBlendColor {
            base: CmdBase::new(cmd::SET_BLEND_FACTOR_AND_STENCIL_REF),
            red,
            green,
            blue,
            alpha,
            stencil_ref,
        });
    }
    let (w, h) = (pass.width, pass.height);
    let same_viewports = on
        && pass
            .bound
            .viewports
            .as_ref()
            .is_some_and(|(v, r)| *v == gfx.viewports && *r == gfx.scissors);
    if !same_viewports {
        if on {
            pass.bound.viewports = Some((gfx.viewports.clone(), gfx.scissors.clone()));
        }
        let viewports: Vec<rm::Viewport> = if gfx.viewports.is_empty() {
            vec![rm::Viewport {
                width: f64::from(w),
                height: f64::from(h),
                zfar: 1.0,
                ..Default::default()
            }]
        } else {
            gfx.viewports
                .iter()
                .take(16)
                .map(|v| rm::Viewport {
                    origin_x: f64::from(v.TopLeftX),
                    origin_y: f64::from(v.TopLeftY),
                    width: f64::from(v.Width),
                    height: f64::from(v.Height),
                    znear: f64::from(v.MinDepth),
                    zfar: f64::from(v.MaxDepth),
                })
                .collect()
        };
        let count = viewports.len() as u8;
        let viewports = chain.keep(viewports);
        chain.push(rm::SetViewports {
            base: CmdBase::new(cmd::SET_VIEWPORTS),
            viewports,
            viewport_count: count,
        });
        // Metal wants scissors inside the targets.
        let clamp = |r: &RECT| {
            let x0 = (r.left.max(0) as u64).min(u64::from(w));
            let y0 = (r.top.max(0) as u64).min(u64::from(h));
            let x1 = (r.right.max(0) as u64).clamp(x0, u64::from(w));
            let y1 = (r.bottom.max(0) as u64).clamp(y0, u64::from(h));
            rm::ScissorRect {
                x: x0,
                y: y0,
                width: x1 - x0,
                height: y1 - y0,
            }
        };
        let scissors: Vec<rm::ScissorRect> = if gfx.scissors.is_empty() {
            vec![rm::ScissorRect {
                x: 0,
                y: 0,
                width: u64::from(w),
                height: u64::from(h),
            }]
        } else {
            gfx.scissors.iter().take(16).map(clamp).collect()
        };
        // As many scissors as viewports, which Metal also wants.
        let mut scissors = scissors;
        scissors.resize(
            count as usize,
            *scissors.last().unwrap_or(&rm::ScissorRect::default()),
        );
        let rects = chain.keep(scissors);
        chain.push(rm::SetScissorRects {
            base: CmdBase::new(cmd::SET_SCISSOR_RECTS),
            scissor_rects: rects,
            rect_count: count,
        });
    }

    // The argument buffer and heaps, for every stage the pipeline has.
    let stages: &[(u16, u8)] = if g.mesh || g.geometry.is_some() {
        if g.has_object || g.geometry.is_some() {
            &[
                (cmd::SET_MESH_BUFFER, stage::MESH),
                (cmd::SET_FRAGMENT_BUFFER, stage::FRAGMENT),
                (cmd::SET_OBJECT_BUFFER, stage::OBJECT),
            ]
        } else {
            &[
                (cmd::SET_MESH_BUFFER, stage::MESH),
                (cmd::SET_FRAGMENT_BUFFER, stage::FRAGMENT),
            ]
        }
    } else {
        &[
            (cmd::SET_VERTEX_BUFFER, stage::VERTEX),
            (cmd::SET_FRAGMENT_BUFFER, stage::FRAGMENT),
        ]
    };
    let all_stages = stages.iter().fold(0u8, |a, s| a | s.1);
    for &(set, _) in stages {
        pass.bound
            .set_buffer(&mut chain, set, top, top_offset, bind::ARGUMENT_BUFFER);
        for &(kind, buffer, _) in heaps {
            if buffer != 0 {
                let index = if kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
                    bind::SAMPLER_HEAP
                } else {
                    bind::RESOURCE_HEAP
                };
                pass.bound.set_buffer(&mut chain, set, buffer, 0, index);
            }
        }
    }
    // Through the residency set everything is resident already.
    let resident = residency::active();
    if !resident {
        let mut seen = HashSet::new();
        for &(_, buffer, slots) in heaps {
            if buffer == 0 {
                continue;
            }
            // Tables are read through their address, not the binding.
            used.push((buffer, USAGE_READ));
            for r in slots.resources.all() {
                if r != 0 && seen.insert(r) {
                    used.push((r, USAGE_READ | USAGE_WRITE | USAGE_SAMPLE));
                }
            }
        }
    }

    // A geometry pipeline's vertex buffers, draw parameters and groups.
    let mut mesh_groups = None;
    if let Some(geometry) = &g.geometry {
        let on_gpu = indirect.zip(groups);
        mesh_groups = geometry_draw(
            gpu,
            arena,
            (g, geometry),
            gfx,
            &kind,
            on_gpu,
            &mut chain,
            &mut used,
        );
        if mesh_groups.is_none() {
            abort(&mut chain, &mut pass.bound);
            return;
        }
    }

    // Vertex buffers and the converter's draw parameters.
    let mut index_buffer = None;
    if !g.mesh && g.geometry.is_none() {
        for slot in g.slots() {
            let Some(v) = gfx.vb(slot).filter(|v| v.BufferLocation != 0) else {
                continue;
            };
            if let Some((b, offset)) = buffer_span(v.BufferLocation) {
                pass.bound.set_buffer(
                    &mut chain,
                    cmd::SET_VERTEX_BUFFER,
                    b,
                    offset,
                    (graphics::FIRST_VERTEX_BUFFER + slot) as u8,
                );
                used.push((b, USAGE_READ));
            }
        }
        // An indirect draw's parameters hold no counts, only the index
        // type: where lean, the same for every such draw of the batch.
        let index_type: u16 = match kind {
            Kind::Indexed { .. } => {
                let wide = gfx.ib.is_some_and(|ib| {
                    ib.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT
                });
                if wide { 2 } else { 1 }
            }
            _ => 0,
        };
        let shared = (on && indirect.is_some())
            .then(|| indirect_params[usize::from(index_type)])
            .flatten();
        let fresh = match shared {
            Some((params, offset)) => Err((params, offset)),
            None => {
                let Some(taken) = arena.take(gpu, 512) else {
                    abort(&mut chain, &mut pass.bound);
                    return;
                };
                if on && indirect.is_some() {
                    indirect_params[usize::from(index_type)] = Some((taken.0, taken.1));
                }
                Ok(taken)
            }
        };
        let (params, offset, at) = match fresh {
            Ok(t) => t,
            Err((params, offset)) => (params, offset, std::ptr::null_mut()),
        };
        // `IRRuntimeDrawParams` then, 256 bytes on, the index type
        // (`kIRNonIndexedDraw`, or Metal's index type plus one).
        let (words, index_type): ([u32; 5], u16) = match kind {
            Kind::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => ([vertices, instances, first_vertex, first_instance, 0], 0),
            Kind::Indexed {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => {
                let wide = gfx.ib.is_some_and(|ib| {
                    ib.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT
                });
                (
                    [
                        indices,
                        instances,
                        first_index,
                        base_vertex as u32,
                        first_instance,
                    ],
                    if wide { 2 } else { 1 },
                )
            }
            Kind::Mesh(_) => ([0; 5], 0),
        };
        if !at.is_null() {
            // SAFETY: inside the 512 bytes just taken.
            unsafe {
                std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), at, 20);
                at.add(256).cast::<u16>().write(index_type);
            }
        }
        // A record of counts is the converter's draw parameters as it is.
        let (args, args_offset) = indirect.unwrap_or((params, offset));
        pass.bound.set_buffer(
            &mut chain,
            cmd::SET_VERTEX_BUFFER,
            args,
            args_offset,
            DRAW_ARGUMENTS,
        );
        pass.bound.set_buffer(
            &mut chain,
            cmd::SET_VERTEX_BUFFER,
            params,
            offset + 256,
            DRAW_UNIFORMS,
        );
        if let Some(ib) = gfx.ib.filter(|ib| ib.BufferLocation != 0) {
            index_buffer = buffer_span(ib.BufferLocation).map(|(b, o)| (b, o, ib.Format));
            if let Some((b, _, _)) = index_buffer {
                used.push((b, USAGE_READ));
            }
        }
    }
    if resident {
        used.clear();
    }
    for (resource, usage) in used {
        chain.push(rm::UseResource {
            base: CmdBase::new(cmd::USE_RESOURCE),
            resource,
            usage,
            stages: all_stages,
        });
    }

    match kind {
        // A geometry pipeline's groups, worked out above.
        _ if mesh_groups.is_some() => match mesh_groups.take().expect("checked") {
            Groups::Direct(c) => chain.push(c),
            Groups::Indirect(c) => chain.push(c),
        },
        Kind::Draw { .. } | Kind::Indexed { .. } if indirect.is_some() => {
            let (buffer, offset) = indirect.expect("checked");
            let Some(primitive_type) = primitive(gfx.topology) else {
                stub("a draw of a topology Metal has not");
                abort(&mut chain, &mut pass.bound);
                return;
            };
            if matches!(kind, Kind::Draw { .. }) {
                chain.push(rm::DrawIndirect {
                    base: CmdBase::new(cmd::DRAW_INDIRECT),
                    primitive_type,
                    buffer,
                    offset,
                });
            } else {
                let Some((b, ib_offset, format)) = index_buffer else {
                    stub("an indexed draw without an index buffer");
                    abort(&mut chain, &mut pass.bound);
                    return;
                };
                let wide = format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
                chain.push(rm::DrawIndexedIndirect {
                    base: CmdBase::new(cmd::DRAW_INDEXED_INDIRECT),
                    primitive_type,
                    index_type: u8::from(wide),
                    index_buffer: b,
                    index_buffer_offset: ib_offset,
                    buffer,
                    offset,
                });
            }
        }
        Kind::Mesh(_) if indirect.is_some() => {
            let (buffer, offset) = indirect.expect("checked");
            let size = |t: [u64; 3]| Size {
                width: t[0],
                height: t[1],
                depth: t[2],
            };
            chain.push(rm::DrawMeshIndirect {
                base: CmdBase::new(cmd::DRAW_MESH_THREADGROUPS_INDIRECT),
                buffer,
                offset,
                object_threadgroup_size: size(g.object_threads),
                mesh_threadgroup_size: size(g.mesh_threads),
            });
        }
        Kind::Draw {
            vertices,
            instances,
            first_vertex,
            first_instance,
        } => {
            let Some(primitive_type) = primitive(gfx.topology) else {
                stub("a draw of a topology Metal has not");
                abort(&mut chain, &mut pass.bound);
                return;
            };
            chain.push(rm::Draw {
                base: CmdBase::new(cmd::DRAW),
                primitive_type,
                vertex_start: u64::from(first_vertex),
                vertex_count: u64::from(vertices),
                instance_count: instances,
                base_instance: first_instance,
            });
        }
        Kind::Indexed {
            indices,
            instances,
            first_index,
            base_vertex,
            first_instance,
        } => {
            let Some(primitive_type) = primitive(gfx.topology) else {
                stub("a draw of a topology Metal has not");
                abort(&mut chain, &mut pass.bound);
                return;
            };
            let Some((b, offset, format)) = index_buffer else {
                stub("an indexed draw without an index buffer");
                abort(&mut chain, &mut pass.bound);
                return;
            };
            let wide = format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
            chain.push(rm::DrawIndexed {
                base: CmdBase::new(cmd::DRAW_INDEXED),
                primitive_type,
                index_type: u8::from(wide),
                index_count: u64::from(indices),
                index_buffer: b,
                index_buffer_offset: offset + u64::from(first_index) * if wide { 4 } else { 2 },
                instance_count: instances,
                base_vertex,
                base_instance: first_instance,
            });
        }
        Kind::Mesh(groups) => {
            let size = |t: [u64; 3]| Size {
                width: t[0],
                height: t[1],
                depth: t[2],
            };
            chain.push(rm::DrawMesh {
                base: CmdBase::new(cmd::DRAW_MESH_THREADGROUPS),
                threadgroup_per_grid: size(groups.map(u64::from)),
                object_threadgroup_size: size(g.object_threads),
                mesh_threadgroup_size: size(g.mesh_threads),
            });
        }
    }
    pass.draws += 1;
    if pass.first.is_none() && (submit::profile() || labels::on()) {
        pass.first = Some(p.name.clone());
    }
    // With `TARPON_FAULT_TRACE` too: the notes of the first and the last
    // four draws name the pipelines (their shader hashes) of a faulted
    // pass; debug groups only with `TARPON_D3D12_GPU_DEBUG`.
    let msc = debug::status_msc(gpu).filter(|_| pass.label.is_some());
    if let Some(m) = msc {
        let mut note = describe(pass.draws, p, gfx, &kind);
        if let Some((b, o)) = indirect {
            note += &format!(" (counts on the GPU, {b:#x}+{o:#x})");
        }
        if debug::msc(gpu).is_some() {
            m.push_group(pass.encoder, &note);
        }
        // The first four and the latest four.
        if pass.notes.len() >= 8 {
            pass.notes.remove(4);
        }
        pass.notes.push(note);
    }
    drop(building);
    match chain {
        Out::Chain(mut chain) => {
            // After what is kept for the pass, in order.
            flush(gpu, pass.encoder, pending);
            if let Some(head) = chain.link() {
                let _t = prof::time(prof::P::DrawMetal);
                // SAFETY: a winemetal call on the pass's encoder; the chain
                // and what it points to live until it returns.
                unsafe { (gpu.wm.MTLRenderCommandEncoder_encodeCommands)(pass.encoder, head) };
            }
        }
        Out::Cmds(_) if batching => {
            // Kept whole while the encoder is put off (`actions`).
            if pending.len() >= submit::BATCHED && pass.encoder != 0 {
                flush(gpu, pass.encoder, pending);
            }
        }
        Out::Cmds(_) => {
            if let Some(head) = scratch.link() {
                let _t = prof::time(prof::P::DrawMetal);
                // SAFETY: a winemetal call on the pass's encoder; the
                // commands and what they point to live until it returns.
                unsafe { (gpu.wm.MTLRenderCommandEncoder_encodeCommands)(pass.encoder, head) };
            }
        }
    }
    if g.geometry.is_some() {
        pass.bound.reset();
    }
    if let Some(m) = msc {
        m.pop_group(pass.encoder);
    }
}

/// Fast path for records `1..n` of a multi-record GPU `ExecuteIndirect` after
/// record `0` has already opened the pass and bound all invariant pipeline,
/// root, viewport, vertex-buffer, and draw-uniform state on `batch`. Returns
/// `true` when all remaining records were encoded (or skipped via `debug::skip`),
/// or `false` to fall back to per-record [`draw`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_indirect_rest(
    gpu: &Gpu,
    batch: &mut Batch,
    pipeline: Option<&ID3D12PipelineState>,
    gfx: &Gfx,
    op: indirect::Op,
    buffer: Handle,
    at: u64,
    stride: u64,
    n: u64,
) -> bool {
    if n <= 1 || !batch.batching_encoders() {
        return false;
    }
    let what = match op {
        indirect::Op::Draw => "draw",
        indirect::Op::DrawIndexed => "indexed",
        indirect::Op::DispatchMesh => "mesh",
        indirect::Op::Dispatch => return false,
    };
    if debug::skip(what) {
        return true;
    }
    let Some(p) = pipeline.and_then(|p| p.cast_object_ref::<Pipeline>().ok()) else {
        return false;
    };
    let Some(g) = p.graphics.as_deref() else {
        return false;
    };
    if g.geometry.is_some() || g.mesh != (op == indirect::Op::DispatchMesh) {
        return false;
    }
    let primitive_type = if op != indirect::Op::DispatchMesh {
        let Some(pt) = primitive(gfx.topology) else {
            return false;
        };
        pt
    } else {
        0
    };
    let index_buffer = if op == indirect::Op::DrawIndexed {
        let Some(ib) = gfx.ib.filter(|ib| ib.BufferLocation != 0) else {
            return false;
        };
        let Some((b, ib_offset)) = buffer_span(ib.BufferLocation) else {
            return false;
        };
        let wide = ib.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
        Some((b, ib_offset, u8::from(wide)))
    } else {
        None
    };
    let is_lean = matches!(
        &batch.open,
        Open::Render(pass) if pass.bound.on && pass.bound.pso.is_some()
    );
    if !is_lean {
        return false;
    }
    batch.drew_many(n - 1);
    let Batch {
        open: Open::Render(pass),
        render_pending: pending,
        ..
    } = batch
    else {
        return false;
    };
    let size = |t: [u64; 3]| Size {
        width: t[0],
        height: t[1],
        depth: t[2],
    };
    for i in 1..n {
        let offset = at + i * stride;
        let mut chain = Out::Cmds(pending);
        match op {
            indirect::Op::Draw => {
                pass.bound.set_buffer(
                    &mut chain,
                    cmd::SET_VERTEX_BUFFER,
                    buffer,
                    offset,
                    DRAW_ARGUMENTS,
                );
                chain.push(rm::DrawIndirect {
                    base: CmdBase::new(cmd::DRAW_INDIRECT),
                    primitive_type,
                    buffer,
                    offset,
                });
            }
            indirect::Op::DrawIndexed => {
                let (b, ib_offset, index_type) = index_buffer.expect("checked");
                pass.bound.set_buffer(
                    &mut chain,
                    cmd::SET_VERTEX_BUFFER,
                    buffer,
                    offset,
                    DRAW_ARGUMENTS,
                );
                chain.push(rm::DrawIndexedIndirect {
                    base: CmdBase::new(cmd::DRAW_INDEXED_INDIRECT),
                    primitive_type,
                    index_type,
                    index_buffer: b,
                    index_buffer_offset: ib_offset,
                    buffer,
                    offset,
                });
            }
            indirect::Op::DispatchMesh => {
                chain.push(rm::DrawMeshIndirect {
                    base: CmdBase::new(cmd::DRAW_MESH_THREADGROUPS_INDIRECT),
                    buffer,
                    offset,
                    object_threadgroup_size: size(g.object_threads),
                    mesh_threadgroup_size: size(g.mesh_threads),
                });
            }
            indirect::Op::Dispatch => unreachable!(),
        }
        // Kept whole while the encoder is put off (`actions`).
        if pending.len() >= submit::BATCHED && pass.encoder != 0 {
            flush(gpu, pass.encoder, pending);
        }
    }
    pass.draws += (n - 1) as u32;
    true
}

/// A draw as its debug group names it: its number in the pass, pipeline,
/// counts, vertex and index buffers and root views, with the buffers their
/// addresses fall in.
fn describe(n: u32, p: &Pipeline, gfx: &Gfx, kind: &Kind) -> String {
    let mut s = format!("draw {n} {}", p.name);
    match *kind {
        Kind::Draw {
            vertices,
            instances,
            first_vertex,
            first_instance,
        } => s += &format!(" v{vertices}x{instances} from {first_vertex}/{first_instance}"),
        Kind::Indexed {
            indices,
            instances,
            first_index,
            base_vertex,
            first_instance,
        } => {
            s += &format!(
                " i{indices}x{instances} from {first_index} base {base_vertex}/{first_instance}"
            );
            if let Some(ib) = gfx.ib {
                s += &format!(
                    " ib={} len {:#x} f{}",
                    debug::place(ib.BufferLocation),
                    ib.SizeInBytes,
                    ib.Format.0
                );
            }
        }
        Kind::Mesh(g) => s += &format!(" mesh {g:?}"),
    }
    if let Some(gr) = p.graphics.as_deref()
        && !gr.mesh
    {
        for slot in gr.slots() {
            if let Some(v) = gfx.vb(slot) {
                s += &format!(
                    " vb{slot}={} len {:#x} stride {}",
                    debug::place(v.BufferLocation),
                    v.SizeInBytes,
                    v.StrideInBytes
                );
            }
        }
    }
    let roots = debug::roots(&gfx.roots);
    if !roots.is_empty() {
        s += " ";
        s += &roots;
    }
    s
}

/// `IRRuntimePrimitiveType` of a topology a geometry shader takes, with its
/// vertices per primitive and the vertices a strip's groups share.
fn input_primitive(t: D3D_PRIMITIVE_TOPOLOGY) -> Option<(u8, u32, u32)> {
    Some(match t {
        D3D_PRIMITIVE_TOPOLOGY_POINTLIST => (0, 1, 0),
        D3D_PRIMITIVE_TOPOLOGY_LINELIST => (1, 2, 0),
        D3D_PRIMITIVE_TOPOLOGY_LINESTRIP => (2, 2, 1),
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST => (3, 3, 0),
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP => (4, 3, 2),
        D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ => (5, 4, 0),
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ => (6, 6, 0),
        _ => return None,
    })
}

/// The `IRRuntimeDrawInfo` of a geometry draw (`metal_irconverter_runtime.h`):
/// the index type (0 for none, Metal's plus one), the topology, then as
/// `IRRuntimeCalculateDrawInfoForGSEmulation` works them out: an object
/// group shades as many whole primitives' vertices as the payload holds (at
/// most 1024 mesh groups' and 256 threads' worth), a mesh group takes
/// `primitives_per_group` of them; then the index buffer's address.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrawInfo {
    pub index_type: u16,
    pub topology: u8,
    pub threads_per_primitive: u8,
    pub primitives_per_mesh_group: u16,
    pub object_group_vertices: u16,
    pub mesh_group_primitives: u16,
    pub gs_instances: u16,
    pub primitives_per_object_group: u16,
    pub vertices_per_primitive: u16,
    pub index_buffer: u64,
}

const _: () = assert!(size_of::<DrawInfo>() == 24);

impl DrawInfo {
    pub(crate) fn new(
        geometry: &graphics::Geometry,
        topology: u8,
        vertices: u32,
        index_type: u16,
    ) -> DrawInfo {
        let per_group = geometry.primitives_per_group.max(1);
        let payload_vertices =
            (geometry.payload / geometry.vertex_size.max(1)) / vertices * vertices;
        let primitives = (payload_vertices / vertices)
            .min(1024 * per_group)
            .min(256 / vertices)
            .max(1);
        DrawInfo {
            index_type,
            topology,
            threads_per_primitive: vertices as u8,
            primitives_per_mesh_group: per_group as u16,
            object_group_vertices: (primitives * vertices) as u16,
            mesh_group_primitives: per_group as u16,
            gs_instances: geometry.instances.max(1) as u16,
            primitives_per_object_group: primitives as u16,
            vertices_per_primitive: vertices as u16,
            index_buffer: 0,
        }
    }
}

/// A geometry pipeline's draw of groups: worked out on the CPU, or read
/// from a buffer.
pub(crate) enum Groups {
    Direct(rm::DrawMesh),
    Indirect(rm::DrawMeshIndirect),
}

/// Binds a geometry pipeline's vertex buffer table (`IRRuntimeVertexBuffers`)
/// for the object stage, and its draw arguments and `DrawInfo` for the
/// object and mesh stages; the draw of groups that runs it, or `None` for
/// nothing to draw. With `on_gpu` (the record of counts and the groups
/// worked out from it, each a buffer and offset), the record is the draw
/// arguments and the groups are read from the buffer.
#[allow(clippy::too_many_arguments)]
fn geometry_draw(
    gpu: &Gpu,
    arena: &mut Arena,
    (g, geometry): (&graphics::Graphics, &graphics::Geometry),
    gfx: &Gfx,
    kind: &Kind,
    on_gpu: Option<((Handle, u64), (Handle, u64))>,
    chain: &mut Out,
    used: &mut Vec<(Handle, u32)>,
) -> Option<Groups> {
    let Some((topology, vertices, overlap)) = input_primitive(gfx.topology) else {
        stub("a geometry shader's draw of this topology");
        return None;
    };
    // `IRRuntimeVertexBuffer`: address, length, stride, for each slot.
    let (table, table_offset, at) = arena.take(gpu, 31 * 16)?;
    for slot in g.slots().filter(|&s| s < 31) {
        let Some(v) = gfx.vb(slot).filter(|v| v.BufferLocation != 0) else {
            continue;
        };
        // SAFETY: inside the table just taken.
        unsafe {
            let entry = at.add(slot as usize * 16);
            entry.cast::<u64>().write_unaligned(v.BufferLocation);
            entry.add(8).cast::<u32>().write_unaligned(v.SizeInBytes);
            entry.add(12).cast::<u32>().write_unaligned(v.StrideInBytes);
        }
        if let Some((b, _)) = buffer_span(v.BufferLocation) {
            used.push((b, USAGE_READ));
        }
    }
    set_buffer(
        chain,
        cmd::SET_OBJECT_BUFFER,
        table,
        table_offset,
        graphics::FIRST_VERTEX_BUFFER as u8,
    );
    // `IRRuntimeDrawParams`, then 256 bytes on the `DrawInfo`.
    let (words, count, instances, index_type, index_buffer): ([u32; 5], u32, u32, u16, u64) =
        match *kind {
            Kind::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => (
                // The converter's geometry emulation ends a draw at its
                // vertex count as a vertex ID: the count as the end of the
                // draw's vertices, else a draw past vertex 0 lost its last
                // primitives (tests/rects.rs).
                [
                    vertices + first_vertex,
                    instances,
                    first_vertex,
                    first_instance,
                    0,
                ],
                vertices,
                instances,
                0,
                0,
            ),
            Kind::Indexed {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => {
                let Some(ib) = gfx.ib.filter(|ib| ib.BufferLocation != 0) else {
                    stub("an indexed draw without an index buffer");
                    return None;
                };
                let wide =
                    ib.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
                if let Some((b, _)) = buffer_span(ib.BufferLocation) {
                    used.push((b, USAGE_READ));
                }
                (
                    [
                        indices,
                        instances,
                        first_index,
                        base_vertex as u32,
                        first_instance,
                    ],
                    indices,
                    instances,
                    if wide { 2 } else { 1 },
                    ib.BufferLocation,
                )
            }
            Kind::Mesh(_) => return None,
        };
    let mut info = DrawInfo::new(geometry, topology, vertices, index_type);
    info.index_buffer = index_buffer;
    let stride = u32::from(info.object_group_vertices);
    let groups = count.saturating_sub(overlap).div_ceil(stride);
    if on_gpu.is_none() && (groups == 0 || instances == 0) {
        return None;
    }
    let (params, offset, at) = arena.take(gpu, 512)?;
    // SAFETY: inside the 512 bytes just taken.
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), at, 20);
        at.add(256).cast::<DrawInfo>().write_unaligned(info);
    }
    // A record of counts is the draw arguments as it is; one of a draw that
    // is not indexed as the groups kernel wrote it again, its count the
    // end of its vertices (`exec::GROUPS_RECORD`).
    let (args, args_offset) = match (on_gpu, kind) {
        (Some((_, (groups, at))), Kind::Draw { .. }) => (groups, at + 16),
        (Some((record, _)), _) => record,
        (None, _) => (params, offset),
    };
    for set in [cmd::SET_OBJECT_BUFFER, cmd::SET_MESH_BUFFER] {
        set_buffer(chain, set, args, args_offset, DRAW_ARGUMENTS);
        set_buffer(chain, set, params, offset + 256, DRAW_UNIFORMS);
    }
    let size = |w: u32, h: u32| Size {
        width: u64::from(w),
        height: u64::from(h),
        depth: 1,
    };
    let (object, mesh) = (
        size(stride + overlap, 1),
        size(geometry.primitives_per_group.max(1), 1),
    );
    Some(match on_gpu {
        Some((_, (buffer, offset))) => Groups::Indirect(rm::DrawMeshIndirect {
            base: CmdBase::new(cmd::DRAW_MESH_THREADGROUPS_INDIRECT),
            buffer,
            offset,
            object_threadgroup_size: object,
            mesh_threadgroup_size: mesh,
        }),
        None => Groups::Direct(rm::DrawMesh {
            base: CmdBase::new(cmd::DRAW_MESH_THREADGROUPS),
            threadgroup_per_grid: size(groups, instances),
            object_threadgroup_size: object,
            mesh_threadgroup_size: mesh,
        }),
    })
}

/// The vertices of a group of a geometry pipeline's draws of `topology`
/// (`D3D_PRIMITIVE_TOPOLOGY`), and those a strip's groups share, or `None`
/// for a topology a geometry shader does not take.
pub(crate) fn geometry_groups(
    geometry: &graphics::Geometry,
    topology: D3D_PRIMITIVE_TOPOLOGY,
) -> Option<(u32, u32)> {
    let (t, vertices, overlap) = input_primitive(topology)?;
    let info = DrawInfo::new(geometry, t, vertices, 0);
    Some((u32::from(info.object_group_vertices).max(1), overlap))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_tile_values_and_target_limit() {
        assert_eq!(parse_tile(None), None);
        assert_eq!(parse_tile(Some("")), None);
        assert_eq!(parse_tile(Some("8x8")), None);
        assert_eq!(parse_tile(Some("16x32")), None);
        assert_eq!(parse_tile(Some("16x16")), Some((16, 16)));
        assert_eq!(parse_tile(Some("32x16")), Some((32, 16)));
        assert_eq!(parse_tile(Some("32x32")), Some((32, 32)));
        assert!(pixels_within(80, 45, 65_536));
        assert!(pixels_within(256, 256, 65_536));
        assert!(!pixels_within(3840, 2160, 65_536));
        assert!(!pixels_within(257, 256, 65_536));
    }

    fn target(texture: Handle, samples: u8, format: u32) -> views::Target {
        views::Target {
            texture,
            level: 0,
            samples,
            slice: 0,
            format: format as u16,
            count: 1,
            width: 16,
            height: 16,
        }
    }

    /// A clear-only pass of a 4-sample target declares 4 samples: it
    /// declared one, against its attachment's four (the pass that hung the
    /// GPU in a test was such a clear).
    #[test]
    fn a_pass_of_multisampled_targets_declares_their_samples() {
        let color = target(0x1000, 4, 115);
        let (info, w, h) = pass_info(
            &[color],
            None,
            Some(&Clear::Color([0.25, 0.5, 0.75, 1.0])),
            None,
        );
        assert_eq!(info.default_raster_sample_count, 4);
        assert_eq!((w, h), (16, 16));
        let a = &info.colors[0];
        assert_eq!(
            (a.texture, a.load_action, a.store_action),
            (0x1000, rm::LOAD_CLEAR, rm::STORE)
        );
        assert_eq!(a.resolve_texture, 0, "no resolve");
        assert!(info.colors[1..].iter().all(|c| c.texture == 0));
        assert_eq!(info.render_target_array_length, 0);
        // With a depth target of the same samples.
        let depth = target(0x2000, 4, formats::DEPTH32_STENCIL8);
        let (info, _, _) = pass_info(&[color], Some(depth), None, None);
        assert_eq!(info.default_raster_sample_count, 4);
        assert_eq!((info.depth.texture, info.stencil.texture), (0x2000, 0x2000));
        // Single-sampled, and without attachments.
        let (info, _, _) = pass_info(&[target(0x1000, 1, 115)], None, None, None);
        assert_eq!(info.default_raster_sample_count, 1);
        assert_eq!((info.tile_width, info.tile_height), (0, 0), "off: no pass has a tile");
        let (info, w, h) = pass_info(&[], None, None, None);
        assert_eq!((info.default_raster_sample_count, w, h), (1, 1, 1));
        assert_eq!(info.render_target_array_length, 0, "not layered");
        // An unsigned 32-bit target cleared to infinity takes its largest
        // value; a signed 8-bit one its smallest for minus infinity, and 0
        // for NaN; a float one the colour as it is.
        let r32 = target(0x4000, 1, 53);
        let (info, _, _) = pass_info(&[r32], None, Some(&Clear::Color([f32::INFINITY; 4])), None);
        assert_eq!(info.colors[0].clear_color.r, 4294967295.0);
        assert_eq!(
            clear_value(74, [f32::NEG_INFINITY, f32::NAN, 1e9, 3.7]),
            [-128.0, 0.0, 127.0, 3.0]
        );
        assert_eq!(
            clear_value(115, [0.25, -1.0, 2.0, 1.0]),
            [0.25, -1.0, 2.0, 1.0]
        );
        // Without attachments: the area asked for (a draw's viewport).
        let (info, w, h) = pass_info(&[], None, None, Some((27, 15)));
        assert_eq!(
            (w, h, info.render_target_width, info.render_target_height),
            (27, 15, 27, 15)
        );
        // A view over four slices renders layered, from its first.
        let layers = views::Target {
            slice: 2,
            count: 4,
            ..target(0x3000, 1, 252)
        };
        let (info, _, _) = pass_info(&[], Some(layers), None, None);
        assert_eq!(info.render_target_array_length, 4);
        assert_eq!((info.depth.texture, info.depth.slice), (0x3000, 2));
    }
}

#[cfg(test)]
mod clears_ahead_tests {
    use super::*;

    fn target(texture: Handle, slice: u16, count: u16, size: u32) -> views::Target {
        views::Target {
            texture,
            slice,
            count,
            width: size,
            height: size,
            format: 70,
            samples: 1,
            ..Default::default()
        }
    }

    /// A later clear of the same texels takes the earlier one's place, a
    /// depth clear only for the planes it clears; other targets keep theirs,
    /// in order.
    #[test]
    fn a_kept_clear_is_replaced_by_a_later_one_of_the_same_texels() {
        let (a, b) = (target(1, 0, 1, 8), target(2, 0, 1, 8));
        let mut kept = Vec::new();
        keep_clear(&mut kept, a, Clear::Color([1.0; 4]));
        keep_clear(&mut kept, b, Clear::Depth(Some(1.0), None));
        keep_clear(&mut kept, a, Clear::Color([2.0; 4]));
        keep_clear(&mut kept, b, Clear::Depth(None, Some(7)));
        keep_clear(&mut kept, target(1, 1, 1, 8), Clear::Color([3.0; 4]));
        assert_eq!(
            kept,
            [
                (a, Clear::Color([2.0; 4])),
                (b, Clear::Depth(Some(1.0), Some(7))),
                (target(1, 1, 1, 8), Clear::Color([3.0; 4])),
            ]
        );
    }

    /// A pass takes a kept clear only of one of its attachments, of its
    /// size, with every attachment a single slice.
    #[test]
    fn a_pass_takes_only_clears_of_its_own_attachments_at_its_size() {
        let (a, d) = (target(1, 0, 1, 8), target(2, 0, 1, 8));
        assert!(folds(&a, &[a], Some(&d), (8, 8)));
        assert!(folds(&d, &[a], Some(&d), (8, 8)));
        assert!(
            !folds(&target(3, 0, 1, 8), &[a], Some(&d), (8, 8)),
            "another texture"
        );
        assert!(
            !folds(&target(1, 1, 1, 8), &[a], Some(&d), (8, 8)),
            "another slice"
        );
        assert!(!folds(&a, &[a], Some(&d), (4, 4)), "a smaller pass");
        assert!(
            !folds(&a, &[a], Some(&target(2, 0, 4, 8)), (8, 8)),
            "a layered pass"
        );
    }

    /// The clear becomes its attachment's load action and nothing else's.
    #[test]
    fn a_folded_clear_is_its_attachments_load_action() {
        let (a, b, d) = (target(1, 0, 1, 8), target(4, 0, 1, 8), target(2, 0, 1, 8));
        let (mut info, _, _) = pass_info(&[a, b], Some(d), None, None);
        fold_clear(&mut info, &[a, b], Some(&d), &b, &Clear::Color([0.5; 4]));
        fold_clear(
            &mut info,
            &[a, b],
            Some(&d),
            &d,
            &Clear::Depth(Some(0.25), Some(3)),
        );
        assert_eq!(info.colors[0].load_action, rm::LOAD);
        assert_eq!(info.colors[1].load_action, rm::LOAD_CLEAR);
        assert_eq!(info.depth.load_action, rm::LOAD_CLEAR);
        assert_eq!(info.depth.clear_depth, 0.25);
        assert_eq!(info.colors[1].store_action, rm::STORE);
    }

    /// `TARPON_D3D12_CLEARS_AHEAD=2`: the clears that share a pass with the
    /// first are of its size and samples, one slice each, at most eight
    /// colour targets and one depth, no texture twice; the rest keep their
    /// order.
    #[test]
    fn kept_clears_of_one_size_share_a_pass() {
        let color = Clear::Color([1.0; 4]);
        let depth = Clear::Depth(Some(1.0), None);
        let mut kept: Kept = (1..=9).map(|i| (target(i, 0, 1, 8), color)).collect();
        kept.insert(1, (target(20, 0, 1, 4), color));
        kept.insert(2, (target(21, 0, 1, 8), depth));
        kept.insert(3, (target(22, 0, 1, 8), depth));
        kept.insert(4, (target(1, 1, 1, 8), color));
        kept.insert(5, (target(23, 0, 2, 8), color));
        let (group, rest) = merge_clears(kept);
        let textures = |k: &Kept| k.iter().map(|(t, _)| t.texture).collect::<Vec<_>>();
        assert_eq!(textures(&group), [1, 21, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(textures(&rest), [20, 22, 1, 23, 9]);
    }
}
