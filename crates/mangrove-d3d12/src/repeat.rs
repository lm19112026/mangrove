//! How much of a frame's lists the frame before already ran
//! (`MANGROVE_D3D12_LIST_REPEATS=1`, off by default): the ground for
//! keeping what a list's encoding works out from one frame to the next.
//!
//! Each list a queue runs is hashed twice when it is executed: whole (every
//! command with every argument) and by its shape (the commands in order,
//! with the pipelines, heaps, targets, indirect signatures and root
//! parameters they name, but not the values that change from frame to
//! frame by nature: root constants, table and root view addresses, draw
//! and dispatch arguments, indirect argument buffers, vertex and index
//! buffer addresses, viewports, scissors, copy offsets). A line follows the
//! per-second one: of a frame's lists, commands and draws and dispatches,
//! how many repeat a list of the frame before whole, and by shape; and of
//! the commands of lists repeated by shape only, how many differ from the
//! frame before's at the same place, by kind. A frame ends at a present
//! (or, with none, at the line).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use super::*;

/// Whether lists are hashed and compared.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_D3D12_LIST_REPEATS").is_ok_and(|v| v == "1"))
}

/// Kinds of commands, for what differs in a list of the same shape.
const KINDS: [&str; 11] = [
    "state",
    "root constants",
    "tables",
    "root views",
    "draw and dispatch arguments",
    "indirect arguments",
    "vertex and index buffers",
    "viewports, scissors, blend and stencil",
    "copies",
    "clears",
    "barriers",
];

#[inline]
fn mix(h: &mut u64, x: u64) {
    *h = (h.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
}

fn target(h: &mut u64, t: &views::Target) {
    mix(h, t.texture);
    mix(
        h,
        u64::from(t.level)
            | u64::from(t.samples) << 8
            | u64::from(t.slice) << 16
            | u64::from(t.format) << 32
            | u64::from(t.count) << 48,
    );
    mix(h, u64::from(t.width) | u64::from(t.height) << 32);
}

/// A command's kind (`KINDS`), its whole hash and its shape's.
fn hashes(cmd: &Cmd) -> (usize, u64, u64) {
    let (mut whole, mut shape) = (0u64, 0u64);
    let both = |w: &mut u64, s: &mut u64, x: u64| {
        mix(w, x);
        mix(s, x);
    };
    let kind = match cmd {
        Cmd::Heaps(h) => {
            both(&mut whole, &mut shape, 1);
            for (t, b, s) in h {
                both(&mut whole, &mut shape, t.0 as u64);
                both(&mut whole, &mut shape, *b);
                both(&mut whole, &mut shape, std::ptr::from_ref(*s) as u64);
            }
            0
        }
        Cmd::Pipeline(p) => {
            both(&mut whole, &mut shape, 2);
            both(&mut whole, &mut shape, p.as_raw() as u64);
            0
        }
        Cmd::Constants {
            graphics,
            param,
            offset,
            values,
        } => {
            both(&mut whole, &mut shape, 3 | u64::from(*graphics) << 8);
            both(
                &mut whole,
                &mut shape,
                u64::from(*param) | u64::from(*offset) << 32,
            );
            both(&mut whole, &mut shape, values.len() as u64);
            for v in values.chunks(2) {
                mix(
                    &mut whole,
                    u64::from(v[0]) | v.get(1).map_or(0, |&x| u64::from(x)) << 32,
                );
            }
            1
        }
        Cmd::Table {
            graphics,
            param,
            gpu,
        } => {
            both(
                &mut whole,
                &mut shape,
                4 | u64::from(*graphics) << 8 | u64::from(*param) << 32,
            );
            mix(&mut whole, *gpu);
            2
        }
        Cmd::RootView {
            graphics,
            param,
            va,
        } => {
            both(
                &mut whole,
                &mut shape,
                5 | u64::from(*graphics) << 8 | u64::from(*param) << 32,
            );
            mix(&mut whole, *va);
            3
        }
        Cmd::Dispatch(g) => {
            both(&mut whole, &mut shape, 6);
            mix(&mut whole, u64::from(g[0]) | u64::from(g[1]) << 32);
            mix(&mut whole, u64::from(g[2]));
            4
        }
        Cmd::Targets { colors, depth } => {
            both(&mut whole, &mut shape, 7);
            for t in colors.iter().chain(depth.iter()) {
                target(&mut whole, t);
                target(&mut shape, t);
            }
            0
        }
        Cmd::ClearColor { target: t, color } => {
            both(&mut whole, &mut shape, 8);
            target(&mut whole, t);
            target(&mut shape, t);
            for c in color {
                mix(&mut whole, u64::from(c.to_bits()));
            }
            9
        }
        Cmd::ClearDepth {
            target: t,
            depth,
            stencil,
        } => {
            both(&mut whole, &mut shape, 9);
            target(&mut whole, t);
            target(&mut shape, t);
            mix(
                &mut whole,
                depth.map_or(u64::MAX, |d| u64::from(d.to_bits())),
            );
            mix(&mut whole, stencil.map_or(u64::MAX, u64::from));
            9
        }
        Cmd::Topology(t) => {
            both(&mut whole, &mut shape, 10 | (t.0 as u64) << 8);
            0
        }
        Cmd::Viewports(v) => {
            both(&mut whole, &mut shape, 11 | (v.len() as u64) << 8);
            for v in v {
                mix(
                    &mut whole,
                    u64::from(v.TopLeftX.to_bits()) | u64::from(v.TopLeftY.to_bits()) << 32,
                );
                mix(
                    &mut whole,
                    u64::from(v.Width.to_bits()) | u64::from(v.Height.to_bits()) << 32,
                );
                mix(
                    &mut whole,
                    u64::from(v.MinDepth.to_bits()) | u64::from(v.MaxDepth.to_bits()) << 32,
                );
            }
            7
        }
        Cmd::Scissors(r) => {
            both(&mut whole, &mut shape, 12 | (r.len() as u64) << 8);
            for r in r {
                mix(
                    &mut whole,
                    r.left as u32 as u64 | (r.top as u32 as u64) << 32,
                );
                mix(
                    &mut whole,
                    r.right as u32 as u64 | (r.bottom as u32 as u64) << 32,
                );
            }
            7
        }
        Cmd::VertexBuffers { start, views } => {
            both(
                &mut whole,
                &mut shape,
                13 | u64::from(*start) << 8 | (views.len() as u64) << 32,
            );
            for v in views {
                both(&mut whole, &mut shape, u64::from(v.StrideInBytes));
                mix(&mut whole, v.BufferLocation);
                mix(&mut whole, u64::from(v.SizeInBytes));
            }
            6
        }
        Cmd::IndexBuffer(ib) => {
            both(
                &mut whole,
                &mut shape,
                14 | ib.map_or(0, |ib| ib.Format.0 as u64 + 1) << 8,
            );
            if let Some(ib) = ib {
                mix(&mut whole, ib.BufferLocation);
                mix(&mut whole, u64::from(ib.SizeInBytes));
            }
            6
        }
        Cmd::BlendFactor(f) => {
            both(&mut whole, &mut shape, 15);
            for c in f {
                mix(&mut whole, u64::from(c.to_bits()));
            }
            7
        }
        Cmd::StencilRef(r) => {
            both(&mut whole, &mut shape, 16);
            mix(&mut whole, u64::from(*r));
            7
        }
        Cmd::Draw {
            vertices,
            instances,
            first_vertex,
            first_instance,
        } => {
            both(&mut whole, &mut shape, 17);
            mix(
                &mut whole,
                u64::from(*vertices) | u64::from(*instances) << 32,
            );
            mix(
                &mut whole,
                u64::from(*first_vertex) | u64::from(*first_instance) << 32,
            );
            4
        }
        Cmd::DrawIndexed {
            indices,
            instances,
            first_index,
            base_vertex,
            first_instance,
        } => {
            both(&mut whole, &mut shape, 18);
            mix(
                &mut whole,
                u64::from(*indices) | u64::from(*instances) << 32,
            );
            mix(
                &mut whole,
                u64::from(*first_index) | (*base_vertex as u32 as u64) << 32,
            );
            mix(&mut whole, u64::from(*first_instance));
            4
        }
        Cmd::DispatchMesh(g) => {
            both(&mut whole, &mut shape, 19);
            mix(&mut whole, u64::from(g[0]) | u64::from(g[1]) << 32);
            mix(&mut whole, u64::from(g[2]));
            4
        }
        Cmd::Indirect {
            signature,
            max,
            args,
            offset,
            count,
            count_offset,
        } => {
            both(&mut whole, &mut shape, 20);
            both(&mut whole, &mut shape, signature.as_raw() as u64);
            both(
                &mut whole,
                &mut shape,
                u64::from(*max) | u64::from(count.is_some()) << 32,
            );
            mix(&mut whole, args.as_raw() as u64);
            mix(&mut whole, *offset);
            mix(&mut whole, count.as_ref().map_or(0, |c| c.as_raw() as u64));
            mix(&mut whole, *count_offset);
            5
        }
        Cmd::ClearUav {
            resource,
            va,
            len,
            words,
            float,
        } => {
            both(&mut whole, &mut shape, 21 | u64::from(*float) << 8);
            both(&mut whole, &mut shape, resource.as_raw() as u64);
            mix(&mut whole, *va);
            mix(&mut whole, *len);
            mix(&mut whole, u64::from(words[0]) | u64::from(words[1]) << 32);
            mix(&mut whole, u64::from(words[2]) | u64::from(words[3]) << 32);
            9
        }
        Cmd::CopyBuffer {
            dst,
            dst_offset,
            src,
            src_offset,
            len,
        } => {
            both(&mut whole, &mut shape, 22);
            mix(&mut whole, *dst);
            mix(&mut whole, *dst_offset);
            mix(&mut whole, *src);
            mix(&mut whole, *src_offset);
            mix(&mut whole, *len);
            8
        }
        Cmd::BufferToTexture {
            src,
            offset,
            row,
            image,
            size,
            dst,
            level,
            slice,
            origin,
        } => {
            both(&mut whole, &mut shape, 23);
            both(&mut whole, &mut shape, *dst);
            both(
                &mut whole,
                &mut shape,
                u64::from(*level) | u64::from(*slice) << 32,
            );
            mix(&mut whole, *src);
            mix(&mut whole, *offset);
            mix(&mut whole, u64::from(*row) | u64::from(*image) << 32);
            for x in size.iter().chain(origin) {
                mix(&mut whole, u64::from(*x));
            }
            8
        }
        Cmd::TextureToBuffer {
            src,
            level,
            slice,
            origin,
            size,
            dst,
            offset,
            row,
            image,
        } => {
            both(&mut whole, &mut shape, 24);
            both(&mut whole, &mut shape, *src);
            both(
                &mut whole,
                &mut shape,
                u64::from(*level) | u64::from(*slice) << 32,
            );
            mix(&mut whole, *dst);
            mix(&mut whole, *offset);
            mix(&mut whole, u64::from(*row) | u64::from(*image) << 32);
            for x in size.iter().chain(origin) {
                mix(&mut whole, u64::from(*x));
            }
            8
        }
        Cmd::TextureToTexture {
            src,
            src_level,
            src_slice,
            src_origin,
            size,
            dst,
            dst_level,
            dst_slice,
            dst_origin,
            via,
            src_block,
            dst_size,
        } => {
            both(
                &mut whole,
                &mut shape,
                25 | u64::from(*via) << 8 | u64::from(*src_block) << 16,
            );
            both(&mut whole, &mut shape, *src);
            both(&mut whole, &mut shape, *dst);
            mix(
                &mut whole,
                u64::from(*src_level) | u64::from(*src_slice) << 32,
            );
            mix(
                &mut whole,
                u64::from(*dst_level) | u64::from(*dst_slice) << 32,
            );
            for x in src_origin
                .iter()
                .chain(size)
                .chain(dst_origin)
                .chain(dst_size)
            {
                mix(&mut whole, u64::from(*x));
            }
            8
        }
        Cmd::Barrier { aliasing, .. } => {
            both(&mut whole, &mut shape, 26 | u64::from(*aliasing) << 8);
            10
        }
        Cmd::Discard { texture } => {
            both(&mut whole, &mut shape, 31);
            mix(&mut whole, *texture);
            0
        }
        // A heap translation (a few a frame): by all it says of itself.
        Cmd::Translate(t) => {
            both(&mut whole, &mut shape, 27);
            for b in format!("{t:?}").bytes() {
                mix(&mut whole, u64::from(b));
            }
            0
        }
        Cmd::Queue(kind) => {
            both(&mut whole, &mut shape, 32 | u64::from(*kind) << 8);
            0
        }
        Cmd::Event(_) => {
            both(&mut whole, &mut shape, 33);
            0
        }
        Cmd::Metal(work) => {
            both(&mut whole, &mut shape, 28);
            mix(&mut whole, std::sync::Arc::as_ptr(work) as usize as u64);
            0
        }
    };
    (kind, whole, shape)
}

/// One frame's lists: by whole hash, how many; by shape, the commands'
/// whole hashes of the first list of that shape.
#[derive(Default)]
struct Frame {
    whole: HashMap<u64, u32>,
    shape: HashMap<u64, Vec<u64>>,
}

#[derive(Default)]
struct State {
    before: Frame,
    now: Frame,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// What the line counts.
#[derive(Clone, Copy)]
enum C {
    Lists,
    Commands,
    Work,
    WholeLists,
    WholeCommands,
    WholeWork,
    ShapeLists,
    ShapeCommands,
    ShapeWork,
    HashNs,
}

const COUNTS: usize = C::HashNs as usize + 1;
static N: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static DIFFER: [AtomicU64; KINDS.len()] = [const { AtomicU64::new(0) }; KINDS.len()];
static SAME: [AtomicU64; KINDS.len()] = [const { AtomicU64::new(0) }; KINDS.len()];

fn add(c: C, n: u64) {
    N[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// Notes a list of `cmds` executed.
pub(crate) fn executed(cmds: &[Cmd]) {
    if !on() {
        return;
    }
    let started = Instant::now();
    let mut kinds = Vec::with_capacity(cmds.len());
    let mut wholes = Vec::with_capacity(cmds.len());
    let (mut whole, mut shape) = (0u64, 0u64);
    let mut work = 0u64;
    for cmd in cmds {
        let (k, w, s) = hashes(cmd);
        kinds.push(k);
        wholes.push(w);
        mix(&mut whole, w);
        mix(&mut shape, s);
        work += u64::from(k == 4 || k == 5);
    }
    let n = cmds.len() as u64;
    add(C::Lists, 1);
    add(C::Commands, n);
    add(C::Work, work);
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    if state.before.whole.get(&whole).is_some_and(|&c| c > 0) {
        add(C::WholeLists, 1);
        add(C::WholeCommands, n);
        add(C::WholeWork, work);
        if let Some(c) = state.before.whole.get_mut(&whole) {
            *c -= 1;
        }
    } else if let Some(before) = state.before.shape.get(&shape) {
        add(C::ShapeLists, 1);
        add(C::ShapeCommands, n);
        add(C::ShapeWork, work);
        for ((k, w), b) in kinds.iter().zip(&wholes).zip(before) {
            if w == b {
                SAME[*k].fetch_add(1, Ordering::Relaxed);
            } else {
                DIFFER[*k].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    *state.now.whole.entry(whole).or_insert(0) += 1;
    state.now.shape.entry(shape).or_insert(wholes);
    drop(kinds);
    add(C::HashNs, started.elapsed().as_nanos() as u64);
}

/// A frame ended: its lists are the ones the next is compared with.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    state.before = std::mem::take(&mut state.now);
}

/// The line since the last, per `per` (frames, or seconds where `frames`
/// is false, after which the lists so far count as a frame).
pub(crate) fn report(per: f64, unit: &str, frames: bool) -> Option<String> {
    if !on() {
        return None;
    }
    if !frames {
        frame();
    }
    let v: Vec<u64> = N.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let g = |c: C| v[c as usize] as f64;
    let share = |a: C, of: C| {
        if g(of) > 0.0 {
            100.0 * g(a) / g(of)
        } else {
            0.0
        }
    };
    let differ: Vec<String> = KINDS
        .iter()
        .enumerate()
        .filter_map(|(i, name)| {
            let d = DIFFER[i].swap(0, Ordering::Relaxed);
            let s = SAME[i].swap(0, Ordering::Relaxed);
            (d + s > 0).then(|| {
                format!(
                    "{name} {:.0} of {:.0}",
                    d as f64 / per,
                    (d + s) as f64 / per
                )
            })
        })
        .collect();
    Some(format!(
        "mangrove-d3d12: lists repeating the frame before per {unit} (MANGROVE_D3D12_LIST_REPEATS): {:.1} lists of {:.0} commands ({:.0} draws, dispatches and indirect calls); \
         whole {:.1} lists ({:.0}%), {:.0}% of commands, {:.0}% of draws and dispatches; by shape only {:.1} lists ({:.0}%), {:.0}% of commands, {:.0}% of draws and dispatches; \
         of those by shape, commands differing at their place: {}; hashing {:.2} ms",
        g(C::Lists) / per,
        g(C::Commands) / per,
        g(C::Work) / per,
        g(C::WholeLists) / per,
        share(C::WholeLists, C::Lists),
        share(C::WholeCommands, C::Commands),
        share(C::WholeWork, C::Work),
        g(C::ShapeLists) / per,
        share(C::ShapeLists, C::Lists),
        share(C::ShapeCommands, C::Commands),
        share(C::ShapeWork, C::Work),
        if differ.is_empty() {
            "none".to_string()
        } else {
            differ.join(", ")
        },
        g(C::HashNs) / 1e6 / per,
    ))
}
