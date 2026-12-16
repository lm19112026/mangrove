//! A reference for the BVH the title's traversal reads (AMD GPURT's BVH4 as the title's own builder
//! writes it), a builder of it and a traversal model, on the CPU: the specification the GPU builder
//! (`tarponmsc-unix::rt_gpubuild`) is written and tested against.
//!
//! Every field below was read from the title's builder programs (`XboxBvhBuilder.dll`, 52 compute
//! programs): `InitHeaders`, `LoadTriangles`,
//! `RearrangeTriangles`, `ConstructBVH4`, `LoadInstances`, `GetBVHCompactedSize`, `DecompressHeader`, and
//! the rehydration kernels for the pointer types. A node pointer is `offset / 8` with the node type in its
//! low three bits (offset = `(ptr & !7) * 8`); a structure sits at a 256-byte aligned address and a
//! traversal starts from the root pointer in the header at byte 48 (`s_load_dword s40, [base | 48]`,
//! `s_cmp_gt_i32 s40, 0`: a root that is not positive means "nothing").
//!
//! # Structure
//! `[header 64][leaf nodes][pad to 128][box nodes, the root last]`; `(header+4 + 1) * 64` bytes are used.
//!
//! # Header (64 bytes, `InitHeaders` and `ConstructBVH4`)
//! * +0: flags word. Bit 31 set: 64-byte triangle leaves; clear: 128-byte leaves (instances).
//!   `ConstructBVH4` reads that sign bit to size the leaf region; the low bits (`0x0002_0006` in a dumped tree) are
//!   written by the host and not read by any program found.
//! * +4: index of the last 64-byte unit in use (size / 64 - 1). `GetBVHCompactedSize`: `(dword + 1) * 64`.
//! * +8, +44: host words (0 here). +12: the number of leaf nodes.
//! * +16: min xyz, +28: max xyz of everything (starts at FLT_MAX / -FLT_MAX).
//! * +40: byte offset of the first box node (`(64 + leaves * leaf_bytes + 127) & !127`).
//! * +48: the root node pointer (`-1` until built). +52: byte offset of the first leaf (64).
//! * +56: a side table of parent pointers the title's refit keeps (0 here: a build by us has none).
//! * +60: the box quantisation word, `0x007F_7FFF` = none. When bit 31 is set the boxes are stored relative
//!   to a centre and scaled by powers of two (`ConstructBVH4`, flag 4 of its constants); this model and the
//!   GPU builder only write and read the unquantised form.
//!
//! # Nodes
//! * Type 5, box32 (128 bytes): four child pointers (`0xffffffff` for none) in dwords 0-3, then four boxes of
//!   six f32 (min xyz, max xyz) from byte 16. An empty slot is pointer -1 with min `FLT_MAX` and max `-FLT_MAX`.
//! * Type 4, box16 (64 bytes): the same with boxes of three dwords of f16 pairs (`minx|miny`, `minz|maxx`,
//!   `maxy|maxz`) from byte 16, min rounded down and max rounded up to the f16 grid (`ConstructBVH4` adds
//!   8191 / masks the low 13 mantissa bits, then `legacyF32ToF16`); an empty slot is min +inf, max -inf.
//!   The builder picks per node (a criterion on how much the rounding grows the child boxes, flag 1 of its
//!   constants); this model picks per structure: all box16 when the whole structure fits f16 range.
//! * Types 0 and 1, a triangle node (64 bytes, one leaf pointer of type 0): V0..V3 as f32 from byte 0; type 0
//!   tests (V0, V1, V2), type 1 (V1, V3, V2) (the ISA table, `lower/bvh.rs`). +48: `GeometryIndex << 8 |
//!   flags` (bit 0 opaque) with bit 7 (128) set when the node holds two triangles; +52 the primitive index
//!   of the type-0 triangle, +56 of the type-1 triangle (-1 when single); +60 the id word: per triangle a
//!   nibble `I | J << 2` (type 0 in bits 0-3, type 1 in bits 8-11) naming which vertex weights (0 first, 1
//!   second, 2 third of the tested triple) are the barycentrics of the original triangle's vertices 1 and 2: a
//!   plain triangle is `9` (I = 1, J = 2); 0 marks a node that is not a triangle (pointer type 7, skipped).
//!   A traversal tests type 0, then type 1 of the same node when bit 7 of +48 is set.
//! * Type 6, an instance node (128 bytes, `LoadInstances`): +0 the object-to-world 3x4 exactly as in the
//!   D3D12 instance description (rows of four); +48 `InstanceID | mask << 24` (mask 0: the instance has no
//!   bottom level, the mask is cleared); +52 `contribution | flags << 24` (copied); +56 the bottom level's root
//!   pointer (30 bits) | bit 31 when the transform is the identity (determinant exactly 1 and the inverse's
//!   diagonal exactly 1: the title's test, which a pure translation also passes); +60 the bottom level's address >> 8 (low 32 bits); +64 the world-to-object transform
//!   as `[-(R^-1 t) (3), R^-1 row-major (9)]`; +112 the instance index; +116 the parent box pointer; +120 the
//!   bottom level's header word at +60; +124 unused.
//! * Type 7: no node (an invalid triangle, a procedural). Instance and procedural leaves return nothing from
//!   the box test of a traversal that does not know them.
//!
//! Wrong values are not harmless: the title's traversal reads them. The GPU builder must not write a byte
//! outside the size the title's prebuild gave ([`size_bound`] is what it checks before it dispatches).

use std::collections::HashMap;

pub const HEADER: usize = 64;
pub const NODE: usize = 64;
pub const BOX32: usize = 128;
pub const BOX16: usize = 64;
pub const INSTANCE: usize = 128;
pub const NO_CHILD: u32 = u32::MAX;

pub const TYPE_TRIANGLE: u32 = 0;
pub const TYPE_TRIANGLE1: u32 = 1;
pub const TYPE_BOX16: u32 = 4;
pub const TYPE_BOX32: u32 = 5;
pub const TYPE_INSTANCE: u32 = 6;
pub const TYPE_NONE: u32 = 7;

/// Bit 7 of a triangle node's +48 word: the node holds two triangles.
pub const PAIR_FLAG: u32 = 128;
/// Header word +60 without quantisation.
pub const QUANT_NONE: u32 = 0x007F_7FFF;
/// Header word +0: 64-byte triangle leaves; instances. The low part is what a dumped tree carries.
pub const HEADER_TRIANGLES: u32 = 0x8002_0006;
pub const HEADER_INSTANCES: u32 = 0x0002_0006;

/// Which optional encodings the builder writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Format {
    /// Box nodes as box16 (when the structure fits f16 range, else box32).
    pub box16: bool,
    /// Two adjacent triangles of one geometry that share an edge (opposite winding along it) become one node.
    pub pairs: bool,
}

/// One triangle of a bottom-level structure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    pub v: [[f32; 3]; 3],
    /// The node's +48 word without the pair bit: `GeometryIndex << 8 | flags`.
    pub geometry: u32,
    pub primitive: u32,
}

/// A built structure: its bytes (header first) and counts.
#[derive(Debug, Clone, PartialEq)]
pub struct Built {
    pub bytes: Vec<u8>,
    pub nodes: usize,
}

impl Built {
    /// The root node pointer (header +48).
    pub fn root(&self) -> u32 {
        rd_u32(&self.bytes, 48)
    }
}

pub type Box3 = [f32; 6];

pub fn union(a: Box3, b: Box3) -> Box3 {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].min(b[2]),
        a[3].max(b[3]),
        a[4].max(b[4]),
        a[5].max(b[5]),
    ]
}

pub const EMPTY_BOX: Box3 = [
    f32::MAX,
    f32::MAX,
    f32::MAX,
    -f32::MAX,
    -f32::MAX,
    -f32::MAX,
];

pub fn tri_box(t: &Triangle) -> Box3 {
    let mut b = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
    for v in &t.v {
        for k in 0..3 {
            b[k] = b[k].min(v[k]);
            b[k + 3] = b[k + 3].max(v[k]);
        }
    }
    b
}

/// A triangle the builder can use: all coordinates finite.
pub fn tri_valid(t: &Triangle) -> bool {
    t.v.iter().flatten().all(|x| x.is_finite())
}

/// Offset of the first box node and the leaf region's end for `leaves` leaves of `leaf_bytes`.
pub fn box_start(leaves: usize, leaf_bytes: usize) -> usize {
    (HEADER + leaves * leaf_bytes).next_multiple_of(128)
}

/// The most bytes a structure of `leaves` leaf nodes (`leaf_bytes` each) takes: the header, the leaves, the
/// alignment pad, and at most `n - 1` box32 nodes (a wide node has two children or more). The GPU builder
/// refuses to dispatch when the title's size is below this.
pub fn size_bound(_format: Format, leaves: usize, leaf_bytes: usize) -> usize {
    HEADER + leaves * leaf_bytes + 64 + leaves.saturating_sub(1).max(1) * BOX32
}

pub fn pointer(offset: usize, ty: u32) -> u32 {
    ((offset / 8) as u32) | ty
}

pub fn put_u32(out: &mut [u8], at: usize, v: u32) {
    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub fn put_f32(out: &mut [u8], at: usize, v: f32) {
    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub fn rd_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn rd_f32(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

// ------------------------------------------------------------------ f16 boxes

/// The f16 bits of `x` rounded toward zero (overflow: infinity; below the f16 range: denormal / zero).
fn f16_trunc(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let a = x.abs();
    if a.is_nan() {
        return sign | 0x7e00;
    }
    if a >= 65536.0 {
        return sign | 0x7c00;
    }
    let e = ((bits >> 23) & 255) as i32 - 127;
    if e >= -14 {
        sign | ((((e + 15) as u32) << 10) | ((bits & 0x7f_ffff) >> 13)) as u16
    } else {
        sign | (a * 16_777_216.0) as u16 // denormals: multiples of 2^-24
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => f32::from(m) * 2f32.powi(-24),
        31 => {
            if m == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + f32::from(m) / 1024.0) * 2f32.powi(i32::from(e) - 15),
    };
    if s == 1 { -v } else { v }
}

/// The f16 bits of the nearest f16 value at or below `x` (`down`) or at or above it.
pub fn f16_round(x: f32, down: bool) -> u16 {
    let t = f16_trunc(x);
    if f16_to_f32(t) == x || x.is_nan() {
        return t;
    }
    if t & 0x7fff == 0x7c00 && x.abs() >= 65536.0 {
        // Beyond the range: down from a large positive is the largest finite, up from a large negative too.
        return match (x > 0.0, down) {
            (true, true) => 0x7bff,
            (true, false) => 0x7c00,
            (false, true) => 0xfc00,
            (false, false) => 0xfbff,
        };
    }
    // Truncation moved toward zero: for a positive x that is down, for a negative x up.
    let toward_zero_is_down = x > 0.0;
    if toward_zero_is_down == down {
        t
    } else {
        t + 1 // one step away from zero (the sign bit stays: magnitude + 1)
    }
}

/// Four dwords-worth of a box16 slot: min rounded down, max rounded up.
pub fn box16_words(b: &Box3) -> [u32; 3] {
    let h: [u16; 6] = std::array::from_fn(|k| f16_round(b[k], k < 3));
    [
        u32::from(h[0]) | u32::from(h[1]) << 16,
        u32::from(h[2]) | u32::from(h[3]) << 16,
        u32::from(h[4]) | u32::from(h[5]) << 16,
    ]
}

pub fn box16_from_words(w: [u32; 3]) -> Box3 {
    [
        f16_to_f32(w[0] as u16),
        f16_to_f32((w[0] >> 16) as u16),
        f16_to_f32(w[1] as u16),
        f16_to_f32((w[1] >> 16) as u16),
        f16_to_f32(w[2] as u16),
        f16_to_f32((w[2] >> 16) as u16),
    ]
}

/// Whether a structure with these bounds can use box16 everywhere (every coordinate finite and in range).
pub fn fits_box16(b: &Box3) -> bool {
    b.iter().all(|x| x.is_finite() && x.abs() <= 60000.0)
}

// ------------------------------------------------------------------ triangle pairs

/// How the second triangle `b` joins the first `a` in one node: the rotation of `a` that gives V0..V2, the
/// rotation of `b` that is the type-1 triple (V1, V3, V2), and V3 = `b[(rb + 1) % 3]`. Needs the same geometry
/// word, and `b` to run the shared edge the other way (a mesh with one winding).
pub fn arrange(a: &Triangle, b: &Triangle) -> Option<(usize, usize)> {
    if a.geometry != b.geometry || !tri_valid(a) || !tri_valid(b) {
        return None;
    }
    for ra in 0..3 {
        let (v1, v2) = (a.v[(ra + 1) % 3], a.v[(ra + 2) % 3]);
        for rb in 0..3 {
            if b.v[rb] == v1 && b.v[(rb + 2) % 3] == v2 {
                return Some((ra, rb));
            }
        }
    }
    None
}

/// The id word of a node: the nibble of each triangle says where its original vertices 1 and 2 sit in the
/// tested triple (`ra`: the rotation of the original triangle that is the triple).
pub fn id_word(ra: usize, rb: Option<usize>) -> u32 {
    let nib = |r: usize| (((1 + 3 - r) % 3) | (((2 + 3 - r) % 3) << 2)) as u32;
    nib(ra) | rb.map_or(0, |r| nib(r) << 8)
}

fn write_triangle_node(
    out: &mut [u8],
    at: usize,
    a: &Triangle,
    b: Option<(&Triangle, usize, usize)>,
) {
    match b {
        None => {
            for (k, v) in a.v.iter().enumerate() {
                #[allow(clippy::needless_range_loop)]
                for c in 0..3 {
                    put_f32(out, at + k * 12 + c * 4, v[c]);
                }
            }
            for c in 0..3 {
                put_f32(out, at + 36 + c * 4, a.v[2][c]);
            }
            put_u32(out, at + 48, a.geometry);
            put_u32(out, at + 52, a.primitive);
            put_u32(out, at + 56, u32::MAX);
            put_u32(out, at + 60, id_word(0, None));
        }
        Some((b, ra, rb)) => {
            let v = [
                a.v[ra],
                a.v[(ra + 1) % 3],
                a.v[(ra + 2) % 3],
                b.v[(rb + 1) % 3],
            ];
            for (k, p) in v.iter().enumerate() {
                #[allow(clippy::needless_range_loop)]
                for c in 0..3 {
                    put_f32(out, at + k * 12 + c * 4, p[c]);
                }
            }
            put_u32(out, at + 48, a.geometry | PAIR_FLAG);
            put_u32(out, at + 52, a.primitive);
            put_u32(out, at + 56, b.primitive);
            put_u32(out, at + 60, id_word(ra, Some(rb)));
        }
    }
}

// ------------------------------------------------------------------ the builder

/// One leaf of a tree under construction.
struct Leaf {
    node: usize, // byte offset of its node
    ty: u32,
    bx: Box3,
}

#[allow(dead_code)]
struct Tree {
    out: Vec<u8>,
    boxes: Vec<(Box3, [Option<usize>; 4], bool)>, // wide nodes, children as leaf (< n) or wide (>= n) indices
}

/// Builds the wide tree over `leaves` by median split on the longest axis; wide node indices are returned
/// bottom-up (a node after its children) so the root is last.
fn wide(
    leaves: &[Leaf],
    idx: &mut [usize],
    nodes: &mut Vec<([Option<usize>; 4], [Box3; 4])>,
) -> usize {
    let n = leaves.len();
    if idx.len() == 1 {
        return idx[0];
    }
    let whole = idx.iter().map(|&i| leaves[i].bx).reduce(union).unwrap();
    let axis = (0..3)
        .max_by(|&a, &b| (whole[a + 3] - whole[a]).total_cmp(&(whole[b + 3] - whole[b])))
        .unwrap();
    idx.sort_by(|&a, &b| {
        let c = |i: usize| leaves[i].bx[axis] + leaves[i].bx[axis + 3];
        c(a).total_cmp(&c(b))
    });
    let len = idx.len();
    let mut kids = [None; 4];
    let mut boxes = [EMPTY_BOX; 4];
    let mut slot = 0;
    for k in 0..4 {
        let (lo, hi) = (len * k / 4, len * (k + 1) / 4);
        if lo == hi {
            continue;
        }
        let part = &mut idx[lo..hi];
        let b = part.iter().map(|&i| leaves[i].bx).reduce(union).unwrap();
        let child = wide(leaves, part, nodes);
        kids[slot] = Some(child);
        boxes[slot] = b;
        slot += 1;
    }
    nodes.push((kids, boxes));
    n + nodes.len() - 1
}

fn init_header(out: &mut [u8], flags: u32, leaves: usize, bounds: Box3) {
    put_u32(out, 0, flags);
    put_u32(out, 12, leaves as u32);
    for (k, x) in bounds.iter().enumerate() {
        put_f32(out, 16 + k * 4, *x);
    }
    put_u32(out, 48, u32::MAX);
    put_u32(out, 52, HEADER as u32);
    put_u32(out, 60, QUANT_NONE);
}

/// Writes the tree over `leaves` (all leaf nodes already in `out`) and finishes the header.
fn finish_tree(
    out: &mut Vec<u8>,
    leaves: &[Leaf],
    leaf_bytes: usize,
    flags: u32,
    box16: bool,
    instance: bool,
) -> usize {
    let n = leaves.len();
    let bounds = leaves.iter().map(|l| l.bx).fold(EMPTY_BOX, union);
    let start = box_start(n, leaf_bytes);
    out.resize(start.max(out.len()), 0);
    let mut nodes = Vec::new();
    let root = if n == 0 {
        None
    } else {
        let mut idx: Vec<usize> = (0..n).collect();
        Some(wide(leaves, &mut idx, &mut nodes))
    };
    let b16 = box16 && fits_box16(&bounds);
    let bsize = if b16 { BOX16 } else { BOX32 };
    let m = nodes.len();
    // Wide node j is allocated in order: children before parents, the root last.
    let offset = |j: usize| start + j * bsize;
    out.resize(start + m * bsize, 0);
    let ptr_of = |i: usize| -> u32 {
        if i < n {
            pointer(leaves[i].node, leaves[i].ty)
        } else {
            pointer(offset(i - n), if b16 { TYPE_BOX16 } else { TYPE_BOX32 })
        }
    };
    for (j, (kids, boxes)) in nodes.iter().enumerate() {
        let at = offset(j);
        for s in 0..4 {
            let (p, b) = match kids[s] {
                Some(c) => (ptr_of(c), boxes[s]),
                None => (NO_CHILD, EMPTY_BOX),
            };
            put_u32(out, at + s * 4, p);
            if b16 {
                let w = if kids[s].is_some() {
                    box16_words(&b)
                } else {
                    [0x7c00_7c00, 0xfc00_7c00, 0xfc00_fc00]
                };
                for (k, x) in w.iter().enumerate() {
                    put_u32(out, at + 16 + s * 12 + k * 4, *x);
                }
            } else {
                for (a, x) in b.iter().enumerate() {
                    put_f32(out, at + 16 + s * 24 + a * 4, *x);
                }
            }
            if instance
                && let Some(c) = kids[s]
                    && c < n {
                        put_u32(
                            out,
                            leaves[c].node + 116,
                            pointer(at, if b16 { TYPE_BOX16 } else { TYPE_BOX32 }),
                        );
                    }
        }
    }
    let end = if m > 0 {
        start + m * bsize
    } else {
        HEADER + n * leaf_bytes
    };
    let used = end.next_multiple_of(64);
    out.resize(used, 0);
    init_header(out, flags, n, if n == 0 { EMPTY_BOX } else { bounds });
    put_u32(out, 4, (used / 64 - 1) as u32);
    put_u32(out, 40, start as u32);
    if let Some(r) = root {
        put_u32(out, 48, ptr_of(r));
    }
    m
}

/// Builds a bottom-level structure over `tris`.
pub fn build_bottom(format: Format, tris: &[Triangle]) -> Built {
    // Leaves: pairs of consecutive triangles that can share a node (the title pairs 2k and 2k+1), the rest alone.
    struct Item<'a> {
        a: &'a Triangle,
        b: Option<(&'a Triangle, usize, usize)>,
    }
    let mut items: Vec<Item> = Vec::new();
    let mut i = 0;
    while i < tris.len() {
        if format.pairs && i + 1 < tris.len()
            && let Some((ra, rb)) = arrange(&tris[i], &tris[i + 1]) {
                items.push(Item {
                    a: &tris[i],
                    b: Some((&tris[i + 1], ra, rb)),
                });
                i += 2;
                continue;
            }
        items.push(Item {
            a: &tris[i],
            b: None,
        });
        i += 1;
    }
    let n = items.len();
    let mut out = vec![0u8; HEADER + n * NODE];
    let mut leaves = Vec::new();
    for (k, it) in items.iter().enumerate() {
        let at = HEADER + k * NODE;
        let valid = tri_valid(it.a) && it.b.is_none_or(|(b, _, _)| tri_valid(b));
        let mut bx = if valid { tri_box(it.a) } else { EMPTY_BOX };
        if let Some((b, _, _)) = it.b {
            bx = union(bx, tri_box(b));
        }
        if valid {
            write_triangle_node(&mut out, at, it.a, it.b);
        } else {
            // Not a triangle: ids -1, id word 0, pointer type 7.
            put_u32(&mut out, at + 48, it.a.geometry);
            put_u32(&mut out, at + 52, u32::MAX);
            put_u32(&mut out, at + 56, u32::MAX);
        }
        leaves.push(Leaf {
            node: at,
            ty: if valid { TYPE_TRIANGLE } else { TYPE_NONE },
            bx,
        });
    }
    let m = finish_tree(
        &mut out,
        &leaves,
        NODE,
        HEADER_TRIANGLES,
        format.box16,
        false,
    );
    Built {
        bytes: out,
        nodes: n + m,
    }
}

/// One instance of a top-level structure (what a D3D12 instance description says, and the bottom level).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instance {
    /// Object to world, row-major 3x4 (D3D12's `Transform`).
    pub object_to_world: [f32; 12],
    /// 24 bits.
    pub id: u32,
    pub mask: u8,
    /// 24 bits.
    pub contribution: u32,
    /// The description's flags byte.
    pub flags: u8,
    /// The bottom level's address (256-aligned) and its structure's bytes' header words.
    pub blas_base: u64,
    pub blas_root: u32,
    /// The bottom level's header bounds.
    pub blas_bounds: Box3,
}

/// The inverse of a row-major 3x4 affine transform as the instance node stores it: `[-(R^-1 t) (3), R^-1 (9)]`,
/// and whether the transform is the identity by the title's test. Float arithmetic as `LoadInstances` does it
/// (cofactors times 1/det; 0 for a singular matrix).
pub fn instance_inverse(m: &[f32; 12]) -> ([f32; 12], bool) {
    let (m00, m01, m02, t0) = (m[0], m[1], m[2], m[3]);
    let (m10, m11, m12, t1) = (m[4], m[5], m[6], m[7]);
    let (m20, m21, m22, t2) = (m[8], m[9], m[10], m[11]);
    let c = [
        m11 * m22 - m21 * m12,
        m21 * m02 - m01 * m22,
        m01 * m12 - m11 * m02,
        m12 * m20 - m10 * m22,
        m00 * m22 - m20 * m02,
        m10 * m02 - m00 * m12,
        m10 * m21 - m11 * m20,
        m20 * m01 - m00 * m21,
        m00 * m11 - m10 * m01,
    ];
    // det = dot(first column of cofactors..., first column of m)
    let det = c[0].mul_add(m00, c[1].mul_add(m10, c[2] * m20));
    let det = if det == 0.0 { 0.0 } else { det };
    let id = if det == 0.0 { 0.0 } else { 1.0 / det };
    let inv: [f32; 9] = std::array::from_fn(|k| c[k] * id);
    let tr = |r: usize| -(inv[r * 3].mul_add(t0, inv[r * 3 + 1].mul_add(t1, inv[r * 3 + 2] * t2)));
    let out = [
        tr(0),
        tr(1),
        tr(2),
        inv[0],
        inv[1],
        inv[2],
        inv[3],
        inv[4],
        inv[5],
        inv[6],
        inv[7],
        inv[8],
    ];
    let ident = det == 1.0 && inv[0] == 1.0 && inv[4] == 1.0 && inv[8] == 1.0;
    (out, ident)
}

/// Builds a top-level structure over `instances` (instance index = position).
pub fn build_top(format: Format, instances: &[Instance]) -> Built {
    let n = instances.len();
    let mut out = vec![0u8; HEADER + n * INSTANCE];
    let mut leaves = Vec::new();
    for (k, i) in instances.iter().enumerate() {
        let at = HEADER + k * INSTANCE;
        let usable = i.mask != 0;
        for (q, v) in i.object_to_world.iter().enumerate() {
            put_f32(&mut out, at + q * 4, *v);
        }
        let (inv, ident) = instance_inverse(&i.object_to_world);
        put_u32(
            &mut out,
            at + 48,
            i.id & 0xff_ffff | if usable { u32::from(i.mask) << 24 } else { 0 },
        );
        put_u32(
            &mut out,
            at + 52,
            i.contribution & 0xff_ffff | u32::from(i.flags) << 24,
        );
        put_u32(
            &mut out,
            at + 56,
            if usable {
                i.blas_root & 0x3fff_ffff | if ident { 1 << 31 } else { 0 }
            } else {
                0
            },
        );
        put_u32(
            &mut out,
            at + 60,
            if usable { (i.blas_base >> 8) as u32 } else { 0 },
        );
        for (q, v) in inv.iter().enumerate() {
            put_f32(&mut out, at + 64 + q * 4, *v);
        }
        put_u32(&mut out, at + 112, k as u32);
        put_u32(&mut out, at + 120, QUANT_NONE);
        let bx = if usable {
            world_box(&i.object_to_world, &i.blas_bounds)
        } else {
            EMPTY_BOX
        };
        leaves.push(Leaf {
            node: at,
            ty: TYPE_INSTANCE,
            bx,
        });
    }
    let m = finish_tree(
        &mut out,
        &leaves,
        INSTANCE,
        HEADER_INSTANCES,
        format.box16,
        true,
    );
    Built {
        bytes: out,
        nodes: n + m,
    }
}

pub fn world_box(m: &[f32; 12], b: &Box3) -> Box3 {
    let mut out = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
    for corner in 0..8 {
        let p = [
            if corner & 1 == 0 { b[0] } else { b[3] },
            if corner & 2 == 0 { b[1] } else { b[4] },
            if corner & 4 == 0 { b[2] } else { b[5] },
        ];
        for r in 0..3 {
            let v = m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3];
            out[r] = out[r].min(v);
            out[r + 3] = out[r + 3].max(v);
        }
    }
    out
}

/// Refits `built` (a bottom level made by [`build_bottom`] with the same `format` over the same triangles):
/// vertices rewritten from `moved` (matched by geometry word and primitive), boxes recomputed bottom up, the
/// topology, the ids, and the header's bounds updated.
pub fn refit_bottom(built: &mut Built, format: Format, moved: &[Triangle]) {
    let by_id: HashMap<(u32, u32), &Triangle> = moved
        .iter()
        .map(|t| ((t.geometry, t.primitive), t))
        .collect();
    let b = &mut built.bytes;
    let b16 = rd_u32(b, 48) & 7 == TYPE_BOX16
        || (format.box16 && rd_u32(b, 48) & 7 != TYPE_BOX32 && false);
    fn walk(b: &mut [u8], ptr: u32, by_id: &HashMap<(u32, u32), &Triangle>) -> Box3 {
        let (ty, at) = (ptr & 7, ((ptr & !7) as usize) * 8);
        if ty == TYPE_TRIANGLE {
            let g = rd_u32(b, at + 48);
            let (geom, pair) = (g & !PAIR_FLAG, g & PAIR_FLAG != 0);
            let a = by_id.get(&(geom, rd_u32(b, at + 52)));
            let Some(a) = a else { return EMPTY_BOX };
            let id = rd_u32(b, at + 60);
            let mut bx = tri_box(a);
            let mut v = [a.v[0], a.v[1], a.v[2], a.v[2]];
            if pair {
                let bt = by_id.get(&(geom, rd_u32(b, at + 56)));
                if let Some(bt) = bt {
                    // The stored nibbles say how each original triangle sits in its triple.
                    let place = |nib: u32, t: &Triangle| -> [[f32; 3]; 3] {
                        let (i, j) = ((nib & 3) as usize, ((nib >> 2) & 3) as usize);
                        let mut triple = [[0.0f32; 3]; 3];
                        let k = (3 - i + 1) % 3; // position of original vertex 0
                        triple[i] = t.v[1];
                        triple[j] = t.v[2];
                        triple[k] = t.v[0];
                        triple
                    };
                    let t0 = place(id & 15, a);
                    let t1 = place((id >> 8) & 15, bt);
                    // V0..V2 = t0; type 1 triple (V1, V3, V2) = t1.
                    v = [t0[0], t0[1], t0[2], t1[1]];
                    bx = union(bx, tri_box(bt));
                }
            }
            for (k, p) in v.iter().enumerate() {
                #[allow(clippy::needless_range_loop)]
                for c in 0..3 {
                    put_f32(b, at + k * 12 + c * 4, p[c]);
                }
            }
            return bx;
        }
        if ty == TYPE_TRIANGLE1 || ty == TYPE_NONE {
            return EMPTY_BOX;
        }
        let b16 = ty == TYPE_BOX16;
        let mut whole = EMPTY_BOX;
        for s in 0..4 {
            let child = rd_u32(b, at + s * 4);
            if child == NO_CHILD {
                continue;
            }
            let cb = walk(b, child, by_id);
            if b16 {
                for (k, w) in box16_words(&cb).iter().enumerate() {
                    put_u32(b, at + 16 + s * 12 + k * 4, *w);
                }
            } else {
                for (a, x) in cb.iter().enumerate() {
                    put_f32(b, at + 16 + s * 24 + a * 4, *x);
                }
            }
            whole = union(whole, cb);
        }
        whole
    }
    let _ = b16;
    let root = rd_u32(b, 48);
    if (root as i32) > 0 {
        let bx = walk(b, root, &by_id);
        for (k, x) in bx.iter().enumerate() {
            put_f32(b, 16 + k * 4, *x);
        }
    }
}

// ------------------------------------------------------------------ traversal model

/// A ray.
#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub tmax: f32,
}

/// A hit: distance, geometry index and primitive, and the instance id (0 for a bottom level alone).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub t: f32,
    pub geometry: u32,
    pub primitive: u32,
    pub instance: u32,
}

fn slab(b: &Box3, ray: &Ray, inv: [f32; 3]) -> bool {
    let (mut tmin, mut tmax) = (0.0f32, ray.tmax);
    for a in 0..3 {
        let (mut t0, mut t1) = (
            (b[a] - ray.origin[a]) * inv[a],
            (b[a + 3] - ray.origin[a]) * inv[a],
        );
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        if ray.dir[a] == 0.0 {
            if ray.origin[a] < b[a] || ray.origin[a] > b[a + 3] {
                return false;
            }
            continue;
        }
        tmin = tmin.max(t0);
        tmax = tmax.min(t1);
    }
    tmin <= tmax
}

fn moller(v: &[[f32; 3]; 3], ray: &Ray) -> Option<f32> {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
    let h = cross(ray.dir, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / det;
    let s = sub(ray.origin, v[0]);
    let u = f * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let w = f * dot(ray.dir, q);
    if w < 0.0 || u + w > 1.0 {
        return None;
    }
    let t = f * dot(e2, q);
    (t > 0.0 && t <= ray.tmax).then_some(t)
}

/// Traverses `bytes` as the title's code does: from the header's root pointer (+48; not positive: no hit), a
/// stack of node pointers, box16 and box32 nodes with the slab test, triangle nodes with Moeller-Trumbore
/// (type 0, then type 1 when the node's pair bit is set), instance nodes (mask test, the +64 transform, the
/// bottom level named by +60 << 8 in `bottoms` and started at the root in +56; bit 31 of +56: identity).
/// `any_hit` stops at the first hit. A pointer outside `bytes` or a loop is `Err`.
pub fn trace(
    bytes: &[u8],
    bottoms: &HashMap<u64, &[u8]>,
    ray: &Ray,
    ray_mask: u8,
    any_hit: bool,
) -> Result<Option<Hit>, &'static str> {
    let mut best: Option<Hit> = None;
    let mut ray = *ray;
    let root = if bytes.len() >= HEADER {
        rd_u32(bytes, 48)
    } else {
        return Err("no header");
    };
    trace_in(
        bytes, root, bottoms, &mut ray, ray_mask, any_hit, 0, &mut best, 0,
    )?;
    Ok(best)
}

#[allow(clippy::too_many_arguments)]
fn trace_in(
    bytes: &[u8],
    root: u32,
    bottoms: &HashMap<u64, &[u8]>,
    ray: &mut Ray,
    ray_mask: u8,
    any_hit: bool,
    instance: u32,
    best: &mut Option<Hit>,
    depth: u32,
) -> Result<(), &'static str> {
    if depth > 1 {
        return Err("an instance inside a bottom level");
    }
    if (root as i32) <= 0 {
        return Ok(());
    }
    let mut stack = vec![root];
    let mut steps = 0usize;
    while let Some(ptr) = stack.pop() {
        steps += 1;
        if steps > 1 << 22 {
            return Err("a loop in the tree");
        }
        let at = ((ptr & !7) as usize) * 8;
        let inv = [1.0 / ray.dir[0], 1.0 / ray.dir[1], 1.0 / ray.dir[2]];
        match ptr & 7 {
            TYPE_TRIANGLE | TYPE_TRIANGLE1 => {
                if at + NODE > bytes.len() {
                    return Err("a triangle node outside the structure");
                }
                let v: Vec<[f32; 3]> = (0..4)
                    .map(|k| [0, 1, 2].map(|a| rd_f32(bytes, at + k * 12 + a * 4)))
                    .collect();
                let g = rd_u32(bytes, at + 48);
                let mut tests = vec![([v[0], v[1], v[2]], rd_u32(bytes, at + 52))];
                if g & PAIR_FLAG != 0 {
                    tests.push(([v[1], v[3], v[2]], rd_u32(bytes, at + 56)));
                }
                for (tv, prim) in tests {
                    if let Some(t) = moller(&tv, ray)
                        && best.is_none_or(|h| t < h.t) {
                            *best = Some(Hit {
                                t,
                                geometry: g >> 8,
                                primitive: prim,
                                instance,
                            });
                            ray.tmax = t;
                            if any_hit {
                                return Ok(());
                            }
                        }
                }
            }
            TYPE_BOX16 | TYPE_BOX32 => {
                let b16 = ptr & 7 == TYPE_BOX16;
                if at + if b16 { BOX16 } else { BOX32 } > bytes.len() {
                    return Err("a box node outside the structure");
                }
                let mut hits: Vec<(f32, u32)> = Vec::new();
                for s in 0..4 {
                    let child = rd_u32(bytes, at + s * 4);
                    if child == NO_CHILD {
                        continue;
                    }
                    let b: Box3 = if b16 {
                        box16_from_words(std::array::from_fn(|k| {
                            rd_u32(bytes, at + 16 + s * 12 + k * 4)
                        }))
                    } else {
                        std::array::from_fn(|a| rd_f32(bytes, at + 16 + s * 24 + a * 4))
                    };
                    if slab(&b, ray, inv) {
                        let c = [
                            (b[0] + b[3]) * 0.5 - ray.origin[0],
                            (b[1] + b[4]) * 0.5 - ray.origin[1],
                            (b[2] + b[5]) * 0.5 - ray.origin[2],
                        ];
                        hits.push((c[0] * c[0] + c[1] * c[1] + c[2] * c[2], child));
                    }
                }
                hits.sort_by(|a, b| b.0.total_cmp(&a.0));
                stack.extend(hits.iter().map(|h| h.1));
            }
            TYPE_INSTANCE => {
                if at + INSTANCE > bytes.len() {
                    return Err("an instance node outside the structure");
                }
                let idmask = rd_u32(bytes, at + 48);
                if (idmask >> 24) as u8 & ray_mask == 0 {
                    continue;
                }
                let r = rd_u32(bytes, at + 56);
                let base = u64::from(rd_u32(bytes, at + 60)) << 8;
                let Some(bottom) = bottoms.get(&base) else {
                    continue;
                };
                let w: [f32; 12] = std::array::from_fn(|k| rd_f32(bytes, at + 64 + k * 4));
                // Bit 31 of +56 says the rotation part is the identity (a program may then only add the
                // translation); the full transform gives the same ray.
                let mut local = Ray {
                    origin: [0, 1, 2].map(|k| {
                        w[3 + k * 3] * ray.origin[0]
                            + w[4 + k * 3] * ray.origin[1]
                            + w[5 + k * 3] * ray.origin[2]
                            + w[k]
                    }),
                    dir: [0, 1, 2].map(|k| {
                        w[3 + k * 3] * ray.dir[0]
                            + w[4 + k * 3] * ray.dir[1]
                            + w[5 + k * 3] * ray.dir[2]
                    }),
                    tmax: ray.tmax,
                };
                let before = *best;
                trace_in(
                    bottom,
                    r & 0x3fff_ffff,
                    bottoms,
                    &mut local,
                    ray_mask,
                    any_hit,
                    idmask & 0xff_ffff,
                    best,
                    depth + 1,
                )?;
                if *best != before {
                    ray.tmax = best.map_or(ray.tmax, |h| h.t);
                    if any_hit {
                        return Ok(());
                    }
                }
            }
            TYPE_NONE => {}
            _ => return Err("a node type this model does not know"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.f()
        }
    }

    fn soup(rng: &mut Rng, n: usize, geometry: u32) -> Vec<Triangle> {
        (0..n)
            .map(|k| {
                let c = [
                    rng.range(0.0, 10.0),
                    rng.range(0.0, 10.0),
                    rng.range(0.0, 10.0),
                ];
                let v = [0, 1, 2].map(|_| {
                    [
                        c[0] + rng.range(-0.4, 0.4),
                        c[1] + rng.range(-0.4, 0.4),
                        c[2] + rng.range(-0.4, 0.4),
                    ]
                });
                Triangle {
                    v,
                    geometry: geometry << 8 | 1,
                    primitive: k as u32,
                }
            })
            .collect()
    }

    fn grid(n: usize, geometry: u32) -> Vec<Triangle> {
        let p = |x: usize, z: usize| [x as f32, ((x * 7 + z * 3) % 5) as f32 * 0.1, z as f32];
        let mut v = Vec::new();
        for z in 0..n {
            for x in 0..n {
                let (a, b, c, d) = (p(x, z), p(x + 1, z), p(x, z + 1), p(x + 1, z + 1));
                let k = (z * n + x) as u32 * 2;
                v.push(Triangle {
                    v: [a, b, c],
                    geometry: geometry << 8 | 1,
                    primitive: k,
                });
                v.push(Triangle {
                    v: [b, d, c],
                    geometry: geometry << 8 | 1,
                    primitive: k + 1,
                });
            }
        }
        v
    }

    fn brute(tris: &[Triangle], ray: &Ray) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        for t in tris {
            if let Some(d) = moller(&t.v, ray)
                && best.is_none_or(|h| d < h.t) {
                    best = Some(Hit {
                        t: d,
                        geometry: t.geometry >> 8,
                        primitive: t.primitive,
                        instance: 0,
                    });
                }
        }
        best
    }

    fn rays(rng: &mut Rng, n: usize) -> Vec<Ray> {
        (0..n)
            .map(|_| Ray {
                origin: [
                    rng.range(-2.0, 12.0),
                    rng.range(-2.0, 12.0),
                    rng.range(-2.0, 12.0),
                ],
                dir: [
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                ],
                tmax: 40.0,
            })
            .collect()
    }

    const FORMATS: [Format; 4] = [
        Format {
            box16: false,
            pairs: false,
        },
        Format {
            box16: true,
            pairs: false,
        },
        Format {
            box16: false,
            pairs: true,
        },
        Format {
            box16: true,
            pairs: true,
        },
    ];

    /// The header, the node types, ids, box encodings and the sizes as the title's builder writes them.
    fn check_structure(b: &Built, tris: &[Triangle], format: Format) {
        let bytes = &b.bytes;
        assert_eq!(bytes.len() % 64, 0);
        assert_eq!(
            (rd_u32(bytes, 4) as usize + 1) * 64,
            bytes.len(),
            "header +4 is the last used 64-byte unit"
        );
        assert_eq!(rd_u32(bytes, 0) >> 31, 1);
        assert_eq!(rd_u32(bytes, 52), 64);
        assert_eq!(rd_u32(bytes, 60), QUANT_NONE);
        let leaves = rd_u32(bytes, 12) as usize;
        assert!(bytes.len() <= size_bound(format, leaves, NODE));
        let root = rd_u32(bytes, 48);
        if tris.is_empty() {
            assert_eq!(root, u32::MAX);
            return;
        }
        assert!((root as i32) > 0);
        let mut seen = std::collections::HashSet::new();
        let mut prims = std::collections::HashSet::new();
        let mut stack = vec![root];
        while let Some(p) = stack.pop() {
            let at = ((p & !7) as usize) * 8;
            assert_eq!(at % 64, 0);
            assert!(seen.insert(at), "a node reached twice");
            match p & 7 {
                TYPE_TRIANGLE => {
                    assert!(at >= HEADER && at < rd_u32(bytes, 40) as usize);
                    let g = rd_u32(bytes, at + 48);
                    assert!(prims.insert((g & !PAIR_FLAG, rd_u32(bytes, at + 52))));
                    if g & PAIR_FLAG != 0 {
                        assert!(format.pairs);
                        assert!(prims.insert((g & !PAIR_FLAG, rd_u32(bytes, at + 56))));
                        assert_ne!(rd_u32(bytes, at + 60) >> 8, 0);
                    } else {
                        assert_eq!(rd_u32(bytes, at + 56), u32::MAX);
                        assert_eq!(rd_u32(bytes, at + 60), 9);
                    }
                }
                ty @ (TYPE_BOX16 | TYPE_BOX32) => {
                    assert_eq!(
                        ty == TYPE_BOX16,
                        rd_u32(bytes, 4) != 0 && format.box16 && ty == TYPE_BOX16
                    );
                    assert!(at >= rd_u32(bytes, 40) as usize);
                    for s in 0..4 {
                        let c = rd_u32(bytes, at + s * 4);
                        if c != NO_CHILD {
                            stack.push(c);
                        }
                    }
                }
                t => panic!("type {t}"),
            }
        }
        assert_eq!(prims.len(), tris.len(), "every triangle reached once");
        // The root is the last node.
        if root & 7 >= 4 {
            let size = if root & 7 == TYPE_BOX16 { BOX16 } else { BOX32 };
            assert_eq!(((root & !7) as usize) * 8 + size, bytes.len());
        }
    }

    #[test]
    fn the_nibbles_of_a_plain_triangle_are_nine() {
        assert_eq!(id_word(0, None), 9);
        // A rotation puts the original vertices at other positions of the triple.
        assert_eq!(id_word(1, None), 4);
    }

    #[test]
    fn a_bottom_level_matches_brute_force_in_every_format() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for format in FORMATS {
            for set in [soup(&mut rng, 600, 7), grid(20, 2)] {
                let built = build_bottom(format, &set);
                check_structure(&built, &set, format);
                let none = HashMap::new();
                let mut hits = 0;
                for ray in rays(&mut rng, 2000) {
                    let want = brute(&set, &ray);
                    let got = trace(&built.bytes, &none, &ray, 0xff, false).unwrap();
                    hits += usize::from(want.is_some());
                    match (want, got) {
                        (None, None) => {}
                        (Some(w), Some(g)) => {
                            assert!((w.t - g.t).abs() < 1e-3, "{format:?}: {w:?} vs {g:?}");
                            assert_eq!(g.geometry, w.geometry);
                        }
                        other => panic!("{format:?}: {other:?}"),
                    }
                    assert_eq!(
                        trace(&built.bytes, &none, &ray, 0xff, true)
                            .unwrap()
                            .is_some(),
                        want.is_some()
                    );
                }
                assert!(hits > 100, "{hits}");
            }
        }
    }

    #[test]
    fn pairs_share_a_node_and_box16_rounds_outward() {
        let g = grid(10, 1);
        let plain = build_bottom(Format::default(), &g);
        let paired = build_bottom(
            Format {
                box16: false,
                pairs: true,
            },
            &g,
        );
        assert_eq!(rd_u32(&paired.bytes, 12), 100);
        assert_eq!(rd_u32(&plain.bytes, 12), 200);
        let b16 = build_bottom(
            Format {
                box16: true,
                pairs: false,
            },
            &g,
        );
        assert!(b16.bytes.len() < plain.bytes.len());
        assert_eq!(rd_u32(&b16.bytes, 48) & 7, TYPE_BOX16);
        // Conservative: every f16 box contains the exact box.
        for x in [
            -70000.0f32,
            -1.0 / 3.0,
            0.0,
            1e-9,
            0.1,
            2.0 / 3.0,
            100.7,
            65504.0,
            65519.0,
        ] {
            let (d, u) = (
                f16_to_f32(f16_round(x, true)),
                f16_to_f32(f16_round(x, false)),
            );
            assert!(d <= x && x <= u, "{x}: {d} {u}");
        }
        assert_eq!(f16_to_f32(f16_round(0.5, true)), 0.5);
    }

    #[test]
    fn invalid_triangles_are_type_seven_and_empty() {
        let mut t = soup(&mut Rng(1), 5, 0);
        t[2].v[1][0] = f32::NAN;
        let b = build_bottom(Format::default(), &t);
        let leaf = HEADER + 2 * NODE;
        assert_eq!(rd_u32(&b.bytes, leaf + 60), 0);
        assert_eq!(rd_u32(&b.bytes, leaf + 52), u32::MAX);
        let none = HashMap::new();
        let ray = Ray {
            origin: [5.0, 5.0, 5.0],
            dir: [1.0, 0.0, 0.0],
            tmax: 100.0,
        };
        assert!(trace(&b.bytes, &none, &ray, 0xff, false).is_ok());
    }

    #[test]
    fn two_levels_with_transforms_match_brute_force_in_world_space() {
        let mut rng = Rng(4242);
        for format in FORMATS {
            let meshes: Vec<Vec<Triangle>> = (0..2).map(|g| soup(&mut rng, 150, g)).collect();
            let built: Vec<Built> = meshes.iter().map(|m| build_bottom(format, m)).collect();
            let bases = [0x10_0000u64, 0x20_0000];
            let bounds: Vec<Box3> = built
                .iter()
                .map(|b| std::array::from_fn(|k| rd_f32(&b.bytes, 16 + k * 4)))
                .collect();
            let mut insts = Vec::new();
            #[allow(clippy::approx_constant)]
            for k in 0..6usize {
                let a = (k as f32) * 0.5236;
                let s = 0.5 + 0.25 * k as f32;
                let m = if k == 5 {
                    [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0] // a translation: not the identity
                } else {
                    [
                        a.cos() * s,
                        0.0,
                        a.sin() * s,
                        rng.range(-5.0, 5.0),
                        0.0,
                        s,
                        0.0,
                        rng.range(-5.0, 5.0),
                        -a.sin() * s,
                        0.0,
                        a.cos() * s,
                        rng.range(-5.0, 5.0),
                    ]
                };
                let which = k % 2;
                insts.push(Instance {
                    object_to_world: m,
                    id: 100 + k as u32,
                    mask: if k == 4 { 0 } else { 0xff },
                    contribution: 10 * k as u32,
                    flags: 0,
                    blas_base: bases[which],
                    blas_root: rd_u32(&built[which].bytes, 48),
                    blas_bounds: bounds[which],
                });
            }
            let top = build_top(format, &insts);
            assert!(top.bytes.len() <= size_bound(format, insts.len(), INSTANCE));
            assert_eq!(rd_u32(&top.bytes, 0) >> 31, 0);
            let bottoms: HashMap<u64, &[u8]> = bases
                .iter()
                .zip(&built)
                .map(|(b, x)| (*b, &x.bytes[..]))
                .collect();
            let world: Vec<(u32, Vec<Triangle>)> = insts
                .iter()
                .filter(|i| i.mask != 0)
                .map(|i| {
                    let which = if i.blas_base == bases[0] { 0 } else { 1 };
                    let tris = meshes[which]
                        .iter()
                        .map(|t| Triangle {
                            v: t.v.map(|p| {
                                [0, 1, 2].map(|r| {
                                    i.object_to_world[r * 4] * p[0]
                                        + i.object_to_world[r * 4 + 1] * p[1]
                                        + i.object_to_world[r * 4 + 2] * p[2]
                                        + i.object_to_world[r * 4 + 3]
                                })
                            }),
                            ..*t
                        })
                        .collect();
                    (i.id, tris)
                })
                .collect();
            let (mut hits, mut bad) = (0, 0);
            for ray in rays(&mut rng, 3000) {
                let mut want: Option<Hit> = None;
                for (id, tris) in &world {
                    if let Some(h) = brute(tris, &ray)
                        && want.is_none_or(|w| h.t < w.t) {
                            want = Some(Hit { instance: *id, ..h });
                        }
                }
                let got = trace(&top.bytes, &bottoms, &ray, 0xff, false).unwrap();
                hits += usize::from(want.is_some());
                match (want, got) {
                    (None, None) => {}
                    (Some(w), Some(g))
                        if (w.t - g.t).abs() < 2e-3 * w.t.max(1.0) && w.instance == g.instance => {}
                    _ => {
                        if bad < 3 {
                            eprintln!("{format:?}: want {want:?} got {got:?}");
                        }
                        bad += 1
                    }
                }
                // The ray mask: a mask that matches nothing finds nothing.
                assert_eq!(trace(&top.bytes, &bottoms, &ray, 0, false).unwrap(), None);
            }
            assert!(hits > 60, "{hits}");
            assert!(bad <= 2, "{bad} of {hits}");
        }
    }

    #[test]
    fn the_instance_node_fields_follow_load_instances() {
        let m = [2.0, 0.0, 0.0, 5.0, 0.0, 3.0, 0.0, 6.0, 0.0, 0.0, 4.0, 7.0];
        let i = Instance {
            object_to_world: m,
            id: 0x123456,
            mask: 0xA5,
            contribution: 0x00ab_cdef,
            flags: 3,
            blas_base: 0x1_2345_6700,
            blas_root: 0x1234,
            blas_bounds: [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        };
        let top = build_top(Format::default(), &[i]);
        let at = ((rd_u32(&top.bytes, 48) & !7) as usize) * 8;
        assert_eq!(rd_u32(&top.bytes, 48) & 7, TYPE_INSTANCE);
        assert_eq!(rd_u32(&top.bytes, at + 48), 0x123456 | 0xA5 << 24);
        assert_eq!(rd_u32(&top.bytes, at + 52), 0x00ab_cdef | 3 << 24);
        assert_eq!(rd_u32(&top.bytes, at + 56), 0x1234);
        assert_eq!(
            rd_u32(&top.bytes, at + 60),
            (0x1_2345_6700u64 >> 8) as u32,
            "base >> 8, low 32 bits"
        );
        assert_eq!(
            rd_f32(&top.bytes, at + 64),
            -0.5 * 5.0,
            "-(inverse t) first"
        );
        assert_eq!(
            rd_f32(&top.bytes, at + 76),
            0.5,
            "inverse row-major after it"
        );
        assert_eq!(rd_u32(&top.bytes, at + 112), 0);
        assert_eq!(rd_u32(&top.bytes, at + 120), QUANT_NONE);
        // Mask 0: no bottom level.
        let top = build_top(Format::default(), &[Instance { mask: 0, ..i }]);
        let at = ((rd_u32(&top.bytes, 48) & !7) as usize) * 8;
        assert_eq!(rd_u32(&top.bytes, at + 48), 0x123456);
        assert_eq!(
            (rd_u32(&top.bytes, at + 56), rd_u32(&top.bytes, at + 60)),
            (0, 0)
        );
        // The identity sets bit 31 of +56.
        let id = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let top = build_top(
            Format::default(),
            &[Instance {
                object_to_world: id,
                ..i
            }],
        );
        let at = ((rd_u32(&top.bytes, 48) & !7) as usize) * 8;
        assert_eq!(rd_u32(&top.bytes, at + 56), 0x1234 | 1 << 31);
    }

    #[test]
    fn a_refit_follows_moved_triangles_and_keeps_every_id() {
        let mut rng = Rng(7);
        for format in FORMATS {
            for tris in [soup(&mut rng, 300, 3), grid(12, 3)] {
                let mut built = build_bottom(format, &tris);
                let moved: Vec<Triangle> = tris
                    .iter()
                    .map(|t| Triangle {
                        v: t.v.map(|p| [p[0] + 3.0, p[1] - 1.0, p[2] * 1.2]),
                        ..*t
                    })
                    .collect();
                let size = built.bytes.len();
                refit_bottom(&mut built, format, &moved);
                assert_eq!(
                    built.bytes.len(),
                    size,
                    "a refit writes nothing past the structure"
                );
                let none = HashMap::new();
                let mut hits = 0;
                for ray in rays(&mut rng, 2000) {
                    let want = brute(&moved, &ray);
                    let got = trace(&built.bytes, &none, &ray, 0xff, false).unwrap();
                    hits += usize::from(want.is_some());
                    match (want, got) {
                        (None, None) => {}
                        (Some(w), Some(g)) => {
                            assert!((w.t - g.t).abs() < 1e-3 && g.geometry == 3, "{format:?}")
                        }
                        (w, g) => panic!("{format:?}: {w:?} vs {g:?}"),
                    }
                }
                assert!(hits > 40, "{hits}");
            }
        }
    }

    #[test]
    fn a_broken_tree_is_an_error_not_a_read_past_the_end() {
        let mut rng = Rng(5);
        let tris = soup(&mut rng, 20, 0);
        let mut b = build_bottom(Format::default(), &tris);
        let ray = Ray {
            origin: [5.0, 5.0, 5.0],
            dir: [1.0, 0.0, 0.0],
            tmax: 100.0,
        };
        let none = HashMap::new();
        let mut outside = b.bytes.clone();
        outside[48..52].copy_from_slice(&(((1u64 << 24) as u32) | TYPE_BOX32).to_le_bytes());
        assert!(trace(&outside, &none, &ray, 0xff, false).is_err());
        // An empty structure and a root that is not positive give no hit.
        let mut empty = b.bytes.clone();
        empty[48..52].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(trace(&empty, &none, &ray, 0xff, false), Ok(None));
        let root = b.root();
        let at = ((root & !7) as usize) * 8;
        if root & 7 == TYPE_BOX32 {
            b.bytes[at..at + 4].copy_from_slice(&root.to_le_bytes());
            for a in 0..6 {
                put_f32(
                    &mut b.bytes,
                    at + 16 + a * 4,
                    if a < 3 { -1e6 } else { 1e6 },
                );
            }
            assert_eq!(
                trace(&b.bytes, &none, &ray, 0xff, false),
                Err("a loop in the tree")
            );
        }
    }
}
