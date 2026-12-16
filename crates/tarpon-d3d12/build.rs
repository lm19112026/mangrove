//! Writes our Metal kernels' source (presentation's, the one that applies an
//! `ExecuteIndirect` count on the GPU, and the rest `src/kernels.rs` lists)
//! to `OUT_DIR`, and compiles it where Apple's Metal compiler is (a Mac with
//! Xcode or the Metal toolchain; `tarpon_present_kernel`). Without it, the
//! source is compiled at run time by tarponmsc, which needs no Xcode
//! (#1016). The source lives here, as a string, so that the repository holds
//! only file types its asset policy allows.

use std::path::PathBuf;
use std::process::Command;

/// Copies a back buffer into a drawable of another pixel format. Metal
/// converts on the read and the write, so an RGBA8 buffer lands in a BGRA8
/// drawable with every channel where it belongs.
const KERNEL: &str = r#"#include <metal_stdlib>
using namespace metal;

kernel void present_convert(texture2d<float, access::read> src [[texture(0)]],
                            texture2d<float, access::write> dst [[texture(1)]],
                            uint2 at [[thread_position_in_grid]]) {
    if (at.x < dst.get_width() && at.y < dst.get_height()) {
        dst.write(src.read(at), at);
    }
}

// ExecuteIndirect's count on the GPU: the first `count` of `max` records of
// `words` words, `stride` words apart, copied together; the rest zero, so
// that they draw and dispatch nothing.
struct CountArgs {
    uint max;
    uint stride;
    uint words;
    uint unused;
};

kernel void indirect_count(device const uint *records [[buffer(0)]],
                           device const uint *count [[buffer(1)]],
                           device uint *out [[buffer(2)]],
                           constant CountArgs &a [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= a.max) {
        return;
    }
    bool live = i < min(count[0], a.max);
    for (uint w = 0; w < a.words; w++) {
        out[i * a.words + w] = live ? records[i * a.stride + w] : 0u;
    }
}

// The group counts of a mesh ExecuteIndirect, checked on the GPU
// (`TARPON_INDIRECT_MESH_GUARD=1`): records of three words (x, y, z groups)
// copied, except those D3D12 itself forbids (a count over 65535 in any
// dimension, or more than 2^22 groups in all), which become zeroes (the draw
// runs nothing). Each such record is counted in `dbg`, with its words: dbg[0]
// records over the limit, dbg[1..4] the last one's x, y, z, dbg[4] records
// checked, dbg[5] the number of the last one.
struct ClampArgs {
    uint max;
    uint stride;
    uint words;
    uint unused;
};

kernel void indirect_clamp(device const uint *records [[buffer(0)]],
                           device uint *out [[buffer(1)]],
                           constant ClampArgs &a [[buffer(2)]],
                           device atomic_uint *dbg [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= a.max) {
        return;
    }
    uint x = records[i * a.stride];
    uint y = records[i * a.stride + 1u];
    uint z = records[i * a.stride + 2u];
    ulong total = (ulong)x * (ulong)y * (ulong)z;
    bool bad = x > 65535u || y > 65535u || z > 65535u || total > 4194304ul;
    atomic_fetch_add_explicit(&dbg[4], 1u, memory_order_relaxed);
    if (bad) {
        atomic_fetch_add_explicit(&dbg[0], 1u, memory_order_relaxed);
        atomic_store_explicit(&dbg[1], x, memory_order_relaxed);
        atomic_store_explicit(&dbg[2], y, memory_order_relaxed);
        atomic_store_explicit(&dbg[3], z, memory_order_relaxed);
        atomic_store_explicit(&dbg[5], i, memory_order_relaxed);
    }
    for (uint w = 0; w < a.words; w++) {
        out[i * a.words + w] = bad ? 0u : records[i * a.stride + w];
    }
}

// The mesh groups of a geometry pipeline's indirect draws, as
// `draw::geometry_draw` works them out on the CPU: per record (its first
// word the vertex or index count, its second the instances), groups of
// `per_group` vertices after the `overlap` a strip's groups share, by
// instances, by one; nothing for records past the count. Eight words a
// record: the three groups, then (with `ends`, for draws that are not
// indexed) the record's four words with its vertex count made the end of
// its vertices, as the converter's geometry emulation reads it.
struct GroupsArgs {
    uint max;
    uint stride;
    uint overlap;
    uint per_group;
    uint counted;
    uint ends;
    uint unused1;
    uint unused2;
};

kernel void geometry_groups(device const uint *records [[buffer(0)]],
                            device const uint *count [[buffer(1)]],
                            device uint *out [[buffer(2)]],
                            constant GroupsArgs &a [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= a.max) {
        return;
    }
    bool live = a.counted == 0u || i < min(count[0], a.max);
    uint n = records[i * a.stride];
    uint instances = records[i * a.stride + 1u];
    bool runs = live && instances != 0u && n > a.overlap;
    out[i * 8u] = runs ? (n - a.overlap + a.per_group - 1u) / a.per_group : 0u;
    out[i * 8u + 1u] = runs ? instances : 0u;
    out[i * 8u + 2u] = 1u;
    out[i * 8u + 3u] = 0u;
    if (a.ends != 0u) {
        uint first = records[i * a.stride + 2u];
        out[i * 8u + 4u] = n + first;
        out[i * 8u + 5u] = instances;
        out[i * 8u + 6u] = first;
        out[i * 8u + 7u] = records[i * a.stride + 3u];
    }
}

// A title's descriptor records, translated into a shader-visible heap's
// entries on the GPU (`TarponTranslateHeap`, `heaps.rs`). A record is a
// tag and two words, `index` and `generation`, in a slot `stride` words
// long; the top two bits of `generation` say what the 62 bits are: 0, row
// `index` of the view table at that generation; 1, a constant buffer view
// named whole (its address in 47 bits, a size code in 15). Rows hold the
// entry the view writes; ranges map title addresses to the GPU addresses
// of the buffers over them. A slot this cannot make (another kind, a row
// still pending, an address in no range) is left as it is and named in
// `misses`, for the CPU to make; a stale record of ours makes the null
// entry; zeros and other bytes make it too, or, with `foreign`, leave the
// slot as it is, as Tarpon's sync does with `TARPON_STALE_LEFT=1`.
struct HeapRow {
    ulong gpu_va;
    ulong view_id;
    ulong metadata;
    uint generation;
    uint flags;
};

struct HeapRange {
    ulong start;
    ulong end;
    ulong gpu;
    ulong unused;
};

struct TranslateArgs {
    uint first;
    uint count;
    uint stride;
    uint tag;
    uint rows;
    uint ranges;
    uint foreign;
    uint miss_capacity;
    uint runs;
    // Bit 0: records of kind 0 and 2 are left, unnamed (the CPU makes
    // them); bit 1: a constant in no range is made null (and named), so no
    // slot keeps naming a buffer whose range went.
    uint mode;
    uint unused1;
    uint unused2;
};

// With runs, thread (x, y) is slot x of run y (its first slot counted from
// `first`): a sync's dirty pages of a heap in one dispatch.
struct HeapRun {
    uint first;
    uint count;
};

kernel void heap_translate(device const uint *records [[buffer(0)]],
                           device const HeapRow *rows [[buffer(1)]],
                           device const HeapRange *ranges [[buffer(2)]],
                           device ulong *heap [[buffer(3)]],
                           constant TranslateArgs &a [[buffer(4)]],
                           device atomic_uint *misses [[buffer(5)]],
                           device const HeapRun *runs [[buffer(6)]],
                           uint2 at [[thread_position_in_grid]]) {
    uint i = at.x;
    if (a.runs != 0u) {
        if (at.y >= a.runs) {
            return;
        }
        HeapRun run = runs[at.y];
        if (i >= run.count) {
            return;
        }
        i += run.first;
    } else if (at.y != 0u) {
        return;
    }
    if (i >= a.count) {
        return;
    }
    device const uint *r = records + ulong(i) * ulong(a.stride);
    uint tag = r[0];
    uint index = r[1];
    uint generation = r[2];
    ulong3 e = ulong3(0ul);
    bool leave = false;
    if (tag == a.tag && generation != 0u) {
        uint kind = generation >> 30;
        if (kind != 1u && (a.mode & 1u) != 0u) {
            return;
        }
        if (kind == 0u) {
            if (index < a.rows) {
                HeapRow row = rows[index];
                if (row.generation == generation) {
                    if ((row.flags & 1u) != 0u) {
                        leave = true;
                    } else {
                        e = ulong3(row.gpu_va, row.view_id, row.metadata);
                    }
                }
            }
        } else if (kind == 1u) {
            ulong payload = (ulong(generation & 0x3fffffffu) << 32) | ulong(index);
            ulong address = payload & ((1ul << 47) - 1ul);
            uint code = uint(payload >> 47);
            ulong size = (code >> 14) == 0u ? ulong(code) : ulong(code & 0x3fffu) << 8;
            uint lo = 0u;
            uint hi = a.ranges;
            while (lo < hi) {
                uint mid = (lo + hi) / 2u;
                if (ranges[mid].start <= address) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            leave = true;
            if (lo > 0u && size >= 4ul) {
                HeapRange g = ranges[lo - 1u];
                if (address >= g.start && address + size <= g.end) {
                    e = ulong3(g.gpu + (address - g.start), 0ul, size & 0xfffffffcul);
                    leave = false;
                }
            }
            if (leave && (a.mode & 2u) != 0u) {
                if (a.miss_capacity != 0u) {
                    uint at = atomic_fetch_add_explicit(&misses[0], 1u, memory_order_relaxed);
                    if (at < a.miss_capacity) {
                        atomic_store_explicit(&misses[1u + at], a.first + i, memory_order_relaxed);
                    }
                }
                leave = false;
            }
        } else {
            leave = true;
        }
    } else if (a.foreign != 0u && tag != a.tag) {
        return;
    }
    if (leave) {
        if (a.miss_capacity != 0u) {
            uint at = atomic_fetch_add_explicit(&misses[0], 1u, memory_order_relaxed);
            if (at < a.miss_capacity) {
                atomic_store_explicit(&misses[1u + at], a.first + i, memory_order_relaxed);
            }
        }
        return;
    }
    device ulong *out = heap + ulong(i) * 3ul;
    out[0] = e.x;
    out[1] = e.y;
    out[2] = e.z;
}

// Entries the CPU wrote into a shader-visible heap since the last
// submission, applied at the head of the next one (`patches.rs`,
// `TARPON_HEAP_PATCHES=1`): work submitted before never sees a slot
// change under it. One thread a patch; a submission's patches name
// distinct slots, all inside the heap.
// A patch with `from` other than ~0 copies slot `from`'s entry instead
// (a copy out of a slot a translation may have written; such patches go
// in a dispatch of their own, after the others).
struct HeapPatch {
    uint slot;
    uint from;
    ulong gpu_va;
    ulong view_id;
    ulong metadata;
};

kernel void heap_patch(device const HeapPatch *patches [[buffer(0)]],
                       device ulong *heap [[buffer(1)]],
                       constant uint &count [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= count) {
        return;
    }
    HeapPatch p = patches[i];
    ulong3 e = ulong3(p.gpu_va, p.view_id, p.metadata);
    if (p.from != 0xffffffffu) {
        device const ulong *src = heap + ulong(p.from) * 3ul;
        e = ulong3(src[0], src[1], src[2]);
    }
    device ulong *out = heap + ulong(p.slot) * 3ul;
    out[0] = e.x;
    out[1] = e.y;
    out[2] = e.z;
}

// Views made on the GPU from a view table (`TarponTranslateViewsAhead`,
// `gpu_views.rs`, Tarpon's `TARPON_GPU_VIEWS=1`). A row is made once a
// view by the CPU: the entry the view writes, the generation it is current
// at (table entries), flags (bit 0 live, bit 1 dead: the view's resource
// went, slots naming it read null), and the words translated shaders read
// per slot beside the entry: the view-stride table's dword, the view-mark
// table's two, the view addresses' four. A record of kind 0 names row
// `index`; one of kind 2 (a view of placed memory, named whole) is found
// through a hash of its 62 bits (`placed`). Records of other kinds are
// left as they are; so are records without a live or dead row (named as
// misses) and, with `foreign`, zeros and other bytes. A slot left whose
// entry is one of `dying` (rows that died since the last translation, a
// sorted list) is made null: no slot keeps naming a resource let go of.
struct ViewRow {
    ulong gpu_va;
    ulong view_id;
    ulong metadata;
    uint generation;
    uint flags;
    uint stride;
    uint mark0;
    uint mark1;
    uint version;
    uint address[4];
};

struct PlacedKey {
    ulong payload;
    uint row;
    uint unused;
};

struct ViewArgs {
    uint count;
    uint stride;
    uint tag;
    uint rows;
    uint row_total;
    uint placed_mask;
    uint foreign;
    uint runs;
    uint side_slots;
    uint address_slots;
    uint dying;
    uint miss_capacity;
    uint has_placed;
    uint has_strides;
    uint has_marks;
    uint has_addresses;
};

static uint placed_hash(ulong payload) {
    return uint((payload * 0x9E3779B97F4A7C15ul) >> 32);
}

// Whether `e` is one of the `n` sorted triples at `dying`.
static bool is_dying(device const ulong *dying, uint n, ulong3 e) {
    uint lo = 0u;
    uint hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) / 2u;
        device const ulong *d = dying + ulong(mid) * 3ul;
        bool less = d[0] < e.x || (d[0] == e.x && (d[1] < e.y || (d[1] == e.y && d[2] < e.z)));
        if (less) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo >= n) {
        return false;
    }
    device const ulong *d = dying + ulong(lo) * 3ul;
    return d[0] == e.x && d[1] == e.y && d[2] == e.z;
}

kernel void view_translate(device const uint *records [[buffer(0)]],
                           device const ViewRow *rows [[buffer(1)]],
                           device const PlacedKey *placed [[buffer(2)]],
                           device ulong *heap [[buffer(3)]],
                           constant ViewArgs &a [[buffer(4)]],
                           device atomic_uint *misses [[buffer(5)]],
                           device const HeapRun *runs [[buffer(6)]],
                           device uint *strides [[buffer(7)]],
                           device uint *marks [[buffer(8)]],
                           device uint *addresses [[buffer(9)]],
                           device const ulong *dying [[buffer(10)]],
                           uint2 at [[thread_position_in_grid]]) {
    uint i = at.x;
    if (a.runs != 0u) {
        if (at.y >= a.runs) {
            return;
        }
        HeapRun run = runs[at.y];
        if (i >= run.count) {
            return;
        }
        i += run.first;
    } else if (at.y != 0u) {
        return;
    }
    if (i >= a.count) {
        return;
    }
    device const uint *r = records + ulong(i) * ulong(a.stride);
    uint tag = r[0];
    uint index = r[1];
    uint generation = r[2];
    bool ours = tag == a.tag && generation != 0u;
    uint kind = generation >> 30;
    // What to do: 0 leave (check `dying`), 1 the row's entry, 2 null.
    uint what = 0u;
    uint row = 0xffffffffu;
    bool miss = false;
    if (ours && kind == 0u) {
        if (index < a.rows) {
            row = index;
        }
        miss = true;
    } else if (ours && kind == 2u) {
        if (a.has_placed != 0u) {
            ulong payload = (ulong(generation & 0x3fffffffu) << 32) | ulong(index);
            uint h = placed_hash(payload) & a.placed_mask;
            for (uint probe = 0u; probe <= a.placed_mask && probe < 64u; probe++) {
                PlacedKey k = placed[h];
                if (k.payload == payload) {
                    row = k.row;
                    break;
                }
                if (k.payload == 0ul) {
                    break;
                }
                h = (h + 1u) & a.placed_mask;
            }
        }
        miss = true;
    } else if (ours) {
        // Constants named whole and kinds to come: not this kernel's to
        // make — named as misses, so the CPU path that gathers them still
        // sees them (the miss list is optional).
        miss = true;
    } else if (a.foreign == 0u) {
        what = 2u;
    }
    ViewRow v;
    if (row < a.row_total) {
        v = rows[row];
        bool current = kind == 2u || v.generation == generation;
        if (current && (v.flags & 1u) != 0u) {
            what = 1u;
            miss = false;
        } else if (current && (v.flags & 2u) != 0u) {
            what = 2u;
            miss = false;
        }
    }
    if (miss && a.miss_capacity != 0u) {
        uint m = atomic_fetch_add_explicit(&misses[0], 1u, memory_order_relaxed);
        if (m < a.miss_capacity) {
            atomic_store_explicit(&misses[1u + m], i, memory_order_relaxed);
        }
    }
    device ulong *out = heap + ulong(i) * 3ul;
    if (what == 0u) {
        if (a.dying == 0u || !is_dying(dying, a.dying, ulong3(out[0], out[1], out[2]))) {
            return;
        }
        what = 2u;
    }
    bool live = what == 1u;
    out[0] = live ? v.gpu_va : 0ul;
    out[1] = live ? v.view_id : 0ul;
    out[2] = live ? v.metadata : 0ul;
    if (i < a.side_slots) {
        if (a.has_strides != 0u) {
            strides[i] = live ? v.stride : 0u;
        }
        if (a.has_marks != 0u) {
            marks[2u * i] = live ? v.mark0 : 0xffffffffu;
            marks[2u * i + 1u] = live ? v.mark1 : 0u;
        }
    }
    if (a.has_addresses != 0u && i < a.address_slots) {
        device uint *w = addresses + 4ul * ulong(i);
        for (uint k = 0u; k < 4u; k++) {
            w[k] = live ? v.address[k] : 0u;
        }
    }
}

// One dispatch translating every heap at a submission's head
// (`TarponTranslateHeapsAhead`, Tarpon's `TARPON_GPU_VIEWS_HEAD=1`):
// every run names the heap it translates (a row of `heaps`), and the kernel
// reaches that heap's records, its own buffer, its side tables and its miss
// list by the GPU addresses in its row — device pointers in Apple Silicon's
// one address space. The rows, the placed hash, the dying list and the
// ranges of every live copy of title memory are one shared set, bound as
// buffers; a constant record resolves through the ranges to the copy's GPU
// address (in place or host copy), as `heap_translate` does; a heap's
// `flags` say which of its side tables it has (bit 0 strides, bit 1 marks,
// bit 2 addresses).
struct HeapTrans {
    ulong records;
    ulong heap;
    ulong strides;
    ulong marks;
    ulong addresses;
    ulong miss;
    uint count;
    uint stride;
    uint tag;
    uint side_slots;
    uint address_slots;
    uint miss_capacity;
    uint flags;
    uint unused;
};

struct HeapRunAll {
    uint first;
    uint count;
    uint heap;
    uint unused;
};

struct ViewArgsAll {
    uint runs;
    uint row_total;
    uint rows;
    uint placed_mask;
    uint dying;
    uint foreign;
    uint has_placed;
    uint range_count;
};

kernel void view_translate_all(device const HeapTrans *heaps [[buffer(0)]],
                               device const HeapRunAll *runs [[buffer(1)]],
                               constant ViewArgsAll &a [[buffer(2)]],
                               device const ViewRow *rows [[buffer(3)]],
                               device const PlacedKey *placed [[buffer(4)]],
                               device const ulong *dying [[buffer(5)]],
                               device const HeapRange *ranges [[buffer(6)]],
                               uint2 at [[thread_position_in_grid]]) {
    if (at.y >= a.runs) {
        return;
    }
    HeapRunAll run = runs[at.y];
    if (at.x >= run.count) {
        return;
    }
    HeapTrans h = heaps[run.heap];
    uint i = run.first + at.x;
    if (i >= h.count) {
        return;
    }
    device const uint *records = (device const uint *)h.records;
    device const uint *r = records + ulong(i) * ulong(h.stride);
    uint tag = r[0];
    uint index = r[1];
    uint generation = r[2];
    bool ours = tag == h.tag && generation != 0u;
    uint kind = generation >> 30;
    // What to do: 0 leave (check `dying`), 1 the row's entry, 2 null.
    uint what = 0u;
    uint row = 0xffffffffu;
    bool miss = false;
    if (ours && kind == 0u) {
        if (index < a.rows) {
            row = index;
        }
        miss = true;
    } else if (ours && kind == 2u) {
        if (a.has_placed != 0u) {
            ulong payload = (ulong(generation & 0x3fffffffu) << 32) | ulong(index);
            uint hslot = placed_hash(payload) & a.placed_mask;
            for (uint probe = 0u; probe <= a.placed_mask && probe < 64u; probe++) {
                PlacedKey k = placed[hslot];
                if (k.payload == payload) {
                    row = k.row;
                    break;
                }
                if (k.payload == 0ul) {
                    break;
                }
                hslot = (hslot + 1u) & a.placed_mask;
            }
        }
        miss = true;
    } else if (ours) {
        // Constants named whole: resolved through the ranges table (every
        // live copy of title memory, in place and host copies). The entry
        // is the copy's GPU address at the constant's offset, and the side
        // tables get what the CPU's constants path writes (stride 4, no
        // mark, no address) — the same words `translate_gpu_constants`
        // writes beside `TarponTranslateHeap`. A constant in no range is
        // named as a miss and the next sync's CPU path makes it (one
        // submission late); so is any other kind.
        ulong payload = (ulong(generation & 0x3fffffffu) << 32) | ulong(index);
        ulong address = payload & ((1ul << 47) - 1ul);
        uint code = uint(payload >> 47);
        ulong size = (code >> 14) == 0u ? ulong(code) : ulong(code & 0x3fffu) << 8;
        uint lo = 0u;
        uint hi = a.range_count;
        while (lo < hi) {
            uint mid = (lo + hi) / 2u;
            if (ranges[mid].start <= address) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        // The placement's write stays inside the hit: `g` is the range the
        // entry names, and the write below is the only place that sees it.
        if (lo > 0u && size >= 4ul) {
            HeapRange g = ranges[lo - 1u];
            if (address >= g.start && address + size <= g.end) {
                device ulong *out = (device ulong *)h.heap + ulong(i) * 3ul;
                out[0] = g.gpu + (address - g.start);
                out[1] = 0ul;
                out[2] = size & 0xfffffffcul;
                if (i < h.side_slots && (h.flags & 3u) != 0u) {
                    if ((h.flags & 1u) != 0u) {
                        device uint *strides = (device uint *)h.strides;
                        strides[i] = 4u;
                    }
                    if ((h.flags & 2u) != 0u) {
                        device uint *marks = (device uint *)h.marks;
                        marks[2u * i] = 0xffffffffu;
                        marks[2u * i + 1u] = 0u;
                    }
                }
                if ((h.flags & 4u) != 0u && i < h.address_slots) {
                    device uint *addresses = (device uint *)h.addresses;
                    device uint *w = addresses + 4ul * ulong(i);
                    w[0] = 0u;
                    w[1] = 0u;
                    w[2] = 0u;
                    w[3] = 0u;
                }
                return;
            }
        }
        miss = true;
    } else if (a.foreign == 0u) {
        what = 2u;
    }
    ViewRow v;
    if (row < a.row_total) {
        v = rows[row];
        bool current = kind == 2u || v.generation == generation;
        if (current && (v.flags & 1u) != 0u) {
            what = 1u;
            miss = false;
        } else if (current && (v.flags & 2u) != 0u) {
            what = 2u;
            miss = false;
        }
    }
    if (miss && h.miss_capacity != 0u) {
        device atomic_uint *counter = (device atomic_uint *)h.miss;
        uint m = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
        if (m < h.miss_capacity) {
            device atomic_uint *listed =
                (device atomic_uint *)(h.miss + 4ul + 4ul * ulong(m));
            atomic_store_explicit(listed, i, memory_order_relaxed);
        }
    }
    device ulong *out = (device ulong *)h.heap + ulong(i) * 3ul;
    if (what == 0u) {
        if (a.dying == 0u || !is_dying(dying, a.dying, ulong3(out[0], out[1], out[2]))) {
            return;
        }
        what = 2u;
    }
    bool live = what == 1u;
    out[0] = live ? v.gpu_va : 0ul;
    out[1] = live ? v.view_id : 0ul;
    out[2] = live ? v.metadata : 0ul;
    if (i < h.side_slots && (h.flags & 3u) != 0u) {
        if ((h.flags & 1u) != 0u) {
            device uint *strides = (device uint *)h.strides;
            strides[i] = live ? v.stride : 0u;
        }
        if ((h.flags & 2u) != 0u) {
            device uint *marks = (device uint *)h.marks;
            marks[2u * i] = live ? v.mark0 : 0xffffffffu;
            marks[2u * i + 1u] = live ? v.mark1 : 0u;
        }
    }
    if ((h.flags & 4u) != 0u && i < h.address_slots) {
        device uint *addresses = (device uint *)h.addresses;
        device uint *w = addresses + 4ul * ulong(i);
        for (uint k = 0u; k < 4u; k++) {
            w[k] = live ? v.address[k] : 0u;
        }
    }
}

// Writes into buffers of Tarpon's that kernels of ours read (the view
// table's rows and its hash, `gpu_views.rs`), in queue order at a
// submission's head: 16 bytes an item, at distinct offsets.
struct WriteItem {
    ulong offset;
    uint unused0;
    uint unused1;
    uint words[4];
};

kernel void buffer_write(device const WriteItem *items [[buffer(0)]],
                         device uint *dst [[buffer(1)]],
                         constant uint &count [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= count) {
        return;
    }
    WriteItem w = items[i];
    device uint *out = dst + (w.offset >> 2);
    out[0] = w.words[0];
    out[1] = w.words[1];
    out[2] = w.words[2];
    out[3] = w.words[3];
}
"#;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(tarpon_present_kernel)");
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let (source, air, lib) = (
        out.join("present.metal"),
        out.join("present.air"),
        out.join("present.metallib"),
    );
    std::fs::write(&source, KERNEL).expect("OUT_DIR is writable");
    let ran = |args: &[&std::ffi::OsStr]| {
        Command::new("xcrun")
            .args(args)
            .status()
            .is_ok_and(|s| s.success())
    };
    let built = ran(&[
        "-sdk".as_ref(),
        "macosx".as_ref(),
        "metal".as_ref(),
        "-c".as_ref(),
        source.as_os_str(),
        "-o".as_ref(),
        air.as_os_str(),
    ]) && ran(&[
        "-sdk".as_ref(),
        "macosx".as_ref(),
        "metallib".as_ref(),
        air.as_os_str(),
        "-o".as_ref(),
        lib.as_os_str(),
    ]);
    if built {
        println!("cargo::rustc-cfg=tarpon_present_kernel");
    } else {
        println!(
            "cargo::warning=no Metal compiler (xcrun metal): tarpon-d3d12's kernels are compiled from their source at run time"
        );
    }
}
