//! Write marks: what the translated code of a store holds. The bitmaps they
//! set are checked on a GPU in `memory_tests`; a program run nowhere has
//! only the shape of its module to check.

use super::WriteMarks;
use super::lower::{self, Shape};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
/// Inline constant 0.
const ZERO: u16 = 128;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | (src0 as u32 & 0x1FF)
}

/// SMEM `s_load_dword*` (`op` 0, 1, 2: one, two, four dwords) at
/// `s[base:base+1] + offset`.
const fn s_load(op: u32, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | op << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// GLOBAL `op` with address `s[saddr:saddr+1] + vaddr + offset`.
const fn global(op: u32, vdst: u8, vaddr: u8, data: u8, saddr: u8, offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (offset & 0xFFF),
        vaddr as u32 | (data as u32) << 8 | (saddr as u32) << 16 | (vdst as u32) << 24,
    ]
}

/// MUBUF `op` of `vdata` at `byte_off` through `s[srsrc:srsrc+3]`.
const fn mubuf(op: u32, vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | op << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

fn lower(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    view_marks: bool,
) -> lower::Lowered {
    lower_marked(words, layout, used, view_marks, WriteMarks::All)
}

/// [`lower`] with write marks `write_marks`.
fn lower_marked(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    view_marks: bool,
    write_marks: WriteMarks,
) -> lower::Lowered {
    // User SGPRs: through the last parameter's, at least 5.
    let user = layout
        .iter()
        .map(|p| u32::from(p.user_data) + p.sgprs)
        .max()
        .unwrap_or(0)
        .max(5);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: user << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        halves_rendezvous: false,
        halves_first_meet: false,
        halves_reduce_meet: false,
        halves_wide_meet: false,
        halves_free_flow: false,
        halves_exchange: 0,
        depth_bounds: false,
        halves_paired: false,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        racy_minmax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        uav_size_level0: false,
        host_wave32: false,
        view_marks,
        write_marks,
        bounds_proof: Default::default(),
    })
    .expect("lower")
}

fn param(root: RootType, user_data: u8, sgprs: u32, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    }
}

/// A program that stores `stores` dwords through a pointer in the root
/// constants, each in its own dword: title memory.
fn title_stores(stores: u32) -> Shape {
    let mut w = vec![v_mov_b32(1, ZERO), v_mov_b32(4, 2)];
    for k in 0..stores {
        w.extend(global(28, 0, 1, 4, 0, 4 * k)); // global_store_dword v1, v4, s[0:1]
    }
    w.push(S_ENDPGM);
    let l = lower(&w, vec![param(RootType::Constants, 0, 4, 0)], vec![], false);
    assert!(l.memory_writes || stores == 0);
    l.shape
}

/// A program that stores `stores` dwords through the buffer view in a
/// table: a heap view with write marks.
fn view_stores(stores: u32) -> lower::Lowered {
    let mut w = vec![s_mov_b32(5, ZERO as u8)];
    w.extend(s_load(2, 8, 4, 0));
    w.push(S_WAITCNT_ALL);
    w.extend((0..4).map(|v| v_mov_b32(v, 0)));
    for k in 0..stores {
        w.extend(mubuf(0x1C, 0, 8, 4 * k as u16)); // buffer_store_dword v0, off, s[8:11]
    }
    w.push(S_ENDPGM);
    let uav = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let layout = vec![
        param(RootType::Constants, 0, 4, 0),
        param(RootType::Table, 4, 1, 1),
    ];
    let l = lower(&w, layout, vec![uav], true);
    assert!(l.view_marks || stores == 0);
    l
}

/// A store to title memory sets its page's bit where a load finds it clear,
/// so none of its atomics runs in every lane: they sit behind branches.
#[test]
fn title_stores_mark_with_an_atomic_only_behind_a_branch() {
    for stores in 1..3 {
        let shape = title_stores(stores);
        // The page of its first byte and the page of its last.
        assert_eq!(shape.atomics.len() as u32, 2 * stores, "{shape:?}");
        assert!(shape.atomics.iter().all(|&b| b != 0), "{shape:?}");
    }
}

/// A store through a buffer view reads the view's base bit and phase in one
/// load and, in the wave leader (or any lane targeting a different page or
/// straddling a 64 KiB boundary), reads the bitmap dword holding its pages'
/// bits in one more load. Each store adds four branches: active-lane guard,
/// wave-coalescing guard, bitmap clear/apart guard, and nested cross-dword
/// atomic guard.
#[test]
fn view_stores_read_their_marks_once() {
    let (one, two) = (view_stores(1), view_stores(2));
    assert!(one.wave_ops && two.wave_ops);
    let (one, two) = (one.shape, two.shape);
    assert_eq!(two.loads - one.loads, 2, "{one:?} {two:?}");
    assert_eq!(two.branches - one.branches, 4, "{one:?} {two:?}");
    assert_eq!(two.atomics.len() - one.atomics.len(), 2, "{one:?} {two:?}");
    assert!(two.atomics.iter().all(|&b| b != 0), "{two:?}");
    let per_lane = lower::per_lane_marks(|| view_stores(1));
    assert!(!per_lane.wave_ops);
}

/// Where [`store_through`]'s program stores.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Through {
    /// The buffer view at the start of a table: the host declares its range.
    Table,
    /// The buffer view in slot 0 of the resource heap itself: no list
    /// declares what is written through it.
    Heap,
    /// A root UAV: lists declare its writes for 1 MiB from the root address
    /// only, unless they are marked.
    Root,
}

/// A program that stores a dword through a buffer view `through`, and
/// with `read` first loads texel (0, 0) of the texture view in slot 1 of
/// the resource heap itself (a 32-byte descriptor at byte 32), the dword
/// it stores.
fn store_through(through: Through, read: bool, write_marks: WriteMarks) -> lower::Lowered {
    // image_load v[0:3], v[4:5], s[12:19] dmask:0xf dim:2D unorm
    const IMAGE_LOAD: [u32; 2] = [0xF000_1F08, 0x0003_0004];
    let mut w = vec![s_mov_b32(3, ZERO as u8), s_mov_b32(5, ZERO as u8)];
    match through {
        // s[8:11]: the view at byte 0 of the table or heap at s[4:5].
        Through::Table | Through::Heap => w.extend(s_load(2, 8, 4, 0)),
        Through::Root => w.extend([
            s_mov_b32(8, 6), // s[8:11]: the root UAV's buffer descriptor
            0x8809_FF07,
            0x0001_0000, // s_or_b32 s9, s7, stride 1
            0xBE8A_03C1, // s_mov_b32 s10, -1
            0xBE8B_03FF,
            0x1101_4FAC, // s_mov_b32 s11, (the console's buffer word 3)
        ]),
    }
    w.extend((0..6).map(|v| v_mov_b32(v, ZERO)));
    if read {
        w.extend(s_load(3, 12, 2, 32)); // s_load_dwordx8 s[12:19], s[2:3], 32
        w.push(S_WAITCNT_ALL);
        w.extend(IMAGE_LOAD);
    }
    w.push(S_WAITCNT_ALL);
    w.extend(mubuf(0x1C, 0, 8, 0)); // buffer_store_dword v0, off, s[8:11]
    w.push(S_ENDPGM);
    let mut layout = vec![param(RootType::Constants, 0, 2, 0)];
    let mut used = Vec::new();
    match through {
        Through::Table => {
            layout.push(param(RootType::Table, 4, 1, 1));
            used.push(UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            });
        }
        Through::Heap => layout.push(param(RootType::ResourceHeap, 4, 1, 1)),
        Through::Root => {
            layout.push(param(RootType::Descriptor, 6, 2, 2));
            used.push(UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 1,
                dwords: 4,
                user_data: 6,
                slot: 2,
            });
        }
    }
    // The heap the texture view comes from, at s[2:3].
    if read {
        layout.push(param(RootType::ResourceHeap, 2, 1, 3));
    }
    lower_marked(&w, layout, used, true, write_marks)
}

/// With [`WriteMarks::HeapOnly`] a store through a table's view marks
/// nothing (the host takes the table view's declared range as written):
/// no atomic, and a program that does nothing else binds no bitmap. Every
/// store marks with [`WriteMarks::All`], as before.
#[test]
fn heap_only_write_marks_leave_tables_views_unmarked() {
    let all = store_through(Through::Table, false, WriteMarks::All);
    assert!(all.view_marks, "all writes mark");
    assert_eq!(all.shape.atomics.len(), 2, "{:?}", all.shape);
    let heap_only = store_through(Through::Table, false, WriteMarks::HeapOnly);
    assert!(!heap_only.view_marks, "no bitmap for a table's view");
    assert!(heap_only.shape.atomics.is_empty(), "{:?}", heap_only.shape);
}

/// With [`WriteMarks::HeapOnly`] stores through a view from the heap
/// itself (which no list declares) and through a root UAV (declared for
/// 1 MiB only without marks) mark as with [`WriteMarks::All`].
#[test]
fn heap_only_write_marks_keep_the_heaps_and_root_views_marks() {
    for through in [Through::Heap, Through::Root] {
        let all = store_through(through, false, WriteMarks::All);
        let heap_only = store_through(through, false, WriteMarks::HeapOnly);
        assert!(all.view_marks && heap_only.view_marks, "{through:?}");
        assert_eq!(all.shape.atomics.len(), 2, "{through:?}: {:?}", all.shape);
        assert_eq!(heap_only.shape.atomics, all.shape.atomics, "{through:?}");
        assert_eq!(heap_only.shape.loads, all.shape.loads, "{through:?}");
    }
    let heap = store_through(Through::Heap, false, WriteMarks::HeapOnly);
    assert!(heap.heap_writes, "the heap's own view is written");
}

/// Read marks do not depend on the write marks: a program reading a
/// texture view from the heap itself marks the read (one atomic, behind a
/// branch) with [`WriteMarks::HeapOnly`] as with [`WriteMarks::All`], and
/// binds the bitmap for it though its store through a table's view marks
/// nothing (`TARPON_DIRECT_NO_WRITE_MARKS=1` dropped both, and textures
/// read only through the heap were never made: run mt503).
#[test]
fn heap_only_write_marks_keep_read_marks() {
    let all = store_through(Through::Table, true, WriteMarks::All);
    let heap_only = store_through(Through::Table, true, WriteMarks::HeapOnly);
    assert!(
        all.heap && heap_only.heap,
        "the texture view comes from the heap itself"
    );
    assert_eq!(
        all.shape.atomics.len(),
        3,
        "the read's mark and the store's two: {:?}",
        all.shape
    );
    assert!(heap_only.view_marks, "the bitmap for the read mark");
    assert_eq!(
        heap_only.shape.atomics.len(),
        1,
        "the read's mark only: {:?}",
        heap_only.shape
    );
    assert!(
        heap_only.shape.atomics.iter().all(|&b| b != 0),
        "{:?}",
        heap_only.shape
    );
}

/// With [`WriteMarks::None`] no store marks at all, through any view (D2
/// step 3: a program whose written views are all read in place — no atomic,
/// and no bitmap for a store's marks), and the read marks stay, as under
/// [`WriteMarks::HeapOnly`] (mt503).
#[test]
fn none_write_marks_leave_every_write_unmarked() {
    for through in [Through::Table, Through::Heap, Through::Root] {
        let none = store_through(through, false, WriteMarks::None);
        assert!(
            !none.view_marks,
            "{through:?}: no bitmap for a store's marks"
        );
        assert!(
            none.shape.atomics.is_empty(),
            "{through:?}: {:?}",
            none.shape
        );
    }
    let read = store_through(Through::Table, true, WriteMarks::None);
    assert!(read.view_marks, "{:?}: the read's mark", read.shape);
    assert_eq!(read.shape.atomics.len(), 1, "{:?}", read.shape);
    assert!(
        read.shape.atomics.iter().all(|&b| b != 0),
        "{:?}",
        read.shape
    );
}

/// `TARPON_SHADER_OPT=read_marks_stub` (a diagnostic) writes no read
/// mark: the atomic of the read goes, the store's two stay, and a program
/// that only reads binds no bitmap for it. `read_marks_lanes` keeps the
/// mark and leaves out the wave coalescing's operations.
#[test]
fn read_marks_can_be_stubbed_or_left_uncoalesced() {
    use super::shader_opt::{READ_MARKS_LANES, READ_MARKS_STUB, with_shader_opt};
    let plain = store_through(Through::Table, true, WriteMarks::HeapOnly);
    assert_eq!(plain.shape.atomics.len(), 1);
    let stub = with_shader_opt(READ_MARKS_STUB, || {
        store_through(Through::Table, true, WriteMarks::HeapOnly)
    });
    assert!(stub.shape.atomics.is_empty(), "{:?}", stub.shape);
    assert!(!stub.view_marks, "nothing marks, so no bitmap");
    let all = with_shader_opt(READ_MARKS_STUB, || {
        store_through(Through::Table, true, WriteMarks::All)
    });
    assert_eq!(all.shape.atomics.len(), 2, "the store's marks stay");
    let lanes = with_shader_opt(READ_MARKS_LANES, || {
        store_through(Through::Table, true, WriteMarks::HeapOnly)
    });
    assert_eq!(lanes.shape.atomics.len(), 1, "the mark stays");
    assert!(
        lanes.shape.instructions < plain.shape.instructions,
        "the coalescing's instructions are gone: {} vs {}",
        lanes.shape.instructions,
        plain.shape.instructions
    );
}
