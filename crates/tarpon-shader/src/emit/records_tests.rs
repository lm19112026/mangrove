//! Records mode (`TARPON_RECORDS=1`, `lower::records`, after lobomfz's xmem fork
//! 37bb30f96): one synthetic GFX10 program reads views of every kind through
//! a descriptor table, once with the table's slots holding host views (the
//! slot path) and once with them holding the title's view records, read in
//! place through the records view, the rows and places tables and title
//! memory (`emit::records_abi`). Both give the same texels and bytes:
//! - a texture (a table entry's record, its key in both of its places, as
//!   while the host moves it) and a typed buffer (a placed view's record),
//!   through their canonical slots;
//! - a structured buffer read by element (an entry's row) and a raw buffer
//!   (a placed view: the record's address plus its shape's row), through
//!   title memory;
//! - a constant buffer named whole by its record, read past its end: the
//!   dwords before the end read, those after it read 0 (fork 245c4a7ba);
//! - a stale entry (its row is at a newer generation), foreign bytes and a
//!   texture record whose key has no place read as null views.
//!
//! The output is a raw UAV in the same table (title memory in records mode).
//!
//! Records v2 (`TARPON_RECORDS=2`): the same program reads each of the
//! table's views at the heap index its user data passes for it, with the
//! views anywhere in the heap, and gives what the slot path gives, dword for
//! dword; a place holding no view (index 0) reads the null slots.

use super::lower::records::{with_records, with_records_v2};
use super::{HostShader, RootType, USER_RECORD_VIEW, USER_RECORDS, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
/// Inline constant 0.
const ZERO: u8 = 128;
/// Dwords the program writes.
#[cfg_attr(not(windows), allow(dead_code))]
const OUT: usize = 20;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `op` (0-4: `s_load_dword` to x16; 8-12: `s_buffer_load_dword` to
/// x16) of `s[sdata..]` from `s[sbase..]` + `offset`.
const fn smem(op: u32, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | op << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// VOP1 `v_mov_b32 vdst, s[src]`.
const fn v_mov_b32(vdst: u8, src: u8) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | src as u32
}

/// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:offset`
/// (3: `buffer_load_format_xyzw`, 12: `buffer_load_dword`, 28:
/// `buffer_store_dword`).
const fn mubuf(op: u32, vdata: u8, vaddr: u8, srsrc: u8, offset: u32, idxen: bool) -> [u32; 2] {
    [
        0x38 << 26 | op << 18 | (idxen as u32) << 13 | (offset & 0xFFF),
        0x80 << 24 | (srsrc as u32 >> 2) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// MIMG `image_load vdata, vaddr, s[srsrc:srsrc+7] dmask:0xf dim:2D`.
const fn image_load(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x3C << 26 | 1 << 12 | 0xF << 8 | 1 << 3,
        (srsrc as u32 >> 2) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// The table's slots, in order, and how the program reads them.
const SLOTS: [(ResourceType, u8, u32); 9] = [
    (ResourceType::Uav, 4, 0), // 0: the output
    (ResourceType::Srv, 8, 0), // 1: a texture
    (ResourceType::Srv, 4, 0), // 2: a typed buffer
    (ResourceType::Srv, 4, 8), // 3: a structured buffer of 8-byte elements
    (ResourceType::Srv, 4, 0), // 4: a raw buffer
    (ResourceType::Cbv, 4, 0), // 5: a constant buffer
    (ResourceType::Srv, 4, 0), // 6: a stale raw buffer
    (ResourceType::Srv, 4, 0), // 7: foreign bytes
    (ResourceType::Srv, 8, 0), // 8: a texture without a place
];

/// Root constants s0-s3 (texel x, y, element), the table at s4.
fn program() -> NativeProgram {
    let mut w = vec![s_mov_b32(5, ZERO)];
    for (k, (_, dwords, _)) in SLOTS.iter().enumerate() {
        let sdata = [8, 12, 20, 24, 28, 32, 36, 40, 44][k];
        w.extend(smem(
            if *dwords == 8 { 3 } else { 2 },
            sdata,
            4,
            32 * k as u32,
        ));
    }
    w.push(S_WAITCNT_ALL);
    w.extend([v_mov_b32(0, 0), v_mov_b32(1, 1), v_mov_b32(6, 2)]);
    w.extend(image_load(2, 0, 12)); // v[2:5]: the texel
    w.extend(mubuf(3, 7, 6, 20, 0, true)); // v[7:10]: typed element s2
    w.extend(mubuf(12, 11, 6, 24, 4, true)); // v11: element s2, byte 4
    w.extend(mubuf(12, 12, 0, 28, 8, false)); // v12: byte 8
    w.extend(smem(10, 52, 32, 0x10)); // s[52:55]: constants 0x10-0x1f
    w.extend(mubuf(12, 13, 0, 36, 0, false)); // v13: stale
    w.extend(mubuf(12, 14, 0, 40, 0, false)); // v14: foreign
    w.extend(image_load(15, 0, 44)); // v[15:18]: the texel without a place
    w.push(S_WAITCNT_ALL);
    for k in 0..4u8 {
        w.push(v_mov_b32(19 + k, 52 + k));
    }
    let order = [
        2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 19, 20, 21, 22, 13, 14, 15, 16, 17, 18,
    ];
    for (k, v) in order.into_iter().enumerate() {
        w.extend(mubuf(28, v, 0, 8, 4 * k as u32, false));
    }
    w.push(S_ENDPGM);
    let param = |root, user_data, sgprs, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 24,
        layout: vec![
            param(RootType::Constants, 0, 4, 0),
            param(RootType::Table, 4, 1, 1),
        ],
        used: SLOTS
            .iter()
            .enumerate()
            .map(|(k, &(kind, dwords, stride))| UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords: 8 * k as u32,
                lower_bound: 0,
                stride,
                dwords,
                user_data: 4,
                slot: 1,
            })
            .collect(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// SMEM `s_load_dwordx4 s[sdata:sdata+3], s[sbase:sbase+1], s[soffset]`.
#[cfg_attr(not(windows), allow(dead_code))]
const fn s_load_x4_at(sdata: u8, sbase: u8, soffset: u8) -> [u32; 2] {
    [
        0x3D << 26 | 2 << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        (soffset as u32) << 25,
    ]
}

/// Typed buffers the program picks from the resource heap itself (root type
/// 5) at the byte offsets in s0 and s1, read at element s2; the output is a
/// raw UAV in the table at s6.
/// An image descriptor at table slot 1 that the program reads only for its
/// dwords 1-3 (a texture's size fields), written to the raw UAV at slot 0.
#[cfg_attr(not(windows), allow(dead_code))]
fn sizes_program() -> NativeProgram {
    let mut w = vec![s_mov_b32(5, ZERO)];
    w.extend(smem(2, 8, 4, 0));
    w.extend(smem(3, 12, 4, 0x20));
    w.push(S_WAITCNT_ALL);
    for k in 0..3u8 {
        w.push(v_mov_b32(1 + k, 13 + k));
        w.extend(mubuf(28, 1 + k, 0, 8, 4 * u32::from(k), false));
    }
    w.push(S_ENDPGM);
    let mut native = program();
    native.vgprs = 6;
    native.used.truncate(1);
    native.code = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    native
}

#[cfg_attr(not(windows), allow(dead_code))]
fn heap_program() -> NativeProgram {
    let mut w = vec![s_mov_b32(5, ZERO), s_mov_b32(7, ZERO)];
    w.extend(smem(2, 8, 6, 0));
    w.extend(s_load_x4_at(12, 4, 0));
    w.extend(s_load_x4_at(16, 4, 1));
    w.push(S_WAITCNT_ALL);
    w.push(v_mov_b32(0, 2));
    w.extend(mubuf(3, 1, 0, 12, 0, true)); // v[1:4]: the first pick's element
    w.extend(mubuf(3, 5, 0, 16, 0, true)); // v[5:8]: the second's
    w.push(S_WAITCNT_ALL);
    for k in 0..8u8 {
        w.extend(mubuf(28, 1 + k, 0, 8, 4 * u32::from(k), false));
    }
    w.push(S_ENDPGM);
    let param = |root, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Constants { 4 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 10,
        layout: vec![
            param(RootType::Constants, 0, 0),
            param(RootType::ResourceHeap, 4, 1),
            param(RootType::Table, 6, 2),
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 6,
            slot: 2,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 7 << 1,
            threads: [1, 1, 1],
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Unordered views through a table: a texture the program stores a texel
/// to (slot 0) and a typed buffer it stores an element to (slot 1), the
/// values root constants s0-s3; the table at s4.
#[cfg_attr(not(windows), allow(dead_code))]
fn stores_program() -> NativeProgram {
    // MIMG `image_store v[0:3], v[4:5], s[8:15] dmask:0xf dim:2D unorm`.
    let image_store = [
        0x3C << 26 | 8 << 18 | 1 << 12 | 0xF << 8 | 1 << 3,
        (8u32 >> 2) << 16 | 4,
    ];
    let mut w = vec![s_mov_b32(5, ZERO)];
    w.extend(smem(3, 8, 4, 0));
    w.extend(smem(2, 16, 4, 32));
    w.push(S_WAITCNT_ALL);
    for k in 0..4u8 {
        w.push(v_mov_b32(k, k));
    }
    // v4, v5: texel (1, 1); v6: element 1 (the inline constant 1).
    w.extend([v_mov_b32(4, 129), v_mov_b32(5, 129), v_mov_b32(6, 129)]);
    w.extend(image_store);
    w.extend(mubuf(7, 0, 6, 16, 0, true)); // buffer_store_format_xyzw v[0:3], element v6
    w.push(S_ENDPGM);
    let mut native = program();
    native.vgprs = 8;
    native.used = [(8u8, 0u32), (4, 8)]
        .into_iter()
        .map(|(dwords, at)| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 4,
            slot: 1,
        })
        .collect();
    native.code = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    native
}

/// Views a program of [`many_program`] reads through one table.
#[cfg_attr(not(windows), allow(dead_code))]
const MANY: usize = 70;

/// A table of a raw output (slot 0) and [`MANY`] raw buffers (slots 1 on):
/// the program writes each buffer's first dword to the output, in order.
/// More views at fixed places than a D3D12 root signature has dwords.
#[cfg_attr(not(windows), allow(dead_code))]
fn many_program() -> NativeProgram {
    let mut w = vec![s_mov_b32(5, ZERO), v_mov_b32(0, ZERO)];
    w.extend(smem(2, 8, 4, 0));
    for k in 1..=MANY as u32 {
        w.extend(smem(2, 24, 4, 32 * k));
        w.push(S_WAITCNT_ALL);
        w.extend(mubuf(12, 12, 0, 24, 0, false));
        w.extend(mubuf(28, 12, 0, 8, 4 * (k - 1), false));
    }
    w.push(S_ENDPGM);
    let mut native = program();
    native.vgprs = 16;
    native.used = (0..=MANY as u32)
        .map(|k| UsedResource {
            kind: if k == 0 {
                ResourceType::Uav
            } else {
                ResourceType::Srv
            },
            root: RootType::Table,
            table_offset_dwords: 8 * k,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        })
        .collect();
    native.code = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    native
}

/// [`heap_program`] reading the two picked descriptors as raw buffers: the
/// dword at byte 4 of each, written to the output's first two dwords.
#[cfg_attr(not(windows), allow(dead_code))]
fn heap_raw_program() -> NativeProgram {
    let mut w = vec![s_mov_b32(5, ZERO), s_mov_b32(7, ZERO)];
    w.extend(smem(2, 8, 6, 0));
    w.extend(s_load_x4_at(12, 4, 0));
    w.extend(s_load_x4_at(16, 4, 1));
    w.push(S_WAITCNT_ALL);
    w.push(v_mov_b32(0, ZERO));
    w.extend(mubuf(12, 1, 0, 12, 4, false));
    w.extend(mubuf(12, 2, 0, 16, 4, false));
    w.push(S_WAITCNT_ALL);
    for k in 0..2u8 {
        w.extend(mubuf(28, 1 + k, 0, 8, 4 * u32::from(k), false));
    }
    w.push(S_ENDPGM);
    let mut native = heap_program();
    native.code = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    native
}

fn lowered(native: &NativeProgram) -> Result<lower::Lowered, crate::ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    lower::lower(&lower::Parts {
        halves_rendezvous: false,
        halves_first_meet: false,
        halves_reduce_meet: false,
        halves_wide_meet: false,
        halves_free_flow: false,
        halves_exchange: 0,
        depth_bounds: false,
        halves_paired: false,
        native,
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
        host_wave32: false,
        narrow_waves: false,
        uav_size_level0: false,
        view_marks: false,
        write_marks: Default::default(),
        bounds_proof: Default::default(),
    })
}

fn host_shader(records: bool) -> HostShader {
    host_shader_of(&program(), records)
}

fn host_shader_of(native: &NativeProgram, records: bool) -> HostShader {
    host_shader_from(with_records(records, || lowered(native)).expect("lower"))
}

/// `native` translated as records v2 does.
fn host_shader_v2_of(native: &NativeProgram) -> HostShader {
    host_shader_from(with_records_v2(true, || lowered(native)).expect("lower"))
}

fn host_shader_from(l: lower::Lowered) -> HostShader {
    HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: l.samplers,
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_srv_bytes: l.root_srv_bytes,
        memory: l.memory,
        memory_writes: l.memory_writes,
        memory_stores: l.memory_stores,
        view_addresses: l.view_addresses,
        heap: l.heap,
        heap_writes: l.heap_writes,
        heap_index_sources: Vec::new(),
        view_marks: l.view_marks,
        half_views: l.half_views,
    }
}

/// Off, nothing of records mode is asked for; on, the base and title
/// memory are, and nothing else the host binds changes.
#[test]
fn records_mode_asks_for_its_base_and_title_memory() {
    let off = host_shader(false);
    let on = host_shader(true);
    let records = |s: &HostShader| {
        s.user_data
            .iter()
            .filter(|u| u.root == RootType::Other(USER_RECORDS))
            .count()
    };
    assert_eq!(records(&off), 0);
    assert!(!off.memory && !off.memory_writes);
    assert_eq!(records(&on), 1, "{:?}", on.user_data);
    assert!(on.memory && on.memory_writes, "buffers are read by address");
    assert_eq!(
        on.root_srvs, off.root_srvs,
        "the view-stride table, in both"
    );
    assert!(on.root_cbvs.is_empty() && on.root_uavs.is_empty());
    assert!(!on.view_addresses);
    // The table keeps its user dword (the title's own offset).
    let table = |s: &HostShader| {
        s.user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .count()
    };
    assert_eq!(table(&on), table(&off));
}

/// Records v2: each view at a fixed place of a table is read at a heap index
/// the host passes in a user-data dword of its own, naming the table's root
/// parameter and the descriptor's dword offset in it. Such a program reads
/// no record: it asks for no records base, reads no title memory by address
/// and not even the table's own offset; it is another translation than
/// records mode's and than the slot path's. A view picked from the heap by
/// data is still found through the records base.
#[test]
fn records_v2_asks_for_a_heap_index_for_each_view_at_a_fixed_place() {
    let native = program();
    let off = host_shader(false);
    let v1 = host_shader(true);
    let v2 = host_shader_v2_of(&native);
    let views: Vec<(u8, u32)> = v2
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Other(USER_RECORD_VIEW))
        .map(|u| (u.slot, u.dword))
        .collect();
    let want: Vec<(u8, u32)> = (0..SLOTS.len() as u32).map(|k| (1, 8 * k)).collect();
    let mut sorted = views.clone();
    sorted.sort_unstable();
    assert_eq!(
        sorted, want,
        "one dword a view, by its place: {:?}",
        v2.user_data
    );
    let of = |s: &HostShader, root: RootType| s.user_data.iter().filter(|u| u.root == root).count();
    assert_eq!(of(&v2, RootType::Other(USER_RECORDS)), 0, "no records base");
    assert_eq!(of(&v2, RootType::Table), 0, "nor the table's offset");
    assert_eq!(of(&v2, RootType::Constants), of(&off, RootType::Constants));
    assert!(
        !v2.memory && !v2.memory_writes,
        "buffers are read through their views"
    );
    assert_eq!(v2.root_srvs, off.root_srvs);
    assert!(v2.root_cbvs.is_empty() && v2.root_uavs.is_empty());
    // The dwords lie past the program's own, each its own.
    let own = off.user_data.iter().map(|u| u.index).max().unwrap_or(0);
    let mut indices: Vec<u32> = v2
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Other(USER_RECORD_VIEW))
        .map(|u| u.index)
        .collect();
    indices.sort_unstable();
    indices.dedup();
    assert_eq!(indices.len(), SLOTS.len());
    assert!(indices.iter().all(|&i| i > own));
    assert_ne!(v2.dxil, off.dxil);
    assert_ne!(v2.dxil, v1.dxil);
    // Off the thread's choice, records mode translates as before.
    assert_eq!(host_shader(true).dxil, v1.dxil);
    // Views picked by data: the base still, and the output's index.
    let heap = host_shader_v2_of(&heap_program());
    assert_eq!(
        of(&heap, RootType::Other(USER_RECORDS)),
        1,
        "{:?}",
        heap.user_data
    );
    assert_eq!(of(&heap, RootType::Other(USER_RECORD_VIEW)), 1);
    assert!(!heap.memory, "the output is written through its view");
}

/// With typed views made raw (`TARPON_TYPED_AS_RAW`), a typed buffer view
/// from a table is still the canonical view of its record in records mode,
/// read as the raw buffer the host makes there (its format in the
/// view-stride word at the canonical slot): the program translates in each
/// of the four settings, each its own translation (and cache entry), and
/// with the switch no twin view is asked for.
#[test]
fn typed_views_made_raw_are_read_by_record_too() {
    use super::typed_raw::with_typed_as_raw;
    let native = program();
    let lower = |records: bool, raw: bool| {
        with_records(records, || with_typed_as_raw(raw, || lowered(&native)))
            .unwrap_or_else(|e| panic!("records {records}, typed as raw {raw}: {e:?}"))
    };
    let all = [
        lower(false, false),
        lower(false, true),
        lower(true, false),
        lower(true, true),
    ];
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            assert_ne!(
                all[i].dxil, all[j].dxil,
                "settings {i} and {j} translate the same"
            );
        }
    }
    assert!(
        all[3].half_views.is_empty(),
        "a twin asked for with typed views made raw"
    );
    let records = |l: &lower::Lowered| {
        l.user_data
            .iter()
            .filter(|u| u.root == RootType::Other(USER_RECORDS))
            .count()
    };
    assert_eq!((records(&all[1]), records(&all[3])), (0, 1));
}

/// Samplers and root views are not records: a program without views from
/// tables or the heap translates the same either way.
#[test]
fn a_program_without_table_views_is_the_same_in_records_mode() {
    let mut w = vec![v_mov_b32(0, 0)];
    w.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 2,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [1, 1, 1],
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let off = with_records(false, || lowered(&native))
        .expect("lower")
        .dxil;
    let on = with_records(true, || lowered(&native)).expect("lower").dxil;
    assert_eq!(off, on);
}

#[cfg(windows)]
mod gpu {
    use super::super::host::{Dispatch, Host, Root, Stride, View, view_strides};
    use super::super::records_abi::{
        RECORD_ROW_STRIDE_SHIFT, RECORD_TAG, RECORDS_ENTRIES, record_places,
    };
    use super::super::valu_tests::ONE_AT_A_TIME;
    use super::super::{HostShader, RootType, USER_RECORD_VIEW, USER_RECORDS, validator};
    use super::*;

    /// The title address of the memory buffers are read in: above 4 GiB.
    const TITLE: u64 = 0x12_3450_0000;
    /// Where the output lies in title memory (records mode).
    const OUT_AT: u64 = 0x800;
    /// The texel the program reads, of a 2x2 texture, and its element.
    const TEXEL: [f32; 4] = [0.25, -2.0, 7.5, 1.0];
    const TYPED: [f32; 4] = [3.0, -0.5, 9.25, 100.0];
    /// The structured element's dword the program reads (element 1, byte 4).
    const ELEMENT: u32 = 0x5151_0004;
    const PLACED: u32 = 0x6060_0318;
    const CONSTANTS: [u32; 4] = [0x7070_0410, 0x7070_0414, 0x7070_0418, 0x7070_041C];
    /// What a stale entry's row names: never read.
    const STALE: u32 = 0xBAD0_0600;
    /// The constant buffer's size in its record: two of the four dwords read
    /// lie inside.
    const CONSTANT_SIZE: u32 = 0x18;

    /// Whether the host D3D12 is Tarpon's own on Metal (its `d3d12.dll`
    /// exports `TarponPresentReadback`), where records mode runs.
    fn ours() -> bool {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        // SAFETY: plain module queries with NUL-terminated names.
        unsafe {
            let module = LoadLibraryA(c"d3d12.dll".as_ptr().cast());
            !module.is_null()
                && GetProcAddress(module, c"TarponPresentReadback".as_ptr().cast()).is_some()
        }
    }

    /// The view-stride table of a heap of `views`, with an entry (0) for
    /// every slot a records program can read a word of, as the host's
    /// records heaps have (`RECORDS_BASE`). Programs read the table as a root
    /// view, which has no bounds: a miss reads the word of a null slot near
    /// `HEAP_VIEWS`, which past a table of `views.len()` entries is memory
    /// the device may not map (WARP faulted there).
    fn strides_of(views: &[View]) -> Vec<u32> {
        let mut strides = view_strides(views);
        strides.resize(super::super::RECORDS_BASE as usize, 0);
        strides
    }

    fn texels() -> Vec<[f32; 4]> {
        vec![[1.0; 4], [2.0; 4], [3.0; 4], TEXEL]
    }

    fn typed() -> Vec<u32> {
        [[0.0f32; 4], TYPED]
            .iter()
            .flatten()
            .map(|f| f.to_bits())
            .collect()
    }

    /// Two 8-byte elements; element 1's second dword is [`ELEMENT`].
    fn structured() -> Vec<u32> {
        vec![1, 2, 3, ELEMENT]
    }

    /// What the program writes, in order.
    fn expected() -> [u32; OUT] {
        let mut out = [0u32; OUT];
        out[..4].copy_from_slice(&TEXEL.map(f32::to_bits));
        out[4..8].copy_from_slice(&TYPED.map(f32::to_bits));
        out[8] = ELEMENT;
        out[9] = PLACED;
        out[10..12].copy_from_slice(&CONSTANTS[..2]);
        // out[12..14]: the constants past the record's end; out[14..20]:
        // the stale entry, the foreign bytes and the texture without a place.
        out
    }

    /// The user data: s0-s3, the table's byte offset (title slot 2), the
    /// records base.
    fn user_data(shader: &HostShader, base: u32) -> Vec<u32> {
        user_data_with(shader, base, [1, 1, 1, 0])
    }

    fn user_data_with(shader: &HostShader, base: u32, constants: [u32; 4]) -> Vec<u32> {
        let mut ud = vec![0u32; shader.user_data_dwords() as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match u.root {
                RootType::Constants => constants[u.dword as usize],
                RootType::Table => 2 * 32,
                RootType::Other(USER_RECORDS) => base,
                r => panic!("user data of {r:?}"),
            };
        }
        ud
    }

    /// Records v2's user data: the constants, and for each view at a fixed
    /// place of a table the heap index `at` gives for its dword offset.
    fn user_data_v2(
        shader: &HostShader,
        base: u32,
        constants: [u32; 4],
        at: impl Fn(u32) -> u32,
    ) -> Vec<u32> {
        let mut ud = vec![0u32; shader.user_data_dwords() as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match u.root {
                RootType::Constants => constants[u.dword as usize],
                RootType::Other(USER_RECORD_VIEW) => at(u.dword),
                RootType::Other(USER_RECORDS) => base,
                r => panic!("user data of {r:?}"),
            };
        }
        ud
    }

    fn validate(shader: &HostShader) {
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone())
                .expect("DXIL validation failed");
        }
    }

    /// The slot path: the table's views at heap indices 2-10.
    fn run_slots(host: &Host, label: &str) -> Vec<u32> {
        let shader = host_shader(false);
        validate(&shader);
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        let (tex, typed, structured) = (texels(), typed(), structured());
        let placed = [0, 0, PLACED, 0];
        let constants = [0, 0, 0, 0, CONSTANTS[0], CONSTANTS[1]];
        let zeros = [0u32; 4];
        let blank = [[0.0f32; 4]; 4];
        let views = [
            View::RawUav(1),
            View::RawUav(1),
            View::RawUav(OUT as u32),
            View::Texture(2, 2, &tex),
            View::Buffer {
                data: &typed,
                stride: Stride::Typed,
            },
            View::Buffer {
                data: &structured,
                stride: Stride::Structured(8),
            },
            View::Buffer {
                data: &placed,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &constants,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &zeros,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &zeros,
                stride: Stride::Raw,
            },
            View::Texture(2, 2, &blank),
        ];
        let strides = strides_of(&views);
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(user_data(&shader, 0))),
                        (
                            1,
                            Root::View {
                                srv: true,
                                data: strides,
                            },
                        ),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        out[2].clone()
    }

    /// Records v2: the slot path's views anywhere in the heap, each read at
    /// the index the user data passes for its place; the places of the
    /// stale entry, the foreign bytes and the lost texture hold no view
    /// (index 0: the host's null slots).
    fn run_v2(host: &Host, label: &str) -> Vec<u32> {
        let shader = host_shader_v2_of(&program());
        validate(&shader);
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        let (tex, typed, structured) = (texels(), typed(), structured());
        let placed = [0, 0, PLACED, 0];
        let constants = [0, 0, 0, 0, CONSTANTS[0], CONSTANTS[1]];
        let views = [
            View::RawUav(1),
            View::Buffer {
                data: &constants,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &structured,
                stride: Stride::Structured(8),
            },
            View::RawUav(1),
            View::Texture(2, 2, &tex),
            View::RawUav(OUT as u32),
            View::Buffer {
                data: &placed,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &typed,
                stride: Stride::Typed,
            },
            View::NullBuffers,
        ];
        // The table's slots 0-8: where each one's view is.
        let at = |dword: u32| [5, 4, 7, 2, 6, 1, 0, 0, 0][dword as usize / 8];
        let strides = strides_of(&views);
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (
                            0,
                            Root::Constants(user_data_v2(&shader, 0, [1, 1, 1, 0], at)),
                        ),
                        (
                            1,
                            Root::View {
                                srv: true,
                                data: strides,
                            },
                        ),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        // (The third of the views read back.)
        out[2].clone()
    }

    /// Unordered views at fixed places of a table: a texture and a typed
    /// buffer the program stores to. Records v2 writes through the views at
    /// the indices passed, wherever they are in the heap, what the slot
    /// path writes through the table's own slots.
    #[test]
    fn unordered_views_at_passed_indices_are_written_like_the_slot_paths() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let values = [1.5f32, -2.0, 0.25, 8.0].map(f32::to_bits);
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let native = stores_program();
            let typed = View::TypedUav(DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 16);
            // The slot path: the table at heap index 2.
            let shader = host_shader_of(&native, false);
            validate(&shader);
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            let views = [
                View::RawUav(1),
                View::RawUav(1),
                View::TextureUav(2, 2),
                typed,
            ];
            let strides = strides_of(&views);
            let slots = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(user_data_with(&shader, 0, values))),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: strides,
                                },
                            ),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            // Records v2: the typed buffer at index 1, the texture at 4.
            let shader = host_shader_v2_of(&native);
            validate(&shader);
            assert!(!shader.memory && !shader.memory_writes);
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            let views = [
                View::RawUav(1),
                typed,
                View::RawUav(1),
                View::RawUav(1),
                View::TextureUav(2, 2),
            ];
            let strides = strides_of(&views);
            let at = |dword: u32| [4, 1][dword as usize / 8];
            let v2 = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(user_data_v2(&shader, 0, values, at))),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: strides,
                                },
                            ),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            // Read back in heap order: the texture and the buffer are the
            // third and fourth views of the slot path's heap, the fifth
            // and second of v2's.
            let (texture, buffer) = (&slots[2], &slots[3]);
            assert_eq!(
                texture[12..16],
                values,
                "{label}: the slot path's texel (1, 1)"
            );
            assert_eq!(buffer[4..8], values, "{label}: the slot path's element 1");
            assert_eq!(&v2[4], texture, "{label}: records v2, the texture");
            assert_eq!(&v2[1], buffer, "{label}: records v2, the typed buffer");
            ran += 1;
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }

    /// A program with more views at fixed places of a table than a D3D12
    /// root signature has dwords (1,137 of the title's programs have more
    /// than 48): records v2 passes an index for each, and reads what the
    /// slot path reads.
    #[test]
    fn more_views_than_a_root_signature_has_dwords_are_passed_their_indices() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        // Records v2 passes a program more than 64 dwords of user data,
        // which only our D3D12 takes: records mode runs only there. D3DMetal
        // faulted in its own code on this test, now and then, already on the
        // slot path's program of 70 views.
        if !ours() {
            eprintln!("not our D3D12: skipped");
            return;
        }
        let native = many_program();
        let data: Vec<[u32; 1]> = (0..MANY as u32).map(|k| [0x7000_0000 + k]).collect();
        let want: Vec<u32> = data.iter().map(|d| d[0]).collect();
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            // The slot path: the table at heap index 2.
            let shader = host_shader_of(&native, false);
            validate(&shader);
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            let mut views = vec![View::RawUav(1), View::RawUav(1), View::RawUav(MANY as u32)];
            views.extend(data.iter().map(|d| View::Buffer {
                data: d,
                stride: Stride::Raw,
            }));
            let strides = strides_of(&views);
            let slots = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(user_data(&shader, 0))),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: strides,
                                },
                            ),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(slots[2][..MANY], want, "{label}: the slot path");
            // Records v2: the buffers in reverse order from heap index 1,
            // the output after them.
            let shader = host_shader_v2_of(&native);
            validate(&shader);
            assert!(
                shader.user_data_dwords() > 64,
                "{} dwords of user data",
                shader.user_data_dwords()
            );
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            let mut views = vec![View::RawUav(1)];
            views.extend(data.iter().rev().map(|d| View::Buffer {
                data: d,
                stride: Stride::Raw,
            }));
            views.push(View::RawUav(MANY as u32));
            let strides = strides_of(&views);
            let at = |dword: u32| match dword / 8 {
                0 => MANY as u32 + 1,
                k => MANY as u32 + 1 - k,
            };
            let v2 = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (
                                0,
                                Root::Constants(user_data_v2(&shader, 0, [1, 1, 1, 0], at)),
                            ),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: strides,
                                },
                            ),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(v2[1][..MANY], want, "{label}: records v2");
            ran += 1;
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }

    /// A key `(first, second)` for `make(n)`, n = 0, 1, ..., whose first
    /// place (both places, with `both`) lies below `limit`.
    fn key_below(limit: u32, both: bool, make: impl Fn(u32) -> (u32, u32)) -> (u32, u32) {
        (0..1 << 24)
            .map(make)
            .find(|&(a, b)| {
                let [x, y] = record_places(a, b);
                x < limit && (!both || y < limit)
            })
            .expect("a key with a low place")
    }

    /// The page table for title memory at [`TITLE`] in the copy whose views
    /// are at heap index `view` (null pair at `null`).
    fn page_table(view: u32, null: u32) -> Vec<u32> {
        let mut t = vec![0u32; 4096];
        let (hi, lo) = ((TITLE >> 32) as u32, TITLE as u32);
        t[(hi << 4 | lo >> 28) as usize] = 1;
        for _ in 0..2 * 4096 {
            t.extend([null, 0]);
        }
        let entry = 4096 + 2 * (4096 + (lo >> 16 & 0xFFF) as usize);
        t[entry..entry + 2].copy_from_slice(&[view, lo]);
        t
    }

    /// Records mode: the title heap holds records, the canonical views are at
    /// heap indices 5 and 6, the reserved ones from base 7.
    fn run_records(host: &Host, label: &str) -> Vec<u32> {
        let shader = host_shader(true);
        validate(&shader);
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        let (tex, typed) = (texels(), typed());
        // Title memory: the structured buffer at 0x200, the placed view's
        // memory at 0x300 (its shape starts 0x10 in), the constants at
        // 0x400, what the stale row names at 0x600, the output at 0x800.
        let mut memory = vec![0u32; 1024];
        memory[0x200 / 4..0x200 / 4 + 4].copy_from_slice(&structured());
        memory[0x318 / 4] = PLACED;
        memory[0x410 / 4..0x410 / 4 + 4].copy_from_slice(&CONSTANTS);
        memory[0x600 / 4] = STALE;
        let at = |off: u64| TITLE + off;
        let lo = |a: u64| a as u32;
        let hi = |a: u64| (a >> 32) as u32;
        // Keys: the texture's (an entry, in both its places), the typed
        // buffer's (a placed view: address and shape 3), the placeless
        // texture's (an entry).
        let tex_key = key_below(1 << 16, true, |n| (100 + n, 5));
        let typed_key = key_below(1 << 12, false, |n| {
            (0x4000_0000 + 16 * n, 2 << 30 | 3 << 8 | 0x12)
        });
        let lost_key = (14, 7);
        let place_word = |k: (u32, u32), slot: u32| [k.0, k.1, slot, slot];
        let mut places = vec![0u32; 4 << 16];
        for (key, slot, both) in [(tex_key, 5, true), (typed_key, 6, false)] {
            let [x, y] = record_places(key.0, key.1);
            for p in if both { vec![x, y] } else { vec![x] } {
                let p = 4 * p as usize;
                places[p..p + 4].copy_from_slice(&place_word(key, slot));
            }
        }
        for p in record_places(lost_key.0, lost_key.1) {
            let held = places.get(4 * p as usize..4 * p as usize + 2);
            assert_ne!(
                held,
                Some(&[lost_key.0, lost_key.1][..]),
                "the lost key has no place"
            );
        }
        // Rows: the output (entry 10, generation 3), the structured buffer
        // (entry 12), the stale entry 13 (now at generation 3), shape 9.
        let row = |a: u64, stride: u32, len: u32, check: u32| {
            [lo(a), hi(a) | stride << RECORD_ROW_STRIDE_SHIFT, len, check]
        };
        let shape = (RECORDS_ENTRIES + 9) as usize;
        let mut rows = vec![0u32; 4 * (shape + 1)];
        for (n, r) in [
            (10, row(at(OUT_AT), 4, 4 * OUT as u32, 3)),
            (12, row(at(0x200), 8, 16, 1)),
            (13, row(at(0x600), 4, 16, 3)),
            (shape, row(0x10, 4, 0x20, 0)),
        ] {
            rows[4 * n..4 * n + 4].copy_from_slice(&r);
        }
        // The title heap: the table from slot 2.
        let placed = at(0x300);
        let constants = at(0x400);
        let records: [[u32; 4]; 9] = [
            [RECORD_TAG, 10, 3, 0],
            [RECORD_TAG, tex_key.0, tex_key.1, 0],
            [RECORD_TAG, typed_key.0, typed_key.1, 0],
            [RECORD_TAG, 12, 1, 0],
            [RECORD_TAG, lo(placed), 2 << 30 | 9 << 8 | hi(placed), 0],
            [
                RECORD_TAG,
                lo(constants),
                1 << 30 | CONSTANT_SIZE << 15 | hi(constants),
                0,
            ],
            [RECORD_TAG, 13, 2, 0],
            [0x1234_5678, 10, 3, 0],
            [RECORD_TAG, lost_key.0, lost_key.1, 0],
        ];
        let mut heap = vec![0u32; 8 * (2 + records.len())];
        for (k, r) in records.iter().enumerate() {
            heap[8 * (2 + k)..8 * (2 + k) + 4].copy_from_slice(r);
        }
        let views = [
            View::RawUav(1),
            View::Memory(&memory),
            View::Pair,
            View::NullPair,
            View::Pair,
            View::Texture(2, 2, &tex),
            View::Buffer {
                data: &typed,
                stride: Stride::Typed,
            },
            View::Buffer {
                data: &heap,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &rows,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &places,
                stride: Stride::Raw,
            },
            View::NullBuffers,
        ];
        let strides = strides_of(&views);
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(user_data(&shader, 7))),
                        (
                            1,
                            Root::View {
                                srv: true,
                                data: strides,
                            },
                        ),
                        (
                            2,
                            Root::View {
                                srv: true,
                                data: page_table(1, 3),
                            },
                        ),
                        (3, Root::Uav(2 * 4096 / 32)),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let at = OUT_AT as usize / 4;
        out[1][at..at + OUT].to_vec()
    }

    /// Program 2 on the slot path: the typed buffer at heap index 3, a
    /// texture at 4 (read as a buffer: the null buffer view), the output in
    /// the table at 2.
    fn run_heap_slots(host: &Host, label: &str, constants: [u32; 4]) -> Vec<u32> {
        let shader = host_shader_of(&heap_program(), false);
        validate(&shader);
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        let (tex, typed) = (texels(), typed());
        let views = [
            View::RawUav(1),
            View::RawUav(1),
            View::RawUav(8),
            View::Buffer {
                data: &typed,
                stride: Stride::Typed,
            },
            View::Texture(2, 2, &tex),
            View::NullBuffers,
        ];
        let strides = strides_of(&views);
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(user_data_with(&shader, 0, constants))),
                        (
                            1,
                            Root::View {
                                srv: true,
                                data: strides,
                            },
                        ),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        out[2].clone()
    }

    /// Program 2 in records mode: title slots 3 and 4 hold the typed
    /// buffer's and the texture's records, their canonical views at heap
    /// indices 5 and 6.
    fn run_heap_records(host: &Host, label: &str, constants: [u32; 4]) -> Vec<u32> {
        let shader = host_shader_of(&heap_program(), true);
        validate(&shader);
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        let (tex, typed) = (texels(), typed());
        let memory = vec![0u32; 1024];
        let typed_key = key_below(1 << 12, false, |n| (200 + n, 9));
        let tex_key = key_below(1 << 12, false, |n| (0x10_0000 + n, 4));
        let mut places = vec![0u32; 4 << 12];
        for (key, slot) in [(typed_key, 5), (tex_key, 6)] {
            let p = 4 * record_places(key.0, key.1)[0] as usize;
            places[p..p + 4].copy_from_slice(&[key.0, key.1, slot, slot]);
        }
        let out_at = TITLE + OUT_AT;
        let mut rows = vec![0u32; 4 * 16];
        rows[40..44].copy_from_slice(&[
            out_at as u32,
            (out_at >> 32) as u32 | 4 << RECORD_ROW_STRIDE_SHIFT,
            32,
            3,
        ]);
        let mut heap = vec![0u32; 8 * 5];
        heap[16..20].copy_from_slice(&[RECORD_TAG, 10, 3, 0]);
        heap[24..28].copy_from_slice(&[RECORD_TAG, typed_key.0, typed_key.1, 0]);
        heap[32..36].copy_from_slice(&[RECORD_TAG, tex_key.0, tex_key.1, 0]);
        let views = [
            View::RawUav(1),
            View::Memory(&memory),
            View::Pair,
            View::NullPair,
            View::Pair,
            View::Buffer {
                data: &typed,
                stride: Stride::Typed,
            },
            View::Texture(2, 2, &tex),
            View::Buffer {
                data: &heap,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &rows,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &places,
                stride: Stride::Raw,
            },
            View::NullBuffers,
        ];
        let strides = strides_of(&views);
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(user_data_with(&shader, 7, constants))),
                        (
                            1,
                            Root::View {
                                srv: true,
                                data: strides,
                            },
                        ),
                        (
                            2,
                            Root::View {
                                srv: true,
                                data: page_table(1, 3),
                            },
                        ),
                        (3, Root::Uav(2 * 4096 / 32)),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let at = OUT_AT as usize / 4;
        out[1][at..at + 8].to_vec()
    }

    /// Program 2 as records v2 translates it: title slots 3 and 4 name the
    /// typed buffer's and the texture's canonical views (heap indices 5 and
    /// 6) in the title heap's cells, the reserved view at base 7 + 3; the
    /// output is read at the index its user-data dword passes.
    fn run_heap_v2(host: &Host, label: &str, constants: [u32; 4]) -> Vec<u32> {
        use super::super::records_abi::RECORDS_CELLS;
        let shader = host_shader_v2_of(&heap_program());
        validate(&shader);
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        let (tex, typed) = (texels(), typed());
        let mut cells = vec![0u32; 8];
        cells[3] = 5;
        cells[4] = 6;
        let base = 7;
        assert_eq!(base + RECORDS_CELLS, 10);
        let views = [
            View::RawUav(1),
            View::RawUav(1),
            View::RawUav(8),
            View::RawUav(1),
            View::RawUav(1),
            View::Buffer {
                data: &typed,
                stride: Stride::Typed,
            },
            View::Texture(2, 2, &tex),
            View::RawUav(1),
            View::RawUav(1),
            View::RawUav(1),
            View::Buffer {
                data: &cells,
                stride: Stride::Raw,
            },
            View::NullBuffers,
        ];
        let strides = strides_of(&views);
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (
                            0,
                            Root::Constants(user_data_v2(&shader, base, constants, |_| 2)),
                        ),
                        (
                            1,
                            Root::View {
                                srv: true,
                                data: strides,
                            },
                        ),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        out[2].clone()
    }

    /// Raw buffers picked from the heap by data: records v2 reads them at
    /// the canonical slots the title heap's cells name, through their views
    /// and not by address (no page table), what the slot path reads at the
    /// title's slots; a slot naming none reads 0.
    #[test]
    fn raw_buffers_picked_from_the_heap_are_read_at_canonical_slots() {
        use super::super::records_abi::RECORDS_CELLS;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let native = heap_raw_program();
        let (a, b) = ([0x11u32, 0xAAAA_0001, 3, 4], [0x22u32, 0xBBBB_0002, 7, 8]);
        let constants = [3 * 32, 4 * 32, 1, 0];
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let shader = host_shader_of(&native, false);
            validate(&shader);
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            let views = [
                View::RawUav(1),
                View::RawUav(1),
                View::RawUav(8),
                View::Buffer {
                    data: &a,
                    stride: Stride::Raw,
                },
                View::Buffer {
                    data: &b,
                    stride: Stride::Raw,
                },
                View::NullBuffers,
            ];
            let strides = strides_of(&views);
            let slots = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(user_data_with(&shader, 0, constants))),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: strides,
                                },
                            ),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(slots[2][..2], [a[1], b[1]], "{label}: the slot path");
            let shader = host_shader_v2_of(&native);
            validate(&shader);
            assert!(
                !shader.memory && !shader.memory_writes,
                "{label}: no title memory by address"
            );
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            // Title slots 3 and 4 name canonical slots 6 and 5; slot 5 none.
            let mut cells = vec![0u32; 8];
            cells[3] = 6;
            cells[4] = 5;
            let base = 7;
            let views = [
                View::RawUav(1),
                View::RawUav(1),
                View::RawUav(8),
                View::RawUav(1),
                View::RawUav(1),
                View::Buffer {
                    data: &b,
                    stride: Stride::Raw,
                },
                View::Buffer {
                    data: &a,
                    stride: Stride::Raw,
                },
                View::RawUav(1),
                View::RawUav(1),
                View::RawUav(1),
                View::Buffer {
                    data: &cells,
                    stride: Stride::Raw,
                },
                View::NullBuffers,
            ];
            assert_eq!(base + RECORDS_CELLS, 10);
            let strides = strides_of(&views);
            for (picks, want) in [
                (constants, [a[1], b[1]]),
                ([5 * 32, 3 * 32, 1, 0], [0, a[1]]),
            ] {
                let v2 = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![
                                (
                                    0,
                                    Root::Constants(user_data_v2(&shader, base, picks, |_| 2)),
                                ),
                                (
                                    1,
                                    Root::View {
                                        srv: true,
                                        data: strides.clone(),
                                    },
                                ),
                            ],
                            views: &views,
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_eq!(v2[2][..2], want, "{label}: records v2");
            }
            ran += 1;
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }

    /// Views picked from the heap by data: a typed buffer's record gives its
    /// canonical view; a texture's record read as a typed buffer gives the
    /// null buffer view, as the slot path's view-stride guard does. Records
    /// v2 finds both in the title heap's cells.
    #[test]
    fn views_picked_from_the_heap_by_record_are_the_slot_path_views() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        let mut want = [0u32; 8];
        want[..4].copy_from_slice(&TYPED.map(f32::to_bits));
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let constants = [3 * 32, 4 * 32, 1, 0];
            let slots = run_heap_slots(&host, label, constants);
            let records = run_heap_records(&host, label, constants);
            assert_eq!(slots[..8], want, "{label}: the slot path");
            assert_eq!(records[..8], want, "{label}: records");
            let v2 = run_heap_v2(&host, label, constants);
            assert_eq!(
                v2[..8],
                slots[..8],
                "{label}: records v2 against the slot path"
            );
            // A title slot whose cell names no slot reads the null view.
            let none = run_heap_v2(&host, label, [5 * 32, 4 * 32, 1, 0]);
            assert_eq!(
                none[..8],
                [0; 8],
                "{label}: records v2, a slot naming no view"
            );
            ran += 1;
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }

    /// A texture's size fields read out of its descriptor as numbers: from
    /// the host's view addresses at the title slot on the slot path, at the
    /// canonical slot of the record's key in records mode.
    #[test]
    fn image_size_fields_by_record_are_the_slot_path_ones() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let image = [0xC000_0000u32, 0x0957_C0F9, 0x9004_2FAC];
        // The view addresses: a header (title and total slot counts in
        // dwords 2 and 3), then four dwords per heap index.
        let table = |slot: usize, slots: u32| {
            let mut t = vec![0u32; 4 * (slots as usize + 1)];
            t[2..4].copy_from_slice(&[slots, slots]);
            t[4 + 4 * slot + 1..4 + 4 * slot + 4].copy_from_slice(&image);
            t
        };
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let mut outs = Vec::new();
            for records in [false, true] {
                let shader = host_shader_of(&sizes_program(), records);
                validate(&shader);
                assert!(
                    shader.view_addresses,
                    "records {records}: the view addresses"
                );
                let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
                let tex = texels();
                let out = if records {
                    let key = key_below(1 << 12, false, |n| (300 + n, 2));
                    let mut places = vec![0u32; 4 << 12];
                    let p = 4 * record_places(key.0, key.1)[0] as usize;
                    places[p..p + 4].copy_from_slice(&[key.0, key.1, 5, 5]);
                    let mut rows = vec![0u32; 4 * 16];
                    let out_at = TITLE + OUT_AT;
                    rows[40..44].copy_from_slice(&[
                        out_at as u32,
                        (out_at >> 32) as u32 | 4 << RECORD_ROW_STRIDE_SHIFT,
                        12,
                        3,
                    ]);
                    let mut heap = vec![0u32; 8 * 4];
                    heap[16..20].copy_from_slice(&[RECORD_TAG, 10, 3, 0]);
                    heap[24..28].copy_from_slice(&[RECORD_TAG, key.0, key.1, 0]);
                    let memory = vec![0u32; 1024];
                    let views = [
                        View::RawUav(1),
                        View::Memory(&memory),
                        View::Pair,
                        View::NullPair,
                        View::Pair,
                        View::Texture(2, 2, &tex),
                        View::RawUav(1),
                        View::Buffer {
                            data: &heap,
                            stride: Stride::Raw,
                        },
                        View::Buffer {
                            data: &rows,
                            stride: Stride::Raw,
                        },
                        View::Buffer {
                            data: &places,
                            stride: Stride::Raw,
                        },
                    ];
                    let out = host
                        .dispatch(
                            &root,
                            &pso,
                            &Dispatch {
                                roots: vec![
                                    (0, Root::Constants(user_data(&shader, 7))),
                                    (
                                        1,
                                        Root::View {
                                            srv: true,
                                            data: page_table(1, 3),
                                        },
                                    ),
                                    (2, Root::Uav(2 * 4096 / 32)),
                                    (
                                        3,
                                        Root::View {
                                            srv: true,
                                            data: table(5, 8),
                                        },
                                    ),
                                ],
                                views: &views,
                                samplers: &[],
                                groups: [1, 1, 1],
                            },
                        )
                        .unwrap_or_else(|e| panic!("{label}: {e}"));
                    let at = OUT_AT as usize / 4;
                    out[1][at..at + 3].to_vec()
                } else {
                    let views = [
                        View::RawUav(1),
                        View::RawUav(1),
                        View::RawUav(3),
                        View::Texture(2, 2, &tex),
                    ];
                    let out = host
                        .dispatch(
                            &root,
                            &pso,
                            &Dispatch {
                                roots: vec![
                                    (0, Root::Constants(user_data(&shader, 0))),
                                    (
                                        1,
                                        Root::View {
                                            srv: true,
                                            data: table(3, 4),
                                        },
                                    ),
                                ],
                                views: &views,
                                samplers: &[],
                                groups: [1, 1, 1],
                            },
                        )
                        .unwrap_or_else(|e| panic!("{label}: {e}"));
                    out[2].clone()
                };
                outs.push(out);
            }
            assert_eq!(outs[0], image, "{label}: the slot path");
            assert_eq!(outs[1], image, "{label}: records");
            // Records v2: at the heap index passed for the descriptor's
            // place, the view addresses' entry there.
            let shader = host_shader_v2_of(&sizes_program());
            validate(&shader);
            assert!(shader.view_addresses, "records v2: the view addresses");
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            let tex = texels();
            let views = [
                View::RawUav(1),
                View::Texture(2, 2, &tex),
                View::RawUav(1),
                View::RawUav(3),
            ];
            let at = |dword: u32| [3, 1][dword as usize / 8];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (
                                0,
                                Root::Constants(user_data_v2(&shader, 0, [1, 1, 1, 0], at)),
                            ),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: table(1, 4),
                                },
                            ),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(out[2], image, "{label}: records v2");
            ran += 1;
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }

    #[test]
    fn views_read_by_record_are_the_slot_path_views() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let slots = run_slots(&host, label);
            let records = run_records(&host, label);
            let want = expected();
            // The constants past the record's end are the console's (each
            // dword checked on its own) in records mode; through the slot
            // path they are what the host's raw view gives past its end.
            assert_eq!(slots[..10], want[..10], "{label}: the slot path");
            assert_eq!(slots[14..OUT], want[14..], "{label}: the slot path");
            eprintln!(
                "{label}: the slot path's constants past the end: {:x?}",
                &slots[10..14]
            );
            assert_eq!(records[..OUT], want, "{label}: records");
            // Records v2 reads the slot path's views, wherever they are:
            // the slot path's result, dword for dword.
            let v2 = run_v2(&host, label);
            assert_eq!(
                v2[..OUT],
                slots[..OUT],
                "{label}: records v2 against the slot path"
            );
            ran += 1;
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }
}
