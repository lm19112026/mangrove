//! `BoundsProof` (`lower::bounds`): a compute program reading constants
//! through a heap buffer view and storing through a root UAV has a pair
//! (the unchecked program carries the converter marker and tests the read
//! first, the checked one tests the same and leaves where it holds); one
//! that stores through a heap view has none; and the converter, given the
//! unchecked program, makes a smaller library than for the checked one.

use super::{BoundsProof, lower};
#[cfg(target_os = "macos")]
use crate::msc::Converter;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// User data: s0 the heap index of a constant buffer (a root constant),
/// s1 the resource heap. Each lane writes dword 2 of the constant buffer
/// (dwords 2-5 are read) to its place in group memory.
const HEAP_CONSTANTS_TO_GROUP_MEMORY: &[u32] = &[
    0x8F04_8500, // s_lshl_b32 s4, s0, 5
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF408_0203,
    0x0800_0000, // s_load_dwordx4 s[8:11], s[6:7], s4
    0xBE90_0302, // s_mov_b32 s16, s2
    0xBE91_0303, // s_mov_b32 s17, s3
    0xBE92_03C1, // s_mov_b32 s18, -1
    0xBE93_03FF,
    0x2100_0FAC, // s_mov_b32 s19, 0x21000fac
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF424_0504,
    0xFA00_0008, // s_buffer_load_dwordx4 s[20:23], s[8:11], 0x8
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E02_0214, // v_mov_b32 v1, s20
    0x7E04_0215, // v_mov_b32 v2, s21
    0x7E06_0216, // v_mov_b32 v3, s22
    0x7E08_0217, // v_mov_b32 v4, s23
    0x3410_0082, // v_lshlrev_b32 v8, 2, v0
    0xD834_0000,
    0x0000_0108, // ds_write_b32 v8, v1
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBF81_0000, // s_endpgm
];

/// The same read, stored to a table's raw UAV (s2): a store through a heap
/// view.
const HEAP_CONSTANTS_TO_TABLE_UAV: &[u32] = &[
    0x8F04_8500, // s_lshl_b32 s4, s0, 5
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF408_0203,
    0x0800_0000, // s_load_dwordx4 s[8:11], s[6:7], s4
    0xBE8C_0302, // s_mov_b32 s12, s2
    0xBE8D_0380, // s_mov_b32 s13, 0
    0xF408_0406,
    0xFA00_0000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF420_0504,
    0xFA00_0008, // s_buffer_load_dword s20, s[8:11], 0x8
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E02_0214, // v_mov_b32 v1, s20
    0x3404_0082, // v_lshlrev_b32 v2, 2, v0
    0xE070_1000,
    0x8004_0102, // buffer_store_dword v1, v2, s[16:19], 0 offen
    0xBF81_0000, // s_endpgm
];

fn lowered(words: &[u32], heap_store: bool, mode: BoundsProof) -> Result<lower::Lowered, String> {
    let param = |root, user_data, sgprs| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot: user_data,
    };
    let mut layout = vec![
        param(RootType::Constants, 0, 1),
        param(RootType::ResourceHeap, 1, 1),
        param(RootType::Descriptor, 2, 2),
    ];
    let mut used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Descriptor,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 2,
        slot: 2,
    }];
    if heap_store {
        // The same program with its store through a table's UAV.
        layout[2] = param(RootType::Table, 2, 1);
        used[0].root = RootType::Table;
    }
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1 | 1 << 15,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| e.to_string())?;
    let st = structure::structure(&p).map_err(|e| e.to_string())?;
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(|e| e.to_string())?;
    let io = io::raise(&p, &native).map_err(|e| e.to_string())?;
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
        host_wave32: true,
        narrow_waves: false,
        uav_size_level0: false,
        view_marks: false,
        write_marks: Default::default(),
        bounds_proof: mode,
    })
    .map_err(|e| e.to_string())
}

fn marked(dxil: &[u8]) -> bool {
    let mark = super::shader::BOUNDS_PROVEN;
    dxil.windows(mark.len()).any(|w| w == mark)
}

#[test]
fn a_program_reading_heap_constants_has_a_pair() {
    let plain = lowered(HEAP_CONSTANTS_TO_GROUP_MEMORY, false, BoundsProof::Off).expect("plain");
    assert!(!marked(&plain.dxil));
    let un = lowered(
        HEAP_CONSTANTS_TO_GROUP_MEMORY,
        false,
        BoundsProof::Unchecked,
    )
    .unwrap_or_else(|e| panic!("unchecked: {e}"));
    let ch = lowered(HEAP_CONSTANTS_TO_GROUP_MEMORY, false, BoundsProof::Checked)
        .unwrap_or_else(|e| panic!("checked: {e}"));
    assert!(marked(&un.dxil), "the unchecked program carries the marker");
    assert!(!marked(&ch.dxil), "the checked one does not");
    assert_ne!(un.dxil, ch.dxil);
    // Both test first: a size query per proven view, and a second block.
    assert!(un.shape.blocks > plain.shape.blocks);
    assert_eq!(un.shape.blocks, ch.shape.blocks);
    assert!(un.shape.instructions > plain.shape.instructions);
}

#[test]
fn a_store_through_a_heap_view_has_no_pair() {
    for mode in [BoundsProof::Unchecked, BoundsProof::Checked] {
        let e = lowered(HEAP_CONSTANTS_TO_TABLE_UAV, true, mode).err();
        assert!(
            e.is_some(),
            "{mode:?}: a pair for a program that stores through a heap view"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn the_converter_leaves_its_checks_out_of_the_unchecked_program() {
    let Ok(converter) = Converter::load(&Converter::default_path()) else {
        eprintln!("Metal Shader Converter not loaded: skipped");
        return;
    };
    let size = |mode| {
        let l = lowered(HEAP_CONSTANTS_TO_GROUP_MEMORY, false, mode).expect("lowered");
        converter
            .convert(&l.dxil, "main")
            .expect("converted")
            .metallib
            .len()
    };
    let (checked, unchecked) = (size(BoundsProof::Checked), size(BoundsProof::Unchecked));
    eprintln!("metallib bytes: checked {checked}, unchecked {unchecked}");
    assert!(unchecked < checked);
}
