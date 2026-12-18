//! Native checks of texture sizes read out of a descriptor's words, by the
//! CPU model of the lowered module ([`super::bitcode::eval`]).

use super::bitcode::eval::{self, Env, Run};
use super::lower;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// The table at s[2:3], its raw UAV's descriptor in s[20:23].
const TABLE: &[u32] = &[
    0xBE82_0300, // s_mov_b32 s2, s0
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
    0xFA00_0040,
];

/// s_load_dwordx8 s[8:15], s[6:7], s12: entry 1 of the view heap.
const FROM_HEAP: &[u32] = &[
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xBE8C_03A0, // s_mov_b32 s12, 32
    0xF40C_0203,
    0x1800_0000,
];

/// A load of texel (0, 0) through the descriptor in s[8:15]: what tells the
/// translation the descriptor is a 2D texture's, whose sizes then come from
/// the host view (a descriptor nothing reads through is read from the views'
/// records instead).
const USE: &[u32] = &[
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xF000_1F08, // image_load v[2:5], v[0:1], s[8:15] dmask:0xf dim:2D unorm
    0x0002_0200,
];

/// `GetDimensions` of a texture as the console compiler expands it, from
/// the descriptor in s[8:15]: width in s4, height in s5.
const SIZES: &[u32] = &[
    0x9004_9E09, // s_lshr_b32 s4, s9, 30
    0x8F05_820A, // s_lshl_b32 s5, s10, 2
    0x8804_0504, // s_or_b32 s4, s4, s5
    0x8704_FF04, // s_and_b32 s4, s4, 0xffff
    0x0000_FFFF,
    0x9385_FF0A, // s_bfe_u32 s5, s10, 0x10000e
    0x0010_000E,
    0x9386_FF0B, // s_bfe_u32 s6, s11, 0x4000c
    0x0004_000C,
    0x8104_8104, // s_add_i32 s4, s4, 1
    0x8105_8105, // s_add_i32 s5, s5, 1
    0x9004_0604, // s_lshr_b32 s4, s4, s6
    0x9005_0605, // s_lshr_b32 s5, s5, s6
];

/// Stores s4 and s5 at bytes 0 and 4 of the UAV.
const STORE: &[u32] = &[
    0x7E08_0204, // v_mov_b32 v4, s4
    0x7E0A_0205, // v_mov_b32 v5, s5
    0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0
    0x8005_0400,
    0xE070_0004, // buffer_store_dword v5, off, s[20:23], 0 offset:4
    0x8005_0500,
    0xBF81_0000, // s_endpgm
];

/// Lowers a wave32 compute program of one thread (the table of views at s0,
/// the view heap at s1) and runs it on the CPU with every view's
/// `GetDimensions` answering `dims`.
fn run(words: &[u32], dims: [u32; 4]) -> Run {
    let param = |root, user_data| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: 0,
    };
    let range = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0), param(RootType::ResourceHeap, 1)],
        used: vec![
            range(ResourceType::Srv, 0, 8),
            range(ResourceType::Uav, 16, 4),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("decodes");
    let st = structure::structure(&p).expect("structures");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracks");
    let io = io::raise(&p, &native).expect("raises");
    let (lowered, runs) = eval::capture(Env { dims, noise: 0 }, || {
        lower::lower(&lower::Parts {
            halves_rendezvous: false,
            halves_first_meet: false,
            halves_reduce_meet: false,
            halves_wide_meet: false,
            halves_paired: false,
            halves_free_flow: false,
            halves_exchange: 0,
            depth_bounds: false,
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
            host_wave32: false,
            narrow_waves: false,
            uav_size_level0: false,
            view_marks: false,
            write_marks: Default::default(),
            bounds_proof: Default::default(),
        })
    });
    lowered.expect("translates");
    let [run] = <[_; 1]>::try_from(runs).expect("one module written");
    run.expect("the CPU model runs the module")
}

/// The width and height the program stored.
fn sizes(dims: [u32; 4]) -> [u32; 2] {
    let r = run(&[TABLE, FROM_HEAP, USE, SIZES, STORE].concat(), dims);
    [
        r.dword(0).expect("s4 stored"),
        r.dword(4).expect("s5 stored"),
    ]
}

/// A heap texture's size read out of its descriptor is the host view's.
#[test]
fn a_heap_textures_size_comes_from_its_view() {
    assert_eq!(sizes([5, 3, 1, 1]), [5, 3]);
    assert_eq!(sizes([1920, 1080, 1, 11]), [1920, 1080]);
}

/// A null view reports a size of 0 (D3D12 and D3DMetal alike); the console's
/// empty descriptor holds 0 in its size fields, which the compiled code reads
/// as one texel each way. Taking one from the host's 0 wrapped to all ones:
/// 65536 x 65536 (TuxBox 0a5ebfa found the same in its translator).
#[test]
fn a_null_views_size_reads_as_one_texel() {
    assert_eq!(sizes([0, 0, 0, 0]), [1, 1]);
}

/// The heap index clamps go out (D2 step 3 (b) of the plan): the texture's
/// sizes, read through the host view of the heap's descriptor, are the
/// same with and without them.
#[test]
fn the_heap_index_clamp_out_leaves_the_sizes_alone() {
    use super::with_heap_indices_in_range;
    let dims = [1920, 1080, 1, 11];
    let clamped = with_heap_indices_in_range(false, || sizes(dims));
    let unclamped = with_heap_indices_in_range(true, || sizes(dims));
    assert_eq!(clamped, unclamped);
    assert_eq!(unclamped, [1920, 1080]);
}

/// The size a program reads out of a writable 2D texture's descriptor, on
/// every hardware adapter, with the size query asking for an undefined level
/// (DXC's form) and for level 0 (`Options::uav_size_level0`).
#[cfg(windows)]
mod on_the_gpu {
    use super::super::host::{Dispatch, Host, Root, View};
    use super::super::{HostShader, lower};
    use super::{SIZES, STORE, USE};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    /// The texture UAV's descriptor (table dword 0) in s[8:15], the raw
    /// UAV's (table dword 8) in s[20:23].
    const TABLE: &[u32] = &[
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF40C_0201, // s_load_dwordx8 s[8:15], s[2:3], 0
        0xFA00_0000,
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 32
        0xFA00_0020,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];

    fn shader(level0: bool) -> HostShader {
        let range = |table_offset_dwords, dwords| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 0,
            slot: 0,
        };
        let words = [TABLE, USE, SIZES, STORE].concat();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![range(0, 8), range(8, 4)],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("decodes");
        let st = structure::structure(&p).expect("structures");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracks");
        let io = io::raise(&p, &native).expect("raises");
        let l = lower::lower(&lower::Parts {
            halves_rendezvous: false,
            halves_first_meet: false,
            halves_reduce_meet: false,
            halves_wide_meet: false,
            halves_paired: false,
            halves_free_flow: false,
            halves_exchange: 0,
            depth_bounds: false,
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
            host_wave32: false,
            narrow_waves: false,
            uav_size_level0: level0,
            view_marks: false,
            write_marks: Default::default(),
            bounds_proof: Default::default(),
        })
        .expect("translates");
        HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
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

    #[test]
    fn a_writable_textures_size_read_out_of_its_descriptor_on_every_gpu() {
        let _one = super::super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let hosts = Host::each_hardware();
        if hosts.is_empty() {
            eprintln!("no SM 6.6 hardware device; skipped");
        }
        let views = [View::TextureUav(37, 21), View::RawUav(64)];
        for (adapter, host) in &hosts {
            for level0 in [false, true] {
                let s = shader(level0);
                let (root, pso) = host.compute_pipeline(&s).expect("pipeline");
                let ud = vec![0u32; s.user_data_dwords().max(1) as usize];
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &views,
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .expect("dispatch");
                let got = [out[1][0], out[1][1]];
                eprintln!("{adapter}: level 0 asked {level0}: width x height {got:?}");
                if level0 {
                    assert_eq!(got, [37, 21], "{adapter}");
                }
            }
        }
    }
}
