//! End-to-end RTX/D3D12 hardware tests of RDNA2 cross-lane instructions
//! (`DPP16`, `DPP8`/`DPP8FI`, and `ds_swizzle_b32`) under divergent `EXEC`
//! masks, verified against an exact CPU reference model of the AMD RDNA2
//! (GFX10.3) ISA.
//!
//! Covers all control-flow forms produced by [`crate::structure`]:
//! - straight-line `EXEC` narrowing (`v_cmpx_*` without a branch, lowered with
//!   a per-lane `guard`),
//! - branch-structurised divergence (`v_cmp_*` + `s_and_saveexec_b32` +
//!   `s_cbranch_execz`, lowered to a DXIL branch with `guard == None` inside
//!   the taken arm), and
//! - nested divergence (a DXIL branch further narrowed by a per-lane `guard`).

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

use super::container::SigElement;
use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, container, emit, lower, validator};
use crate::dxbc::{Container, FourCC};
use crate::gfx10::{self, Dpp};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u8 = 0x7E;
const VCC_LO: u8 = 0x6A;
const LITERAL: u32 = 0xFF;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_and_saveexec_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x3C << 8 | src0 as u32
}

const fn s_or_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x10u32 << 23) | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn s_cbranch_execz(simm16: i16) -> u32 {
    0xBF88_0000 | (simm16 as u16 as u32)
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn v_add_nc_u32_lit(vdst: u8, lit: u32, vsrc1: u8) -> [u32; 2] {
    [
        (0x25 << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | LITERAL,
        lit,
    ]
}

const fn v_and_b32_imm(vdst: u8, imm: u8, vsrc1: u8) -> u32 {
    (0x1B << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

const fn v_lshlrev_b32_imm(vdst: u8, imm: u8, vsrc1: u8) -> u32 {
    (0x1A << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

const fn v_cmp_eq_u32_imm(imm: u8, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xC2 << 17) | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

const fn v_cmpx_eq_u32_imm(imm: u8, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xD2 << 17) | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

const fn v_cmp_ne_u32_imm(imm: u8, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xC5 << 17) | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

const fn v_cmpx_ne_u32_imm(imm: u8, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xD5 << 17) | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

const fn dpp16_word(
    vsrc0: u8,
    ctrl: u16,
    row_mask: u8,
    bank_mask: u8,
    bound_ctrl: bool,
    fi: bool,
) -> u32 {
    ((row_mask as u32 & 0xF) << 28)
        | ((bank_mask as u32 & 0xF) << 24)
        | ((bound_ctrl as u32) << 19)
        | ((fi as u32) << 18)
        | ((ctrl as u32 & 0x1FF) << 8)
        | vsrc0 as u32
}

const fn dpp8_word(vsrc0: u8, sel: [u8; 8]) -> u32 {
    let mut s = 0u32;
    let mut i = 0;
    while i < 8 {
        s |= (sel[i] as u32 & 7) << (3 * i);
        i += 1;
    }
    (s << 8) | vsrc0 as u32
}

fn encode_dpp16(vdst: u8, vsrc0: u8, vsrc1: Option<u8>, dpp: Dpp) -> [u32; 2] {
    let Dpp::Row {
        ctrl,
        row_mask,
        bank_mask,
        bound_ctrl,
        fi,
    } = dpp
    else {
        panic!("expected Dpp::Row");
    };
    let w0 = match vsrc1 {
        None => 0x7E00_0000 | (vdst as u32) << 17 | (0x01 << 9) | 0xFA,
        Some(v1) => (0x25 << 25) | (vdst as u32) << 17 | (v1 as u32) << 9 | 0xFA,
    };
    [
        w0,
        dpp16_word(vsrc0, ctrl, row_mask, bank_mask, bound_ctrl, fi),
    ]
}

const fn v_mov_b32_dpp8(vdst: u8, vsrc0: u8, sel: [u8; 8], fi: bool) -> [u32; 2] {
    let tag = if fi { 0xEA } else { 0xE9 };
    [
        0x7E00_0000 | (vdst as u32) << 17 | (0x01 << 9) | tag,
        dpp8_word(vsrc0, sel),
    ]
}

const fn v_add_nc_u32_dpp8(vdst: u8, vsrc0: u8, vsrc1: u8, sel: [u8; 8], fi: bool) -> [u32; 2] {
    let tag = if fi { 0xEA } else { 0xE9 };
    [
        (0x25 << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | tag,
        dpp8_word(vsrc0, sel),
    ]
}

const fn ds_swizzle_b32(vdst: u8, vsrc: u8, offset: u16) -> [u32; 2] {
    [
        (0x36 << 26) | (0x35 << 18) | offset as u32,
        (vdst as u32) << 24 | vsrc as u32,
    ]
}

const fn buffer_store_dword_offen(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        (0x38 << 26) | (0x1C << 18) | (1 << 12),
        (0x80 << 24) | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

#[derive(Clone, Copy, Debug)]
enum Divergence {
    /// Full `EXEC = 0xFFFF_FFFF` (no narrowing).
    Full,
    /// Straight-line `v_cmpx_*` narrowing (lowers with a per-lane `guard`).
    Guarded,
    /// `v_cmp_*` + `s_and_saveexec_b32` + `s_cbranch_execz` (lowers to a DXIL
    /// branch with `guard == None` inside the active arm).
    Branched,
    /// Branch on `(lane & 4) == 0` (`0x0F0F_0F0F`), then inside the branch
    /// narrow with `v_cmpx_ne_u32` on `(lane & 3) != 3` (`0x0707_0707`),
    /// exercising active, guard-inactive, branch-inactive, and row-OOB lanes
    /// in a single wave.
    NestedBranchAndGuard,
}

#[derive(Clone, Copy, Debug)]
enum MaskPattern {
    All,
    Even,
    ThreeOfFour,
    Nested0707,
}

impl MaskPattern {
    fn mask(self) -> u32 {
        match self {
            MaskPattern::All => 0xFFFF_FFFF,
            MaskPattern::Even => 0x5555_5555,
            MaskPattern::ThreeOfFour => 0x7777_7777,
            MaskPattern::Nested0707 => 0x0707_0707,
        }
    }
}

fn lane_v1(lane: u32) -> u32 {
    0x1000_0001u32.wrapping_add(lane)
}
fn lane_v2_old(lane: u32) -> u32 {
    0xDEAD_0000u32.wrapping_add(lane)
}
fn lane_v3_rhs(lane: u32) -> u32 {
    0x0001_0000u32.wrapping_add(lane)
}

/// Exact CPU reference model for AMD RDNA2 (GFX10.3) `DPP16` and `DPP8`/`DPP8FI`.
fn ref_dpp(dpp: Dpp, add_rhs: bool, exec: u32) -> [u32; 32] {
    let mut out = [0u32; 32];
    for lane in 0..32u32 {
        let old = lane_v2_old(lane);
        if (exec >> lane) & 1 == 0 {
            out[lane as usize] = old;
            continue;
        }
        let x = match dpp {
            Dpp::Lanes { sel, fi } => {
                let src = (lane & !7) | ((sel >> (3 * (lane & 7))) & 7);
                let src_active = (exec >> src) & 1 != 0;
                if src_active || fi { lane_v1(src) } else { 0 }
            }
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            } => {
                let row_ok = (row_mask >> (lane >> 4 & 3)) & 1 != 0;
                let bank_ok = (bank_mask >> (lane >> 2 & 3)) & 1 != 0;
                if !(row_ok && bank_ok) {
                    out[lane as usize] = old;
                    continue;
                }
                let row = lane & !15;
                let pos = lane & 15;
                let n = u32::from(ctrl & 15);
                let (src, inside) = match ctrl {
                    0..=0xFF => (
                        (lane & !3) | (u32::from(ctrl) >> (2 * (lane & 3)) & 3),
                        true,
                    ),
                    0x101..=0x10F => (lane.wrapping_add(n), pos + n < 16),
                    0x111..=0x11F => (lane.wrapping_sub(n), pos >= n),
                    0x121..=0x12F => (row | (pos.wrapping_sub(n) & 15), true),
                    0x140 => (lane ^ 15, true),
                    0x141 => (lane ^ 7, true),
                    0x150..=0x15F => (row | n, true),
                    0x160..=0x16F => (lane ^ n, true),
                    _ => panic!("unhandled ctrl {ctrl:#x}"),
                };
                let src_active = inside && ((exec >> src) & 1 != 0);
                if inside && (src_active || fi) {
                    lane_v1(src)
                } else if bound_ctrl {
                    0
                } else {
                    out[lane as usize] = old;
                    continue;
                }
            }
        };
        out[lane as usize] = if add_rhs {
            x.wrapping_add(lane_v3_rhs(lane))
        } else {
            x
        };
    }
    out
}

/// Exact CPU reference model for AMD RDNA2 `ds_swizzle_b32`.
fn ref_swizzle(offset: u16, exec: u32) -> [u32; 32] {
    let mut out = [0u32; 32];
    for lane in 0..32u32 {
        let old = lane_v2_old(lane);
        if (exec >> lane) & 1 == 0 {
            out[lane as usize] = old;
            continue;
        }
        let off = u32::from(offset);
        let src = if off & 0x8000 != 0 {
            let pick = (off >> (2 * (lane & 3))) & 3;
            (lane & !3) | pick
        } else {
            let and = (off & 0x1F) | !0x1F;
            let or = (off >> 5) & 0x1F;
            let xor = (off >> 10) & 0x1F;
            ((lane & and) | or) ^ xor
        };
        out[lane as usize] = if (exec >> src) & 1 != 0 {
            lane_v1(src)
        } else {
            0
        };
    }
    out
}

fn build_wave32_cs(pattern: MaskPattern, div: Divergence, op_words: &[u32]) -> HostShader {
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 0x80)); // s1 = 0
    w.extend_from_slice(&s_load_dwordx4(4, 0));
    w.extend_from_slice(&v_add_nc_u32_lit(1, 0x1000_0001, 0));
    w.extend_from_slice(&v_add_nc_u32_lit(2, 0xDEAD_0000, 0));
    w.extend_from_slice(&v_add_nc_u32_lit(3, 0x0001_0000, 0));
    match (pattern, div) {
        (MaskPattern::All, Divergence::Full) => {
            w.extend_from_slice(op_words);
        }
        (MaskPattern::Even, Divergence::Guarded) => {
            w.push(v_and_b32_imm(4, 1, 0));
            w.push(s_mov_b32(12, EXEC_LO));
            w.push(v_cmpx_eq_u32_imm(0, 4));
            w.extend_from_slice(op_words);
            w.push(s_mov_b32(EXEC_LO, 12));
        }
        (MaskPattern::ThreeOfFour, Divergence::Guarded) => {
            w.push(v_and_b32_imm(4, 3, 0));
            w.push(s_mov_b32(12, EXEC_LO));
            w.push(v_cmpx_ne_u32_imm(3, 4));
            w.extend_from_slice(op_words);
            w.push(s_mov_b32(EXEC_LO, 12));
        }
        (MaskPattern::Even, Divergence::Branched) => {
            w.push(v_and_b32_imm(4, 1, 0));
            w.push(v_cmp_eq_u32_imm(0, 4));
            w.push(s_and_saveexec_b32(12, VCC_LO));
            w.push(s_cbranch_execz(op_words.len() as i16));
            w.extend_from_slice(op_words);
            w.push(s_or_b32(EXEC_LO, EXEC_LO, 12));
        }
        (MaskPattern::ThreeOfFour, Divergence::Branched) => {
            w.push(v_and_b32_imm(4, 3, 0));
            w.push(v_cmp_ne_u32_imm(3, 4));
            w.push(s_and_saveexec_b32(12, VCC_LO));
            w.push(s_cbranch_execz(op_words.len() as i16));
            w.extend_from_slice(op_words);
            w.push(s_or_b32(EXEC_LO, EXEC_LO, 12));
        }
        (MaskPattern::Nested0707, Divergence::NestedBranchAndGuard) => {
            // Outer branch: (lane & 4) == 0 -> 0x0F0F_0F0F.
            w.push(v_and_b32_imm(4, 4, 0));
            w.push(v_cmp_eq_u32_imm(0, 4));
            w.push(s_and_saveexec_b32(12, VCC_LO));
            // Body inside branch: 4 scalar/vector 1-dword words + op_words.
            let body_words = 4 + op_words.len() as i16;
            w.push(s_cbranch_execz(body_words));
            // Inner straight-line guard: (lane & 3) != 3 -> 0x0707_0707.
            w.push(v_and_b32_imm(6, 3, 0));
            w.push(s_mov_b32(13, EXEC_LO));
            w.push(v_cmpx_ne_u32_imm(3, 6));
            w.extend_from_slice(op_words);
            w.push(s_mov_b32(EXEC_LO, 13));
            // Restore outer EXEC.
            w.push(s_or_b32(EXEC_LO, EXEC_LO, 12));
        }
        other => panic!("unsupported (pattern, divergence) pair: {other:?}"),
    }
    w.push(v_lshlrev_b32_imm(5, 2, 0));
    w.extend_from_slice(&buffer_store_dword_offen(2, 5, 4));
    w.push(S_ENDPGM);

    let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let decoded = gfx10::decode(&code).expect("decode synthetic RDNA2 program");
    assert_eq!(decoded.last().and_then(|i| i.name()), Some("s_endpgm"));

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [32, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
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
        view_marks: false,
        write_marks: Default::default(),
        bounds_proof: Default::default(),
    })
    .expect("lower");

    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_srv_bytes: lowered.root_srv_bytes,
        memory: lowered.memory,
        memory_writes: lowered.memory_writes,
        memory_stores: lowered.memory_stores,
        view_addresses: lowered.view_addresses,
        heap: lowered.heap,
        heap_writes: lowered.heap_writes,
        heap_index_sources: Vec::new(),
        view_marks: lowered.view_marks,
        half_views: lowered.half_views,
    };

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        let ours = copy[4..20].to_vec();
        v.validate(&mut copy).expect("DXIL validation failed");
        assert_eq!(copy[4..20], ours[..], "container hash mismatch");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

fn wave32_hardware_info(host: &Host) -> Option<String> {
    // SAFETY: plain D3D12/DXGI capability queries on a live device.
    unsafe {
        let mut opts1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut opts1).cast(),
                size_of_val(&opts1) as u32,
            )
            .ok()?;
        if !opts1.WaveOps.as_bool() || opts1.WaveLaneCountMin > 32 || opts1.WaveLaneCountMax < 32 {
            return None;
        }
        let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        let _ = host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        );
        let mut opts7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        let _ = host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS7,
            (&raw mut opts7).cast(),
            size_of_val(&opts7) as u32,
        );
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_8,
        };
        let _ = host.device.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            (&raw mut sm).cast(),
            size_of_val(&sm) as u32,
        );
        let luid = host.device.GetAdapterLuid();
        let mut name = String::from("unknown");
        if let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(luid)
            && let Ok(desc) = adapter.GetDesc1()
        {
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
                || desc.DedicatedVideoMemory == 0
            {
                return None;
            }
            let end = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            name = String::from_utf16_lossy(&desc.Description[..end]);
        }
        Some(format!(
            "{name} | SM={:#x} | Wave={}-{} | RT={:?} | Mesh={:?}",
            sm.HighestShaderModel.0,
            opts1.WaveLaneCountMin,
            opts1.WaveLaneCountMax,
            opts5.RaytracingTier,
            opts7.MeshShaderTier
        ))
    }
}

fn dispatch_wave32(shader: &HostShader) -> Option<(String, [u32; 32])> {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return None;
    };
    let Some(info) = wave32_hardware_info(&host) else {
        eprintln!("hardware device does not support 32-lane waves; skipped");
        return None;
    };
    let (root, pso) = host
        .compute_pipeline(shader)
        .unwrap_or_else(|e| panic!("compute_pipeline failed on {info}: {e}"));
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        assert_eq!(u.root, RootType::Table);
        ud[u.index as usize] = 0;
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(32)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed on {info}: {e}"));
    let mut got = [0u32; 32];
    got.copy_from_slice(&out[0][..32]);
    Some((info, got))
}

fn check_cases(suite: &str, items: &[(&str, HostShader, [u32; 32])]) {
    let mut failures = Vec::new();
    let mut passed = 0usize;
    let mut skipped = 0usize;
    for (label, shader, expected) in items {
        let Some((info, got)) = dispatch_wave32(shader) else {
            skipped += 1;
            continue;
        };
        let mut bad = Vec::new();
        for lane in 0..32 {
            if got[lane] != expected[lane] {
                bad.push((lane, got[lane], expected[lane]));
            }
        }
        if bad.is_empty() {
            passed += 1;
            eprintln!("[PASS] {label}");
        } else {
            let (l0, g0, e0) = bad[0];
            eprintln!(
                "[FAIL] {label} ({}/32 lanes wrong, first lane {l0}: got {g0:#010x} want {e0:#010x}) on {info}",
                bad.len()
            );
            failures.push(format!(
                "{label}: {}/32 lanes mismatched (lane {l0}: got {g0:#010x}, expected {e0:#010x})",
                bad.len()
            ));
        }
    }
    eprintln!(
        "[SUMMARY] {suite}: {passed} passed, {} failed, {skipped} skipped",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{suite} had {} failing GPU case(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn cpu_reference_oracle_boundary_checks() {
    // Bank mask disables writes to bank 1 (lanes 4..7), NOT EXEC of lane 4.
    let bm = ref_dpp(
        Dpp::Row {
            ctrl: 0x101,
            row_mask: 0xF,
            bank_mask: 0x5,
            bound_ctrl: false,
            fi: false,
        },
        false,
        0xFFFF_FFFF,
    );
    assert_eq!(
        bm[3],
        lane_v1(4),
        "lane 3 reads active lane 4 in masked bank 1"
    );
    assert_eq!(
        bm[4],
        lane_v2_old(4),
        "bank 1 destination preserves old vdst"
    );
    assert_eq!(
        bm[15],
        lane_v2_old(15),
        "row-OOB with bound_ctrl:0 preserves old vdst"
    );

    // DPP8 (fi:0) substitutes 0 for inactive source; DPP8FI (fi:1) reads it.
    let sel_bits = dpp8_word(0, [1, 0, 3, 2, 5, 4, 7, 6]) >> 8;
    let d8_0 = ref_dpp(
        Dpp::Lanes {
            sel: sel_bits,
            fi: false,
        },
        false,
        0x7777_7777,
    );
    let d8_1 = ref_dpp(
        Dpp::Lanes {
            sel: sel_bits,
            fi: true,
        },
        false,
        0x7777_7777,
    );
    assert_eq!(d8_0[2], 0);
    assert_eq!(d8_1[2], lane_v1(3));
    assert_eq!(d8_0[3], lane_v2_old(3));
    assert_eq!(d8_1[3], lane_v2_old(3));

    // ds_swizzle_b32 returns 0 for inactive source, keeps old vdst on inactive dest.
    let sw = ref_swizzle(0x041F, 0x7777_7777);
    assert_eq!(sw[0], lane_v1(1));
    assert_eq!(sw[2], 0);
    assert_eq!(sw[3], lane_v2_old(3));
}

struct Dpp16Case {
    label: &'static str,
    pattern: MaskPattern,
    div: Divergence,
    dpp: Dpp,
    add_rhs: bool,
}

#[test]
fn dpp16_inactive_source_and_bound_ctrl_match_rdna2_on_gpu() {
    let row = |ctrl, row_mask, bank_mask, bound_ctrl, fi| Dpp::Row {
        ctrl,
        row_mask,
        bank_mask,
        bound_ctrl,
        fi,
    };
    let specs = [
        Dpp16Case {
            label: "dpp16 row_shr:1 bc:1 fi:0 (guarded, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Guarded,
            dpp: row(0x111, 0xF, 0xF, true, false),
            add_rhs: true,
        },
        Dpp16Case {
            label: "dpp16 row_shr:1 bc:1 fi:0 (branched, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Branched,
            dpp: row(0x111, 0xF, 0xF, true, false),
            add_rhs: true,
        },
        Dpp16Case {
            label: "dpp16 row_shr:1 bc:0 fi:0 (guarded, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Guarded,
            dpp: row(0x111, 0xF, 0xF, false, false),
            add_rhs: true,
        },
        Dpp16Case {
            label: "dpp16 row_shr:1 bc:0 fi:0 (branched, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Branched,
            dpp: row(0x111, 0xF, 0xF, false, false),
            add_rhs: true,
        },
        Dpp16Case {
            label: "dpp16 row_shr:1 bc:0 fi:1 (guarded, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Guarded,
            dpp: row(0x111, 0xF, 0xF, false, true),
            add_rhs: true,
        },
        Dpp16Case {
            label: "dpp16 row_shr:1 bc:1 fi:1 (guarded, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Guarded,
            dpp: row(0x111, 0xF, 0xF, true, true),
            add_rhs: true,
        },
        Dpp16Case {
            label: "dpp16 quad_perm:[1,0,3,2] bc:0 fi:0 (guarded, 0x77777777)",
            pattern: MaskPattern::ThreeOfFour,
            div: Divergence::Guarded,
            dpp: row(0xB1, 0xF, 0xF, false, false),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 quad_perm:[1,0,3,2] bc:1 fi:0 (branched, 0x77777777)",
            pattern: MaskPattern::ThreeOfFour,
            div: Divergence::Branched,
            dpp: row(0xB1, 0xF, 0xF, true, false),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 quad_perm:[1,0,3,2] bc:0 fi:1 (guarded, 0x77777777)",
            pattern: MaskPattern::ThreeOfFour,
            div: Divergence::Guarded,
            dpp: row(0xB1, 0xF, 0xF, false, true),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 row_shl:1 rm:0x1 bm:0x5 bc:1 fi:0 (guarded, 0x77777777)",
            pattern: MaskPattern::ThreeOfFour,
            div: Divergence::Guarded,
            dpp: row(0x101, 0x1, 0x5, true, false),
            add_rhs: true,
        },
        Dpp16Case {
            label: "dpp16 row_shl:1 rm:0xF bm:0x5 bc:0 fi:0 (full EXEC: bank_mask does not deactivate source)",
            pattern: MaskPattern::All,
            div: Divergence::Full,
            dpp: row(0x101, 0xF, 0x5, false, false),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 row_ror:1 bc:0 fi:0 (guarded, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Guarded,
            dpp: row(0x121, 0xF, 0xF, false, false),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 row_share:3 bc:1 fi:0 (guarded, 0x77777777)",
            pattern: MaskPattern::ThreeOfFour,
            div: Divergence::Guarded,
            dpp: row(0x153, 0xF, 0xF, true, false),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 row_xmask:1 bc:0 fi:0 (branched, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Branched,
            dpp: row(0x161, 0xF, 0xF, false, false),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 row_mirror bc:1 fi:0 (guarded, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Guarded,
            dpp: row(0x140, 0xF, 0xF, true, false),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 row_half_mirror bc:0 fi:0 (guarded, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Guarded,
            dpp: row(0x141, 0xF, 0xF, false, false),
            add_rhs: false,
        },
        Dpp16Case {
            label: "dpp16 row_shr:1 bc:0 fi:0 (nested branch+guard, 0x07070707)",
            pattern: MaskPattern::Nested0707,
            div: Divergence::NestedBranchAndGuard,
            dpp: row(0x111, 0xF, 0xF, false, false),
            add_rhs: true,
        },
        Dpp16Case {
            label: "dpp16 row_shl:1 bc:1 fi:0 (nested branch+guard, 0x07070707)",
            pattern: MaskPattern::Nested0707,
            div: Divergence::NestedBranchAndGuard,
            dpp: row(0x101, 0xF, 0xF, true, false),
            add_rhs: true,
        },
    ];

    let items: Vec<_> = specs
        .iter()
        .map(|s| {
            let words = encode_dpp16(2, 1, s.add_rhs.then_some(3), s.dpp);
            (
                s.label,
                build_wave32_cs(s.pattern, s.div, &words),
                ref_dpp(s.dpp, s.add_rhs, s.pattern.mask()),
            )
        })
        .collect();
    check_cases("DPP16", &items);
}

struct Dpp8Case {
    label: &'static str,
    pattern: MaskPattern,
    div: Divergence,
    fi: bool,
    add_rhs: bool,
}

#[test]
fn dpp8_and_dpp8fi_inactive_source_match_rdna2_on_gpu() {
    let sel = [1, 0, 3, 2, 5, 4, 7, 6];
    let sel_bits = dpp8_word(0, sel) >> 8;
    let specs = [
        Dpp8Case {
            label: "dpp8 (0xE9, fi:0) mov (guarded, 0x77777777)",
            pattern: MaskPattern::ThreeOfFour,
            div: Divergence::Guarded,
            fi: false,
            add_rhs: false,
        },
        Dpp8Case {
            label: "dpp8 (0xE9, fi:0) add (branched, 0x77777777)",
            pattern: MaskPattern::ThreeOfFour,
            div: Divergence::Branched,
            fi: false,
            add_rhs: true,
        },
        Dpp8Case {
            label: "dpp8 (0xE9, fi:0) add (nested branch+guard, 0x07070707)",
            pattern: MaskPattern::Nested0707,
            div: Divergence::NestedBranchAndGuard,
            fi: false,
            add_rhs: true,
        },
        Dpp8Case {
            label: "dpp8fi (0xEA, fi:1) mov (guarded, 0x77777777)",
            pattern: MaskPattern::ThreeOfFour,
            div: Divergence::Guarded,
            fi: true,
            add_rhs: false,
        },
        Dpp8Case {
            label: "dpp8fi (0xEA, fi:1) add (guarded, 0x55555555)",
            pattern: MaskPattern::Even,
            div: Divergence::Guarded,
            fi: true,
            add_rhs: true,
        },
    ];

    let items: Vec<_> = specs
        .iter()
        .map(|s| {
            let words = if s.add_rhs {
                v_add_nc_u32_dpp8(2, 1, 3, sel, s.fi)
            } else {
                v_mov_b32_dpp8(2, 1, sel, s.fi)
            };
            (
                s.label,
                build_wave32_cs(s.pattern, s.div, &words),
                ref_dpp(
                    Dpp::Lanes {
                        sel: sel_bits,
                        fi: s.fi,
                    },
                    s.add_rhs,
                    s.pattern.mask(),
                ),
            )
        })
        .collect();
    check_cases("DPP8/DPP8FI", &items);
}

#[test]
fn ds_swizzle_b32_inactive_source_returns_zero_on_gpu() {
    let specs: &[(&str, MaskPattern, Divergence, u16)] = &[
        (
            "ds_swizzle_b32 bitmode SWAP(1) (guarded, 0x55555555)",
            MaskPattern::Even,
            Divergence::Guarded,
            0x041F,
        ),
        (
            "ds_swizzle_b32 bitmode SWAP(1) (branched, 0x55555555)",
            MaskPattern::Even,
            Divergence::Branched,
            0x041F,
        ),
        (
            "ds_swizzle_b32 bitmode SWAP(1) (guarded, 0x77777777)",
            MaskPattern::ThreeOfFour,
            Divergence::Guarded,
            0x041F,
        ),
        (
            "ds_swizzle_b32 quad_perm [3,2,1,0] (guarded, 0x77777777)",
            MaskPattern::ThreeOfFour,
            Divergence::Guarded,
            0x801B,
        ),
        (
            "ds_swizzle_b32 quad_perm [3,2,1,0] (branched, 0x77777777)",
            MaskPattern::ThreeOfFour,
            Divergence::Branched,
            0x801B,
        ),
        (
            "ds_swizzle_b32 bitmode SWAP(1) (nested branch+guard, 0x07070707)",
            MaskPattern::Nested0707,
            Divergence::NestedBranchAndGuard,
            0x041F,
        ),
    ];

    let items: Vec<_> = specs
        .iter()
        .map(|&(label, pattern, div, offset)| {
            (
                label,
                build_wave32_cs(pattern, div, &ds_swizzle_b32(2, 1, offset)),
                ref_swizzle(offset, pattern.mask()),
            )
        })
        .collect();
    check_cases("ds_swizzle_b32", &items);
}

/// The pixel program of [`pixel_quad_swizzle_and_dpp_validate_and_create_pipeline`]
/// with the DPP `quad_perm` control `ctrl` and the quad swizzle `swizzle`,
/// translated and validated, its pipeline made on the hardware and WARP.
fn pixel_quad_program(ctrl: u16, swizzle: u16) -> HostShader {
    // Pixel shader with both unguarded WQM quad_perm (must not depend on
    // waveActiveBallot) and guarded quad ds_swizzle_b32.
    let exp_mrt0 = [
        0xF800_180F, // exp mrt0 v1, v2, v2, v1 done vm (uncompressed)
        0x0102_0201,
    ];
    let mut w = Vec::new();
    // v1 = 1.0 (0x3F80_0000), v2 = 0.5 (0x3F00_0000)
    w.extend_from_slice(&[0x7E02_02FF, 0x3F80_0000]);
    w.extend_from_slice(&[0x7E04_02FF, 0x3F00_0000]);
    // Unguarded WQM quad_perm:[1,0,3,2] (ddx-style quad read).
    w.extend_from_slice(&encode_dpp16(
        1,
        1,
        None,
        Dpp::Row {
            ctrl,
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: true,
            fi: false,
        },
    ));
    // Guarded quad swizzle under narrowed EXEC.
    w.push(s_mov_b32(12, EXEC_LO));
    w.push(v_cmpx_eq_u32_imm(0, 0));
    w.extend_from_slice(&ds_swizzle_b32(2, 1, swizzle));
    w.push(s_mov_b32(EXEC_LO, 12));
    w.extend_from_slice(&exp_mrt0);
    w.push(S_ENDPGM);

    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let osg1 = container::signature(
        &[SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        }],
        false,
    );
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let ps = emit(&c, &native, &p, &st, &io, &res).unwrap();

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut ps.dxil.clone())
            .expect("pixel shader DXIL validation failed");
    }

    // Verify graphics pipeline creation on both hardware RTX 5090D and WARP.
    let vs = super::host::stub_vs(&ps).expect("stub_vs");
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let _ = host
            .pipeline(&vs, &ps)
            .unwrap_or_else(|e| panic!("{label}: graphics pipeline creation failed: {e}"));
    }
    ps
}

#[test]
fn pixel_quad_swizzle_and_dpp_validate_and_create_pipeline() {
    pixel_quad_program(0xB1, 0x80B1);
}

/// `TARPON_SHADER_OPT=quad`: a quad permutation with a constant pattern is
/// one `quadReadLaneAt` or one `quadOp` (counted in
/// `lower::tests::quad_perm_is_one_read_with_the_switch`); here every variant
/// validates and makes its pipeline on the hardware and WARP.
#[test]
fn quad_single_read_validates_and_creates_pipelines() {
    for (ctrl, swizzle) in [
        (0xB1u16, 0x80B1u16),
        (0x4E, 0x804E),
        (0x1B, 0x801B),
        (0x00, 0x8000),
        (0xAA, 0x80AA),
        (0xE4, 0x80E4),
    ] {
        super::shader_opt::with_shader_opt(super::shader_opt::QUAD, || {
            pixel_quad_program(ctrl, swizzle)
        });
    }
}

/// DS `ds_permute_b32 vdst, vaddr, vdata offset:offset` (forward permute).
const fn ds_permute_b32(vdst: u8, vaddr: u8, vdata: u8, offset: u16) -> [u32; 2] {
    [
        (0x36 << 26) | (0xB2 << 18) | offset as u32,
        (vdst as u32) << 24 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// RDNA2 `ds_permute_b32` with each lane's address `4 * lane` and an offset
/// of 4: an active lane sends v1 to lane `(lane + 1) % 32`; an active lane
/// that no active lane sends to gets 0, and an inactive one keeps v2.
fn ref_permute_next(exec: u32) -> [u32; 32] {
    let mut out = [0u32; 32];
    for lane in 0..32u32 {
        let from = (lane + 31) % 32;
        out[lane as usize] = if (exec >> lane) & 1 == 0 {
            lane_v2_old(lane)
        } else if (exec >> from) & 1 != 0 {
            lane_v1(from)
        } else {
            0
        };
    }
    out
}

/// `ds_permute_b32` (ported from trustno1-coder's NVIDIA fork 63e485876)
/// sends each active lane's value forward and leaves 0 where no active lane
/// sends, under each of the suite's lane masks.
#[test]
fn ds_permute_b32_sends_forward_on_gpu() {
    let specs: &[(&str, MaskPattern, Divergence)] = &[
        (
            "ds_permute_b32 (all lanes)",
            MaskPattern::All,
            Divergence::Full,
        ),
        (
            "ds_permute_b32 (guarded, 0x55555555)",
            MaskPattern::Even,
            Divergence::Guarded,
        ),
        (
            "ds_permute_b32 (branched, 0x55555555)",
            MaskPattern::Even,
            Divergence::Branched,
        ),
        (
            "ds_permute_b32 (guarded, 0x77777777)",
            MaskPattern::ThreeOfFour,
            Divergence::Guarded,
        ),
        (
            "ds_permute_b32 (branched, 0x77777777)",
            MaskPattern::ThreeOfFour,
            Divergence::Branched,
        ),
        (
            "ds_permute_b32 (nested branch+guard, 0x07070707)",
            MaskPattern::Nested0707,
            Divergence::NestedBranchAndGuard,
        ),
    ];
    let mut words = vec![v_lshlrev_b32_imm(5, 2, 0)]; // v5 = 4 * lane
    words.extend_from_slice(&ds_permute_b32(2, 5, 1, 4));
    let items: Vec<_> = specs
        .iter()
        .map(|&(label, pattern, div)| {
            (
                label,
                build_wave32_cs(pattern, div, &words),
                ref_permute_next(pattern.mask()),
            )
        })
        .collect();
    check_cases("ds_permute_b32", &items);
}

/// Lowers a synthetic wave32 compute program with explicit threadgroup
/// dimensions, returning both the `dx.op.waveReadLaneAt.i32` count and the
/// compiled `HostShader`.
fn lower_wave32_cs_raw(words: &[u32], threads: [u32; 3]) -> (usize, HostShader) {
    let code: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let decoded = gfx10::decode(&code).expect("decode synthetic RDNA2 program");
    assert_eq!(decoded.last().and_then(|i| i.name()), Some("s_endpgm"));

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads,
        }),
        code,
    };

    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        write_marks: Default::default(),
        bounds_proof: Default::default(),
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
        host_wave32: true,
        view_marks: false,
    })
    .expect("lower");
    let wave_read_lanes = lowered.wave_read_lanes;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_srv_bytes: lowered.root_srv_bytes,
        memory: lowered.memory,
        memory_writes: lowered.memory_writes,
        memory_stores: lowered.memory_stores,
        view_addresses: lowered.view_addresses,
        heap: lowered.heap,
        heap_writes: lowered.heap_writes,
        heap_index_sources: Vec::new(),
        view_marks: lowered.view_marks,
        half_views: lowered.half_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    (wave_read_lanes, shader)
}

/// Builds a wave32 compute shader with optional entry-block `pre_words` (run
/// under full entry `EXEC`) and `op_words` (run under `(pattern, div)`).
fn build_wave32_cs_with(
    pattern: MaskPattern,
    div: Divergence,
    pre_words: &[u32],
    op_words: &[u32],
    threads: [u32; 3],
) -> (usize, HostShader) {
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 0x80)); // s1 = 0
    w.extend_from_slice(&s_load_dwordx4(4, 0));
    w.extend_from_slice(&v_add_nc_u32_lit(1, 0x1000_0001, 0));
    w.extend_from_slice(&v_add_nc_u32_lit(2, 0xDEAD_0000, 0));
    w.extend_from_slice(&v_add_nc_u32_lit(3, 0x0001_0000, 0));
    w.extend_from_slice(pre_words);
    match (pattern, div) {
        (MaskPattern::All, Divergence::Full) => w.extend_from_slice(op_words),
        (MaskPattern::Even, Divergence::Guarded) => {
            w.push(v_and_b32_imm(4, 1, 0));
            w.push(s_mov_b32(12, EXEC_LO));
            w.push(v_cmpx_eq_u32_imm(0, 4));
            w.extend_from_slice(op_words);
            w.push(s_mov_b32(EXEC_LO, 12));
        }
        (MaskPattern::ThreeOfFour, Divergence::Guarded) => {
            w.push(v_and_b32_imm(4, 3, 0));
            w.push(s_mov_b32(12, EXEC_LO));
            w.push(v_cmpx_ne_u32_imm(3, 4));
            w.extend_from_slice(op_words);
            w.push(s_mov_b32(EXEC_LO, 12));
        }
        (MaskPattern::Even, Divergence::Branched) => {
            w.push(v_and_b32_imm(4, 1, 0));
            w.push(v_cmp_eq_u32_imm(0, 4));
            w.push(s_and_saveexec_b32(12, VCC_LO));
            w.push(s_cbranch_execz(op_words.len() as i16));
            w.extend_from_slice(op_words);
            w.push(s_or_b32(EXEC_LO, EXEC_LO, 12));
        }
        (MaskPattern::ThreeOfFour, Divergence::Branched) => {
            w.push(v_and_b32_imm(4, 3, 0));
            w.push(v_cmp_ne_u32_imm(3, 4));
            w.push(s_and_saveexec_b32(12, VCC_LO));
            w.push(s_cbranch_execz(op_words.len() as i16));
            w.extend_from_slice(op_words);
            w.push(s_or_b32(EXEC_LO, EXEC_LO, 12));
        }
        (MaskPattern::Nested0707, Divergence::NestedBranchAndGuard) => {
            w.push(v_and_b32_imm(4, 4, 0));
            w.push(v_cmp_eq_u32_imm(0, 4));
            w.push(s_and_saveexec_b32(12, VCC_LO));
            let body_words = 4 + op_words.len() as i16;
            w.push(s_cbranch_execz(body_words));
            w.push(v_and_b32_imm(6, 3, 0));
            w.push(s_mov_b32(13, EXEC_LO));
            w.push(v_cmpx_ne_u32_imm(3, 6));
            w.extend_from_slice(op_words);
            w.push(s_mov_b32(EXEC_LO, 13));
            w.push(s_or_b32(EXEC_LO, EXEC_LO, 12));
        }
        other => panic!("unsupported (pattern, divergence) pair: {other:?}"),
    }
    w.push(v_lshlrev_b32_imm(5, 2, 0));
    w.extend_from_slice(&buffer_store_dword_offen(2, 5, 4));
    w.push(S_ENDPGM);
    lower_wave32_cs_raw(&w, threads)
}

/// Exact scatter oracle for `ds_permute_b32`: highest active sender wins on
/// collisions, active lanes with no sender receive 0, inactive lanes keep `v2`.
fn ref_permute_scatter(exec: u32, addr_of: impl Fn(u32) -> u32, offset: u32) -> [u32; 32] {
    let mut received = [0u32; 32];
    for src in 0..32u32 {
        if (exec >> src) & 1 != 0 {
            let to = (addr_of(src).wrapping_add(offset) >> 2) & 31;
            received[to as usize] = lane_v1(src);
        }
    }
    let mut out = [0u32; 32];
    for lane in 0..32u32 {
        out[lane as usize] = if (exec >> lane) & 1 == 0 {
            lane_v2_old(lane)
        } else {
            received[lane as usize]
        };
    }
    out
}

#[test]
fn ds_permute_b32_rotation_gathers_in_one_read_and_matches_scatter_on_gpu() {
    let mut gpu_cases: Vec<(&'static str, HostShader, [u32; 32])> = Vec::new();

    // 1) Proven rotations (0, +1, +4, +31, unaligned +1/+31, and entry-computed
    // addr under narrowed/branched EXEC): must emit exactly 1 waveReadLaneAt.
    for &(label, offset) in &[
        ("rot 0 (offset=0)", 0u16),
        ("rot +1 (offset=4)", 4),
        ("rot +4 (offset=16)", 16),
        ("rot +31 (offset=124)", 124),
        ("rot +1 unaligned (offset=5)", 5),
        ("rot +31 unaligned (offset=127)", 127),
    ] {
        let pre = [v_lshlrev_b32_imm(5, 2, 0)]; // v5 = 4 * tid.x in entry block
        let op = ds_permute_b32(2, 5, 1, offset);
        for (pattern, div, expected_reads) in [
            (MaskPattern::All, Divergence::Full, 1usize),
            (MaskPattern::Even, Divergence::Guarded, 1),
            (MaskPattern::ThreeOfFour, Divergence::Branched, 1),
            // Nested `v_cmpx` inside a divergent branch defines EXEC in a
            // non-convergent block: must fall back to the 64-read scatter so
            // backend if-conversion cannot hoist the inner ballot past the
            // outer branch.
            (
                MaskPattern::Nested0707,
                Divergence::NestedBranchAndGuard,
                64,
            ),
        ] {
            let (reads, shader) = build_wave32_cs_with(pattern, div, &pre, &op, [32, 1, 1]);
            assert_eq!(
                reads, expected_reads,
                "{label} ({pattern:?}, {div:?}) waveReadLaneAt count"
            );
            gpu_cases.push((
                label,
                shader,
                ref_permute_scatter(pattern.mask(), |l| l << 2, u32::from(offset)),
            ));
        }
    }

    // Also prove byte-carry `addr = (4 * tid.x) + 3` with `offset = 2` -> delta = +1.
    let mut carry_pre = vec![v_lshlrev_b32_imm(5, 2, 0)];
    carry_pre.extend_from_slice(&v_add_nc_u32_lit(5, 3, 5));
    let carry_op = ds_permute_b32(2, 5, 1, 2);
    let (reads, shader) = build_wave32_cs_with(
        MaskPattern::ThreeOfFour,
        Divergence::Guarded,
        &carry_pre,
        &carry_op,
        [32, 1, 1],
    );
    assert_eq!(reads, 1, "carry byte add should gather in 1 read");
    gpu_cases.push((
        "rot +1 via (4*tid+3)+2",
        shader,
        ref_permute_scatter(MaskPattern::ThreeOfFour.mask(), |l| (l << 2) + 3, 2),
    ));

    // 2) Required fallbacks (must keep full 64-read scatter oracle):
    // 2a) Colliding address: `(tid.x & 15) << 2` -> lanes l and l+16 collide,
    // higher lane wins; lanes 16..31 receive 0.
    let collide_pre = [v_and_b32_imm(5, 15, 0), v_lshlrev_b32_imm(5, 2, 5)];
    let collide_op = ds_permute_b32(2, 5, 1, 4);
    let (reads, shader) = build_wave32_cs_with(
        MaskPattern::ThreeOfFour,
        Divergence::Guarded,
        &collide_pre,
        &collide_op,
        [32, 1, 1],
    );
    assert_eq!(
        reads, 64,
        "colliding address must fall back to 64-read scatter"
    );
    gpu_cases.push((
        "fallback: colliding (tid&15)<<2",
        shader,
        ref_permute_scatter(MaskPattern::ThreeOfFour.mask(), |l| (l & 15) << 2, 4),
    ));

    // 2b) 2D threadgroup [16, 2, 1]: tid.x wraps at 16, must fall back.
    let pre = [v_lshlrev_b32_imm(5, 2, 0)];
    let op = ds_permute_b32(2, 5, 1, 4);
    let (reads_2d, _) =
        build_wave32_cs_with(MaskPattern::All, Divergence::Full, &pre, &op, [16, 2, 1]);
    assert_eq!(reads_2d, 64, "2D group must fall back to 64-read scatter");

    // 2c) Partial wave32 group [24, 1, 1]: must fall back.
    let (reads_partial, _) =
        build_wave32_cs_with(MaskPattern::All, Divergence::Full, &pre, &op, [24, 1, 1]);
    assert_eq!(
        reads_partial, 64,
        "partial wave group must fall back to 64-read scatter"
    );

    // 2d) Producer EXEC narrower than consumer EXEC: v5 initialized to 0 for
    // all lanes, updated to 4*tid.x ONLY for even lanes, then ds_permute runs
    // for ALL lanes (odd lanes still hold v5 = 0 and collide at lane 1!).
    let mut narrow_prod = Vec::new();
    narrow_prod.push(s_mov_b32(1, 0x80)); // s1 = 0
    narrow_prod.extend_from_slice(&s_load_dwordx4(4, 0));
    narrow_prod.extend_from_slice(&v_add_nc_u32_lit(1, 0x1000_0001, 0));
    narrow_prod.extend_from_slice(&v_add_nc_u32_lit(2, 0xDEAD_0000, 0));
    narrow_prod.push(0x7E0A_0280); // v_mov_b32 v5, 0 (all lanes)
    narrow_prod.push(v_and_b32_imm(4, 1, 0));
    narrow_prod.push(s_mov_b32(12, EXEC_LO));
    narrow_prod.push(v_cmpx_eq_u32_imm(0, 4)); // even lanes only
    narrow_prod.push(v_lshlrev_b32_imm(5, 2, 0)); // v5 = 4 * tid.x on even lanes only
    narrow_prod.push(s_mov_b32(EXEC_LO, 12)); // restore all lanes
    narrow_prod.extend_from_slice(&ds_permute_b32(2, 5, 1, 4));
    narrow_prod.push(v_lshlrev_b32_imm(5, 2, 0));
    narrow_prod.extend_from_slice(&buffer_store_dword_offen(2, 5, 4));
    narrow_prod.push(S_ENDPGM);
    let (reads_narrow, shader_narrow) = lower_wave32_cs_raw(&narrow_prod, [32, 1, 1]);
    assert_eq!(
        reads_narrow, 64,
        "narrower producer EXEC must fall back to 64-read scatter"
    );
    gpu_cases.push((
        "fallback: narrowed producer EXEC",
        shader_narrow,
        ref_permute_scatter(
            u32::MAX,
            |l| if l.is_multiple_of(2) { l << 2 } else { 0 },
            4,
        ),
    ));

    check_cases("ds_permute_b32 rotation & fallbacks", &gpu_cases);
}
