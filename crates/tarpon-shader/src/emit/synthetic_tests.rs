//! Synthetic GFX10 programs of what the 2020 compiler does not produce,
//! lowered to DXIL, validated by `dxil.dll` when present, and run on the
//! host GPU and WARP. Gathers at a level (`image_gather4_l`, `_l_o`), which
//! DXIL lacks: at level 0 the host's own gather (`image_gather4_lz`) of the
//! same coordinates is the reference on the hardware adapter (RDNA2, as the
//! console): it rounds the exact product of coordinate and size to 1/256 of
//! a texel, half up, which WARP does not. Lane permutes (`ds_bpermute_b32`).

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// Per lane (32, wave32): the record [offset word, u, v, level] at entry 1
/// of the table at s0 (a 2D texture at entry 0, a raw UAV at entry 2); the
/// level converted from an integer (so it is whole). Gathers red at the
/// level, with the offset, and at level 0 (`lz`) into 12 dwords at lane × 48.
fn program(whole: bool) -> Vec<u32> {
    let mut w = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xF408_0502,
        0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        // The culling shaders' sampler: border, transparent black, levels
        // 0-12, linear filters.
        0xB008_01B6, // s_movk_i32 s8, 0x1b6
        0xBE89_03FF,
        0x00C0_0000, // s_mov_b32 s9, 0xc00000
        0xBE8A_03FF,
        0x1850_0000, // s_mov_b32 s10, 0x18500000
        0xBE8B_0380, // s_mov_b32 s11, 0
        0x3420_0084, // v_lshlrev_b32 v16, 4, v0
        0x1628_00B0, // v_mul_u32_u24 v20, 48, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE038_1000,
        0x8005_0C10, // buffer_load_dwordx4 v[12:15], v16, s[20:23], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
    ];
    if whole {
        w.push(0x7E1E_0D0F); // v_cvt_f32_u32 v15, v15
    }
    w.extend([
        0xF110_0108,
        0x0043_040D, // image_gather4_l v[4:7], v[13:15], s[12:19], s[8:11]
        0xF150_0108,
        0x0043_080C, // image_gather4_l_o v[8:11], v[12:15], s[12:19], s[8:11]
        0xF11C_0108,
        0x0043_100D, // image_gather4_lz v[16:19], v[13:14], s[12:19], s[8:11]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_1000,
        0x800A_0414, // buffer_store_dwordx4 v[4:7], v20, s[40:43], 0 offen
        0xE078_1010,
        0x800A_0814, // buffer_store_dwordx4 v[8:11], v20, s[40:43], 0 offen offset:16
        0xE078_1020,
        0x800A_1014, // buffer_store_dwordx4 v[16:19], v20, s[40:43], 0 offen offset:32
        0xBF81_0000, // s_endpgm
    ]);
    w
}

fn build(words: &[u32]) -> Result<HostShader, crate::ShaderError> {
    build_wave(words, false)
}

fn build_wave(words: &[u32], wave64: bool) -> Result<HostShader, crate::ShaderError> {
    let wave = if wave64 { 64 } else { 32 };
    let range = |kind, table_offset_dwords, dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Srv, 8, 4, 16),
            range(ResourceType::Uav, 16, 4, 0),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [wave, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    host_shader(&native)
}

/// The host shader of the compute program `native`.
fn host_shader(native: &NativeProgram) -> Result<HostShader, crate::ShaderError> {
    let lowered = lowered(native)?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        static_samplers: lowered
            .samplers
            .iter()
            .map(|&w| super::StaticSampler::from_words(w))
            .collect(),
        samplers: lowered.samplers,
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
    })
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

/// The first texel of a footprint (see `Lower::gather_first`).
fn first(u: f32, size: u32) -> i64 {
    let u = if u.is_nan() { 0.0 } else { u.clamp(-2.0, 2.0) };
    ((f64::from(u) * f64::from(size) * 512.0).floor() as i64 - 255) >> 9
}

#[test]
fn gathers_at_a_level_match_the_hardware() {
    // 24×16 then 12×8, 6×4, 3×2; red = level × 1000 + y × 32 + x + 1.
    let mut texels = Vec::new();
    for l in 0..4 {
        let (w, h) = (24 >> l, 16 >> l);
        for y in 0..h {
            for x in 0..w {
                texels.push([(l * 1000 + y * 32 + x + 1) as f32, 0.0, 0.0, 1.0]);
            }
        }
    }
    let texel = |l: u32, x: i64, y: i64| -> f32 {
        let (w, h) = (24i64 >> l, 16i64 >> l);
        let skip: i64 = (0..l).map(|k| (24i64 >> k) * (16 >> k)).sum();
        if (0..w).contains(&x) && (0..h).contains(&y) {
            texels[(skip + y * w + x) as usize][0]
        } else {
            0.0
        }
    };
    // Records: lanes 0-15 at level 0 where rounding decides (coordinates
    // whose f32 product with 24 lands on the other side of a texel's
    // threshold than the exact one, ties of 1/512 on the 16 texels of y,
    // NaN, infinities, zeros); lanes 16-31 at other levels and offsets.
    let mut records: Vec<[u32; 4]> = Vec::new();
    let rounded = |u: f32| ((f64::from(u * 24.0) * 512.0).floor() as i64 - 255) >> 9;
    let mut straddling = (1..24).filter_map(|i| {
        let u0 = ((f64::from(i) + 127.5 / 256.0) / 24.0) as f32;
        (-1024i32..1024)
            .map(|d| f32::from_bits(u0.to_bits().wrapping_add_signed(d)))
            .find(|&u| rounded(u) != first(u, 24))
    });
    for k in 0..16 {
        let tie = (f64::from(k - 3) + 0.5 - 1.0 / 512.0) / 16.0;
        let u = match k {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            _ => straddling.next().unwrap(),
        };
        records.push([0, u.to_bits(), (tie as f32).to_bits(), 0]);
    }
    for k in 0..16u32 {
        let level = [1, 2, 3, 7][k as usize % 4];
        let offset = [0x0000, 0x3F01, 0x0302, 0x3E3D][k as usize / 4];
        let (u, v) = (
            (k as f32 * 0.77 + 0.3) / 13.0 - 0.1,
            (k as f32 * 0.41 + 0.2) / 9.0,
        );
        records.push([offset, u.to_bits(), v.to_bits(), level]);
    }
    let input: Vec<u32> = records.iter().flatten().copied().collect();
    let shader = build(&program(true)).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    let views = [
        View::Mipped(24, 16, 4, &texels),
        View::Buffer {
            data: &input,
            stride: Stride::Structured(16),
        },
        View::RawUav(32 * 12),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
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
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        ran += 1;
        // Lanes 0-15: the host's own gather, ours, and the host's own as it
        // would be with u × 24 taken in f32.
        let mut own = Vec::new();
        for (lane, r) in records.iter().enumerate() {
            let got = |k: usize| -> Vec<f32> {
                out[0][lane * 12 + 4 * k..][..4]
                    .iter()
                    .map(|&b| f32::from_bits(b))
                    .collect()
            };
            let [offset, u, v, level] = *r;
            let level = level.min(3);
            let (w, h) = (24 >> level, 16 >> level);
            let at = |ox: i64, oy: i64| {
                let (x, y) = (
                    first(f32::from_bits(u), w) + ox,
                    first(f32::from_bits(v), h) + oy,
                );
                vec![
                    texel(level, x, y + 1),
                    texel(level, x + 1, y + 1),
                    texel(level, x + 1, y),
                    texel(level, x, y),
                ]
            };
            let sext = |b: u32| i64::from((b as i32) << 26 >> 26);
            assert_eq!(got(0), at(0, 0), "{label}: lane {lane}");
            assert_eq!(
                got(1),
                at(sext(offset), sext(offset >> 8)),
                "{label}: lane {lane}, offset"
            );
            if lane < 16 && !warp {
                let u = f32::from_bits(u);
                let x = if u.is_finite() {
                    rounded(u)
                } else {
                    first(u, 24)
                };
                let y = first(f32::from_bits(v), 16);
                let in_f32 = vec![
                    texel(0, x, y + 1),
                    texel(0, x + 1, y + 1),
                    texel(0, x + 1, y),
                    texel(0, x, y),
                ];
                own.push((lane, got(2), got(0), in_f32));
            }
        }
        // WARP's own gather truncates where the hardware rounds. D3DMetal's
        // rounds as the hardware does, but from u × 24 taken in f32, so on
        // the lanes where that product and the exact one fall on either
        // side of a texel's threshold it starts a texel over (docs/macos.md,
        // "Open differences"). Ours follows the console's hardware, so such
        // a host is not compared with it.
        let in_f32 = own.iter().any(|(_, host, ours, _)| host != ours)
            && own.iter().all(|(_, host, _, in_f32)| host == in_f32);
        if in_f32 {
            eprintln!("{label}: the host's own gather takes u × 24 in f32; not compared with ours");
        } else {
            for (lane, host, ours, _) in &own {
                assert_eq!(host, ours, "{label}: lane {lane} against its gather");
            }
        }
    }
    assert!(ran > 0, "no device");
}

#[test]
fn gathers_at_a_level_that_may_be_a_fraction_stop() {
    let Err(crate::ShaderError::Unsupported { what, .. }) = build(&program(false)) else {
        panic!("translated a gather at a level read from memory");
    };
    assert_eq!(what, "a gather at a level that may not be whole");
}

#[test]
fn permutes_read_the_lane_named_and_zero_from_lanes_left_out() {
    // Lanes below 24 run the permute; each reads lane (13 × lane + 5) mod 32
    // (its address in dwords, offset 20 bytes) of 1000 + lane.
    let shader = build(&[
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x1602_00B4, // v_mul_u32_u24 v1, 52, v0
        0x4A04_00FF,
        0x0000_03E8, // v_add_nc_u32 v2, 1000, v0
        0x7E06_02FF,
        0x0000_DEAD, // v_mov_b32 v3, 0xdead
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0x7D88_0098, // v_cmp_gt_u32 vcc_lo, 24, v0
        0xBE94_3C6A, // s_and_saveexec_b32 s20, vcc_lo
        0xDACC_0014,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2 offset:20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0xE070_1000,
        0x800A_0310, // buffer_store_dword v3, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ])
    .expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    let want: Vec<u32> = (0..32)
        .map(|l| match (13 * l + 5) % 32 {
            _ if l >= 24 => 0xDEAD,
            src if src < 24 => 1000 + src,
            _ => 0,
        })
        .collect();
    let views = [
        View::Texture(1, 1, &[[0.0; 4]]),
        View::Buffer {
            data: &[0; 4],
            stride: Stride::Structured(16),
        },
        View::RawUav(32),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        // The program declares the console's wave of 32, which WARP refuses.
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            assert!(warp, "{label}: no pipeline for a wave of 32");
            eprintln!("{label}: no pipeline for a wave of 32; skipped");
            continue;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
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
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        assert_eq!(out[0], want, "{label}");
    }
}

/// Builds, DXIL-validates, and runs a single-wave `ds_bpermute_b32` compute
/// shader (`wave` = 32 or 64) where `body` leaves each lane's result in `v3`.
fn run_permute_cs(wave64: bool, body: &[u32], want: &[u32]) {
    let wave = if wave64 { 64 } else { 32 };
    assert_eq!(want.len(), wave as usize);
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    ];
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000,
        0x800A_0310, // buffer_store_dword v3, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let shader = build_wave(&words, wave64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    let views = [
        View::Texture(1, 1, &[[0.0; 4]]),
        View::Buffer {
            data: &[0; 4],
            stride: Stride::Structured(16),
        },
        View::RawUav(wave),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        // A wave64 program needs 64 lanes in a wave: a 32-lane host (D3DMetal
        // takes WaveSize(64) and runs 32) runs it in halves (`lower::halves`).
        if wave64 && !warp && host.wave32().unwrap_or(false) {
            eprintln!("{label}: waves of 32 lanes at most; skipped");
            continue;
        }
        // Fixed WaveSize pipelines are refused by WARP, and WaveSize(64) by
        // 32-lane hardware adapters.
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            assert!(warp || wave64, "{label}: no pipeline for a wave of 32");
            eprintln!("{label}: no pipeline for a wave of {wave}; skipped");
            continue;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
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
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        assert_eq!(out[0], want, "{label}");
    }
}

#[test]
fn permutes_mask_high_address_bits_and_divergent_branches() {
    // High byte-address bits (0x100) and sub-dword bits (+3) are ignored, so
    // only bits 6:2 select the source lane. Lanes 16..31 skip the permute via
    // `s_cbranch_execz`, so reads from them yield 0 while they keep `v3`.
    let body = [
        0x4A04_00FF,
        0x0000_3000, // v_add_nc_u32 v2, 0x3000, v0
        0x4A06_00FF,
        0xBEEF_0000, // v_add_nc_u32 v3, 0xbeef0000, v0
        0x4A02_0088, // v_add_nc_u32 v1, 8, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x4A02_02FF,
        0x0000_0103, // v_add_nc_u32 v1, 0x103, v1
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE94_3C6A, // s_and_saveexec_b32 s20, vcc_lo
        0xBF88_0002, // s_cbranch_execz +2
        0xDACC_0000,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
    ];
    let want: Vec<u32> = (0..32)
        .map(|l| {
            if l < 8 {
                0x3000 + l + 8
            } else if l < 16 {
                0
            } else {
                0xBEEF_0000 + l
            }
        })
        .collect();
    run_permute_cs(false, &body, &want);
}

#[test]
fn wave64_permutes_stay_within_each_32_lane_half() {
    // RDNA 2 ISA §10.4.4: wave64 permutes lanes 0..31 and 32..63 independently.
    // v1 = ((lane & 31) << 2) + 0x103 with offset:12 exercises both high/low
    // bit masking and wrapping within each 32-lane half (29..31 -> 0..2,
    // 61..63 -> 32..34; lane 32 pulls from lane 35, not lane 3).
    let body = [
        0x4A04_00FF,
        0x0000_4000, // v_add_nc_u32 v2, 0x4000, v0
        0x3602_009F, // v_and_b32 v1, 31, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x4A02_02FF,
        0x0000_0103, // v_add_nc_u32 v1, 0x103, v1
        0xDACC_000C,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2 offset:12
    ];
    let want: Vec<u32> = (0..64)
        .map(|l| 0x4000 + ((l & !31) | ((l + 3) & 31)))
        .collect();
    run_permute_cs(true, &body, &want);
}

#[test]
fn wave64_permutes_check_exec_within_each_half() {
    // Active lanes 0..39 in wave64: lanes 32..39 pull from upper-half lanes
    // 40..47 (inactive -> 0), even though lower-half lanes 8..15 are active;
    // inactive lanes 40..63 preserve 0xcafe0000 + lane.
    let body = [
        0x4A04_00FF,
        0x0000_5000, // v_add_nc_u32 v2, 0x5000, v0
        0x4A06_00FF,
        0xCAFE_0000, // v_add_nc_u32 v3, 0xcafe0000, v0
        0x4A02_0088, // v_add_nc_u32 v1, 8, v0
        0x3602_029F, // v_and_b32 v1, 31, v1
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc
        0xDACC_0000,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
    ];
    let want: Vec<u32> = (0..64)
        .map(|l| {
            if l < 32 {
                0x5000 + ((l + 8) & 31)
            } else if l < 40 {
                0
            } else {
                0xCAFE_0000 + l
            }
        })
        .collect();
    run_permute_cs(true, &body, &want);
}

/// A lane mask joined with data at a uniform loop's header, as the title's
/// wave-uniform BVH walks push lane masks to memory and pop them
/// (`shadowmask:CS_TraceShadowRays_Checkerboard`): the register holds the
/// mask on entry and a number from the back edge, read both as a number and
/// as a mask.
#[test]
fn a_mask_joined_with_data_at_a_uniform_loop_is_its_number() {
    // s6 = lanes below 24, shifted right by 4 and passed through a VGPR in
    // each of two iterations; v4 takes each lane's bit of it on every pass.
    let shader = build(&[
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0x7D88_0098, // v_cmp_gt_u32 vcc_lo, 24, v0
        0x8706_7E6A, // s_and_b32 s6, vcc_lo, exec_lo
        0xBE87_0380, // s_mov_b32 s7, 0
        0xD501_0004,
        0x0019_0280, // header: v_cndmask_b32 v4, 0, 1, s6
        0x9006_8406, // s_lshr_b32 s6, s6, 4
        0x7E0A_0206, // v_mov_b32 v5, s6
        0x7E0C_0505, // v_readfirstlane_b32 s6, v5
        0x8007_8107, // s_add_u32 s7, s7, 1
        0xBF0A_8207, // s_cmp_lt_u32 s7, 2
        0xBF85_FFF8, // s_cbranch_scc1 header
        0x7E06_0206, // v_mov_b32 v3, s6
        0xE070_1000,
        0x800A_0310, // buffer_store_dword v3, v16, s[40:43], 0 offen
        0xE070_1080,
        0x800A_0410, // buffer_store_dword v4, v16, s[40:43], 0 offen offset:128
        0xBF81_0000, // s_endpgm
    ])
    .expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    let views = [
        View::Texture(1, 1, &[[0.0; 4]]),
        View::Buffer {
            data: &[0; 4],
            stride: Stride::Structured(16),
        },
        View::RawUav(64),
    ];
    let mut want = vec![0x00FF_FFFF >> 8; 32];
    want.extend((0..32).map(|lane| u32::from(lane < 20)));
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            assert!(warp, "{label}: no pipeline for a wave of 32");
            eprintln!("{label}: no pipeline for a wave of 32; skipped");
            continue;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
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
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        assert_eq!(out[0], want, "{label}");
    }
}

/// A lane mask a compare makes inside a region the other lanes skip, joined
/// with data in the same register on the skip edge (a reused register): the
/// skipping lanes read 0, their bit of the compare, as on the console. A
/// mask holding lanes outside its edge (the saved EXEC) stays refused.
#[test]
fn a_compare_mask_joined_with_data_on_the_skip_edge_is_0_there() {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBE86_0385, // s_mov_b32 s6, 5
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE88_3C6A, // s_and_saveexec_b32 s8, vcc_lo
        0xBF88_0002, // s_cbranch_execz +2
        0xD4C4_0006,
        0x0002_0088, // v_cmp_gt_u32 s6, 8, v0
        0xBEFE_0308, // s_mov_b32 exec_lo, s8
        0xD501_0003,
        0x0019_0280, // v_cndmask_b32 v3, 0, 1, s6
        0xE070_1000,
        0x800A_0310, // buffer_store_dword v3, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let shader = build(&words).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    let views = [
        View::Texture(1, 1, &[[0.0; 4]]),
        View::Buffer {
            data: &[0; 4],
            stride: Stride::Structured(16),
        },
        View::RawUav(32),
    ];
    let want: Vec<u32> = (0..32).map(|lane| u32::from(lane < 8)).collect();
    {
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let Ok((root, pso)) = host.compute_pipeline(&shader) else {
                assert!(warp, "{label}: no pipeline for a wave of 32");
                eprintln!("{label}: no pipeline for a wave of 32; skipped");
                continue;
            };
            let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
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
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            assert_eq!(out[0], want, "{label}");
        }
    }
    // The saved EXEC instead (every lane): the skipping lanes' bit would be
    // 1 on the console.
    words[10..12].copy_from_slice(&[0xBE86_0308, 0xBF80_0000]); // s_mov_b32 s6, s8; s_nop 0
    let Err(crate::ShaderError::Unsupported { what, .. }) = build(&words) else {
        panic!("a mask holding lanes off its edge joined with data translated");
    };
    assert!(what.contains("lane-mask join"), "{what}");
}

/// An immediate sampler made in an arm that lanes failing a compare skip
/// (`s_cbranch_execz` when none is left) and used after the join, where
/// those lanes' EXEC bits are clear (`resource::tests::
/// a_guarded_access_excludes_dead_lane_edges_at_a_join`): the program
/// translates, and lanes 0-15 sample the texel and store it while the
/// others store nothing. Refused before ("a descriptor neither loaded nor
/// built"), which dropped the program.
#[test]
fn a_sampler_made_in_an_arm_samples_after_the_join() {
    let words: [u32; 22] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x7E04_0D00, // v_cvt_f32_u32 v2, v0
        0x7E06_0302, // v_mov_b32 v3, v2
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
        0xBF88_0004, // s_cbranch_execz -> join (skips 4 dwords)
        0xBE88_0380, // s_mov_b32 s8, 0
        0xBE89_0380, // s_mov_b32 s9, 0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11]
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let text: Vec<String> = crate::gfx10::decode(&code)
        .unwrap()
        .iter()
        .map(|i| i.text(true))
        .collect();
    for want in [
        "s_load_dwordx4 s[40:43], s[4:5]",
        "v_lshlrev_b32 v16, 2, v0",
        "image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11]",
        "buffer_store_dword v12, v16, s[40:43], 0 offen",
    ] {
        assert!(
            text.iter().any(|t| t.contains(want)),
            "{want:?} not in {text:?}"
        );
    }
    let shader = build(&words).expect("lower");
    assert_eq!(shader.static_samplers.len(), 1, "the immediate sampler");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    let views = [
        View::Texture(1, 1, &[[0.75, 0.5, 0.25, 1.0]]),
        View::Buffer {
            data: &[0; 4],
            stride: Stride::Structured(16),
        },
        View::RawUav(32),
    ];
    let want: Vec<u32> = (0..32)
        .map(|lane| if lane < 16 { 0.75f32.to_bits() } else { 0 })
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            assert!(warp, "{label}: no pipeline for a wave of 32");
            eprintln!("{label}: no pipeline for a wave of 32; skipped");
            continue;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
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
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        assert_eq!(out[0], want, "{label}");
        eprintln!("{label}: lanes 0-15 sampled after the join");
    }
}

/// A register array (v3-v14) indexed through M0 in waterfall loops, as
/// `tiled_lighting:CS_PrescalarizeLightLoop` builds its per-tile light
/// masks: each lane's index (clamped to 0-11 by `v_med3_u32`) becomes M0 in
/// the loop pass that handles the lanes holding it; a `v_movrels` reads the
/// lane's array element, a `v_movreld` writes it back with the lane's bit
/// added. Twice, so the second pass reads what the first wrote.
#[test]
fn relative_moves_in_waterfall_loops_reach_each_lane_s_element() {
    let mut w = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    ];
    w.extend((3..15u32).map(|k| 0x7E00_0280 | k << 17)); // v_mov_b32 vk, 0
    w.extend([
        0x2C38_0081, // v_lshrrev_b32 v28, 1, v0
        0xD559_001C,
        0x022D_011C, // v_med3_u32 v28, v28, 0, 11
        0x7E3A_0281, // v_mov_b32 v29, 1
        0x343A_3B00, // v_lshlrev_b32 v29, v0, v29
    ]);
    let pass = [
        0xBEA4_037E, // s_mov_b32 s36, exec_lo
        0x7E4C_051C, // read: v_readfirstlane_b32 s38, v28
        0xD4C2_0006,
        0x0002_3826, // v_cmp_eq_u32 s6, s38, v28
        0xBE86_3C06, // s_and_saveexec_b32 s6, s6
        0xBEFC_0326, // s_mov_b32 m0, s38
        0x7E3E_8703, // v_movrels_b32 v31, v3
        0x897E_067E, // s_xor_b32 exec_lo, exec_lo, s6
        0xBF89_FFF8, // s_cbranch_execnz read
        0xBEFE_0324, // s_mov_b32 exec_lo, s36
        0x383A_3B1F, // v_or_b32 v29, v31, v29
        0x7E4C_051C, // write: v_readfirstlane_b32 s38, v28
        0xD4C2_0006,
        0x0002_3826, // v_cmp_eq_u32 s6, s38, v28
        0xBE86_3C06, // s_and_saveexec_b32 s6, s6
        0xBEFC_0326, // s_mov_b32 m0, s38
        0x7E06_851D, // v_movreld_b32 v3, v29
        0x897E_067E, // s_xor_b32 exec_lo, exec_lo, s6
        0xBF89_FFF8, // s_cbranch_execnz write
        0xBEFE_0324, // s_mov_b32 exec_lo, s36
    ];
    w.extend(pass);
    w.extend([0x7E3A_02FF, 0x8000_0000]); // v_mov_b32 v29, 0x80000000
    w.extend(pass);
    for k in 3..15u32 {
        // buffer_store_dword vk, v16, s[40:43], 0 offen offset:128 * (k - 3)
        w.extend([0xE070_1000 | (128 * (k - 3)), 0x800A_0010 | k << 8]);
    }
    w.push(0xBF81_0000); // s_endpgm
    let shader = build(&w).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    let views = [
        View::Texture(1, 1, &[[0.0; 4]]),
        View::Buffer {
            data: &[0; 4],
            stride: Stride::Structured(16),
        },
        View::RawUav(12 * 32),
    ];
    let want: Vec<u32> = (0..12u32)
        .flat_map(|k| {
            (0..32u32).map(move |lane| {
                if (lane >> 1).min(11) == k {
                    1 << lane | 0x8000_0000
                } else {
                    0
                }
            })
        })
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            assert!(warp, "{label}: no pipeline for a wave of 32");
            eprintln!("{label}: no pipeline for a wave of 32; skipped");
            continue;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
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
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        assert_eq!(out[0], want, "{label}");
    }
}
#[test]
fn ordered_pixel_sections_use_rasterizer_ordered_views() {
    // A pixel program's ordered section (POPS) as the title's compiler
    // writes it: the collision id after the primitive mask (s10, user data
    // ending at s9), a wait loop on the exiting wave id, a read-modify-write
    // of a UAV, the end of the section.
    let code: Vec<u32> = vec![
        0xBE84_0308, // s_mov_b32 s4, s8
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0x9000_9F0A, // s_lshr_b32 s0, s10, 31
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0x8580_807E, // s_cselect_b64 s[0:1], exec, 0
        0x8102_81EF, // s_add_i32 s2, src_pops_exiting_wave_id, 1
        0xBF08_8502, // s_cmp_gt_u32 s2, 5
        0x8582_807E, // s_cselect_b64 s[2:3], exec, 0
        0x8880_0200, // s_or_b64 s[0:1], s[0:1], s[2:3]
        0x87EA_007E, // s_and_b64 vcc, exec, s[0:1]
        0xBF87_0004, // s_cbranch_vccnz +4
        0xBF8E_0001, // s_sleep 1
        0x8100_81EF, // s_add_i32 s0, src_pops_exiting_wave_id, 1
        0xBF0A_8500, // s_cmp_lt_u32 s0, 5
        0xBF84_FFFC, // s_cbranch_scc0 -4
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF000_3F88,
        0x0003_0200, // image_load v[2:5], v[0:1], s[12:19] dmask:0xf dim:2D unorm dlc glc
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x0604_04F2, // v_add_f32 v2, 1.0, v2
        0xF020_1F08,
        0x0003_0200, // image_store v[2:5], v[0:1], s[12:19] dmask:0xf dim:2D unorm
        0xBF90_0007, // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
        0xF800_1890,
        0x0000_0000, // exp null off, off, off, off done vm
        0xBF81_0000, // s_endpgm
    ];
    let native = |db_shader_control| NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 8,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 8,
            slot: 0,
        }],
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control,
            patches: Vec::new(),
        },
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let l = lowered(&native(1 << 16)).expect("lower");
    assert!(l.rovs);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut l.dxil.clone())
            .expect("DXIL validation failed");
    }
    // Without the ordered mode the collision id is no value the host has.
    let Err(crate::ShaderError::Unsupported { what, .. }) = lowered(&native(0)) else {
        panic!("translated a collision id outside an ordered section");
    };
    assert_eq!(what, "a hardware SGPR input");
}

#[test]
fn pops_wait_loop_exits_immediately_for_inactive_lanes() {
    use super::container::SigElement;
    use super::host::Draw;
    use crate::native::{Usage, VsInput};

    let pos_sig = |name: &str, kind: u8, interp: u8| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    };
    let to_host = |native: &NativeProgram, inputs: Vec<SigElement>, outputs: Vec<SigElement>| {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        let io = io::raise(&p, native).expect("io");
        let l = lower::lower(&lower::Parts {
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
            inputs,
            outputs,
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
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = l.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        HostShader {
            stage: native.stage,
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
            view_marks: false,
            half_views: l.half_views,
        }
    };

    // Pass-through full-screen vertex shader (attributes in v4..v7; v0..v3 hold hardware ids).
    let vs_code: [u32; 3] = [
        0xF800_08CF,
        0x0706_0504, // exp pos0, v4, v5, v6, v7 done
        0xBF81_0000, // s_endpgm
    ];
    let vs_native = NativeProgram {
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: vec![VsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xF,
                vgpr: 4,
            }],
            outputs: Vec::new(),
        },
        code: vs_code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let vs = to_host(
        &vs_native,
        vec![pos_sig("POSITION", 0, 0)],
        vec![pos_sig("SV_Position", 3, 4)],
    );

    // Pixel shader with narrowed EXEC before the title's wrap-around POPS
    // wait loop: lanes with SV_Position.x >= 2.0 have EXEC cleared at
    // s_cbranch_vccnz so they fall into the wait loop, then restore EXEC and
    // export the loop iteration count in s12. If the collision id has
    // wave_id == collision_id (0 == 0), wave_id + ~collision_id is 0xffff_ffff
    // so `s_cmp_lt_u32 s5, s0` never holds and the loop runs to LOOP_LIMIT
    // (1 << 20) instead of exiting after one pass.
    let ps_code: [u32; 28] = [
        0xBE8C_0380, // s_mov_b32 s12, 0
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0x7C28_00F4, // v_cmpx_gt_f32 exec, 2.0, v0  (active for x < 2.0)
        0x9382_FF09,
        0x000A_0000, // s_bfe_u32 s2, s9, lit(0x000a0000) (collision id)
        0x9385_FF09,
        0x000A_0010, // s_bfe_u32 s5, s9, lit(0x000a0010) (wave id)
        0xBE84_0702, // s_not_b32 s4, s2
        0x9000_9F09, // s_lshr_b32 s0, s9, 31 (overlap bit)
        0x8105_0405, // s_add_i32 s5, s5, s4
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0x8580_807E, // s_cselect_b64 s[0:1], exec, 0
        0x8102_04EF, // s_add_i32 s2, src_pops_exiting_wave_id, s4
        0xBF08_0502, // s_cmp_gt_u32 s2, s5
        0x8582_807E, // s_cselect_b64 s[2:3], exec, 0
        0x8880_0200, // s_or_b64 s[0:1], s[0:1], s[2:3]
        0x87EA_007E, // s_and_b64 vcc, exec, s[0:1]
        0xBF87_0005, // s_cbranch_vccnz +5
        0xBF8E_FFFF, // s_sleep 0xffff
        0x810C_810C, // s_add_i32 s12, s12, 1
        0x8100_04EF, // s_add_i32 s0, src_pops_exiting_wave_id, s4
        0xBF0A_0005, // s_cmp_lt_u32 s5, s0
        0xBF84_FFFB, // s_cbranch_scc0 -5
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
        0x7E08_0C0C, // v_cvt_f32_u32 v4, s12
        0xF800_180F,
        0x0404_0404, // exp mrt0, v4, v4, v4, v4 done vm
        0xBF81_0000, // s_endpgm
    ];
    let ps_bytes: Vec<u8> = ps_code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_native = NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 1 << 8, // SV_Position.x in v0
            db_shader_control: 1 << 16,
            patches: Vec::new(),
        },
        code: ps_bytes,
    };
    let ps = to_host(
        &ps_native,
        vec![pos_sig("SV_Position", 3, 4)],
        vec![pos_sig("SV_Target", 16, 0)],
    );

    // Wine has no WARP.
    let Ok(host) = Host::new(true) else {
        eprintln!("no WARP device; skipped");
        return;
    };
    let (root, pso) = host.pipeline(&vs, &ps).expect("pipeline");
    let pixels = host
        .draw(
            &root,
            &pso,
            &Draw {
                roots: Vec::new(),
                textures: &[],
                samplers: &[],
                vertices: &[
                    -1.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0,
                ],
                stride: 16,
                size: (4, 1),
                mesh_groups: 0,
            },
        )
        .expect("draw");
    // Active pixels (x < 2.0) skip the wait loop (0 iterations); inactive
    // pixels (x >= 2.0) fall through once and exit immediately (1 iteration),
    // never spinning to LOOP_LIMIT (1 << 20).
    assert_eq!(pixels, vec![[0.0; 4], [0.0; 4], [1.0; 4], [1.0; 4]]);
}

/// A program with an immediate sampler, reached as Tarpon's pipelines reach
/// their resources: root constants (the user data: a table's heap index at
/// s2), a root CBV (its address at s[0:1]) and views of the heap indexed
/// directly (SM 6.6). Per lane it reads (u, v) from the root CBV at
/// lane × 16, samples the 8×4 texture at entry 0 at level 0 with the
/// culling shaders' sampler (linear filters, transparent black border) and
/// stores the texel to lane × 16 of the raw UAV at entry 1. Lanes 0-23 sit
/// halfway between two texels of a row (the mean of the two); lanes 24-31
/// lie outside (the border).
///
/// The sampler is a static one in the root signature. Apple's converter
/// reaches static samplers through a table it appends to the top-level
/// argument buffer after the last root parameter (here after the root CBV),
/// which `tarpon-d3d12` fills; when nothing pointed to it, every lane read
/// zeros (GTA's "the converter put a Table at N").
#[test]
fn a_static_sampler_filters_beside_root_constants_and_a_root_view() {
    let words = [
        0xBE88_0300, // s_mov_b32 s8, s0
        0xBE89_0301, // s_mov_b32 s9, s1
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF,
        0x2100_0FAC, // s_mov_b32 s11, 0x21000fac
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xF408_0502,
        0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
        // The culling shaders' sampler (see `program`).
        0xB018_01B6, // s_movk_i32 s24, 0x1b6
        0xBE99_03FF,
        0x00C0_0000, // s_mov_b32 s25, 0xc00000
        0xBE9A_03FF,
        0x1850_0000, // s_mov_b32 s26, 0x18500000
        0xBE9B_0380, // s_mov_b32 s27, 0
        0x3402_0084, // v_lshlrev_b32 v1, 4, v0
        0xE038_1000,
        0x8002_0C01, // buffer_load_dwordx4 v[12:15], v1, s[8:11], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF09C_0F08,
        0x00C3_040D, // image_sample_lz v[4:7], v[13:14], s[12:19], s[24:27] dmask:0xf
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_1000,
        0x8005_0401, // buffer_store_dwordx4 v[4:7], v1, s[20:23], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let in_table = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 2,
        slot: 2,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 2,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 2,
                user_data: 0,
                slot: 0,
            },
            in_table(ResourceType::Srv, 0, 8),
            in_table(ResourceType::Uav, 8, 4),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect(),
    };
    let shader = host_shader(&native).expect("lower");
    assert_eq!(
        shader.root_cbvs,
        [0],
        "the coordinates come from a root CBV"
    );
    assert_eq!(
        shader.static_samplers.len(),
        1,
        "the sampler is a static one"
    );
    let texel = |x: u32, y: u32| {
        [
            (4 * x + 32 * y) as f32,
            (100 + 4 * x) as f32,
            (200 + 32 * y) as f32,
            1.0,
        ]
    };
    let texels: Vec<[f32; 4]> = (0..4)
        .flat_map(|y| (0..8).map(move |x| texel(x, y)))
        .collect();
    let mut records = Vec::new();
    let mut want = Vec::new();
    for lane in 0..32u32 {
        let (u, v, w) = if lane < 24 {
            let (x, y) = (lane % 6, lane / 6);
            let (a, b) = (texel(x, y), texel(x + 1, y));
            let mean: [f32; 4] = std::array::from_fn(|c| (a[c] + b[c]) / 2.0);
            ((x + 1) as f32 / 8.0, (y as f32 + 0.5) / 4.0, mean)
        } else {
            let u = if lane % 2 == 0 { -0.25 } else { 1.25 };
            (u, 0.375, [0.0; 4])
        };
        records.extend([0, u.to_bits(), v.to_bits(), 0]);
        want.extend(w.map(f32::to_bits));
    }
    let views = [View::Texture(8, 4, &texels), View::RawUav(32 * 4)];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        // The table at heap index 0.
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(ud)),
                        (
                            1,
                            Root::View {
                                srv: false,
                                data: records.clone(),
                            },
                        ),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        for lane in 0..32 {
            let got: Vec<f32> = out[0][lane * 4..][..4]
                .iter()
                .map(|&b| f32::from_bits(b))
                .collect();
            let wanted: Vec<f32> = want[lane * 4..][..4]
                .iter()
                .map(|&b| f32::from_bits(b))
                .collect();
            assert_eq!(got, wanted, "{label}: lane {lane}");
        }
        ran += 1;
    }
    assert!(ran > 0, "no device");
}

/// M3 of the Metal host (#221, `docs/backend.md`): a translated compute
/// program, converted by Apple's Metal Shader Converter (`tarponmsc`) with
/// the root signature the D3D12 host gives it (user data at `b0`, heaps
/// directly indexed), runs on Metal through `winemetal`. Its views sit in a
/// descriptor heap in the converter's layout, at the slots its table names
/// (the user data's table base is 0: entry k is heap slot k). Per lane the
/// 16-byte record at lane × 16 of the buffer at entry 1 is stored at
/// lane × 48 of the raw UAV at entry 2. Skipped where winemetal or
/// tarponmsc is not installed (`tools/macos/install-winemetal.sh`,
/// `tools/macos/build-tarponmsc.sh`).
#[test]
fn a_translated_program_runs_on_metal_with_its_root_signature() {
    use tarpon_metal::{
        CommandBufferStatus, Compute, DescriptorEntry, Msc, STORAGE_SHARED, USAGE_READ,
        USAGE_WRITE, Winemetal, bind,
    };
    use windows::Win32::Graphics::Direct3D12::*;
    let (Some(wm), Some(msc)) = (Winemetal::get(), Msc::get()) else {
        eprintln!("winemetal or tarponmsc is not installed: skipped");
        return;
    };
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0502,
        0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x3420_0084, // v_lshlrev_b32 v16, 4, v0
        0x1628_00B0, // v_mul_u32_u24 v20, 48, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE038_1000,
        0x8005_0C10, // buffer_load_dwordx4 v[12:15], v16, s[20:23], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_1000,
        0x800A_0C14, // buffer_store_dwordx4 v[12:15], v20, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let shader = build(&words).expect("translated");
    let mut params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: super::shader::USER_DATA_SPACE,
                Num32BitValues: shader.user_data_dwords().max(1),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_mut_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null_mut(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description and the parameters it points to outlive the call.
    let converted = unsafe { msc.convert(&shader.dxil, c"main", (&raw const desc).cast()) }
        .expect("converted with the root signature");
    let args = converted.argument_buffer();
    eprintln!(
        "metallib {} bytes, argument buffer {args:?}, threads {:?}",
        converted.metallib.len(),
        converted.threads()
    );
    let device = wm.default_device().expect("a Metal device");
    // SAFETY: a winemetal call on our device.
    let queue = unsafe { (wm.MTLDevice_newCommandQueue)(device, 4) };
    let pso = wm
        .compute_pipeline(device, &converted.metallib, c"main")
        .expect("pipeline");
    let shared = |len: u64| wm.new_buffer(device, len, STORAGE_SHARED).expect("buffer");
    let lanes = 32usize;
    let (srv, srv_gpu, srv_cpu) = shared(16 * lanes as u64);
    let (uav, uav_gpu, uav_cpu) = shared(48 * lanes as u64);
    let records: Vec<[u32; 4]> = (0..lanes as u32)
        .map(|i| [i, i * 3 + 1, i ^ 0x55, 0xdead_0000 | i])
        .collect();
    // SAFETY: CPU memory of live shared buffers of these sizes.
    unsafe {
        std::ptr::copy_nonoverlapping(records.as_ptr().cast::<u8>(), srv_cpu, 16 * lanes);
        std::ptr::write_bytes(uav_cpu, 0, 48 * lanes);
    }
    let heap_entries = [
        DescriptorEntry::default(),
        DescriptorEntry::buffer(srv_gpu, 16 * lanes as u64),
        DescriptorEntry::buffer(uav_gpu, 48 * lanes as u64),
    ];
    let (heap, _, heap_cpu) = shared(size_of_val(&heap_entries) as u64);
    let args_len = args
        .iter()
        .map(|(o, s, _)| o + s)
        .max()
        .unwrap_or(16)
        .max(16);
    let (top, _, top_cpu) = shared(args_len);
    // SAFETY: as above; the user data is all zeros (the table's base is 0).
    unsafe {
        std::ptr::copy_nonoverlapping(
            heap_entries.as_ptr().cast::<u8>(),
            heap_cpu,
            size_of_val(&heap_entries),
        );
        std::ptr::write_bytes(top_cpu, 0, args_len as usize);
    }
    let status = wm.compute(
        queue,
        &Compute {
            pso,
            threads: converted.threads().unwrap_or([32, 1, 1]),
            buffers: &[(bind::RESOURCE_HEAP, heap), (bind::ARGUMENT_BUFFER, top)],
            used: &[(srv, USAGE_READ), (uav, USAGE_READ | USAGE_WRITE)],
            groups: [1, 1, 1],
        },
    );
    assert_eq!(status, CommandBufferStatus::Completed);
    // SAFETY: CPU memory of the live UAV buffer; the GPU work has completed.
    let out = unsafe { std::slice::from_raw_parts(uav_cpu.cast::<u32>(), 12 * lanes) };
    for (lane, record) in records.iter().enumerate() {
        assert_eq!(&out[lane * 12..lane * 12 + 4], record, "lane {lane}");
    }
    // SAFETY: our objects, released once.
    unsafe {
        for h in [pso, srv, uav, heap, top, queue, device] {
            (wm.NSObject_release)(h);
        }
    }
}

#[test]
fn branch_and_phi_compute_survives_local_cse_on_gpu() {
    // A wave32 compute shader with duplicate integer arithmetic in the entry
    // block, a divergent if/else diamond producing phis, and post-merge raw
    // UAV output. Exercises bounded local CSE end-to-end through DXIL,
    // reflection, Metal/D3DMetal, and WARP.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0502,
        0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x3420_0084, // v_lshlrev_b32 v16, 4, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE038_1000,
        0x8005_0C10, // buffer_load_dwordx4 v[12:15], v16, s[20:23], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x4A02_1B0C, // v_add_nc_u32 v1, v12, v13
        0x4A04_1B0C, // v_add_nc_u32 v2, v12, v13 (duplicate int add in entry)
        0x3606_1F0E, // v_and_b32 v3, v14, v15
        0x3808_1F0E, // v_or_b32 v4, v14, v15
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE94_3C6A, // s_and_saveexec_b32 s20, vcc_lo
        0xBF88_0002, // s_cbranch_execz +2
        0x4A02_1D01, // v_add_nc_u32 v1, v1, v14
        0x3804_1F02, // v_or_b32 v2, v2, v15
        0x897E_147E, // s_xor_b32 exec_lo, exec_lo, s20
        0xBF88_0002, // s_cbranch_execz +2
        0x4A02_1F01, // v_add_nc_u32 v1, v1, v15
        0x3604_1D02, // v_and_b32 v2, v2, v14
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x4A06_0303, // v_add_nc_u32 v3, v3, v1
        0x4A08_0504, // v_add_nc_u32 v4, v4, v2
        0xE078_1000,
        0x800A_0110, // buffer_store_dwordx4 v[1:4], v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let shader = build(&words).expect("translated");
    assert!(shader.dxil.starts_with(b"DXBC"));
    assert!(!shader.heap);
    assert!(!shader.heap_writes);
    assert_eq!(shader.user_data_dwords(), 4);
    assert!(shader.root_srvs.is_empty());
    assert!(shader.root_uavs.is_empty());

    let mut input = Vec::with_capacity(32 * 4);
    let mut want = Vec::with_capacity(32 * 4);
    for lane in 0..32u32 {
        let a = match lane {
            0 => 0,
            1 => u32::MAX,
            2 => 0x8000_0000,
            _ => lane.wrapping_mul(0x0101_0101) ^ 0x1357_9BDF,
        };
        let b = lane.wrapping_mul(0x0010_0007).wrapping_add(0xDEAD_0001);
        let c = (lane << 24) | 0x00A5_5A00 | (lane ^ 0x1F);
        let d = !c ^ (lane.wrapping_mul(17));
        input.extend([a, b, c, d]);

        let sum = a.wrapping_add(b);
        let (v1, v2) = if lane < 16 {
            (sum.wrapping_add(c), sum | d)
        } else {
            (sum.wrapping_add(d), sum & c)
        };
        let v3 = (c & d).wrapping_add(v1);
        let v4 = (c | d).wrapping_add(v2);
        want.extend([v1, v2, v3, v4]);
    }
    let views = [
        View::Buffer {
            data: &[0],
            stride: Stride::Raw,
        },
        View::Buffer {
            data: &input,
            stride: Stride::Structured(16),
        },
        View::RawUav(32 * 4),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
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
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        assert_eq!(out[0], want, "{label}: branch+phi output mismatch");
        ran += 1;
    }
    assert!(ran > 0, "no device");
}

/// Scalar `i32` identity folding (`+ 0`, `| 0`) and inverse `i32 <-> f32`
/// bitcast elimination preserve raw bit patterns (`+0`, `-0`, NaN with
/// payload, `±Inf`, and subnormals) on Metal both outside and inside a
/// lane-guarded store.
#[test]
fn scalar_fold_and_inverse_bitcast_preserve_special_float_bits_on_metal() {
    use tarpon_metal::{
        CommandBufferStatus, Compute, DescriptorEntry, Msc, STORAGE_SHARED, USAGE_READ,
        USAGE_WRITE, Winemetal, bind,
    };
    use windows::Win32::Graphics::Direct3D12::*;
    let (Some(wm), Some(msc)) = (Winemetal::get(), Msc::get()) else {
        eprintln!("winemetal or tarponmsc is not installed: skipped");
        return;
    };
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0502,
        0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x3420_0084, // v_lshlrev_b32 v16, 4, v0
        0x1628_00B0, // v_mul_u32_u24 v20, 48, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE038_1000,
        0x8005_0C10, // buffer_load_dwordx4 v[12:15], v16, s[20:23], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        // Exercise i32 identity folding before inverse f32<->i32 bitcast stores:
        0x4A18_1880, // v_add_nc_u32 v12, 0, v12
        0x381A_1A80, // v_or_b32 v13, 0, v13
        // Unguarded store to slot +0:
        0xE078_1000,
        0x800A_0C14, // buffer_store_dwordx4 v[12:15], v20, s[40:43], 0 offen
        // Guarded store (lanes 0..16 only) to slot +16:
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
        0xBE9E_3C6A, // s_and_saveexec_b32 s30, vcc_lo
        0xE078_1010,
        0x800A_0C14, // buffer_store_dwordx4 v[12:15], v20, s[40:43], 0 offen offset:16
        0xBEFE_031E, // s_mov_b32 exec_lo, s30
        0xBF81_0000, // s_endpgm
    ];
    let shader = build(&words).expect("translated");
    let mut params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: super::shader::USER_DATA_SPACE,
                Num32BitValues: shader.user_data_dwords().max(1),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_mut_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null_mut(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description and the parameters it points to outlive the call.
    let converted = unsafe { msc.convert(&shader.dxil, c"main", (&raw const desc).cast()) }
        .expect("converted with the root signature");
    let args = converted.argument_buffer();
    let device = wm.default_device().expect("a Metal device");
    // SAFETY: a winemetal call on our device.
    let queue = unsafe { (wm.MTLDevice_newCommandQueue)(device, 4) };
    let pso = wm
        .compute_pipeline(device, &converted.metallib, c"main")
        .expect("pipeline");
    let shared = |len: u64| wm.new_buffer(device, len, STORAGE_SHARED).expect("buffer");
    let lanes = 32usize;
    let (srv, srv_gpu, srv_cpu) = shared(16 * lanes as u64);
    let (uav, uav_gpu, uav_cpu) = shared(48 * lanes as u64);
    let patterns: [[u32; 4]; 2] = [
        [0x0000_0000, 0x8000_0000, 0x7FC1_2345, 0xFFC0_BEEF], // +0, -0, +qNaN(payload), -qNaN(payload)
        [0x7F80_0000, 0xFF80_0000, 0x0000_0001, 0x8000_0001], // +Inf, -Inf, +subnormal, -subnormal
    ];
    let records: Vec<[u32; 4]> = (0..lanes).map(|i| patterns[i % 2]).collect();
    let sentinel = 0xA5A5_5A5Au32;
    let init = vec![sentinel; 12 * lanes];
    // SAFETY: CPU memory of live shared buffers of these sizes.
    unsafe {
        std::ptr::copy_nonoverlapping(records.as_ptr().cast::<u8>(), srv_cpu, 16 * lanes);
        std::ptr::copy_nonoverlapping(init.as_ptr().cast::<u8>(), uav_cpu, 48 * lanes);
    }
    let heap_entries = [
        DescriptorEntry::default(),
        DescriptorEntry::buffer(srv_gpu, 16 * lanes as u64),
        DescriptorEntry::buffer(uav_gpu, 48 * lanes as u64),
    ];
    let (heap, _, heap_cpu) = shared(size_of_val(&heap_entries) as u64);
    let args_len = args
        .iter()
        .map(|(o, s, _)| o + s)
        .max()
        .unwrap_or(16)
        .max(16);
    let (top, _, top_cpu) = shared(args_len);
    // SAFETY: live shared buffers; user_data table base is 0.
    unsafe {
        std::ptr::copy_nonoverlapping(
            heap_entries.as_ptr().cast::<u8>(),
            heap_cpu,
            size_of_val(&heap_entries),
        );
        std::ptr::write_bytes(top_cpu, 0, args_len as usize);
    }
    let status = wm.compute(
        queue,
        &Compute {
            pso,
            threads: converted.threads().unwrap_or([32, 1, 1]),
            buffers: &[(bind::RESOURCE_HEAP, heap), (bind::ARGUMENT_BUFFER, top)],
            used: &[(srv, USAGE_READ), (uav, USAGE_READ | USAGE_WRITE)],
            groups: [1, 1, 1],
        },
    );
    assert_eq!(status, CommandBufferStatus::Completed);
    // SAFETY: CPU memory of the live UAV buffer; the GPU work has completed.
    let out = unsafe { std::slice::from_raw_parts(uav_cpu.cast::<u32>(), 12 * lanes) };
    for (lane, record) in records.iter().enumerate() {
        assert_eq!(
            &out[lane * 12..lane * 12 + 4],
            record,
            "unguarded special float bits lane {lane}"
        );
        let guarded_want = if lane < 16 { *record } else { [sentinel; 4] };
        assert_eq!(
            &out[lane * 12 + 4..lane * 12 + 8],
            &guarded_want,
            "guarded special float bits lane {lane}"
        );
    }
    // SAFETY: our objects, released once.
    unsafe {
        for h in [pso, srv, uav, heap, top, queue, device] {
            (wm.NSObject_release)(h);
        }
    }
}
