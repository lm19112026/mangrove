//! Offline checks of the halves-exchange variants
//! ([`super::halves_exchange`], `TARPON_SHADER2`): the synthetic wave64
//! programs of `halves_tests` (which only builds on Windows, for its GPU
//! runs) lowered as the established protocol and as each variant, counted
//! (group barriers) and, with the reference interpreter
//! ([`super::bitcode`]'s `interp`), run: the variant must give what the
//! established lowering gives, and the console's values.
//!
//! The program builders are copies of `halves_tests`'s; the census at the end
//! (`SHC_PROGRAMS`, `SHC_OUT`) works over title containers kept outside the
//! repository.

use super::lower;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

pub(super) const S_ENDPGM: u32 = 0xBF81_0000;

const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)

/// `s[40:43]`: the raw UAV at table dword 16 (s0 is the table's address).
pub(super) const PROLOGUE: [u32; 5] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    S_WAITCNT_LGKM,
];

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
pub(super) const fn store(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

/// Per thread `l` of a group of 64 (one console wave64), eight dwords at
/// `l * 32`: its thread id, `v_mbcnt` of all lanes (its lane), `l ^ 5`
/// through `ds_swizzle` (xor mode, within 32 lanes), `l ^ 9` through
/// `ds_bpermute_b32` (within the half), `0x777` written by `v_writelane` to
/// lane 40 only, whether the constant mask -4 (every lane but 0 and 1; lane
/// 32 is bit 0 of its high dword) has its lane, and `l ^ 1` through DPP
/// (`quad_perm:[1,0,3,2]`).
fn in_halves() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0xD8D4_141F,
        0x0200_0000, // ds_swizzle_b32 v2, v0 offset:swizzle(BITMASK_PERM xor 5)
        0x3A08_0089, // v_xor_b32 v4, 9, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xDACC_0000,
        0x0300_0004, // ds_bpermute_b32 v3, v4, v0
        0xBE88_03FF,
        0x0000_0777, // s_mov_b32 s8, 0x777
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD761_0005,
        0x0001_5008, // v_writelane_b32 v5, s8, 40
        0xBE94_04C4, // s_mov_b64 s[20:21], -4
        0xD501_0006,
        0x0051_0280, // v_cndmask_b32 v6, 0, 1, s[20:21]
        0x7E0E_02FA,
        0xFF00_B100, // v_mov_b32 v7, v0 quad_perm:[1,0,3,2] (DPP)
        S_WAITCNT_LGKM,
    ]);
    for (vdata, slot) in [(0, 0), (1, 1), (2, 2), (3, 3), (5, 4), (6, 5), (7, 6)] {
        w.extend(store(vdata, 4 * slot));
    }
    w.push(S_ENDPGM);
    w
}

pub(super) fn native(words: &[u32], wave64: bool, threads: u32, lds_bytes: u32) -> NativeProgram {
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
    NativeProgram {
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
            range(ResourceType::Srv, 0, 8),
            range(ResourceType::Srv, 8, 4),
            range(ResourceType::Uav, 16, 4),
        ],
        io: StageIo::Cs(ComputeIo {
            // One user-data SGPR; LDS in blocks of 512 bytes (bits 15-23).
            rsrc2: 1 << 1 | lds_bytes.div_ceil(512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// VOP2 opcodes of the operations [`reduction`] takes.
const V_ADD_F32: u32 = 0x03;

/// The console compiler's whole-wave reduction of `v3` (`input`, from the
/// thread id) by the VOP2 operation `op`, with the inline constant `ident`
/// in inactive lanes: within rows of 16 by DPP, across rows by
/// `v_permlanex16`, across the halves by `v_readlane` of lane 32, and read
/// back from lane 0. Per thread, one dword at `l * 32`: its console wave's
/// result.
fn reduction(op: u32, ident: u32, input: u32) -> Vec<u32> {
    let vop2 = |word: u32| word & !(0x3F << 25) | op << 25;
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        input,       // v3 from v0
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0001,
        0x0032_0600 | ident, // v_cndmask_b32 v1, ident, v3, s[12:13]
    ]);
    for control in [0x161, 0x162, 0x164, 0x168] {
        w.extend([
            vop2(0x0602_02FA),
            0xFF00_0001 | control << 8, // op v1, v1, v1 row_xmask
        ]);
    }
    w.extend([
        0xD778_0002,
        0x0201_0101,       // v_permlanex16_b32 v2, v1, 0, 0
        vop2(0x0602_0302), // op v1, v2, v1
        0xD760_000E,
        0x0001_4101,       // v_readlane_b32 s14, v1, 32
        vop2(0x0602_020E), // op v1, s14, v1
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_020F, // v_mov_b32 v1, s15
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// The console compiler's exclusive prefix sum of the thread id over the
/// wave64 (`WavePrefixSum`): inclusive within rows of 16 by DPP, rows
/// joined by `v_readlane` of each row's last lane under EXEC of the rows
/// after it, shifted one lane on (the first lane of each row from the
/// previous row's last), lane 0 the identity. One dword per thread at
/// `l * 32`.
fn exclusive_prefix() -> Vec<u32> {
    const EXEC: u32 = 126;
    let sop1 = |sdst: u32, op: u32, ssrc0: u32| 0xBE80_0000 | sdst << 16 | op << 8 | ssrc0;
    let vop1 = |vdst: u32, src0: u32| 0x7E00_0200 | vdst << 17 | src0;
    let add = |src0: u32| 0x4A02_0200 | src0; // v_add_nc_u32 v1, src0, v1
    let dpp = |ctrl: u32| 0xFF00_0001 | ctrl << 8; // of v1, row and bank masks 0xf
    let readlane = |lane: u32| [0xD760_0002, 0x0000_0101 | (128 + lane) << 9]; // s2, v1
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085,        // v_lshlrev_b32 v16, 5, v0
        sop1(0, 0x25, 193), // s_or_saveexec_b64 s[0:1], -1
        0xD501_0001,
        0x0002_0080, // v_cndmask_b32 v1, 0, v0, s[0:1]
    ]);
    for shift in [1, 2, 4, 8] {
        w.extend([add(0xFA), dpp(0x110 + shift)]); // v_add_nc_u32 v1, v1, v1 row_shr
    }
    // Each row's sum so far into the rows after it.
    for (last, exec_lo, exec_hi) in [
        (15, 0xFFFF_0000, 0),
        (31, 0, 0x0000_FFFF),
        (47, 0, 0xFFFF_0000),
    ] {
        w.extend(readlane(last));
        w.extend([
            sop1(EXEC, 0x03, 255),
            exec_lo,
            sop1(EXEC + 1, 0x03, 255),
            exec_hi,
        ]);
        w.push(add(2)); // v_add_nc_u32 v1, s2, v1
    }
    w.extend([
        sop1(EXEC, 0x04, 193), // s_mov_b64 exec, -1
        vop1(3, 257),          // v_mov_b32 v3, v1
        vop1(3, 0xFA),
        dpp(0x111), // v_mov_b32 v3, v1 row_shr:1
    ]);
    // The first lane of each row from the last of the row before.
    for (last, exec_lo, exec_hi) in [(15, 0x0001_0000, 0), (31, 0, 1), (47, 0, 0x0001_0000)] {
        w.extend(readlane(last));
        w.extend([
            sop1(EXEC, 0x03, 255),
            exec_lo,
            sop1(EXEC + 1, 0x03, 255),
            exec_hi,
        ]);
        w.push(vop1(3, 2)); // v_mov_b32 v3, s2
    }
    w.extend([
        sop1(EXEC, 0x04, 193), // s_mov_b64 exec, -1
        vop1(2, 128),          // v_mov_b32 v2, 0
        sop1(EXEC, 0x04, 194), // s_mov_b64 exec, -2
        vop1(2, 259),          // v_mov_b32 v2, v3
        sop1(EXEC, 0x04, 0),   // s_mov_b64 exec, s[0:1]
    ]);
    w.extend(store(2, 0));
    w.push(S_ENDPGM);
    w
}

/// `s_ff1_i32_b64 s12, exec` at the start: the console wave's first active
/// lane, 0 in every lane.
fn first_active_lane() -> Vec<u32> {
    [
        PROLOGUE.as_slice(),
        &[
            0x3420_0085, // v_lshlrev_b32 v16, 5, v0
            0xBE8C_147E, // s_ff1_i32_b64 s12, exec
            0x7E02_020C, // v_mov_b32 v1, s12
        ],
        &store(1, 0),
        &[S_ENDPGM],
    ]
    .concat()
}

/// The lanes below `limit` (`v_cmp_gt_u32 vcc, limit, v0`) as data: per
/// lane, three dwords at `l * 32`: the console wave's count of them
/// (`s_bcnt1_i32_b64`), their high dword (`vcc_hi`, lanes 32-63), and how
/// many are below the lane (`v_mbcnt` of the mask, as a compaction counts
/// its place).
fn lanes_below(limit: u32) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7D88_00FF,
        limit,       // v_cmp_gt_u32 vcc, limit, v0
        0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
        0x7E02_020C, // v_mov_b32 v1, s12
        0x7E04_026B, // v_mov_b32 v2, vcc_hi
        0xD765_0003,
        0x0001_006A, // v_mbcnt_lo_u32_b32 v3, vcc_lo, 0
        0xD766_0003,
        0x0002_066B, // v_mbcnt_hi_u32_b32 v3, vcc_hi, v3
    ]);
    w.extend(store(1, 0));
    w.extend(store(2, 4));
    w.extend(store(3, 8));
    w.push(S_ENDPGM);
    w
}

/// Per thread `l`, two dwords at `l * 32`: `v_readlane_b32` of the thread
/// id at console lane `k` (a constant) and at lane `s` (in an SGPR).
fn lane_reads(k: u32, s: u32) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD760_000C,
        0x0001_0100 | (128 + k) << 9, // v_readlane_b32 s12, v0, k
        0xBE8D_03FF,
        s, // s_mov_b32 s13, s
        0xD760_000E,
        0x0000_1B00, // v_readlane_b32 s14, v0, s13
        0x7E02_020C, // v_mov_b32 v1, s12
        0x7E04_020E, // v_mov_b32 v2, s14
    ]);
    w.extend(store(1, 0));
    w.extend(store(2, 4));
    w.push(S_ENDPGM);
    w
}

/// `lowered`: the program lowered in halves of 32-lane host waves
/// (D3DMetal's: `narrow_waves`), with the halves-exchange `variant` bits.
pub(super) fn lowered_variant(
    native: &NativeProgram,
    variant: u8,
) -> Result<lower::Lowered, crate::ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    let parts = lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        view_marks: false,
        write_marks: Default::default(),
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        racy_minmax: false,
        bias_as_gradients: false,
        narrow_waves: true,
        uav_size_level0: false,
        halves_rendezvous: true,
        halves_first_meet: false,
        halves_reduce_meet: false,
        halves_wide_meet: false,
        halves_free_flow: false,
        halves_exchange: variant,
        depth_bounds: false,
        halves_paired: false,
        bounds_proof: crate::emit::BoundsProof::Off,
        host_wave32: true,
    };
    lower::lower_limited(&parts, None, false, false, false)
}

/// The options a run under Wine on an M-series host translates with
/// (`tarpon-gpu`'s `runtime_options`), the halves meets as a retry turns
/// them on, and `exchange` bits.
pub(super) fn host_options(exchange: u8) -> super::Options {
    super::Options {
        view_marks: true,
        atomic_locks: true,
        atomic_lock_rounds: true,
        bias_as_gradients: true,
        host_wave32: true,
        narrow_waves: true,
        halves_rendezvous: true,
        halves_first_meet: true,
        halves_reduce_meet: true,
        halves_wide_meet: true,
        halves_exchange: exchange,
        depth_bounds: false,
        ..Default::default()
    }
}

/// Offline census over the title's program containers
/// (`SHC_PROGRAMS=<dir>[:<dir>...]` of `*.bin`, `SHC_OUT=<dir>`; not in the
/// repository): each translated as the established lowering and as each
/// halves-exchange variant; one line per program and variant with the
/// group barriers written, the exchange sites with words of their own and
/// the DXIL's size, and the DXIL as `<out>/v<bits>/<digest>.in` with the
/// `.json` the offline archive probe reads (`tg_size`).
#[test]
#[ignore = "offline census over title programs, outside the repository"]
fn halves_exchange_census() {
    use std::fmt::Write as _;
    let (Some(dirs), Some(out)) = (
        std::env::var_os("SHC_PROGRAMS"),
        std::env::var_os("SHC_OUT"),
    ) else {
        return;
    };
    let out = std::path::PathBuf::from(out);
    let mut files = Vec::new();
    for dir in std::env::split_paths(&dirs) {
        for e in std::fs::read_dir(dir).expect("programs folder").flatten() {
            if e.path().extension().is_some_and(|x| x == "bin") {
                files.push(e.path());
            }
        }
    }
    files.sort();
    let mut seen = std::collections::HashSet::new();
    let mut table = String::from(
        "program\tstage\tthreads\tvariant\tresult\tbarriers\tsites\tdxil_bytes\tdigest\n",
    );
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if !seen.insert(name.clone()) {
            continue;
        }
        let bytes = std::fs::read(&path).expect("program");
        for variant in [0u8, 1, 2, 4, 7, 8, 15, 16, 20] {
            lower::LAST_LOWERED.with(|c| c.set((0, 0)));
            lower::EXCHANGE_LOG.with(|l| l.borrow_mut().clear());
            let made =
                std::panic::catch_unwind(|| super::translate_with(&bytes, host_options(variant)));
            let (barriers, sites) = lower::LAST_LOWERED.with(std::cell::Cell::get);
            if variant == 4 {
                let log = lower::EXCHANGE_LOG.with(|l| l.borrow().clone());
                let mut per: std::collections::BTreeMap<usize, usize> = Default::default();
                for b in &log {
                    *per.entry(*b).or_default() += 1;
                }
                let mut hist: std::collections::BTreeMap<usize, usize> = Default::default();
                for n in per.values() {
                    *hist.entry(*n).or_default() += 1;
                }
                eprintln!(
                    "EXCHANGES {name} total {} ir_blocks {} per-block histogram {hist:?}",
                    log.len(),
                    per.len()
                );
            }
            match made {
                Ok(Ok(h)) => {
                    let digest: String = h.dxil[4..12].iter().map(|b| format!("{b:02x}")).collect();
                    let threads = crate::Container::parse(&bytes)
                        .ok()
                        .and_then(|c| {
                            c.part(crate::FourCC::DXIL)
                                .or(c.part(crate::FourCC::ACCC))
                                .map(|p| p.data)
                        })
                        .and_then(|d| crate::native_programs(d).ok())
                        .and_then(|ps| {
                            ps.into_iter().find_map(|p| match p.io {
                                StageIo::Cs(cs) => Some(cs.threads),
                                _ => None,
                            })
                        });
                    let dir = out.join(format!("v{variant}"));
                    std::fs::create_dir_all(&dir).unwrap();
                    std::fs::write(dir.join(format!("{digest}.in")), &h.dxil).unwrap();
                    if let Some(t) = threads {
                        std::fs::write(
                            dir.join(format!("{digest}.json")),
                            format!("{{\"state\":{{\"tg_size\":[{},{},{}]}}}}", t[0], t[1], t[2]),
                        )
                        .unwrap();
                    }
                    let t = threads.map_or("-".into(), |t| format!("{}x{}x{}", t[0], t[1], t[2]));
                    writeln!(
                        table,
                        "{name}\t{:?}\t{t}\tv{variant}\tok\t{barriers}\t{sites}\t{}\t{digest}",
                        h.stage,
                        h.dxil.len()
                    )
                    .unwrap();
                }
                Ok(Err(e)) => {
                    let why = e.to_string().replace(['\t', '\n'], " ");
                    writeln!(
                        table,
                        "{name}\t-\t-\tv{variant}\trefused: {why}\t0\t0\t0\t-"
                    )
                    .unwrap();
                }
                Err(_) => {
                    writeln!(table, "{name}\t-\t-\tv{variant}\tPANIC\t0\t0\t0\t-").unwrap();
                }
            }
        }
    }
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("census.tsv"), table).unwrap();
}

/// Offline translation at the game's own options (KERNELLAB): what
/// `tarpon-gpu`'s `runtime_options` gives under Wine with the measured
/// switch set (no halves meets unless a refusal asks for them, as
/// `meet_again` does), then the handle-remat variant over it, as
/// `host_shader_with` makes it with `TARPON_HANDLE_REMAT=1`. Environment
/// switches the translator reads itself (`TARPON_SHADER_F16_FMA`,
/// `TARPON_TYPED_AS_RAW`, `TARPON_SHADER_BRANCHES`, ...) apply as in
/// game. `SHC_PROGRAMS=<dir>` of `*.bin`, `SHC_OUT=<dir>`: each program's
/// remat translation as `<out>/<digest>.in` and one line of `game.tsv`
/// (program, base digest, remat digest), so the digest can be compared with
/// the game's pipeline digest (`cs <digest>`).
#[test]
#[ignore = "offline translation of title programs, outside the repository"]
fn game_options_translation() {
    use std::fmt::Write as _;
    let (Some(dir), Some(out)) = (
        std::env::var_os("SHC_PROGRAMS"),
        std::env::var_os("SHC_OUT"),
    ) else {
        return;
    };
    let out = std::path::PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    // Measurement only (EFFICIENCY): `SHC_NO_VIEW_MARKS=1` translates
    // without read and write marks, `SHC_WRITE_MARKS=heap|none` with fewer
    // write marks; the price of the marks on captured inputs, never a
    // program the game runs.
    let write_marks = match std::env::var("SHC_WRITE_MARKS").as_deref() {
        Ok("heap") => super::WriteMarks::HeapOnly,
        Ok("none") => super::WriteMarks::None,
        _ => super::WriteMarks::All,
    };
    let game = super::Options {
        view_marks: std::env::var_os("SHC_NO_VIEW_MARKS").is_none(),
        write_marks,
        atomic_locks: true,
        atomic_lock_rounds: true,
        bias_as_gradients: true,
        halves_rendezvous: true,
        // `SHC_THREAD_LIMITS=1`: a pipeline a dispatch counted in threads
        // needs (`tarpon-gpu`'s `pipeline::thread_limited`).
        thread_limits: std::env::var_os("SHC_THREAD_LIMITS").is_some(),
        // Measurement only: `SHC_HOST_WAVE64=1` translates as for a host
        // of 64-lane waves (no halves: the wave mapping's ceiling, not a
        // program this host runs); `SHC_NO_LITERAL=1` keeps the per-lane
        // translation where whole-wave halves would be the fallback.
        host_wave32: std::env::var_os("SHC_HOST_WAVE64").is_none(),
        narrow_waves: std::env::var_os("SHC_HOST_WAVE64").is_none(),
        disable_literal_halves: std::env::var_os("SHC_NO_LITERAL").is_some(),
        ..Default::default()
    };
    // `SHC_WAVE_MEET=1`: `TARPON_SHADER_WAVE=meet` as `tarpon-gpu`
    // asks for it (free flow with every meet first, then the usual ones).
    let free = super::Options {
        halves_free_flow: true,
        halves_first_meet: true,
        halves_reduce_meet: true,
        halves_wide_meet: true,
        ..game
    };
    let free_first = std::env::var_os("SHC_WAVE_MEET").is_some();
    let attempts = [
        game,
        super::Options {
            halves_first_meet: true,
            ..game
        },
        super::Options {
            halves_first_meet: true,
            halves_reduce_meet: true,
            halves_wide_meet: true,
            ..game
        },
    ];
    // The free flow is tried before the attempt the program starts at.
    let attempts: Vec<_> = if free_first {
        std::iter::once(free).chain(attempts).collect()
    } else {
        attempts.to_vec()
    };
    let digest = |d: &[u8]| -> String { d[4..12].iter().map(|b| format!("{b:02x}")).collect() };
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("programs folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    files.sort();
    let mut table = String::from("program\tattempt\tbase\tremat\n");
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(&path).expect("program");
        super::lower::LAST_WAVE.with(|c| c.borrow_mut().clear());
        // Measurement only: `SHC_NO_PREDICATION=1` lowers without the
        // halves' lockstep predication (exchanges in divergent code then
        // meet or are refused).
        let no_pred = std::env::var_os("SHC_NO_PREDICATION").is_some();
        super::lower::NO_PREDICATION.with(|c| c.set(no_pred));
        let mut done = false;
        // `SHC_FIRST_ATTEMPT=2`: start with every meet on (the census's
        // options; some programs' game translation was made so).
        let first: usize = std::env::var("SHC_FIRST_ATTEMPT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        for (n, o) in attempts
            .iter()
            .enumerate()
            .skip(if free_first { 0 } else { first })
        {
            let base = match std::panic::catch_unwind(|| super::translate_with(&bytes, *o)) {
                Ok(Ok(base)) => base,
                Ok(Err(e)) => {
                    eprintln!("WAVE {name} refused attempt {n}: {e}");
                    continue;
                }
                Err(_) => {
                    eprintln!("WAVE {name} panicked attempt {n}");
                    continue;
                }
            };
            // `SHC_EXTRA_BITS=<n>`: more variant bits over the remat one
            // (`halves_exchange`: 1 exchange, 2 ticket, 4 epoch, 8 legacy).
            let extra: u8 = std::env::var("SHC_EXTRA_BITS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let remat = super::Options {
                halves_exchange: super::halves_exchange::REMAT_HANDLES | extra,
                depth_bounds: false,
                ..*o
            };
            let made = std::panic::catch_unwind(|| super::translate_with(&bytes, remat));
            let chosen = match made {
                Ok(Ok(v))
                    if super::HostShader {
                        dxil: Vec::new(),
                        ..v.clone()
                    } == super::HostShader {
                        dxil: Vec::new(),
                        ..base.clone()
                    } =>
                {
                    v
                }
                _ => base.clone(),
            };
            std::fs::write(
                out.join(format!("{}.in", digest(&chosen.dxil))),
                &chosen.dxil,
            )
            .unwrap();
            // The base translation too (the game's pixel and vertex stages
            // use it where the handle variant is only for compute).
            std::fs::write(out.join(format!("{}.in", digest(&base.dxil))), &base.dxil).unwrap();
            // What scalar-read sinking did (`TARPON_SHADER_REGPRESS` bit 1).
            if super::shader_regpress() & super::REGPRESS_SINK != 0 {
                let sink = super::lower::LAST_SINK.with(|c| c.borrow().clone());
                eprintln!("SINK {name} {sink:?}");
            }
            // How the last lowering mapped the console wave (`lower::LAST_WAVE`).
            let wave = super::lower::LAST_WAVE.with(|c| c.borrow().clone());
            eprintln!("WAVE {name} {wave}");
            writeln!(
                table,
                "{name}\t{n}\t{}\t{}",
                digest(&base.dxil),
                digest(&chosen.dxil)
            )
            .unwrap();
            done = true;
            break;
        }
        if !done {
            writeln!(table, "{name}\trefused\t-\t-").unwrap();
        }
    }
    std::fs::write(out.join("game.tsv"), table).unwrap();
}

/// How many passes [`in_a_loop`] makes.
#[derive(Clone, Copy)]
enum Count {
    /// Two: a count every host wave computes alike.
    Two,
    /// Up to the thread id of the host wave's first lane
    /// (`v_readfirstlane_b32`), at least one: a count the host waves need
    /// not share. Kept for the day the test loop covers it again.
    #[allow(dead_code)]
    FirstLane,
}

/// `body` in a scalar loop (so each lane runs its block more than once),
/// then the scalar `s<result>` stored by every lane.
fn in_a_loop(body: &[u32], result: u32, count: Count) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xBE94_0380, // s_mov_b32 s20, 0
    ]);
    let compare = match count {
        Count::Two => 0xBF0A_8214, // s_cmp_lt_u32 s20, 2
        Count::FirstLane => {
            w.push(0x7E2A_0500); // v_readfirstlane_b32 s21, v0
            0xBF0A_1514 // s_cmp_lt_u32 s20, s21
        }
    };
    w.extend(body);
    let back = -(body.len() as i32 + 3);
    w.extend([
        0x8014_8114,                          // s_add_u32 s20, s20, 1
        compare,                              // s_cmp_lt_u32 s20, <count>
        0xBF85_0000 | (back as u32 & 0xFFFF), // s_cbranch_scc1 (back to the body)
        0x7E02_0200 | result,                 // v_mov_b32 v1, s<result>
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

use super::bitcode::eval::{Env, Group, GroupRun, run_group};

/// The lowered program run on a group of `threads` (one row) in host waves of
/// 32 lanes, the waves in the order `seed` picks.
fn run(l: &lower::Lowered, threads: u32, seed: u64) -> Result<GroupRun, String> {
    run_group(
        &l.module,
        &Env::default(),
        &Group {
            threads: [threads, 1, 1],
            wave: 32,
            seed,
            skip_barriers: false,
        },
    )
}

/// The dword `slot` of console thread `l`'s record (records are 32 bytes).
fn dword(r: &GroupRun, l: u32, slot: u32) -> Option<u32> {
    r.out.get(&(l * 32 + 4 * slot)).copied()
}

/// The programs the checks run: name, words, dwords per record.
fn programs() -> Vec<(&'static str, Vec<u32>, u32)> {
    vec![
        ("in_halves", in_halves(), 7),
        ("sum", reduction(V_ADD_F32, 0x80, 0x7E06_0D00), 1),
        ("prefix", exclusive_prefix(), 1),
        ("first", first_active_lane(), 1),
        ("below", lanes_below(40), 3),
        ("lanes", lane_reads(3, 5), 2),
    ]
}

/// What every variant gives is what the established lowering gives, on
/// every group size and every order the waves run in, with no race on the
/// group-shared words and no deadlock at a barrier.
#[test]
fn halves_exchange_variants_compute_what_the_established_lowering_computes() {
    for (name, words, dwords) in programs() {
        for threads in [64u32, 96, 128, 192] {
            let n = native(&words, true, threads, 0);
            let base = lowered_variant(&n, 0).unwrap_or_else(|e| panic!("{name}: {e}"));
            let want = run(&base, threads, 1).unwrap_or_else(|e| panic!("{name} {threads}: {e}"));
            assert!(
                want.races.is_empty(),
                "{name} {threads} base: {:?}",
                want.races
            );
            assert!(!want.out.is_empty(), "{name} {threads}: nothing stored");
            for variant in [1u8, 2, 3, 4, 5, 7, 8, 16, 20, 31] {
                let l = lowered_variant(&n, variant)
                    .unwrap_or_else(|e| panic!("{name} v{variant}: {e}"));
                assert!(
                    l.barriers <= base.barriers,
                    "{name} {threads} v{variant}: more barriers"
                );
                for seed in 0..6u64 {
                    let got = run(&l, threads, seed)
                        .unwrap_or_else(|e| panic!("{name} {threads} v{variant} seed {seed}: {e}"));
                    assert!(
                        got.races.is_empty(),
                        "{name} {threads} v{variant} seed {seed}: {:?}",
                        got.races
                    );
                    assert_eq!(
                        got.out, want.out,
                        "{name} {threads} v{variant} seed {seed}: output differs ({dwords} dwords a thread)"
                    );
                }
            }
        }
    }
}

/// [`lowered_variant`] with every halves meet on, and with the free-flow
/// halves (`Options::halves_free_flow`, `TARPON_SHADER_WAVE=meet`) where
/// `free`.
fn lowered_meeting(
    native: &NativeProgram,
    free: bool,
) -> Result<lower::Lowered, crate::ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    let parts = lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        view_marks: false,
        write_marks: Default::default(),
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        racy_minmax: false,
        bias_as_gradients: false,
        narrow_waves: true,
        uav_size_level0: false,
        halves_rendezvous: true,
        halves_first_meet: true,
        halves_reduce_meet: true,
        halves_wide_meet: true,
        halves_free_flow: free,
        halves_exchange: 0,
        depth_bounds: false,
        halves_paired: false,
        bounds_proof: crate::emit::BoundsProof::Off,
        host_wave32: true,
    };
    lower::lower_limited(&parts, None, false, false, false)
}

/// The free-flow halves (`TARPON_SHADER_WAVE=meet`) store what the
/// predicated lowering stores, on every group size and every order the
/// host waves run in, with no race on the group-shared words; the program
/// whose ballot sits behind three divergent guards keeps real branches
/// (the predicated form runs its guarded chain in every lane): smaller.
#[test]
fn free_flow_halves_store_what_the_predicated_lowering_stores() {
    let mut free_made = 0;
    for (name, words, dwords) in programs() {
        for threads in [64u32, 96, 128] {
            let n = native(&words, true, threads, 0);
            let base =
                lowered_meeting(&n, false).unwrap_or_else(|e| panic!("{name} {threads}: {e}"));
            let want = run(&base, threads, 1).unwrap_or_else(|e| panic!("{name} {threads}: {e}"));
            assert!(
                want.races.is_empty(),
                "{name} {threads} base: {:?}",
                want.races
            );
            assert!(!want.out.is_empty(), "{name} {threads}: nothing stored");
            let free = match lowered_meeting(&n, true) {
                Ok(l) => l,
                // Refused: the host keeps the predicated translation.
                Err(e) => {
                    println!("{name} {threads}: free flow refused: {e}");
                    continue;
                }
            };
            free_made += 1;
            for seed in 0..8u64 {
                let got = run(&free, threads, seed)
                    .unwrap_or_else(|e| panic!("{name} {threads} free seed {seed}: {e}"));
                assert!(
                    got.races.is_empty(),
                    "{name} {threads} free seed {seed}: {:?}",
                    got.races
                );
                assert_eq!(
                    got.out, want.out,
                    "{name} {threads} free seed {seed}: output differs ({dwords} dwords a thread)"
                );
            }
        }
    }
    assert!(
        free_made >= 12,
        "only {free_made} programs translated in free flow"
    );
    // A ballot behind three divergent guards: the predicated form runs the
    // guarded chain in every lane of the group and meets once; the free
    // flow keeps the branches. (The interpreter runs no meet: a host wave's
    // spin needs the waves to run in lockstep, which it does not model; the
    // GPU tests of `halves_tests` run both forms on hardware.)
    let words = lower::tests::mask_in_predicated_guards();
    for threads in [64u32, 128] {
        let n = native(&words, true, threads, 0);
        let base = lowered_meeting(&n, false).expect("predicated");
        let free = lowered_meeting(&n, true).expect("free flow");
        assert!(
            free.dxil.len() < base.dxil.len(),
            "{threads}: the free flow is not smaller ({} vs {} DXIL bytes)",
            free.dxil.len(),
            base.dxil.len()
        );
    }
}

/// `v_cmp_eq_u32 vcc, 4, v0 >> 1`: lanes 8 and 9 (as `halves_tests`).
const FIRST_LANES_8_9: [u32; 2] = [0x2C06_0081, 0x7D84_0684];
/// `v_cmp_eq_u32 vcc, 20, v0 >> 1`: lanes 40 and 41.
const FIRST_LANES_40_41: [u32; 2] = [0x2C06_0081, 0x7D84_0694];
/// `v_cmp_eq_u32 vcc, 12, v0 & 31`: lanes 12 and 44.
const FIRST_LANES_12_44: [u32; 2] = [0x3606_009F, 0x7D84_068C];
/// `v_cmp_eq_u32 vcc, 8, v0 & 62`: lanes 8 and 9 of every console wave.
const FIRST_WAVE_LANES_8_9: [u32; 2] = [0x3606_00BE, 0x7D84_0688];
/// `v_cmp_eq_u32 vcc, 40, v0 & 62`: lanes 40 and 41 of every console wave.
const FIRST_WAVE_LANES_40_41: [u32; 2] = [0x3606_00BE, 0x7D84_06A8];

/// `halves_tests::readfirstlane_offset_in_branch` with its branch: `s12 =
/// 7`, then in the region `mask` makes (skipped when empty) the first
/// lane's `v0 + 7`; every lane stores `s12` after EXEC is restored.
fn first_lane_in_branch(mask: &[u32], mbcnt: bool) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
    w.push(0x4A08_0087); // v_add_nc_u32 v4, 7, v0
    if mbcnt {
        w.extend([0xD765_0001, 0x0001_00C1]); // v_mbcnt_lo_u32_b32 v1, -1, 0
    }
    w.extend(mask);
    w.extend([
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0xBE8C_0387, // s_mov_b32 s12, 7
        0xBF88_0001, // s_cbranch_execz +1
        0x7E18_0504, // v_readfirstlane_b32 s12, v4
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0x7E04_020C, // v_mov_b32 v2, s12
    ]);
    w.extend(store(2, 0));
    w.push(S_ENDPGM);
    w
}

/// `halves_tests::alike_reads_in_a_region` with `inside` false: two reads
/// of values alike in the region's lanes (1.0 and 2.0), which every lane
/// stores after EXEC is restored.
fn alike_reads_past_a_region(mask: &[u32], mbcnt: bool) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E0C_0280, // v_mov_b32 v6, 0
    ]);
    if mbcnt {
        w.extend([0xD765_0001, 0x0001_00C1]); // v_mbcnt_lo_u32_b32 v1, -1, 0
    }
    w.extend(mask);
    w.extend([
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0xBF88_0005, // s_cbranch_execz (past the region)
        0x7E08_02AA, // v_mov_b32 v4, 42
        0x0608_08F2, // v_add_f32 v4, 1.0, v4
        0x7E18_0504, // v_readfirstlane_b32 s12, v4
        0x060A_08F2, // v_add_f32 v5, 1.0, v4
        0x7E1A_0505, // v_readfirstlane_b32 s13, v5
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0x7E04_020C, // v_mov_b32 v2, s12
        0x7E0C_020D, // v_mov_b32 v6, s13
    ]);
    w.extend(store(2, 0));
    w.extend(store(6, 4));
    w.push(S_ENDPGM);
    w
}

/// The two program families the hardware suite found wrong in free flow
/// (a first-lane read in an EXEC region, its scalar read by lanes past
/// the region) keep the lockstep predication around that region: the free
/// flow translates them and stores what the predicated lowering stores.
#[test]
fn free_flow_keeps_predication_around_divergent_first_lane_reads() {
    let mut cases: Vec<(String, Vec<u32>)> = Vec::new();
    for (label, mask) in [
        ("lower_8_9", &FIRST_LANES_8_9),
        ("upper_40_41", &FIRST_LANES_40_41),
        ("both_12_44", &FIRST_LANES_12_44),
    ] {
        for mbcnt in [false, true] {
            cases.push((
                format!("offset {label} mbcnt={mbcnt}"),
                first_lane_in_branch(mask, mbcnt),
            ));
        }
    }
    for (label, mask) in [
        ("lower_8_9", &FIRST_WAVE_LANES_8_9),
        ("upper_40_41", &FIRST_WAVE_LANES_40_41),
        ("both_12_44", &FIRST_LANES_12_44),
    ] {
        for mbcnt in [false, true] {
            cases.push((
                format!("alike {label} mbcnt={mbcnt}"),
                alike_reads_past_a_region(mask, mbcnt),
            ));
        }
    }
    for (name, words) in cases {
        for threads in [64u32, 128] {
            let n = native(&words, true, threads, 0);
            let base = lowered_meeting(&n, false).unwrap_or_else(|e| panic!("{name}: {e}"));
            let free = lowered_meeting(&n, true).unwrap_or_else(|e| panic!("{name} free: {e}"));
            let want = run(&base, threads, 1).unwrap_or_else(|e| panic!("{name}: {e}"));
            for seed in 0..6u64 {
                let got = run(&free, threads, seed)
                    .unwrap_or_else(|e| panic!("{name} {threads} free seed {seed}: {e}"));
                assert!(got.races.is_empty(), "{name} {threads}: {:?}", got.races);
                assert_eq!(got.out, want.out, "{name} {threads} free seed {seed}");
            }
        }
    }
}

/// `TARPON_SHADER_WAVE` names the free-flow halves with `meet` or `1`.
#[test]
fn the_wave_switch_parses() {
    for (v, on) in [
        (None, false),
        (Some("0"), false),
        (Some("meet"), true),
        (Some(" 1 "), true),
        (Some("agnostic"), false),
    ] {
        assert_eq!(super::parse_shader_wave(v), on, "{v:?}");
    }
}

/// The values the console gives (and the host waves must reproduce): a
/// reduction and an exclusive prefix of the thread id over each console
/// wave64, a ballot's count and its high dword, a lane read across the
/// halves, and the first active lane, in the established lowering and in
/// every variant.
#[test]
fn halves_exchange_variants_give_the_console_values() {
    for threads in [64u32, 96, 128] {
        for variant in [0u8, 1, 2, 3, 4, 7] {
            let at = |words: &[u32]| {
                let l =
                    lowered_variant(&native(words, true, threads, 0), variant).expect("lowered");
                let r = run(&l, threads, 3).expect("run");
                assert!(r.races.is_empty(), "{:?}", r.races);
                r
            };
            let waves = |t: u32| {
                (0..t)
                    .map(|l| (l & !63, l & 63, threads.min((l & !63) + 64)))
                    .collect::<Vec<_>>()
            };
            // Sum of the thread ids of the console wave, as a float.
            let sum = at(&reduction(V_ADD_F32, 0x80, 0x7E06_0D00));
            let prefix = at(&exclusive_prefix());
            let below = at(&lanes_below(40));
            let reads = at(&lane_reads(3, 5));
            let first = at(&first_active_lane());
            for (l, (base, lane, end)) in waves(threads).into_iter().enumerate() {
                let l = l as u32;
                let total: u32 = (base..end).sum();
                assert_eq!(
                    f32::from_bits(dword(&sum, l, 0).unwrap()),
                    total as f32,
                    "sum {threads} v{variant} l{l}"
                );
                let before: u32 = (base..base + lane).sum();
                assert_eq!(
                    dword(&prefix, l, 0),
                    Some(before),
                    "prefix {threads} v{variant} l{l}"
                );
                let count = 40u32.min(threads).min(base + 64).saturating_sub(base);
                assert_eq!(
                    dword(&below, l, 0),
                    Some(count),
                    "ballot count {threads} v{variant} l{l}"
                );
                let high = count.saturating_sub(32);
                let high_mask = if high == 32 {
                    u32::MAX
                } else {
                    (1 << high) - 1
                };
                assert_eq!(
                    dword(&below, l, 1),
                    Some(high_mask),
                    "ballot high {threads} v{variant} l{l}"
                );
                assert_eq!(
                    dword(&reads, l, 0),
                    Some(base + 3),
                    "readlane 3 {threads} v{variant} l{l}"
                );
                assert_eq!(
                    dword(&reads, l, 1),
                    Some(base + 5),
                    "readlane 5 {threads} v{variant} l{l}"
                );
                assert_eq!(
                    dword(&first, l, 0),
                    Some(0),
                    "first lane {threads} v{variant} l{l}"
                );
            }
        }
    }
}

/// What the variants take out: with `SITE_SLOTS` every exchange outside a
/// loop is one barrier, with `NO_TICKET` a group of rows of whole waves has
/// no entry barrier; the counts the tests of the established lowering expect
/// (two a pass) stay as they are with no variant.
#[test]
fn halves_exchange_variants_take_barriers_out() {
    for (name, words, _) in programs() {
        let n = native(&words, true, 128, 0);
        let b: Vec<usize> = [0u8, 1, 2, 4, 7]
            .iter()
            .map(|&v| lowered_variant(&n, v).expect("lowered").barriers)
            .collect();
        assert!(
            b[1..].iter().all(|&x| x <= b[0]) && b[4] <= b[3],
            "{name}: {b:?}"
        );
        println!("{name}: barriers {b:?}");
    }
    // The ticket is one barrier of a program with no exchange.
    let n = native(&in_halves(), true, 128, 0);
    assert_eq!(lowered_variant(&n, 0).unwrap().barriers, 1);
    assert_eq!(lowered_variant(&n, 2).unwrap().barriers, 0);
}

/// The model is not vacuous: with the group barriers taken out, the races the
/// barriers kept apart are found, in the established lowering and in the
/// variants, and the output is no longer the console's.
#[test]
fn the_interpreter_finds_the_races_missing_barriers_leave() {
    let words = reduction(V_ADD_F32, 0x80, 0x7E06_0D00);
    for variant in [0u8, 1, 4, 7] {
        let l = lowered_variant(&native(&words, true, 128, 0), variant).unwrap();
        let r = run_group(
            &l.module,
            &Env::default(),
            &Group {
                threads: [128, 1, 1],
                wave: 32,
                seed: 5,
                skip_barriers: true,
            },
        )
        .expect("runs without barriers");
        assert!(
            !r.races.is_empty(),
            "v{variant}: no race found without barriers"
        );
    }
}

/// Exchanges in a loop (the same site, each pass): the copies alternate,
/// the variants give what the established lowering gives, and found no
/// race; with the alternation broken (a mutation) the race is found.
#[test]
fn exchanges_in_a_loop_alternate_between_two_copies() {
    let sum = reduction(V_ADD_F32, 0x80, 0x7E06_0D00);
    let body = &sum[PROLOGUE.len() + 1..sum.len() - 3];
    for count in [Count::Two] {
        for threads in [64u32, 96, 128, 192] {
            let words = in_a_loop(body, 15, count);
            let n = native(&words, true, threads, 0);
            let base = lowered_variant(&n, 0).expect("base");
            let want = run(&base, threads, 0).expect("base runs");
            assert!(want.races.is_empty(), "{:?}", want.races);
            for variant in [1u8, 4, 5, 7] {
                let l = lowered_variant(&n, variant).expect("variant");
                for seed in 0..8u64 {
                    let got = run(&l, threads, seed).expect("variant runs");
                    assert!(
                        got.races.is_empty(),
                        "{threads} v{variant} seed {seed}: {:?}",
                        got.races
                    );
                    assert_eq!(got.out, want.out, "{threads} v{variant} seed {seed}");
                }
            }
            let epoch = lowered_variant(&n, 4).expect("epoch");
            assert!(
                epoch.barriers < base.barriers,
                "{threads}: {} barriers, base {}",
                epoch.barriers,
                base.barriers
            );
            // The mutation: both passes use the first copy.
            lower::BREAK_EPOCH.with(|b| b.set(true));
            let broken = lowered_variant(&n, 4).expect("broken epoch");
            lower::BREAK_EPOCH.with(|b| b.set(false));
            let found = (0..8u64)
                .any(|seed| run(&broken, threads, seed).is_ok_and(|r| !r.races.is_empty()));
            assert!(found, "{threads}: the broken alternation raced nowhere");
        }
    }
}

/// The zero-factor test of `v_mul_legacy_f32` as the `legacy` variant makes
/// it (`|x| < 2^-126`) is the established one (exponent bits 0) on every one
/// of the 2^32 patterns, with and without the host flushing denormals (a
/// flushed denormal reads as 0, which is below the smallest normal too).
#[test]
fn the_legacy_compare_is_the_exponent_test() {
    for bits in 0..=u32::MAX {
        let x = f32::from_bits(bits);
        let exponent_zero = bits & 0x7F80_0000 == 0;
        assert_eq!(x.abs() < f32::MIN_POSITIVE, exponent_zero, "{bits:#x}");
        let flushed = if exponent_zero { 0.0f32 } else { x };
        assert_eq!(
            flushed.abs() < f32::MIN_POSITIVE,
            exponent_zero,
            "flushed {bits:#x}"
        );
    }
}

/// `v_mul_legacy_f32` of two values made from the thread id (denormals,
/// zeros, signs, ordinary numbers): the `legacy` variant gives what the
/// established lowering gives, and what the legacy rule says.
fn legacy_products() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x3402_0094, // v_lshlrev_b32 v1, 20, v0
        0x3404_0098, // v_lshlrev_b32 v2, 24, v0
        0x0E06_0501, // v_mul_legacy_f32 v3, v1, v2
        0x0E0A_0301, // v_mul_legacy_f32 v5, v1, v1
    ]);
    w.extend(store(3, 0));
    w.extend(store(5, 4));
    w.push(S_ENDPGM);
    w
}

#[test]
fn the_legacy_variant_multiplies_as_the_established_lowering_does() {
    let rule = |a: u32, b: u32| {
        let zero = |x: u32| x & 0x7F80_0000 == 0;
        if zero(a) || zero(b) {
            0.0f32
        } else {
            f32::from_bits(a) * f32::from_bits(b)
        }
    };
    let words = legacy_products();
    for threads in [64u32, 128, 192] {
        let n = native(&words, true, threads, 0);
        let base = lowered_variant(&n, 0).expect("base");
        let alt = lowered_variant(&n, 8).expect("legacy");
        let (want, got) = (
            run(&base, threads, 1).expect("base run"),
            run(&alt, threads, 1).expect("alt run"),
        );
        assert_eq!(want.out, got.out, "{threads}");
        for l in 0..threads {
            let (a, b) = (l << 20, l << 24);
            assert_eq!(
                dword(&got, l, 0),
                Some(rule(a, b).to_bits()),
                "{threads} l{l}"
            );
            assert_eq!(
                dword(&got, l, 1),
                Some(rule(a, a).to_bits()),
                "{threads} l{l} square"
            );
        }
    }
}

/// EFFICIENCY census (measurement only): per console program in
/// `SHC_PROGRAMS`, its stage, wave size, VGPR count and instruction counts by
/// class (scalar memory, buffer, image, LDS, flat/global, exports, VALU,
/// SALU, selects, first-lane reads, legacy multiplies), one TSV line each to
/// stdout. Compared with the AIR of the translation, it says which memory
/// operations and registers the translation adds.
#[test]
#[ignore = "census of title programs, outside the repository"]
fn efficiency_program_census() {
    use crate::gfx10::Encoding as E;
    let Some(dir) = std::env::var_os("SHC_PROGRAMS") else {
        return;
    };
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("programs folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    files.sort();
    println!(
        "CENSUS\tprogram\tstage\twave64\tvgprs\tinsts\tsmem\tbuffer\timage\timage_store\tds\tglobal\texport\tvalu\tsalu\tcndmask\treadfirstlane\tmul_legacy\tsgpr_max"
    );
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(&path).expect("program");
        let Ok(c) = crate::Container::parse(&bytes) else {
            continue;
        };
        let Some(part) = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC)) else {
            continue;
        };
        let Ok(programs) = crate::native_programs(part.data) else {
            continue;
        };
        for np in programs {
            let Ok(insts) = crate::gfx10::decode(&np.code) else {
                continue;
            };
            let mut n = [0usize; 12];
            let mut sgpr_max = 0u32;
            for i in &insts {
                let nm = i.name().unwrap_or("");
                match i.encoding {
                    E::Smem => n[0] += 1,
                    E::Mubuf | E::Mtbuf => n[1] += 1,
                    E::Mimg => {
                        n[2] += 1;
                        if nm.contains("store") || nm.contains("atomic") {
                            n[3] += 1;
                        }
                    }
                    E::Ds => n[4] += 1,
                    E::Flat | E::Global | E::Scratch => n[5] += 1,
                    E::Exp => n[6] += 1,
                    E::Vop1 | E::Vop2 | E::Vop3 | E::Vop3p | E::Vopc | E::Vintrp => n[7] += 1,
                    E::Sop1 | E::Sop2 | E::Sopk | E::Sopc | E::Sopp => n[8] += 1,
                }
                if nm.starts_with("v_cndmask") {
                    n[9] += 1;
                }
                if nm.starts_with("v_readfirstlane") || nm.starts_with("v_readlane") {
                    n[10] += 1;
                }
                if nm.contains("legacy") && nm.contains("mul")
                    || nm.contains("fma_legacy")
                    || nm.contains("mac_legacy")
                {
                    n[11] += 1;
                }
                // SALU destination SGPR (bits 16..22 of SOP1/SOP2/SOPK).
                if matches!(i.encoding, E::Sop1 | E::Sop2 | E::Sopk) {
                    let d = (i.words[0] >> 16) & 0x7f;
                    if d < 106 {
                        sgpr_max = sgpr_max.max(d);
                    }
                }
            }
            let line: Vec<String> = n.iter().map(|v| v.to_string()).collect();
            println!(
                "CENSUS\t{name}\t{:?}\t{}\t{}\t{}\t{}\t{sgpr_max}",
                np.stage,
                np.wave64,
                np.vgprs,
                insts.len(),
                line.join("\t")
            );
        }
    }
}
