//! The halves of each console wave waiting for each other where the group's
//! waves are not together (`lower::pair`), run by the reference interpreter:
//! every thread of a group of several console waves, in host waves of 32,
//! interleaved as the seeds say, stores what the console's wave stores.

use super::bitcode::eval::{Env, Group, run_group};
use super::lower::{self, Lowered};
use super::shc_tests::{PROLOGUE, S_ENDPGM, native, store};
use crate::{io, ir, resource, structure};

const S_AND_SAVEEXEC_S20_VCC: u32 = 0xBE94_246A; // s_and_saveexec_b64 s[20:21], vcc
const S_MOV_EXEC_S20: u32 = 0xBEFE_0414; // s_mov_b64 exec, s[20:21]

/// The lanes `arm` takes: `v0 > n` or `v0 < n`.
#[derive(Clone, Copy, Debug)]
enum Arm {
    Above(u32),
    Below(u32),
}

impl Arm {
    fn words(self) -> [u32; 2] {
        match self {
            Arm::Below(n) => [0x7D88_00FF, n], // v_cmp_gt_u32 vcc, n, v0
            Arm::Above(n) => [0x7D82_00FF, n], // v_cmp_lt_u32 vcc, n, v0
        }
    }

    fn takes(self, l: u32) -> bool {
        match self {
            Arm::Below(n) => l < n,
            Arm::Above(n) => l > n,
        }
    }
}

/// The first console wave (threads below 64) runs a loop of three passes
/// whose latch is an unconditional `s_branch`; the others skip it. In each
/// pass the lanes `arm` takes read the first of them's `v0 + pass` and add
/// it to `v1` (0 at the start), which every thread stores at `32 * thread`.
fn first_in_a_loop_of_one_wave(arm: Arm) -> Vec<u32> {
    let mut body = vec![
        0x801E_811E, // s_add_u32 s30, s30, 1
        0x4A08_001E, // v_add_nc_u32 v4, s30, v0
    ];
    body.extend(arm.words());
    body.extend([
        S_AND_SAVEEXEC_S20_VCC,
        0xBF88_0002, // s_cbranch_execz +2
        0x7E18_0504, // v_readfirstlane_b32 s12, v4
        0x4A02_020C, // v_add_nc_u32 v1, s12, v1
        S_MOV_EXEC_S20,
        0xBF06_831E, // s_cmp_eq_u32 s30, 3
    ]);
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7D88_00FF,
        64,                                    // v_cmp_gt_u32 vcc, 64, v0
        0xBF87_0001,                           // s_cbranch_vccnz -> the loop
        0xBF82_0000 | (body.len() as u32 + 3), // s_branch -> the end
        0xBE9E_0380,                           // s_mov_b32 s30, 0
    ]);
    w.extend(&body);
    w.extend([
        0xBF85_0001, // s_cbranch_scc1 -> the end
        0xBF82_0000 | ((0x1_0000 - (body.len() as u32 + 2)) & 0xFFFF), // s_branch -> the loop
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// The console's `v1` of [`first_in_a_loop_of_one_wave`] in lane `l`.
fn console(l: u32, arm: Arm) -> u32 {
    if l >= 64 || !arm.takes(l) {
        return 0;
    }
    let first = (0..64).find(|&t| arm.takes(t)).expect("a lane takes it");
    (1..=3).map(|pass| pass + first).sum()
}

fn lowered_paired(n: &crate::native::NativeProgram) -> Result<Lowered, crate::ShaderError> {
    let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
    let io = io::raise(&p, n).expect("io::raise");
    let parts = lower::Parts {
        native: n,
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
        halves_exchange: 0,
        depth_bounds: false,
        halves_paired: true,
        bounds_proof: crate::emit::BoundsProof::Off,
        host_wave32: true,
    };
    // The program's own control flow, as a loop lockstep predication would
    // not take leaves it.
    super::lower::NO_PREDICATION.with(|c| c.set(true));
    let l = lower::lower_limited(&parts, None, false, true, false);
    super::lower::NO_PREDICATION.with(|c| c.set(false));
    l
}

/// Every lane stores the console's value, whichever order the waves run in:
/// the first lane of a console wave's lanes above 19 is in the lower half,
/// of those above 40 in the upper half (the lower half has none there), and
/// the other waves run none of it.
#[test]
fn the_halves_of_a_wave_pass_first_lanes_in_a_loop_of_one_wave_in_every_order() {
    let arms = [
        Arm::Above(19),
        Arm::Above(40),
        Arm::Above(10),
        Arm::Below(50),
        Arm::Below(20),
    ];
    let mut failed = Vec::new();
    for arm in arms {
        let words = first_in_a_loop_of_one_wave(arm);
        for threads in [64u32, 96, 128, 256] {
            let n = native(&words, true, threads, 0);
            super::lower::PAIR_WAITS.with(|c| c.set(0));
            let l = match lowered_paired(&n) {
                Ok(l) => l,
                Err(e) => {
                    failed.push(format!("{arm:?} {threads}: refused: {e}"));
                    continue;
                }
            };
            assert!(
                threads <= 64 || super::lower::PAIR_WAITS.with(std::cell::Cell::get) > 0,
                "{arm:?} {threads}: no wait between the halves"
            );
            for seed in 0..6 {
                let run = run_group(
                    &l.module,
                    &Env::default(),
                    &Group {
                        threads: [threads, 1, 1],
                        wave: 32,
                        seed,
                        skip_barriers: false,
                    },
                );
                let run = match run {
                    Ok(r) => r,
                    Err(e) => {
                        failed.push(format!("{arm:?} {threads} seed {seed}: {e}"));
                        continue;
                    }
                };
                for t in 0..threads {
                    let want = console(t, arm);
                    let got = run.out.get(&(32 * t)).copied();
                    if got != Some(want) {
                        failed.push(format!(
                            "{arm:?} {threads} seed {seed} thread {t}: {got:?}, the console stores {want}"
                        ));
                    }
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
