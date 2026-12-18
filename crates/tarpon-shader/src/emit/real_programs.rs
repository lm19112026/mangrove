//! Facts and golden checks over the console programs captured from the title
//! (`program-<hash>.bin` containers, kept in the host cache, never in a
//! repository). Every test here reads the folder named by
//! `TARPON_PROGRAM_DUMP`, else `~/Library/Caches/tarpon-bench/program-dump`,
//! and returns at once when it is absent.

use crate::ir::{self, Reg, Value};
use crate::native::{NativeProgram, StageIo};
use std::collections::HashMap;

/// The captured programs (name, bytes), empty when the folder is absent.
pub(super) fn captured() -> Vec<(String, Vec<u8>)> {
    let dir = std::env::var_os("TARPON_PROGRAM_DUMP")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| {
                std::path::PathBuf::from(h).join("Library/Caches/tarpon-bench/program-dump")
            })
        });
    let Some(dir) = dir else { return Vec::new() };
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<(String, Vec<u8>)> = rd
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "bin"))
        .filter_map(|e| {
            Some((
                e.file_name().to_string_lossy().into_owned(),
                std::fs::read(e.path()).ok()?,
            ))
        })
        .collect();
    out.sort();
    out
}

/// The compute program of a title container.
pub(super) fn native_of(bytes: &[u8]) -> Option<NativeProgram> {
    let c = crate::Container::parse(bytes).ok()?;
    let part = c
        .part(crate::FourCC::DXIL)
        .or(c.part(crate::FourCC::ACCC))?;
    crate::native_programs(part.data).ok()?.into_iter().next()
}

/// Per register class: the most values live at once.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Peaks {
    pub vgpr: usize,
    pub sgpr: usize,
    pub masks: usize,
    pub scc: usize,
    pub dead_phis: usize,
    pub phis: usize,
    pub vgpr_phis: usize,
    pub max_vgpr_index: usize,
    pub max_sgpr_index: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    V,
    S,
    Mask,
    Scc,
}

fn class_of(r: Reg) -> Class {
    match r {
        Reg::V(_) => Class::V,
        Reg::Scc => Class::Scc,
        Reg::S(106 | 107 | 126 | 127) => Class::Mask,
        Reg::S(_) => Class::S,
    }
}

/// Live values of the console program (its SSA over register dwords) by
/// class, at the busiest point; and the phis nothing reads.
pub(super) fn peaks(p: &ir::Program, real_vgprs: u8, real_sgprs: u8) -> Peaks {
    let mut class: HashMap<Value, Class> = HashMap::new();
    let mut pk = Peaks::default();
    // Registers read before any write that the hardware did not set up are
    // undefined: the lowering reads them as zero, so they hold nothing.
    let mut undef: std::collections::HashSet<Value> = Default::default();
    for (r, v) in &p.inputs {
        class.insert(*v, class_of(*r));
        let real = match r {
            Reg::V(n) => *n < real_vgprs,
            Reg::S(n) => *n < real_sgprs || *n >= 100,
            Reg::Scc => true,
        };
        if !real {
            undef.insert(*v);
        }
    }
    for b in &p.blocks {
        for ph in &b.phis {
            class.insert(ph.value, class_of(ph.reg));
            pk.phis += 1;
            if matches!(ph.reg, Reg::V(_)) {
                pk.vgpr_phis += 1;
            }
        }
        for i in &b.insts {
            for (r, v) in i.writes.iter().chain(i.reads.iter()) {
                class.entry(*v).or_insert_with(|| class_of(*r));
                match r {
                    Reg::V(n) => pk.max_vgpr_index = pk.max_vgpr_index.max(*n as usize),
                    Reg::S(n) if *n < 100 => pk.max_sgpr_index = pk.max_sgpr_index.max(*n as usize),
                    _ => {}
                }
            }
        }
    }
    let n = p.blocks.len();
    let mut live_in: Vec<std::collections::HashSet<Value>> = vec![Default::default(); n];
    let mut live_out: Vec<std::collections::HashSet<Value>> = vec![Default::default(); n];
    // Phi arguments are live out of the matching predecessor.
    let mut phi_args: Vec<std::collections::HashSet<Value>> = vec![Default::default(); n];
    for (bi, b) in p.blocks.iter().enumerate() {
        for ph in &b.phis {
            for (k, a) in ph.args.iter().enumerate() {
                if let (Some(&pred), false) = (b.preds.get(k), undef.contains(a)) {
                    phi_args[pred].insert(*a);
                }
                let _ = bi;
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n).rev() {
            let b = &p.blocks[bi];
            let mut out: std::collections::HashSet<Value> = phi_args[bi].clone();
            for s in b.exit.successors() {
                let succ = &p.blocks[s];
                let defs: std::collections::HashSet<Value> =
                    succ.phis.iter().map(|x| x.value).collect();
                for v in &live_in[s] {
                    if !defs.contains(v) {
                        out.insert(*v);
                    }
                }
            }
            let mut live = out.clone();
            for i in b.insts.iter().rev() {
                for (_, v) in &i.writes {
                    live.remove(v);
                }
                for (_, v) in &i.reads {
                    if !undef.contains(v) {
                        live.insert(*v);
                    }
                }
            }
            // The block's phis define values at its start; they are live in
            // as themselves (counted as live where read), so remove them from
            // live_in and let their arguments come through the predecessors.
            for ph in &b.phis {
                live.remove(&ph.value);
            }
            let mut li = live;
            // keep phi values themselves live-in for pressure purposes
            for ph in &b.phis {
                if out.contains(&ph.value)
                    || b.insts
                        .iter()
                        .any(|i| i.reads.iter().any(|r| r.1 == ph.value))
                {
                    li.insert(ph.value);
                }
            }
            if li != live_in[bi] || out != live_out[bi] {
                live_in[bi] = li;
                live_out[bi] = out;
                changed = true;
            }
        }
    }
    if std::env::var_os("SPILL3_BLOCKS").is_some() {
        for (bi, b) in p.blocks.iter().enumerate() {
            let c = |set: &std::collections::HashSet<Value>| {
                let mut c = [0usize; 4];
                for v in set {
                    match class.get(v) {
                        Some(Class::V) => c[0] += 1,
                        Some(Class::S) => c[1] += 1,
                        Some(Class::Mask) => c[2] += 1,
                        _ => c[3] += 1,
                    }
                }
                c
            };
            eprintln!(
                "IRBLOCK {bi} insts {} live_out v/s/mask/scc {:?}",
                b.insts.len(),
                c(&live_out[bi])
            );
        }
    }
    // Peak scan.
    let count = |set: &std::collections::HashSet<Value>, pk: &mut Peaks| {
        let mut c = [0usize; 4];
        for v in set {
            match class.get(v) {
                Some(Class::V) => c[0] += 1,
                Some(Class::S) => c[1] += 1,
                Some(Class::Mask) => c[2] += 1,
                Some(Class::Scc) => c[3] += 1,
                None => {}
            }
        }
        pk.vgpr = pk.vgpr.max(c[0]);
        pk.sgpr = pk.sgpr.max(c[1]);
        pk.masks = pk.masks.max(c[2]);
        pk.scc = pk.scc.max(c[3]);
    };
    let mut read_anywhere: std::collections::HashSet<Value> = Default::default();
    for (bi, b) in p.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        count(&live, &mut pk);
        for i in b.insts.iter().rev() {
            for (_, v) in &i.writes {
                live.remove(v);
            }
            for (_, v) in &i.reads {
                if !undef.contains(v) {
                    live.insert(*v);
                }
                read_anywhere.insert(*v);
            }
            count(&live, &mut pk);
        }
    }
    // Dead phis: nothing reads them, directly or through a live phi.
    let mut used = read_anywhere;
    loop {
        let before = used.len();
        for b in &p.blocks {
            for ph in &b.phis {
                if used.contains(&ph.value) {
                    used.extend(ph.args.iter().copied());
                }
            }
        }
        if used.len() == before {
            break;
        }
    }
    pk.dead_phis = p
        .blocks
        .iter()
        .flat_map(|b| &b.phis)
        .filter(|ph| !used.contains(&ph.value))
        .count();
    pk
}

#[test]
fn facts_of_the_captured_programs() {
    let progs = captured();
    if progs.is_empty() {
        return;
    }
    let mut table = String::from(
        "program\tstage\twave64\tvgprs_header\tuser_sgprs\tinit_sgprs\tlds_bytes\tthreads\tdwords\tmax_v_used\tmax_s_used\tlive_vgpr\tlive_sgpr\tlive_masks\tlive_scc\tphis\tvgpr_phis\tdead_phis\n",
    );
    for (name, bytes) in &progs {
        let Some(n) = native_of(bytes) else { continue };
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir");
        eprintln!("IRPROG {name}");
        let (rv, rs) = match &n.io {
            StageIo::Cs(cs) => (cs.thread_id_vgprs(), cs.initialized_sgprs()),
            _ => (1, 0),
        };
        let pk = peaks(&p, rv, rs);
        let (us, is, lds, th) = match &n.io {
            StageIo::Cs(cs) => (
                cs.user_sgprs() as u32,
                cs.initialized_sgprs() as u32,
                cs.lds_bytes(),
                format!("{}x{}x{}", cs.threads[0], cs.threads[1], cs.threads[2]),
            ),
            _ => (0, 0, 0, "-".into()),
        };
        table.push_str(&format!(
            "{name}\t{:?}\t{}\t{}\t{us}\t{is}\t{lds}\t{th}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            n.stage, n.wave64, n.vgprs, n.code.len() / 4, pk.max_vgpr_index + 1, pk.max_sgpr_index + 1,
            pk.vgpr, pk.sgpr, pk.masks, pk.scc, pk.phis, pk.vgpr_phis, pk.dead_phis
        ));
    }
    if let Some(out) = std::env::var_os("SPILL3_OUT") {
        std::fs::write(std::path::Path::new(&out).join("facts.tsv"), &table).unwrap();
    }
    eprintln!("{table}");
}

/// Per program: exchanges, the batches independent adjacent exchanges of a
/// block would form, and the group barriers each protocol variant spends
/// (v0 two per exchange, v4 one).
fn exchange_census(bytes: &[u8]) -> Option<(usize, usize, usize)> {
    super::lower::EXCHANGE_SITES.with(|l| l.borrow_mut().clear());
    super::lower::EXCHANGE_LOG.with(|l| l.borrow_mut().clear());
    super::translate_with(bytes, super::shc_tests::host_options(4)).ok()?;
    let sites = super::lower::EXCHANGE_SITES.with(|l| l.borrow().clone());
    let batches: std::collections::HashSet<(usize, usize)> =
        sites.iter().map(|&(b, _, s)| (b, s)).collect();
    let blocks: std::collections::HashSet<usize> = sites.iter().map(|s| s.0).collect();
    Some((sites.len(), batches.len(), blocks.len()))
}

#[test]
fn exchange_batching_census_of_the_captured_programs() {
    let progs = captured();
    if progs.is_empty() {
        return;
    }
    let mut out = String::from("program\texchanges\tbatches\tir_blocks\n");
    for (name, bytes) in &progs {
        let Some((n, b, k)) = exchange_census(bytes) else {
            continue;
        };
        assert!(b <= n && (n == 0) == (b == 0), "{name}");
        out.push_str(&format!("{name}\t{n}\t{b}\t{k}\n"));
    }
    eprintln!("{out}");
    if let Some(dir) = std::env::var_os("SPILL3_OUT") {
        std::fs::write(std::path::Path::new(&dir).join("batching.tsv"), &out).unwrap();
    }
}

/// The exchange counts of the title's wave64 programs (golden; the programs
/// are read from the host cache and the test skips when they are absent):
/// batching independent adjacent exchanges saves 12 of 189 in c12bb660 and
/// 25 of 46 in 528e8589.
#[test]
fn exchange_counts_of_the_big_halves_programs_are_golden() {
    for (name, bytes) in captured() {
        let want = match name.as_str() {
            "program-0a5ecfee6b79e13b.bin" => (189, 177, 133),
            "program-be6ce5d849d51127.bin" => (46, 21, 16),
            "program-f0c91b4d2578f5bf.bin" => (3, 3, 3),
            _ => continue,
        };
        assert_eq!(exchange_census(&bytes), Some(want), "{name}");
    }
}

/// The handle re-placement (`halves_exchange::REMAT_HANDLES`) changes the
/// program only: what the host binds is what the established translation
/// binds, for every captured program.
#[test]
fn remat_handles_keep_the_interface_of_every_captured_program() {
    for (name, bytes) in captured() {
        let base = super::translate_with(&bytes, super::shc_tests::host_options(0));
        let remat = super::translate_with(
            &bytes,
            super::shc_tests::host_options(super::halves_exchange::REMAT_HANDLES),
        );
        let (Ok(base), Ok(remat)) = (base, remat) else {
            continue;
        };
        let strip = |h: &super::HostShader| super::HostShader {
            dxil: Vec::new(),
            ..h.clone()
        };
        assert!(strip(&base) == strip(&remat), "{name}: interface differs");
    }
}

/// The decal programs of the title (`CS_DefragHeap_ComputeRelocations`,
/// `CS_CollectTriangles_Meshlets`, `CS_ComputeHitDetectionSkinnedResults`)
/// read first lanes and other lanes in code only some lanes of a wave run,
/// in loops, and in groups whose console waves take different paths. They
/// were refused with a first-lane read that "may differ between 32-lane
/// halves", and with them the decals (bullet holes, blood, trails) were
/// missing. Each translates now, in the form it takes in the title (the
/// per-lane form with its meets, then the halves of each wave waiting for
/// each other), and none translates by taking a read for granted: the
/// single-thread and scalar-copy first lanes need no exchange, and the one
/// program that really reads across the halves in loops waits for the other
/// half where its waves are not together.
#[test]
fn the_decal_programs_translate() {
    const DECALS: [&str; 3] = ["02384a60fda6f2d0", "6b82bc7d22016cb5", "eeed82b877b44b5f"];
    super::CAP_BARRIERS.set(false);
    let mut seen = 0;
    for (name, bytes) in captured() {
        let Some(hash) = DECALS.iter().find(|h| name.contains(*h)) else {
            continue;
        };
        seen += 1;
        let mut o = super::shc_tests::host_options(0);
        o.halves_paired = true;
        for (free, limits) in [(false, false), (true, false), (false, true), (true, true)] {
            o.halves_free_flow = free;
            o.thread_limits = limits;
            if let Err(why) = super::translate_with(&bytes, o) {
                panic!("{hash} (free flow {free}, limits {limits}): {why}");
            }
        }
        // Where the group's waves take different paths and the halves of
        // each must pass values in cycles, the pairing is what translates it.
        let mut off = super::shc_tests::host_options(0);
        off.halves_free_flow = false;
        let alone = super::translate_with(&bytes, off);
        eprintln!(
            "{hash}: without pairing {}",
            if alone.is_ok() {
                "translates"
            } else {
                "refused"
            }
        );
    }
    assert!(
        seen == 0 || seen == DECALS.len(),
        "{seen} of the decal programs captured"
    );
}

/// `02384a60` paired, run by the reference interpreter on a group of its
/// two console waves in several interleavings, every resource reading a
/// fixed value or noise: it runs to its end, and no thread waits out a
/// pairing (a wait that takes its stand-in is a spin of the test build's
/// 2^14 polls, 196,000 instructions, far past what a run costs). The
/// module the run takes must be a valid CFG: a phi that has no value from
/// a block its predecessor split into was once the way it was not.
#[test]
fn the_defrag_program_paired_runs_to_its_end_without_a_stand_in() {
    use super::bitcode::eval::{Env, Group, grab, run_group};
    super::CAP_BARRIERS.set(false);
    for (name, bytes) in captured() {
        if !name.contains("02384a60") {
            continue;
        }
        let mut o = super::shc_tests::host_options(0);
        o.halves_paired = true;
        let (made, module) = grab(|| super::translate_with(&bytes, o));
        made.expect("translates");
        let m = module.expect("a module");
        for noise in [0u32, 3, 8] {
            for seed in 0..6 {
                let r = run_group(
                    &m,
                    &Env {
                        noise,
                        ..Env::default()
                    },
                    &Group {
                        threads: [128, 1, 1],
                        wave: 32,
                        seed,
                        skip_barriers: false,
                    },
                )
                .unwrap_or_else(|e| panic!("noise {noise} seed {seed}: {e}"));
                assert!(
                    r.max_steps < 150_000,
                    "noise {noise} seed {seed}: a thread ran {} instructions",
                    r.max_steps
                );
            }
        }
    }
}
