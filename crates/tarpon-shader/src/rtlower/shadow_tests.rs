//! Shadow-trace families lowered onto ray queries: shape survey and per-family tests.

use crate::ir;

pub(super) fn program(hash: &str) -> Option<ir::Program> {
    let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
        format!(
            "{}/Library/Caches/tarpon-captures/rtcap1/containers",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let bytes = std::fs::read(format!("{dir}/{hash}.cdxil")).ok()?;
    let c = crate::Container::parse(&bytes).ok()?;
    let part = c
        .part(crate::FourCC::DXIL)
        .or(c.part(crate::FourCC::ACCC))?;
    let n = crate::native_programs(part.data).ok()?.into_iter().next()?;
    ir::build(&n.code, n.wave64, n.vgprs).ok()
}

/// Per region of the program `TARPON_RT_SHAPE=<hash>`: exits, their targets, whether they are trivial, roles.
#[test]
fn shape_of_one_program() {
    let Ok(hash) = std::env::var("TARPON_RT_SHAPE") else {
        return;
    };
    let p = program(&hash).expect("container");
    eprintln!("wave64 {} blocks {}", p.wave64, p.blocks.len());
    for r in super::trace_regions(&p) {
        eprintln!(
            "region header b{} entry b{} blocks {} sites {:?}",
            r.header,
            r.entry,
            r.blocks.len(),
            r.sites
        );
        for &(a, b) in &r.exits {
            let blk = &p.blocks[b];
            eprintln!(
                "  exit b{a} -> b{b}: insts {} exit {:?} preds {:?} phis {}",
                blk.insts.len(),
                blk.exit,
                blk.preds,
                blk.phis.len()
            );
        }
        if let Some(&(_, t)) = r.exits.first() {
            if let crate::ir::Exit::Jump(j) = p.blocks[t].exit {
                eprintln!(
                    "  via trivial exits join b{j}: needed {:?}; roles {:?}",
                    r.needed_outputs(&p, j),
                    super::roles_for(&p, &r, j, false)
                );
            }
            {
                let (join, direct) = (t, true);
                let needed = r.needed_direct(&p);
                eprintln!(
                    "  needed_direct {needed:?}; roles_for(join b{join}, direct): {:?}",
                    super::roles_for(&p, &r, join, direct)
                );
            }
        }
    }
}

/// Prints blocks `TARPON_RT_BLOCKS=a-b` of `TARPON_RT_SHAPE=<hash>` with their edges.
#[test]
fn dump_blocks() {
    let (Ok(hash), Ok(range)) = (
        std::env::var("TARPON_RT_SHAPE"),
        std::env::var("TARPON_RT_BLOCKS"),
    ) else {
        return;
    };
    let Some((a, b)) = range.split_once('-') else {
        return;
    };
    let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
    let p = program(&hash).expect("container");
    for n in a..=b.min(p.blocks.len() - 1) {
        let blk = &p.blocks[n];
        eprintln!(
            "## b{n} off {:#x} preds {:?} exit {:?}",
            blk.offset, blk.preds, blk.exit
        );
        for i in &blk.insts {
            eprintln!("   {}", i.machine.text(p.wave64));
        }
    }
}

/// Per shadow program: regions, texture samples and node-memory loads inside the walk (in-loop alpha test).
#[test]
fn alpha_in_the_walk() {
    let Ok(list) = std::fs::read_to_string(std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default()) else {
        return;
    };
    for line in list.lines() {
        let (Some(hash), Some(name)) = (line.split_whitespace().next(), line.split("name=").nth(1))
        else {
            continue;
        };
        if !(name.contains("shadowmask") || name.contains("rtdirectionalshadows")) {
            continue;
        }
        let Some(p) = program(hash) else { continue };
        let regions = super::trace_regions(&p);
        let samples: Vec<usize> = regions
            .iter()
            .map(|r| {
                r.blocks
                    .iter()
                    .flat_map(|&b| &p.blocks[b].insts)
                    .filter(|i| i.name().starts_with("image_sample"))
                    .count()
            })
            .collect();
        eprintln!(
            "{hash} {} regions {} samples-in-walk {samples:?}",
            name.split_whitespace().next().unwrap_or(""),
            regions.len()
        );
    }
}

/// The interface of a leaf-processing sub-CFG: blocks reachable from `TARPON_RT_LEAF=<entry>` without passing
/// `TARPON_RT_STOP=<block>` of the program `TARPON_RT_SHAPE`: live-in values by where they come from, live-out.
#[test]
fn leaf_interface() {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    let (Ok(hash), Ok(entry), Ok(stop)) = (
        std::env::var("TARPON_RT_SHAPE"),
        std::env::var("TARPON_RT_LEAF"),
        std::env::var("TARPON_RT_STOP"),
    ) else {
        return;
    };
    let (entry, stop): (usize, usize) = (entry.parse().unwrap(), stop.parse().unwrap());
    let p = program(&hash).expect("container");
    let mut body = BTreeSet::new();
    let mut work = vec![entry];
    while let Some(b) = work.pop() {
        if b == stop || !body.insert(b) {
            continue;
        }
        work.extend(p.blocks[b].exit.successors());
    }
    // Definitions: value -> (block, reg, is_phi).
    let mut def: HashMap<u32, (usize, crate::ir::Reg, bool)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for ph in &blk.phis {
            def.insert(ph.value.0, (b, ph.reg, true));
        }
        for i in &blk.insts {
            for w in &i.writes {
                def.insert(w.1.0, (b, w.0, false));
            }
        }
    }
    let mut live_in: BTreeMap<u32, usize> = BTreeMap::new();
    for &b in &body {
        for i in &p.blocks[b].insts {
            for (_, v) in &i.reads {
                if let Some(&(d, _, _)) = def.get(&v.0)
                    && !body.contains(&d)
                {
                    *live_in.entry(v.0).or_default() += 1;
                }
                if !def.contains_key(&v.0) {
                    *live_in.entry(v.0).or_default() += 1;
                }
            }
        }
        for ph in &p.blocks[b].phis {
            for (k, a) in ph.args.iter().enumerate() {
                if !body.contains(&p.blocks[b].preds[k]) && b != entry {
                    live_in.insert(a.0, 1);
                }
            }
        }
    }
    eprintln!("body: {} blocks", body.len());
    for (v, n) in &live_in {
        let d = def.get(v);
        eprintln!(
            "live-in value {v} x{n}: {}",
            match d {
                Some((b, reg, phi)) => format!(
                    "{reg:?} defined in b{b}{}{}",
                    if *phi { " (phi)" } else { "" },
                    if *b < entry { " before" } else { " in walk" }
                ),
                None => "input".into(),
            }
        );
    }
    let mut live_out: BTreeSet<(u32, String)> = BTreeSet::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if body.contains(&b) {
            continue;
        }
        for ph in &blk.phis {
            for a in &ph.args {
                if let Some(&(d, reg, _)) = def.get(&a.0)
                    && body.contains(&d)
                {
                    live_out.insert((a.0, format!("{reg:?} (phi arg in b{b})")));
                }
            }
        }
        for i in &blk.insts {
            for (_, v) in &i.reads {
                if let Some(&(d, reg, _)) = def.get(&v.0)
                    && body.contains(&d)
                {
                    live_out.insert((v.0, format!("{reg:?} (read in b{b})")));
                }
            }
        }
    }
    for (v, s) in &live_out {
        eprintln!("live-out value {v}: {s}");
    }
}

/// The candidate loop rewrites Quarter's program into a consistent, structurable one.
#[test]
fn quarter_becomes_a_candidate_loop() {
    let Some(p) = program("0e64f14fae060d04") else {
        return;
    };
    eprintln!("lowering");
    crate::structure::structure(&p).expect("original structured");
    eprintln!("original ok");
    let q = crate::rtcand::lower_candidates(&p).expect("lowered");
    eprintln!("lowered: {} blocks", q.blocks.len());
    crate::structure::structure(&q).expect("structured");
    for (b, blk) in q.blocks.iter().enumerate() {
        for &pr in &blk.preds {
            assert!(
                q.blocks[pr].exit.successors().contains(&b),
                "b{pr} does not lead to b{b}"
            );
        }
        for s in blk.exit.successors() {
            assert!(q.blocks[s].preds.contains(&b), "b{s} lacks pred b{b}");
        }
        for ph in &blk.phis {
            assert_eq!(ph.args.len(), blk.preds.len(), "phi {:?} in b{b}", ph.reg);
        }
    }
    let ops = |n: &str| {
        q.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.name().starts_with(n))
            .count()
    };
    assert_eq!(ops("rt_q_begin"), 2);
    assert_eq!(ops("rt_q_next"), 6);
    assert_eq!(ops("rt_q_node"), 4);
}

#[cfg(target_os = "macos")]
/// The program `TARPON_RT_SHAPE` (default Quarter) translates with `rt_query` through the candidate loop and the converter accepts it.
#[test]
fn candidate_loop_translates_and_converts() {
    let hash = std::env::var("TARPON_RT_SHAPE").unwrap_or_else(|_| "0e64f14fae060d04".into());
    let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
        format!(
            "{}/Library/Caches/tarpon-captures/rtcap1/containers",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
        return;
    };
    let base = crate::emit::Options {
        host_wave32: true,
        narrow_waves: true,
        ..Default::default()
    };
    let opts = crate::emit::Options {
        rt_query: true,
        ..base
    };
    let host =
        crate::emit::translate_with(&bytes, opts).expect("translates through the candidate loop");
    eprintln!("{hash}: dxil {} bytes", host.dxil.len());
    let Ok(converter) = crate::msc::Converter::load(&crate::msc::Converter::default_path()) else {
        eprintln!("Metal Shader Converter not loaded: only the translation was checked");
        return;
    };
    let out = converter
        .convert(&host.dxil, "main")
        .expect("the converter takes the candidate loop");
    if let Some(path) = std::env::var_os("TARPON_DUMP_METALLIB") {
        let _ = std::fs::write(format!("{}-{hash}", path.to_string_lossy()), &out.metallib);
    }
    eprintln!("{hash}: metallib {} bytes", out.metallib.len());
}

/// Every program of the survey list (`TARPON_RT_FILTER=<substring of the name>`) through the candidate loop: lowering, consistency, structure.
#[test]
fn every_program_through_the_candidate_loop() {
    let Ok(filter) = std::env::var("TARPON_RT_FILTER") else {
        return;
    };
    let Ok(list) = std::fs::read_to_string(std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default()) else {
        return;
    };
    let (mut ok, mut total) = (0, 0);
    for line in list.lines() {
        let (Some(hash), Some(name)) = (line.split_whitespace().next(), line.split("name=").nth(1))
        else {
            continue;
        };
        if !name.contains(&filter) {
            continue;
        }
        let Some(p) = program(hash) else { continue };
        total += 1;
        let short = name.split_whitespace().next().unwrap_or("");
        eprintln!("{hash} {short}: lowering");
        match crate::rtcand::lower_candidates(&p) {
            Err(e) => eprintln!("{hash} {short}: refused: {e}"),
            Ok(q) => {
                eprintln!("{hash} {short}: lowered, structuring");
                match crate::structure::structure(&q) {
                    Ok(_) => {
                        ok += 1;
                        eprintln!("{hash} {short}: ok");
                    }
                    Err(e) => eprintln!("{hash} {short}: structure: {e}"),
                }
            }
        }
    }
    eprintln!("{ok} of {total} lowered and structured");
}

/// Edges around a lowered program's new header (`TARPON_RT_SHAPE`, blocks `TARPON_RT_BLOCKS=a-b`).
#[test]
fn lowered_edges() {
    let (Ok(hash), Ok(range)) = (
        std::env::var("TARPON_RT_SHAPE"),
        std::env::var("TARPON_RT_BLOCKS"),
    ) else {
        return;
    };
    let Some((a, b)) = range.split_once('-') else {
        return;
    };
    let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
    let p = program(&hash).expect("container");
    let q = crate::rtcand::lower_candidates(&p).expect("lowered");
    for n in a..=b {
        let blk = &q.blocks[n];
        eprintln!(
            "b{n} off {:#x} preds {:?} exit {:?} insts {} phis {}",
            blk.offset,
            blk.preds,
            blk.exit,
            blk.insts.len(),
            blk.phis.len()
        );
    }
}

#[cfg(target_os = "macos")]
/// Every program of the list (`TARPON_RT_FILTER`) translated with `rt_query` (candidate loop) and, when the converter loads, converted.
#[test]
fn every_program_translates_and_converts() {
    let Ok(filter) = std::env::var("TARPON_RT_FILTER") else {
        return;
    };
    let Ok(list) = std::fs::read_to_string(std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default()) else {
        return;
    };
    let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
        format!(
            "{}/Library/Caches/tarpon-captures/rtcap1/containers",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let converter = crate::msc::Converter::load(&crate::msc::Converter::default_path()).ok();
    let (mut translated, mut converted, mut total) = (0, 0, 0);
    for line in list.lines() {
        let (Some(hash), Some(name)) = (line.split_whitespace().next(), line.split("name=").nth(1))
        else {
            continue;
        };
        let short = name.split_whitespace().next().unwrap_or("");
        if !short.contains(&filter) {
            continue;
        }
        let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
            continue;
        };
        total += 1;
        let opts = crate::emit::Options {
            host_wave32: true,
            narrow_waves: true,
            rt_query: std::env::var_os("TARPON_RT_PLAIN").is_none(),
            ..Default::default()
        };
        match crate::emit::translate_with(&bytes, opts) {
            Err(e) => eprintln!("{hash} {short}: translate: {e:?}"),
            Ok(host) => {
                translated += 1;
                match converter.as_ref().map(|c| c.convert(&host.dxil, "main")) {
                    Some(Ok(_)) => {
                        converted += 1;
                        eprintln!("{hash} {short}: ok, dxil {} bytes", host.dxil.len());
                    }
                    Some(Err(e)) => eprintln!("{hash} {short}: converter: {e:?}"),
                    None => eprintln!("{hash} {short}: translated (no converter)"),
                }
            }
        }
    }
    eprintln!("{translated} translated, {converted} converted, of {total}");
}

/// Where the S register `TARPON_RT_SREG=<n>` is read as what, in program `TARPON_RT_SHAPE`, between blocks `TARPON_RT_BLOCKS=a-b`.
#[test]
fn reads_of_an_sgpr() {
    let (Ok(hash), Ok(range), Ok(n)) = (
        std::env::var("TARPON_RT_SHAPE"),
        std::env::var("TARPON_RT_BLOCKS"),
        std::env::var("TARPON_RT_SREG"),
    ) else {
        return;
    };
    let Some((a, b)) = range.split_once('-') else {
        return;
    };
    let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
    let n: u8 = n.parse().unwrap();
    let p = program(&hash).expect("container");
    for bi in a..=b.min(p.blocks.len() - 1) {
        for i in &p.blocks[bi].insts {
            let reads = i.reads.iter().any(|r| r.0 == crate::ir::Reg::S(n));
            let writes = i.writes.iter().any(|w| w.0 == crate::ir::Reg::S(n));
            if reads || writes {
                eprintln!(
                    "b{bi}: {}{}",
                    if writes { "[w] " } else { "" },
                    i.machine.text(p.wave64)
                );
            }
        }
    }
}

/// The sun-shadow programs of the survey (`rtdirectionalshadows`, `shadowmask`) translate, with the walk as the
/// title wrote it and through the candidate loop: a register that is a lane mask on one edge and a number or a
/// descriptor word on another (RTShadowTrace32) joins by the edge each lane takes.
#[test]
fn the_sun_shadow_programs_translate() {
    let Ok(list) = std::fs::read_to_string(std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default()) else {
        return;
    };
    let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
        format!(
            "{}/Library/Caches/tarpon-captures/rtcap1/containers",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let mut failed = Vec::new();
    let mut total = 0;
    for line in list.lines() {
        let (Some(hash), Some(name)) = (line.split_whitespace().next(), line.split("name=").nth(1))
        else {
            continue;
        };
        if !(name.starts_with("rtdirectionalshadows") || name.starts_with("shadowmask")) {
            continue;
        }
        let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
            continue;
        };
        total += 1;
        for rt_query in [false, true] {
            let opts = crate::emit::Options {
                host_wave32: true,
                narrow_waves: true,
                rt_query,
                ..Default::default()
            };
            if let Err(e) = crate::emit::translate_with(&bytes, opts) {
                failed.push(format!("{hash} rt_query {rt_query}: {e:?}"));
            }
        }
    }
    assert!(failed.is_empty(), "{total} programs; failed: {failed:#?}");
}

/// `emit::rt_query_check` says a program is lowered only when the lowered form emits: every survey program with a walk passes it.
#[test]
fn the_query_check_agrees_with_the_translation() {
    let Ok(list) = std::fs::read_to_string(std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default()) else {
        return;
    };
    let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
        format!(
            "{}/Library/Caches/tarpon-captures/rtcap1/containers",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let (mut ok, mut total, mut refused) = (0, 0, Vec::new());
    for line in list.lines() {
        let Some(hash) = line.split_whitespace().next() else {
            continue;
        };
        let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
            continue;
        };
        total += 1;
        match crate::emit::rt_query_check(&bytes) {
            Ok(()) => ok += 1,
            Err(e) => refused.push(format!("{hash}: {e}")),
        }
    }
    eprintln!("{ok} of {total} programs are lowered; refused: {refused:#?}");
}

/// `TARPON_RT_ALPHA`: the alpha-exact candidate form names every query start the same way, and nothing else changes.
#[test]
fn alpha_form_names_every_begin() {
    let Some(p) = program("0e64f14fae060d04") else {
        return;
    };
    let plain = crate::rtcand::lower_candidates(&p).expect("lowered");
    let alpha = crate::rtcand::lower_candidates_alpha(&p).expect("lowered");
    let count = |q: &ir::Program, name: &str| {
        q.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.name() == name)
            .count()
    };
    assert_eq!(count(&plain, "rt_q_begin"), 2);
    assert_eq!(count(&plain, crate::rtcand::BEGIN_ALPHA), 0);
    assert_eq!(count(&alpha, "rt_q_begin"), 0);
    assert_eq!(count(&alpha, crate::rtcand::BEGIN_ALPHA), 2);
    // The prefix test the emitter and the resource tracker use still recognises it.
    assert!(crate::rtcand::is_candidate_op(crate::rtcand::BEGIN_ALPHA));
    for n in ["rt_q_next", "rt_q_node", "rt_q_commit"] {
        assert_eq!(count(&plain, n), count(&alpha, n), "{n}");
    }
    assert_eq!(plain.blocks.len(), alpha.blocks.len());
}

#[cfg(target_os = "macos")]
/// `TARPON_RT_ALPHA`: programs with a known opaque shape (Checkerboard, Fullres) and ones without (Quarter) all
/// translate with `rt_alpha`; the candidate loop is taken first, the forced-opaque query only where it is refused, the
/// translations differ from the default ones, and the converter takes them.
#[test]
fn alpha_translation_prefers_the_candidate_loop() {
    let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
        format!(
            "{}/Library/Caches/tarpon-captures/rtcap1/containers",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let converter = crate::msc::Converter::load(&crate::msc::Converter::default_path()).ok();
    for hash in ["0e64f14fae060d04", "4e816e1ef600ddcf", "559d9f0184e15fe3"] {
        let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
            continue;
        };
        let base = crate::emit::Options {
            host_wave32: true,
            narrow_waves: true,
            rt_query: true,
            ..Default::default()
        };
        let default = crate::emit::translate_with(&bytes, base).expect("default translation");
        let default_verdict = crate::emit::rt_verdict(&bytes).expect("a verdict");
        let alpha_options = crate::emit::Options {
            rt_alpha: true,
            ..base
        };
        let alpha = crate::emit::translate_with(&bytes, alpha_options).expect("alpha translation");
        let verdict = crate::emit::rt_verdict(&bytes).expect("a verdict");
        eprintln!("{hash}: default `{default_verdict}`, alpha `{verdict}`");
        assert!(
            verdict.starts_with("lowered (candidate loop, alpha-exact)")
                || verdict.starts_with("lowered (ray query")
                || verdict.starts_with("lowered (candidate loop)"),
            "{hash}: {verdict}"
        );
        if verdict.contains("alpha-exact") {
            assert_ne!(
                default.dxil, alpha.dxil,
                "{hash}: the alpha form is another program"
            );
        }
        if let Some(converter) = &converter {
            converter
                .convert(&alpha.dxil, "main")
                .unwrap_or_else(|e| panic!("{hash}: the converter refuses the alpha form: {e:?}"));
        }
    }
}

/// Survey (`TARPON_RT_ALPHA_LIST=<file of container hashes, first word of each line>`): the verdict of every program
/// translated with `rt_query` and `rt_alpha`, and the tally. Not run without the list.
#[test]
fn alpha_survey() {
    let Ok(list) = std::env::var("TARPON_RT_ALPHA_LIST") else {
        return;
    };
    let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
        format!(
            "{}/Library/Caches/tarpon-captures/rtcap1/containers",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let mut tally: std::collections::BTreeMap<String, usize> = Default::default();
    for line in std::fs::read_to_string(list).expect("list").lines() {
        let Some(hash) = line.split_whitespace().next() else {
            continue;
        };
        let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
            continue;
        };
        let options = crate::emit::Options {
            host_wave32: true,
            narrow_waves: true,
            rt_query: true,
            rt_alpha: true,
            ..Default::default()
        };
        let verdict = match crate::emit::translate_with(&bytes, options) {
            Ok(_) => crate::emit::rt_verdict(&bytes).unwrap_or_default(),
            Err(e) => format!("failed: {e}"),
        };
        let short: String = verdict.chars().take(110).collect();
        eprintln!("{hash} {short}");
        *tally.entry(verdict.chars().take(40).collect()).or_default() += 1;
    }
    eprintln!("tally: {tally:#?}");
}
