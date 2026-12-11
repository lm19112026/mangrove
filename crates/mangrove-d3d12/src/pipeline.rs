//! Pipelines: the converter's Metal library for the shader, made with the
//! root signature, and where each root argument goes.

use super::*;

/// A compute pipeline for the DXIL `dxil` with the root signature `root`.
pub(crate) fn compute(
    gpu: &'static Gpu,
    dxil: &[u8],
    root: &root::Parsed,
    device: ID3D12Device2,
) -> windows_core::Result<Pipeline> {
    // A hand kernel of the program's digest first (`hand.rs`): the
    // converter's translation is the fallback, and what runs when the
    // switch is off or the digest has none.
    if let Some(hand) = hand::pipeline(gpu, dxil, root, device.clone()) {
        return Ok(hand);
    }
    // A variant translation (`MANGROVE_SHADER2`, chosen at translation by
    // `mangrove-gpu`'s `shader2`) is logged here; the pipeline is made as any.
    shader2::note(dxil);
    let msc = gpu.msc.ok_or_else(|| {
        stub("CreateComputePipelineState (no mangrovemsc)");
        windows_core::Error::from(E_FAIL)
    })?;
    let desc = root.desc();
    // Our translations' entry point is `main`; others' is in the container
    // (`entry`): each name tried until one converts, the first error said.
    let converted = cache::converted(&[b"cs", dxil, &root.bytes], || {
        let mut first = None;
        for name in entry::candidates(dxil) {
            // SAFETY: the description and the storage it points into
            // outlive the call.
            match unsafe { msc.convert(dxil, &name, (&raw const desc).cast()) } {
                Ok(c) => return Ok(c),
                Err(why) => {
                    first.get_or_insert(format!("{why} (entry point {name:?})"));
                }
            }
        }
        Err(first.unwrap_or_default())
    })
    .map_err(|why| {
        tracing::warn!(%why, "mangrove-d3d12: a compute shader was not converted");
        eprintln!("mangrove-d3d12: a compute shader was not converted: {why}");
        windows_core::Error::from(E_INVALIDARG)
    })?;
    debug::dump(dxil, &converted);
    let started = std::time::Instant::now();
    // The Metal function has the entry point's name: the first of the
    // candidates the library has (`main` for our translations).
    let archived = archive::on(gpu);
    let digest = debug::digest(dxil);
    // `MANGROVE_TG_HINT`: the shader's threadgroup size for Metal's
    // register budget (`check` only says what it would set).
    let hint = mangrove_metal::tghint::plan_run(&format!("cs {digest}"), converted.threads());
    let mut made: Result<Handle, String> = Err("no entry point".to_string());
    let mut made_as = None;
    for name in entry::candidates(dxil) {
        made = match (archived, gpu.msc.filter(|_| hint.is_some())) {
            (Some(msc), _) => archive::compute(msc, gpu, &converted.metallib, &name, hint),
            // A hint without the archive: still made by mangrovemsc, whose
            // descriptor can carry it.
            (None, Some(msc)) => archive::compute(msc, gpu, &converted.metallib, &name, hint),
            (None, None) => gpu
                .wm
                .compute_pipeline(gpu.device, &converted.metallib, &name)
                .map_err(str::to_string),
        };
        if made.is_ok() {
            made_as = Some(name);
            break;
        }
    }
    let pso = made
        .inspect(|_| submit::add_since(submit::S::PsoUs, started))
        .map_err(|why| {
            eprintln!("mangrove-d3d12: no Metal pipeline: {why}");
            windows_core::Error::from(E_INVALIDARG)
        })?;
    let (args, args_len) = layout(root, &[(dxil, &converted)]);
    let name = format!("cs {digest}");
    if debug::on() {
        eprintln!("mangrove-d3d12: pipeline {name}");
    }
    // `MANGROVE_D3D12_ICB=1`: the twin an indirect command buffer's commands
    // may run.
    let icb_pso = made_as.filter(|_| icb::enabled(gpu)).map_or(0, |name| {
        icb::pipeline(gpu, &converted.metallib, &name, hint)
    });
    Ok(Pipeline {
        device,
        pso,
        icb_pso,
        threads: converted.threads().unwrap_or([1, 1, 1]),
        args,
        args_len,
        static_samplers: static_samplers(root),
        access: crate::g2::root_access(root),
        name,
        graphics: None,
    })
}

/// The table of `root`'s static samplers and where the argument buffer
/// points to it: (byte offset, GPU address, buffer), `None` without any.
pub(crate) fn static_samplers(root: &root::Parsed) -> Option<(u64, u64, Handle)> {
    let at = root.static_sampler_table()?;
    let Some((buffer, va)) = textures::static_sampler_table(&root.samplers) else {
        eprintln!(
            "mangrove-d3d12: no table for {} static samplers",
            root.samplers.len()
        );
        return None;
    };
    Some((at, va, buffer))
}

/// The root signature's argument buffer layout and length, checked against
/// what the converter reflected for `stages` (each with its DXIL): an entry
/// at an offset the root signature has no parameter for means the two
/// disagree (reported, since that argument would be written in the wrong
/// place). The pointer to the static samplers' table that the converter
/// appends is expected, and counted in the length.
pub(crate) fn layout(
    root: &root::Parsed,
    stages: &[(&[u8], &mangrove_metal::Converted)],
) -> (Vec<(u64, u64)>, u64) {
    let args = root.layout();
    let table = root.static_sampler_table();
    for (dxil, stage) in stages {
        for (offset, _, kind) in stage.argument_buffer() {
            if kind == "Table" && Some(offset) == table {
                continue;
            }
            if !args.iter().any(|&(o, _)| o == offset) {
                // The container's digest, to find the shader again.
                let digest: String = dxil
                    .get(4..12)
                    .unwrap_or_default()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                eprintln!(
                    "mangrove-d3d12: the converter put a {kind} at {offset}, where the root signature has nothing (stage {}, dxil {digest})",
                    stage.stage
                );
            }
        }
    }
    let len = args
        .iter()
        .map(|(o, s)| o + s)
        .chain(table.map(|at| at + 8))
        .max()
        .unwrap_or(0);
    (args, len.next_multiple_of(8))
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // A graphics pipeline's `pso` is one of its variants, released with them.
        if let Some(g) = gpu().filter(|_| self.graphics.is_none()) {
            // SAFETY: our pipeline, released once.
            unsafe { (g.wm.NSObject_release)(self.pso) };
        }
    }
}
