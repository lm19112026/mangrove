//! The pipeline archive (`MANGROVE_D3D12_PIPELINE_ARCHIVE`, `src/archive.rs`
//! and `mangrovemsc-unix`'s `archive`): pipelines made in one process are
//! found in the archive by the next, made in a fraction of the time, and run
//! exactly as compiled ones (the same words and texels as with the archive
//! off); a changed shader or a changed state is not found; damaged shards
//! are removed and compiled around.
//!
//! Each run is a process of its own (this test binary again, as
//! `archive_child`), since an archive is opened once a process. A run makes
//! six compute pipelines, a graphics pipeline that writes a buffer and one
//! that draws (and blends, where asked) into a render target, from shaders
//! seeded by the test so the first run's are new to Metal, and runs each
//! once. Another test keys the archive by the shader optimisation mask (a
//! folder of its own per setting) and checks the check mode (looked up in
//! and counted, nothing written). Skipped where winemetal or an
//! archive-keeping mangrovemsc is not installed. Run with the Metal route's
//! Wine, one test at a time:
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --test archive -- --test-threads=1 --nocapture`.

#![cfg(windows)]

use std::path::{Path, PathBuf};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

/// The child's role and inputs, by environment.
const CHILD: &str = "MANGROVE_TEST_ARCHIVE_CHILD";
const SEED: &str = "MANGROVE_TEST_ARCHIVE_SEED";
const SHIFT: &str = "MANGROVE_TEST_ARCHIVE_SHIFT";
const BLEND: &str = "MANGROVE_TEST_ARCHIVE_BLEND";

/// Compute pipelines a run makes; with the two graphics ones, all of them.
const COMPUTE: u32 = 6;
const PIPELINES: u64 = COMPUTE as u64 + 2;
/// Unrolled steps of each compute kernel: enough code that Metal's compile
/// takes a while, as a title's kernels do.
const STEPS: u32 = 96;

fn device() -> Option<ID3D12Device> {
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        mangrove_d3d12::D3D12CreateDevice(
            std::ptr::null_mut(),
            D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
    };
    // SAFETY: on success `out` is an ID3D12Device we own.
    (hr.is_ok() && !out.is_null()).then(|| unsafe { ID3D12Device::from_raw(out) })
}

fn compile(source: &str, profile: PCSTR) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("archive"),
            None,
            None,
            s!("main"),
            profile,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = made {
        // SAFETY: the blob's own bytes.
        let text = errors.map(|b| unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(
                b.GetBufferPointer().cast::<u8>(),
                b.GetBufferSize(),
            ))
            .into_owned()
        });
        panic!("{e}: {text:?}");
    }
    code.expect("bytecode")
}

fn bytecode(b: &ID3DBlob) -> D3D12_SHADER_BYTECODE {
    // SAFETY: the blob's own pointer and size.
    unsafe {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.GetBufferPointer(),
            BytecodeLength: b.GetBufferSize(),
        }
    }
}

fn compute_source(seed: u32, shift: u32) -> String {
    format!(
        "RWByteAddressBuffer outv : register(u0);\n\
         [numthreads(64, 1, 1)]\n\
         void main(uint3 id : SV_DispatchThreadID) {{\n\
             uint x = id.x * 2654435761u + {seed}u;\n\
             float f = float(id.x) * 0.001 + {seed}.0 * 1e-6;\n\
             [unroll] for (uint i = 0; i < {STEPS}u; i++) {{\n\
                 x = x * 1664525u + 1013904223u + i * {k}u;\n\
                 x ^= x >> 13;\n\
                 f = f * 1.0001 + sin(f + float(i)) * 0.5 + float(x & 255u) * 1e-4;\n\
             }}\n\
             outv.Store(id.x * 4, x ^ asuint(f));\n\
         }}\n",
        k = 7 + shift
    )
}

const VS: &str = r#"
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
"#;

fn uav_pixel_source(seed: u32, shift: u32) -> String {
    format!(
        "RWByteAddressBuffer outv : register(u0);\n\
         void main(float4 at : SV_Position) {{\n\
             uint i = uint(at.y) * 8 + uint(at.x);\n\
             uint x = i * 2246822519u + {seed}u;\n\
             [unroll] for (uint k = 0; k < 32u; k++) {{ x = x * 747796405u + {c}u; x ^= x >> 15; }}\n\
             outv.Store(i * 4, x);\n\
         }}\n",
        c = 2891336453u32.wrapping_add(shift)
    )
}

fn target_pixel_source(seed: u32) -> String {
    format!(
        "float4 main(float4 at : SV_Position) : SV_Target {{\n\
             float2 p = at.xy / float2(8, 4);\n\
             float n = frac(sin(p.x * 12.9898 + p.y * 78.233 + {s}) * 43758.5453);\n\
             return float4(frac(p.x * {s} + 0.1), p.y, n, 0.5);\n\
         }}\n",
        s = f64::from(seed % 1000) / 7.0
    )
}

/// What a run made and saw, as its child prints it.
#[derive(Debug, Default, Clone)]
struct Run {
    skipped: bool,
    hits: u64,
    misses: u64,
    added: u64,
    written: u64,
    shards: u64,
    removed: u64,
    hit_us: u64,
    miss_us: u64,
    /// Each pipeline's `Create*PipelineState`, in milliseconds.
    create_ms: Vec<f64>,
    /// Each pipeline's output, as a digest of its words or texels.
    outputs: Vec<String>,
    folder: String,
    /// The child's stderr lines about the archive (its open line, its
    /// writes, its end-of-run summary).
    child: Vec<String>,
}

/// The digest the shard names carry (`mangrovemsc-unix`'s `archive::Digest`).
fn digest(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut lanes: [u64; 4] = [
        0x243F_6A88_85A3_08D3,
        0x1319_8A2E_0370_7344,
        0xA409_3822_299F_31D0,
        0x082E_FA98_EC4E_6C89,
    ];
    let block = |lanes: &mut [u64; 4], b: &[u8; 32]| {
        for (lane, w) in lanes.iter_mut().zip(b.as_chunks::<8>().0) {
            let w = u64::from_le_bytes(*w);
            *lane = (*lane ^ w).wrapping_mul(K).rotate_left(29);
        }
    };
    let (blocks, rest) = bytes.as_chunks::<32>();
    for b in blocks {
        block(&mut lanes, b);
    }
    if !rest.is_empty() {
        let mut last = [0u8; 32];
        last[..rest.len()].copy_from_slice(rest);
        block(&mut lanes, &last);
    }
    let mut h = (bytes.len() as u64).wrapping_mul(K);
    for l in lanes {
        h = (h ^ l).wrapping_mul(K).rotate_left(31);
    }
    h ^ (h >> 29)
}

fn words_digest(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    format!("{:016x}", digest(&bytes))
}

/// Runs this binary's `archive_child` with `env`, and what it printed.
fn run(env: &[(&str, String)]) -> Run {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "archive_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env("MANGROVE_D3D12_CACHE", "0")
        // Written when the child asks, in one shard, not by the writer.
        .env("MANGROVE_D3D12_PIPELINE_ARCHIVE_QUIET_S", "3600")
        .env_remove("MANGROVE_D3D12_PIPELINE_ARCHIVE");
    for (k, v) in env {
        command.env(k, v);
    }
    let out = command.output().expect("the child ran");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "the child exited with {}\n{stdout}{stderr}",
        out.status
    );
    let mut child = Vec::new();
    for line in stderr.lines().filter(|l| l.contains("archive")) {
        println!("  child: {line}");
        child.push(line.to_string());
    }
    let line = stdout
        .lines()
        // The harness's `test archive_child ... ` comes first on the line.
        .find_map(|l| l.split_once("archive-child:").map(|(_, r)| r))
        .unwrap_or_else(|| panic!("no report from the child\n{stdout}{stderr}"));
    let mut r = Run {
        child,
        ..Default::default()
    };
    for field in line.split_whitespace() {
        let (k, v) = field.split_once('=').unwrap_or((field, ""));
        let n = || v.parse::<u64>().unwrap_or(0);
        match k {
            "skipped" => r.skipped = true,
            "hits" => r.hits = n(),
            "misses" => r.misses = n(),
            "added" => r.added = n(),
            "written" => r.written = n(),
            "shards" => r.shards = n(),
            "removed" => r.removed = n(),
            "hit_us" => r.hit_us = n(),
            "miss_us" => r.miss_us = n(),
            "create_ms" => {
                r.create_ms = v.split(',').filter_map(|x| x.parse().ok()).collect();
            }
            "outputs" => r.outputs = v.split(',').map(str::to_string).collect(),
            "folder" => r.folder = v.to_string(),
            _ => {}
        }
    }
    r
}

/// A fresh folder for an archive, and a seed no earlier run used.
fn fresh(name: &str) -> (PathBuf, u32) {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "mangrove-archive-{name}-{}-{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seed = (nanos as u32) ^ std::process::id().rotate_left(16);
    (dir, seed % 1_000_000 + 1)
}

/// The shard files of the archive in `dir` (one folder per GPU and OS).
fn shards(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for sub in std::fs::read_dir(dir).unwrap().flatten() {
        if sub.path().is_dir() {
            for f in std::fs::read_dir(sub.path()).unwrap().flatten() {
                if f.file_name().to_string_lossy().ends_with(".mtlar") {
                    out.push(f.path());
                }
            }
        }
    }
    out.sort();
    out
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

fn env(dir: Option<&Path>, seed: u32, shift: u32, blend: bool) -> Vec<(&'static str, String)> {
    let mut e = vec![
        (SEED, seed.to_string()),
        (SHIFT, shift.to_string()),
        (BLEND, u8::from(blend).to_string()),
    ];
    if let Some(d) = dir {
        e.push((
            "MANGROVE_D3D12_PIPELINE_ARCHIVE",
            d.to_string_lossy().into_owned(),
        ));
    }
    e
}

/// A run's pipelines made again by the next process come from the archive
/// in a fraction of the time and give the same words and texels as with the
/// archive off; with a changed shader or state nothing stale is found.
#[test]
fn pipelines_made_again_come_from_the_archive_exactly() {
    let (dir, seed) = fresh("again");
    // First, while the pipelines are new to Metal: a run without the archive
    // before it would leave them in Metal's own cache (which, for these
    // small pipelines in this Wine, kept them across processes).
    let first = run(&env(Some(&dir), seed, 0, false));
    if first.skipped {
        eprintln!("no Metal device or no archive-keeping mangrovemsc: skipped");
        return;
    }
    let off = run(&env(None, seed, 0, false));
    println!(
        "first run: {} compiled, {:.1} ms each in Metal (create median {:.1} ms)",
        first.misses,
        first.miss_us as f64 / 1e3 / first.misses.max(1) as f64,
        median(&first.create_ms)
    );
    assert_eq!(
        (first.hits, first.misses, first.added, first.written),
        (0, PIPELINES, PIPELINES, PIPELINES),
        "the first run compiles and keeps every pipeline: {first:?}"
    );
    assert_eq!(
        first.outputs, off.outputs,
        "the first run as without the archive"
    );
    assert_eq!(shards(&dir).len(), 1, "one shard written");

    let second = run(&env(Some(&dir), seed, 0, false));
    println!(
        "second run: {} found, {:.2} ms each in Metal (create median {:.1} ms)",
        second.hits,
        second.hit_us as f64 / 1e3 / second.hits.max(1) as f64,
        median(&second.create_ms)
    );
    assert_eq!(
        (second.hits, second.misses, second.added, second.shards),
        (PIPELINES, 0, 0, 1),
        "the second run finds every pipeline: {second:?}"
    );
    assert_eq!(
        second.outputs, off.outputs,
        "found pipelines run as compiled ones"
    );
    let (cold, found) = (
        first.miss_us as f64 / first.misses as f64,
        second.hit_us as f64 / second.hits as f64,
    );
    assert!(
        found * 10.0 < cold,
        "a pipeline found takes a tenth of a compile at most: {found:.0} us against {cold:.0} us"
    );

    // Changed shaders (compute and the buffer-writing pixel shader) and a
    // changed state (blending, same shaders): nothing is found, and each
    // runs as the changed pipeline does without the archive.
    let changed_off = run(&env(None, seed, 1, true));
    let changed = run(&env(Some(&dir), seed, 1, true));
    assert_eq!(
        (changed.hits, changed.misses),
        (0, PIPELINES),
        "no changed pipeline is found: {changed:?}"
    );
    assert_eq!(changed.outputs, changed_off.outputs);
    assert_ne!(
        changed.outputs.last(),
        off.outputs.last(),
        "blending changes the target"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Damaged shards are removed and their pipelines compiled again: bytes
/// changed inside one (which Metal itself would take), one cut short under
/// a name with its new digest (which Metal refuses), garbage under a
/// matching name, a name without a digest and an unfinished write.
#[test]
fn a_damaged_archive_is_left_alone() {
    let (dir, seed) = fresh("damaged");
    let off = run(&env(None, seed, 0, false));
    if off.skipped {
        eprintln!("no Metal device or no archive-keeping mangrovemsc: skipped");
        return;
    }
    let first = run(&env(Some(&dir), seed, 0, false));
    assert_eq!(first.written, PIPELINES);
    let shard = shards(&dir).pop().expect("a shard");
    let folder = shard.parent().unwrap().to_path_buf();

    // Bytes changed in the middle: the digest no longer matches.
    let mut bytes = std::fs::read(&shard).unwrap();
    let n = bytes.len();
    for at in (n / 4..3 * n / 4).step_by((n / 64).max(1)) {
        bytes[at] ^= 0x5a;
    }
    std::fs::write(&shard, &bytes).unwrap();
    let flipped = run(&env(Some(&dir), seed, 0, false));
    println!("bytes changed: {flipped:?}");
    assert_eq!(
        (
            flipped.removed,
            flipped.shards,
            flipped.hits,
            flipped.misses
        ),
        (1, 0, 0, PIPELINES),
        "the changed shard is removed and its pipelines compiled"
    );
    assert_eq!(flipped.outputs, off.outputs);
    assert!(!shard.exists(), "the changed shard is gone");

    // The shard that run wrote, cut in half, under a name with the digest
    // of what is left: Metal refuses it.
    let good = shards(&dir).pop().expect("the run wrote a shard again");
    let bytes = std::fs::read(&good).unwrap();
    let half = &bytes[..bytes.len() / 2];
    let name = good.file_name().unwrap().to_string_lossy().into_owned();
    let stem = &name[..name.len() - ".mtlar".len() - 16];
    let cut = folder.join(format!("{stem}{:016x}.mtlar", digest(half)));
    std::fs::remove_file(&good).unwrap();
    std::fs::write(&cut, half).unwrap();
    // Garbage under a name that matches it, a name without a digest, and
    // what an interrupted write leaves.
    let garbage: Vec<u8> = (0..65_536u32).map(|i| (i * 31 + 7) as u8).collect();
    std::fs::write(
        folder.join(format!(
            "s00000000001-0000001-00001-{:016x}.mtlar",
            digest(&garbage)
        )),
        &garbage,
    )
    .unwrap();
    std::fs::write(folder.join("s00000000002-0000001-00001.mtlar"), &garbage).unwrap();
    std::fs::write(folder.join("s00000000003-0000001-00001.part"), &garbage).unwrap();
    let damaged = run(&env(Some(&dir), seed, 0, false));
    println!("damaged: {damaged:?}");
    assert_eq!(
        (
            damaged.removed,
            damaged.shards,
            damaged.hits,
            damaged.misses
        ),
        (3, 0, 0, PIPELINES),
        "every damaged shard is removed and every pipeline compiled"
    );
    assert_eq!(damaged.outputs, off.outputs);

    // What that run wrote is whole: the next finds everything.
    let again = run(&env(Some(&dir), seed, 0, false));
    assert_eq!((again.hits, again.misses, again.removed), (PIPELINES, 0, 0));
    assert_eq!(again.outputs, off.outputs);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The name of the archive's subfolder of a child's report (`folder=…`,
/// a unix path).
fn folder_name(folder: &str) -> String {
    Path::new(folder)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| folder.to_string())
}

/// The names of the archive's subfolders under `dir`, sorted.
fn folders(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    out.sort();
    out
}

/// The shard files of the archive's subfolder `name` under `dir`.
fn shards_in(dir: &Path, name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for f in std::fs::read_dir(dir.join(name)).unwrap().flatten() {
        if f.file_name().to_string_lossy().ends_with(".mtlar") {
            out.push(f.path());
        }
    }
    out.sort();
    out
}

/// The archive's folder keys on the settings that change the pipelines (the
/// shader optimisation mask here): pipelines of another setting go into a
/// folder of their own and are found by the next run with the same setting.
/// With the check switch the archive is looked up in and counted, and
/// nothing is written.
#[test]
fn the_archive_is_keyed_and_checked() {
    let (dir, seed) = fresh("keyed");
    // The default setting: one folder without a setting tag, filled.
    let plain = run(&env(Some(&dir), seed, 0, false));
    if plain.skipped {
        eprintln!("no Metal device or no archive-keeping mangrovemsc: skipped");
        return;
    }
    assert_eq!(
        (plain.hits, plain.misses, plain.written),
        (0, PIPELINES, PIPELINES),
        "the first run compiles and keeps every pipeline: {plain:?}"
    );
    let plain_folder = folder_name(&plain.folder);
    assert!(
        !plain_folder.contains("-opt"),
        "the default keys nothing: {plain_folder}"
    );
    assert_eq!(folders(&dir), vec![plain_folder.clone()]);
    assert!(
        plain
            .child
            .iter()
            .any(|l| l.contains("pipeline archive used:")),
        "the end of the run says what the archive did: {:?}",
        plain.child
    );

    // Another shader optimisation: a folder of its own, and nothing found
    // in it, as the setting's pipelines are new to the archive.
    let mut opt = env(Some(&dir), seed, 0, false);
    opt.push(("MANGROVE_SHADER_OPT", "all".to_string()));
    let optimised = run(&opt);
    let opt_folder = folder_name(&optimised.folder);
    assert_ne!(opt_folder, plain_folder, "another setting, another folder");
    assert!(
        opt_folder.contains("-opt"),
        "the mask keys the folder: {opt_folder}"
    );
    assert_eq!(
        (optimised.hits, optimised.misses, optimised.written),
        (0, PIPELINES, PIPELINES),
        "the keyed folder starts empty: {optimised:?}"
    );
    // Its own pipelines are found by the next run with the same setting,
    // and the plain folder is untouched meanwhile.
    let again = run(&opt);
    assert_eq!(
        (again.hits, again.misses, again.written),
        (PIPELINES, 0, 0),
        "the keyed folder persists: {again:?}"
    );
    assert_eq!(
        shards_in(&dir, &plain_folder).len(),
        1,
        "the plain folder is untouched"
    );
    assert_eq!(shards_in(&dir, &opt_folder).len(), 1);

    // Check mode: the plain archive is looked up in and counted, and
    // nothing is written.
    let mut check = env(Some(&dir), seed, 0, false);
    check.push(("MANGROVE_D3D12_PIPELINE_ARCHIVE_CHECK", "1".to_string()));
    let checked = run(&check);
    assert_eq!(folder_name(&checked.folder), plain_folder);
    assert_eq!(
        (checked.hits, checked.misses, checked.written),
        (PIPELINES, 0, 0),
        "the check run finds every pipeline: {checked:?}"
    );
    assert_eq!(
        shards_in(&dir, &plain_folder).len(),
        1,
        "a check run writes nothing"
    );
    assert!(
        checked
            .child
            .iter()
            .any(|l| l.contains("nothing written (check mode):")),
        "the log says the run checks: {:?}",
        checked.child
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The child: makes and runs the pipelines, writes the archive, reports.
#[test]
fn archive_child() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let number = |k: &str| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
    };
    let (seed, shift, blend) = (number(SEED), number(SHIFT), number(BLEND) != 0);
    let Some(device) = device() else {
        println!("archive-child: skipped");
        return;
    };
    let archive_on = std::env::var_os("MANGROVE_D3D12_PIPELINE_ARCHIVE").is_some();
    // SAFETY: plain D3D12 calls; descriptions, blobs and resources outlive
    // them.
    unsafe {
        let root = root(&device);
        let out = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 4096, true);
        let mut create_ms = Vec::new();
        let mut outputs = Vec::new();
        let timed = |create_ms: &mut Vec<f64>, make: &dyn Fn() -> ID3D12PipelineState| {
            let t = std::time::Instant::now();
            let p = make();
            create_ms.push(t.elapsed().as_secs_f64() * 1e3);
            p
        };
        for i in 0..COMPUTE {
            let code = compile(&compute_source(seed + i, shift), s!("cs_5_1"));
            let pso = timed(&mut create_ms, &|| {
                device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: bytecode(&code),
                        ..Default::default()
                    })
                    .expect("a compute pipeline")
            });
            fill(&out, 0);
            execute(&device, |l| {
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRootUnorderedAccessView(0, out.GetGPUVirtualAddress());
                l.Dispatch(4, 1, 1);
            });
            outputs.push(words_digest(&words(&out, 256)));
        }

        let vs = compile(VS, s!("vs_5_1"));
        let ps = compile(&uav_pixel_source(seed, shift), s!("ps_5_1"));
        let mut desc = graphics_desc(&root, &vs, &ps);
        let pso = timed(&mut create_ms, &|| {
            device
                .CreateGraphicsPipelineState(&desc)
                .expect("a graphics pipeline")
        });
        fill(&out, 0);
        execute(&device, |l| {
            l.SetGraphicsRootSignature(&root);
            l.SetPipelineState(&pso);
            l.SetGraphicsRootUnorderedAccessView(0, out.GetGPUVirtualAddress());
            viewport(l);
            l.OMSetRenderTargets(0, None, false, None);
            l.DrawInstanced(3, 1, 0, 0);
        });
        outputs.push(words_digest(&words(&out, 32)));

        let ps = compile(&target_pixel_source(seed), s!("ps_5_1"));
        desc = graphics_desc(&root, &vs, &ps);
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let rt = &mut desc.BlendState.RenderTarget[0];
        rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        if blend {
            rt.BlendEnable = true.into();
            rt.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            rt.BlendOp = D3D12_BLEND_OP_ADD;
            rt.SrcBlendAlpha = D3D12_BLEND_ONE;
            rt.DestBlendAlpha = D3D12_BLEND_ZERO;
            rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        }
        let pso = timed(&mut create_ms, &|| {
            device
                .CreateGraphicsPipelineState(&desc)
                .expect("a graphics pipeline with a target")
        });
        outputs.push(words_digest(&draw_into_target(&device, &root, &pso)));

        let state = if archive_on {
            let written = mangrove_d3d12::archive::write_now().expect("the archive is open");
            let s = mangrove_d3d12::archive::state().expect("the archive is open");
            Some((written.written, s))
        } else {
            None
        };
        let (written, s) = state.unwrap_or_default();
        let ms: Vec<String> = create_ms.iter().map(|m| format!("{m:.2}")).collect();
        println!(
            "archive-child: hits={} misses={} added={} written={written} shards={} removed={} hit_us={} miss_us={} create_ms={} outputs={} folder={}",
            s.hits,
            s.misses,
            s.added,
            s.shards,
            s.removed,
            s.hit_us,
            s.miss_us,
            ms.join(","),
            outputs.join(","),
            s.folder.replace(' ', "%20"),
        );
    }
}

fn graphics_desc(
    root: &ID3D12RootSignature,
    vs: &ID3DBlob,
    ps: &ID3DBlob,
) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed interface pointer, valid while `root` lives.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: bytecode(vs),
        PS: bytecode(ps),
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 0,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    }
}

/// An 8x4 viewport and scissor, and a triangle list.
fn viewport(l: &ID3D12GraphicsCommandList) {
    // SAFETY: plain recording calls.
    unsafe {
        l.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        l.RSSetViewports(&[D3D12_VIEWPORT {
            Width: 8.0,
            Height: 4.0,
            MaxDepth: 1.0,
            ..Default::default()
        }]);
        l.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: 8,
            bottom: 4,
        }]);
    }
}

/// The root signature of every pipeline here: a buffer at u0.
fn root(device: &ID3D12Device) -> ID3D12RootSignature {
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: params.as_ptr(),
                ..Default::default()
            },
        },
    };
    // SAFETY: plain D3D12 calls; the description and blob outlive them.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &desc,
            &mut blob,
            std::ptr::null_mut(),
        )
        .ok()
        .expect("a root signature");
        let blob = blob.expect("a root signature");
        device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature")
    }
}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, len: u64, uav: bool) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: heap,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: len,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: if uav {
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                    } else {
                        D3D12_RESOURCE_FLAG_NONE
                    },
                    ..Default::default()
                },
                if heap == D3D12_HEAP_TYPE_READBACK {
                    D3D12_RESOURCE_STATE_COPY_DEST
                } else {
                    D3D12_RESOURCE_STATE_COMMON
                },
                None,
                &mut r,
            )
            .expect("a buffer");
    }
    r.expect("a buffer")
}

/// The buffer's first `n` words (our buffers are shared memory, mappable).
fn words(r: &ID3D12Resource, n: usize) -> Vec<u32> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mapped buffer of at least `n` words.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        std::slice::from_raw_parts(p.cast::<u32>(), n).to_vec()
    }
}

fn fill(r: &ID3D12Resource, value: u32) {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mapped buffer of 4096 bytes.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        std::slice::from_raw_parts_mut(p.cast::<u32>(), 1024).fill(value);
    }
}

/// Records `record` in a list, runs it and waits.
fn execute(device: &ID3D12Device, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    // SAFETY: plain D3D12 calls on objects that outlive them.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a list");
        record(&list);
        list.Close().expect("closed");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("signalled");
        let began = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            assert!(began.elapsed().as_secs() < 20, "the work is done");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Draws with `pso` into an 8x4 RGBA8 target cleared to a colour, and its
/// texels.
fn draw_into_target(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
) -> Vec<u32> {
    // SAFETY: plain D3D12 calls; descriptions and resources outlive them.
    unsafe {
        let mut texture: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 8,
                    Height: 4,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut texture,
            )
            .expect("a target");
        let texture = texture.expect("a target");
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("an RTV heap");
        let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&texture, None, rtv);
        let back = buffer(device, D3D12_HEAP_TYPE_READBACK, 256 * 4, false);
        execute(device, |l| {
            l.ClearRenderTargetView(rtv, &[0.25, 0.5, 0.75, 1.0], None);
            l.SetGraphicsRootSignature(root);
            l.SetPipelineState(pso);
            viewport(l);
            l.OMSetRenderTargets(1, Some(&rtv), false, None);
            l.DrawInstanced(3, 1, 0, 0);
            l.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&texture),
                        Subresource: 0,
                        StateBefore: D3D12_RESOURCE_STATE_RENDER_TARGET,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            }]);
            l.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 8,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                },
                None,
            );
        });
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("mapped");
        (0..4)
            .flat_map(|row| {
                std::slice::from_raw_parts(p.cast::<u8>().add(row * 256).cast::<u32>(), 8).to_vec()
            })
            .collect()
    }
}
