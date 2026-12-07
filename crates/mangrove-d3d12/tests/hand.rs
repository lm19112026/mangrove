//! Hand kernels against the converter, on the recorded inputs (night/hand,
//! `src/hand.rs`): every program whose DXIL container the dump folder holds
//! runs twice — once through the converter's path, once through its hand
//! kernel — over the same seeded buffers, and their words are compared. A
//! hand kernel ships only bit-identical; the test says so per program, and
//! one whose kernel is missing or refuses to compile is reported as a
//! fallback rather than a failure.
//!
//! The dump folder (`MANGROVE_TEST_SHADER_DUMP`, else the bench cache's
//! `shader-dump-mt772` under the home folder) holds the recorded shaders,
//! not their buffers, so the buffers are seeded here: an LCG keyed by the
//! digest and the buffer's role, the same bytes for both pipelines, and a
//! rerun reproduces them. The kernels' loop bounds come from words in those
//! buffers, and every loop is bounded (chunks of at most 256, eight inner
//! iterations, an atomic index under a mask), so no seed makes the work run
//! long.
//!
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test hand -- --nocapture`
//! (one test at a time under the Metal route's Wine).

#![cfg(windows)]

use std::path::PathBuf;

use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// The programs whose hand kernel claims bit-identity: only these fail the
/// test on a difference (the others are stubs and report theirs).
const CLAIMED: &[&str] = &[
    "0c8b5a8c0c8c585e",
    "bbbdac8631066c48",
    "9b701b272a2544dc",
    "ef070121145965cd",
];

/// The recorded programs to try: their DXIL digest (the dump's file name)
/// and the dispatch's groups. The lighting kernel (`6ac9…`, tg [32, 1, 1],
/// with the static-sampler table) joins when its transcription lands; its
/// root signature has a fifth parameter.
/// One seeding of the buffers: the data buffer's words masked, its words
/// 4..8 (the tile kernels' sizes, item count and start chunk), the mask and
/// the forced bits of the format words (the first SRV's words: bit 29 says
/// "valid"), and a salt that changes every random word.
#[derive(Clone, Copy, Debug)]
struct Variant {
    mask: u32,
    size0: u32,
    count: u32,
    size1: u32,
    chunk: u32,
    fmt_mask: u32,
    fmt_or: u32,
    salt: u64,
}

/// Seedings to try: a program is compared on every one, and only those
/// where the converter's program changed something count as proof.
fn variants() -> Vec<Variant> {
    let mut all = Vec::new();
    for salt in 0..6u64 {
        for (mask, fmt_mask, fmt_or, dim) in [
            (0x3FF, 0x2000_0003, 0x2000_0001, 16),
            (0xFF, 0x2070_0007, 0x2000_0001, 8),
            (0xFFFF, 0x2003_C003, 0x2000_0001, 32),
            (0x3F, 0x2FFF_000F, 0x2000_0001, 16),
        ] {
            all.push(Variant {
                mask,
                size0: dim,
                count: 200 + 8 * salt as u32,
                size1: dim,
                chunk: salt as u32 & 1,
                fmt_mask,
                fmt_or,
                salt,
            });
        }
    }
    all
}

/// (digest, groups x y z, root constant words).
const PROGRAMS: [(&str, u32, u32, u32, u32); 5] = [
    ("0c8b5a8c0c8c585e", 4, 4, 1, 8),
    ("bbbdac8631066c48", 8, 8, 1, 8),
    ("9b701b272a2544dc", 8, 8, 1, 8),
    ("ef070121145965cd", 4, 4, 1, 8),
    ("8779e238a75f9ce3", 4, 1, 1, 12),
];

/// The descriptor heap's descriptors. The kernels index the heap with
/// `(w + 96) >> 5`, `(w + 32) >> 5` and `w >> 5` of the constant's word 4;
/// the seeding keeps that word under [`W4_BOUND`], so every index is under
/// [`HEAP_DESCRIPTORS`].
const HEAP_DESCRIPTORS: u32 = 64;
/// The constant's word 4 bound: `(1920 + 96) >> 5 == 63`.
const W4_BOUND: u32 = 1921;
/// The seeded buffers' words (4 KiB each).
const INPUT_WORDS: usize = 1024;
/// The UAV's words: the atomics index under a mask below 16384 and the
/// stores below that; the rest is room for what the transcription shows.
const UAV_WORDS: usize = 65_536;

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

/// The dump folder, or `None`: `MANGROVE_TEST_SHADER_DUMP`, else the bench
/// cache's `shader-dump-mt772` under the home folder.
fn dump_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("MANGROVE_TEST_SHADER_DUMP") {
        return Some(dir.into());
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let mut dir = PathBuf::from(home);
    dir.push("Library/Caches/mangrove-bench/shader-dump-mt772");
    dir.exists().then_some(dir)
}

/// The root signature of the recorded programs: the 32-byte constant block
/// and the SRV, SRV and UAV root descriptors, at the registers and spaces
/// the converter's reflection lists for all of them.
fn root(device: &ID3D12Device, words: u32) -> ID3D12RootSignature {
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: words,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 255,
                    RegisterSpace: 1,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 2,
                    RegisterSpace: 2,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 1,
                    RegisterSpace: 2,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 4,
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

fn buffer(device: &ID3D12Device, len: u64) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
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
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .expect("a buffer");
    }
    r.expect("a buffer")
}

/// Seeded words: splitmix64 over the key and the index, so both pipelines
/// see the same bytes and a rerun reproduces them.
fn seed(words: &mut [u32], key: u64) {
    for (k, w) in words.iter_mut().enumerate() {
        let mut x = key.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        *w = (x ^ (x >> 31)) as u32;
    }
}

/// The seeding key of one buffer: FNV-1a over the digest and a role number.
fn key_of(digest: &str, role: u64) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for b in digest.bytes().chain(role.to_le_bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// One program's buffers: the seeded inputs, the UAV, and the descriptor
/// heap whose every entry describes the data buffer (the kernels' three
/// descriptor lookups and their stores then all land there, as in the
/// title, where they land in one region of one heap).
struct Wires {
    data: ID3D12Resource,
    srv0: ID3D12Resource,
    srv1: ID3D12Resource,
    uav: ID3D12Resource,
    heap: ID3D12DescriptorHeap,
    consts: Vec<u32>,
}

impl Wires {
    fn new(device: &ID3D12Device, digest: &str, words: u32) -> Wires {
        let data = buffer(device, (INPUT_WORDS * 4) as u64);
        let srv0 = buffer(device, (INPUT_WORDS * 4) as u64);
        let srv1 = buffer(device, (INPUT_WORDS * 4) as u64);
        let uav = buffer(device, (UAV_WORDS * 4) as u64);
        let (heap, cpu, step) = {
            // SAFETY: plain D3D12 calls; the description outlives them.
            unsafe {
                let heap: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: HEAP_DESCRIPTORS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .expect("a heap");
                let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                let step = device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize;
                (heap, cpu, step)
            }
        };
        for k in 0..HEAP_DESCRIPTORS as usize {
            // SAFETY: every entry a CPU handle of the heap, the buffer live.
            unsafe {
                device.CreateShaderResourceView(
                    &data,
                    Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: 0,
                                NumElements: INPUT_WORDS as u32,
                                StructureByteStride: 0,
                                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            },
                        },
                    }),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: cpu + k * step,
                    },
                );
            }
        }
        let mut consts = vec![0u32; words as usize];
        seed(&mut consts, key_of(digest, 0));
        // The descriptor-heap base the kernels index with: under the bound,
        // so every index is a descriptor of the heap above.
        consts[4] %= W4_BOUND;
        Wires {
            data,
            srv0,
            srv1,
            uav,
            heap,
            consts,
        }
    }

    /// The words every run starts from, in the order the output has: the UAV
    /// (zeros), then the three inputs. `variant` shapes the data buffer: its
    /// words are masked, and words 4..8 are the loop bounds the tile kernels
    /// read.
    fn initial(&self, digest: &str, variant: Variant) -> Vec<u32> {
        let mut all = vec![0u32; UAV_WORDS + 3 * INPUT_WORDS];
        let (uav, rest) = all.split_at_mut(UAV_WORDS);
        let _ = uav;
        let (data, rest) = rest.split_at_mut(INPUT_WORDS);
        let (srv0, srv1) = rest.split_at_mut(INPUT_WORDS);
        seed(data, key_of(digest, 1) ^ variant.salt);
        for w in data.iter_mut() {
            *w &= variant.mask;
        }
        data[4] = variant.size0;
        data[5] = variant.count;
        data[6] = variant.size1;
        data[7] = variant.chunk;
        seed(srv0, key_of(digest, 2) ^ variant.salt);
        for w in srv0.iter_mut() {
            *w = (*w & variant.fmt_mask) | variant.fmt_or;
        }
        seed(srv1, key_of(digest, 3) ^ variant.salt);
        all
    }

    /// Seeds the inputs afresh (the kernels write to them), zeroes the UAV,
    /// dispatches `groups` threadgroups of `pso`, and the words of
    /// everything the kernel can write: the UAV, then the three inputs.
    fn dispatch(
        &self,
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        pso: &ID3D12PipelineState,
        digest: &str,
        groups: (u32, u32, u32),
        variant: Variant,
    ) -> (Vec<u32>, Vec<u32>) {
        self.dispatch_reps(device, root, pso, digest, groups, variant, 1)
            .0
    }

    /// `reps` dispatches in one list; the output, the initial words and the
    /// wall time of the submission (execute to fence) in microseconds.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_reps(
        &self,
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        pso: &ID3D12PipelineState,
        digest: &str,
        groups: (u32, u32, u32),
        variant: Variant,
        reps: u32,
    ) -> ((Vec<u32>, Vec<u32>), f64) {
        let micros;
        let initial = self.initial(digest, variant);
        {
            // SAFETY: our buffers are shared memory, mappable.
            unsafe {
                let mut p = std::ptr::null_mut();
                for (buffer, words) in [
                    (&self.uav, &initial[..UAV_WORDS]),
                    (&self.data, &initial[UAV_WORDS..UAV_WORDS + INPUT_WORDS]),
                    (
                        &self.srv0,
                        &initial[UAV_WORDS + INPUT_WORDS..UAV_WORDS + 2 * INPUT_WORDS],
                    ),
                    (&self.srv1, &initial[UAV_WORDS + 2 * INPUT_WORDS..]),
                ] {
                    buffer.Map(0, None, Some(&mut p)).expect("mapped");
                    std::slice::from_raw_parts_mut(p.cast::<u32>(), words.len())
                        .copy_from_slice(words);
                }
            }
        }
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
            list.SetComputeRootSignature(root);
            list.SetPipelineState(pso);
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRoot32BitConstants(
                0,
                self.consts.len() as u32,
                self.consts.as_ptr().cast(),
                0,
            );
            list.SetComputeRootShaderResourceView(1, self.srv0.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, self.srv1.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, self.uav.GetGPUVirtualAddress());
            for _ in 0..reps {
                list.Dispatch(groups.0, groups.1, groups.2);
            }
            list.Close().expect("closed");
            let submitted = std::time::Instant::now();
            queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            queue.Signal(&fence, 1).expect("signalled");
            let began = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                assert!(began.elapsed().as_secs() < 60, "the work is done");
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            micros = submitted.elapsed().as_secs_f64() * 1e6;
        }
        // SAFETY: our buffers are shared memory, mappable.
        unsafe {
            let mut p = std::ptr::null_mut();
            let mut out = Vec::with_capacity(UAV_WORDS + 3 * INPUT_WORDS);
            self.uav.Map(0, None, Some(&mut p)).expect("mapped");
            out.extend_from_slice(std::slice::from_raw_parts(p.cast::<u32>(), UAV_WORDS));
            self.data.Map(0, None, Some(&mut p)).expect("mapped");
            out.extend_from_slice(std::slice::from_raw_parts(p.cast::<u32>(), INPUT_WORDS));
            self.srv0.Map(0, None, Some(&mut p)).expect("mapped");
            out.extend_from_slice(std::slice::from_raw_parts(p.cast::<u32>(), INPUT_WORDS));
            self.srv1.Map(0, None, Some(&mut p)).expect("mapped");
            out.extend_from_slice(std::slice::from_raw_parts(p.cast::<u32>(), INPUT_WORDS));
            ((out, initial), micros)
        }
    }
}

/// The description's non-owning root signature field for `root`: the
/// interface pointer itself. `root` is a reference, so the copy must read
/// through it: `transmute_copy(&root)` would copy the address of the
/// reference (one indirection too many), and the device's cast then
/// calls through a heap word (execute fault at the real vtable).
fn root_field(root: &ID3D12RootSignature) -> std::mem::ManuallyDrop<Option<ID3D12RootSignature>> {
    // SAFETY: an interface is one non-null pointer; the copy is not owned.
    unsafe { std::mem::transmute_copy(root) }
}

/// The compute pipeline of the DXIL container `input` under `root`.
fn pso(device: &ID3D12Device, root: &ID3D12RootSignature, input: &[u8]) -> ID3D12PipelineState {
    // SAFETY: plain D3D12 calls; the description, the root and the bytecode
    // outlive them.
    unsafe {
        device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: root_field(root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: input.as_ptr().cast(),
                    BytecodeLength: input.len(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline")
    }
}

/// Regression for the page fault of the hand test: the description's field
/// holds the interface pointer (whose first word is the method table, a
/// static of the library), not the address of a local holding it.
#[test]
fn root_field_is_the_interface_pointer() {
    let Some(device) = device() else {
        println!("hand: skipped (no device)");
        return;
    };
    let root = root(&device, 8);
    let field = root_field(&root);
    let held = field.as_ref().expect("a root signature");
    assert_eq!(
        windows::core::Interface::as_raw(held),
        windows::core::Interface::as_raw(&root)
    );
    // SAFETY: the live interface's pointer and method table.
    let (table, again) = unsafe {
        let raw = windows::core::Interface::as_raw(held);
        let table = *(raw as *const *const usize);
        (
            table,
            *(windows::core::Interface::as_raw(&root) as *const *const usize),
        )
    };
    assert_eq!(table, again);
    // The table's first entry is code, and a pointer to a local would
    // instead hold the heap address of the interface.
    assert_ne!(
        table as usize,
        windows::core::Interface::as_raw(&root) as usize
    );
}

#[test]
fn hand_matches_converter() {
    let Some(device) = device() else {
        println!("hand: skipped (no device)");
        return;
    };
    let Some(dir) = dump_dir() else {
        println!("hand: skipped (no dump folder)");
        return;
    };
    for (digest, gx, gy, gz, words) in PROGRAMS {
        let input = std::fs::read(dir.join(format!("{digest}.in")))
            .unwrap_or_else(|why| panic!("reading {digest}.in: {why}"));
        let root = root(&device, words);
        let wires = Wires::new(&device, digest, words);
        // The hand switch, which `hand::pipeline` reads per call: one
        // process makes both pipelines. SAFETY: nothing else reads the
        // environment while these calls run.
        let set_hand = |on: bool| unsafe {
            if on {
                std::env::set_var("MANGROVE_HANDMETAL", "1");
                // Unproven kernels run only when named: the test is what
                // proves them.
                std::env::set_var("MANGROVE_HANDMETAL_HASHES", digest);
            } else {
                std::env::remove_var("MANGROVE_HANDMETAL");
            }
        };
        set_hand(false);
        let converted = pso(&device, &root, &input);
        set_hand(true);
        let hand = pso(&device, &root, &input);
        set_hand(false);
        if !mangrove_d3d12::hand::made(digest) {
            println!("{digest}: the hand kernel fell back to the converter");
            continue;
        }
        let mut proven = 0usize;
        let mut differing_all = 0usize;
        let all = variants();
        for variant in &all {
            let (want, initial) =
                wires.dispatch(&device, &root, &converted, digest, (gx, gy, gz), *variant);
            let (got, _) = wires.dispatch(&device, &root, &hand, digest, (gx, gy, gz), *variant);
            assert_eq!(want.len(), got.len());
            // A comparison of two untouched buffers proves nothing: count
            // the words the converter's program changed.
            let wrote = want.iter().zip(&initial).filter(|(w, i)| w != i).count();
            let mut differing = 0usize;
            let mut first = None;
            for (k, (a, b)) in want.iter().zip(&got).enumerate() {
                if a != b {
                    differing += 1;
                    first.get_or_insert((k, *a, *b));
                }
            }
            if wrote > 0 {
                proven += 1;
            }
            differing_all += differing;
            match first {
                None => println!(
                    "{digest}: {variant:?}: converter changed {wrote} words, bit-identical ({} words)",
                    want.len()
                ),
                Some((k, a, b)) => println!(
                    "{digest}: {variant:?}: converter changed {wrote} words, {differing} of {} differ, first at {k}: {a:#010x} != {b:#010x}",
                    want.len()
                ),
            }
        }
        // Wall time per dispatch (execute to fence over a list of 64, best of
        // 3; includes the memory barrier the layer puts between dispatches).
        let best = |pso: &ID3D12PipelineState| {
            (0..3)
                .map(|_| {
                    wires
                        .dispatch_reps(&device, &root, pso, digest, (gx, gy, gz), all[0], 64)
                        .1
                        / 64.0
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{digest}: us per dispatch: converter {:.1}, hand {:.1}",
            best(&converted),
            best(&hand)
        );
        println!(
            "{digest}: {proven} of {} seedings made the converter's program write",
            all.len()
        );
        if CLAIMED.contains(&digest) {
            assert!(
                proven > 0,
                "{digest}: the converter's program wrote nothing under any seeding, so the comparison proves nothing"
            );
            assert_eq!(
                differing_all, 0,
                "{digest}: the hand kernel is not bit-identical"
            );
        }
    }
}
