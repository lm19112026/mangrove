//! A submission's lists encoded on several threads
//! (`MANGROVE_D3D12_ENCODE_THREADS`, `parallel.rs`) run on the GPU in the
//! order of the lists: each list folds its own number into every word of a
//! buffer (`x = x * 3 + i`, which tells any other order apart), the first
//! after a slow loop, then copies the buffer on into another that the next
//! list folds in turn. This file's process asks for four threads and parts
//! of a single command, so every submission of several lists is cut.
//!
//! With the Metal route's Wine:
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --test parallel`.
//! Skipped where winemetal is not installed.

#![cfg(windows)]

use std::time::Instant;

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

/// Words of the buffers.
const N: u32 = 4096;

/// `x = x * 3 + value` over the first `n` words of a buffer, read through
/// t0 and written through u0, after `iterations` steps of a hash the
/// compiler cannot drop (`zero` is 0 at run time).
const FOLD: &str = r#"
RWByteAddressBuffer dst : register(u0);
StructuredBuffer<uint> src : register(t0);
cbuffer Args : register(b0) { uint value; uint iterations; uint zero; uint n; };
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    uint h = i;
    for (uint k = 0; k < iterations; k++) { h = h * 1664525u + 1013904223u; }
    if (i < n) { dst.Store(i * 4, src[i] * 3u + value + (h & zero)); }
}
"#;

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

fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("parallel"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = made {
        let text = errors.map(|b| {
            // SAFETY: the blob's own bytes.
            unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(
                    b.GetBufferPointer().cast::<u8>(),
                    b.GetBufferSize(),
                ))
                .into_owned()
            }
        });
        panic!("{e}: {text:?}");
    }
    code.expect("bytecode")
}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE) -> ID3D12Resource {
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
                    Width: u64::from(N) * 4,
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

fn words(r: &ID3D12Resource) -> Vec<u32> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mapped buffer of `N` words.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        std::slice::from_raw_parts(p.cast::<u32>(), N as usize).to_vec()
    }
}

fn fill(r: &ID3D12Resource, v: u32) {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mapped buffer of `N` words.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        std::slice::from_raw_parts_mut(p.cast::<u32>(), N as usize).fill(v);
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

#[test]
fn lists_encoded_on_several_threads_run_in_their_order() {
    // SAFETY: set before anything of d3d12 reads them, in this test's own
    // process (its only test).
    unsafe {
        std::env::set_var("MANGROVE_D3D12_ENCODE_THREADS", "4");
        std::env::set_var("MANGROVE_D3D12_ENCODE_PART_MIN", "1");
    }
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let constants = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 4,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let uav = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let srv = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        ..uav
    };
    let params = [constants, uav, srv];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    // SAFETY: plain D3D12 calls; descriptions, blobs and resources outlive
    // them.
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
        let root: ID3D12RootSignature = device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature");
        let code = compile(FOLD);
        let fold: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline");
        // With `MANGROVE_ASYNC_QUEUE=1` a compute queue makes the second
        // lane, which must not keep the first lane's submissions on one
        // thread under `MANGROVE_ENCODE_PARALLEL`.
        let compute: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("a compute queue");
        let direct: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        // `MANGROVE_TEST_LANE=1` (with `MANGROVE_ASYNC_QUEUE=1` and
        // `MANGROVE_ENCODE_LANE_PARTS=1`): the lists are compute lists run on
        // the compute queue, the second lane, and must come out the same.
        let on_lane = std::env::var("MANGROVE_TEST_LANE").is_ok_and(|v| v == "1");
        let (queue, list_type) = if on_lane {
            (compute, D3D12_COMMAND_LIST_TYPE_COMPUTE)
        } else {
            (direct, D3D12_COMMAND_LIST_TYPE_DIRECT)
        };
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        // Two buffers the lists take turns on: list i folds `i` into
        // bufs[i % 2], then copies it into bufs[(i + 1) % 2].
        let bufs = [
            buffer(&device, D3D12_HEAP_TYPE_DEFAULT),
            buffer(&device, D3D12_HEAP_TYPE_DEFAULT),
        ];
        const LISTS: u32 = 12;
        let lists: Vec<Option<ID3D12CommandList>> = (0..LISTS)
            .map(|i| {
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(list_type)
                    .expect("an allocator");
                let l: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, list_type, &allocator, None)
                    .expect("a list");
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&fold);
                let (from, to) = (&bufs[(i % 2) as usize], &bufs[((i + 1) % 2) as usize]);
                // The first list is slow: a later part that ran beside it
                // would fold its number in first.
                let iterations = if i == 0 { 200_000 } else { 0 };
                let args = [i + 1, iterations, 0, N];
                l.SetComputeRoot32BitConstants(0, 4, args.as_ptr().cast(), 0);
                l.SetComputeRootUnorderedAccessView(1, from.GetGPUVirtualAddress());
                l.SetComputeRootShaderResourceView(2, from.GetGPUVirtualAddress());
                l.Dispatch(N / 64, 1, 1);
                l.ResourceBarrier(&[uav_barrier()]);
                l.CopyBufferRegion(to, 0, from, 0, u64::from(N) * 4);
                l.ResourceBarrier(&[uav_barrier()]);
                l.Close().expect("closed");
                Some(l.cast().expect("a command list"))
            })
            .collect();
        let expected = (0..LISTS).fold(5u32, |x, i| x.wrapping_mul(3).wrapping_add(i + 1));
        let before = mangrove_d3d12::encoded_parts();
        for round in 1..=8u64 {
            fill(&bufs[0], 5);
            fill(&bufs[1], 0);
            queue.ExecuteCommandLists(&lists);
            queue.Signal(&fence, round).expect("signalled");
            let began = Instant::now();
            while fence.GetCompletedValue() < round {
                assert!(began.elapsed().as_secs() < 30, "round {round} is done");
                std::thread::yield_now();
            }
            let got = words(&bufs[(LISTS % 2) as usize]);
            let wrong = got.iter().filter(|&&w| w != expected).count();
            assert_eq!(
                wrong, 0,
                "round {round}: {wrong} of {N} words are not {expected:#x} (first {:#x})",
                got[0]
            );
        }
        let parts = mangrove_d3d12::encoded_parts() - before;
        // `MANGROVE_ENCODE_PARALLEL=check`: planned and counted, not run.
        let check = std::env::var("MANGROVE_ENCODE_PARALLEL").is_ok_and(|v| v.starts_with("check"));
        // The older `MANGROVE_D3D12_ENCODE_THREADS` switch is strict: with
        // Metal 4 runs (`MANGROVE_METAL4=1`) it keeps a submission on one
        // thread (`parallel::plan`); only `MANGROVE_ENCODE_PARALLEL` cuts them.
        let strict_metal4 = std::env::var("MANGROVE_METAL4").is_ok_and(|v| v != "0")
            && std::env::var_os("MANGROVE_ENCODE_PARALLEL").is_none();
        if check {
            assert_eq!(parts, 0, "check mode runs nothing in parallel");
        } else if strict_metal4 {
            assert_eq!(
                parts, 0,
                "strict threads and Metal 4 runs stay on one thread"
            );
        } else {
            assert!(
                parts >= 8,
                "the submissions were cut into parts ({parts} on threads)"
            );
        }
    }
}

/// The root signature (constants, a UAV, an SRV) and the fold pipeline.
///
/// # Safety
/// Plain D3D12 calls on `device`.
unsafe fn fold_pipeline(device: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let constants = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 4,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let uav = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let srv = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        ..uav
    };
    let params = [constants, uav, srv];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: the description and the out-pointer live through the call.
    unsafe {
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &desc,
            &mut blob,
            std::ptr::null_mut(),
        )
        .ok()
        .expect("a root signature");
    }
    let blob = blob.expect("a root signature");
    // SAFETY: the blob's bytes live through the calls.
    unsafe {
        let root: ID3D12RootSignature = device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature");
        let code = compile(FOLD);
        let fold: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline");
        (root, fold)
    }
}

/// A measurement, not a check: one `ExecuteCommandLists` of a frame-shaped
/// submission (24 lists, each 40 dispatches and 6 copies behind barriers:
/// ~1,100 encoders), the best of 30 rounds, in ms. Run alone, once per
/// setting, with `--ignored --nocapture --test-threads=1`:
/// no `MANGROVE_ENCODE_PARALLEL` (one thread), `=2`, `=3`, `=4`, with
/// `MANGROVE_D3D12_ENCODE_PART_MIN=64`.
#[test]
#[ignore = "a measurement: run alone"]
fn a_frame_shaped_submission_encodes_faster_in_parts() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    // SAFETY: plain D3D12 calls; the objects outlive them.
    unsafe {
        let (root, fold) = fold_pipeline(&device);
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        let bufs = [
            buffer(&device, D3D12_HEAP_TYPE_DEFAULT),
            buffer(&device, D3D12_HEAP_TYPE_DEFAULT),
        ];
        const LISTS: u32 = 24;
        let lists: Vec<Option<ID3D12CommandList>> = (0..LISTS)
            .map(|i| {
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("an allocator");
                let l: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .expect("a list");
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&fold);
                let (from, to) = (&bufs[(i % 2) as usize], &bufs[((i + 1) % 2) as usize]);
                for k in 0..40u32 {
                    let args = [i + 1 + k, 0, 0, N];
                    l.SetComputeRoot32BitConstants(0, 4, args.as_ptr().cast(), 0);
                    l.SetComputeRootUnorderedAccessView(1, from.GetGPUVirtualAddress());
                    l.SetComputeRootShaderResourceView(2, from.GetGPUVirtualAddress());
                    l.Dispatch(N / 64, 1, 1);
                    l.ResourceBarrier(&[uav_barrier()]);
                    if k % 7 == 0 {
                        l.CopyBufferRegion(to, 0, from, 0, u64::from(N) * 4);
                        l.ResourceBarrier(&[uav_barrier()]);
                    }
                }
                l.Close().expect("closed");
                Some(l.cast().expect("a command list"))
            })
            .collect();
        let mut best = f64::MAX;
        let mut round = 0u64;
        for _ in 0..30 {
            round += 1;
            fill(&bufs[0], 5);
            fill(&bufs[1], 0);
            let began = Instant::now();
            queue.ExecuteCommandLists(&lists);
            best = best.min(began.elapsed().as_secs_f64() * 1e3);
            queue.Signal(&fence, round).expect("signalled");
            let waited = Instant::now();
            while fence.GetCompletedValue() < round {
                assert!(waited.elapsed().as_secs() < 30, "round {round} is done");
                std::thread::yield_now();
            }
        }
        eprintln!(
            "BENCH ExecuteCommandLists of {LISTS} lists: best {best:.2} ms (MANGROVE_ENCODE_PARALLEL={:?})",
            std::env::var("MANGROVE_ENCODE_PARALLEL").ok()
        );
    }
}
