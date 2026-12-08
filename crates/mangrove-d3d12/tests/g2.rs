//! G2 (`g2`): compute dispatches of one encoder that overlap where nothing
//! they reach is shared (`MANGROVE_COMPUTE_CONCURRENT`), and a memory
//! barrier where something is: dependent chains through root views, through
//! descriptor tables and through typed views of one buffer come out exact in
//! every mode, and the counters (`MANGROVE_G2_COUNT=1`) say which barriers
//! stand. Run through the Metal route's Wine with `MANGROVE_G2_COUNT=1`, once
//! per mode: `MANGROVE_COMPUTE_CONCURRENT` unset, `check` and `1`, and with
//! `MANGROVE_METAL4=1` and `MANGROVE_BARRIER_PRECISE=1`:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test g2 -- --test-threads=1`.

#![cfg(windows)]
#![cfg(windows)]

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

/// Our device, or `None` where Metal is not reachable.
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

/// A default-heap buffer of `len` bytes that shaders may write.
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

/// The buffer's first `n` words (our buffers are shared memory, mappable).
fn words(r: &ID3D12Resource, n: usize) -> Vec<u32> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mapped buffer of at least `n` words.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        std::slice::from_raw_parts(p.cast::<u32>(), n).to_vec()
    }
}

fn fill(r: &ID3D12Resource, values: &[u32]) {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mapped buffer of at least `values.len()` words.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        std::ptr::copy_nonoverlapping(values.as_ptr(), p.cast::<u32>(), values.len());
    }
}

/// `source`'s `main` compiled for `cs_5_1`, as Mangrove compiles its passes.
fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("tables"),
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

/// One range of a table: `kind`, register `register` (space 0), one
/// descriptor, appended.
fn range(kind: D3D12_DESCRIPTOR_RANGE_TYPE, register: u32) -> D3D12_DESCRIPTOR_RANGE1 {
    D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: 1,
        BaseShaderRegister: register,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    }
}

fn table(ranges: &[D3D12_DESCRIPTOR_RANGE1]) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: ranges.len() as u32,
                pDescriptorRanges: ranges.as_ptr(),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

fn root_uav(register: u32) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A compute pipeline of `source` with a root signature of `params`.
fn pipeline(
    device: &ID3D12Device,
    source: &str,
    params: &[D3D12_ROOT_PARAMETER1],
) -> (ID3D12RootSignature, ID3D12PipelineState) {
    pipeline_with(device, source, params, &[])
}

/// As [`pipeline`], with static samplers.
fn pipeline_with(
    device: &ID3D12Device,
    source: &str,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: if samplers.is_empty() {
                    std::ptr::null()
                } else {
                    samplers.as_ptr()
                },
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let code = compile(source);
    // SAFETY: plain D3D12 calls; the descriptions and blobs outlive them.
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
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline");
        (root, pso)
    }
}

/// A shader-visible view heap of `n` slots: the heap, its first CPU and
/// GPU handles and the step between slots.
fn view_heap(device: &ID3D12Device, n: u32) -> (ID3D12DescriptorHeap, usize, u64, u32) {
    // SAFETY: plain D3D12 calls.
    unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: n,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("a heap");
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let gpu = heap.GetGPUDescriptorHandleForHeapStart().ptr;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        (heap, cpu, gpu, step)
    }
}

/// A raw view description over `words` words of a buffer.
fn raw_uav(words: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: words,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    }
}

fn raw_srv(words: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: words,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    }
}

/// Records what `record` puts in a fresh compute list after binding
/// `root` and `pso`, runs it and waits for it.
fn run(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) {
    // SAFETY: plain D3D12 calls on objects that outlive them.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
            .expect("a list");
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        record(&list);
        list.Close().expect("closed");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("signalled");
        // No event: waits until the work is done.
        fence
            .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
            .expect("waited");
        assert_eq!(fence.GetCompletedValue(), 1, "the work is done");
    }
}

fn typed_uav(first: u64, n: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: n,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    }
}

fn root_srv(register: u32) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

fn root_consts(register: u32, n: u32) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: register,
                RegisterSpace: 0,
                Num32BitValues: n,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// `n` words at the buffer's start.
fn counts() -> Vec<u64> {
    mangrove_d3d12::g2_counts()
}

/// The G2 counters' change over `f`: (encoders, dispatches, after the first,
/// barriers called for, barriers not called for, none and called for, none
/// and not called for, overlapped, concurrent encoders).
fn delta(f: impl FnOnce()) -> [u64; 9] {
    let before = counts();
    f();
    let after = counts();
    let mut out = [0; 9];
    for (o, &i) in out.iter_mut().zip(mangrove_d3d12::G2_INDEX.iter()) {
        *o = after[i] - before[i];
    }
    out
}

fn counting() -> bool {
    std::env::var("MANGROVE_G2_COUNT").is_ok_and(|v| v == "1")
}

fn mode() -> String {
    std::env::var("MANGROVE_COMPUTE_CONCURRENT").unwrap_or_default()
}

/// Dispatches of one buffer that each read and write what the one before it
/// wrote: forty in a row, a barrier before each of the thirty-nine, and
/// every word counted forty.
#[test]
fn a_read_modify_write_chain_over_one_buffer_is_exact_and_fully_barriered() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const INC: &str = r#"
RWBuffer<uint> x : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { x[id.x] = x[id.x] + 1; }
"#;
    const WORDS: usize = 64 * 64;
    const K: u64 = 40;
    let x = buffer(&device, (WORDS * 4) as u64);
    fill(&x, &vec![0; WORDS]);
    let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0)];
    let (root, pso) = pipeline(&device, INC, &[table(&ranges)]);
    let (heap, cpu, gpu, _step) = view_heap(&device, 4);
    // SAFETY: a slot of our heap.
    unsafe {
        device.CreateUnorderedAccessView(
            &x,
            None,
            Some(&typed_uav(0, WORDS as u32)),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        );
    }
    let d = delta(|| {
        // SAFETY: an open list; the heap holds the view.
        run(&device, &root, &pso, |list| unsafe {
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
            for _ in 0..K {
                list.Dispatch(64, 1, 1);
            }
        });
    });
    assert!(
        words(&x, WORDS).iter().all(|&w| w == K as u32),
        "every word counted {K}"
    );
    if counting() {
        assert_eq!(d[2], K - 1, "dispatches after the first: {d:?}");
        assert_eq!(
            d[3],
            K - 1,
            "all of them behind a barrier the accesses call for: {d:?}"
        );
        assert_eq!(d[7], 0, "none overlaps: {d:?}");
    }
}

/// Sixteen dispatches, each on a buffer of its own: no barrier is called for
/// among them, and with `MANGROVE_COMPUTE_CONCURRENT=1` they overlap.
#[test]
fn dispatches_on_buffers_of_their_own_share_an_encoder_and_overlap() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const MARK: &str = r#"
RWByteAddressBuffer x : register(u0);
cbuffer Args : register(b0) { uint mark; };
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { x.Store(id.x * 4, mark + id.x); }
"#;
    const WORDS: usize = 64 * 16;
    const K: usize = 16;
    let bufs: Vec<_> = (0..K)
        .map(|_| buffer(&device, (WORDS * 4) as u64))
        .collect();
    let (root, pso) = pipeline(&device, MARK, &[root_uav(0), root_consts(0, 1)]);
    let d = delta(|| {
        // SAFETY: an open list; live buffers.
        run(&device, &root, &pso, |list| unsafe {
            for (k, b) in bufs.iter().enumerate() {
                list.SetComputeRootUnorderedAccessView(0, b.GetGPUVirtualAddress());
                list.SetComputeRoot32BitConstant(1, 1000 * k as u32, 0);
                list.Dispatch(16, 1, 1);
            }
        });
    });
    for (k, b) in bufs.iter().enumerate() {
        let got = words(b, WORDS);
        assert!(
            got.iter()
                .enumerate()
                .all(|(i, &w)| w == 1000 * k as u32 + i as u32),
            "buffer {k}"
        );
    }
    if counting() {
        assert_eq!(d[2], K as u64 - 1, "dispatches after the first: {d:?}");
        // A kernel of ours (a zeroing or heap pass) may stand between two of
        // them once in a while; the rest of the barriers are not called for.
        assert!(d[3] <= 1, "at most one barrier is called for: {d:?}");
        assert_eq!(d[3] + d[4], K as u64 - 1, "the default's barriers: {d:?}");
        let overlapped = if mode() == "1" {
            K as u64 - 1 - d[3]
        } else {
            0
        };
        assert_eq!(d[7], overlapped, "overlapped in mode {:?}: {d:?}", mode());
    }
}

/// A table's UAV written by one dispatch and its SRV (another slot of the
/// heap, the same buffer) read by the next, which writes a third buffer
/// through a UAV: a barrier stands between them, and the result is exact.
#[test]
fn a_write_through_one_table_slot_and_a_read_through_another_get_a_barrier() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const WRITE: &str = r#"
RWByteAddressBuffer p : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { p.Store(id.x * 4, id.x + 1); }
"#;
    const DOUBLE: &str = r#"
ByteAddressBuffer p : register(t0);
RWByteAddressBuffer q : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { q.Store(id.x * 4, p.Load(id.x * 4) * 2); }
"#;
    const WORDS: usize = 64 * 32;
    let (p, q) = (
        buffer(&device, (WORDS * 4) as u64),
        buffer(&device, (WORDS * 4) as u64),
    );
    let w_ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0)];
    let r_ranges = [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
    ];
    let (root_w, pso_w) = pipeline(&device, WRITE, &[table(&w_ranges)]);
    let (root_r, pso_r) = pipeline(&device, DOUBLE, &[table(&r_ranges)]);
    let (heap, cpu, gpu, step) = view_heap(&device, 8);
    let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: cpu + i * step as usize,
    };
    // SAFETY: slots of our heap.
    unsafe {
        device.CreateUnorderedAccessView(&p, None, Some(&raw_uav(WORDS as u32)), at(0));
        device.CreateShaderResourceView(&p, Some(&raw_srv(WORDS as u32)), at(1));
        device.CreateUnorderedAccessView(&q, None, Some(&raw_uav(WORDS as u32)), at(2));
    }
    let d = delta(|| {
        // SAFETY: an open list; the heap holds the views.
        run(&device, &root_w, &pso_w, |list| unsafe {
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
            list.Dispatch(32, 1, 1);
            list.SetComputeRootSignature(&root_r);
            list.SetPipelineState(&pso_r);
            list.SetComputeRootDescriptorTable(
                0,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: gpu + u64::from(step),
                },
            );
            list.Dispatch(32, 1, 1);
        });
    });
    let got = words(&q, WORDS);
    assert!(
        got.iter()
            .enumerate()
            .all(|(i, &w)| w == 2 * (i as u32 + 1)),
        "q holds twice p"
    );
    if counting() {
        assert_eq!(d[2], 1, "{d:?}");
        assert_eq!(d[3], 1, "a barrier is called for: {d:?}");
    }
}

/// A typed UAV of a buffer (a texture-buffer view of it) written by one
/// dispatch, the buffer read by the next through a root view: a barrier
/// stands between them.
#[test]
fn a_typed_view_write_and_a_root_view_read_of_one_buffer_get_a_barrier() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const WRITE: &str = r#"
RWBuffer<uint> p : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { p[id.x] = id.x * 3 + 1; }
"#;
    const ADD: &str = r#"
ByteAddressBuffer p : register(t0);
RWByteAddressBuffer q : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { q.Store(id.x * 4, p.Load(id.x * 4) + 5); }
"#;
    const WORDS: usize = 64 * 32;
    let (p, q) = (
        buffer(&device, (WORDS * 4) as u64),
        buffer(&device, (WORDS * 4) as u64),
    );
    let w_ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0)];
    let (root_w, pso_w) = pipeline(&device, WRITE, &[table(&w_ranges)]);
    let (root_a, pso_a) = pipeline(&device, ADD, &[root_srv(0), root_uav(0)]);
    let (heap, cpu, gpu, _step) = view_heap(&device, 4);
    // SAFETY: a slot of our heap.
    unsafe {
        device.CreateUnorderedAccessView(
            &p,
            None,
            Some(&typed_uav(0, WORDS as u32)),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        );
    }
    let d = delta(|| {
        // SAFETY: an open list; the heap holds the view.
        run(&device, &root_w, &pso_w, |list| unsafe {
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
            list.Dispatch(32, 1, 1);
            list.SetComputeRootSignature(&root_a);
            list.SetPipelineState(&pso_a);
            list.SetComputeRootShaderResourceView(0, p.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, q.GetGPUVirtualAddress());
            list.Dispatch(32, 1, 1);
        });
    });
    let got = words(&q, WORDS);
    assert!(
        got.iter().enumerate().all(|(i, &w)| w == i as u32 * 3 + 6),
        "q holds p plus five"
    );
    if counting() {
        assert_eq!(d[2], 1, "{d:?}");
        assert_eq!(d[3], 1, "a barrier is called for: {d:?}");
    }
}
