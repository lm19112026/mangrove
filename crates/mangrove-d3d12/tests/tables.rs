//! Compute work reaching buffers through descriptor tables, as Mangrove's
//! own passes do (their shaders compiled by `D3DCompile` for `cs_5_1`,
//! which mangrovemsc converts to DXIL first), beside the same shader through
//! a root view. One thread group of one thread each, writing inside its
//! buffers: nothing that could fault or hang the GPU. Skipped where
//! winemetal is not installed. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test tables`.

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

const STORE: &str = r#"
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() { dst.Store4(0, uint4(0x1234, 0x5678, 0x9abc, 0xdef0)); }
"#;

/// A raw UAV through a root view and through a descriptor table both
/// take a shader's store.
#[test]
fn a_raw_uav_in_a_table_takes_stores() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let want = [0x1234, 0x5678, 0x9abc, 0xdef0];

    let through_root = buffer(&device, 256);
    let (root, pso) = pipeline(&device, STORE, &[root_uav(0)]);
    // SAFETY: a live buffer.
    let va = unsafe { through_root.GetGPUVirtualAddress() };
    // SAFETY: an open list.
    run(&device, &root, &pso, |list| unsafe {
        list.SetComputeRootUnorderedAccessView(0, va);
        list.Dispatch(1, 1, 1);
    });
    assert_eq!(words(&through_root, 4), want, "through a root view");

    let through_table = buffer(&device, 256);
    let uav = [range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0)];
    let (root, pso) = pipeline(&device, STORE, &[table(&uav)]);
    let (heap, cpu, gpu, step) = view_heap(&device, 4);
    // SAFETY: a slot of our heap.
    unsafe {
        device.CreateUnorderedAccessView(
            &through_table,
            None,
            Some(&raw_uav(64)),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + step as usize,
            },
        );
    }
    // SAFETY: an open list; the heap holds the view.
    run(&device, &root, &pso, |list| unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(
            0,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu + u64::from(step),
            },
        );
        list.Dispatch(1, 1, 1);
    });
    assert_eq!(words(&through_table, 4), want, "through a table");
}

/// A table of a raw SRV and a raw UAV (one range each, appended): the
/// shader reads the one and writes the other.
#[test]
fn a_table_reads_one_raw_view_and_writes_the_next() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const COPY: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst.Store(id.x * 4, src.Load(id.x * 4) + 1); }
"#;
    let (src, dst) = (buffer(&device, 256), buffer(&device, 256));
    fill(&src, &[10, 20, 30, 40]);
    let ranges = [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
    ];
    let (root, pso) = pipeline(&device, COPY, &[table(&ranges)]);
    let (heap, cpu, gpu, step) = view_heap(&device, 4);
    // SAFETY: slots of our heap.
    unsafe {
        device.CreateShaderResourceView(
            &src,
            Some(&raw_srv(64)),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        );
        device.CreateUnorderedAccessView(
            &dst,
            None,
            Some(&raw_uav(64)),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + step as usize,
            },
        );
    }
    // SAFETY: an open list; the heap holds the views.
    run(&device, &root, &pso, |list| unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
        list.Dispatch(1, 1, 1);
    });
    assert_eq!(words(&dst, 4), [11, 21, 31, 41]);
}

/// A typed view description of `n` 32-bit unsigned elements from `first`.
fn typed_srv(first: u64, n: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: n,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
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

/// Typed views that start off a 256-byte boundary read and write their own
/// elements. Metal makes a texture-buffer view only at an aligned offset,
/// so ours starts at the boundary below and the descriptor entry carries
/// the elements before the view's first; the converted shader adds them
/// only when the converter is asked to (it then read and wrote from the
/// boundary: elements 0 to 3 here, not 2 to 5 and 3 to 6).
#[test]
fn typed_views_off_a_boundary_read_and_write_their_own_elements() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const TYPED: &str = r#"
Buffer<uint> src : register(t0);
RWBuffer<uint> dst : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] + 1; }
"#;
    let (src, dst) = (buffer(&device, 1024), buffer(&device, 1024));
    let values: Vec<u32> = (0..256).map(|k| 0xa000 + k).collect();
    fill(&src, &values);
    let ranges = [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
    ];
    let (root, pso) = pipeline(&device, TYPED, &[table(&ranges)]);
    let (heap, cpu, gpu, step) = view_heap(&device, 4);
    // SAFETY: slots of our heap.
    unsafe {
        device.CreateShaderResourceView(
            &src,
            Some(&typed_srv(66, 8)),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        );
        device.CreateUnorderedAccessView(
            &dst,
            None,
            Some(&typed_uav(67, 8)),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + step as usize,
            },
        );
    }
    // SAFETY: an open list; the heap holds the views.
    run(&device, &root, &pso, |list| unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
        list.Dispatch(1, 1, 1);
    });
    let got = words(&dst, 72);
    assert_eq!(
        got[64..72],
        [0, 0, 0, 0xa043, 0xa044, 0xa045, 0xa046, 0],
        "elements 66.. read, written from element 67 (all of dst: {got:x?})"
    );
}

/// A 1D texture is sampled and loaded through a `Texture1D` view: the
/// converter reads `Texture1D` as a 2D texture one texel high (Metal's 1D
/// textures take no level of detail), so ours were read as nothing (zeros:
/// GTA's sky probe lost its sun's colour, which a 16-texel 1D texture
/// holds).
#[test]
fn a_1d_texture_is_sampled_and_loaded() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const READ: &str = r#"
Texture1D<float4> src : register(t0);
SamplerState nearest : register(s0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {
    dst.Store4(0, asuint(src.SampleLevel(nearest, 5.5 / 16.0, 0)));
    dst.Store4(16, asuint(src.Load(int2(9, 0))));
}
"#;
    let texel = |k: u32| [k * 16, 255 - k * 16, k, 255];
    let mut texture: Option<ID3D12Resource> = None;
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
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                    Width: 16,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut texture,
            )
            .expect("a 1D texture");
    }
    let texture = texture.expect("a 1D texture");
    let (upload, dst) = (buffer(&device, 256), buffer(&device, 256));
    let texels: Vec<u32> = (0..16)
        .map(|k| {
            let [r, g, b, a] = texel(k);
            r | g << 8 | b << 16 | a << 24
        })
        .collect();
    fill(&upload, &texels);
    let ranges = [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
    ];
    let point = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    };
    let (root, pso) = pipeline_with(&device, READ, &[table(&ranges)], &[point]);
    let (heap, cpu, gpu, step) = view_heap(&device, 4);
    // SAFETY: slots of our heap.
    unsafe {
        device.CreateShaderResourceView(
            &texture,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            }),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        );
        device.CreateUnorderedAccessView(
            &dst,
            None,
            Some(&raw_uav(64)),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + step as usize,
            },
        );
    }
    // SAFETY: an open list; the heap holds the views; the copy's locations
    // name live resources.
    run(&device, &root, &pso, |list| unsafe {
        list.CopyTextureRegion(
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            },
            0,
            0,
            0,
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 16,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            },
            None,
        );
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
        list.Dispatch(1, 1, 1);
    });
    let got: Vec<u32> = words(&dst, 8)
        .into_iter()
        .map(|w| (f32::from_bits(w) * 255.0).round() as u32)
        .collect();
    let want: Vec<u32> = texel(5).into_iter().chain(texel(9)).collect();
    assert_eq!(got, want, "texel 5 sampled, texel 9 loaded");
}

/// A volume texture (a colour-grading LUT's shape) is sampled and loaded
/// through a `Texture3D` view.
#[test]
fn a_3d_texture_is_sampled_and_loaded() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const READ: &str = r#"
Texture3D<float4> src : register(t0);
SamplerState nearest : register(s0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {
    dst.Store4(0, asuint(src.SampleLevel(nearest, float3(1.5, 2.5, 3.5) / 4.0, 0)));
    dst.Store4(16, asuint(src.Load(int4(3, 1, 2, 0))));
}
"#;
    let texel = |x: u32, y: u32, z: u32| [x * 60, y * 60, z * 60, 255];
    let mut texture: Option<ID3D12Resource> = None;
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
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    Width: 4,
                    Height: 4,
                    DepthOrArraySize: 4,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut texture,
            )
            .expect("a volume");
    }
    let texture = texture.expect("a volume");
    let (upload, dst) = (buffer(&device, 4096), buffer(&device, 256));
    // Rows of 256 bytes, slices of four rows.
    let mut words = vec![0u32; 1024];
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                let [r, g, b, a] = texel(x, y, z);
                words[(z * 4 * 64 + y * 64 + x) as usize] = r | g << 8 | b << 16 | a << 24;
            }
        }
    }
    fill(&upload, &words);
    let ranges = [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
    ];
    let nearest = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    };
    let (root, pso) = pipeline_with(&device, READ, &[table(&ranges)], &[nearest]);
    let (heap, cpu, gpu, step) = view_heap(&device, 4);
    // SAFETY: slots of our heap.
    unsafe {
        device.CreateShaderResourceView(
            &texture,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            }),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        );
        device.CreateUnorderedAccessView(
            &dst,
            None,
            Some(&raw_uav(64)),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + step as usize,
            },
        );
    }
    // SAFETY: an open list; live resources; the heap holds the views.
    run(&device, &root, &pso, |list| unsafe {
        list.CopyTextureRegion(
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            },
            0,
            0,
            0,
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 4,
                            Height: 4,
                            Depth: 4,
                            RowPitch: 256,
                        },
                    },
                },
            },
            None,
        );
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
        list.Dispatch(1, 1, 1);
    });
    let got: Vec<u32> = words_back(&dst);
    let want: Vec<u32> = texel(1, 2, 3).into_iter().chain(texel(3, 1, 2)).collect();
    assert_eq!(got, want, "texel (1, 2, 3) sampled, (3, 1, 2) loaded");
}

/// The first eight words of `dst` as 8-bit unorm values.
fn words_back(dst: &ID3D12Resource) -> Vec<u32> {
    words(dst, 8)
        .into_iter()
        .map(|w| (f32::from_bits(w) * 255.0).round() as u32)
        .collect()
}

/// The stencil of a depth-stencil texture is read through its
/// X32_TYPELESS_G8X24_UINT view in green, by Load and by GatherGreen, as a
/// shader that declares the view float takes it (its bits), and its depth
/// through the R32_FLOAT_X8X24_TYPELESS view in red. The stencil view read
/// the depth before: GTA's tile classification gathers the stencil so.
#[test]
fn the_stencil_of_a_depth_texture_is_read_through_its_view() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const READ: &str = r#"
Texture2D<float4> stencil : register(t0);
Texture2D<float4> depth : register(t1);
SamplerState nearest : register(s0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {
    dst.Store(0, asuint(stencil.Load(int3(1, 2, 0)).g));
    dst.Store4(4, asuint(stencil.GatherGreen(nearest, float2(0.5, 0.5))));
    dst.Store(20, asuint(depth.Load(int3(1, 2, 0)).r));
}
"#;
    let mut texture: Option<ID3D12Resource> = None;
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
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 4,
                    Height: 4,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32G8X24_TYPELESS,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                None,
                &mut texture,
            )
            .expect("a depth-stencil texture");
    }
    let texture = texture.expect("a depth-stencil texture");
    let dst = buffer(&device, 256);
    let ranges = [
        D3D12_DESCRIPTOR_RANGE1 {
            NumDescriptors: 2,
            ..range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0)
        },
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
    ];
    let nearest = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    };
    let (root, pso) = pipeline_with(&device, READ, &[table(&ranges)], &[nearest]);
    let (heap, cpu, gpu, step) = view_heap(&device, 4);
    let srv = |format, plane| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: plane,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    // SAFETY: plain D3D12 calls; slots of our heaps.
    let dsv = unsafe {
        let dsvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("a DSV heap");
        let dsv = dsvs.GetCPUDescriptorHandleForHeapStart();
        device.CreateDepthStencilView(
            &texture,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
            dsv,
        );
        device.CreateShaderResourceView(
            &texture,
            Some(&srv(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, 1)),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        );
        device.CreateShaderResourceView(
            &texture,
            Some(&srv(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 0)),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + step as usize,
            },
        );
        device.CreateUnorderedAccessView(
            &dst,
            None,
            Some(&raw_uav(64)),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + 2 * step as usize,
            },
        );
        (dsvs, dsv)
    };
    // SAFETY: an open list; live resources; the heaps hold the views.
    run(&device, &root, &pso, |list| unsafe {
        list.ClearDepthStencilView(
            dsv.1,
            D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            0.25,
            0x5a,
            None,
        );
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
        list.Dispatch(1, 1, 1);
    });
    let got = words(&dst, 6);
    assert_eq!(
        got,
        [0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0.25f32.to_bits()],
        "stencil loaded, gathered (4), depth loaded: {got:x?}"
    );
}
