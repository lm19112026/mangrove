//! Shader resource views' component mappings (`Shader4ComponentMapping`)
//! on Mangrove's own D3D12 on Metal: which channels of a texture a shader
//! reads through a view. Skipped where winemetal is not installed. Run with
//! the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test swizzles`.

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

/// A 2x1 RGBA8 texture whose texel 1 is (10, 20, 30, 40), loaded in a
/// compute shader through an SRV with `mapping`; the four channels as
/// 0..255.
fn load_through(mapping: u32) -> Vec<u32> {
    let device = device().expect("checked by the caller");
    const READ: &str = r#"
Texture2D<float4> src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() { dst.Store4(0, asuint(src.Load(int3(1, 0, 0)))); }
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
                    Width: 2,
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
            .expect("a texture");
    }
    let texture = texture.expect("a texture");
    let (upload, dst) = (buffer(&device, 256), buffer(&device, 256));
    fill(&upload, &[0, 10 | 20 << 8 | 30 << 16 | 40 << 24]);
    let ranges = [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
    ];
    let (root, pso) = pipeline(&device, READ, &[table(&ranges)]);
    let (heap, cpu, gpu, step) = view_heap(&device, 2);
    // SAFETY: slots of our heap.
    unsafe {
        device.CreateShaderResourceView(
            &texture,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: mapping,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        PlaneSlice: 0,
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
                            Width: 2,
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
    words(&dst, 4)
        .into_iter()
        .map(|w| (f32::from_bits(w) * 255.0).round() as u32)
        .collect()
}

/// D3D12's `D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING`: each channel 0-3 from
/// that channel of memory, 4 a zero, 5 a one.
const fn mapping(r: u32, g: u32, b: u32, a: u32) -> u32 {
    r | g << 3 | b << 6 | a << 9 | 1 << 12
}

/// An SRV's component mapping picks the channels a shader reads, as the
/// console's descriptor swizzles do (Grand Theft Auto VI's material
/// textures, #1030): the default reads them as they are; a
/// mapping can reorder them, repeat one, or give constant 0 and 1.
#[test]
fn an_srvs_component_mapping_picks_the_channels_read() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    let cases = [
        (D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, [10, 20, 30, 40]),
        (mapping(2, 1, 0, 3), [30, 20, 10, 40]),
        (mapping(0, 0, 0, 0), [10, 10, 10, 10]),
        (mapping(3, 4, 5, 1), [40, 0, 255, 20]),
    ];
    for (m, want) in cases {
        assert_eq!(load_through(m), want, "mapping {m:#x}");
    }
}
