//! Typed unordered-access views of textures through Mangrove's own D3D12 on
//! Metal, as Grand Theft Auto VI's lighting passes use them: shader atomics
//! on 32-bit integer textures (`InterlockedMax`, `Or`, `Add`), and stores
//! to packed float textures (`R11G11B10_FLOAT`, 2D and volume) read back
//! through a shader resource view. Each phase is a dispatch of its own with
//! a UAV barrier between. Skipped where winemetal is not installed. Run with
//! the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test typed_uavs`.

#![cfg(windows)]

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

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

fn committed(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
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
                desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .expect("a resource");
    }
    r.expect("a resource")
}

fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("typed_uavs"),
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

/// A texture of `dimension` and `format`, 4 texels wide (4 deep for a
/// volume), that shaders may write.
fn texture(
    device: &ID3D12Device,
    dimension: D3D12_RESOURCE_DIMENSION,
    format: DXGI_FORMAT,
) -> ID3D12Resource {
    let volume = dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    committed(
        device,
        &D3D12_RESOURCE_DESC {
            Dimension: dimension,
            Width: 4,
            Height: if volume { 4 } else { 1 },
            DepthOrArraySize: if volume { 4 } else { 1 },
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
    )
}

/// Runs `shader` in phases 0, 1 and 2 (a root constant at `b0`), one
/// dispatch of one group each with a UAV barrier after each, with `u0` the
/// UAV `uav` of `texture`, `u1` a raw buffer of 64 words and `t0` the SRV
/// `srv` of `texture`. Returns the buffer's first `n` words.
fn run(
    device: &ID3D12Device,
    shader: &str,
    texture: &ID3D12Resource,
    uav: &D3D12_UNORDERED_ACCESS_VIEW_DESC,
    srv: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    n: usize,
) -> Vec<u32> {
    let dst = committed(
        device,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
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
    );
    let ranges = [
        D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 2,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
            OffsetInDescriptorsFromTableStart: 0,
        },
        D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
            OffsetInDescriptorsFromTableStart: 2,
        },
    ];
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let code = compile(shader);
    // SAFETY: plain D3D12 calls on objects that outlive them; the
    // descriptions and blobs live through each call.
    unsafe {
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    ..Default::default()
                },
            },
        };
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
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 3,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("a heap");
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        device.CreateUnorderedAccessView(
            texture,
            None,
            Some(uav),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        );
        device.CreateUnorderedAccessView(
            &dst,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    },
                },
            }),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu + step },
        );
        device.CreateShaderResourceView(
            texture,
            Some(srv),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + 2 * step,
            },
        );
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
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
            ..Default::default()
        };
        for phase in 0..3u32 {
            list.SetComputeRoot32BitConstant(1, phase, 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(std::slice::from_ref(&barrier));
        }
        list.Close().expect("closed");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("signalled");
        fence
            .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
            .expect("waited");
        let mut p = std::ptr::null_mut();
        dst.Map(0, None, Some(&mut p)).expect("mapped");
        std::slice::from_raw_parts(p.cast::<u32>(), n).to_vec()
    }
}

fn uav_2d(format: DXGI_FORMAT) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    }
}

fn srv_2d(format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    }
}

/// Phase 0 clears texels 0..4, phase 1 runs the atomics from 64 threads,
/// phase 2 copies texels 0..4 into the buffer.
const ATOMICS: &str = r#"
RWTexture2D<uint> tex : register(u0);
RWByteAddressBuffer dst : register(u1);
cbuffer phase : register(b0) { uint phase; };
[numthreads(64, 1, 1)]
void main(uint id : SV_GroupIndex) {
    if (phase == 0) {
        if (id < 4) tex[uint2(id, 0)] = 0;
    } else if (phase == 1) {
        uint old;
        InterlockedMax(tex[uint2(0, 0)], id + 1, old);
        InterlockedOr(tex[uint2(1, 0)], 1u << (id & 31), old);
        InterlockedAdd(tex[uint2(2, 0)], 1, old);
        if (id == 0) tex[uint2(3, 0)] = 0x1234;
    } else if (id < 4) {
        dst.Store(id * 4, tex[uint2(id, 0)]);
    }
}
"#;

/// What 64 threads leave: the largest id + 1, every bit, a count of 64,
/// and the plain store beside them.
const ATOMICS_WANT: [u32; 4] = [64, 0xffff_ffff, 64, 0x1234];

fn atomics(resource: DXGI_FORMAT) -> Vec<u32> {
    let device = device().expect("checked by the caller");
    let texture = texture(&device, D3D12_RESOURCE_DIMENSION_TEXTURE2D, resource);
    run(
        &device,
        ATOMICS,
        &texture,
        &uav_2d(DXGI_FORMAT_R32_UINT),
        &srv_2d(DXGI_FORMAT_R32_UINT),
        4,
    )
}

#[test]
fn atomics_on_an_r32_uint_texture_apply() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    assert_eq!(atomics(DXGI_FORMAT_R32_UINT), ATOMICS_WANT);
}

#[test]
fn atomics_on_a_typeless_texture_viewed_as_r32_uint_apply() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    assert_eq!(atomics(DXGI_FORMAT_R32_TYPELESS), ATOMICS_WANT);
}

/// Values R11G11B10_FLOAT holds exactly (11- and 10-bit floats).
const COLOUR: [f32; 3] = [1.0, 0.5, 0.25];

/// Phase 0 stores `COLOUR` to texel (1, 0[, 2]) through the UAV; with
/// `twice`, phase 1 loads it through the same UAV and stores it doubled;
/// phase 2 reads it back through the SRV, as float bits.
fn packed_store(volume: bool, twice: bool) -> Vec<f32> {
    let device = device().expect("checked by the caller");
    let (kind, at, uav, srv) = if volume {
        (
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            "uint3(1, 0, 2)",
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R11G11B10_FLOAT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_UAV {
                        MipSlice: 0,
                        FirstWSlice: 0,
                        WSize: u32::MAX,
                    },
                },
            },
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R11G11B10_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            },
        )
    } else {
        (
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            "uint2(1, 0)",
            uav_2d(DXGI_FORMAT_R11G11B10_FLOAT),
            srv_2d(DXGI_FORMAT_R11G11B10_FLOAT),
        )
    };
    let (rw, ro, load) = if volume {
        ("RWTexture3D", "Texture3D", "int4(1, 0, 2, 0)")
    } else {
        ("RWTexture2D", "Texture2D", "int3(1, 0, 0)")
    };
    let shader = format!(
        r#"
{rw}<float3> tex : register(u0);
RWByteAddressBuffer dst : register(u1);
{ro}<float3> src : register(t0);
cbuffer phase : register(b0) {{ uint phase; }};
[numthreads(1, 1, 1)]
void main() {{
    if (phase == 0) tex[{at}] = float3({}, {}, {});
    else if (phase == 1 && {twice}) tex[{at}] = tex[{at}] * 2.0;
    else if (phase == 2) dst.Store3(0, asuint(src.Load({load})));
}}
"#,
        COLOUR[0], COLOUR[1], COLOUR[2]
    );
    let texture = texture(&device, kind, DXGI_FORMAT_R11G11B10_FLOAT);
    run(&device, &shader, &texture, &uav, &srv, 3)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

#[test]
fn a_store_to_an_r11g11b10_texture_is_read_back() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    assert_eq!(packed_store(false, false), COLOUR);
}

#[test]
fn a_store_to_an_r11g11b10_volume_is_read_back() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    assert_eq!(packed_store(true, false), COLOUR);
}

/// A shader that loads a texel of an R11G11B10 volume through its UAV and
/// stores it back changed (as a lighting pass that adds to what is there).
#[test]
fn an_r11g11b10_volume_is_read_and_written_through_one_uav() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    assert_eq!(packed_store(true, true), COLOUR.map(|c| c * 2.0));
}

/// `COLOUR` as R11G11B10_FLOAT's bits: red 1.0 (exponent 15), green 0.5
/// (exponent 14, from bit 11), blue 0.25 (exponent 13, from bit 22).
const COLOUR_BITS: u32 = 0x681c_03c0;

/// Stores `COLOUR_BITS` through a `RWTexture3D<uint>` bound to a UAV of an
/// R11G11B10_FLOAT volume in `view`'s format, and reads the texel back
/// through an R11G11B10_FLOAT SRV.
fn packed_bits_through(view: DXGI_FORMAT) -> Vec<f32> {
    let device = device().expect("checked by the caller");
    let shader = format!(
        r#"
RWTexture3D<uint> tex : register(u0);
RWByteAddressBuffer dst : register(u1);
Texture3D<float3> src : register(t0);
cbuffer phase : register(b0) {{ uint phase; }};
[numthreads(1, 1, 1)]
void main() {{
    if (phase == 0) tex[uint3(1, 0, 2)] = {COLOUR_BITS:#x};
    else if (phase == 2) dst.Store3(0, asuint(src.Load(int4(1, 0, 2, 0))));
}}
"#
    );
    let texture = texture(
        &device,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        DXGI_FORMAT_R11G11B10_FLOAT,
    );
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: view,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture3D: D3D12_TEX3D_UAV {
                MipSlice: 0,
                FirstWSlice: 0,
                WSize: u32::MAX,
            },
        },
    };
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R11G11B10_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture3D: D3D12_TEX3D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    run(&device, &shader, &texture, &uav, &srv, 3)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

/// The translator stores a texel the console put together from bit fields
/// as one 32-bit word through an integer store (`textureStore.i32`,
/// `mangrove_shader::emit::lower`'s packed words), as for an R32_UINT view.
/// Grand Theft Auto VI's light volumes do so into R11G11B10_FLOAT volumes
/// through R11G11B10_FLOAT views. The host converts the integer instead of
/// keeping its bits: 65024, 65024, 64512 here, the format's largest values,
/// as under D3DMetal. So this stays ignored, a record of what the host does
/// with an integer store into a float view (#1030), where the
/// bits were first thought to be kept.
#[test]
#[ignore = "#1030: the host converts an integer stored through a float view"]
fn packed_bits_stored_as_integers_reach_an_r11g11b10_volume() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    assert_eq!(packed_bits_through(DXGI_FORMAT_R11G11B10_FLOAT), COLOUR);
}

/// The same bits through an R32_UINT view of the volume land as they are.
#[test]
fn packed_bits_stored_through_an_r32_uint_view_reach_an_r11g11b10_volume() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    assert_eq!(packed_bits_through(DXGI_FORMAT_R32_UINT), COLOUR);
}

#[test]
fn an_r11g11b10_texture_is_read_and_written_through_one_uav() {
    if device().is_none() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    }
    assert_eq!(packed_store(false, true), COLOUR.map(|c| c * 2.0));
}
