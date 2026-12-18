//! `TARPON_ALIAS_SHARE_E5=1` with `TARPON_TEXTURE_USAGE_EXACT=2`: a texture
//! written through an `R32_UINT` UAV is read through an `R9G9B9E5_SHAREDEXP`
//! SRV (and the reverse: an R9G9B9E5 texture written through an `R32_UINT`
//! UAV), bit for bit, over a 4x4 texture, mip 0 and 1, and two slices. Skipped
//! where winemetal is not installed. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p tarpon-d3d12 --test e5_share`.

#![cfg(windows)]
#![allow(dead_code)]

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

fn device() -> Option<ID3D12Device> {
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        tarpon_d3d12::D3D12CreateDevice(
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

/// A 2D texture of `format`, 4x4 texels, `mips` mips, `slices` slices, that shaders may write.
fn texture(device: &ID3D12Device, format: DXGI_FORMAT, mips: u16, slices: u16) -> ID3D12Resource {
    committed(
        device,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: slices,
            MipLevels: mips,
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
        tarpon_d3d12::D3D12SerializeVersionedRootSignature(&desc, &mut blob, std::ptr::null_mut())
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

fn uav_slice(format: DXGI_FORMAT, mip: u32, slice: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                MipSlice: mip,
                FirstArraySlice: slice,
                ArraySize: 1,
                PlaneSlice: 0,
            },
        },
    }
}

fn srv_slice(format: DXGI_FORMAT, mip: u32, slice: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: mip,
                MipLevels: 1,
                FirstArraySlice: slice,
                ArraySize: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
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

/// The title's packed word for texel `id` (any bit pattern is a valid R9G9B9E5 value).
const WRITE: &str = r#"
RWTexture2DArray<uint> tex : register(u0);
RWByteAddressBuffer dst : register(u1);
Texture2DArray<float4> src : register(t0);
cbuffer phase : register(b0) { uint phase; };
[numthreads(16, 1, 1)]
void main(uint id : SV_GroupIndex) {
    uint2 p = uint2(id & 3, id >> 2);
    if (phase == 0) {
        tex[uint3(p, 0)] = (id * 2654435761u) ^ (id * 40503u << 5) ^ 0x2468ace1u;
    } else if (phase == 2) {
        float4 c = src.Load(int4(p.x, p.y, 0, 0));
        dst.Store((id * 3 + 0) * 4, asuint(c.x));
        dst.Store((id * 3 + 1) * 4, asuint(c.y));
        dst.Store((id * 3 + 2) * 4, asuint(c.z));
    }
}
"#;

fn word(id: u32) -> u32 {
    id.wrapping_mul(2654435761) ^ (id.wrapping_mul(40503) << 5) ^ 0x2468ace1
}

/// What an R9G9B9E5 texel of `v` reads as: three mantissas of 9 bits times 2^(exponent - 24).
fn decode(v: u32) -> [f32; 3] {
    let scale = f32::powi(2.0, ((v >> 27) & 31) as i32 - 15 - 9);
    [
        (v & 511) as f32 * scale,
        ((v >> 9) & 511) as f32 * scale,
        ((v >> 18) & 511) as f32 * scale,
    ]
}

fn once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: before any other thread reads the environment (the first call of every test).
        unsafe {
            std::env::set_var("TARPON_ALIAS_SHARE_E5", "1");
            std::env::set_var("TARPON_TEXTURE_USAGE_EXACT", "2");
        }
    });
}

/// Writes the 16 texels through the UAV (format `uav`) of mip `mip`, slice `slice` of a texture made as
/// `base`, and reads them through an SRV of `view` over the same mip and slice.
fn roundtrip(base: DXGI_FORMAT, uav: DXGI_FORMAT, view: DXGI_FORMAT, mip: u32, slice: u32) {
    once();
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let t = texture(&device, base, 2, 2);
    let got = run(
        &device,
        WRITE,
        &t,
        &uav_slice(uav, mip, slice),
        &srv_slice(view, mip, slice),
        48,
    );
    // Mip 1 is 2x2: only texels with both coordinates below 2 exist; the shader writes and reads all 16 ids, so
    // only the 4 in range are compared.
    for id in 0..16u32 {
        let (x, y) = (id & 3, id >> 2);
        if mip == 1 && (x >= 2 || y >= 2) {
            continue;
        }
        let want = decode(word(id));
        let have = [
            f32::from_bits(got[(id * 3) as usize]),
            f32::from_bits(got[(id * 3 + 1) as usize]),
            f32::from_bits(got[(id * 3 + 2) as usize]),
        ];
        for k in 0..3 {
            assert_eq!(
                have[k].to_bits(),
                want[k].to_bits(),
                "texel {id} channel {k} of mip {mip} slice {slice}: {have:?} vs {want:?}"
            );
        }
    }
}

#[test]
fn r32_uint_written_reads_as_r9g9b9e5_bit_for_bit() {
    for (mip, slice) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        roundtrip(DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, mip, slice);
    }
}

#[test]
fn r9g9b9e5_texture_written_through_r32_uint_reads_back_bit_for_bit() {
    for (mip, slice) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        roundtrip(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, mip, slice);
    }
}
