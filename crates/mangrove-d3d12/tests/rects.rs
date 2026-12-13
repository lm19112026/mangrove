//! Rectangle lists drawn as GTA VI's tiled lighting draws them: a vertex
//! shader that places three corners of a tile by `SV_VertexID` (a tile it
//! leaves out goes off screen), Mangrove's kind of geometry shader that adds
//! each rectangle's fourth corner (emulated with the converter's object and
//! mesh stages on our D3D12), a stencil test against a per-pixel pattern,
//! one draw after the other with its own root constants and its own record
//! of an `ExecuteIndirect` buffer. Each draw must colour exactly the
//! pattern's pixels of its tiles, as the same draws made directly do.
//! Small targets and few draws: nothing that could fault or hang the GPU.
//! Skipped where winemetal is not installed. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test rects`.

#![cfg(windows)]

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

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
            s!("rects"),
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

/// The target: 7x4 tiles of 16x16 pixels, as GTA's 853x480 lighting has
/// 7x4 super tiles of 128.
const W: u32 = 112;
const H: u32 = 64;
const TILE: u32 = 16;
const TILES_X: u32 = W / TILE;
const TILES: u32 = TILES_X * (H / TILE);
const REF: u32 = 8;
/// Bytes a row of the read-back target takes.
const PITCH: u32 = 512;

/// Three corners of each tile `id / 3` whose bit in `mask` is set, the
/// right angle first (top left, top right, bottom left), as GTA's tiled
/// lighting places them; the others off screen, a rectangle of nothing.
/// Tiles 28 to 31, past the target's, land on tiles 0 to 3: a draw that
/// ran past its vertices would show there.
const VS: &str = r#"
cbuffer Draw : register(b0) { uint draw; uint mask; uint unused0; uint unused1; };
float4 main(uint id : SV_VertexID) : SV_Position {
    uint tile = id / 3, corner = id % 3;
    if (tile >= 32 || ((mask >> tile) & 1) == 0) return float4(-2, -2, 0, 1);
    uint place = tile % 28;
    float2 at = float2(place % 7 + (corner == 1 ? 1 : 0), place / 7 + (corner == 2 ? 1 : 0)) * 16;
    return float4(at.x / 56 - 1, 1 - at.y / 32, 0, 1);
}
"#;

/// A rectangle from three corners, the right angle first: the fourth
/// opposite it, the two triangles as one strip.
const GS: &str = r#"
struct V { float4 pos : SV_Position; };
[maxvertexcount(4)]
void main(triangle V v[3], inout TriangleStream<V> strip) {
    V d;
    d.pos = v[1].pos + v[2].pos - v[0].pos;
    strip.Append(v[0]);
    strip.Append(v[1]);
    strip.Append(v[2]);
    strip.Append(d);
}
"#;

/// As [`VS`], with GTA's vertex shader's second output (a parameter of
/// zeros and one) and its depth (the vertex ID's bits), the right angle
/// found as Mangrove's rectangle shader finds it (opposite the longest
/// side), and the parameter passed through.
const VS2: &str = r#"
cbuffer Draw : register(b0) { uint draw; uint mask; uint unused0; uint unused1; };
struct O { float4 pos : SV_Position; float4 param : TEXCOORD0; };
O main(uint id : SV_VertexID) {
    O o;
    uint tile = id / 3, corner = id % 3;
    o.param = float4(0, 0, 0, 1);
    if (tile >= 32 || ((mask >> tile) & 1) == 0) { o.pos = float4(-1, -1, asfloat(id), 1); return o; }
    uint place = tile % 28;
    float2 at = float2(place % 7 + (corner == 1 ? 1 : 0), place / 7 + (corner == 2 ? 1 : 0)) * 16;
    o.pos = float4(at.x / 56 - 1, 1 - at.y / 32, asfloat(id), 1);
    return o;
}
"#;
const GS2: &str = r#"
struct V { float4 pos : SV_Position; float4 param : TEXCOORD0; };
[maxvertexcount(4)]
void main(triangle V v[3], inout TriangleStream<V> strip) {
    float2 d01 = v[0].pos.xy - v[1].pos.xy, d12 = v[1].pos.xy - v[2].pos.xy, d20 = v[2].pos.xy - v[0].pos.xy;
    float l12 = dot(d12, d12), l20 = dot(d20, d20), l01 = dot(d01, d01);
    // The right angle is opposite the longest side.
    uint r = (l12 > l20 && l12 > l01) ? 0 : ((l01 > l12 && l01 > l20) ? 2 : 1);
    V a = v[(r + 1) % 3], b = v[(r + 2) % 3], c = v[r], d;
    d.pos = a.pos + b.pos - c.pos;
    d.param = a.param + b.param - c.param;
    strip.Append(v[0]);
    strip.Append(v[1]);
    strip.Append(v[2]);
    strip.Append(d);
}
"#;

const PS: &str = r#"
cbuffer Draw : register(b0) { uint draw; uint mask; uint unused0; uint unused1; };
uint main() : SV_Target { return draw + 1; }
"#;

/// A full-screen triangle whose pixels outside a 4x4 checkerboard are
/// discarded: the stencil pattern.
const PATTERN_VS: &str = r#"
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
"#;
const PATTERN_PS: &str = r#"
uint main(float4 at : SV_Position) : SV_Target {
    if (((uint(at.x) >> 2) ^ (uint(at.y) >> 2)) & 1) discard;
    return 0;
}
"#;

/// Whether pixel `(x, y)` holds the stencil reference after the pattern.
fn in_pattern(x: u32, y: u32) -> bool {
    ((x >> 2) ^ (y >> 2)) & 1 == 0
}

/// One draw of the test: its tiles, and its record's vertex count,
/// instances and first vertex.
#[derive(Clone, Copy)]
struct Rects {
    mask: u32,
    vertices: u32,
    instances: u32,
    first: u32,
}

/// What each pixel holds after `draws`: the number (from 1) of the last
/// draw that covers it where the pattern lets it through, else 0.
fn expected(draws: &[Rects]) -> Vec<u32> {
    let mut want = vec![0; (W * H) as usize];
    for (k, d) in draws.iter().enumerate() {
        if d.instances == 0 {
            continue;
        }
        for tile in 0..TILES {
            let ids = 3 * tile..3 * tile + 3;
            let drawn =
                d.mask >> tile & 1 == 1 && ids.start >= d.first && ids.end <= d.first + d.vertices;
            if !drawn {
                continue;
            }
            let (tx, ty) = (tile % TILES_X, tile / TILES_X);
            for y in ty * TILE..(ty + 1) * TILE {
                for x in tx * TILE..(tx + 1) * TILE {
                    if in_pattern(x, y) {
                        want[(y * W + x) as usize] = k as u32 + 1;
                    }
                }
            }
        }
    }
    want
}

fn transition(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier does not release.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A committed resource of `desc` in a heap of `kind`.
fn resource(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: kind,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                clear.map(|c| c as *const _),
                &mut r,
            )
            .expect("a resource");
    }
    r.expect("a resource")
}

fn buffer_desc(len: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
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
        ..Default::default()
    }
}

fn texture_desc(format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(W),
        Height: H,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    }
}

/// A pipeline of `vs`, `gs` (if any) and `ps` writing an `R32_UINT` target
/// (all of it, or nothing where it writes the stencil) with the stencil of a
/// `D32_FLOAT_S8X24_UINT` target: written with the reference where the
/// pixel shader keeps a pixel (`write`), else tested equal to it.
fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    (vs, gs, ps): (&ID3DBlob, Option<&ID3DBlob>, &ID3DBlob),
    write: bool,
) -> ID3D12PipelineState {
    // SAFETY: the blob's own bytes, alive for the call.
    let code = |b: &ID3DBlob| unsafe {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.GetBufferPointer(),
            BytecodeLength: b.GetBufferSize(),
        }
    };
    let face = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: if write {
            D3D12_STENCIL_OP_REPLACE
        } else {
            D3D12_STENCIL_OP_KEEP
        },
        StencilFunc: if write {
            D3D12_COMPARISON_FUNC_ALWAYS
        } else {
            D3D12_COMPARISON_FUNC_EQUAL
        },
    };
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: code(vs),
        GS: gs.map(code).unwrap_or_default(),
        PS: code(ps),
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: false.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
            DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
            StencilEnable: true.into(),
            StencilReadMask: 0xff,
            StencilWriteMask: if write { 0xff } else { 0 },
            FrontFace: face,
            BackFace: face,
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        DSVFormat: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    desc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
    desc.BlendState.RenderTarget[0].RenderTargetWriteMask = if write {
        0
    } else {
        D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8
    };
    // SAFETY: a plain D3D12 call; the description and blobs outlive it.
    unsafe { device.CreateGraphicsPipelineState(&desc) }.expect("a pipeline")
}

/// Where the stencil pattern comes from: drawn, or copied into the depth
/// texture's planes from a buffer as the host layer's depth twins fill
/// GTA's lighting depth (`R32G8X24_TYPELESS`: the depth plane from
/// `R32_TYPELESS` rows, the stencil plane from `R8_TYPELESS` rows).
#[derive(Clone, Copy, PartialEq)]
enum Stencil {
    Drawn,
    Copied,
}

/// The pixels after the stencil pattern and `draws`, each a draw of the
/// rectangle pipeline with its own root constants: from its own record of
/// an `ExecuteIndirect` buffer (`indirect`), else made directly with the
/// record's counts.
fn run(
    draws: &[Rects],
    indirect: bool,
    shaders: (&str, &str),
    stencil: Stencil,
) -> Option<Vec<u32>> {
    run_with(draws, indirect, shaders, stencil, Between::Nothing)
}

/// What the list records between two indirect draws on the same targets.
#[derive(Clone, Copy, PartialEq)]
enum Between {
    Nothing,
    /// A resource barrier on a texture no draw uses.
    TextureBarriers,
    /// The next draw's record copied into the records' buffer (zeros until
    /// then), between the barriers D3D12 asks for.
    RecordsCopied,
    /// The depth plane cleared again before each draw after the first (the
    /// stencil and the colour stay).
    DepthCleared,
    /// The colour target cleared to 5 and then to 0 before the draws.
    ClearedTwice,
    /// The colour target cleared to 3 after the draws: read back as that.
    ClearedAfter,
    /// A target the draws do not use cleared to 9 before them, and read
    /// back in place of theirs.
    SpareCleared,
}

fn run_with(
    draws: &[Rects],
    indirect: bool,
    shaders: (&str, &str),
    stencil: Stencil,
    between: Between,
) -> Option<Vec<u32>> {
    let device = device()?;
    // SAFETY: plain D3D12 calls; every description, blob, heap and
    // resource outlives the calls and the work that uses it.
    unsafe {
        let parameter = D3D12_ROOT_PARAMETER1 {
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
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 1,
                    pParameters: &parameter,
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
        let (vs, gs, ps) = (
            compile(shaders.0, s!("vs_5_1")),
            compile(shaders.1, s!("gs_5_1")),
            compile(PS, s!("ps_5_1")),
        );
        let (pattern_vs, pattern_ps) = (
            compile(PATTERN_VS, s!("vs_5_1")),
            compile(PATTERN_PS, s!("ps_5_1")),
        );
        let pattern = pipeline(&device, &root, (&pattern_vs, None, &pattern_ps), true);
        let rects = pipeline(&device, &root, (&vs, Some(&gs), &ps), false);

        let target = resource(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                DXGI_FORMAT_R32_UINT,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
        );
        let depth = resource(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                DXGI_FORMAT_R32G8X24_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ),
            if stencil == Stencil::Copied {
                D3D12_RESOURCE_STATE_COPY_DEST
            } else {
                D3D12_RESOURCE_STATE_DEPTH_WRITE
            },
            None,
        );
        // The planes' rows as the host layer's depth twins hold them: the
        // depth's 4-byte texels (rows of 512 bytes), then the stencil's
        // bytes (rows of 256).
        const DEPTH_PITCH: u32 = 512;
        const STENCIL_PITCH: u32 = 256;
        let stencil_at = u64::from(DEPTH_PITCH * H);
        let planes = resource(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            &buffer_desc(stencil_at + u64::from(STENCIL_PITCH * H)),
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        );
        let mut p = std::ptr::null_mut();
        planes.Map(0, None, Some(&mut p)).expect("mapped");
        for y in 0..H {
            for x in 0..W {
                p.cast::<u8>()
                    .add((y * DEPTH_PITCH + x * 4) as usize)
                    .cast::<f32>()
                    .write_unaligned(0.5);
                p.cast::<u8>()
                    .add(stencil_at as usize + (y * STENCIL_PITCH + x) as usize)
                    .write(if in_pattern(x, y) { REF as u8 } else { 0 });
            }
        }
        planes.Unmap(0, None);
        let heap = |kind| -> ID3D12DescriptorHeap {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("a descriptor heap")
        };
        let (rtvs, dsvs) = (
            heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
            heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV),
        );
        let (rtv, dsv) = (
            rtvs.GetCPUDescriptorHandleForHeapStart(),
            dsvs.GetCPUDescriptorHandleForHeapStart(),
        );
        let spare_rtvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let spare_rtv = spare_rtvs.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&target, None, rtv);
        device.CreateDepthStencilView(
            &depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
            dsv,
        );
        // The draws' records, 16 bytes apart, as D3D12's draw arguments.
        let args = resource(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            &buffer_desc(16 * draws.len() as u64),
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        );
        let mut p = std::ptr::null_mut();
        args.Map(0, None, Some(&mut p)).expect("mapped");
        for (k, d) in draws.iter().enumerate() {
            p.cast::<[u32; 4]>()
                .add(k)
                .write_unaligned([d.vertices, d.instances, d.first, 0]);
        }
        args.Unmap(0, None);
        // `Between::TextureBarriers`: a texture of its own to name.
        let spare = resource(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                DXGI_FORMAT_R32_UINT,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
        );
        // `Between::RecordsCopied`: the records the draws read, zeros (no
        // instances) until the list copies each in.
        let late = resource(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            &buffer_desc(16 * draws.len() as u64),
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            None,
        );
        device.CreateRenderTargetView(&spare, None, spare_rtv);
        let argument = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            ..Default::default()
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        device
            .CreateCommandSignature(
                &D3D12_COMMAND_SIGNATURE_DESC {
                    ByteStride: 16,
                    NumArgumentDescs: 1,
                    pArgumentDescs: &argument,
                    NodeMask: 0,
                },
                None::<&ID3D12RootSignature>,
                &mut signature,
            )
            .expect("a command signature");
        let signature = signature.expect("a command signature");
        let back = resource(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            &buffer_desc(u64::from(PITCH * H)),
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        );

        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a list");
        if between == Between::ClearedTwice {
            list.ClearRenderTargetView(rtv, &[5.0; 4], None);
        }
        if between == Between::SpareCleared {
            list.ClearRenderTargetView(spare_rtv, &[9.0; 4], None);
        }
        list.ClearRenderTargetView(rtv, &[0.0; 4], None);
        if stencil == Stencil::Copied {
            let plane = |offset, format, pitch| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&planes),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: offset,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: W,
                            Height: H,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            for (sub, from) in [
                (0, plane(0, DXGI_FORMAT_R32_TYPELESS, DEPTH_PITCH)),
                (1, plane(stencil_at, DXGI_FORMAT_R8_TYPELESS, STENCIL_PITCH)),
            ] {
                list.CopyTextureRegion(
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&depth),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: sub,
                        },
                    },
                    0,
                    0,
                    0,
                    &from,
                    None,
                );
            }
            list.ResourceBarrier(&[transition(
                &depth,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
            )]);
        } else {
            list.ClearDepthStencilView(
                dsv,
                D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                1.0,
                0,
                None,
            );
        }
        list.SetGraphicsRootSignature(&root);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            Width: W as f32,
            Height: H as f32,
            MaxDepth: 1.0,
            ..Default::default()
        }]);
        list.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        }]);
        list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
        list.OMSetStencilRef(REF);
        if stencil == Stencil::Drawn {
            list.SetPipelineState(&pattern);
            list.DrawInstanced(3, 1, 0, 0);
        }
        list.SetPipelineState(&rects);
        for (k, d) in draws.iter().enumerate() {
            list.SetGraphicsRoot32BitConstants(0, 2, [k as u32, d.mask].as_ptr().cast(), 0);
            if k > 0 && between == Between::DepthCleared {
                list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
            }
            if indirect && between == Between::TextureBarriers {
                let (a, b) = (
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                let (before, after) = if k % 2 == 0 { (a, b) } else { (b, a) };
                list.ResourceBarrier(&[transition(&spare, before, after)]);
            }
            if indirect && between == Between::RecordsCopied {
                list.ResourceBarrier(&[transition(
                    &late,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                list.CopyBufferRegion(&late, 16 * k as u64, &args, 16 * k as u64, 16);
                list.ResourceBarrier(&[transition(
                    &late,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                )]);
                list.ExecuteIndirect(&signature, 1, &late, 16 * k as u64, None, 0);
            } else if indirect {
                list.ExecuteIndirect(&signature, 1, &args, 16 * k as u64, None, 0);
            } else {
                list.DrawInstanced(d.vertices, d.instances, d.first, 0);
            }
        }
        if between == Between::ClearedAfter {
            list.ClearRenderTargetView(rtv, &[3.0; 4], None);
        }
        // What is read back: the draws' target, or the spare one.
        let target = if between == Between::SpareCleared {
            &spare
        } else {
            &target
        };
        list.ResourceBarrier(&[transition(
            target,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyTextureRegion(
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R32_UINT,
                            Width: W,
                            Height: H,
                            Depth: 1,
                            RowPitch: PITCH,
                        },
                    },
                },
            },
            0,
            0,
            0,
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            },
            None,
        );
        list.Close().expect("closed");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("signalled");
        let began = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            assert!(began.elapsed().as_secs() < 10, "the work is done");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("mapped");
        Some(
            (0..H)
                .flat_map(|y| (0..W).map(move |x| (y, x)))
                .map(|(y, x)| {
                    p.cast::<u8>()
                        .add((y * PITCH + x * 4) as usize)
                        .cast::<u32>()
                        .read_unaligned()
                })
                .collect(),
        )
    }
}

/// The draws, of all 28 tiles' 84 vertices as GTA's: the first draw of
/// GTA's cell frame (tiles 15 and 21), the top row, the last tile, and a
/// record without instances.
const DRAWS: [Rects; 4] = [
    Rects {
        mask: 1 << 15 | 1 << 21,
        vertices: 84,
        instances: 1,
        first: 0,
    },
    Rects {
        mask: 0x7f,
        vertices: 84,
        instances: 1,
        first: 0,
    },
    Rects {
        mask: 1 << 27,
        vertices: 84,
        instances: 1,
        first: 0,
    },
    Rects {
        mask: 0x7f << 7,
        vertices: 84,
        instances: 0,
        first: 0,
    },
];

/// Lines naming the first pixels of `got` that differ from `want`, by
/// tile.
fn differences(got: &[u32], want: &[u32]) -> Vec<String> {
    let mut wrong = std::collections::BTreeMap::<u32, (u32, u32, u32, u32, u32)>::new();
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g != w {
            let (x, y) = (i as u32 % W, i as u32 / W);
            let tile = x / TILE + y / TILE * TILES_X;
            let e = wrong.entry(tile).or_insert((0, x, y, g, w));
            e.0 += 1;
        }
    }
    wrong
        .into_iter()
        .map(|(tile, (n, x, y, g, w))| {
            format!("tile {tile}: {n} pixels wrong, the first ({x},{y}) {g} for {w}")
        })
        .collect()
}

/// Drawn directly, the rectangles cover their tiles' pattern pixels.
#[test]
fn rectangles_of_direct_draws_cover_their_tiles_under_the_stencil() {
    let Some(got) = run(&DRAWS, false, (VS, GS), Stencil::Drawn) else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let wrong = differences(&got, &expected(&DRAWS));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Drawn from `ExecuteIndirect` records, one draw a record, the same.
#[test]
fn rectangles_of_indirect_draws_cover_their_tiles_under_the_stencil() {
    let Some(got) = run(&DRAWS, true, (VS, GS), Stencil::Drawn) else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let wrong = differences(&got, &expected(&DRAWS));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A line with a hash of the pixels read back, to compare two runs of the
/// test binary (`MANGROVE_D3D12_GROUPS_AHEAD` on and off) pixel for pixel.
fn note_pixels(what: &str, got: &[u32]) {
    let hash = got.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, p| {
        (h ^ u64::from(*p)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    eprintln!("pixels {what}: {} values, hash {hash:016x}", got.len());
}

/// Resource barriers on a texture the draws do not use between the
/// indirect draws (as the host layer's texture transitions stand between
/// GTA's): the same pixels. With `MANGROVE_D3D12_GROUPS_AHEAD=1` the draws'
/// groups are worked out once ahead of them all and the pass stays open.
#[test]
fn rectangles_of_indirect_draws_with_texture_barriers_between_are_the_same() {
    let Some(got) = run_with(
        &DRAWS,
        true,
        (VS2, GS2),
        Stencil::Drawn,
        Between::TextureBarriers,
    ) else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    note_pixels("texture barriers between", &got);
    let wrong = differences(&got, &expected(&DRAWS));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let plain = run(&DRAWS, true, (VS2, GS2), Stencil::Drawn).expect("the device again");
    assert!(got == plain, "the same pixels as without the barriers");
}

/// Each draw's record copied into the records' buffer just before it,
/// between the barriers of that buffer: every draw reads its own record,
/// not the zeros there before (nothing looks ahead past the copy, nor past
/// a barrier naming the buffer to a draw that reads it).
#[test]
fn rectangles_of_indirect_draws_read_records_copied_in_between_them() {
    let Some(got) = run_with(
        &DRAWS,
        true,
        (VS2, GS2),
        Stencil::Drawn,
        Between::RecordsCopied,
    ) else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    note_pixels("records copied between", &got);
    let wrong = differences(&got, &expected(&DRAWS));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Clears among the draws (`MANGROVE_D3D12_CLEARS_AHEAD=1` keeps a clear
/// for the next pass's load action): the depth cleared again before each
/// draw, and the colour cleared twice before them, leave the same pixels.
#[test]
fn clears_between_and_before_the_draws_leave_the_same_pixels() {
    for (what, between) in [
        ("depth cleared between", Between::DepthCleared),
        ("cleared twice", Between::ClearedTwice),
    ] {
        for indirect in [false, true] {
            let Some(got) = run_with(&DRAWS, indirect, (VS2, GS2), Stencil::Drawn, between) else {
                eprintln!("no Metal device (winemetal not installed): skipped");
                return;
            };
            note_pixels(what, &got);
            let wrong = differences(&got, &expected(&DRAWS));
            assert!(wrong.is_empty(), "{what}: {}", wrong.join("\n"));
        }
    }
}

/// A clear no render pass follows is still made: the colour target
/// cleared after the draws reads back as cleared, and so does a target
/// cleared before draws that do not use it.
#[test]
fn a_clear_no_pass_takes_is_made_before_what_reads_its_target() {
    for (what, between, value) in [
        ("cleared after the draws", Between::ClearedAfter, 3),
        ("another target cleared", Between::SpareCleared, 9),
    ] {
        let Some(got) = run_with(&DRAWS, true, (VS2, GS2), Stencil::Drawn, between) else {
            eprintln!("no Metal device (winemetal not installed): skipped");
            return;
        };
        note_pixels(what, &got);
        assert!(
            got.iter().all(|p| *p == value),
            "{what}: every pixel {value}"
        );
    }
}

/// What the switches change, counted (run alone: `--ignored
/// --test-threads=1`; the counts are the process's). Four indirect draws
/// with a texture barrier before each: their groups take one kernel run
/// with `MANGROVE_D3D12_GROUPS_AHEAD=1` and no pass is opened again behind
/// compute; without it a run before each draw, which ends the pass. The
/// list's two clears (colour, depth and stencil) are passes of their own,
/// or with `MANGROVE_D3D12_CLEARS_AHEAD=1` the first draw pass's load
/// actions.
#[test]
#[ignore = "counts the process's passes: run alone"]
fn the_switches_change_the_passes_as_they_say() {
    let on = |name: &str| std::env::var(name).is_ok_and(|v| v != "0");
    let (groups, clears) = (
        on("MANGROVE_D3D12_GROUPS_AHEAD"),
        on("MANGROVE_D3D12_CLEARS_AHEAD"),
    );
    // The pattern drawn by copy, so the list's first draw is an indirect one.
    let before = mangrove_d3d12::test_pass_counts();
    let counted = run_with(
        &DRAWS,
        true,
        (VS2, GS2),
        Stencil::Drawn,
        Between::TextureBarriers,
    )
    .map(|got| {
        let after = mangrove_d3d12::test_pass_counts();
        assert!(differences(&got, &expected(&DRAWS)).is_empty());
        std::array::from_fn::<u64, 6, _>(|i| after[i] - before[i])
    });
    let Some(
        [
            clear_passes,
            folded,
            _merged,
            runs,
            reopened,
            behind_compute,
        ],
    ) = counted
    else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    eprintln!(
        "passes groups_ahead={groups} clears_ahead={clears}: clear passes {clear_passes}, clears folded {folded}, \
         group kernel runs {runs}, passes opened again {reopened} (behind compute {behind_compute})"
    );
    if groups {
        assert_eq!(
            (runs, behind_compute),
            (1, 0),
            "one run ahead of the draws, the pass stays open"
        );
    } else {
        assert!(
            runs >= 3 && behind_compute >= 2,
            "a run before each draw ends the pass: {runs}, {behind_compute}"
        );
    }
    if clears {
        assert_eq!(
            (clear_passes, folded),
            (0, 2),
            "both clears are the first pass's load actions"
        );
    } else {
        assert_eq!((clear_passes, folded), (2, 0));
    }
}

/// With GTA's second vertex output and depth, and the right angle found
/// from the corners: from `ExecuteIndirect` records, the same.
#[test]
fn rectangles_with_a_parameter_of_indirect_draws_cover_their_tiles_under_the_stencil() {
    let Some(got) = run(&DRAWS, true, (VS2, GS2), Stencil::Drawn) else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let wrong = differences(&got, &expected(&DRAWS));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The stencil copied into the depth texture's plane from a buffer, as the
/// host layer's depth twins put GTA's lighting stencil back every frame:
/// the same pixels pass.
#[test]
fn rectangles_of_indirect_draws_take_a_stencil_copied_in_from_a_buffer() {
    let Some(got) = run(&DRAWS, true, (VS2, GS2), Stencil::Copied) else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let wrong = differences(&got, &expected(&DRAWS));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every tile under the stencil drawn, and under the same stencil copied
/// in: the same pixels.
#[test]
fn a_stencil_copied_in_from_a_buffer_is_the_one_drawn() {
    let draws = [Rects {
        mask: 0x0fff_ffff,
        vertices: 84,
        instances: 1,
        first: 0,
    }];
    let (Some(drawn), Some(copied)) = (
        run(&draws, false, (VS2, GS2), Stencil::Drawn),
        run(&draws, false, (VS2, GS2), Stencil::Copied),
    ) else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let wrong = differences(&copied, &drawn);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let wrong = differences(&drawn, &expected(&draws));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A draw that starts past vertex 0 (a record's first vertex 3: its
/// vertex IDs 3 to 83, tiles 1 to 27) draws its last rectangle too, and
/// nothing past it, direct and indirect. The converter's geometry
/// emulation ends a draw at its vertex count as a vertex ID, not at the
/// first vertex plus it, and lost the last rectangle.
#[test]
fn rectangles_of_a_draw_past_vertex_0_cover_their_last_tile() {
    // Tile 28, past the draw's vertices, would land on tile 0.
    let draws = [Rects {
        mask: 1 << 1 | 1 << 22 | 1 << 27 | 1 << 28,
        vertices: 81,
        instances: 1,
        first: 3,
    }];
    for indirect in [false, true] {
        let Some(got) = run(&draws, indirect, (VS, GS), Stencil::Drawn) else {
            eprintln!("no Metal device (winemetal not installed): skipped");
            return;
        };
        let wrong = differences(&got, &expected(&draws));
        assert!(
            wrong.is_empty(),
            "indirect {indirect}: {}",
            wrong.join("\n")
        );
    }
}

/// After the stencil pattern is drawn into a cleared depth texture, its
/// two planes copied out at the footprints `GetCopyableFootprints` gives:
/// the depth's footprint and floats, the stencil's footprint and bytes.
#[allow(clippy::type_complexity)]
fn planes_copied_out() -> Option<([D3D12_PLACED_SUBRESOURCE_FOOTPRINT; 2], Vec<f32>, Vec<u8>)> {
    let device = device()?;
    // SAFETY: plain D3D12 calls; every description, blob, heap and
    // resource outlives the calls and the work that uses it.
    unsafe {
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1::default(),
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
        let (vs, ps) = (
            compile(PATTERN_VS, s!("vs_5_1")),
            compile(PATTERN_PS, s!("ps_5_1")),
        );
        let pattern = pipeline(&device, &root, (&vs, None, &ps), true);
        let target = resource(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                DXGI_FORMAT_R32_UINT,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
        );
        let depth_desc = texture_desc(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        );
        let depth = resource(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            &depth_desc,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
        );
        let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        let mut total = 0u64;
        device.GetCopyableFootprints(
            &depth_desc,
            0,
            2,
            0,
            Some(footprints.as_mut_ptr()),
            None,
            None,
            Some(&mut total),
        );
        let back = resource(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            &buffer_desc(total),
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        );
        let heap = |kind| -> ID3D12DescriptorHeap {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("a descriptor heap")
        };
        let (rtvs, dsvs) = (
            heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
            heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV),
        );
        let (rtv, dsv) = (
            rtvs.GetCPUDescriptorHandleForHeapStart(),
            dsvs.GetCPUDescriptorHandleForHeapStart(),
        );
        device.CreateRenderTargetView(&target, None, rtv);
        device.CreateDepthStencilView(
            &depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
            dsv,
        );
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a list");
        list.ClearDepthStencilView(
            dsv,
            D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            0.25,
            0,
            None,
        );
        list.SetGraphicsRootSignature(&root);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            Width: W as f32,
            Height: H as f32,
            MaxDepth: 1.0,
            ..Default::default()
        }]);
        list.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        }]);
        list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
        list.OMSetStencilRef(REF);
        list.SetPipelineState(&pattern);
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(&[transition(
            &depth,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        for (sub, footprint) in footprints.iter().enumerate() {
            list.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: *footprint,
                    },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&depth),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: sub as u32,
                    },
                },
                None,
            );
        }
        list.Close().expect("closed");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("signalled");
        let began = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            assert!(began.elapsed().as_secs() < 10, "the work is done");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("mapped");
        let at = |f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, x: u32, y: u32, bytes: u32| {
            p.cast::<u8>()
                .add((f.Offset + u64::from(y * f.Footprint.RowPitch + x * bytes)) as usize)
        };
        let pixels = || (0..H).flat_map(|y| (0..W).map(move |x| (x, y)));
        let depths = pixels()
            .map(|(x, y)| at(&footprints[0], x, y, 4).cast::<f32>().read_unaligned())
            .collect();
        let stencils = pixels()
            .map(|(x, y)| at(&footprints[1], x, y, 1).read())
            .collect();
        Some((footprints, depths, stencils))
    }
}

/// A depth texture's planes copied out as D3D12 lays them out: the depth
/// as `R32_TYPELESS` texels, the stencil as `R8_TYPELESS` bytes, each
/// holding its own plane (the host layer's depth twins copy GTA's depth
/// out so before they put it back).
#[test]
fn a_depth_texture_s_planes_copy_out_as_d3d12_lays_them_out() {
    let Some((footprints, depths, stencils)) = planes_copied_out() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let formats = footprints.map(|f| f.Footprint.Format);
    assert_eq!(formats, [DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R8_TYPELESS]);
    assert!(
        footprints[1].Footprint.RowPitch < footprints[0].Footprint.RowPitch,
        "{footprints:?}"
    );
    let off = depths.iter().filter(|&&d| d != 0.25).count();
    assert_eq!(
        off,
        0,
        "depths not 0.25, the first: {:?}",
        depths.iter().find(|&&d| d != 0.25)
    );
    let want: Vec<u8> = (0..H)
        .flat_map(|y| (0..W).map(move |x| if in_pattern(x, y) { REF as u8 } else { 0 }))
        .collect();
    let off = stencils.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!(off, 0, "stencil bytes off (of {})", stencils.len());
}
