//! `HostPipelines` implementation for the D3D12 [`Host`].

use super::Host;
use crate::backend::{
    BlendDesc, DepthStencilDesc, GraphicsPipelineDesc, GraphicsPipelineStages, HostPipelines,
    RasterizerDesc, StencilOpDesc,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

fn d3d_bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    if bytes.is_empty() {
        D3D12_SHADER_BYTECODE::default()
    } else {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }
}

fn d3d_blend(blend: &BlendDesc) -> D3D12_BLEND_DESC {
    let mut render_target = [D3D12_RENDER_TARGET_BLEND_DESC::default(); 8];
    for (dst, src) in render_target.iter_mut().zip(&blend.render_targets) {
        *dst = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: src.blend_enable.into(),
            LogicOpEnable: src.logic_op_enable.into(),
            SrcBlend: D3D12_BLEND(src.src_blend),
            DestBlend: D3D12_BLEND(src.dst_blend),
            BlendOp: D3D12_BLEND_OP(src.blend_op),
            SrcBlendAlpha: D3D12_BLEND(src.src_blend_alpha),
            DestBlendAlpha: D3D12_BLEND(src.dst_blend_alpha),
            BlendOpAlpha: D3D12_BLEND_OP(src.blend_op_alpha),
            LogicOp: D3D12_LOGIC_OP(src.logic_op),
            RenderTargetWriteMask: src.write_mask,
        };
    }
    D3D12_BLEND_DESC {
        AlphaToCoverageEnable: blend.alpha_to_coverage_enable.into(),
        IndependentBlendEnable: blend.independent_blend_enable.into(),
        RenderTarget: render_target,
    }
}

fn d3d_rasterizer(rasterizer: &RasterizerDesc) -> D3D12_RASTERIZER_DESC {
    D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE(rasterizer.fill_mode),
        CullMode: D3D12_CULL_MODE(rasterizer.cull_mode),
        FrontCounterClockwise: rasterizer.front_counter_clockwise.into(),
        DepthBias: rasterizer.depth_bias,
        DepthBiasClamp: rasterizer.depth_bias_clamp,
        SlopeScaledDepthBias: rasterizer.slope_scaled_depth_bias,
        DepthClipEnable: rasterizer.depth_clip_enable.into(),
        MultisampleEnable: rasterizer.multisample_enable.into(),
        AntialiasedLineEnable: rasterizer.antialiased_line_enable.into(),
        ForcedSampleCount: rasterizer.forced_sample_count,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE(rasterizer.conservative_raster),
    }
}

fn d3d_stencil_op(op: &StencilOpDesc) -> D3D12_DEPTH_STENCILOP_DESC {
    D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP(op.fail_op),
        StencilDepthFailOp: D3D12_STENCIL_OP(op.depth_fail_op),
        StencilPassOp: D3D12_STENCIL_OP(op.pass_op),
        StencilFunc: D3D12_COMPARISON_FUNC(op.func),
    }
}

fn d3d_depth_stencil(depth: &DepthStencilDesc) -> D3D12_DEPTH_STENCIL_DESC {
    D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: depth.depth_enable.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK(depth.depth_write_mask),
        DepthFunc: D3D12_COMPARISON_FUNC(depth.depth_func),
        StencilEnable: depth.stencil_enable.into(),
        StencilReadMask: depth.stencil_read_mask,
        StencilWriteMask: depth.stencil_write_mask,
        FrontFace: d3d_stencil_op(&depth.front_face),
        BackFace: d3d_stencil_op(&depth.back_face),
    }
}

fn d3d_depth_stencil1(depth: &DepthStencilDesc) -> D3D12_DEPTH_STENCIL_DESC1 {
    let base = d3d_depth_stencil(depth);
    D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: base.DepthEnable,
        DepthWriteMask: base.DepthWriteMask,
        DepthFunc: base.DepthFunc,
        StencilEnable: base.StencilEnable,
        StencilReadMask: base.StencilReadMask,
        StencilWriteMask: base.StencilWriteMask,
        FrontFace: base.FrontFace,
        BackFace: base.BackFace,
        DepthBoundsTestEnable: depth.depth_bounds_test_enable.into(),
    }
}

fn d3d_rt_formats(count: u32, formats: &[u32; 8]) -> D3D12_RT_FORMAT_ARRAY {
    let mut rt_formats = [DXGI_FORMAT_UNKNOWN; 8];
    for (dst, &src) in rt_formats.iter_mut().zip(formats) {
        *dst = DXGI_FORMAT(src as i32);
    }
    D3D12_RT_FORMAT_ARRAY {
        RTFormats: rt_formats,
        NumRenderTargets: count,
    }
}

fn d3d_stream_pipeline<S, D>(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    stages: S,
    depth: D,
    depth_kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    desc: &GraphicsPipelineDesc<'_>,
) -> windows::core::Result<ID3D12PipelineState> {
    #[repr(C, align(8))]
    struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

    #[repr(C)]
    struct Stream<S, D> {
        root: Sub<*mut std::ffi::c_void>,
        stages: S,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }

    let mut stream = Stream {
        root: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        stages,
        ps: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            d3d_bytecode(desc.ps),
        ),
        blend: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
            d3d_blend(&desc.blend),
        ),
        mask: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            desc.sample_mask,
        ),
        raster: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            d3d_rasterizer(&desc.rasterizer),
        ),
        depth: Sub(depth_kind, depth),
        targets: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            d3d_rt_formats(desc.num_render_targets, &desc.rtv_formats),
        ),
        dsv: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            DXGI_FORMAT(desc.dsv_format as i32),
        ),
        samples: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            DXGI_SAMPLE_DESC {
                Count: desc.sample_count,
                Quality: desc.sample_quality,
            },
        ),
        topology: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE(desc.topology_type),
        ),
    };
    let stream_desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of_val(&stream),
        pPipelineStateSubobjectStream: (&raw mut stream).cast(),
    };
    let device2 = device.cast::<ID3D12Device2>()?;
    // SAFETY: `stream` and all referenced bytecode/input-element slices outlive `CreatePipelineState`.
    unsafe { device2.CreatePipelineState(&stream_desc) }
}

impl HostPipelines for Host {
    type RootSignature = ID3D12RootSignature;
    type PipelineState = ID3D12PipelineState;
    type PipelineError = windows::core::Error;

    fn create_root_signature(&self, blob: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
        // SAFETY: `blob` contains serialized root signature bytes or embedded container bytes.
        unsafe { self.device.CreateRootSignature(0, blob) }
    }

    fn create_compute_pipeline(
        &self,
        root: &ID3D12RootSignature,
        bytecode: &[u8],
    ) -> windows::core::Result<ID3D12PipelineState> {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(root) },
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytecode.as_ptr().cast(),
                BytecodeLength: bytecode.len(),
            },
            ..Default::default()
        };
        // SAFETY: `desc` points to `root` and `bytecode` for the duration of the call.
        unsafe { self.device.CreateComputePipelineState(&desc) }
    }

    fn create_graphics_pipeline(
        &self,
        root: &ID3D12RootSignature,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> windows::core::Result<ID3D12PipelineState> {
        match desc.stages {
            GraphicsPipelineStages::Vertex {
                vs,
                gs,
                inputs,
                strip_cut,
            } => {
                let elements: Vec<D3D12_INPUT_ELEMENT_DESC> = inputs
                    .iter()
                    .map(|e| D3D12_INPUT_ELEMENT_DESC {
                        SemanticName: PCSTR(e.semantic_name.as_ptr().cast()),
                        SemanticIndex: e.semantic_index,
                        Format: DXGI_FORMAT(e.format as i32),
                        InputSlot: e.input_slot,
                        AlignedByteOffset: e.aligned_byte_offset,
                        InputSlotClass: if e.per_instance {
                            D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                        } else {
                            D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA
                        },
                        InstanceDataStepRate: e.instance_data_step_rate,
                    })
                    .collect();
                let input_layout = D3D12_INPUT_LAYOUT_DESC {
                    pInputElementDescs: if elements.is_empty() {
                        std::ptr::null()
                    } else {
                        elements.as_ptr()
                    },
                    NumElements: elements.len() as u32,
                };
                if desc.depth_stencil.depth_bounds_test_enable {
                    #[repr(C, align(8))]
                    struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);
                    #[repr(C)]
                    struct VertexStream {
                        vs: Sub<D3D12_SHADER_BYTECODE>,
                        gs: Sub<D3D12_SHADER_BYTECODE>,
                        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
                        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
                    }
                    let stages = VertexStream {
                        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d3d_bytecode(vs)),
                        gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d3d_bytecode(gs)),
                        input: Sub(
                            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
                            input_layout,
                        ),
                        strip_cut: Sub(
                            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
                            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(strip_cut),
                        ),
                    };
                    d3d_stream_pipeline(
                        &self.device,
                        root,
                        stages,
                        d3d_depth_stencil1(&desc.depth_stencil),
                        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                        desc,
                    )
                } else {
                    let rt_formats = d3d_rt_formats(desc.num_render_targets, &desc.rtv_formats);
                    let gfx = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                        // SAFETY: a borrowed pointer the description never releases.
                        pRootSignature: unsafe { std::mem::transmute_copy(root) },
                        VS: d3d_bytecode(vs),
                        PS: d3d_bytecode(desc.ps),
                        GS: d3d_bytecode(gs),
                        BlendState: d3d_blend(&desc.blend),
                        SampleMask: desc.sample_mask,
                        RasterizerState: d3d_rasterizer(&desc.rasterizer),
                        DepthStencilState: d3d_depth_stencil(&desc.depth_stencil),
                        InputLayout: input_layout,
                        IBStripCutValue: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(strip_cut),
                        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE(desc.topology_type),
                        NumRenderTargets: rt_formats.NumRenderTargets,
                        RTVFormats: rt_formats.RTFormats,
                        DSVFormat: DXGI_FORMAT(desc.dsv_format as i32),
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: desc.sample_count,
                            Quality: desc.sample_quality,
                        },
                        ..Default::default()
                    };
                    // SAFETY: `gfx` points to live slices and root signature for the call.
                    unsafe { self.device.CreateGraphicsPipelineState(&gfx) }
                }
            }
            GraphicsPipelineStages::Mesh { ms } => {
                #[repr(C, align(8))]
                struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);
                let ms_sub = Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, d3d_bytecode(ms));
                if desc.depth_stencil.depth_bounds_test_enable {
                    d3d_stream_pipeline(
                        &self.device,
                        root,
                        ms_sub,
                        d3d_depth_stencil1(&desc.depth_stencil),
                        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                        desc,
                    )
                } else {
                    d3d_stream_pipeline(
                        &self.device,
                        root,
                        ms_sub,
                        d3d_depth_stencil(&desc.depth_stencil),
                        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
                        desc,
                    )
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::{
        BlendDesc, BufferState, DepthStencilDesc, GraphicsPipelineDesc, GraphicsPipelineStages,
        HostCommands, HostCompute, HostGpu, HostGraphics, HostGraphicsBindings, HostMemory,
        HostPipelines, HostRect, RasterizerDesc, RenderTargetBlendDesc, StencilOpDesc, Viewport,
    };
    use crate::compute::{Param, root_signature};
    use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    #[test]
    fn host_pipelines_create_graphics_roundtrip() {
        let Some(host) = super::super::host() else {
            return;
        };
        let _mode = super::super::ModeGuard::new(false, false);

        const HLSL: &str = r#"
RWByteAddressBuffer out_buf : register(u0);
float4 vs(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
void ps() {
    out_buf.Store(0, 0xCAFEBEEFu);
}
"#;
        let compile = |entry: windows::core::PCSTR, target: windows::core::PCSTR| {
            let mut blob: Option<ID3DBlob> = None;
            // SAFETY: valid static HLSL source string.
            unsafe {
                D3DCompile(
                    HLSL.as_ptr().cast(),
                    HLSL.len(),
                    s!("host_pipelines_gfx"),
                    None,
                    None,
                    entry,
                    target,
                    0,
                    0,
                    &mut blob,
                    None,
                )
            }
            .ok()
            .and(blob)
        };
        let (Some(vs_blob), Some(ps_blob)) = (
            compile(s!("vs"), s!("vs_5_1")),
            compile(s!("ps"), s!("ps_5_1")),
        ) else {
            return;
        };
        // SAFETY: compiled blobs own their bytecode slices.
        let (vs, ps) = unsafe {
            (
                std::slice::from_raw_parts(
                    vs_blob.GetBufferPointer().cast::<u8>(),
                    vs_blob.GetBufferSize(),
                ),
                std::slice::from_raw_parts(
                    ps_blob.GetBufferPointer().cast::<u8>(),
                    ps_blob.GetBufferSize(),
                ),
            )
        };
        let root = root_signature(&host.device, &[Param::Uav { register: 0 }])
            .expect("graphics root signature");

        let keep = StencilOpDesc {
            fail_op: D3D12_STENCIL_OP_KEEP.0,
            depth_fail_op: D3D12_STENCIL_OP_KEEP.0,
            pass_op: D3D12_STENCIL_OP_KEEP.0,
            func: D3D12_COMPARISON_FUNC_ALWAYS.0,
        };
        let rt_blend = RenderTargetBlendDesc {
            src_blend: D3D12_BLEND_ONE.0,
            dst_blend: D3D12_BLEND_ZERO.0,
            blend_op: D3D12_BLEND_OP_ADD.0,
            src_blend_alpha: D3D12_BLEND_ONE.0,
            dst_blend_alpha: D3D12_BLEND_ZERO.0,
            blend_op_alpha: D3D12_BLEND_OP_ADD.0,
            logic_op: D3D12_LOGIC_OP_NOOP.0,
            write_mask: 0xf,
            ..Default::default()
        };
        let desc = GraphicsPipelineDesc {
            stages: GraphicsPipelineStages::Vertex {
                vs,
                gs: &[],
                inputs: &[],
                strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED.0,
            },
            ps,
            blend: BlendDesc {
                render_targets: [rt_blend; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc {
                fill_mode: D3D12_FILL_MODE_SOLID.0,
                cull_mode: D3D12_CULL_MODE_NONE.0,
                depth_clip_enable: true,
                ..Default::default()
            },
            depth_stencil: DepthStencilDesc {
                depth_enable: false,
                depth_write_mask: D3D12_DEPTH_WRITE_MASK_ZERO.0,
                depth_func: D3D12_COMPARISON_FUNC_ALWAYS.0,
                stencil_enable: false,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front_face: keep,
                back_face: keep,
                depth_bounds_test_enable: false,
            },
            topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0,
            num_render_targets: 0,
            rtv_formats: [0; 8],
            dsv_format: 0,
            sample_count: 1,
            sample_quality: 0,
        };
        let pso = host
            .create_graphics_pipeline(&root, &desc)
            .expect("create_graphics_pipeline");

        let (out, _) = host.shared_buffer(64).expect("shared buffer");
        let (rb, rb_ptr) = host.readback_buffer(64).expect("readback buffer");
        // SAFETY: mapped readback buffer owned by this test.
        unsafe { std::ptr::write_bytes(rb_ptr, 0, 16) };
        // SAFETY: live shared buffer.
        let out_gpu = unsafe { out.GetGPUVirtualAddress() };

        let list = host.new_list().expect("new list");
        list.buffer_barrier(&out, BufferState::Common, BufferState::UnorderedAccess);
        list.set_graphics_root_signature(&root);
        list.set_pipeline_state(&pso);
        list.set_graphics_uav(0, out_gpu);
        list.set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32);
        list.set_viewports(&[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 1.0,
            height: 1.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
        list.set_scissor_rects(&[HostRect {
            left: 0,
            top: 0,
            right: 1,
            bottom: 1,
        }]);
        list.draw_instanced(3, 1, 0, 0);
        list.buffer_barrier(&out, BufferState::UnorderedAccess, BufferState::CopySource);
        list.copy_buffer(&rb, 0, &out, 0, 64);

        HostCommands::close(&list);
        host.execute(&[&list]);

        // SAFETY: `host.execute` waited for completion.
        assert_eq!(unsafe { rb_ptr.cast::<u32>().read_volatile() }, 0xCAFE_BEEF);
    }
}
