//! `HostDescriptors` implementation for the D3D12 [`Host`].

use super::Host;
use crate::backend::{
    DescriptorHeapKind, HostDescriptors, SamplerDesc, SrvDesc, SrvView, UavDesc, UavView,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_TYPELESS};

fn d3d_heap_kind(kind: DescriptorHeapKind) -> D3D12_DESCRIPTOR_HEAP_TYPE {
    match kind {
        DescriptorHeapKind::Resource => D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        DescriptorHeapKind::Sampler => D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    }
}

fn d3d_sampler(desc: &SamplerDesc) -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(desc.filter),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(desc.address_u),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(desc.address_v),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(desc.address_w),
        MipLODBias: desc.mip_lod_bias,
        MaxAnisotropy: desc.max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(desc.comparison_func),
        BorderColor: desc.border_color,
        MinLOD: desc.min_lod,
        MaxLOD: desc.max_lod,
    }
}

fn d3d_srv(desc: &SrvDesc) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let format = DXGI_FORMAT(desc.format as i32);
    let mapping = desc.shader_4_component_mapping;
    match desc.view {
        SrvView::Buffer {
            first_element,
            num_elements,
            structure_byte_stride,
            raw,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first_element,
                    NumElements: num_elements,
                    StructureByteStride: structure_byte_stride,
                    Flags: if raw {
                        D3D12_BUFFER_SRV_FLAG_RAW
                    } else {
                        D3D12_BUFFER_SRV_FLAG_NONE
                    },
                },
            },
        },
        SrvView::Texture1D {
            most_detailed_mip,
            mip_levels,
            resource_min_lod_clamp,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1D,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV {
                    MostDetailedMip: most_detailed_mip,
                    MipLevels: mip_levels,
                    ResourceMinLODClamp: resource_min_lod_clamp,
                },
            },
        },
        SrvView::Texture1DArray {
            most_detailed_mip,
            mip_levels,
            first_array_slice,
            array_size,
            resource_min_lod_clamp,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                    MostDetailedMip: most_detailed_mip,
                    MipLevels: mip_levels,
                    FirstArraySlice: first_array_slice,
                    ArraySize: array_size,
                    ResourceMinLODClamp: resource_min_lod_clamp,
                },
            },
        },
        SrvView::Texture2D {
            most_detailed_mip,
            mip_levels,
            plane_slice,
            resource_min_lod_clamp,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: most_detailed_mip,
                    MipLevels: mip_levels,
                    PlaneSlice: plane_slice,
                    ResourceMinLODClamp: resource_min_lod_clamp,
                },
            },
        },
        SrvView::Texture2DArray {
            most_detailed_mip,
            mip_levels,
            first_array_slice,
            array_size,
            plane_slice,
            resource_min_lod_clamp,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: most_detailed_mip,
                    MipLevels: mip_levels,
                    FirstArraySlice: first_array_slice,
                    ArraySize: array_size,
                    PlaneSlice: plane_slice,
                    ResourceMinLODClamp: resource_min_lod_clamp,
                },
            },
        },
        SrvView::Texture2DMS => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMS: D3D12_TEX2DMS_SRV::default(),
            },
        },
        SrvView::Texture2DMSArray {
            first_array_slice,
            array_size,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV {
                    FirstArraySlice: first_array_slice,
                    ArraySize: array_size,
                },
            },
        },
        SrvView::Texture3D {
            most_detailed_mip,
            mip_levels,
            resource_min_lod_clamp,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MostDetailedMip: most_detailed_mip,
                    MipLevels: mip_levels,
                    ResourceMinLODClamp: resource_min_lod_clamp,
                },
            },
        },
        SrvView::TextureCube {
            most_detailed_mip,
            mip_levels,
            resource_min_lod_clamp,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV {
                    MostDetailedMip: most_detailed_mip,
                    MipLevels: mip_levels,
                    ResourceMinLODClamp: resource_min_lod_clamp,
                },
            },
        },
        SrvView::TextureCubeArray {
            most_detailed_mip,
            mip_levels,
            first_2d_array_face,
            num_cubes,
            resource_min_lod_clamp,
        } => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                    MostDetailedMip: most_detailed_mip,
                    MipLevels: mip_levels,
                    First2DArrayFace: first_2d_array_face,
                    NumCubes: num_cubes,
                    ResourceMinLODClamp: resource_min_lod_clamp,
                },
            },
        },
    }
}

fn d3d_uav(desc: &UavDesc) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let format = DXGI_FORMAT(desc.format as i32);
    match desc.view {
        UavView::Buffer {
            first_element,
            num_elements,
            structure_byte_stride,
            counter_offset_in_bytes,
            raw,
        } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: first_element,
                    NumElements: num_elements,
                    StructureByteStride: structure_byte_stride,
                    CounterOffsetInBytes: counter_offset_in_bytes,
                    Flags: if raw {
                        D3D12_BUFFER_UAV_FLAG_RAW
                    } else {
                        D3D12_BUFFER_UAV_FLAG_NONE
                    },
                },
            },
        },
        UavView::Texture1D { mip_slice } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_UAV {
                    MipSlice: mip_slice,
                },
            },
        },
        UavView::Texture1DArray {
            mip_slice,
            first_array_slice,
            array_size,
        } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_UAV {
                    MipSlice: mip_slice,
                    FirstArraySlice: first_array_slice,
                    ArraySize: array_size,
                },
            },
        },
        UavView::Texture2D {
            mip_slice,
            plane_slice,
        } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: mip_slice,
                    PlaneSlice: plane_slice,
                },
            },
        },
        UavView::Texture2DArray {
            mip_slice,
            first_array_slice,
            array_size,
            plane_slice,
        } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: mip_slice,
                    FirstArraySlice: first_array_slice,
                    ArraySize: array_size,
                    PlaneSlice: plane_slice,
                },
            },
        },
        UavView::Texture3D {
            mip_slice,
            first_w_slice,
            w_size,
        } => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: mip_slice,
                    FirstWSlice: first_w_slice,
                    WSize: w_size,
                },
            },
        },
    }
}

impl HostDescriptors for Host {
    type Buffer = ID3D12Resource;
    type DescriptorHeap = ID3D12DescriptorHeap;
    type CpuDescriptor = D3D12_CPU_DESCRIPTOR_HANDLE;
    type DescriptorError = windows::core::Error;

    fn create_descriptor_heap(
        &self,
        kind: DescriptorHeapKind,
        count: u32,
        shader_visible: bool,
    ) -> windows::core::Result<ID3D12DescriptorHeap> {
        // SAFETY: plain D3D12 descriptor heap creation.
        unsafe {
            self.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: d3d_heap_kind(kind),
                    NumDescriptors: count,
                    Flags: if shader_visible {
                        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
                    } else {
                        D3D12_DESCRIPTOR_HEAP_FLAG_NONE
                    },
                    NodeMask: 0,
                })
        }
    }

    fn descriptor_increment(&self, kind: DescriptorHeapKind) -> u32 {
        // SAFETY: plain device query.
        unsafe {
            self.device
                .GetDescriptorHandleIncrementSize(d3d_heap_kind(kind))
        }
    }

    fn copy_descriptors(
        &self,
        kind: DescriptorHeapKind,
        dsts: &[D3D12_CPU_DESCRIPTOR_HANDLE],
        srcs: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    ) {
        if dsts.is_empty() {
            return;
        }
        debug_assert_eq!(dsts.len(), srcs.len());
        let count = dsts.len().min(srcs.len()) as u32;
        // SAFETY: callers provide valid CPU descriptor handles for matching heap types.
        unsafe {
            self.device.CopyDescriptors(
                count,
                dsts.as_ptr(),
                None,
                count,
                srcs.as_ptr(),
                None,
                d3d_heap_kind(kind),
            );
        }
    }

    fn copy_descriptor_ranges(
        &self,
        kind: DescriptorHeapKind,
        dsts: &[D3D12_CPU_DESCRIPTOR_HANDLE],
        srcs: &[D3D12_CPU_DESCRIPTOR_HANDLE],
        counts: &[u32],
    ) {
        if dsts.is_empty() {
            return;
        }
        debug_assert_eq!(dsts.len(), srcs.len());
        debug_assert_eq!(dsts.len(), counts.len());
        let n = dsts.len().min(srcs.len()).min(counts.len()) as u32;
        // SAFETY: callers provide valid CPU descriptor ranges of matching lengths and heap types.
        unsafe {
            self.device.CopyDescriptors(
                n,
                dsts.as_ptr(),
                Some(counts.as_ptr()),
                n,
                srcs.as_ptr(),
                Some(counts.as_ptr()),
                d3d_heap_kind(kind),
            );
        }
    }

    fn copy_descriptors_simple(
        &self,
        kind: DescriptorHeapKind,
        count: u32,
        dst_start: D3D12_CPU_DESCRIPTOR_HANDLE,
        src_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        if count == 0 {
            return;
        }
        // SAFETY: callers provide contiguous CPU descriptor ranges in live heaps.
        unsafe {
            self.device
                .CopyDescriptorsSimple(count, dst_start, src_start, d3d_heap_kind(kind));
        }
    }

    fn create_null_sampler(&self, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let desc = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            ..Default::default()
        };
        // SAFETY: `at` names a valid slot in a sampler heap.
        unsafe { self.device.CreateSampler(&desc, at) };
    }

    fn create_raw_buffer_view(
        &self,
        buffer: Option<&ID3D12Resource>,
        first_dword: u64,
        dwords: u32,
        uav: bool,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: `at` names a slot in a CBV/SRV/UAV heap; `buffer` is live or `None` (null view).
        unsafe {
            if uav {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: first_dword,
                            NumElements: dwords,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                self.device
                    .CreateUnorderedAccessView(buffer, None, Some(&desc), at);
            } else {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: first_dword,
                            NumElements: dwords,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                self.device
                    .CreateShaderResourceView(buffer, Some(&desc), at);
            }
        }
    }

    fn create_sampler(&self, desc: &SamplerDesc, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let d3d = d3d_sampler(desc);
        // SAFETY: `at` names a valid slot in a sampler heap.
        unsafe { self.device.CreateSampler(&d3d, at) };
    }

    fn create_srv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&SrvDesc>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let d3d = desc.map(d3d_srv);
        // SAFETY: `at` names a slot in a CBV/SRV/UAV heap; `resource` is live or `None` with `desc`.
        unsafe {
            self.device.CreateShaderResourceView(
                resource,
                d3d.as_ref().map(std::ptr::from_ref),
                at,
            );
        }
    }

    fn create_uav(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&UavDesc>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let d3d = desc.map(d3d_uav);
        // SAFETY: `at` names a slot in a CBV/SRV/UAV heap; `resource` is live or `None` with `desc`.
        unsafe {
            self.device.CreateUnorderedAccessView(
                resource,
                None::<&ID3D12Resource>,
                d3d.as_ref().map(std::ptr::from_ref),
                at,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::{
        DescriptorHeapKind, HostDescriptors, HostMemory, SamplerDesc, SrvDesc, SrvView, UavDesc,
        UavView,
    };
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPARISON_FUNC_NEVER, D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT,
    };

    #[test]
    fn host_descriptors_heap_copy_and_raw_view_roundtrip() {
        let Some(host) = super::super::host() else {
            return;
        };
        let _mode = super::super::ModeGuard::new(false, false);

        let res_step = host.descriptor_increment(DescriptorHeapKind::Resource);
        assert!(res_step > 0);
        let staging = host
            .create_descriptor_heap(DescriptorHeapKind::Resource, 4, false)
            .expect("staging resource heap");
        let visible = host
            .create_descriptor_heap(DescriptorHeapKind::Resource, 4, true)
            .expect("visible resource heap");
        let sampler_cpu = host
            .create_descriptor_heap(DescriptorHeapKind::Sampler, 2, false)
            .expect("staging sampler heap");
        let sampler_gpu = host
            .create_descriptor_heap(DescriptorHeapKind::Sampler, 2, true)
            .expect("visible sampler heap");

        // SAFETY: live heaps created with the requested capacities above.
        let (st_start, vis_start, sc_start, sg_start) = unsafe {
            (
                staging.GetCPUDescriptorHandleForHeapStart(),
                visible.GetCPUDescriptorHandleForHeapStart(),
                sampler_cpu.GetCPUDescriptorHandleForHeapStart(),
                sampler_gpu.GetCPUDescriptorHandleForHeapStart(),
            )
        };
        let slot =
            |base: D3D12_CPU_DESCRIPTOR_HANDLE, step: u32, i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base.ptr + (step * i) as usize,
            };

        let buf = host.default_buffer(256).expect("default buffer");
        host.create_raw_buffer_view(Some(&buf), 0, 16, false, slot(st_start, res_step, 0));
        host.create_raw_buffer_view(None, 0, 1, true, slot(st_start, res_step, 1));
        host.copy_descriptors(
            DescriptorHeapKind::Resource,
            &[slot(vis_start, res_step, 0), slot(vis_start, res_step, 1)],
            &[slot(st_start, res_step, 0), slot(st_start, res_step, 1)],
        );

        host.create_null_sampler(sc_start);
        host.create_sampler(
            &SamplerDesc {
                filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR.0,
                address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP.0,
                address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP.0,
                address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP.0,
                max_anisotropy: 1,
                comparison_func: D3D12_COMPARISON_FUNC_NEVER.0,
                max_lod: f32::MAX,
                ..Default::default()
            },
            slot(
                sc_start,
                host.descriptor_increment(DescriptorHeapKind::Sampler),
                1,
            ),
        );
        host.create_srv(
            None,
            Some(&SrvDesc {
                format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                view: SrvView::Texture2D {
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    plane_slice: 0,
                    resource_min_lod_clamp: 0.0,
                },
            }),
            slot(st_start, res_step, 2),
        );
        host.create_uav(
            None,
            Some(&UavDesc {
                format: DXGI_FORMAT_R32_UINT.0 as u32,
                view: UavView::Texture2D {
                    mip_slice: 0,
                    plane_slice: 0,
                },
            }),
            slot(st_start, res_step, 3),
        );
        host.copy_descriptors_simple(DescriptorHeapKind::Sampler, 2, sg_start, sc_start);
        // SAFETY: plain device health query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
