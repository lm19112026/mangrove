//! Buffer views as the converter's descriptor entries, read back from a
//! CPU-only heap: no GPU work runs (a wrong entry would page-fault the GPU,
//! which restarts it and makes the whole display flicker). Skipped where
//! winemetal is not installed. Run with
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test views`.

#![cfg(windows)]

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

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

/// A default-heap buffer of `len` bytes and its GPU address.
fn buffer(device: &ID3D12Device, len: u64) -> (ID3D12Resource, u64) {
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
        let r = r.expect("a buffer");
        let va = r.GetGPUVirtualAddress();
        (r, va)
    }
}

/// The entry a UAV of `r` described by `b` (in `format`) writes: GPU
/// address, texture view ID, metadata (size in the low 32 bits).
fn uav_entry(
    device: &ID3D12Device,
    r: &ID3D12Resource,
    format: DXGI_FORMAT,
    b: D3D12_BUFFER_UAV,
) -> [u64; 3] {
    // SAFETY: plain D3D12 calls; the heap's CPU handle is our entry's
    // address, readable while the heap lives.
    unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("a heap");
        let at = heap.GetCPUDescriptorHandleForHeapStart();
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: b },
        };
        device.CreateUnorderedAccessView(r, None, Some(&desc), at);
        (at.ptr as *const [u64; 3]).read_unaligned()
    }
}

/// A typed view starts at its first element in the format's own size:
/// R16G16B16A16_SINT and R16_UNORM elements were taken as 4 bytes, which
/// put the view at the wrong place (past its resource for 2-byte formats).
#[test]
fn typed_views_start_at_their_formats_elements() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let (r, va) = buffer(&device, 64 << 10);
    for (format, elem) in [
        (DXGI_FORMAT_R16G16B16A16_SINT, 8u64),
        (DXGI_FORMAT_R16G16B16A16_UNORM, 8),
        (DXGI_FORMAT_R16_UNORM, 2),
        (DXGI_FORMAT_R8G8_UINT, 2),
        (DXGI_FORMAT_R8_SINT, 1),
        (DXGI_FORMAT_R32_UINT, 4),
    ] {
        let e = uav_entry(
            &device,
            &r,
            format,
            D3D12_BUFFER_UAV {
                FirstElement: 64,
                NumElements: 128,
                ..Default::default()
            },
        );
        assert_eq!(e[0], va + 64 * elem, "{format:?}: the view's address");
        assert_eq!(
            e[2] & 0xffff_ffff,
            128 * elem,
            "{format:?}: the view's bytes"
        );
        assert_ne!(e[1], 0, "{format:?}: a texture-buffer view");
    }
}

/// A view that reaches past its resource keeps only the elements inside
/// it, raw, structured and typed: the converter's bounds checks go by the
/// entry's size, so the rest would have been reachable, past the resource.
#[test]
fn buffer_views_end_at_their_resource() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let len = 64 << 10;
    let (r, va) = buffer(&device, len);
    let typed = |first, n| D3D12_BUFFER_UAV {
        FirstElement: first,
        NumElements: n,
        ..Default::default()
    };
    // Typed: 8-byte elements, 100 of 1,000 asked for from element 8,092.
    let e = uav_entry(
        &device,
        &r,
        DXGI_FORMAT_R16G16B16A16_UINT,
        typed(8092, 1000),
    );
    assert_eq!(e[0], va + 8092 * 8);
    assert_eq!(e[2] & 0xffff_ffff, 100 * 8, "typed: cut to the resource");
    // Raw: 4-byte elements.
    let e = uav_entry(
        &device,
        &r,
        DXGI_FORMAT_R32_TYPELESS,
        D3D12_BUFFER_UAV {
            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            ..typed(16000, 1000)
        },
    );
    assert_eq!(
        e[2] & 0xffff_ffff,
        (len - 16000 * 4),
        "raw: cut to the resource"
    );
    // Structured: 48-byte elements, partly past the end; whole ones kept.
    let e = uav_entry(
        &device,
        &r,
        DXGI_FORMAT_UNKNOWN,
        D3D12_BUFFER_UAV {
            StructureByteStride: 48,
            ..typed(1300, 100)
        },
    );
    assert_eq!(
        e[2] & 0xffff_ffff,
        (len / 48 - 1300) * 48,
        "structured: whole elements inside"
    );
    // Entirely past the end: an empty view.
    let e = uav_entry(&device, &r, DXGI_FORMAT_R32_UINT, typed(1 << 20, 16));
    assert_eq!(e[2] & 0xffff_ffff, 0, "past the end: empty");
    // Inside: as asked.
    let e = uav_entry(&device, &r, DXGI_FORMAT_R32_UINT, typed(0, 16384));
    assert_eq!(e[2] & 0xffff_ffff, len, "the whole resource: as asked");
}

/// A multisampled render target of `samples` samples and `slices` slices.
fn multisampled(device: &ID3D12Device, samples: u32, slices: u16) -> ID3D12Resource {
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
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 16,
                    Height: 16,
                    DepthOrArraySize: slices,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: samples,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .expect("a multisampled texture");
    }
    r.expect("a multisampled texture")
}

/// The entry an SRV of `r` described by `desc` writes.
fn srv_entry(
    device: &ID3D12Device,
    r: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
) -> [u64; 3] {
    // SAFETY: plain D3D12 calls; the heap's CPU handle is our entry's
    // address, readable while the heap lives.
    unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("a heap");
        let at = heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateShaderResourceView(r, Some(desc), at);
        (at.ptr as *const [u64; 3]).read_unaligned()
    }
}

/// Views of multisampled textures (`Texture2DMS`, `Texture2DMSArray`) name
/// a texture: they were left null ("this texture dimension"), and a pass
/// that loads samples through one read nothing.
#[test]
fn multisampled_texture_views_name_a_texture() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let one = multisampled(&device, 4, 1);
    let e = srv_entry(
        &device,
        &one,
        &D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMS: D3D12_TEX2DMS_SRV::default(),
            },
        },
    );
    assert_ne!(e[1], 0, "Texture2DMS: a texture");
    assert_eq!(e[0], 0, "Texture2DMS: no buffer address");
    let array = multisampled(&device, 4, 3);
    let e = srv_entry(
        &device,
        &array,
        &D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV {
                    FirstArraySlice: 1,
                    ArraySize: 2,
                },
            },
        },
    );
    assert_ne!(e[1], 0, "Texture2DMSArray: a texture");
}

/// References `unknown` holds now: one taken and given back, read from
/// the counts AddRef and Release return.
fn references(unknown: &windows::core::IUnknown) -> u32 {
    // SAFETY: a live interface; the reference taken is given back.
    unsafe {
        let vtable = windows::core::Interface::vtable(unknown);
        let raw = windows::core::Interface::as_raw(unknown);
        (vtable.AddRef)(raw);
        (vtable.Release)(raw)
    }
}

/// Private data of a resource: bytes come back as set, and an interface
/// set on it is held until the resource ends, then released. Mangrove's
/// frame recorder learns that a resource ended this way: without it, it
/// kept freed resources and took references on them when a capture began
/// (GTA crashed there).
#[test]
fn a_resource_keeps_private_data_and_lets_it_go_when_it_ends() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const KEY: windows::core::GUID =
        windows::core::GUID::from_u128(0x3d0d5c1e_7a1b_4a53_9a3e_5f2b1e6b9c41);
    const BYTES: windows::core::GUID =
        windows::core::GUID::from_u128(0x1111_2222_3333_4444_5555_6666_7777_8888);
    let (r, _) = buffer(&device, 256);
    let (held, _) = buffer(&device, 256);
    let notice: windows::core::IUnknown = held.cast().expect("IUnknown");
    let before = references(&notice);
    // SAFETY: plain D3D12 calls with arguments that outlive them.
    unsafe {
        r.SetPrivateDataInterface(&KEY, &notice)
            .expect("set an interface");
        assert_eq!(references(&notice), before + 1, "held by the resource");
        let words = [7u32, 9, 11];
        r.SetPrivateData(&BYTES, 12, Some(words.as_ptr().cast()))
            .expect("set bytes");
        let mut back = [0u32; 3];
        let mut size = 12u32;
        r.GetPrivateData(&BYTES, &mut size, Some(back.as_mut_ptr().cast()))
            .expect("get bytes");
        assert_eq!((size, back), (12, words));
        let mut size = 0u32;
        r.GetPrivateData(&BYTES, &mut size, None)
            .expect("the size alone");
        assert_eq!(size, 12);
    }
    drop(r);
    assert_eq!(
        references(&notice),
        before,
        "let go when the resource ended"
    );
}

/// Descriptors copied in one `CopyDescriptors` of many single ranges, from
/// a CPU-only heap scattered into a shader-visible one (as a host heap sync
/// copies its templates and null views), are those copied one at a time;
/// so are ranges whose sources lie in the heap they write (copied in order).
#[test]
fn descriptors_copied_in_many_ranges_at_once_are_those_copied_one_by_one() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const N: u32 = 64;
    let (r, _) = buffer(&device, 64 << 10);
    let heap = |n: u32, visible: bool| -> ID3D12DescriptorHeap {
        // SAFETY: a plain heap creation.
        unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: n,
                    Flags: if visible {
                        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
                    } else {
                        D3D12_DESCRIPTOR_HEAP_FLAG_NONE
                    },
                    NodeMask: 0,
                })
                .expect("a heap")
        }
    };
    let (src, at_once, one_by_one) = (heap(N, false), heap(4 * N, true), heap(4 * N, true));
    // SAFETY: plain D3D12 calls on our heaps; their CPU handles are our
    // entries' addresses, readable while the heaps live.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let start = |h: &ID3D12DescriptorHeap| h.GetCPUDescriptorHandleForHeapStart().ptr;
        let at = |h: &ID3D12DescriptorHeap, i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start(h) + i as usize * step,
        };
        for i in 0..N {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: u64::from(i) * 16,
                        NumElements: 16 + i,
                        ..Default::default()
                    },
                },
            };
            device.CreateUnorderedAccessView(&r, None, Some(&desc), at(&src, i));
        }
        // Each source to a slot of its own, scattered, some twice.
        let pairs: Vec<(u32, u32)> = (0..2 * N)
            .map(|k| ((k * 37 + 5) % (4 * N), k % N))
            .collect();
        let dsts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> =
            pairs.iter().map(|&(d, _)| at(&at_once, d)).collect();
        let srcs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> =
            pairs.iter().map(|&(_, s)| at(&src, s)).collect();
        device.CopyDescriptors(
            dsts.len() as u32,
            dsts.as_ptr(),
            None,
            srcs.len() as u32,
            srcs.as_ptr(),
            None,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
        for &(d, s) in &pairs {
            device.CopyDescriptorsSimple(
                1,
                at(&one_by_one, d),
                at(&src, s),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        let entry =
            |h: &ID3D12DescriptorHeap, i: u32| (at(h, i).ptr as *const [u64; 3]).read_unaligned();
        for i in 0..4 * N {
            assert_eq!(entry(&at_once, i), entry(&one_by_one, i), "slot {i}");
        }
        // Within one heap, in order: slot 1 takes slot 0's, then slot 2 slot 1's.
        let within = [at(&at_once, 1), at(&at_once, 2)];
        let from = [at(&at_once, 0), at(&at_once, 1)];
        device.CopyDescriptors(
            2,
            within.as_ptr(),
            None,
            2,
            from.as_ptr(),
            None,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
        assert_eq!(entry(&at_once, 2), entry(&at_once, 0), "copied in order");
    }
}
