//! A depth-dominant volume with a full automatic mip chain.

#![cfg(windows)]

use std::ffi::c_void;
use std::mem::{ManuallyDrop, transmute, transmute_copy};
use std::ptr::null_mut;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_12_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};
use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetProcAddress, LoadLibraryW};
use windows::core::{GUID, HRESULT, Interface, s, w};

type Proc = unsafe extern "system" fn() -> isize;
type CreateDevice = unsafe extern "system" fn(
    *mut c_void,
    D3D_FEATURE_LEVEL,
    *const GUID,
    *mut *mut c_void,
) -> HRESULT;

fn selected_device() -> ID3D12Device {
    // SAFETY: resolve the D3D12 export with its declared ABI, pass a valid
    // out-pointer, and retain the module for the lifetime of the test process.
    unsafe {
        let module = LoadLibraryW(w!("d3d12.dll")).expect("the selected d3d12.dll");
        let create = GetProcAddress(module, s!("D3D12CreateDevice")).expect("device export");
        let backend = if GetProcAddress(module, s!("MangrovePipelineArchiveWrite")).is_some() {
            "metal"
        } else {
            "system"
        };
        let mut path = [0; 512];
        let len = GetModuleFileNameW(Some(module), &mut path) as usize;
        let path = String::from_utf16_lossy(&path[..len.min(path.len())]);
        eprintln!("auto mip fixture selected D3D12 backend={backend} module={path}");
        if let Ok(expected) = std::env::var("MANGROVE_EXPECT_D3D12_BACKEND") {
            assert_eq!(backend, expected, "loaded {path}");
        }
        let create = transmute::<Proc, CreateDevice>(create);
        let mut out = null_mut();
        create(
            null_mut(),
            D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
        .ok()
        .expect("a device from the selected D3D12 DLL");
        assert!(!out.is_null());
        ID3D12Device::from_raw(out)
    }
}

fn committed(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut resource = None;
    // SAFETY: the live device and both descriptions outlive the call.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: heap,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                None,
                &mut resource,
            )
            .expect("a committed resource");
    }
    resource.expect("a committed resource")
}

fn texture(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
    committed(
        device,
        desc,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )
}

fn buffer(
    device: &ID3D12Device,
    bytes: u64,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    committed(
        device,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        heap,
        state,
    )
}

fn footprint(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    subresource: u32,
) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64) {
    let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut total_bytes) = (0, 0, 0);
    // SAFETY: the description and all output slots are live for one subresource.
    unsafe {
        device.GetCopyableFootprints(
            desc,
            subresource,
            1,
            0,
            Some(&mut layout),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut total_bytes),
        );
    }
    (layout, rows, row_bytes, total_bytes)
}

fn dims(layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> (u32, u32, u32) {
    (
        layout.Footprint.Width,
        layout.Footprint.Height,
        layout.Footprint.Depth,
    )
}

fn placed(
    resource: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed COM pointer which this copy location does not release.
        pResource: unsafe { transmute_copy(resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    }
}

#[test]
#[ignore = "requires a selected hardware D3D12 backend"]
fn automatic_3d_mips_use_depth_and_copy_the_tail() {
    const TAIL: u32 = 6;
    const SENTINEL: u32 = 0x7d52_9ac3;
    let device = selected_device();
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        Width: 2,
        Height: 2,
        DepthOrArraySize: 64,
        MipLevels: 0,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let volume = texture(&device, &desc);
    let (tail, rows, row_bytes, bytes) = footprint(&device, &desc, TAIL);
    // SAFETY: the resources are still owned by the test and live.
    unsafe {
        assert_eq!((volume.GetDesc().MipLevels, dims(tail)), (7, (1, 1, 1)));
        assert_eq!(
            (rows, row_bytes, tail.Footprint.Format),
            (1, 4, DXGI_FORMAT_R32_UINT)
        );
        assert!(bytes >= tail.Offset + 4);
        let explicit = D3D12_RESOURCE_DESC {
            MipLevels: 3,
            ..desc
        };
        assert_eq!(texture(&device, &explicit).GetDesc().MipLevels, 3);
        assert_eq!(dims(footprint(&device, &explicit, 2).0), (1, 1, 16));
        let array = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            MipLevels: 2,
            ..desc
        };
        assert_eq!(texture(&device, &array).GetDesc().MipLevels, 2);
        assert_eq!(dims(footprint(&device, &array, 3).0), (1, 1, 1));
    }

    let bytes = bytes.max(tail.Offset + u64::from(tail.Footprint.RowPitch));
    let up = buffer(
        &device,
        bytes,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let back = buffer(
        &device,
        bytes,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let at = usize::try_from(tail.Offset).expect("buffer offset");
    // SAFETY: the buffers cover the footprint and the test keeps all resources
    // alive until the GPU fence completes. Only the sentinel is mapped back.
    unsafe {
        let mut mapped = null_mut();
        up.Map(0, None, Some(&mut mapped)).expect("mapped upload");
        mapped
            .cast::<u8>()
            .add(at)
            .cast::<u32>()
            .write_unaligned(SENTINEL);
        up.Unmap(0, None);

        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a direct queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a command list");
        let mip = D3D12_TEXTURE_COPY_LOCATION {
            pResource: transmute_copy(&volume),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: TAIL,
            },
        };
        list.CopyTextureRegion(&mip, 0, 0, 0, &placed(&up, tail), None);
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: transmute_copy(&volume),
                    Subresource: TAIL,
                    StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        }]);
        list.CopyTextureRegion(&placed(&back, tail), 0, 0, 0, &mip, None);
        list.Close().expect("closed command list");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("signalled fence");
        let started = Instant::now();
        while fence.GetCompletedValue() < 1 {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "GPU copy timed out"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        device
            .GetDeviceRemovedReason()
            .expect("the device is still valid");
        back.Map(0, None, Some(&mut mapped))
            .expect("mapped readback");
        let got = mapped.cast::<u8>().add(at).cast::<u32>().read_unaligned();
        back.Unmap(0, None);
        assert_eq!(got, SENTINEL, "uploaded texel at mip {TAIL}");
    }
}
