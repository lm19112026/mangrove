//! Methods returning a structure, called as an MSVC-built caller calls
//! them (`src/msvc.rs`): the buffer after `this`, the structure read
//! through the pointer the method returns. AMD's FidelityFX upscaler for
//! D3D12 read a descriptor heap's start as 0 through RAX before.
//!
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --test msvc`;
//! skipped where winemetal is not installed.

#![cfg(windows)]

use std::ffi::c_void;

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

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

/// Slot `slot` of `object`'s table, called as MSVC calls a method that
/// returns a `T` with no arguments: the returned pointer, and what it
/// points to.
///
/// # Safety
/// The slot is such a method.
unsafe fn msvc_call<T: Copy + Default>(object: *mut c_void, slot: usize) -> (*mut T, T, *mut T) {
    // SAFETY: by the caller; the table's slot is a function of this shape
    // as MSVC sees it.
    unsafe {
        let table = *object.cast::<*const usize>();
        let f: unsafe extern "system" fn(*mut c_void, *mut T) -> *mut T =
            std::mem::transmute(*table.add(slot));
        let mut buffer = T::default();
        let out = &raw mut buffer;
        let returned = f(object, out);
        (returned, *returned, out)
    }
}

#[test]
fn struct_returns_come_back_through_the_returned_pointer() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let words = |bytes: usize| bytes / size_of::<usize>();
    // SAFETY: plain D3D12 calls with descriptions that outlive them; the
    // slots named are the methods' as `windows` lays the tables out.
    unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        assert_ne!(start.ptr, 0);
        let slot = words(std::mem::offset_of!(
            ID3D12DescriptorHeap_Vtbl,
            GetCPUDescriptorHandleForHeapStart
        ));
        let (returned, value, out) = msvc_call::<D3D12_CPU_DESCRIPTOR_HANDLE>(heap.as_raw(), slot);
        assert_eq!(
            returned, out,
            "the CPU start is returned through the buffer"
        );
        assert_eq!(value.ptr, start.ptr);
        let slot = words(std::mem::offset_of!(
            ID3D12DescriptorHeap_Vtbl,
            GetGPUDescriptorHandleForHeapStart
        ));
        let (returned, value, out) = msvc_call::<D3D12_GPU_DESCRIPTOR_HANDLE>(heap.as_raw(), slot);
        assert_eq!(returned, out);
        assert_eq!(value.ptr, heap.GetGPUDescriptorHandleForHeapStart().ptr);
        let slot = words(std::mem::offset_of!(ID3D12DescriptorHeap_Vtbl, GetDesc));
        let (returned, value, out) = msvc_call::<D3D12_DESCRIPTOR_HEAP_DESC>(heap.as_raw(), slot);
        assert_eq!(returned, out);
        assert_eq!(value.NumDescriptors, 16);

        let mut texture: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 64,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            )
            .unwrap();
        let texture = texture.unwrap();
        let slot = words(std::mem::offset_of!(ID3D12Resource_Vtbl, GetDesc));
        let (returned, value, out) = msvc_call::<D3D12_RESOURCE_DESC>(texture.as_raw(), slot);
        assert_eq!(
            returned, out,
            "a resource's description comes back through the buffer"
        );
        assert_eq!(
            (value.Width, value.Height, value.Format),
            (64, 32, DXGI_FORMAT_R16G16B16A16_FLOAT)
        );

        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .unwrap();
        let slot = words(std::mem::offset_of!(ID3D12CommandQueue_Vtbl, GetDesc));
        let (returned, value, out) = msvc_call::<D3D12_COMMAND_QUEUE_DESC>(queue.as_raw(), slot);
        assert_eq!(returned, out);
        assert_eq!(value.Type, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        let slot = words(std::mem::offset_of!(ID3D12Device_Vtbl, GetAdapterLuid));
        let (returned, _, out) =
            msvc_call::<windows::Win32::Foundation::LUID>(device.as_raw(), slot);
        assert_eq!(
            returned, out,
            "the device's adapter LUID comes back through the buffer"
        );

        // Our own callers (`windows`) read the buffer and still do.
        assert_eq!(texture.GetDesc().Width, 64);
        assert_eq!(heap.GetCPUDescriptorHandleForHeapStart().ptr, start.ptr);
    }
}
