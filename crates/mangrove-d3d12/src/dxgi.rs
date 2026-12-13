//! DXGI for our D3D12 (#221): the factory and the one adapter, for
//! `dxgi.dll` (`crates/mangrove-dxgi`), which forwards its factory exports
//! here. They live in this DLL because a swap chain's buffers are our
//! textures and its presents run on our Metal queue ([`crate::swapchain`]).
//!
//! Neither DXGI already in Mangrove's Wine can present a queue of ours:
//! Wine's own hands any `ID3D12CommandQueue` to vkd3d, and D3DMetal's, a
//! front for its own unix side, takes it for one of D3DMetal's. Only the
//! calls Mangrove and its tests make do something; the rest answer as DXGI
//! does for what is not there.

use super::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

/// Apple's PCI vendor id.
const APPLE: u32 = 0x106B;

#[implement(IDXGIFactory6)]
pub struct Factory {
    pub(crate) flags: DXGI_CREATE_FACTORY_FLAGS,
}

#[implement(IDXGIAdapter4)]
pub struct Adapter;

/// The adapter's description: the Mac's GPU by its Metal name, its
/// working-set size as video memory, and a LUID from its registry id.
pub(crate) fn description() -> Option<DXGI_ADAPTER_DESC3> {
    static DESC: OnceLock<Option<DXGI_ADAPTER_DESC3>> = OnceLock::new();
    *DESC.get_or_init(|| {
        let gpu = gpu()?;
        let present = mangrove_metal::present::Present::get()?;
        let mut desc = DXGI_ADAPTER_DESC3::default();
        let name = present.device_name(gpu.wm, gpu.device);
        for (slot, unit) in desc
            .Description
            .iter_mut()
            .take(127)
            .zip(name.encode_utf16())
        {
            *slot = unit;
        }
        // SAFETY: winemetal queries on our device.
        let (id, memory) = unsafe {
            (
                (present.MTLDevice_registryID)(gpu.device),
                (present.MTLDevice_recommendedMaxWorkingSetSize)(gpu.device),
            )
        };
        desc.VendorId = APPLE;
        desc.DedicatedVideoMemory = memory as usize;
        desc.SharedSystemMemory = memory as usize;
        desc.AdapterLuid = LUID {
            LowPart: id as u32,
            HighPart: (id >> 32) as i32,
        };
        Some(desc)
    })
}

/// `CreateDXGIFactory2` of `dxgi.dll` (`mangrove-dxgi`), and through it
/// `CreateDXGIFactory` and `CreateDXGIFactory1`.
///
/// # Safety
/// `riid` is a valid IID; `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveCreateDXGIFactory2(
    flags: u32,
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: by the caller.
    unsafe { out.write(std::ptr::null_mut()) };
    if gpu().is_none() {
        return DXGI_ERROR_UNSUPPORTED;
    }
    let factory: IDXGIFactory6 = Factory {
        flags: DXGI_CREATE_FACTORY_FLAGS(flags),
    }
    .into();
    match hand_out(factory, riid, out) {
        Ok(()) => S_OK,
        Err(e) => e.code(),
    }
}

fn adapter() -> windows_core::Result<IDXGIAdapter4> {
    description().ok_or(windows_core::Error::from(DXGI_ERROR_NOT_FOUND))?;
    Ok(Adapter.into())
}

pub(crate) fn factory() -> IDXGIFactory6 {
    Factory {
        flags: DXGI_CREATE_FACTORY_FLAGS(0),
    }
    .into()
}

macro_rules! no_private_data {
    ($($t:ty),*) => {$(
        impl windows::Win32::Graphics::Dxgi::IDXGIObject_Impl for $t {
            fn SetPrivateData(
                &self,
                _: *const windows_core::GUID,
                _: u32,
                _: *const ::core::ffi::c_void,
            ) -> windows_core::Result<()> {
                Ok(())
            }
            fn SetPrivateDataInterface(
                &self,
                _: *const windows_core::GUID,
                _: windows_core::Ref<windows_core::IUnknown>,
            ) -> windows_core::Result<()> {
                Ok(())
            }
            fn GetPrivateData(
                &self,
                _: *const windows_core::GUID,
                _: *mut u32,
                _: *mut ::core::ffi::c_void,
            ) -> windows_core::Result<()> {
                Err(windows::Win32::Graphics::Dxgi::DXGI_ERROR_NOT_FOUND.into())
            }
            fn GetParent(
                &self,
                riid: *const windows_core::GUID,
                out: *mut *mut ::core::ffi::c_void,
            ) -> windows_core::Result<()> {
                $crate::hand_out($crate::dxgi::factory(), riid, out)
            }
        }
    )*};
}
no_private_data!(Factory_Impl, Adapter_Impl);
pub(crate) use no_private_data;

impl IDXGIFactory_Impl for Factory_Impl {
    fn EnumAdapters(&self, index: u32) -> windows_core::Result<IDXGIAdapter> {
        if index != 0 {
            return Err(DXGI_ERROR_NOT_FOUND.into());
        }
        adapter()?.cast()
    }
    fn MakeWindowAssociation(&self, _: HWND, _: DXGI_MWA_FLAGS) -> windows_core::Result<()> {
        Ok(())
    }
    fn GetWindowAssociation(&self) -> windows_core::Result<HWND> {
        Ok(HWND::default())
    }
    fn CreateSwapChain(
        &self,
        device: windows_core::Ref<windows_core::IUnknown>,
        desc: *const DXGI_SWAP_CHAIN_DESC,
        out: windows_core::OutRef<IDXGISwapChain>,
    ) -> HRESULT {
        // SAFETY: by the caller.
        let Some(d) = (unsafe { desc.as_ref() }) else {
            return DXGI_ERROR_INVALID_CALL;
        };
        let desc1 = DXGI_SWAP_CHAIN_DESC1 {
            Width: d.BufferDesc.Width,
            Height: d.BufferDesc.Height,
            Format: d.BufferDesc.Format,
            Stereo: false.into(),
            SampleDesc: d.SampleDesc,
            BufferUsage: d.BufferUsage,
            BufferCount: d.BufferCount,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: d.SwapEffect,
            AlphaMode: DXGI_ALPHA_MODE_UNSPECIFIED,
            Flags: d.Flags,
        };
        match swapchain::create(device.as_ref(), d.OutputWindow, &desc1)
            .and_then(|s| s.cast::<IDXGISwapChain>())
        {
            Ok(s) => out.write(Some(s)).into(),
            Err(e) => e.code(),
        }
    }
    fn CreateSoftwareAdapter(&self, _: HMODULE) -> windows_core::Result<IDXGIAdapter> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
}

impl IDXGIFactory1_Impl for Factory_Impl {
    fn EnumAdapters1(&self, index: u32) -> windows_core::Result<IDXGIAdapter1> {
        if index != 0 {
            return Err(DXGI_ERROR_NOT_FOUND.into());
        }
        adapter()?.cast()
    }
    fn IsCurrent(&self) -> windows_core::BOOL {
        true.into()
    }
}

impl IDXGIFactory2_Impl for Factory_Impl {
    fn IsWindowedStereoEnabled(&self) -> windows_core::BOOL {
        false.into()
    }
    fn CreateSwapChainForHwnd(
        &self,
        device: windows_core::Ref<windows_core::IUnknown>,
        hwnd: HWND,
        desc: *const DXGI_SWAP_CHAIN_DESC1,
        _fullscreen: *const DXGI_SWAP_CHAIN_FULLSCREEN_DESC,
        _output: windows_core::Ref<IDXGIOutput>,
    ) -> windows_core::Result<IDXGISwapChain1> {
        // SAFETY: by the caller.
        let desc =
            unsafe { desc.as_ref() }.ok_or(windows_core::Error::from(DXGI_ERROR_INVALID_CALL))?;
        swapchain::create(device.as_ref(), hwnd, desc)
    }
    fn CreateSwapChainForCoreWindow(
        &self,
        _: windows_core::Ref<windows_core::IUnknown>,
        _: windows_core::Ref<windows_core::IUnknown>,
        _: *const DXGI_SWAP_CHAIN_DESC1,
        _: windows_core::Ref<IDXGIOutput>,
    ) -> windows_core::Result<IDXGISwapChain1> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn GetSharedResourceAdapterLuid(&self, _: HANDLE) -> windows_core::Result<LUID> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn RegisterStereoStatusWindow(&self, _: HWND, _: u32) -> windows_core::Result<u32> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn RegisterStereoStatusEvent(&self, _: HANDLE) -> windows_core::Result<u32> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn UnregisterStereoStatus(&self, _: u32) {}
    fn RegisterOcclusionStatusWindow(&self, _: HWND, _: u32) -> windows_core::Result<u32> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn RegisterOcclusionStatusEvent(&self, _: HANDLE) -> windows_core::Result<u32> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn UnregisterOcclusionStatus(&self, _: u32) {}
    fn CreateSwapChainForComposition(
        &self,
        _: windows_core::Ref<windows_core::IUnknown>,
        _: *const DXGI_SWAP_CHAIN_DESC1,
        _: windows_core::Ref<IDXGIOutput>,
    ) -> windows_core::Result<IDXGISwapChain1> {
        stub("IDXGIFactory2::CreateSwapChainForComposition");
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
}

impl IDXGIFactory3_Impl for Factory_Impl {
    fn GetCreationFlags(&self) -> DXGI_CREATE_FACTORY_FLAGS {
        self.flags
    }
}

impl IDXGIFactory4_Impl for Factory_Impl {
    fn EnumAdapterByLuid(
        &self,
        luid: &LUID,
        riid: *const GUID,
        out: *mut *mut c_void,
    ) -> windows_core::Result<()> {
        let ours = description().map(|d| d.AdapterLuid);
        if ours.is_none_or(|o| (o.LowPart, o.HighPart) != (luid.LowPart, luid.HighPart)) {
            return Err(DXGI_ERROR_NOT_FOUND.into());
        }
        hand_out(adapter()?, riid, out)
    }
    fn EnumWarpAdapter(&self, _: *const GUID, _: *mut *mut c_void) -> windows_core::Result<()> {
        // A Mac has no software rasteriser.
        Err(DXGI_ERROR_NOT_FOUND.into())
    }
}

impl IDXGIFactory5_Impl for Factory_Impl {
    fn CheckFeatureSupport(
        &self,
        feature: DXGI_FEATURE,
        data: *mut c_void,
        size: u32,
    ) -> windows_core::Result<()> {
        if feature != DXGI_FEATURE_PRESENT_ALLOW_TEARING || size != 4 || data.is_null() {
            return Err(E_INVALIDARG.into());
        }
        // Presents with a sync interval of 0 do not wait for the display.
        // SAFETY: by the caller: a BOOL.
        unsafe { data.cast::<windows_core::BOOL>().write(true.into()) };
        Ok(())
    }
}

impl IDXGIFactory6_Impl for Factory_Impl {
    fn EnumAdapterByGpuPreference(
        &self,
        index: u32,
        _: DXGI_GPU_PREFERENCE,
        riid: *const GUID,
        out: *mut *mut c_void,
    ) -> windows_core::Result<()> {
        if index != 0 {
            return Err(DXGI_ERROR_NOT_FOUND.into());
        }
        hand_out(adapter()?, riid, out)
    }
}

impl IDXGIAdapter_Impl for Adapter_Impl {
    fn EnumOutputs(&self, _: u32) -> windows_core::Result<IDXGIOutput> {
        Err(DXGI_ERROR_NOT_FOUND.into())
    }
    fn GetDesc(&self) -> windows_core::Result<DXGI_ADAPTER_DESC> {
        let d = description().ok_or(windows_core::Error::from(E_FAIL))?;
        Ok(DXGI_ADAPTER_DESC {
            Description: d.Description,
            VendorId: d.VendorId,
            DeviceId: d.DeviceId,
            SubSysId: d.SubSysId,
            Revision: d.Revision,
            DedicatedVideoMemory: d.DedicatedVideoMemory,
            DedicatedSystemMemory: d.DedicatedSystemMemory,
            SharedSystemMemory: d.SharedSystemMemory,
            AdapterLuid: d.AdapterLuid,
        })
    }
    fn CheckInterfaceSupport(&self, _: *const GUID) -> windows_core::Result<i64> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
}

impl IDXGIAdapter1_Impl for Adapter_Impl {
    fn GetDesc1(&self) -> windows_core::Result<DXGI_ADAPTER_DESC1> {
        let d = self.GetDesc()?;
        Ok(DXGI_ADAPTER_DESC1 {
            Description: d.Description,
            VendorId: d.VendorId,
            DeviceId: d.DeviceId,
            SubSysId: d.SubSysId,
            Revision: d.Revision,
            DedicatedVideoMemory: d.DedicatedVideoMemory,
            DedicatedSystemMemory: d.DedicatedSystemMemory,
            SharedSystemMemory: d.SharedSystemMemory,
            AdapterLuid: d.AdapterLuid,
            Flags: 0,
        })
    }
}

impl IDXGIAdapter2_Impl for Adapter_Impl {
    fn GetDesc2(&self) -> windows_core::Result<DXGI_ADAPTER_DESC2> {
        let d = self.GetDesc()?;
        Ok(DXGI_ADAPTER_DESC2 {
            Description: d.Description,
            VendorId: d.VendorId,
            DeviceId: d.DeviceId,
            SubSysId: d.SubSysId,
            Revision: d.Revision,
            DedicatedVideoMemory: d.DedicatedVideoMemory,
            DedicatedSystemMemory: d.DedicatedSystemMemory,
            SharedSystemMemory: d.SharedSystemMemory,
            AdapterLuid: d.AdapterLuid,
            ..Default::default()
        })
    }
}

impl IDXGIAdapter3_Impl for Adapter_Impl {
    fn RegisterHardwareContentProtectionTeardownStatusEvent(
        &self,
        _: HANDLE,
    ) -> windows_core::Result<u32> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn UnregisterHardwareContentProtectionTeardownStatus(&self, _: u32) {}
    fn QueryVideoMemoryInfo(
        &self,
        node: u32,
        group: DXGI_MEMORY_SEGMENT_GROUP,
        out: *mut DXGI_QUERY_VIDEO_MEMORY_INFO,
    ) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let out = unsafe { out.as_mut() }.ok_or(windows_core::Error::from(E_INVALIDARG))?;
        if node != 0 {
            return Err(E_INVALIDARG.into());
        }
        *out = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // Memory is unified: all of it is local, as on an integrated GPU.
        if group == DXGI_MEMORY_SEGMENT_GROUP_LOCAL
            && let (Some(gpu), Some(present)) = (gpu(), mangrove_metal::present::Present::get())
        {
            // SAFETY: winemetal queries on our device.
            let (budget, used) = unsafe {
                (
                    (present.MTLDevice_recommendedMaxWorkingSetSize)(gpu.device),
                    (present.MTLDevice_currentAllocatedSize)(gpu.device),
                )
            };
            out.Budget = budget;
            out.CurrentUsage = used;
            out.AvailableForReservation = budget / 2;
        }
        Ok(())
    }
    fn SetVideoMemoryReservation(
        &self,
        _: u32,
        _: DXGI_MEMORY_SEGMENT_GROUP,
        _: u64,
    ) -> windows_core::Result<()> {
        Ok(())
    }
    fn RegisterVideoMemoryBudgetChangeNotificationEvent(
        &self,
        _: HANDLE,
    ) -> windows_core::Result<u32> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn UnregisterVideoMemoryBudgetChangeNotification(&self, _: u32) {}
}

impl IDXGIAdapter4_Impl for Adapter_Impl {
    fn GetDesc3(&self) -> windows_core::Result<DXGI_ADAPTER_DESC3> {
        description().ok_or(windows_core::Error::from(E_FAIL))
    }
}

/// `DXGI_COLOR_SPACE_TYPE` as `WMTColorSpace`, where a layer shows it.
pub(crate) fn color_space(space: DXGI_COLOR_SPACE_TYPE) -> Option<u64> {
    use mangrove_metal::present::color_space::*;
    Some(match space {
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 => SRGB,
        DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 => HDR_SCRGB,
        DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 => HDR_PQ,
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P2020 => BT2020,
        _ => return None,
    })
}
