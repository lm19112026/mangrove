// Generated once from the windows crate's Direct3D12 traits (windows 0.62):
// every method of every interface the objects implement, reporting itself
// until it is given a body. Maintained by hand from here on.

#![allow(unused_variables)]

use super::*;
impl ID3D12Object_Impl for Device_Impl {
    fn GetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        pdatasize: *mut u32,
        pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::GetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        datasize: u32,
        pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        Ok(())
    }
    fn SetPrivateDataInterface(
        &self,
        guid: *const windows_core::GUID,
        pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        Ok(())
    }
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12Device_Impl for Device_Impl {
    fn GetNodeCount(&self) -> u32 {
        1
    }
    fn CreateCommandQueue(
        &self,
        pdesc: *const D3D12_COMMAND_QUEUE_DESC,
        riid: *const windows_core::GUID,
        ppcommandqueue: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let desc = unsafe { pdesc.as_ref() }.copied().unwrap_or_default();
        // `TARPON_ASYNC_QUEUE=1`: a compute queue encodes into the second
        // Metal queue (`lanes`).
        let lane = if lanes::staging_wanted(&desc) && lanes::make_staging(self.gpu) {
            // `TARPON_STAGING_LANE=1`: tarpon-gpu's staging queue.
            lanes::STAGING
        } else {
            let second = desc.Type == D3D12_COMMAND_LIST_TYPE_COMPUTE
                && lanes::on()
                && lanes::make(self.gpu);
            // `TARPON_STAGING_LANE_EAGER=1`: the staging lane is made now.
            if second && lanes::staging_eager() {
                lanes::make_staging(self.gpu);
            }
            usize::from(second)
        };
        let q: ID3D12CommandQueue = Queue {
            device: self.device2(),
            desc,
            lane,
            staging: std::sync::atomic::AtomicBool::new(false),
        }
        .into();
        hand_out(q, riid, ppcommandqueue)
    }
    fn CreateCommandAllocator(
        &self,
        r#type: D3D12_COMMAND_LIST_TYPE,
        riid: *const windows_core::GUID,
        ppcommandallocator: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        let a: ID3D12CommandAllocator = Allocator {
            device: self.device2(),
        }
        .into();
        hand_out(a, riid, ppcommandallocator)
    }
    fn CreateGraphicsPipelineState(
        &self,
        pdesc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        riid: *const windows_core::GUID,
        pppipelinestate: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let desc = unsafe { pdesc.as_ref() }.ok_or(windows_core::Error::from(E_INVALIDARG))?;
        // SAFETY: the caller's description and what it points to, for the call.
        let d = unsafe { graphics::Desc::classic(desc) };
        let started = std::time::Instant::now();
        let pipeline = graphics::pipeline(self.gpu, &d, self.device2());
        submit::made_pipeline(started);
        let p: ID3D12PipelineState = pipeline?.into();
        hand_out(p, riid, pppipelinestate)
    }
    fn CreateComputePipelineState(
        &self,
        pdesc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
        riid: *const windows_core::GUID,
        pppipelinestate: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let desc = unsafe { pdesc.as_ref() }.ok_or(windows_core::Error::from(E_INVALIDARG))?;
        let root = desc
            .pRootSignature
            .as_ref()
            .ok_or(windows_core::Error::from(E_INVALIDARG))?;
        let root: &RootSignature = root.cast_object_ref::<RootSignature>()?;
        let code = desc.CS;
        // SAFETY: the caller's shader bytecode.
        let dxil = unsafe {
            std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength)
        };
        let started = std::time::Instant::now();
        let pipeline = pipeline::compute(self.gpu, dxil, &root.parsed, self.device2());
        submit::made_pipeline(started);
        let p: ID3D12PipelineState = pipeline?.into();
        hand_out(p, riid, pppipelinestate)
    }
    fn CreateCommandList(
        &self,
        nodemask: u32,
        r#type: D3D12_COMMAND_LIST_TYPE,
        pcommandallocator: windows_core::Ref<ID3D12CommandAllocator>,
        pinitialstate: windows_core::Ref<ID3D12PipelineState>,
        riid: *const windows_core::GUID,
        ppcommandlist: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        let list = List {
            epoch: Mutex::new(epochs::Scope::none()),
            device: self.device2(),
            kind: r#type,
            cmds: Mutex::new(std::sync::Arc::new(Recorded::default())),
        };
        if let Some(p) = pinitialstate.as_ref() {
            list.push(Cmd::Pipeline(p.clone()));
        }
        let l: ID3D12GraphicsCommandList6 = list.into();
        hand_out(l, riid, ppcommandlist)
    }
    fn CheckFeatureSupport(
        &self,
        feature: D3D12_FEATURE,
        pfeaturesupportdata: *mut core::ffi::c_void,
        featuresupportdatasize: u32,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller's structure of the size it names.
        unsafe { features::check(feature, pfeaturesupportdata, featuresupportdatasize) }
    }
    fn CreateDescriptorHeap(
        &self,
        pdescriptorheapdesc: *const D3D12_DESCRIPTOR_HEAP_DESC,
        riid: *const windows_core::GUID,
        ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let desc = unsafe { pdescriptorheapdesc.as_ref() }
            .copied()
            .ok_or(windows_core::Error::from(E_INVALIDARG))?;
        let count = desc.NumDescriptors as usize;
        let visible = desc.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
        let (buffer, gpu, cpu) = if visible {
            self.gpu
                .wm
                .new_buffer(
                    self.gpu.device,
                    (count.max(1) * ENTRY) as u64,
                    tarpon_metal::STORAGE_SHARED | crate::untracked(),
                )
                .ok_or(windows_core::Error::from(E_OUTOFMEMORY))?
        } else {
            (
                0,
                0,
                Box::leak(vec![0u8; count.max(1) * ENTRY].into_boxed_slice()).as_mut_ptr(),
            )
        };
        // SAFETY: fresh memory of this size.
        unsafe { std::ptr::write_bytes(cpu, 0, count * ENTRY) };
        // Written in GPU order: views land in memory of the CPU's, and
        // reach the Metal buffer at the head of the next submission.
        let (cpu, patched) = if visible && patches::on() {
            let mine = Box::leak(vec![0u8; count.max(1) * ENTRY].into_boxed_slice()).as_mut_ptr();
            (
                mine,
                Some(patches::Patched::new(buffer, cpu as usize, count)),
            )
        } else {
            (cpu, None)
        };
        let slots: &'static Slots = Box::leak(Box::new(Slots {
            cpu: cpu as usize,
            gpu,
            count,
            resources: Resources::new(count),
            patched,
        }));
        add_heap(slots);
        // Tables are GPU addresses into heaps, read wherever they point: every
        // shader-visible heap stays resident, bound or not.
        residency::add(buffer);
        let h: ID3D12DescriptorHeap = Heap {
            device: self.device2(),
            desc,
            buffer,
            gpu,
            slots,
        }
        .into();
        hand_out(h, riid, ppvheap)
    }
    fn GetDescriptorHandleIncrementSize(
        &self,
        descriptorheaptype: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) -> u32 {
        ENTRY as u32
    }
    fn CreateRootSignature(
        &self,
        nodemask: u32,
        pblobwithrootsignature: *const core::ffi::c_void,
        bloblengthinbytes: usize,
        riid: *const windows_core::GUID,
        ppvrootsignature: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: the caller's blob of this length.
        let bytes = unsafe {
            std::slice::from_raw_parts(pblobwithrootsignature.cast::<u8>(), bloblengthinbytes)
        };
        let parsed = root::parse(bytes).ok_or(windows_core::Error::from(E_INVALIDARG))?;
        let r: ID3D12RootSignature = RootSignature {
            device: self.device2(),
            parsed,
        }
        .into();
        hand_out(r, riid, ppvrootsignature)
    }
    fn CreateConstantBufferView(
        &self,
        pdesc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: by the caller.
        if let Some(d) = unsafe { pdesc.as_ref() } {
            views::write(
                destdescriptor.ptr,
                tarpon_metal::DescriptorEntry::buffer(d.BufferLocation, u64::from(d.SizeInBytes)),
                buffer_at(d.BufferLocation).unwrap_or(0),
            );
        }
    }
    fn CreateShaderResourceView(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pdesc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: by the caller.
        views::srv(
            presource.as_ref(),
            unsafe { pdesc.as_ref() },
            destdescriptor.ptr,
        );
    }
    fn CreateUnorderedAccessView(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pcounterresource: windows_core::Ref<ID3D12Resource>,
        pdesc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: by the caller.
        views::uav(
            presource.as_ref(),
            unsafe { pdesc.as_ref() },
            destdescriptor.ptr,
        );
    }
    fn CreateRenderTargetView(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pdesc: *const D3D12_RENDER_TARGET_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let Some(r) = resource::of(presource.as_ref()) else {
            return;
        };
        // A view with no description, or of an array, spans its slices.
        let all = r.slices;
        // SAFETY: by the caller; the union member the dimension names, in each arm.
        let (format, level, slice, count) = match unsafe { pdesc.as_ref() } {
            None => (
                windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                0,
                0,
                all,
            ),
            // SAFETY: the union member the dimension names, in each arm.
            Some(d) => unsafe {
                let a = &d.Anonymous;
                match d.ViewDimension {
                    D3D12_RTV_DIMENSION_TEXTURE1D => (d.Format, a.Texture1D.MipSlice, 0, 1),
                    D3D12_RTV_DIMENSION_TEXTURE1DARRAY => (
                        d.Format,
                        a.Texture1DArray.MipSlice,
                        a.Texture1DArray.FirstArraySlice,
                        a.Texture1DArray.ArraySize,
                    ),
                    D3D12_RTV_DIMENSION_TEXTURE2D => (d.Format, a.Texture2D.MipSlice, 0, 1),
                    D3D12_RTV_DIMENSION_TEXTURE2DARRAY => (
                        d.Format,
                        a.Texture2DArray.MipSlice,
                        a.Texture2DArray.FirstArraySlice,
                        a.Texture2DArray.ArraySize,
                    ),
                    D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => (
                        d.Format,
                        0,
                        a.Texture2DMSArray.FirstArraySlice,
                        a.Texture2DMSArray.ArraySize,
                    ),
                    D3D12_RTV_DIMENSION_TEXTURE3D => {
                        (d.Format, a.Texture3D.MipSlice, a.Texture3D.FirstWSlice, 1)
                    }
                    _ => (d.Format, 0, 0, 1),
                }
            },
        };
        views::write_target(
            destdescriptor.ptr,
            views::target(r, format, level, slice, count, false),
        );
    }
    fn CreateDepthStencilView(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pdesc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let Some(r) = resource::of(presource.as_ref()) else {
            return;
        };
        // A view with no description, or of an array, spans its slices.
        let all = r.slices;
        // SAFETY: by the caller; the union member the dimension names, in each arm.
        let (format, level, slice, count) = match unsafe { pdesc.as_ref() } {
            None => (
                windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                0,
                0,
                all,
            ),
            // SAFETY: the union member the dimension names, in each arm.
            Some(d) => unsafe {
                let a = &d.Anonymous;
                match d.ViewDimension {
                    D3D12_DSV_DIMENSION_TEXTURE1D => (d.Format, a.Texture1D.MipSlice, 0, 1),
                    D3D12_DSV_DIMENSION_TEXTURE1DARRAY => (
                        d.Format,
                        a.Texture1DArray.MipSlice,
                        a.Texture1DArray.FirstArraySlice,
                        a.Texture1DArray.ArraySize,
                    ),
                    D3D12_DSV_DIMENSION_TEXTURE2D => (d.Format, a.Texture2D.MipSlice, 0, 1),
                    D3D12_DSV_DIMENSION_TEXTURE2DARRAY => (
                        d.Format,
                        a.Texture2DArray.MipSlice,
                        a.Texture2DArray.FirstArraySlice,
                        a.Texture2DArray.ArraySize,
                    ),
                    D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => (
                        d.Format,
                        0,
                        a.Texture2DMSArray.FirstArraySlice,
                        a.Texture2DMSArray.ArraySize,
                    ),
                    _ => (d.Format, 0, 0, 1),
                }
            },
        };
        views::write_target(
            destdescriptor.ptr,
            views::target(r, format, level, slice, count, true),
        );
    }
    fn CreateSampler(
        &self,
        pdesc: *const D3D12_SAMPLER_DESC,
        destdescriptor: &D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: by the caller.
        if let Some(d) = unsafe { pdesc.as_ref() } {
            views::write(destdescriptor.ptr, textures::sampler(d), 0);
        }
    }
    fn CopyDescriptors(
        &self,
        numdestdescriptorranges: u32,
        pdestdescriptorrangestarts: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        pdestdescriptorrangesizes: *const u32,
        numsrcdescriptorranges: u32,
        psrcdescriptorrangestarts: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        psrcdescriptorrangesizes: *const u32,
        descriptorheapstype: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        let _ = descriptorheapstype;
        // SAFETY: the caller's arrays of this many range starts and sizes (null
        // sizes: ranges of one).
        let (dst, dst_sizes, src, src_sizes) = unsafe {
            (
                slice(pdestdescriptorrangestarts, numdestdescriptorranges),
                (!pdestdescriptorrangesizes.is_null())
                    .then(|| slice(pdestdescriptorrangesizes, numdestdescriptorranges)),
                slice(psrcdescriptorrangestarts, numsrcdescriptorranges),
                (!psrcdescriptorrangesizes.is_null())
                    .then(|| slice(psrcdescriptorrangesizes, numsrcdescriptorranges)),
            )
        };
        let size = |sizes: Option<&[u32]>, i: usize| sizes.map_or(1, |s| s[i] as usize);
        // Both lists name the same number of descriptors, in order: copy them in
        // runs that end where either list's range ends, all in one go.
        let mut runs: Vec<(usize, usize, usize)> = Vec::with_capacity(dst.len().max(src.len()));
        let (mut d, mut d_at) = (0usize, 0usize);
        let (mut s, mut s_at) = (0usize, 0usize);
        while d < dst.len() && s < src.len() {
            let d_left = size(dst_sizes, d) - d_at;
            let s_left = size(src_sizes, s) - s_at;
            let n = d_left.min(s_left);
            if n > 0 {
                runs.push((dst[d].ptr + d_at * ENTRY, src[s].ptr + s_at * ENTRY, n));
            }
            d_at += n;
            s_at += n;
            if d_at >= size(dst_sizes, d) {
                d += 1;
                d_at = 0;
            }
            if s_at >= size(src_sizes, s) {
                s += 1;
                s_at = 0;
            }
        }
        views::copy_all(&runs);
    }
    fn CopyDescriptorsSimple(
        &self,
        numdescriptors: u32,
        destdescriptorrangestart: &D3D12_CPU_DESCRIPTOR_HANDLE,
        srcdescriptorrangestart: &D3D12_CPU_DESCRIPTOR_HANDLE,
        descriptorheapstype: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        views::copy(
            destdescriptorrangestart.ptr,
            srcdescriptorrangestart.ptr,
            numdescriptors as usize,
        );
    }
    fn GetResourceAllocationInfo(
        &self,
        visiblemask: u32,
        numresourcedescs: u32,
        presourcedescs: *const D3D12_RESOURCE_DESC,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        let descs = if presourcedescs.is_null() || numresourcedescs == 0 {
            &[][..]
        } else {
            // SAFETY: by the caller, `numresourcedescs` descriptions.
            unsafe { std::slice::from_raw_parts(presourcedescs, numresourcedescs as usize) }
        };
        resource::allocation_info(self.gpu, descs)
    }
    fn GetCustomHeapProperties(
        &self,
        nodemask: u32,
        heaptype: D3D12_HEAP_TYPE,
    ) -> D3D12_HEAP_PROPERTIES {
        stub("ID3D12Device::GetCustomHeapProperties");
        Default::default()
    }
    fn CreateCommittedResource(
        &self,
        pheapproperties: *const D3D12_HEAP_PROPERTIES,
        heapflags: D3D12_HEAP_FLAGS,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialresourcestate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        riidresource: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let desc = unsafe { pdesc.as_ref() }
            .copied()
            .ok_or(windows_core::Error::from(E_INVALIDARG))?;
        let r = resource::committed(self.gpu, &desc, heapflags, self.device2())?;
        let r: ID3D12Resource = r.into();
        hand_out(r, riidresource, ppvresource)
    }
    fn CreateHeap(
        &self,
        pdesc: *const D3D12_HEAP_DESC,
        riid: *const windows_core::GUID,
        ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let desc = unsafe { pdesc.as_ref() }
            .copied()
            .ok_or(windows_core::Error::from(E_INVALIDARG))?;
        // `TARPON_D3D12_TILES=1`: a Metal placement heap (`tiles`), whose
        // tiles reserved buffers can map; as with the switch off where
        // tarponmsc has no tiles call (an older one).
        if tiles::takes(&desc) {
            match tiles::create_heap(self.gpu, &desc, self.device2()) {
                Ok(heap) => return hand_out(heap, riid, ppvheap),
                Err(e) if e.code() == E_NOTIMPL => {}
                Err(e) => return Err(e),
            }
        }
        match memheap::create(self.gpu, self.device2(), &desc) {
            Ok(heap) => hand_out(heap, riid, ppvheap),
            Err(e) if e.code() == E_NOTIMPL => {
                stub("ID3D12Device::CreateHeap");
                Err(e)
            }
            Err(e) => Err(e),
        }
    }
    fn CreatePlacedResource(
        &self,
        pheap: windows_core::Ref<ID3D12Heap>,
        heapoffset: u64,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialstate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        riid: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        let heap = pheap
            .as_ref()
            .ok_or(windows_core::Error::from(E_INVALIDARG))?;
        // SAFETY: by the caller.
        let desc = unsafe { pdesc.as_ref() }
            .copied()
            .ok_or(windows_core::Error::from(E_INVALIDARG))?;
        let _ = (initialstate, poptimizedclearvalue);
        if tiles::on() && tiles::heap_of(heap).is_some() {
            let r: ID3D12Resource = tiles::placed(heap, heapoffset, &desc, self.device2())?.into();
            return hand_out(r, riid, ppvresource);
        }
        let Ok(heap) = heap.cast_object_ref::<memheap::MemHeap>() else {
            stub("ID3D12Device::CreatePlacedResource in a heap of CreateHeap");
            return Err(E_NOTIMPL.into());
        };
        let r = memheap::placed(self.gpu, heap, heapoffset, &desc, self.device2())?;
        let r: ID3D12Resource = r.into();
        hand_out(r, riid, ppvresource)
    }
    fn CreateReservedResource(
        &self,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialstate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: *const D3D12_CLEAR_VALUE,
        riid: *const windows_core::GUID,
        ppvresource: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // `TARPON_D3D12_TILES=1`: a buffer over tiles of heaps (`tiles`).
        if tiles::on() {
            // SAFETY: by the caller.
            let desc = unsafe { pdesc.as_ref() }
                .copied()
                .ok_or(windows_core::Error::from(E_INVALIDARG))?;
            let _ = (initialstate, poptimizedclearvalue);
            let r = tiles::reserved::create(self.gpu, &desc, self.device2())?;
            let r: ID3D12Resource = r.into();
            return hand_out(r, riid, ppvresource);
        }
        stub("ID3D12Device::CreateReservedResource");
        Err(E_NOTIMPL.into())
    }
    fn CreateSharedHandle(
        &self,
        pobject: windows_core::Ref<ID3D12DeviceChild>,
        pattributes: *const windows::Win32::Security::SECURITY_ATTRIBUTES,
        access: u32,
        name: &windows_core::PCWSTR,
    ) -> windows_core::Result<windows::Win32::Foundation::HANDLE> {
        stub("ID3D12Device::CreateSharedHandle");
        Err(E_NOTIMPL.into())
    }
    fn OpenSharedHandle(
        &self,
        nthandle: windows::Win32::Foundation::HANDLE,
        riid: *const windows_core::GUID,
        ppvobj: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Device::OpenSharedHandle");
        Err(E_NOTIMPL.into())
    }
    fn OpenSharedHandleByName(
        &self,
        name: &windows_core::PCWSTR,
        access: u32,
    ) -> windows_core::Result<windows::Win32::Foundation::HANDLE> {
        stub("ID3D12Device::OpenSharedHandleByName");
        Err(E_NOTIMPL.into())
    }
    fn MakeResident(
        &self,
        numobjects: u32,
        ppobjects: *const Option<ID3D12Pageable>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Device::MakeResident");
        Err(E_NOTIMPL.into())
    }
    fn Evict(
        &self,
        numobjects: u32,
        ppobjects: *const Option<ID3D12Pageable>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Device::Evict");
        Err(E_NOTIMPL.into())
    }
    fn CreateFence(
        &self,
        initialvalue: u64,
        flags: D3D12_FENCE_FLAGS,
        riid: *const windows_core::GUID,
        ppfence: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        let f: ID3D12Fence = Fence {
            device: self.device2(),
            value: Mutex::new((initialvalue, Vec::new())),
            asked: std::sync::atomic::AtomicU64::new(initialvalue),
            gpu: Mutex::new(lanes::FenceGpu::default()),
            completed: std::sync::atomic::AtomicU64::new(initialvalue),
            reaching: std::sync::atomic::AtomicBool::new(false),
            set_ns: std::sync::atomic::AtomicU64::new(0),
            polled: std::sync::atomic::AtomicU64::new(initialvalue),
        }
        .into();
        hand_out(f, riid, ppfence)
    }
    fn GetDeviceRemovedReason(&self) -> windows_core::Result<()> {
        Ok(())
    }
    fn GetCopyableFootprints(
        &self,
        presourcedesc: *const D3D12_RESOURCE_DESC,
        firstsubresource: u32,
        numsubresources: u32,
        baseoffset: u64,
        playouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        pnumrows: *mut u32,
        prowsizeinbytes: *mut u64,
        ptotalbytes: *mut u64,
    ) {
        // SAFETY: by the caller.
        if let Some(d) = unsafe { presourcedesc.as_ref() } {
            textures::footprints(
                d,
                firstsubresource,
                numsubresources,
                baseoffset,
                playouts,
                pnumrows,
                prowsizeinbytes,
                ptotalbytes,
            );
        }
    }
    fn CreateQueryHeap(
        &self,
        pdesc: *const D3D12_QUERY_HEAP_DESC,
        riid: *const windows_core::GUID,
        ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Device::CreateQueryHeap");
        Err(E_NOTIMPL.into())
    }
    fn SetStablePowerState(&self, enable: windows_core::BOOL) -> windows_core::Result<()> {
        stub("ID3D12Device::SetStablePowerState");
        Err(E_NOTIMPL.into())
    }
    fn CreateCommandSignature(
        &self,
        pdesc: *const D3D12_COMMAND_SIGNATURE_DESC,
        prootsignature: windows_core::Ref<ID3D12RootSignature>,
        riid: *const windows_core::GUID,
        ppvcommandsignature: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        let _ = prootsignature;
        // SAFETY: by the caller.
        let desc = unsafe { pdesc.as_ref() }.ok_or(windows_core::Error::from(E_INVALIDARG))?;
        let s = indirect::signature(desc, self.device2())
            .ok_or(windows_core::Error::from(E_NOTIMPL))?;
        let s: ID3D12CommandSignature = s.into();
        hand_out(s, riid, ppvcommandsignature)
    }
    fn GetResourceTiling(
        &self,
        ptiledresource: windows_core::Ref<ID3D12Resource>,
        pnumtilesforentireresource: *mut u32,
        ppackedmipdesc: *mut D3D12_PACKED_MIP_INFO,
        pstandardtileshapefornonpackedmips: *mut D3D12_TILE_SHAPE,
        pnumsubresourcetilings: *mut u32,
        firstsubresourcetilingtoget: u32,
        psubresourcetilingsfornonpackedmips: *mut D3D12_SUBRESOURCE_TILING,
    ) {
        // `TARPON_D3D12_TILES=1`: a reserved buffer's tiles (`tiles`).
        if tiles::on() {
            // SAFETY: the caller's outputs.
            let tiled = unsafe {
                tiles::reserved::tiling(
                    ptiledresource.as_ref(),
                    pnumtilesforentireresource,
                    ppackedmipdesc,
                    pstandardtileshapefornonpackedmips,
                    pnumsubresourcetilings,
                    firstsubresourcetilingtoget,
                    psubresourcetilingsfornonpackedmips,
                )
            };
            if tiled {
                return;
            }
        }
        stub("ID3D12Device::GetResourceTiling");
    }
    fn GetAdapterLuid(&self) -> windows::Win32::Foundation::LUID {
        adapter_luid()
    }
}

impl ID3D12Device1_Impl for Device_Impl {
    fn CreatePipelineLibrary(
        &self,
        plibraryblob: *const core::ffi::c_void,
        bloblength: usize,
        riid: *const windows_core::GUID,
        pppipelinelibrary: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Device1::CreatePipelineLibrary");
        Err(E_NOTIMPL.into())
    }
    fn SetEventOnMultipleFenceCompletion(
        &self,
        ppfences: *const Option<ID3D12Fence>,
        pfencevalues: *const u64,
        numfences: u32,
        flags: D3D12_MULTIPLE_FENCE_WAIT_FLAGS,
        hevent: windows::Win32::Foundation::HANDLE,
    ) -> windows_core::Result<()> {
        stub("ID3D12Device1::SetEventOnMultipleFenceCompletion");
        Err(E_NOTIMPL.into())
    }
    fn SetResidencyPriority(
        &self,
        numobjects: u32,
        ppobjects: *const Option<ID3D12Pageable>,
        ppriorities: *const D3D12_RESIDENCY_PRIORITY,
    ) -> windows_core::Result<()> {
        stub("ID3D12Device1::SetResidencyPriority");
        Err(E_NOTIMPL.into())
    }
}

impl ID3D12Device2_Impl for Device_Impl {
    fn CreatePipelineState(
        &self,
        pdesc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
        riid: *const windows_core::GUID,
        pppipelinestate: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let desc = unsafe { pdesc.as_ref() }.ok_or(windows_core::Error::from(E_INVALIDARG))?;
        // SAFETY: the caller's stream and what it points to, for the call.
        let Some(d) = (unsafe { graphics::Desc::stream(desc) }) else {
            stub("ID3D12Device2::CreatePipelineState (an unknown stream)");
            return Err(E_NOTIMPL.into());
        };
        // A compute pipeline as a stream (its root signature and shader).
        if !d.cs.is_empty() {
            let root = d.root.ok_or(windows_core::Error::from(E_INVALIDARG))?;
            let started = std::time::Instant::now();
            let pipeline = pipeline::compute(self.gpu, d.cs, &root.parsed, self.device2());
            submit::made_pipeline(started);
            let p: ID3D12PipelineState = pipeline?.into();
            return hand_out(p, riid, pppipelinestate);
        }
        let started = std::time::Instant::now();
        let pipeline = graphics::pipeline(self.gpu, &d, self.device2());
        submit::made_pipeline(started);
        let p: ID3D12PipelineState = pipeline?.into();
        hand_out(p, riid, pppipelinestate)
    }
}

impl Queue_Impl {
    /// Takes this queue as tarpon-gpu's texture staging queue: its
    /// submissions are not heads of launches, and a park hold lets its
    /// batches and signals past. Reached by `TarponSetStagingQueue` (always)
    /// and by `SetName("texture staging queue")` (tests, DRED builds).
    pub(crate) fn register_staging(&self) {
        self.staging.store(true, std::sync::atomic::Ordering::Release);
        let at = std::ptr::from_ref(self) as usize;
        let before = submit::STAGING_QUEUE.swap(at, std::sync::atomic::Ordering::AcqRel);
        if before != at {
            tracing::info!("texture staging queue registered with our D3D12 (queue {at:#x})");
        }
    }
}

impl ID3D12Object_Impl for Queue_Impl {
    fn GetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        pdatasize: *mut u32,
        pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::GetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        datasize: u32,
        pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateDataInterface(
        &self,
        guid: *const windows_core::GUID,
        pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateDataInterface");
        Err(E_NOTIMPL.into())
    }
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        // SAFETY: a NUL-terminated name from the caller.
        if !name.is_null() && unsafe { name.to_string() }.is_ok_and(|n| n == "texture staging queue") {
            self.register_staging();
        }
        Ok(())
    }
}

impl ID3D12DeviceChild_Impl for Queue_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Pageable_Impl for Queue_Impl {}

static HEAD_DRAINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Returns the monotonic count of `ExecuteCommandLists` submissions whose
/// submission-head patches and GPU view updates have drained into a command
/// buffer batch (`TARPON_ASYNC_LAUNCH=1`).
#[unsafe(no_mangle)]
pub extern "system" fn TarponHeadDrained() -> u64 {
    HEAD_DRAINED.load(std::sync::atomic::Ordering::Acquire)
}

static HEAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static HEAD_CV: std::sync::Condvar = std::sync::Condvar::new();

/// Sleeps (condvar, no spin) until [`TarponHeadDrained`] reaches `target` or
/// `max_us` microseconds pass; returns the count then (`TARPON_HEAD_DRAIN_CONDVAR=1`).
#[unsafe(no_mangle)]
pub extern "system" fn TarponWaitHeadDrained(target: u64, max_us: u64) -> u64 {
    let load = || HEAD_DRAINED.load(std::sync::atomic::Ordering::Acquire);
    if load() >= target {
        return load();
    }
    let g = HEAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _ = HEAD_CV
        .wait_timeout_while(g, std::time::Duration::from_micros(max_us), |_| load() < target)
        .unwrap_or_else(|e| e.into_inner());
    load()
}

impl ID3D12CommandQueue_Impl for Queue_Impl {
    fn UpdateTileMappings(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        numresourceregions: u32,
        presourceregionstartcoordinates: *const D3D12_TILED_RESOURCE_COORDINATE,
        presourceregionsizes: *const D3D12_TILE_REGION_SIZE,
        pheap: windows_core::Ref<ID3D12Heap>,
        numranges: u32,
        prangeflags: *const D3D12_TILE_RANGE_FLAGS,
        pheaprangestartoffsets: *const u32,
        prangetilecounts: *const u32,
        flags: D3D12_TILE_MAPPING_FLAGS,
    ) {
        // Early command buffers of ray-tracing work read tile-mapped memory
        // by address (`preencode`).
        preencode::moved();
        // `TARPON_D3D12_TILES=1`: in submission order (`tiles::reserved`).
        if tiles::on() {
            // SAFETY: the caller's arrays, as D3D12 says.
            unsafe {
                tiles::reserved::update(
                    std::ptr::from_ref(self) as usize,
                    presource.as_ref(),
                    numresourceregions,
                    presourceregionstartcoordinates,
                    presourceregionsizes,
                    pheap.as_ref(),
                    numranges,
                    prangeflags,
                    pheaprangestartoffsets,
                    prangetilecounts,
                    flags,
                );
            }
            return;
        }
        stub("ID3D12CommandQueue::UpdateTileMappings");
    }
    fn CopyTileMappings(
        &self,
        pdstresource: windows_core::Ref<ID3D12Resource>,
        pdstregionstartcoordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
        psrcresource: windows_core::Ref<ID3D12Resource>,
        psrcregionstartcoordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
        pregionsize: *const D3D12_TILE_REGION_SIZE,
        flags: D3D12_TILE_MAPPING_FLAGS,
    ) {
        preencode::moved();
        // `TARPON_D3D12_TILES=1`: in submission order (`tiles::reserved`).
        if tiles::on() {
            // SAFETY: the caller's coordinates and size, as D3D12 says.
            unsafe {
                tiles::reserved::copy(
                    std::ptr::from_ref(self) as usize,
                    pdstresource.as_ref(),
                    pdstregionstartcoordinate,
                    psrcresource.as_ref(),
                    psrcregionstartcoordinate,
                    pregionsize,
                    flags,
                );
            }
            return;
        }
        stub("ID3D12CommandQueue::CopyTileMappings");
    }
    fn ExecuteCommandLists(
        &self,
        numcommandlists: u32,
        ppcommandlists: *const Option<ID3D12CommandList>,
    ) {
        fencetime::touch();
        // SAFETY: the caller's array of this many lists.
        let lists = unsafe { std::slice::from_raw_parts(ppcommandlists, numcommandlists as usize) };
        let _one = debug::serial();
        let Some(gpu) = gpu() else { return };
        {
            let _t = prof::time(prof::P::Residency);
            residency::flush(gpu);
        }
        if self.lane != 0 {
            let _t = prof::time(prof::P::Residency);
            // What its lane's residency sets still lack (`residency`).
            residency::flush_lane(gpu, self.lane);
            submit::add(submit::S::LaneSubmissions, 1);
        }
        let queue = std::ptr::from_ref(self) as usize;
        // A parked hold (`TARPON_PARK_HELD`): the staging queue goes past
        // it; the others leave their head's view writes to the release.
        let (_past_hold, defer_head) =
            submit::park_mode(self.staging.load(std::sync::atomic::Ordering::Acquire));
        let locking = prof::time(prof::P::Lock);
        let mut batch = submit::Batch::on_lane(gpu, queue, lists.len(), self.lane);
        drop(locking);
        // View rows written ahead (`gpu_views`), then views written since
        // the last submission, in GPU order; then the heaps' translations
        // queued for one dispatch each (`TARPON_GPU_VIEWS_HEAD=1`).
        // Not on lane 1 behind a wait on lane 0 alone for a landing not
        // signalled yet (`TarponQueueWaitCpuOwnLane`): what is there is the
        // landing's staging copies, which read no heap, and a heap write
        // there would order lane 1 behind lane 0's work, which waits for
        // that landing. The writes stay queued for the next batch.
        // The heads drained are the launches' (`TarponHeadDrained`): not the
        // staging queue's submission, which may sit between a launch's start
        // and its own, and would let its target be met before its head.
        let staging_gate = self.lane == 1 && lanes::own_pending();
        if staging_gate && !self.staging.load(std::sync::atomic::Ordering::Acquire) {
            lanes::own_stray(true, "a lane-1 batch of a queue other than the staging queue");
        }
        if !staging_gate && !defer_head {
            gpu_views::apply_writes(&mut batch);
            patches::apply(&mut batch);
            gpu_views::encode_ahead_all(&mut batch);
        }
        let mut exec_state = exec::State::default();
        if !self.staging.load(std::sync::atomic::Ordering::Acquire) && !staging_gate {
            HEAD_DRAINED.fetch_add(1, std::sync::atomic::Ordering::Release);
            {
                // Taking the lock orders the add before a waiter's re-check.
                let _g = HEAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                HEAD_CV.notify_all();
            }
        }
        // Where passes' attachments are counted (`actions`), the lists'
        // commands are taken first: what follows a pass's last draw in the
        // submission decides its store actions.
        // `TARPON_ENCODE_PARALLEL=<n>`: `TARPON_FRAME_BUDGET=1`'s counting
        // alone does not need the walk in order (each part looks ahead in all
        // the lists, `parallel::encode`); `check` keeps the walk.
        let ordered = if parallel::config().relaxed && !parallel::config().check {
            actions::counting_in_order()
        } else {
            actions::counting()
        };
        if ordered {
            let all: Vec<std::sync::Arc<Recorded>> = lists
                .iter()
                .flatten()
                .filter_map(|l| l.cast_object_ref::<List>().ok())
                .map(|list| {
                    let rec = list.cmds.lock().unwrap_or_else(|e| e.into_inner());
                    if submit::lean() {
                        std::sync::Arc::clone(&rec)
                    } else {
                        std::sync::Arc::new(rec.as_ref().clone())
                    }
                })
                .collect();
            batch.cursor.lists(&all);
            // `check`: the plan of a walk that only counts.
            let planned = (parallel::config().check && !actions::counting_in_order())
                .then(|| parallel::plan(&all, &batch));
            let began = std::time::Instant::now();
            for (i, recorded) in all.iter().enumerate() {
                repeat::executed(&recorded.cmds);
                let _t = prof::time(prof::P::Run);
                batch.cursor.list = i;
                exec::run(recorded, &mut exec_state, &mut batch);
                submit::add(submit::S::Lists, 1);
            }
            if let Some(planned) = planned {
                planned.observe(began.elapsed());
            }
        }
        // Taken first, then encoded: in parts on several threads where the
        // submission is large enough (`parallel`, `TARPON_D3D12_ENCODE_THREADS`),
        // else one list after another as before.
        let mut all: Vec<std::sync::Arc<Recorded>> = Vec::with_capacity(lists.len());
        for list in lists.iter().flatten().filter(|_| !ordered) {
            if let Ok(list) = list.cast_object_ref::<List>() {
                // A closed list may be executed again, so it keeps its
                // commands: shared with this encoding where lean, else
                // copied.
                let copying = prof::time(prof::P::Clone);
                let recorded = {
                    let rec = list.cmds.lock().unwrap_or_else(|e| e.into_inner());
                    if submit::lean() {
                        std::sync::Arc::clone(&rec)
                    } else {
                        std::sync::Arc::new(rec.as_ref().clone())
                    }
                };
                drop(copying);
                repeat::executed(&recorded.cmds);
                all.push(recorded);
            }
        }
        submit::add(submit::S::Lists, all.len() as u64);
        let planned = parallel::plan(&all, &batch);
        if let Some(cuts) = &planned.cuts {
            let _t = prof::time(prof::P::Run);
            let began = std::time::Instant::now();
            parallel::encode(&mut batch, all, cuts);
            planned.held_encoded(began.elapsed());
        } else {
            let began = std::time::Instant::now();
            // Counting without the walk above (`TARPON_ENCODE_PARALLEL`):
            // the look ahead has the lists all the same.
            batch.cursor.lists(&all);
            for (i, recorded) in all.iter().enumerate() {
                let _t = prof::time(prof::P::Run);
                batch.cursor.list = i;
                exec::run(recorded, &mut exec_state, &mut batch);
            }
            planned.observe(began.elapsed());
            planned.held_encoded(began.elapsed());
        }
        // Commits what is left.
        let last = prof::time(prof::P::Last);
        drop(batch);
        drop(last);
        // Sent: the lists' own epochs (`TARPON_GPU_RELEASE_EXACT=1`) end
        // after the batch's, so nothing let go meanwhile was ticketed
        // before this work was.
        for list in lists.iter().flatten() {
            if let Ok(list) = list.cast_object_ref::<List>() {
                list.release_epoch();
            }
        }
        submit::add(submit::S::Submissions, 1);
        submit::report();
    }
    fn SetMarker(&self, metadata: u32, pdata: *const core::ffi::c_void, size: u32) {
        stub("ID3D12CommandQueue::SetMarker");
    }
    fn BeginEvent(&self, metadata: u32, pdata: *const core::ffi::c_void, size: u32) {
        stub("ID3D12CommandQueue::BeginEvent");
    }
    fn EndEvent(&self) {
        stub("ID3D12CommandQueue::EndEvent");
    }
    fn Signal(
        &self,
        pfence: windows_core::Ref<ID3D12Fence>,
        value: u64,
    ) -> windows_core::Result<()> {
        fencetime::touch();
        let queue = std::ptr::from_ref(self) as usize;
        // With a second lane, the fence's event too (`lanes`).
        if lanes::active()
            && let Some(gpu) = gpu()
        {
            return lanes::signal(gpu, self.lane, queue, pfence.ok()?, value);
        }
        // Reached once the work committed before it is done.
        submit::signal(queue, pfence.ok()?, value)
    }
    fn Wait(&self, pfence: windows_core::Ref<ID3D12Fence>, value: u64) -> windows_core::Result<()> {
        fencetime::touch();
        let queue = std::ptr::from_ref(self) as usize;
        // With a second lane, a wait for another lane's (or the CPU's)
        // signal holds this lane on the GPU (`lanes`).
        if lanes::active()
            && let Some(gpu) = gpu()
            && let Ok(fence) = pfence.ok()
            && lanes::wait(gpu, self.lane, queue, fence, value)?
        {
            submit::queue_wait(queue, fence, value);
            return Ok(());
        }
        // Not waited for on the GPU: the queues' work runs in the order it
        // was submitted (`submit`). Kept for the stall report.
        if let Ok(fence) = pfence.ok() {
            submit::queue_wait(queue, fence, value);
        }
        // `TARPON_D3D12_WAIT_BOUNDARY=1`: an event boundary there, for
        // work that reaches one heap tile through two addresses.
        if tiles::reserved::wait_boundary()
            && tiles::reserved::boundary_for_wait(queue, self.lane) && submit::bypassing_parked_hold() {
                submit::count_release_boundary();
            }
        Ok(())
    }
    fn GetTimestampFrequency(&self) -> windows_core::Result<u64> {
        Ok(1_000_000_000)
    }
    fn GetClockCalibration(
        &self,
        pgputimestamp: *mut u64,
        pcputimestamp: *mut u64,
    ) -> windows_core::Result<()> {
        stub("ID3D12CommandQueue::GetClockCalibration");
        Err(E_NOTIMPL.into())
    }
    fn GetDesc(&self) -> D3D12_COMMAND_QUEUE_DESC {
        self.desc
    }
}

impl ID3D12Object_Impl for Allocator_Impl {
    fn GetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        pdatasize: *mut u32,
        pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::GetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        datasize: u32,
        pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateDataInterface(
        &self,
        guid: *const windows_core::GUID,
        pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateDataInterface");
        Err(E_NOTIMPL.into())
    }
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12DeviceChild_Impl for Allocator_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Pageable_Impl for Allocator_Impl {}

impl ID3D12CommandAllocator_Impl for Allocator_Impl {
    fn Reset(&self) -> windows_core::Result<()> {
        fencetime::touch();
        Ok(())
    }
}

impl ID3D12Object_Impl for List_Impl {
    crate::private::private_data!();
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12DeviceChild_Impl for List_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12CommandList_Impl for List_Impl {
    fn GetType(&self) -> D3D12_COMMAND_LIST_TYPE {
        self.kind
    }
}

impl ID3D12GraphicsCommandList_Impl for List_Impl {
    fn Close(&self) -> windows_core::Result<()> {
        Ok(())
    }
    fn Reset(
        &self,
        pallocator: windows_core::Ref<ID3D12CommandAllocator>,
        pinitialstate: windows_core::Ref<ID3D12PipelineState>,
    ) -> windows_core::Result<()> {
        // The commands recorded before are gone.
        self.release_epoch();
        let mut rec = self.cmds.lock().unwrap_or_else(|e| e.into_inner());
        match std::sync::Arc::get_mut(&mut rec) {
            Some(rec) => {
                rec.cmds.clear();
                rec.has_geometry = false;
            }
            // Still being encoded: a list of its own from here on.
            None => *rec = std::sync::Arc::new(Recorded::default()),
        }
        if let Some(p) = pinitialstate.as_ref() {
            let rec = std::sync::Arc::make_mut(&mut rec);
            if draw::geometry_of(Some(p)).is_some() {
                rec.has_geometry = true;
            }
            rec.cmds.push(Cmd::Pipeline(p.clone()));
        }
        Ok(())
    }
    fn ClearState(&self, ppipelinestate: windows_core::Ref<ID3D12PipelineState>) {
        stub("ID3D12GraphicsCommandList::ClearState");
    }
    fn DrawInstanced(
        &self,
        vertexcountperinstance: u32,
        instancecount: u32,
        startvertexlocation: u32,
        startinstancelocation: u32,
    ) {
        self.push(Cmd::Draw {
            vertices: vertexcountperinstance,
            instances: instancecount,
            first_vertex: startvertexlocation,
            first_instance: startinstancelocation,
        });
    }
    fn DrawIndexedInstanced(
        &self,
        indexcountperinstance: u32,
        instancecount: u32,
        startindexlocation: u32,
        basevertexlocation: i32,
        startinstancelocation: u32,
    ) {
        self.push(Cmd::DrawIndexed {
            indices: indexcountperinstance,
            instances: instancecount,
            first_index: startindexlocation,
            base_vertex: basevertexlocation,
            first_instance: startinstancelocation,
        });
    }
    fn Dispatch(&self, threadgroupcountx: u32, threadgroupcounty: u32, threadgroupcountz: u32) {
        self.push(Cmd::Dispatch([
            threadgroupcountx,
            threadgroupcounty,
            threadgroupcountz,
        ]));
    }
    fn CopyBufferRegion(
        &self,
        pdstbuffer: windows_core::Ref<ID3D12Resource>,
        dstoffset: u64,
        psrcbuffer: windows_core::Ref<ID3D12Resource>,
        srcoffset: u64,
        numbytes: u64,
    ) {
        if let (Some(d), Some(s)) = (
            resource::of(pdstbuffer.as_ref()),
            resource::of(psrcbuffer.as_ref()),
        ) {
            self.push(Cmd::CopyBuffer {
                dst: d.buffer,
                dst_offset: d.base + dstoffset,
                src: s.buffer,
                src_offset: s.base + srcoffset,
                len: numbytes,
            });
        }
    }
    fn CopyTextureRegion(
        &self,
        pdst: *const D3D12_TEXTURE_COPY_LOCATION,
        dstx: u32,
        dsty: u32,
        dstz: u32,
        psrc: *const D3D12_TEXTURE_COPY_LOCATION,
        psrcbox: *const D3D12_BOX,
    ) {
        // SAFETY: the caller's locations and box.
        let (dst, src, b) = unsafe { (pdst.as_ref(), psrc.as_ref(), psrcbox.as_ref()) };
        if let (Some(d), Some(s)) = (dst, src) {
            match textures::copy_region(d, dstx, dsty, dstz, s, b) {
                Some(c) => self.push(c),
                None => stub("CopyTextureRegion (these locations)"),
            }
        }
    }
    fn CopyResource(
        &self,
        pdstresource: windows_core::Ref<ID3D12Resource>,
        psrcresource: windows_core::Ref<ID3D12Resource>,
    ) {
        if let (Some(d), Some(s)) = (
            resource::of(pdstresource.as_ref()),
            resource::of(psrcresource.as_ref()),
        ) {
            if d.texture != 0 && s.texture != 0 {
                // Every subresource, as presenting copies a picture into a
                // swap chain's buffer.
                let depth = |m: u32| {
                    if d.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        (u32::from(d.desc.DepthOrArraySize) >> m).max(1)
                    } else {
                        1
                    }
                };
                for level in 0..d.mips.min(s.mips) {
                    let size = [
                        ((d.desc.Width as u32) >> level).max(1),
                        (d.desc.Height >> level).max(1),
                        depth(level),
                    ];
                    let src_size = [
                        ((s.desc.Width as u32) >> level).max(1),
                        (s.desc.Height >> level).max(1),
                        size[2],
                    ];
                    // Formats of different blocks: the source's texels, as
                    // many elements (`textures::blocks_copy`).
                    let (via, src_block, dst_size) =
                        textures::blocks_copy(s, d, level, [0, 0], src_size);
                    let (size, dst_size) = if via == 0 {
                        (size, size)
                    } else {
                        (src_size, dst_size)
                    };
                    for slice in 0..d.slices.min(s.slices) {
                        self.push(Cmd::TextureToTexture {
                            src: s.texture,
                            src_level: level,
                            src_slice: slice,
                            src_origin: [0; 3],
                            size,
                            dst: d.texture,
                            dst_level: level,
                            dst_slice: slice,
                            dst_origin: [0; 3],
                            via,
                            src_block,
                            dst_size,
                        });
                    }
                }
                return;
            }
            let len = d.desc.Width.min(s.desc.Width);
            self.push(Cmd::CopyBuffer {
                dst: d.buffer,
                dst_offset: d.base,
                src: s.buffer,
                src_offset: s.base,
                len,
            });
        }
    }
    fn CopyTiles(
        &self,
        ptiledresource: windows_core::Ref<ID3D12Resource>,
        ptileregionstartcoordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
        ptileregionsize: *const D3D12_TILE_REGION_SIZE,
        pbuffer: windows_core::Ref<ID3D12Resource>,
        bufferstartoffsetinbytes: u64,
        flags: D3D12_TILE_COPY_FLAGS,
    ) {
        stub("ID3D12GraphicsCommandList::CopyTiles");
    }
    fn ResolveSubresource(
        &self,
        pdstresource: windows_core::Ref<ID3D12Resource>,
        dstsubresource: u32,
        psrcresource: windows_core::Ref<ID3D12Resource>,
        srcsubresource: u32,
        format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    ) {
        actions::resolve();
        stub("ID3D12GraphicsCommandList::ResolveSubresource");
    }
    fn IASetPrimitiveTopology(
        &self,
        primitivetopology: windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY,
    ) {
        self.push(Cmd::Topology(primitivetopology));
    }
    fn RSSetViewports(&self, numviewports: u32, pviewports: *const D3D12_VIEWPORT) {
        // SAFETY: the caller's array of this many viewports.
        self.push(Cmd::Viewports(
            unsafe { slice(pviewports, numviewports) }.to_vec(),
        ));
    }
    fn RSSetScissorRects(&self, numrects: u32, prects: *const windows::Win32::Foundation::RECT) {
        // SAFETY: the caller's array of this many rectangles.
        self.push(Cmd::Scissors(unsafe { slice(prects, numrects) }.to_vec()));
    }
    fn OMSetBlendFactor(&self, blendfactor: *const f32) {
        // SAFETY: by the caller: four values, or null for ones.
        let f = unsafe { blendfactor.cast::<[f32; 4]>().as_ref() }.copied();
        self.push(Cmd::BlendFactor(f.unwrap_or([1.0; 4])));
    }
    fn OMSetStencilRef(&self, stencilref: u32) {
        self.push(Cmd::StencilRef(stencilref));
    }
    fn SetPipelineState(&self, ppipelinestate: windows_core::Ref<ID3D12PipelineState>) {
        if let Some(p) = ppipelinestate.as_ref() {
            self.push(Cmd::Pipeline(p.clone()));
        }
    }
    fn ResourceBarrier(&self, numbarriers: u32, pbarriers: *const D3D12_RESOURCE_BARRIER) {
        let barriers = if pbarriers.is_null() {
            &[][..]
        } else {
            // SAFETY: the caller's array of this many barriers.
            unsafe { std::slice::from_raw_parts(pbarriers, numbarriers as usize) }
        };
        let aliasing = barriers
            .iter()
            .any(|b| b.Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING);
        let mut buffers = Vec::new();
        let mut every = false;
        // Behind unordered writes (`Cmd::Barrier::after_writes`): anything
        // but a whole transition out of a state no shader writes through.
        let after_writes = barriers.iter().any(|b| {
            b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
                || b.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE
                || {
                    // SAFETY: the union's member its type names.
                    let before = unsafe { b.Anonymous.Transition.StateBefore };
                    before == D3D12_RESOURCE_STATE_COMMON
                        || before.0 & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 != 0
                }
        });
        // `Cmd::Barrier::named`: every barrier beside unordered writes
        // names a buffer whole.
        let mut ranges: Vec<(u64, u64, Handle)> = Vec::new();
        let mut nameable = !aliasing;
        // Whether every barrier of the call names a buffer.
        let mut buffers_only = !aliasing;
        for b in barriers {
            // SAFETY: the union's member its type names; a borrowed pointer.
            let named = unsafe {
                if b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                    Some(b.Anonymous.Transition.pResource.as_ref())
                } else if b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV {
                    Some(b.Anonymous.UAV.pResource.as_ref())
                } else {
                    None
                }
            };
            // Whether this one stands beside what a shader may write through
            // an unordered view: anything but a whole transition between two
            // states other than `UNORDERED_ACCESS` and `COMMON` (buffers are
            // written from there without a transition).
            let beside_writes = b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
                || b.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE
                || {
                    // SAFETY: the union's member its type names.
                    let (before, after) = unsafe {
                        (
                            b.Anonymous.Transition.StateBefore,
                            b.Anonymous.Transition.StateAfter,
                        )
                    };
                    [before, after].iter().any(|s| {
                        *s == D3D12_RESOURCE_STATE_COMMON
                            || s.0 & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 != 0
                    })
                };
            match named {
                Some(Some(r)) => {
                    let buffer = resource::of(Some(r))
                        .filter(|r| r.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
                    buffers_only &= buffer.is_some();
                    if let Some(r) = buffer {
                        buffers.push(std::ptr::from_ref(r) as usize);
                    }
                    if beside_writes {
                        // A whole buffer with an address, or the call is
                        // not one of named buffers only.
                        match buffer
                            .filter(|r| r.gpu != 0 && b.Flags == D3D12_RESOURCE_BARRIER_FLAG_NONE)
                        {
                            Some(r) => ranges.push((
                                r.gpu,
                                r.gpu.saturating_add(r.desc.Width.max(1)),
                                // The buffer views and addresses both name
                                // (else it is not taken per buffer).
                                buffer_at(r.gpu).filter(|h| *h == r.buffer).unwrap_or(0),
                            )),
                            None => nameable = false,
                        }
                    }
                }
                // No resource: every unordered access (a transition
                // without one is not valid; taken the same way).
                Some(None) => {
                    every = true;
                    nameable = false;
                    buffers_only = false;
                }
                None => {
                    nameable = false;
                    buffers_only = false;
                }
            }
        }
        if !nameable || ranges.iter().any(|n| n.2 == 0) {
            ranges.clear();
        }
        // Taken by their states where encoders are ordered exactly, and by
        // the look ahead of dispatches past transitions
        // (`exec::dispatches_ahead_level`).
        let transitions = if !aliasing && (order::exact() || exec::dispatches_ahead_level() >= 2) {
            exact_transitions(barriers)
        } else {
            Vec::new()
        };
        self.push(Cmd::Barrier {
            aliasing,
            buffers,
            every,
            named: ranges,
            transitions,
            after_writes,
            buffers_only,
        });
    }
    fn ExecuteBundle(&self, pcommandlist: windows_core::Ref<ID3D12GraphicsCommandList>) {
        stub("ID3D12GraphicsCommandList::ExecuteBundle");
    }
    fn SetDescriptorHeaps(
        &self,
        numdescriptorheaps: u32,
        ppdescriptorheaps: *const Option<ID3D12DescriptorHeap>,
    ) {
        // SAFETY: the caller's array of this many heaps.
        let heaps =
            unsafe { std::slice::from_raw_parts(ppdescriptorheaps, numdescriptorheaps as usize) };
        let bound = heaps
            .iter()
            .flatten()
            .filter_map(|h| h.cast_object_ref::<Heap>().ok())
            .map(|h| (h.desc.Type, h.buffer, h.slots))
            .collect();
        self.push(Cmd::Heaps(bound));
    }
    fn SetComputeRootSignature(&self, prootsignature: windows_core::Ref<ID3D12RootSignature>) {
        let _ = prootsignature;
    }
    fn SetGraphicsRootSignature(&self, prootsignature: windows_core::Ref<ID3D12RootSignature>) {
        // Arguments go where the pipeline's root signature (the same layout, as
        // D3D12 requires) says.
        let _ = prootsignature;
    }
    fn SetComputeRootDescriptorTable(
        &self,
        rootparameterindex: u32,
        basedescriptor: &D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.push(Cmd::Table {
            graphics: false,
            param: rootparameterindex,
            gpu: basedescriptor.ptr,
        });
    }
    fn SetGraphicsRootDescriptorTable(
        &self,
        rootparameterindex: u32,
        basedescriptor: &D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.push(Cmd::Table {
            graphics: true,
            param: rootparameterindex,
            gpu: basedescriptor.ptr,
        });
    }
    fn SetComputeRoot32BitConstant(
        &self,
        rootparameterindex: u32,
        srcdata: u32,
        destoffsetin32bitvalues: u32,
    ) {
        self.push(Cmd::Constants {
            graphics: false,
            param: rootparameterindex,
            offset: destoffsetin32bitvalues,
            values: vec![srcdata],
        });
    }
    fn SetGraphicsRoot32BitConstant(
        &self,
        rootparameterindex: u32,
        srcdata: u32,
        destoffsetin32bitvalues: u32,
    ) {
        self.push(Cmd::Constants {
            graphics: true,
            param: rootparameterindex,
            offset: destoffsetin32bitvalues,
            values: vec![srcdata],
        });
    }
    fn SetComputeRoot32BitConstants(
        &self,
        rootparameterindex: u32,
        num32bitvaluestoset: u32,
        psrcdata: *const core::ffi::c_void,
        destoffsetin32bitvalues: u32,
    ) {
        // SAFETY: the caller's array of this many values.
        let values = unsafe {
            std::slice::from_raw_parts(psrcdata.cast::<u32>(), num32bitvaluestoset as usize)
        }
        .to_vec();
        self.push(Cmd::Constants {
            graphics: false,
            param: rootparameterindex,
            offset: destoffsetin32bitvalues,
            values,
        });
    }
    fn SetGraphicsRoot32BitConstants(
        &self,
        rootparameterindex: u32,
        num32bitvaluestoset: u32,
        psrcdata: *const core::ffi::c_void,
        destoffsetin32bitvalues: u32,
    ) {
        // SAFETY: the caller's array of this many values.
        let values = unsafe { slice(psrcdata.cast::<u32>(), num32bitvaluestoset) }.to_vec();
        self.push(Cmd::Constants {
            graphics: true,
            param: rootparameterindex,
            offset: destoffsetin32bitvalues,
            values,
        });
    }
    fn SetComputeRootConstantBufferView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.push(Cmd::RootView {
            graphics: false,
            param: rootparameterindex,
            va: bufferlocation,
        });
    }
    fn SetGraphicsRootConstantBufferView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.push(Cmd::RootView {
            graphics: true,
            param: rootparameterindex,
            va: bufferlocation,
        });
    }
    fn SetComputeRootShaderResourceView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.push(Cmd::RootView {
            graphics: false,
            param: rootparameterindex,
            va: bufferlocation,
        });
    }
    fn SetGraphicsRootShaderResourceView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.push(Cmd::RootView {
            graphics: true,
            param: rootparameterindex,
            va: bufferlocation,
        });
    }
    fn SetComputeRootUnorderedAccessView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.push(Cmd::RootView {
            graphics: false,
            param: rootparameterindex,
            va: bufferlocation,
        });
    }
    fn SetGraphicsRootUnorderedAccessView(&self, rootparameterindex: u32, bufferlocation: u64) {
        self.push(Cmd::RootView {
            graphics: true,
            param: rootparameterindex,
            va: bufferlocation,
        });
    }
    fn IASetIndexBuffer(&self, pview: *const D3D12_INDEX_BUFFER_VIEW) {
        // SAFETY: by the caller (null unbinds).
        self.push(Cmd::IndexBuffer(unsafe { pview.as_ref() }.copied()));
    }
    fn IASetVertexBuffers(
        &self,
        startslot: u32,
        numviews: u32,
        pviews: *const D3D12_VERTEX_BUFFER_VIEW,
    ) {
        // SAFETY: the caller's array of this many views (null unbinds them).
        let views = if pviews.is_null() {
            vec![D3D12_VERTEX_BUFFER_VIEW::default(); numviews as usize]
        } else {
            // SAFETY: as above.
            unsafe { slice(pviews, numviews) }.to_vec()
        };
        self.push(Cmd::VertexBuffers {
            start: startslot,
            views,
        });
    }
    fn SOSetTargets(
        &self,
        startslot: u32,
        numviews: u32,
        pviews: *const D3D12_STREAM_OUTPUT_BUFFER_VIEW,
    ) {
        stub("ID3D12GraphicsCommandList::SOSetTargets");
    }
    fn OMSetRenderTargets(
        &self,
        numrendertargetdescriptors: u32,
        prendertargetdescriptors: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        rtssinglehandletodescriptorrange: windows_core::BOOL,
        pdepthstencildescriptor: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let n = numrendertargetdescriptors as usize;
        let colors = (0..n)
            .filter_map(|i| {
                let at = if rtssinglehandletodescriptorrange.as_bool() {
                    // SAFETY: by the caller: one handle, the first of a range.
                    unsafe { prendertargetdescriptors.as_ref() }.map(|h| h.ptr + i * ENTRY)
                } else {
                    // SAFETY: by the caller: an array of `n` handles.
                    unsafe { prendertargetdescriptors.add(i).as_ref() }.map(|h| h.ptr)
                };
                at.and_then(views::read_target)
            })
            .collect();
        // SAFETY: by the caller (null for none).
        let depth =
            unsafe { pdepthstencildescriptor.as_ref() }.and_then(|h| views::read_target(h.ptr));
        self.push(Cmd::Targets { colors, depth });
    }
    fn ClearDepthStencilView(
        &self,
        depthstencilview: &D3D12_CPU_DESCRIPTOR_HANDLE,
        clearflags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        numrects: u32,
        prects: *const windows::Win32::Foundation::RECT,
    ) {
        let Some(target) = views::read_target(depthstencilview.ptr) else {
            return;
        };
        if numrects > 0 {
            stub("ClearDepthStencilView of rectangles (the whole view is cleared)");
        }
        let _ = prects;
        self.push(Cmd::ClearDepth {
            target,
            depth: (clearflags.0 & D3D12_CLEAR_FLAG_DEPTH.0 != 0).then_some(depth),
            stencil: (clearflags.0 & D3D12_CLEAR_FLAG_STENCIL.0 != 0).then_some(stencil),
        });
    }
    fn ClearRenderTargetView(
        &self,
        rendertargetview: &D3D12_CPU_DESCRIPTOR_HANDLE,
        colorrgba: *const f32,
        numrects: u32,
        prects: *const windows::Win32::Foundation::RECT,
    ) {
        let Some(target) = views::read_target(rendertargetview.ptr) else {
            return;
        };
        if numrects > 0 {
            stub("ClearRenderTargetView of rectangles (the whole view is cleared)");
        }
        let _ = prects;
        // SAFETY: by the caller: four values.
        let color = unsafe { colorrgba.cast::<[f32; 4]>().as_ref() }
            .copied()
            .unwrap_or_default();
        self.push(Cmd::ClearColor { target, color });
    }
    fn ClearUnorderedAccessViewUint(
        &self,
        viewgpuhandleincurrentheap: &D3D12_GPU_DESCRIPTOR_HANDLE,
        viewcpuhandle: &D3D12_CPU_DESCRIPTOR_HANDLE,
        presource: windows_core::Ref<ID3D12Resource>,
        values: *const u32,
        numrects: u32,
        prects: *const windows::Win32::Foundation::RECT,
    ) {
        let _ = viewgpuhandleincurrentheap;
        // SAFETY: by the caller: four values.
        let v = unsafe { values.cast::<[u32; 4]>().as_ref() }
            .copied()
            .unwrap_or_default();
        self.clear_uav(
            viewcpuhandle,
            presource.as_ref(),
            v,
            false,
            numrects,
            prects,
        );
    }
    fn ClearUnorderedAccessViewFloat(
        &self,
        viewgpuhandleincurrentheap: &D3D12_GPU_DESCRIPTOR_HANDLE,
        viewcpuhandle: &D3D12_CPU_DESCRIPTOR_HANDLE,
        presource: windows_core::Ref<ID3D12Resource>,
        values: *const f32,
        numrects: u32,
        prects: *const windows::Win32::Foundation::RECT,
    ) {
        let _ = viewgpuhandleincurrentheap;
        // SAFETY: by the caller: four values.
        let v = unsafe { values.cast::<[f32; 4]>().as_ref() }
            .copied()
            .unwrap_or_default();
        self.clear_uav(
            viewcpuhandle,
            presource.as_ref(),
            v.map(f32::to_bits),
            true,
            numrects,
            prects,
        );
    }
    fn DiscardResource(
        &self,
        presource: windows_core::Ref<ID3D12Resource>,
        pregion: *const D3D12_DISCARD_REGION,
    ) {
        // A whole texture's: its next render pass need not load it
        // (`draw::discards`), nor its last pass store it
        // (`actions`); regions and buffers are not taken.
        if (draw::discards() || actions::counting())
            && pregion.is_null()
            && let Some(r) = resource::of(presource.as_ref()).filter(|r| r.texture != 0)
        {
            self.push(Cmd::Discard { texture: r.texture });
            return;
        }
        stub("ID3D12GraphicsCommandList::DiscardResource");
    }
    fn BeginQuery(
        &self,
        pqueryheap: windows_core::Ref<ID3D12QueryHeap>,
        r#type: D3D12_QUERY_TYPE,
        index: u32,
    ) {
        stub("ID3D12GraphicsCommandList::BeginQuery");
    }
    fn EndQuery(
        &self,
        pqueryheap: windows_core::Ref<ID3D12QueryHeap>,
        r#type: D3D12_QUERY_TYPE,
        index: u32,
    ) {
        stub("ID3D12GraphicsCommandList::EndQuery");
    }
    fn ResolveQueryData(
        &self,
        pqueryheap: windows_core::Ref<ID3D12QueryHeap>,
        r#type: D3D12_QUERY_TYPE,
        startindex: u32,
        numqueries: u32,
        pdestinationbuffer: windows_core::Ref<ID3D12Resource>,
        aligneddestinationbufferoffset: u64,
    ) {
        stub("ID3D12GraphicsCommandList::ResolveQueryData");
    }
    fn SetPredication(
        &self,
        pbuffer: windows_core::Ref<ID3D12Resource>,
        alignedbufferoffset: u64,
        operation: D3D12_PREDICATION_OP,
    ) {
        stub("ID3D12GraphicsCommandList::SetPredication");
    }
    fn SetMarker(&self, metadata: u32, pdata: *const core::ffi::c_void, size: u32) {
        // tarpon-gpu's marker of the title queue a host list's work is for
        // (`queues`).
        if metadata == queues::MARKER && size == 4 && !pdata.is_null() {
            if queues::on() {
                // SAFETY: by the caller: four bytes.
                let kind = unsafe { pdata.cast::<u32>().read_unaligned() };
                self.push(Cmd::Queue(kind.min(255) as u8));
            }
            return;
        }
        if labels::on() {
            if let Some(name) = pix_name(metadata, pdata, size) {
                self.push(Cmd::Event(labels::Event::Marker(name.into())));
            }
            return;
        }
        stub("ID3D12GraphicsCommandList::SetMarker");
    }
    fn BeginEvent(&self, metadata: u32, pdata: *const core::ffi::c_void, size: u32) {
        // `TARPON_ENCODER_LABELS=1`: kept to name the encoders after it.
        if labels::on() {
            let name = pix_name(metadata, pdata, size).unwrap_or_else(|| "event".into());
            self.push(Cmd::Event(labels::Event::Begin(name.into())));
            return;
        }
        stub("ID3D12GraphicsCommandList::BeginEvent");
    }
    fn EndEvent(&self) {
        if labels::on() {
            self.push(Cmd::Event(labels::Event::End));
            return;
        }
        stub("ID3D12GraphicsCommandList::EndEvent");
    }
    fn ExecuteIndirect(
        &self,
        pcommandsignature: windows_core::Ref<ID3D12CommandSignature>,
        maxcommandcount: u32,
        pargumentbuffer: windows_core::Ref<ID3D12Resource>,
        argumentbufferoffset: u64,
        pcountbuffer: windows_core::Ref<ID3D12Resource>,
        countbufferoffset: u64,
    ) {
        let (Some(signature), Some(args)) = (pcommandsignature.as_ref(), pargumentbuffer.as_ref())
        else {
            return;
        };
        self.push(Cmd::Indirect {
            signature: signature.clone(),
            max: maxcommandcount,
            args: args.clone(),
            offset: argumentbufferoffset,
            count: pcountbuffer.as_ref().cloned(),
            count_offset: countbufferoffset,
        });
    }
}

impl ID3D12GraphicsCommandList1_Impl for List_Impl {
    fn AtomicCopyBufferUINT(
        &self,
        pdstbuffer: windows_core::Ref<ID3D12Resource>,
        dstoffset: u64,
        psrcbuffer: windows_core::Ref<ID3D12Resource>,
        srcoffset: u64,
        dependencies: u32,
        ppdependentresources: *const Option<ID3D12Resource>,
        pdependentsubresourceranges: *const D3D12_SUBRESOURCE_RANGE_UINT64,
    ) {
        stub("ID3D12GraphicsCommandList1::AtomicCopyBufferUINT");
    }
    fn AtomicCopyBufferUINT64(
        &self,
        pdstbuffer: windows_core::Ref<ID3D12Resource>,
        dstoffset: u64,
        psrcbuffer: windows_core::Ref<ID3D12Resource>,
        srcoffset: u64,
        dependencies: u32,
        ppdependentresources: *const Option<ID3D12Resource>,
        pdependentsubresourceranges: *const D3D12_SUBRESOURCE_RANGE_UINT64,
    ) {
        stub("ID3D12GraphicsCommandList1::AtomicCopyBufferUINT64");
    }
    fn OMSetDepthBounds(&self, min: f32, max: f32) {
        stub("ID3D12GraphicsCommandList1::OMSetDepthBounds");
    }
    fn SetSamplePositions(
        &self,
        numsamplesperpixel: u32,
        numpixels: u32,
        psamplepositions: *const D3D12_SAMPLE_POSITION,
    ) {
        stub("ID3D12GraphicsCommandList1::SetSamplePositions");
    }
    fn ResolveSubresourceRegion(
        &self,
        pdstresource: windows_core::Ref<ID3D12Resource>,
        dstsubresource: u32,
        dstx: u32,
        dsty: u32,
        psrcresource: windows_core::Ref<ID3D12Resource>,
        srcsubresource: u32,
        psrcrect: *const windows::Win32::Foundation::RECT,
        format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
        resolvemode: D3D12_RESOLVE_MODE,
    ) {
        actions::resolve();
        stub("ID3D12GraphicsCommandList1::ResolveSubresourceRegion");
    }
    fn SetViewInstanceMask(&self, mask: u32) {
        stub("ID3D12GraphicsCommandList1::SetViewInstanceMask");
    }
}

impl ID3D12GraphicsCommandList2_Impl for List_Impl {
    fn WriteBufferImmediate(
        &self,
        count: u32,
        pparams: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
        pmodes: *const D3D12_WRITEBUFFERIMMEDIATE_MODE,
    ) {
        stub("ID3D12GraphicsCommandList2::WriteBufferImmediate");
    }
}

impl ID3D12GraphicsCommandList3_Impl for List_Impl {
    fn SetProtectedResourceSession(
        &self,
        pprotectedresourcesession: windows_core::Ref<ID3D12ProtectedResourceSession>,
    ) {
        stub("ID3D12GraphicsCommandList3::SetProtectedResourceSession");
    }
}

impl ID3D12GraphicsCommandList4_Impl for List_Impl {
    fn BeginRenderPass(
        &self,
        numrendertargets: u32,
        prendertargets: *const D3D12_RENDER_PASS_RENDER_TARGET_DESC,
        pdepthstencil: *const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC,
        flags: D3D12_RENDER_PASS_FLAGS,
    ) {
        stub("ID3D12GraphicsCommandList4::BeginRenderPass");
    }
    fn EndRenderPass(&self) {
        stub("ID3D12GraphicsCommandList4::EndRenderPass");
    }
    fn InitializeMetaCommand(
        &self,
        pmetacommand: windows_core::Ref<ID3D12MetaCommand>,
        pinitializationparametersdata: *const core::ffi::c_void,
        initializationparametersdatasizeinbytes: usize,
    ) {
        stub("ID3D12GraphicsCommandList4::InitializeMetaCommand");
    }
    fn ExecuteMetaCommand(
        &self,
        pmetacommand: windows_core::Ref<ID3D12MetaCommand>,
        pexecutionparametersdata: *const core::ffi::c_void,
        executionparametersdatasizeinbytes: usize,
    ) {
        stub("ID3D12GraphicsCommandList4::ExecuteMetaCommand");
    }
    fn BuildRaytracingAccelerationStructure(
        &self,
        pdesc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
        numpostbuildinfodescs: u32,
        ppostbuildinfodescs: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    ) {
        stub("ID3D12GraphicsCommandList4::BuildRaytracingAccelerationStructure");
    }
    fn EmitRaytracingAccelerationStructurePostbuildInfo(
        &self,
        pdesc: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
        numsourceaccelerationstructures: u32,
        psourceaccelerationstructuredata: *const u64,
    ) {
        stub("ID3D12GraphicsCommandList4::EmitRaytracingAccelerationStructurePostbuildInfo");
    }
    fn CopyRaytracingAccelerationStructure(
        &self,
        destaccelerationstructuredata: u64,
        sourceaccelerationstructuredata: u64,
        mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
    ) {
        stub("ID3D12GraphicsCommandList4::CopyRaytracingAccelerationStructure");
    }
    fn SetPipelineState1(&self, pstateobject: windows_core::Ref<ID3D12StateObject>) {
        stub("ID3D12GraphicsCommandList4::SetPipelineState1");
    }
    fn DispatchRays(&self, pdesc: *const D3D12_DISPATCH_RAYS_DESC) {
        stub("ID3D12GraphicsCommandList4::DispatchRays");
    }
}

impl ID3D12GraphicsCommandList5_Impl for List_Impl {
    fn RSSetShadingRate(
        &self,
        baseshadingrate: D3D12_SHADING_RATE,
        combiners: *const D3D12_SHADING_RATE_COMBINER,
    ) {
        stub("ID3D12GraphicsCommandList5::RSSetShadingRate");
    }
    fn RSSetShadingRateImage(&self, shadingrateimage: windows_core::Ref<ID3D12Resource>) {
        stub("ID3D12GraphicsCommandList5::RSSetShadingRateImage");
    }
}

impl ID3D12GraphicsCommandList6_Impl for List_Impl {
    fn DispatchMesh(&self, threadgroupcountx: u32, threadgroupcounty: u32, threadgroupcountz: u32) {
        self.push(Cmd::DispatchMesh([
            threadgroupcountx,
            threadgroupcounty,
            threadgroupcountz,
        ]));
    }
}

impl ID3D12Object_Impl for Fence_Impl {
    fn GetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        pdatasize: *mut u32,
        pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::GetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        datasize: u32,
        pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateDataInterface(
        &self,
        guid: *const windows_core::GUID,
        pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateDataInterface");
        Err(E_NOTIMPL.into())
    }
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12DeviceChild_Impl for Fence_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Pageable_Impl for Fence_Impl {}

impl ID3D12Fence_Impl for Fence_Impl {
    fn GetCompletedValue(&self) -> u64 {
        use std::sync::atomic::Ordering::SeqCst;
        // `TARPON_FENCE_EARLY=poll`: without the lock, unless a reach is
        // setting events now (one woken by it then sees the value too).
        let v = if fencetime::early().poll && !self.reaching.load(SeqCst) {
            self.completed.load(SeqCst)
        } else {
            self.value.lock().unwrap_or_else(|e| e.into_inner()).0
        };
        if fencetime::latency() {
            fencetime::touch();
            if self.polled.fetch_max(v, SeqCst) < v {
                fencetime::sample(
                    fencetime::Stage::SetPoll,
                    self.set_ns.load(SeqCst),
                    fencetime::qpc_ns(),
                );
            }
        }
        v
    }
    fn SetEventOnCompletion(
        &self,
        value: u64,
        hevent: windows::Win32::Foundation::HANDLE,
    ) -> windows_core::Result<()> {
        use windows::Win32::System::Threading::{
            CreateEventW, INFINITE, SetEvent, WaitForSingleObject,
        };
        fencetime::touch();
        crate::waitsites::note(hevent.0 as isize);
        let mut v = self.value.lock().unwrap_or_else(|e| e.into_inner());
        if v.0 >= value {
            if !hevent.is_invalid() {
                // SAFETY: the caller's event.
                unsafe { SetEvent(hevent) }?;
            }
        } else if hevent.is_invalid() {
            // No event: wait here until the fence gets there, as D3D12 does.
            // SAFETY: an event of ours, waited for once and closed.
            unsafe {
                let event = CreateEventW(None, false, false, None)?;
                v.1.push((value, event));
                drop(v);
                submit::waiting(self.to_interface(), value, true);
                WaitForSingleObject(event, INFINITE);
                if fencetime::latency() {
                    fencetime::sample(
                        fencetime::Stage::SetWake,
                        self.set_ns.load(std::sync::atomic::Ordering::SeqCst),
                        fencetime::qpc_ns(),
                    );
                }
                let _ = CloseHandle(event);
            }
        } else {
            v.1.push((value, hevent));
            // Under the fence's lock, before a reach can set it.
            fencetime::event_given(hevent.0 as isize);
            drop(v);
            submit::waiting(self.to_interface(), value, false);
        }
        Ok(())
    }
    fn Signal(&self, value: u64) -> windows_core::Result<()> {
        fencetime::touch();
        // As a queue's signal asks for it (the stall report).
        self.asked
            .fetch_max(value, std::sync::atomic::Ordering::Relaxed);
        self.reach(value);
        // Its event on the GPU follows (`lanes`).
        self.signalled_by_cpu();
        self.event_follows(value);
        Ok(())
    }
}

impl ID3D12Object_Impl for Heap_Impl {
    crate::private::private_data!();
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12DeviceChild_Impl for Heap_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Pageable_Impl for Heap_Impl {}

impl ID3D12DescriptorHeap_Impl for Heap_Impl {
    fn GetDesc(&self) -> D3D12_DESCRIPTOR_HEAP_DESC {
        self.desc
    }
    fn GetCPUDescriptorHandleForHeapStart(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.slots.cpu,
        }
    }
    fn GetGPUDescriptorHandleForHeapStart(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu }
    }
}

impl ID3D12Object_Impl for Resource_Impl {
    crate::private::private_data!();
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12DeviceChild_Impl for Resource_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Pageable_Impl for Resource_Impl {}

impl ID3DDestructionNotifier_Impl for Resource_Impl {
    /// A counted buffer (`tarpon-gpu`'s `memtel`) registers one callback
    /// with its data; the first registration stands, and the resource fires
    /// it as it drops ([`Resource::drop`]).
    fn RegisterDestructionCallback(
        &self,
        callbackfn: PFN_DESTRUCTION_CALLBACK,
        pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<u32> {
        let _ = self.destroyed.set((callbackfn, pdata));
        Ok(1)
    }

    /// Nothing unregisters: the count stands to the destruction.
    fn UnregisterDestructionCallback(&self, _callbackid: u32) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12Resource_Impl for Resource_Impl {
    fn Map(
        &self,
        subresource: u32,
        preadrange: *const D3D12_RANGE,
        ppdata: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        if !ppdata.is_null() {
            // SAFETY: by the caller.
            unsafe { ppdata.write(self.cpu.cast()) };
        }
        if self.cpu.is_null() {
            Err(E_INVALIDARG.into())
        } else {
            Ok(())
        }
    }
    fn Unmap(&self, subresource: u32, pwrittenrange: *const D3D12_RANGE) {
        let _ = (subresource, pwrittenrange);
    }
    fn GetDesc(&self) -> D3D12_RESOURCE_DESC {
        self.desc
    }
    fn GetGPUVirtualAddress(&self) -> u64 {
        self.gpu
    }
    fn WriteToSubresource(
        &self,
        dstsubresource: u32,
        pdstbox: *const D3D12_BOX,
        psrcdata: *const core::ffi::c_void,
        srcrowpitch: u32,
        srcdepthpitch: u32,
    ) -> windows_core::Result<()> {
        stub("ID3D12Resource::WriteToSubresource");
        Err(E_NOTIMPL.into())
    }
    fn ReadFromSubresource(
        &self,
        pdstdata: *mut core::ffi::c_void,
        dstrowpitch: u32,
        dstdepthpitch: u32,
        srcsubresource: u32,
        psrcbox: *const D3D12_BOX,
    ) -> windows_core::Result<()> {
        stub("ID3D12Resource::ReadFromSubresource");
        Err(E_NOTIMPL.into())
    }
    fn GetHeapProperties(
        &self,
        pheapproperties: *mut D3D12_HEAP_PROPERTIES,
        pheapflags: *mut D3D12_HEAP_FLAGS,
    ) -> windows_core::Result<()> {
        stub("ID3D12Resource::GetHeapProperties");
        Err(E_NOTIMPL.into())
    }
}

impl ID3D12Object_Impl for RootSignature_Impl {
    fn GetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        pdatasize: *mut u32,
        pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::GetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        datasize: u32,
        pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateDataInterface(
        &self,
        guid: *const windows_core::GUID,
        pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateDataInterface");
        Err(E_NOTIMPL.into())
    }
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12DeviceChild_Impl for RootSignature_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12RootSignature_Impl for RootSignature_Impl {}

impl ID3D12Object_Impl for Pipeline_Impl {
    fn GetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        pdatasize: *mut u32,
        pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::GetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        guid: *const windows_core::GUID,
        datasize: u32,
        pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateDataInterface(
        &self,
        guid: *const windows_core::GUID,
        pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateDataInterface");
        Err(E_NOTIMPL.into())
    }
    fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12DeviceChild_Impl for Pipeline_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Pageable_Impl for Pipeline_Impl {}

impl ID3D12PipelineState_Impl for Pipeline_Impl {
    fn GetCachedBlob(&self) -> windows_core::Result<windows::Win32::Graphics::Direct3D::ID3DBlob> {
        stub("ID3D12PipelineState::GetCachedBlob");
        Err(E_NOTIMPL.into())
    }
}

/// `order::exact`: the transitions of `barriers`, where every one is a
/// whole (not split) transition of a texture whose before or after state is
/// a known one (`order::known_state`); none otherwise, and the call is a
/// barrier of everything.
fn exact_transitions(barriers: &[D3D12_RESOURCE_BARRIER]) -> Vec<order::Transition> {
    let mut out = Vec::with_capacity(barriers.len());
    for b in barriers {
        if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
            || b.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE
        {
            return Vec::new();
        }
        // SAFETY: the union's member its type names; a borrowed pointer.
        let (r, before, after) = unsafe {
            let t = &b.Anonymous.Transition;
            (
                resource::of(t.pResource.as_ref()),
                t.StateBefore,
                t.StateAfter,
            )
        };
        let Some(r) = r.filter(|r| r.texture != 0) else {
            return Vec::new();
        };
        let (before_known, after_known) =
            (order::known_state(before.0), order::known_state(after.0));
        if !before_known && !after_known {
            return Vec::new();
        }
        out.push(order::Transition {
            handle: r.texture,
            before_known,
            after_known,
        });
    }
    out
}

/// The name in a PIX event's data (`labels::decode_event`).
fn pix_name(metadata: u32, pdata: *const core::ffi::c_void, size: u32) -> Option<String> {
    if pdata.is_null() || size == 0 || size > 4096 {
        return None;
    }
    // SAFETY: by the caller of the D3D12 method: `size` bytes at `pdata`.
    let data = unsafe { std::slice::from_raw_parts(pdata.cast::<u8>(), size as usize) };
    labels::decode_event(metadata, data)
}
