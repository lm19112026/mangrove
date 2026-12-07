//! Resources: buffers are shared `MTLBuffer`s, whose GPU address is the
//! resource's GPU virtual address. Textures come next.

use super::*;

/// A committed resource described by `desc`.
pub(crate) fn committed(
    gpu: &'static Gpu,
    desc: &D3D12_RESOURCE_DESC,
    flags: D3D12_HEAP_FLAGS,
    device: ID3D12Device2,
) -> windows_core::Result<Resource> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        let (texture, texture_id, mips, slices) = textures::texture(gpu, desc)?;
        let mut desc = *desc;
        if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && desc.MipLevels == 0 {
            desc.MipLevels = mips as u16;
        }
        residency::add(texture);
        let format = formats::of_resource(&desc).map_or(0, |f| f.metal);
        return Ok(Resource {
            device,
            desc,
            buffer: 0,
            gpu: 0,
            cpu: std::ptr::null_mut(),
            texture,
            texture_id,
            mips,
            slices,
            format,
            wrapped: 0,
            base: 0,
            tiles: None,
            destroyed: std::sync::OnceLock::new(),
        });
    }
    recycle::note_site(desc.Width);
    // D3D12 buffers start zeroed, unless asked not to be.
    let zeroed = (flags & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED).0 == 0;
    let (buffer, va, cpu) = match recycle::take(desc.Width, zeroed) {
        // One released before, zeroed (`recycle`), still resident.
        Some(k) => (k.buffer, k.va, k.cpu),
        None => {
            let (buffer, va, cpu) = gpu
                .wm
                .new_buffer(
                    gpu.device,
                    desc.Width.max(1),
                    mangrove_metal::STORAGE_SHARED | crate::untracked(),
                )
                .ok_or(windows_core::Error::from(E_OUTOFMEMORY))?;
            // Metal's new buffers are zero-filled (`recycle`).
            if recycle::cpu_zero() {
                // SAFETY: fresh memory of at least this size.
                unsafe { std::ptr::write_bytes(cpu, 0, desc.Width as usize) };
            }
            recycle::made(buffer, desc.Width);
            residency::add(buffer);
            (buffer, va, cpu)
        }
    };
    BUFFERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(va, (desc.Width, buffer));
    buffers_changed();
    BUFFER_CPU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(va, cpu as usize);
    Ok(Resource {
        device,
        desc: *desc,
        buffer,
        gpu: va,
        cpu,
        texture: 0,
        texture_id: 0,
        mips: 1,
        slices: 1,
        format: 0,
        wrapped: 0,
        base: 0,
        tiles: None,
        destroyed: std::sync::OnceLock::new(),
    })
}

/// D3D12's smallest placement alignment of a resource (64 KiB; 4 MiB for
/// a multisampled texture), or the one `desc` asks for.
fn d3d12_alignment(desc: &D3D12_RESOURCE_DESC) -> u64 {
    match desc.Alignment {
        0 if desc.SampleDesc.Count > 1 => 4 << 20,
        0 => 64 << 10,
        a => a,
    }
}

/// What a resource of `desc` takes in a heap: its bytes and alignment, as
/// Metal gives them (`heapBufferSizeAndAlignWithLength:options:`,
/// `heapTextureSizeAndAlignWithDescriptor:`) for the buffer or texture we
/// make for it, aligned at least as D3D12 places resources. Without
/// mangrovemsc's query, a buffer's bytes and a texture's subresources laid
/// out as copies lay them out. `None` for a description we make nothing of.
pub(crate) fn allocation(gpu: &Gpu, desc: &D3D12_RESOURCE_DESC) -> Option<(u64, u64)> {
    let align = d3d12_alignment(desc);
    let mut q = mangrove_metal::SizeParams {
        device: gpu.device,
        ..Default::default()
    };
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        q.kind = 0;
        q.length = desc.Width.max(1);
        q.options = mangrove_metal::STORAGE_SHARED | crate::untracked();
    } else {
        let (info, mips, _) = textures::describe(desc).ok()?;
        q.kind = 1;
        q.texture_type = info.bits & 0xff;
        q.pixel_format = info.pixel_format;
        q.width = info.width;
        q.height = info.height;
        q.depth = info.depth;
        q.array_length = info.array_length;
        q.mips = mips;
        q.samples = desc.SampleDesc.Count.max(1);
        q.usage = info.bits >> 24;
        q.options = info.options;
    }
    // SAFETY: our live device.
    let metal = gpu.msc.and_then(|m| unsafe { m.size_and_align(&mut q) });
    let (size, metal_align) = match metal {
        Some(got) => got,
        None if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => (desc.Width.max(1), 1),
        None => {
            let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                1
            } else {
                u32::from(desc.DepthOrArraySize.max(1))
            };
            let mut total = 0u64;
            let mips = textures::auto_volume_mips(desc).unwrap_or(u32::from(desc.MipLevels.max(1)));
            let n = mips * slices;
            let null = std::ptr::null_mut;
            textures::footprints(
                desc,
                0,
                n,
                0,
                null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &raw mut total,
            );
            (total.max(1), 1)
        }
    };
    let align = align.max(metal_align);
    Some((size.next_multiple_of(align), align))
}

/// `GetResourceAllocationInfo` of `descs`, one after another in a heap.
pub(crate) fn allocation_info(
    gpu: &Gpu,
    descs: &[D3D12_RESOURCE_DESC],
) -> D3D12_RESOURCE_ALLOCATION_INFO {
    let mut end = 0u64;
    let mut alignment = 0u64;
    for d in descs {
        let Some((size, align)) = allocation(gpu, d) else {
            return D3D12_RESOURCE_ALLOCATION_INFO {
                SizeInBytes: u64::MAX,
                Alignment: d3d12_alignment(d),
            };
        };
        end = end.next_multiple_of(align) + size;
        alignment = alignment.max(align);
    }
    D3D12_RESOURCE_ALLOCATION_INFO {
        SizeInBytes: end,
        Alignment: alignment,
    }
}

/// Our resource behind `r`.
pub(crate) fn of(r: Option<&ID3D12Resource>) -> Option<&Resource> {
    r?.cast_object_ref::<Resource>().ok().map(|r| &**r)
}

impl Drop for Resource {
    fn drop(&mut self) {
        crate::private::drop_all(std::ptr::from_ref(self) as usize);
        // A counted buffer tells when it goes, whoever let it go last.
        if let Some((Some(callback), data)) = self.destroyed.get() {
            // SAFETY: the callback takes the data it was registered with.
            unsafe { callback(data.cast_mut()) };
        }
        // A resource of `tiles`: what it holds releases it, as it drops.
        if self.tiles.is_some() {
            return;
        }
        if self.wrapped != 0 {
            if let Some(g) = gpu() {
                memheap::unwrap(g, self.wrapped);
            }
            return;
        }
        if self.buffer != 0 {
            BUFFERS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.gpu);
            buffers_changed();
            BUFFER_CPU
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.gpu);
        }
        // A resource's cached views go with it, a pooled buffer's too: the
        // next taker is a new resource (#1004).
        textures::forget_views(self.texture, self.buffer);
        // A committed resource's buffer goes to the pool, where it is kept.
        let kept =
            self.buffer != 0 && recycle::give(self.buffer, self.gpu, self.cpu, self.desc.Width);
        if let Some(g) = gpu() {
            for h in [if kept { 0 } else { self.buffer }, self.texture] {
                residency::release(g, h);
            }
        }
    }
}
