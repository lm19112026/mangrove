//! Copies between textures of different formats whose elements have the same
//! size: D3D12 copies the bytes, a plain texel to a compressed block or back
//! (a 16-byte `R32G32B32A32_UINT` texel is one BC3 block of 4x4 texels, an
//! 8-byte `R32G32_UINT` texel one BC1 block). Grand Theft Auto VI compresses
//! textures on the GPU so (`CS_CompressBC3Mip0` into a 64x64 RGBA32 texture,
//! then a copy of each level into a 256x256 BC3 texture). One Metal blit
//! moved only a quarter of each row's blocks and of the rows, and the rest
//! of the BC3 texture kept what it held. Small textures, copies and reads only: nothing
//! that could fault or hang the GPU. Skipped where winemetal is not
//! installed. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test copies`.

#![cfg(windows)]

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

/// A buffer of `len` bytes in a heap of `kind`.
fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    len: u64,
    state: D3D12_RESOURCE_STATES,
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
                    ..Default::default()
                },
                state,
                None,
                &mut r,
            )
            .expect("a buffer");
    }
    r.expect("a buffer")
}

/// A 2-D texture in the default heap, in the copy-destination state.
fn texture(
    device: &ID3D12Device,
    size: u32,
    mips: u16,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> ID3D12Resource {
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
                    Width: u64::from(size),
                    Height: size,
                    DepthOrArraySize: 1,
                    MipLevels: mips,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: flags,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut r,
            )
            .expect("a texture");
    }
    r.expect("a texture")
}

/// The location of subresource `sub` of `r`.
fn sub(r: &ID3D12Resource, sub: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location does not release.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: sub,
        },
    }
}

/// The location of `footprint` in buffer `r`.
fn placed(
    r: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location does not release.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    }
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

/// Records with `record`, runs it and waits.
fn run(device: &ID3D12Device, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    // SAFETY: plain D3D12 calls on objects that outlive them.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a list");
        record(&list);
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
    }
}

/// `src` (plain, `src_size` texels square, `mips` levels) is filled with
/// distinct bytes, each level copied whole into the same level of `dst`
/// (`dst_format`, `4 * src_size` texels square), then `dst` read back: its
/// blocks must hold the source texels' bytes, row by row.
fn plain_into_blocks(src_format: DXGI_FORMAT, dst_format: DXGI_FORMAT, bytes: u32) {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const SIZE: u32 = 8;
    const MIPS: u16 = 2;
    // A level's texels in rows of 256 bytes, one level after the other.
    let level = |m: u32| (SIZE >> m, u64::from(m) * 256 * u64::from(SIZE));
    let value = |m: u32, y: u32, x: u32, k: u32| (m * 89 + y * 31 + x * 7 + k * 3 + 1) as u8;
    let up = buffer(
        &device,
        D3D12_HEAP_TYPE_UPLOAD,
        256 * 2 * u64::from(SIZE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let back = buffer(
        &device,
        D3D12_HEAP_TYPE_READBACK,
        256 * 2 * u64::from(SIZE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: the upload buffer is mapped for the writes, which stay inside it.
    unsafe {
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("mapped");
        for m in 0..u32::from(MIPS) {
            let (n, at) = level(m);
            for y in 0..n {
                for x in 0..n * bytes {
                    let b = p
                        .cast::<u8>()
                        .add(at as usize + y as usize * 256 + x as usize);
                    b.write(value(m, y, x / bytes, x % bytes));
                }
            }
        }
        up.Unmap(0, None);
    }
    let src = texture(
        &device,
        SIZE,
        MIPS,
        src_format,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let dst = texture(
        &device,
        4 * SIZE,
        MIPS,
        dst_format,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let footprint = |format, m: u32, width: u32| {
        let (n, at) = level(m);
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: at,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: format,
                Width: width * n,
                Height: width * n,
                Depth: 1,
                RowPitch: 256,
            },
        }
    };
    run(&device, |list| {
        // SAFETY: recording into an open list; every location and barrier
        // names live resources.
        unsafe {
            for m in 0..u32::from(MIPS) {
                list.CopyTextureRegion(
                    &sub(&src, m),
                    0,
                    0,
                    0,
                    &placed(&up, footprint(src_format, m, 1)),
                    None,
                );
            }
            list.ResourceBarrier(&[transition(
                &src,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            for m in 0..u32::from(MIPS) {
                list.CopyTextureRegion(&sub(&dst, m), 0, 0, 0, &sub(&src, m), None);
            }
            list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            for m in 0..u32::from(MIPS) {
                list.CopyTextureRegion(
                    &placed(&back, footprint(dst_format, m, 4)),
                    0,
                    0,
                    0,
                    &sub(&dst, m),
                    None,
                );
            }
        }
    });
    // SAFETY: the read-back buffer is mapped for the reads, inside it.
    unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("mapped");
        let mut wrong = Vec::new();
        for m in 0..u32::from(MIPS) {
            let (n, at) = level(m);
            for y in 0..n {
                for x in 0..n * bytes {
                    let got = p
                        .cast::<u8>()
                        .add(at as usize + y as usize * 256 + x as usize)
                        .read();
                    let want = value(m, y, x / bytes, x % bytes);
                    if got != want && wrong.len() < 8 {
                        wrong.push((m, y, x, got, want));
                    }
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "(level, block row, byte, got, wanted): {wrong:?}"
        );
    }
}

/// Each level of a 16-byte-texel texture copied into a BC3 texture four
/// times its size: the blocks hold the texels' bytes.
#[test]
fn plain_texels_copied_into_bc3_become_its_blocks() {
    plain_into_blocks(
        DXGI_FORMAT_R32G32B32A32_UINT,
        DXGI_FORMAT_BC3_UNORM_SRGB,
        16,
    );
}

/// The same for 8-byte texels and BC1.
#[test]
fn plain_texels_copied_into_bc1_become_its_blocks() {
    plain_into_blocks(DXGI_FORMAT_R32G32_UINT, DXGI_FORMAT_BC1_UNORM, 8);
}

/// A depth-stencil texture of `format` (8x8) cleared to depth 0.375, its
/// depth plane (subresource 0) copied into an `R32_TYPELESS` texture and
/// read back: every texel holds the depth, as D3D12 copies a depth plane
/// into a 32-bit colour texture (GTA VI copies its 853x480
/// `R32G8X24_TYPELESS` depth so, `R32_TYPELESS`, every frame).
fn depth_plane_into_r32(format: DXGI_FORMAT) {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const SIZE: u32 = 8;
    let back = buffer(
        &device,
        D3D12_HEAP_TYPE_READBACK,
        256 * u64::from(SIZE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let mut depth: Option<ID3D12Resource> = None;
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
                    Width: u64::from(SIZE),
                    Height: SIZE,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                None,
                &mut depth,
            )
            .expect("a depth texture");
    }
    let depth = depth.expect("a depth texture");
    let dst = texture(
        &device,
        SIZE,
        1,
        DXGI_FORMAT_R32_TYPELESS,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let dsv_format = if format == DXGI_FORMAT_R32G8X24_TYPELESS {
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT
    } else {
        DXGI_FORMAT_D32_FLOAT
    };
    // SAFETY: plain D3D12 calls; the heap and descriptions outlive them.
    let dsv = unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("a DSV heap");
        let at = heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateDepthStencilView(
            &depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: dsv_format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
            at,
        );
        (heap, at)
    };
    run(&device, |list| {
        // SAFETY: recording into an open list; every location and barrier
        // names live resources.
        unsafe {
            list.ClearDepthStencilView(
                dsv.1,
                D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                0.375,
                7,
                None,
            );
            list.ResourceBarrier(&[transition(
                &depth,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(&sub(&dst, 0), 0, 0, 0, &sub(&depth, 0), None);
            list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    Width: SIZE,
                    Height: SIZE,
                    Depth: 1,
                    RowPitch: 256,
                },
            };
            list.CopyTextureRegion(&placed(&back, footprint), 0, 0, 0, &sub(&dst, 0), None);
        }
    });
    drop(dsv);
    // SAFETY: the read-back buffer is mapped for the reads, inside it.
    unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("mapped");
        let got: Vec<f32> = (0..SIZE as usize)
            .flat_map(|y| (0..SIZE as usize).map(move |x| (y, x)))
            .map(|(y, x)| p.cast::<u8>().add(y * 256 + x * 4).cast::<f32>().read())
            .collect();
        assert!(
            got.iter().all(|&v| v == 0.375),
            "depth texels: {:?}",
            &got[..8]
        );
    }
}

/// The depth plane of a 32-bit depth with 8-bit stencil.
#[test]
fn a_depth_plane_with_stencil_copied_into_r32_holds_the_depth() {
    depth_plane_into_r32(DXGI_FORMAT_R32G8X24_TYPELESS);
}

/// A 32-bit depth without stencil.
#[test]
fn a_depth_copied_into_r32_holds_the_depth() {
    depth_plane_into_r32(DXGI_FORMAT_R32_TYPELESS);
}

/// The value an `R9G9B9E5_SHAREDEXP` texel's bits stand for: three 9-bit
/// mantissas and a 5-bit exponent (bias 15), no hidden bit.
fn rgb9e5(bits: u32) -> [f32; 3] {
    let scale = 2f32.powi((bits >> 27) as i32 - 15 - 9);
    [0, 9, 18].map(|s| ((bits >> s) & 0x1ff) as f32 * scale)
}

/// GTA VI's tiled lighting reads an `R9G9B9E5_SHAREDEXP` texture the host
/// layer fills every frame from an `R32_UINT` one the title wrote (a shader
/// cannot store that format): the texels copied out into a buffer as
/// `R32_UINT` and in again as `R9G9B9E5_SHAREDEXP`. D3D12 copies the bytes,
/// so every 32-bit pattern comes back, also those that are not the shortest
/// way to write their value (an exponent larger than the largest mantissa
/// needs, zero mantissas under any exponent).
#[test]
fn r32_uint_bits_copied_into_rgb9e5_come_back_as_they_were() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const SIZE: u32 = 16;
    const PITCH: u32 = 256;
    let len = u64::from(PITCH * SIZE);
    // Every exponent with small and large mantissas, then mixed patterns.
    let bits = |y: u32, x: u32| -> u32 {
        let i = y * SIZE + x;
        let e = i % 32;
        match i / 32 {
            0 => (e << 27) | 1 | (2 << 9) | (3 << 18),
            1 => (e << 27) | 0x1ff | (0x100 << 9),
            2 => e << 27,
            3 => (e << 27) | (0x1ff << 18) | (0x0ff << 9) | 0x07f,
            _ => i.wrapping_mul(0x9e37_79b9) ^ (i << 7),
        }
    };
    let up = buffer(
        &device,
        D3D12_HEAP_TYPE_UPLOAD,
        len,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let middle = buffer(
        &device,
        D3D12_HEAP_TYPE_DEFAULT,
        len,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let back = buffer(
        &device,
        D3D12_HEAP_TYPE_READBACK,
        len,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: the upload buffer is mapped for the writes, which stay inside it.
    unsafe {
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("mapped");
        for y in 0..SIZE {
            for x in 0..SIZE {
                let at = (y * PITCH + x * 4) as usize;
                p.cast::<u8>()
                    .add(at)
                    .cast::<u32>()
                    .write_unaligned(bits(y, x));
            }
        }
        up.Unmap(0, None);
    }
    let uint = texture(
        &device,
        SIZE,
        1,
        DXGI_FORMAT_R32_UINT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let shared = texture(
        &device,
        SIZE,
        1,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let footprint = |format| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: format,
            Width: SIZE,
            Height: SIZE,
            Depth: 1,
            RowPitch: PITCH,
        },
    };
    run(&device, |list| {
        // SAFETY: recording into an open list; every location and barrier
        // names live resources.
        unsafe {
            list.CopyTextureRegion(
                &sub(&uint, 0),
                0,
                0,
                0,
                &placed(&up, footprint(DXGI_FORMAT_R32_UINT)),
                None,
            );
            list.ResourceBarrier(&[transition(
                &uint,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            // As the host layer copies it: out as R32_UINT, in as RGB9E5.
            list.CopyTextureRegion(
                &placed(&middle, footprint(DXGI_FORMAT_R32_UINT)),
                0,
                0,
                0,
                &sub(&uint, 0),
                None,
            );
            list.ResourceBarrier(&[transition(
                &middle,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(
                &sub(&shared, 0),
                0,
                0,
                0,
                &placed(&middle, footprint(DXGI_FORMAT_R9G9B9E5_SHAREDEXP)),
                None,
            );
            list.ResourceBarrier(&[transition(
                &shared,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(
                &placed(&back, footprint(DXGI_FORMAT_R9G9B9E5_SHAREDEXP)),
                0,
                0,
                0,
                &sub(&shared, 0),
                None,
            );
        }
    });
    // SAFETY: the read-back buffer is mapped for the reads, inside it.
    unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("mapped");
        let (mut bits_off, mut values_off, mut first) = (0, 0, Vec::new());
        for y in 0..SIZE {
            for x in 0..SIZE {
                let at = (y * PITCH + x * 4) as usize;
                let got = p.cast::<u8>().add(at).cast::<u32>().read_unaligned();
                let want = bits(y, x);
                if got != want {
                    bits_off += 1;
                    values_off += usize::from(rgb9e5(got) != rgb9e5(want));
                    if first.len() < 6 {
                        first.push(format!("({x},{y}) {got:#010x} for {want:#010x}"));
                    }
                }
            }
        }
        assert!(
            bits_off == 0,
            "{bits_off} of {} texels changed their bits ({values_off} their values): {}",
            SIZE * SIZE,
            first.join(", ")
        );
    }
}

/// A 3-D texture in the default heap, in the copy-destination state.
fn texture3d(
    device: &ID3D12Device,
    width: u32,
    height: u32,
    depth: u16,
    mips: u16,
    format: DXGI_FORMAT,
) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 call with descriptions that outlive it.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    Width: u64::from(width),
                    Height: height,
                    DepthOrArraySize: depth,
                    MipLevels: mips,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut r,
            )
            .expect("a 3D texture");
    }
    r.expect("a 3D texture")
}

/// `CopyTextureRegion` texture-to-texture with `pSrcBox = None` on a 3-D
/// texture must copy all depth slices (`depth >> mip`, at least 1), not just
/// `z = 0`.
#[test]
fn copy_texture_region_3d_without_box_copies_every_depth_slice() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const W: u32 = 8;
    const H: u32 = 4;
    const D: u32 = 4;
    const MIPS: u16 = 2;
    const PITCH: u32 = 256;

    let mip_dims = |m: u32| ((W >> m).max(1), (H >> m).max(1), (D >> m).max(1));
    let mip0_bytes = u64::from(PITCH) * u64::from(H) * u64::from(D);
    let mip1_bytes = u64::from(PITCH) * u64::from(H >> 1) * u64::from(D >> 1);
    let total_bytes = mip0_bytes + mip1_bytes;
    let mip_offset = |m: u32| if m == 0 { 0 } else { mip0_bytes };

    let src_val = |m: u32, z: u32, y: u32, x: u32| -> u32 {
        0xA000_0000 | (m << 20) | (z << 12) | (y << 6) | x
    };
    let sentinel = |m: u32, z: u32, y: u32, x: u32| -> u32 {
        0xDEAD_0000 | (m << 12) | (z << 8) | (y << 4) | x
    };

    let up_src = buffer(
        &device,
        D3D12_HEAP_TYPE_UPLOAD,
        total_bytes,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let up_dst_init = buffer(
        &device,
        D3D12_HEAP_TYPE_UPLOAD,
        total_bytes,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let back = buffer(
        &device,
        D3D12_HEAP_TYPE_READBACK,
        total_bytes,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    // SAFETY: mapped upload buffers; writes stay inside `total_bytes`.
    unsafe {
        let mut ps = std::ptr::null_mut();
        let mut pd = std::ptr::null_mut();
        up_src.Map(0, None, Some(&mut ps)).expect("mapped src");
        up_dst_init
            .Map(0, None, Some(&mut pd))
            .expect("mapped dst init");
        for m in 0..u32::from(MIPS) {
            let (mw, mh, md) = mip_dims(m);
            let base = mip_offset(m) as usize;
            let slice_bytes = (PITCH * mh) as usize;
            for z in 0..md {
                for y in 0..mh {
                    for x in 0..mw {
                        let off = base + (z as usize) * slice_bytes + (y * PITCH + x * 4) as usize;
                        ps.cast::<u8>()
                            .add(off)
                            .cast::<u32>()
                            .write_unaligned(src_val(m, z, y, x));
                        pd.cast::<u8>()
                            .add(off)
                            .cast::<u32>()
                            .write_unaligned(sentinel(m, z, y, x));
                    }
                }
            }
        }
        up_src.Unmap(0, None);
        up_dst_init.Unmap(0, None);
    }

    let src = texture3d(&device, W, H, D as u16, MIPS, DXGI_FORMAT_R32_UINT);
    let dst = texture3d(&device, W, H, D as u16, MIPS, DXGI_FORMAT_R32_UINT);
    let fp = |m: u32| {
        let (mw, mh, md) = mip_dims(m);
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: mip_offset(m),
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R32_UINT,
                Width: mw,
                Height: mh,
                Depth: md,
                RowPitch: PITCH,
            },
        }
    };

    run(&device, |list| {
        // SAFETY: open command list and live resources.
        unsafe {
            for m in 0..u32::from(MIPS) {
                list.CopyTextureRegion(&sub(&src, m), 0, 0, 0, &placed(&up_src, fp(m)), None);
                list.CopyTextureRegion(&sub(&dst, m), 0, 0, 0, &placed(&up_dst_init, fp(m)), None);
            }
            list.ResourceBarrier(&[transition(
                &src,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            // Texture -> texture copy without pSrcBox: must copy all depth slices.
            for m in 0..u32::from(MIPS) {
                list.CopyTextureRegion(&sub(&dst, m), 0, 0, 0, &sub(&src, m), None);
            }
            list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            for m in 0..u32::from(MIPS) {
                list.CopyTextureRegion(&placed(&back, fp(m)), 0, 0, 0, &sub(&dst, m), None);
            }
        }
    });

    // SAFETY: mapped readback buffer after GPU fence completion.
    unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("mapped readback");
        for m in 0..u32::from(MIPS) {
            let (mw, mh, md) = mip_dims(m);
            let base = mip_offset(m) as usize;
            let slice_bytes = (PITCH * mh) as usize;
            for z in 0..md {
                for y in 0..mh {
                    for x in 0..mw {
                        let off = base + (z as usize) * slice_bytes + (y * PITCH + x * 4) as usize;
                        let got = p.cast::<u8>().add(off).cast::<u32>().read_unaligned();
                        let want = src_val(m, z, y, x);
                        assert_eq!(
                            got, want,
                            "mip {m} texel ({x},{y},{z}) mismatch (got {got:#010x}, want {want:#010x})"
                        );
                    }
                }
            }
        }
        back.Unmap(0, None);
    }
}

/// Use the system DLL for the same fixture under Apple D3DMetal.
fn system_copy_device() -> ID3D12Device {
    use std::ffi::c_void;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL;
    use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetProcAddress, LoadLibraryW};
    use windows::core::{GUID, HRESULT, s, w};

    type Proc = unsafe extern "system" fn() -> isize;
    type CreateDevice = unsafe extern "system" fn(
        *mut c_void,
        D3D_FEATURE_LEVEL,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT;
    // SAFETY: resolve the exported function with its declared ABI, retain the
    // loaded module, and pass a valid out-pointer for an owned interface.
    unsafe {
        let module = LoadLibraryW(w!("d3d12.dll")).expect("system d3d12.dll");
        assert!(GetProcAddress(module, s!("MangrovePipelineArchiveWrite")).is_none());
        let mut path = [0; 512];
        let len = GetModuleFileNameW(Some(module), &mut path) as usize;
        eprintln!(
            "partial readback backend=system {}",
            String::from_utf16_lossy(&path[..len.min(path.len())])
        );
        let create = GetProcAddress(module, s!("D3D12CreateDevice")).expect("device export");
        let create = std::mem::transmute::<Proc, CreateDevice>(create);
        let mut out = std::ptr::null_mut();
        create(
            std::ptr::null_mut(),
            D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
        .ok()
        .expect("system D3D12 device");
        assert!(!out.is_null());
        ID3D12Device::from_raw(out)
    }
}

#[test]
fn partial_3d_readback_uses_the_destination_slice_stride() {
    let device = if std::env::var_os("MANGROVE_TEST_COPY_SYSTEM_D3D12").is_some() {
        system_copy_device()
    } else {
        let Some(device) = device() else {
            assert!(std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_none());
            eprintln!("no Metal device (winemetal not installed): skipped");
            return;
        };
        eprintln!("partial readback backend=metal");
        device
    };
    const WIDTH: u32 = 4;
    const HEIGHT: u32 = 8;
    const DEPTH: u32 = 4;
    const PITCH: u32 = 256;
    const SIZE: usize = (PITCH * HEIGHT * DEPTH) as usize;
    const SENTINEL: u8 = 0xb7;
    let offset = |z, y, x| ((z * HEIGHT + y) * PITCH + x * 4) as usize;
    let value = |z: u32, y: u32, x: u32| (0xa000_0000 | (z << 16) | (y << 8) | x).to_le_bytes();
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R32_UINT,
            Width: WIDTH,
            Height: HEIGHT,
            Depth: DEPTH,
            RowPitch: PITCH,
        },
    };
    let up = buffer(
        &device,
        D3D12_HEAP_TYPE_UPLOAD,
        2 * SIZE as u64,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let back = buffer(
        &device,
        D3D12_HEAP_TYPE_READBACK,
        SIZE as u64,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let volume = texture3d(
        &device,
        WIDTH,
        HEIGHT,
        DEPTH as u16,
        1,
        DXGI_FORMAT_R32_UINT,
    );
    // SAFETY: the upload buffer holds two full footprints and is still mapped.
    unsafe {
        let mut data = std::ptr::null_mut();
        up.Map(0, None, Some(&mut data)).expect("mapped upload");
        let bytes = std::slice::from_raw_parts_mut(data.cast::<u8>(), 2 * SIZE);
        bytes.fill(SENTINEL);
        for z in 0..DEPTH {
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let at = offset(z, y, x);
                    bytes[at..at + 4].copy_from_slice(&value(z, y, x));
                }
            }
        }
        up.Unmap(0, None);
    }
    let source_box = D3D12_BOX {
        left: 0,
        top: 1,
        front: 1,
        right: WIDTH,
        bottom: 5,
        back: 3,
    };
    run(&device, |list| {
        // SAFETY: all resources and the box outlive recording and execution.
        unsafe {
            list.CopyBufferRegion(&back, 0, &up, SIZE as u64, SIZE as u64);
            list.CopyTextureRegion(&sub(&volume, 0), 0, 0, 0, &placed(&up, footprint), None);
            list.ResourceBarrier(&[transition(
                &volume,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(
                &placed(&back, footprint),
                0,
                2,
                1,
                &sub(&volume, 0),
                Some(&source_box),
            );
        }
    });

    let mut want = vec![SENTINEL; SIZE];
    for z in 0..2 {
        for y in 0..4 {
            for x in 0..WIDTH {
                let at = offset(1 + z, 2 + y, x);
                want[at..at + 4].copy_from_slice(&value(1 + z, 1 + y, x));
            }
        }
    }
    // SAFETY: the GPU fence completed and only the mapped footprint is read.
    let mismatch = unsafe {
        device.GetDeviceRemovedReason().expect("a live copy device");
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).expect("mapped readback");
        let got = std::slice::from_raw_parts(data.cast::<u8>(), SIZE);
        let mismatch = got.iter().zip(want).position(|(&got, want)| got != want);
        back.Unmap(0, None);
        mismatch
    };
    assert_eq!(
        mismatch, None,
        "first incorrect byte in the placed footprint"
    );
}
