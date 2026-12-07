//! Views made on the GPU from a view table (`MangroveTranslateViewsAhead`,
//! `src/gpu_views.rs`, Mangrove's `MANGROVE_GPU_VIEWS=1`): for every view
//! kind the entry the kernel writes from a row is the one the view writes
//! on the CPU, through a record of kind 0 (a table entry) and of kind 2 (a
//! placed view, through the hash); the per-slot tables beside the entries
//! follow the rows; records without a live row are left and named, dead
//! rows give null, slots left showing a dying entry go null; rows written
//! ahead land before the translations of the same head; a table reads what
//! the kernel wrote, and the next submission reads a record the title
//! rewrote as bytes, with no CPU write to the heap. Small dispatches:
//! nothing that could fault or hang the GPU. Skipped where winemetal is
//! not installed. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test gpu_views`.

#![cfg(windows)]

use std::sync::Mutex;
use std::sync::atomic::Ordering;

use mangrove_d3d12::gpu_views::{
    HEAP_SIDE_ADDRESSES, HEAP_SIDE_MARKS, HEAP_SIDE_STRIDES, HeapRunAll, HeapTransArg,
    MangroveReadHeapEntries, MangroveTranslateHeapsAhead, MangroveTranslateViewsAhead,
    MangroveWriteAhead, PlacedKey, QUEUED_ALL, ROW_DEAD, ROW_LIVE, TRANSLATED_ALL, ViewRow,
    ViewTranslate, placed_hash,
};
use mangrove_d3d12::heaps::{HeapRange, HeapRun};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

/// Writes ahead and translations are applied at whichever submission comes
/// next, on any queue: the tests go one at a time.
static ONE: Mutex<()> = Mutex::new(());

/// Mangrove's record tag (`descriptor::VIEW_TAG`).
const TAG: u32 = u32::from_le_bytes(*b"vVIE");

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

fn resource(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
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
                desc,
                state,
                None,
                &mut r,
            )
            .expect("a resource");
    }
    r.expect("a resource")
}

fn buffer(device: &ID3D12Device, len: u64) -> ID3D12Resource {
    resource(
        device,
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
    )
}

fn texture(
    device: &ID3D12Device,
    dimension: D3D12_RESOURCE_DIMENSION,
    (width, height, depth): (u64, u32, u16),
    mips: u16,
    format: DXGI_FORMAT,
) -> ID3D12Resource {
    resource(
        device,
        &D3D12_RESOURCE_DESC {
            Dimension: dimension,
            Width: width,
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
    )
}

/// The buffer's memory (our buffers are shared memory, mappable).
fn mapped(r: &ID3D12Resource) -> *mut u8 {
    let mut p = std::ptr::null_mut();
    // SAFETY: a buffer of ours, mappable.
    unsafe { r.Map(0, None, Some(&mut p)).expect("mapped") };
    p.cast()
}

fn put<T: Copy>(r: &ID3D12Resource, at: usize, values: &[T]) {
    // SAFETY: a mapped buffer the caller made big enough.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            mapped(r).add(at * size_of::<T>()).cast::<T>(),
            values.len(),
        )
    };
}

fn get<T: Copy>(r: &ID3D12Resource, at: usize, n: usize) -> Vec<T> {
    // SAFETY: a mapped buffer of at least `at + n` values.
    unsafe { std::slice::from_raw_parts(mapped(r).cast::<T>().add(at), n).to_vec() }
}

fn va(r: &ID3D12Resource) -> u64 {
    // SAFETY: a live buffer.
    unsafe { r.GetGPUVirtualAddress() }
}

/// A view heap of `n` slots: shader-visible ones are written in GPU order
/// (as with `MANGROVE_GPU_VIEWS=1`). The heap, its first CPU handle, its
/// first GPU handle (0 for a CPU-only one).
fn view_heap(device: &ID3D12Device, n: u32, visible: bool) -> (ID3D12DescriptorHeap, usize, u64) {
    // SAFETY: the switch is read in the call (the tests go one at a time,
    // `ONE`); plain D3D12 calls.
    unsafe {
        std::env::set_var("MANGROVE_HEAP_PATCHES", "1");
        let heap: ID3D12DescriptorHeap = device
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
            .expect("a heap");
        std::env::remove_var("MANGROVE_HEAP_PATCHES");
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let gpu = if visible {
            heap.GetGPUDescriptorHandleForHeapStart().ptr
        } else {
            0
        };
        (heap, cpu, gpu)
    }
}

fn step(device: &ID3D12Device) -> usize {
    // SAFETY: a plain query.
    unsafe {
        device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize
    }
}

/// The entry at CPU handle `cpu` (`MangroveDescriptorEntry`): what Mangrove
/// makes a row from.
fn entry(cpu: usize) -> [u64; 3] {
    let mut out = [0u64; 3];
    // SAFETY: a slot of one of our heaps; `out` is ours.
    let hr = unsafe { mangrove_d3d12::heaps::MangroveDescriptorEntry(cpu, &mut out) };
    assert!(hr.is_ok(), "an entry: {hr:?}");
    out
}

/// Entries `first..first + n` of a shader-visible heap as the GPU sees them.
fn entries(heap: &ID3D12DescriptorHeap, first: u32, n: u32) -> Vec<[u64; 3]> {
    let mut out = vec![[0u64; 3]; n as usize];
    // SAFETY: our heap, borrowed; `out` holds `n` entries.
    let hr = unsafe { MangroveReadHeapEntries(heap.as_raw(), first, n, out.as_mut_ptr()) };
    assert!(hr.is_ok(), "entries read: {hr:?}");
    out
}

/// Writes `bytes` at `va` at the next submission's head.
fn write_ahead<T: Copy>(at: u64, values: &[T]) {
    let len = std::mem::size_of_val(values) as u32;
    // SAFETY: the values are read in the call.
    let hr = unsafe { MangroveWriteAhead(at, values.as_ptr().cast(), len) };
    assert!(hr.is_ok(), "written ahead: {hr:?}");
}

fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("gpu_views"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    assert!(made.is_ok(), "compiled: {made:?}");
    code.expect("bytecode")
}

/// A queue with a fence to wait with.
struct Queue {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    fence: ID3D12Fence,
    value: std::cell::Cell<u64>,
}

impl Queue {
    fn new(device: &ID3D12Device) -> Queue {
        // SAFETY: plain D3D12 calls.
        unsafe {
            Queue {
                queue: device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .expect("a queue"),
                allocator: device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("an allocator"),
                fence: device
                    .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                    .expect("a fence"),
                value: std::cell::Cell::new(0),
            }
        }
    }

    /// Submits what `record` puts in a fresh list and waits for it.
    fn run(&self, device: &ID3D12Device, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        let value = self.value.get() + 1;
        self.value.set(value);
        // SAFETY: plain D3D12 calls on objects that outlive them.
        unsafe {
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &self.allocator, None)
                .expect("a list");
            record(&list);
            list.Close().expect("closed");
            self.queue
                .ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            self.queue.Signal(&self.fence, value).expect("signalled");
            self.fence
                .SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())
                .expect("waited");
            assert_eq!(self.fence.GetCompletedValue(), value, "the work is done");
        }
    }
}

fn buffer_srv(
    first: u64,
    n: u32,
    stride: u32,
    format: DXGI_FORMAT,
    raw: bool,
) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: n,
                StructureByteStride: stride,
                Flags: if raw {
                    D3D12_BUFFER_SRV_FLAG_RAW
                } else {
                    D3D12_BUFFER_SRV_FLAG_NONE
                },
            },
        },
    }
}

fn buffer_uav(
    first: u64,
    n: u32,
    stride: u32,
    format: DXGI_FORMAT,
    raw: bool,
) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: n,
                StructureByteStride: stride,
                CounterOffsetInBytes: 0,
                Flags: if raw {
                    D3D12_BUFFER_UAV_FLAG_RAW
                } else {
                    D3D12_BUFFER_UAV_FLAG_NONE
                },
            },
        },
    }
}

/// A shader view description of a texture.
fn texture_srv(
    format: DXGI_FORMAT,
    dimension: D3D12_SRV_DIMENSION,
    mapping: u32,
    anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0,
) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: dimension,
        Shader4ComponentMapping: mapping,
        Anonymous: anonymous,
    }
}

/// `D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING`.
const fn mapping(r: u32, g: u32, b: u32, a: u32) -> u32 {
    r | g << 3 | b << 6 | a << 9 | 1 << 12
}

/// A view to make on the CPU: a shader view or an unordered one of a
/// resource (none: a null view).
enum Make {
    Srv(
        Option<ID3D12Resource>,
        Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    ),
    Uav(ID3D12Resource, Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>),
}

/// Every kind of view Mangrove makes rows of: textures (one and two
/// dimensions, arrays, cubes, volumes; mip and slice ranges, a level-of-
/// detail clamp, a swizzle, a format of the texture's family), buffers
/// (raw, structured, typed, from an element on) as shader and unordered
/// views, and a null view.
fn every_kind(device: &ID3D12Device) -> Vec<(&'static str, Make)> {
    let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
    let t2 = texture(
        device,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        (64, 64, 1),
        4,
        rgba,
    );
    let t2s = texture(
        device,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        (32, 32, 1),
        2,
        DXGI_FORMAT_R8G8B8A8_TYPELESS,
    );
    let array = texture(
        device,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        (16, 16, 4),
        2,
        rgba,
    );
    let cube = texture(
        device,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        (16, 16, 6),
        1,
        rgba,
    );
    let volume = texture(
        device,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        (8, 8, 8),
        1,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    );
    let line = texture(
        device,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        (32, 1, 1),
        1,
        DXGI_FORMAT_R32_FLOAT,
    );
    let b = buffer(device, 4096);
    let identity = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    let tex2d = |most: u32, levels: u32, clamp: f32| D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
        Texture2D: D3D12_TEX2D_SRV {
            MostDetailedMip: most,
            MipLevels: levels,
            PlaneSlice: 0,
            ResourceMinLODClamp: clamp,
        },
    };
    vec![
        ("2D, its own view", Make::Srv(Some(t2.clone()), None)),
        (
            "2D, all levels",
            Make::Srv(
                Some(t2.clone()),
                Some(texture_srv(
                    rgba,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    identity,
                    tex2d(0, u32::MAX, 0.0),
                )),
            ),
        ),
        (
            "2D, levels 1-2",
            Make::Srv(
                Some(t2.clone()),
                Some(texture_srv(
                    rgba,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    identity,
                    tex2d(1, 2, 0.0),
                )),
            ),
        ),
        (
            "2D, clamped at 1.5",
            Make::Srv(
                Some(t2.clone()),
                Some(texture_srv(
                    rgba,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    identity,
                    tex2d(0, 4, 1.5),
                )),
            ),
        ),
        (
            "2D, swizzled",
            Make::Srv(
                Some(t2.clone()),
                Some(texture_srv(
                    rgba,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    mapping(2, 1, 0, 5),
                    tex2d(0, 4, 0.0),
                )),
            ),
        ),
        (
            "2D typeless as sRGB",
            Make::Srv(
                Some(t2s.clone()),
                Some(texture_srv(
                    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    identity,
                    tex2d(0, 2, 0.0),
                )),
            ),
        ),
        (
            "2D array, slices 1-2",
            Make::Srv(
                Some(array.clone()),
                Some(texture_srv(
                    rgba,
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    identity,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                            MostDetailedMip: 1,
                            MipLevels: 1,
                            FirstArraySlice: 1,
                            ArraySize: 2,
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                )),
            ),
        ),
        (
            "cube",
            Make::Srv(
                Some(cube.clone()),
                Some(texture_srv(
                    rgba,
                    D3D12_SRV_DIMENSION_TEXTURECUBE,
                    identity,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        TextureCube: D3D12_TEXCUBE_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                )),
            ),
        ),
        (
            "volume",
            Make::Srv(
                Some(volume.clone()),
                Some(texture_srv(
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    D3D12_SRV_DIMENSION_TEXTURE3D,
                    identity,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture3D: D3D12_TEX3D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                )),
            ),
        ),
        (
            "1D",
            Make::Srv(
                Some(line.clone()),
                Some(texture_srv(
                    DXGI_FORMAT_R32_FLOAT,
                    D3D12_SRV_DIMENSION_TEXTURE1D,
                    identity,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture1D: D3D12_TEX1D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                )),
            ),
        ),
        (
            "buffer, raw",
            Make::Srv(
                Some(b.clone()),
                Some(buffer_srv(4, 64, 0, DXGI_FORMAT_R32_TYPELESS, true)),
            ),
        ),
        (
            "buffer, structured",
            Make::Srv(
                Some(b.clone()),
                Some(buffer_srv(2, 16, 16, DXGI_FORMAT_UNKNOWN, false)),
            ),
        ),
        (
            "buffer, typed R32_UINT",
            Make::Srv(
                Some(b.clone()),
                Some(buffer_srv(3, 100, 0, DXGI_FORMAT_R32_UINT, false)),
            ),
        ),
        (
            "buffer, typed RGBA32F",
            Make::Srv(
                Some(b.clone()),
                Some(buffer_srv(1, 20, 0, DXGI_FORMAT_R32G32B32A32_FLOAT, false)),
            ),
        ),
        ("buffer, whole", Make::Srv(Some(b.clone()), None)),
        (
            "unordered buffer, raw",
            Make::Uav(
                b.clone(),
                Some(buffer_uav(8, 32, 0, DXGI_FORMAT_R32_TYPELESS, true)),
            ),
        ),
        (
            "unordered buffer, structured",
            Make::Uav(
                b.clone(),
                Some(buffer_uav(1, 8, 32, DXGI_FORMAT_UNKNOWN, false)),
            ),
        ),
        (
            "unordered buffer, typed R32_UINT",
            Make::Uav(
                b.clone(),
                Some(buffer_uav(5, 50, 0, DXGI_FORMAT_R32_UINT, false)),
            ),
        ),
        (
            "null buffer view",
            Make::Srv(
                None,
                Some(buffer_srv(0, 1, 0, DXGI_FORMAT_R32_TYPELESS, true)),
            ),
        ),
    ]
}

fn make(device: &ID3D12Device, what: &Make, at: usize) {
    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at };
    // SAFETY: a slot of our heap; the resources are live.
    unsafe {
        match what {
            Make::Srv(r, desc) => device.CreateShaderResourceView(
                r.as_ref(),
                desc.as_ref().map(std::ptr::from_ref),
                at,
            ),
            Make::Uav(r, desc) => {
                device.CreateUnorderedAccessView(r, None, desc.as_ref().map(std::ptr::from_ref), at)
            }
        }
    }
}

/// A kind-0 record: row `index` at `generation`.
fn table_record(index: u32, generation: u32) -> [u32; 8] {
    [TAG, index, generation, 0, 0, 0, 0, 0]
}

/// A kind-2 record: a placed view's 62 bits (shape << 40 | address).
fn placed_record(payload: u64) -> [u32; 8] {
    [
        TAG,
        payload as u32,
        2 << 30 | (payload >> 32) as u32,
        0,
        0,
        0,
        0,
        0,
    ]
}

/// A kind-1 record: a constant buffer view named whole.
fn constant_record(address: u64, size: u32) -> [u32; 8] {
    let payload = u64::from(size) << 47 | address;
    [
        TAG,
        payload as u32,
        1 << 30 | (payload >> 32) as u32,
        0,
        0,
        0,
        0,
        0,
    ]
}

/// The hash of placed views (as Mangrove fills it): `(payload, row)`s.
fn placed_table(keys: &[(u64, u32)], capacity: usize) -> Vec<PlacedKey> {
    let mut table = vec![PlacedKey::default(); capacity];
    for &(payload, row) in keys {
        let mut h = placed_hash(payload, capacity as u32 - 1) as usize;
        while table[h].payload != 0 {
            h = (h + 1) % capacity;
        }
        table[h] = PlacedKey {
            payload,
            row,
            unused: 0,
        };
    }
    table
}

/// A row of `entry`, live at `generation`, with side words derived from `k`.
fn row(entry: [u64; 3], generation: u32, k: u32) -> ViewRow {
    ViewRow {
        entry,
        generation,
        flags: ROW_LIVE,
        stride: 100 + k,
        mark: [k, 2 * k + 1],
        version: 1,
        address: [k, k + 1, k + 2, k + 3],
    }
}

/// The view table's buffers: rows, the hash, the per-slot tables, misses.
struct Tables {
    rows: ID3D12Resource,
    placed: ID3D12Resource,
    strides: ID3D12Resource,
    marks: ID3D12Resource,
    addresses: ID3D12Resource,
    misses: ID3D12Resource,
}

impl Tables {
    fn new(device: &ID3D12Device, rows: u64, placed: u64, slots: u64) -> Tables {
        Tables {
            rows: buffer(device, rows * 64),
            placed: buffer(device, placed * 16),
            strides: buffer(device, slots * 4),
            marks: buffer(device, slots * 8),
            addresses: buffer(device, slots * 16),
            misses: buffer(device, 4 * 64),
        }
    }

    fn desc(
        &self,
        records: &ID3D12Resource,
        count: u32,
        rows: (u32, u32),
        placed: u32,
    ) -> ViewTranslate {
        ViewTranslate {
            count,
            record_stride: 32,
            records: va(records),
            tag: TAG,
            row_count: rows.0,
            rows: va(&self.rows),
            row_total: rows.1,
            placed_mask: placed - 1,
            placed: va(&self.placed),
            strides: va(&self.strides),
            marks: va(&self.marks),
            addresses: va(&self.addresses),
            side_slots: count,
            address_slots: count,
            misses: va(&self.misses),
            miss_capacity: 63,
            foreign: 1,
        }
    }
}

fn translate(
    heap: &ID3D12DescriptorHeap,
    desc: &ViewTranslate,
    runs: &[HeapRun],
    dying: &[[u64; 3]],
) {
    // SAFETY: our heap, borrowed; the arrays are read in the call.
    let hr = unsafe {
        MangroveTranslateViewsAhead(
            heap.as_raw(),
            desc,
            runs.as_ptr(),
            runs.len() as u32,
            dying.as_ptr(),
            dying.len() as u32,
        )
    };
    assert!(hr.is_ok(), "queued: {hr:?}");
}

/// Every view kind, written by the kernel from its row through a record of
/// kind 0 and through one of kind 2, is the entry the view writes on the
/// CPU; the per-slot tables beside get the rows' words.
#[test]
fn views_written_on_the_gpu_are_those_made_on_the_cpu() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let kinds = every_kind(&device);
    let n = kinds.len() as u32;
    let step = step(&device);
    // Made on the CPU, as Mangrove makes a row: in a CPU-only heap.
    let (_staging, staging, _) = view_heap(&device, n, false);
    let made: Vec<[u64; 3]> = kinds
        .iter()
        .enumerate()
        .map(|(k, (_, what))| {
            make(&device, what, staging + k * step);
            entry(staging + k * step)
        })
        .collect();
    assert!(
        made.iter().filter(|e| **e != [0; 3]).count() as u32 == n - 1,
        "every view but the null one writes an entry: {made:x?}"
    );
    // Rows 0..n for kind 0 (generations 1-5), rows 64.. for kind 2.
    const PLACED_AT: u32 = 64;
    let tables = Tables::new(&device, 128, 64, 2 * u64::from(n));
    let mut rows = vec![ViewRow::default(); 128];
    let mut keys = Vec::new();
    let records = buffer(&device, 32 * 2 * u64::from(n));
    for k in 0..n {
        let generation = 1 + k % 5;
        rows[k as usize] = row(made[k as usize], generation, k);
        rows[(PLACED_AT + k) as usize] = row(made[k as usize], 0, 1000 + k);
        let payload = u64::from(k + 1) << 40 | (0x0040_0000 + u64::from(k) * 0x1_0000);
        keys.push((payload, PLACED_AT + k));
        put(&records, k as usize, &[table_record(k, generation)]);
        put(&records, (n + k) as usize, &[placed_record(payload)]);
    }
    write_ahead(va(&tables.rows), &rows);
    write_ahead(va(&tables.placed), &placed_table(&keys, 64));
    put(&tables.misses, 0, &[0u32; 64]);
    let (heap, _, _) = view_heap(&device, 2 * n + 8, true);
    translate(
        &heap,
        &tables.desc(&records, 2 * n, (PLACED_AT, 128), 64),
        &[],
        &[],
    );
    let queue = Queue::new(&device);
    queue.run(&device, |_| {});
    let got = entries(&heap, 0, 2 * n);
    for (k, (name, _)) in kinds.iter().enumerate() {
        assert_eq!(got[k], made[k], "{name}: through a table entry's record");
        assert_eq!(
            got[n as usize + k],
            made[k],
            "{name}: through a placed view's record"
        );
    }
    let strides: Vec<u32> = get(&tables.strides, 0, 2 * n as usize);
    let marks: Vec<[u32; 2]> = get(&tables.marks, 0, 2 * n as usize);
    let addresses: Vec<[u32; 4]> = get(&tables.addresses, 0, 2 * n as usize);
    for k in 0..n {
        let (a, p) = (k as usize, (n + k) as usize);
        assert_eq!(strides[a], 100 + k, "stride of slot {a}");
        assert_eq!(strides[p], 1100 + k, "stride of slot {p}");
        assert_eq!(marks[a], [k, 2 * k + 1], "marks of slot {a}");
        assert_eq!(
            addresses[p],
            [1000 + k, 1001 + k, 1002 + k, 1003 + k],
            "addresses of slot {p}"
        );
    }
    assert_eq!(get::<u32>(&tables.misses, 0, 1), [0], "no misses");
}

/// Records without a live row are left as they are and named as misses; a
/// dead row's records give null (and null side words); constants are not
/// the kernel's; zeros and other bytes are left with `foreign`, made null
/// without; a slot left showing a dying entry goes null, unless its record
/// is a constant.
#[test]
fn records_without_a_live_row_are_left_and_dead_ones_read_null() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let step = step(&device);
    let (b, c) = (buffer(&device, 4096), buffer(&device, 4096));
    let (_staging, staging, _) = view_heap(&device, 4, false);
    make(
        &device,
        &Make::Srv(
            Some(b.clone()),
            Some(buffer_srv(0, 16, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        staging,
    );
    make(
        &device,
        &Make::Srv(
            Some(c.clone()),
            Some(buffer_srv(4, 16, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        staging + step,
    );
    make(
        &device,
        &Make::Uav(
            c.clone(),
            Some(buffer_uav(0, 64, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        staging + 2 * step,
    );
    let (live, marker, dying) = (
        entry(staging),
        entry(staging + step),
        entry(staging + 2 * step),
    );
    let tables = Tables::new(&device, 16, 16, 16);
    let mut rows = vec![ViewRow::default(); 16];
    rows[0] = row(live, 3, 0);
    rows[1] = row(live, 3, 1);
    rows[2] = ViewRow {
        generation: 4,
        flags: ROW_DEAD,
        ..row(live, 4, 2)
    };
    // Row 4: never made (flags 0).
    rows[4] = ViewRow {
        flags: 0,
        ..row(live, 7, 4)
    };
    rows[8] = ViewRow {
        flags: ROW_DEAD,
        ..row(live, 0, 8)
    };
    let (gone, dead) = (0x7_0000_1000u64, 0x9_0000_2000u64);
    write_ahead(va(&tables.rows), &rows);
    write_ahead(va(&tables.placed), &placed_table(&[(dead, 8)], 16));
    let records = buffer(&device, 32 * 16);
    let foreign = *b"ABCDEFGHIJKL";
    let other: [u32; 3] = std::array::from_fn(|k| {
        u32::from_le_bytes(foreign[4 * k..4 * k + 4].try_into().expect("four bytes"))
    });
    let slots: [[u32; 8]; 12] = [
        table_record(0, 3),                            // 0: live
        table_record(1, 2),                            // 1: an older generation: left, a miss
        table_record(2, 4),                            // 2: dead: null
        table_record(9, 1),                            // 3: past the rows: left, a miss
        table_record(4, 7),                            // 4: never made: left, a miss
        placed_record(gone),                           // 5: not in the hash: left, a miss
        placed_record(dead),                           // 6: a dead placed row: null
        constant_record(0x1000, 256),                  // 7: a constant: left
        [0; 8],                                        // 8: zeros: left (foreign)
        [other[0], other[1], other[2], 0, 0, 0, 0, 0], // 9: other bytes: left
        table_record(1, 1),                            // 10: left, showing a dying entry: null
        constant_record(0x2000, 256), // 11: a constant showing a dying entry: null, a miss
    ];
    put(&records, 0, &slots);
    put(&tables.misses, 0, &[0u32; 64]);
    let (heap, cpu, _) = view_heap(&device, 16, true);
    let queue = Queue::new(&device);
    // What the slots show before: the marker, the dying entry at 10-11.
    for i in 0..12 {
        let what = if i >= 10 {
            Make::Uav(
                c.clone(),
                Some(buffer_uav(0, 64, 0, DXGI_FORMAT_R32_TYPELESS, true)),
            )
        } else {
            Make::Srv(
                Some(c.clone()),
                Some(buffer_srv(4, 16, 0, DXGI_FORMAT_R32_TYPELESS, true)),
            )
        };
        make(&device, &what, cpu + i * step);
    }
    queue.run(&device, |_| {});
    assert_eq!(entries(&heap, 0, 1), [marker], "the CPU's entries landed");
    translate(
        &heap,
        &tables.desc(&records, 12, (8, 16), 16),
        &[],
        &[dying],
    );
    queue.run(&device, |_| {});
    let got = entries(&heap, 0, 12);
    let want = [
        live, marker, [0; 3], marker, marker, marker, [0; 3], marker, marker, marker, [0; 3],
        [0; 3],
    ];
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(*g, w, "slot {i}");
    }
    let mut misses: Vec<u32> = get(&tables.misses, 0, 8);
    let count = misses.remove(0) as usize;
    let mut named: Vec<u32> = misses[..count.min(7)].to_vec();
    named.sort_unstable();
    assert_eq!(named, [1, 3, 4, 5, 7, 10, 11], "the misses");
    assert_eq!(
        get::<u32>(&tables.strides, 2, 1),
        [0],
        "a dead row's stride"
    );
    assert_eq!(
        get::<[u32; 2]>(&tables.marks, 2, 1),
        [[u32::MAX, 0]],
        "a dead row's marks"
    );
    assert_eq!(
        get::<u32>(&tables.strides, 0, 1),
        [100],
        "a live row's stride"
    );
    // Without `foreign`: zeros and other bytes read null; only slots 8-9.
    let mut desc = tables.desc(&records, 12, (8, 16), 16);
    desc.foreign = 0;
    translate(&heap, &desc, &[HeapRun { first: 8, count: 2 }], &[]);
    queue.run(&device, |_| {});
    assert_eq!(
        entries(&heap, 7, 4),
        [marker, [0; 3], [0; 3], [0; 3]],
        "zeros and other bytes made null"
    );
}

/// A table reads the views the kernel wrote (a texture's and a buffer's);
/// the title rewrites a record as bytes and the next submission reads the
/// view it names now, the CPU writing nothing into the heap; a row written
/// ahead of a translation is what that translation reads.
#[test]
fn a_table_reads_the_views_the_kernel_wrote() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const READ: &str = r#"
Texture2D<float4> t : register(t0);
ByteAddressBuffer b : register(t1);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {
    dst.Store4(0, uint4(t.Load(int3(1, 2, 0)) * 255.0 + 0.5));
    dst.Store4(16, b.Load4(0));
}
"#;
    let step = step(&device);
    let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
    let tex = texture(
        &device,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        (4, 4, 1),
        1,
        rgba,
    );
    let (upload, one, two, dst) = (
        buffer(&device, 4096),
        buffer(&device, 256),
        buffer(&device, 256),
        buffer(&device, 256),
    );
    // Texel (x, y) = (x, y, 7, 9) in a 256-byte row pitch.
    let mut texels = vec![0u32; 1024];
    for y in 0..4u32 {
        for x in 0..4u32 {
            texels[(y * 64 + x) as usize] = x | y << 8 | 7 << 16 | 9 << 24;
        }
    }
    put(&upload, 0, &texels);
    put(&one, 0, &[11u32, 12, 13, 14]);
    put(&two, 0, &[21u32, 22, 23, 24]);
    let (_staging, staging, _) = view_heap(&device, 4, false);
    make(&device, &Make::Srv(Some(tex.clone()), None), staging);
    make(
        &device,
        &Make::Srv(
            Some(one.clone()),
            Some(buffer_srv(0, 4, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        staging + step,
    );
    make(
        &device,
        &Make::Srv(
            Some(two.clone()),
            Some(buffer_srv(0, 4, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        staging + 2 * step,
    );
    let tables = Tables::new(&device, 8, 16, 8);
    let rows = [
        row(entry(staging), 1, 0),
        row(entry(staging + step), 1, 1),
        row(entry(staging + 2 * step), 1, 2),
        ViewRow::default(),
    ];
    write_ahead(va(&tables.rows), &rows);
    // Slot 0 a placed view of the texture (kind 2), slot 1 row 1.
    let payload = 3u64 << 40 | 0x0080_0000;
    write_ahead(va(&tables.placed), &placed_table(&[(payload, 0)], 16));
    let records = buffer(&device, 32 * 4);
    put(&records, 0, &[placed_record(payload), table_record(1, 1)]);
    let (heap, cpu, gpu) = view_heap(&device, 4, true);
    // Slot 2: the UAV, the CPU's.
    make(
        &device,
        &Make::Uav(
            dst.clone(),
            Some(buffer_uav(0, 64, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        cpu + 2 * step,
    );
    let desc = tables.desc(&records, 2, (3, 8), 16);
    translate(&heap, &desc, &[], &[]);
    let ranges = [
        (D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2),
        (D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
    ]
    .map(|(kind, n)| D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: n,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    });
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: 2,
                pDescriptorRanges: ranges.as_ptr(),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let root_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let code = compile(READ);
    // SAFETY: plain D3D12 calls; the descriptions and blobs outlive them.
    let (root, pso) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &root_desc,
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
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline");
        (root, pso)
    };
    let queue = Queue::new(&device);
    let dispatch = |list: &ID3D12GraphicsCommandList| {
        // SAFETY: an open list; the heap holds the views.
        unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
            list.Dispatch(1, 1, 1);
        }
    };
    // SAFETY: an open list; the copy's locations name live resources.
    queue.run(&device, |list| unsafe {
        list.CopyTextureRegion(
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            },
            0,
            0,
            0,
            &D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: rgba,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            },
            None,
        );
        dispatch(list);
    });
    assert_eq!(
        get::<u32>(&dst, 0, 8),
        [1, 2, 7, 9, 11, 12, 13, 14],
        "the texture's texel and the first buffer, through slots the kernel wrote"
    );
    // The title copies another record into slot 1 as bytes; the sync
    // queues the translation again; the CPU writes nothing into the heap.
    put(&records, 1, &[table_record(2, 1)]);
    translate(&heap, &desc, &[HeapRun { first: 1, count: 1 }], &[]);
    queue.run(&device, dispatch);
    assert_eq!(
        get::<u32>(&dst, 4, 4),
        [21, 22, 23, 24],
        "the second buffer, named by the new record"
    );
    // Row 2 rewritten ahead (to the first buffer's view), then translated:
    // the translation of the same head reads the new row.
    write_ahead(
        va(&tables.rows) + 2 * 64,
        &[row(entry(staging + step), 1, 2)],
    );
    translate(&heap, &desc, &[HeapRun { first: 1, count: 1 }], &[]);
    queue.run(&device, dispatch);
    assert_eq!(
        get::<u32>(&dst, 4, 4),
        [11, 12, 13, 14],
        "the row written ahead"
    );
    // SAFETY: no list of ours reads the heap any more.
    let _ = cpu;
}

/// Translations and writes whose arguments do not hold are refused.
#[test]
fn translations_and_writes_that_do_not_hold_are_refused() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let tables = Tables::new(&device, 8, 16, 8);
    let records = buffer(&device, 32 * 8);
    let (heap, _, _) = view_heap(&device, 8, true);
    let refused = |desc: &ViewTranslate, runs: &[HeapRun]| {
        // SAFETY: our heap, borrowed; the arrays are read in the call.
        unsafe {
            MangroveTranslateViewsAhead(
                heap.as_raw(),
                desc,
                runs.as_ptr(),
                runs.len() as u32,
                std::ptr::null(),
                0,
            )
        }
        .is_err()
    };
    let good = tables.desc(&records, 8, (4, 8), 16);
    assert!(!refused(&good, &[]), "a translation that holds");
    let mut past = good;
    past.count = 9;
    assert!(refused(&past, &[]), "past the heap");
    assert!(
        refused(&good, &[HeapRun { first: 6, count: 4 }]),
        "a run past the slots"
    );
    let mut rows = good;
    rows.row_total = 1 << 20;
    assert!(refused(&rows, &[]), "rows past their buffer");
    let mut hash = good;
    hash.placed_mask = 10;
    assert!(refused(&hash, &[]), "a hash whose size is no power of two");
    let words = [0u32; 8];
    // SAFETY: the words are read in the call.
    unsafe {
        assert!(
            MangroveWriteAhead(va(&tables.rows) + 4, words.as_ptr().cast(), 16).is_err(),
            "unaligned"
        );
        assert!(
            MangroveWriteAhead(va(&tables.rows), words.as_ptr().cast(), 20).is_err(),
            "a length not of 16s"
        );
        assert!(
            MangroveWriteAhead(0x10, words.as_ptr().cast(), 16).is_err(),
            "not our memory"
        );
    }
    // A heap not written in GPU order takes no translation ahead.
    // SAFETY: plain D3D12 calls.
    let plain: ID3D12DescriptorHeap = unsafe {
        device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 8,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("a heap")
    };
    // SAFETY: our heap, borrowed.
    let hr = unsafe {
        MangroveTranslateViewsAhead(
            plain.as_raw(),
            &good,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
        )
    };
    assert!(hr.is_err(), "a heap written in place");
    // The good translation queued above runs harmlessly.
    Queue::new(&device).run(&device, |_| {});
}

/// In one head the slots the CPU wrote since the last submission go first
/// and the translation after: a slot whose record has a live row shows the
/// row's entry (the CPU wrote it before handing it over, or made the heap
/// null), one whose record the kernel leaves shows the CPU's.
#[test]
fn in_one_head_the_cpus_entries_go_first_and_the_translation_after() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let step = step(&device);
    let (b, c) = (buffer(&device, 4096), buffer(&device, 4096));
    let (_staging, staging, _) = view_heap(&device, 2, false);
    make(
        &device,
        &Make::Srv(
            Some(b.clone()),
            Some(buffer_srv(0, 16, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        staging,
    );
    let live = entry(staging);
    let tables = Tables::new(&device, 8, 16, 8);
    write_ahead(va(&tables.rows), &[row(live, 1, 0), ViewRow::default()]);
    let records = buffer(&device, 32 * 4);
    put(
        &records,
        0,
        &[table_record(0, 1), constant_record(0x1000, 256)],
    );
    let (heap, cpu, _) = view_heap(&device, 4, true);
    let cpus = Make::Srv(
        Some(c.clone()),
        Some(buffer_srv(4, 16, 0, DXGI_FORMAT_R32_TYPELESS, true)),
    );
    make(&device, &cpus, cpu);
    make(&device, &cpus, cpu + step);
    let mine = entry(cpu);
    translate(&heap, &tables.desc(&records, 2, (4, 8), 16), &[], &[]);
    Queue::new(&device).run(&device, |_| {});
    assert_eq!(
        entries(&heap, 0, 2),
        [live, mine],
        "the row's entry, then the CPU's"
    );
}

/// Queues one multi-heap translation (`MangroveTranslateHeapsAhead`).
#[allow(clippy::too_many_arguments)]
fn translate_all(
    heaps: &[HeapTransArg],
    runs: &[HeapRunAll],
    rows: u64,
    row_count: u32,
    row_total: u32,
    placed: u64,
    placed_mask: u32,
    dying: &[[u64; 3]],
    foreign: u32,
    ranges: u64,
    range_count: u32,
) {
    // SAFETY: our heaps, borrowed; the arrays are read in the call.
    let hr = unsafe {
        MangroveTranslateHeapsAhead(
            heaps.as_ptr(),
            heaps.len() as u32,
            runs.as_ptr(),
            runs.len() as u32,
            rows,
            row_count,
            row_total,
            placed,
            placed_mask,
            dying.as_ptr(),
            dying.len() as u32,
            foreign,
            ranges,
            range_count,
        )
    };
    assert!(hr.is_ok(), "queued: {hr:?}");
}

/// Every heap of one multi-heap translation gets the entries, the per-slot
/// tables and the miss lists the single-heap translations gave each of them:
/// one dispatch at the head, every heap's runs in it, the one shared view
/// table for all. The heaps keep their own records, side tables and miss
/// lists, as Mangrove's does.
#[test]
fn every_heap_in_one_dispatch_translates_as_the_single_heap_one() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let step = step(&device);
    const NA: u32 = 7;
    const NB: u32 = 4;
    // Rows 0..8 for kind-0 records, rows 8.. for kind-2 ones.
    const PLACED_AT: u32 = 8;
    const ROWS: u32 = 16;
    // Each heap's tables: its own side tables and miss list; the rows and
    // the hash are filled the same in both (the one view table).
    let ta = Tables::new(&device, u64::from(ROWS), 16, u64::from(NA));
    let tb = Tables::new(&device, u64::from(ROWS), 16, u64::from(NB));
    let records_a = buffer(&device, 32 * u64::from(NA));
    let records_b = buffer(&device, 32 * u64::from(NB));
    let mut rows = vec![ViewRow::default(); ROWS as usize];
    for k in 0..8u32 {
        rows[k as usize] = row([10 + u64::from(k), 20 + u64::from(k), 30], 1, k);
    }
    rows[2] = ViewRow {
        flags: ROW_DEAD,
        ..rows[2]
    };
    let payload_a = 1u64 << 40 | 0x0040_0000;
    let payload_b = 2u64 << 40 | 0x0080_0000;
    rows[PLACED_AT as usize] = row([41, 42, 43], 0, 100);
    rows[(PLACED_AT + 1) as usize] = row([51, 52, 53], 0, 101);
    let keys = [(payload_a, PLACED_AT), (payload_b, PLACED_AT + 1)];
    for t in [&ta, &tb] {
        write_ahead(va(&t.rows), &rows);
        write_ahead(va(&t.placed), &placed_table(&keys, 16));
        put(&t.misses, 0, &[0u32; 64]);
    }
    // Heap A: a table entry, a placed view, a dead row, a foreign record
    // (the CPU's, dying), a live entry, a stale record (row 3 is at
    // generation 1), a record naming a row past the table's start.
    put(&records_a, 0, &[table_record(0, 1)]);
    put(&records_a, 1, &[placed_record(payload_a)]);
    put(&records_a, 2, &[table_record(2, 1)]);
    put(&records_a, 3, &[[!TAG, 0, 0, 0, 0, 0, 0, 0]]);
    put(&records_a, 4, &[table_record(4, 1)]);
    put(&records_a, 5, &[table_record(3, 2)]);
    put(&records_a, 6, &[table_record(9, 1)]);
    // Heap B: a table entry, a placed view, a table entry, a zero record.
    put(&records_b, 0, &[table_record(5, 1)]);
    put(&records_b, 1, &[placed_record(payload_b)]);
    put(&records_b, 2, &[table_record(6, 1)]);
    put(&records_b, 3, &[[0u32; 8]]);
    let (heap_a, cpu_a, _) = view_heap(&device, NA, true);
    let (heap_b, _, _) = view_heap(&device, NB, true);
    // Heap A slot 3 shows the CPU's entry; it dies, so the translation
    // reads null into it (both paths: the CPU's entry goes first).
    let tex = texture(
        &device,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        (4, 4, 1),
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    make(
        &device,
        &Make::Srv(Some(tex.clone()), None),
        cpu_a + 3 * step,
    );
    let dying = [entry(cpu_a + 3 * step)];
    const SIDE: u32 = HEAP_SIDE_STRIDES | HEAP_SIDE_MARKS | HEAP_SIDE_ADDRESSES;
    // The single-heap translations, one per heap, as `MANGROVE_GPU_VIEWS=1`
    // alone queues them.
    translate(
        &heap_a,
        &ta.desc(&records_a, NA, (8, ROWS), 16),
        &[],
        &dying,
    );
    translate(
        &heap_b,
        &tb.desc(&records_b, NB, (8, ROWS), 16),
        &[],
        &dying,
    );
    let queue = Queue::new(&device);
    queue.run(&device, |_| {});
    let (entries_a, entries_b) = (entries(&heap_a, 0, NA), entries(&heap_b, 0, NB));
    let sides_a = (
        get::<u32>(&ta.strides, 0, NA as usize),
        get::<u32>(&ta.marks, 0, 2 * NA as usize),
        get::<u32>(&ta.addresses, 0, 4 * NA as usize),
    );
    let sides_b = (
        get::<u32>(&tb.strides, 0, NB as usize),
        get::<u32>(&tb.marks, 0, 2 * NB as usize),
        get::<u32>(&tb.addresses, 0, 4 * NB as usize),
    );
    let misses = |t: &Tables| {
        let mut list: Vec<u32> = get::<u32>(&t.misses, 1, 63)
            .into_iter()
            .filter(|&s| s != 0)
            .collect();
        list.sort_unstable();
        list
    };
    let (misses_a, misses_b) = (misses(&ta), misses(&tb));
    assert_eq!(
        entries_a[0],
        [10, 20, 30],
        "a table entry's row, through the single-heap path"
    );
    assert_eq!(
        entries_a[1],
        [41, 42, 43],
        "a placed view, through the single-heap path"
    );
    assert_eq!(entries_a[2], [0, 0, 0], "a dead row reads null");
    assert_eq!(entries_a[3], [0, 0, 0], "a dying entry reads null");
    assert_eq!(
        entries_a[4],
        [14, 24, 30],
        "a table entry's row, through the single-heap path (two)"
    );
    assert_eq!(entries_a[5], [0, 0, 0], "a stale record leaves the slot");
    // The same heaps, one multi-heap translation: the entries, the side
    // tables and the miss lists come out the same.
    put(&ta.misses, 0, &[0u32; 64]);
    put(&tb.misses, 0, &[0u32; 64]);
    let args = [
        HeapTransArg {
            heap: heap_a.as_raw(),
            records: va(&records_a),
            strides: va(&ta.strides),
            marks: va(&ta.marks),
            addresses: va(&ta.addresses),
            miss: va(&ta.misses),
            count: NA,
            stride: 32,
            tag: TAG,
            side_slots: NA,
            address_slots: NA,
            miss_capacity: 63,
            flags: SIDE,
        },
        HeapTransArg {
            heap: heap_b.as_raw(),
            records: va(&records_b),
            strides: va(&tb.strides),
            marks: va(&tb.marks),
            addresses: va(&tb.addresses),
            miss: va(&tb.misses),
            count: NB,
            stride: 32,
            tag: TAG,
            side_slots: NB,
            address_slots: NB,
            miss_capacity: 63,
            flags: SIDE,
        },
    ];
    let runs = [
        HeapRunAll {
            first: 0,
            count: NA,
            heap: 0,
            unused: 0,
        },
        HeapRunAll {
            first: 0,
            count: NB,
            heap: 1,
            unused: 0,
        },
    ];
    translate_all(
        &args,
        &runs,
        va(&ta.rows),
        8,
        ROWS,
        va(&ta.placed),
        15,
        &dying,
        1,
        0,
        0,
    );
    queue.run(&device, |_| {});
    assert_eq!(entries(&heap_a, 0, NA), entries_a, "heap A, one dispatch");
    assert_eq!(entries(&heap_b, 0, NB), entries_b, "heap B, one dispatch");
    assert_eq!(
        (
            get::<u32>(&ta.strides, 0, NA as usize),
            get::<u32>(&ta.marks, 0, 2 * NA as usize),
            get::<u32>(&ta.addresses, 0, 4 * NA as usize)
        ),
        sides_a,
        "heap A's side tables, one dispatch"
    );
    assert_eq!(
        (
            get::<u32>(&tb.strides, 0, NB as usize),
            get::<u32>(&tb.marks, 0, 2 * NB as usize),
            get::<u32>(&tb.addresses, 0, 4 * NB as usize)
        ),
        sides_b,
        "heap B's side tables, one dispatch"
    );
    assert_eq!(misses(&ta), misses_a, "heap A's misses, one dispatch");
    assert_eq!(misses(&tb), misses_b, "heap B's misses, one dispatch");
    assert!(
        !misses_a.is_empty(),
        "the stale and past-the-table records miss"
    );
}

/// A constant named whole inside a live copy of title memory becomes,
/// through the multi-heap translation, the entry the CPU's constants path
/// makes: the copy's GPU address at the constant's offset, with stride 4,
/// no mark and no address in the side tables (the words
/// `translate_gpu_constants` writes beside `MangroveTranslateHeap`). A
/// constant in no range, or straddling one's end, is left as it is and
/// named in the miss list.
#[test]
fn constants_in_a_range_become_the_copy_they_name() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    // Title memory `[0x2000, 0x3000)` read through the buffer at `src`'s
    // GPU address: the one range of the table.
    let src = buffer(&device, 4096);
    const TITLE: u64 = 0x2000;
    let range_table = buffer(&device, 32);
    write_ahead(
        va(&range_table),
        &[HeapRange {
            start: TITLE,
            end: TITLE + 4096,
            gpu: va(&src),
            unused: 0,
        }],
    );
    // Slot 0: a constant inside the range; slot 1: in no range; slot 2:
    // straddling the range's end.
    let records = buffer(&device, 32 * 3);
    put(&records, 0, &[constant_record(TITLE + 64, 256)]);
    put(&records, 1, &[constant_record(0x9000, 256)]);
    put(&records, 2, &[constant_record(TITLE + 4096 - 128, 256)]);
    let tables = Tables::new(&device, 1, 16, 3);
    // The side tables' untouched slots read as written zeros: zero them.
    put(&tables.strides, 0, &[0u32; 3]);
    put(&tables.marks, 0, &[0u32; 6]);
    put(&tables.addresses, 0, &[0u32; 12]);
    put(&tables.misses, 0, &[0u32; 64]);
    let (heap, _, _) = view_heap(&device, 3, true);
    const SIDE: u32 = HEAP_SIDE_STRIDES | HEAP_SIDE_MARKS | HEAP_SIDE_ADDRESSES;
    let args = [HeapTransArg {
        heap: heap.as_raw(),
        records: va(&records),
        strides: va(&tables.strides),
        marks: va(&tables.marks),
        addresses: va(&tables.addresses),
        miss: va(&tables.misses),
        count: 3,
        stride: 32,
        tag: TAG,
        side_slots: 3,
        address_slots: 3,
        miss_capacity: 63,
        flags: SIDE,
    }];
    let runs = [HeapRunAll {
        first: 0,
        count: 3,
        heap: 0,
        unused: 0,
    }];
    translate_all(
        &args,
        &runs,
        va(&tables.rows),
        1,
        1,
        va(&tables.placed),
        15,
        &[],
        1,
        va(&range_table),
        1,
    );
    Queue::new(&device).run(&device, |_| {});
    assert_eq!(
        entries(&heap, 0, 3),
        [[va(&src) + 64, 0, 256], [0, 0, 0], [0, 0, 0],],
        "the copy's GPU address at the constant's offset"
    );
    assert_eq!(
        get::<u32>(&tables.strides, 0, 3),
        [4, 0, 0],
        "CBV raw buffers require stride 4"
    );
    assert_eq!(
        get::<u32>(&tables.marks, 0, 6),
        [u32::MAX, 0, 0, 0, 0, 0],
        "no mark on a constant"
    );
    assert_eq!(
        get::<u32>(&tables.addresses, 0, 12),
        [0u32; 12],
        "no address on a constant"
    );
    let mut misses: Vec<u32> = get::<u32>(&tables.misses, 1, 63)
        .into_iter()
        .filter(|&s| s != 0)
        .collect();
    misses.sort_unstable();
    assert_eq!(
        misses,
        [1, 2],
        "a constant in no range and one straddling the end miss"
    );
}

/// With nothing queued, the head encodes no translation at all: the
/// counters stand and the entries the last translation wrote stay.
#[test]
fn nothing_queued_translates_nothing() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let tables = Tables::new(&device, 8, 16, 8);
    let records = buffer(&device, 32 * 8);
    write_ahead(
        va(&tables.rows),
        &[row([7, 8, 9], 1, 0), ViewRow::default()],
    );
    write_ahead(va(&tables.placed), &placed_table(&[], 16));
    put(&records, 0, &[table_record(0, 1)]);
    let (heap, _, _) = view_heap(&device, 8, true);
    translate(&heap, &tables.desc(&records, 8, (4, 8), 16), &[], &[]);
    let queue = Queue::new(&device);
    queue.run(&device, |_| {});
    assert_eq!(
        entries(&heap, 0, 1),
        [[7, 8, 9]],
        "the queued translation ran"
    );
    let (translated, queued) = (
        TRANSLATED_ALL.load(Ordering::Relaxed),
        QUEUED_ALL[0].load(Ordering::Relaxed),
    );
    // A head with nothing queued: no translation, no dispatch.
    queue.run(&device, |_| {});
    assert_eq!(
        TRANSLATED_ALL.load(Ordering::Relaxed),
        translated,
        "nothing translated"
    );
    assert_eq!(
        QUEUED_ALL[0].load(Ordering::Relaxed),
        queued,
        "nothing queued"
    );
    assert_eq!(
        entries(&heap, 0, 8)[0],
        [7, 8, 9],
        "the entries stay what the last translation wrote"
    );
    // Arguments that do not hold are refused.
    let arg = HeapTransArg {
        heap: heap.as_raw(),
        records: va(&records),
        strides: 0,
        marks: 0,
        addresses: 0,
        miss: 0,
        count: 8,
        stride: 32,
        tag: TAG,
        side_slots: 0,
        address_slots: 0,
        miss_capacity: 0,
        flags: 0,
    };
    let runs = [HeapRunAll {
        first: 0,
        count: 8,
        heap: 0,
        unused: 0,
    }];
    let refused = |heaps: &[HeapTransArg], runs: &[HeapRunAll]| {
        // SAFETY: our heap, borrowed; the arrays are read in the call.
        unsafe {
            MangroveTranslateHeapsAhead(
                heaps.as_ptr(),
                heaps.len() as u32,
                runs.as_ptr(),
                runs.len() as u32,
                va(&tables.rows),
                4,
                8,
                0,
                0,
                std::ptr::null(),
                0,
                1,
                0,
                0,
            )
        }
        .is_err()
    };
    assert!(refused(&[], &runs), "no heap at all");
    assert!(
        refused(
            &[arg],
            &[HeapRunAll {
                first: 6,
                count: 4,
                heap: 0,
                unused: 0,
            }]
        ),
        "a run past the slots"
    );
    assert!(
        refused(
            &[arg],
            &[HeapRunAll {
                first: 0,
                count: 1,
                heap: 1,
                unused: 0,
            }]
        ),
        "a run of a heap that is not there"
    );
    assert!(!refused(&[arg], &runs), "a translation that holds");
    queue.run(&device, |_| {});
}

/// The title's dispatch of the same submission reads the slots the one
/// multi-heap translation wrote: the head's encoder orders them (the scoped
/// barrier behind what the encoder holds, the order's fences), and a record
/// the title rewrites reaches the next head's translation.
#[test]
fn a_reader_behind_the_one_dispatch_sees_what_it_wrote() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const READ: &str = r#"
ByteAddressBuffer b : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {
    dst.Store4(0, b.Load4(0));
}
"#;
    let step = step(&device);
    let (one, two, dst) = (
        buffer(&device, 256),
        buffer(&device, 256),
        buffer(&device, 256),
    );
    put(&one, 0, &[11u32, 12, 13, 14]);
    put(&two, 0, &[21u32, 22, 23, 24]);
    let (_staging, staging, _) = view_heap(&device, 4, false);
    make(
        &device,
        &Make::Srv(
            Some(one.clone()),
            Some(buffer_srv(0, 4, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        staging,
    );
    make(
        &device,
        &Make::Srv(
            Some(two.clone()),
            Some(buffer_srv(0, 4, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        staging + step,
    );
    let tables = Tables::new(&device, 8, 16, 8);
    write_ahead(
        va(&tables.rows),
        &[row(entry(staging), 1, 0), row(entry(staging + step), 1, 1)],
    );
    let records = buffer(&device, 32 * 4);
    put(&records, 0, &[table_record(0, 1)]);
    let (heap, cpu, gpu) = view_heap(&device, 4, true);
    // Slot 1 (behind the SRV range) the UAV, the CPU's.
    make(
        &device,
        &Make::Uav(
            dst.clone(),
            Some(buffer_uav(0, 64, 0, DXGI_FORMAT_R32_TYPELESS, true)),
        ),
        cpu + step,
    );
    let ranges = [
        (D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1),
        (D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
    ]
    .map(|(kind, n)| D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: n,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    });
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: 2,
                pDescriptorRanges: ranges.as_ptr(),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let root_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let code = compile(READ);
    // SAFETY: plain D3D12 calls; the descriptions and blobs outlive them.
    let (root, pso) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &root_desc,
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
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline");
        (root, pso)
    };
    let queue = Queue::new(&device);
    let dispatch = |list: &ID3D12GraphicsCommandList| {
        // SAFETY: an open list; the heap holds the view.
        unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
            list.Dispatch(1, 1, 1);
        }
    };
    let translate_one = |runs: &[HeapRunAll]| {
        let args = [HeapTransArg {
            heap: heap.as_raw(),
            records: va(&records),
            strides: 0,
            marks: 0,
            addresses: 0,
            miss: 0,
            count: 4,
            stride: 32,
            tag: TAG,
            side_slots: 0,
            address_slots: 0,
            miss_capacity: 0,
            flags: 0,
        }];
        translate_all(&args, runs, va(&tables.rows), 2, 8, 0, 0, &[], 1, 0, 0);
    };
    translate_one(&[HeapRunAll {
        first: 0,
        count: 1,
        heap: 0,
        unused: 0,
    }]);
    queue.run(&device, dispatch);
    assert_eq!(
        get::<u32>(&dst, 0, 4),
        [11, 12, 13, 14],
        "the dispatch behind the one translation reads the slot it wrote"
    );
    // The title rewrites the record; the next head's translation reads it.
    put(&records, 0, &[table_record(1, 1)]);
    translate_one(&[HeapRunAll {
        first: 0,
        count: 1,
        heap: 0,
        unused: 0,
    }]);
    queue.run(&device, dispatch);
    assert_eq!(
        get::<u32>(&dst, 0, 4),
        [21, 22, 23, 24],
        "the record the title rewrote, at the next head"
    );
}
