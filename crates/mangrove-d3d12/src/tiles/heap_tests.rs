//! Heaps and buffers placed in them (`MANGROVE_D3D12_TILES=1`), on
//! mangrovemsc's placement heaps where it has them, else on the stand-in
//! ([`stand_in`]), through our D3D12 as mangrove-gpu's
//! `alias::PhysicalHeap` calls it: which heaps go to tiles, a placed
//! buffer's GPU and CPU address (`Map`) as the heap's plus its offset, the
//! heap living while a buffer is placed in it, GPU copies into and out of
//! placed buffers, and a shader reaching them through a root view and a
//! table's view by GPU address. Without the switch, `CreateHeap` makes
//! `memheap`'s heaps as before. Small copies and one small dispatch. Skipped where winemetal is
//! not installed. Run with the Metal route's Wine:
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --lib tiles`.

use super::*;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::s;

/// `MANGROVE_TEST_NO_SKIP=1`: a skipped test must not read as one that ran.
fn skip(test: &str, why: &str) {
    if std::env::var("MANGROVE_TEST_NO_SKIP").is_ok_and(|v| v == "1") {
        panic!("{test} skipped ({why}) with MANGROVE_TEST_NO_SKIP=1");
    }
    eprintln!("{test}: skipped ({why})");
}

/// Tests that make heaps go one at a time: a heap released frees its GPU
/// addresses for the next one made, which [`BUFFERS`] then shows again.
/// The same lock holds off the reserved-buffer tests that count command
/// buffers: the work these tests submit would land in their counts.
fn one() -> std::sync::MutexGuard<'static, ()> {
    super::one_queue_test()
}

/// Our device, with tiles on or off on this thread; `None` (skipped) where
/// Metal is not reachable.
fn device(test: &str, tiles: bool) -> Option<ID3D12Device> {
    TEST_ON.with(|t| t.set(Some(tiles)));
    let Some(gpu) = gpu() else {
        skip(test, "no Metal device: winemetal not installed");
        return None;
    };
    let d: ID3D12Device3 = Device { gpu }.into();
    Some(d.cast().expect("a device"))
}

/// A heap as mangrove-gpu's `alias::PhysicalHeap` asks for one.
fn physical(size: u64) -> D3D12_HEAP_DESC {
    D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        },
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        ..Default::default()
    }
}

fn of_type(kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS) -> D3D12_HEAP_DESC {
    D3D12_HEAP_DESC {
        SizeInBytes: TILE,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        },
        Flags: flags,
        ..Default::default()
    }
}

fn heap(device: &ID3D12Device, desc: &D3D12_HEAP_DESC) -> windows_core::Result<ID3D12Heap> {
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe { device.CreateHeap(desc, &mut heap) }?;
    Ok(heap.expect("a heap"))
}

fn buffer_desc(len: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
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
    }
}

fn place(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    offset: u64,
    desc: &D3D12_RESOURCE_DESC,
) -> windows_core::Result<ID3D12Resource> {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe {
        device.CreatePlacedResource(
            heap,
            offset,
            desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut r,
        )
    }?;
    Ok(r.expect("a placed buffer"))
}

fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, len: u64) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(len),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut r,
        )
    }
    .expect("a committed buffer");
    r.expect("a committed buffer")
}

/// `r`'s CPU address (`Map`).
fn mapped(r: &ID3D12Resource) -> *mut u8 {
    let mut p = std::ptr::null_mut();
    // SAFETY: a buffer of ours, mapped whole.
    unsafe { r.Map(0, None, Some(&mut p)) }.expect("mapped");
    p.cast()
}

fn va(r: &ID3D12Resource) -> u64 {
    // SAFETY: a live buffer.
    unsafe { r.GetGPUVirtualAddress() }
}

/// What `CreateHeap` of `desc` fails with, if it fails.
fn refused(device: &ID3D12Device, desc: &D3D12_HEAP_DESC) -> Option<HRESULT> {
    heap(device, desc).err().map(|e| e.code())
}

/// Runs what `record` puts in a list on a queue of its own and waits.
fn run(device: &ID3D12Device, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    // SAFETY: plain D3D12 calls on objects that outlive them.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a list");
        record(&list);
        list.Close().expect("closed");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        queue.Signal(&fence, 1).expect("signalled");
        fence
            .SetEventOnCompletion(1, HANDLE::default())
            .expect("waited");
        assert_eq!(fence.GetCompletedValue(), 1, "the work is done");
    }
}

#[test]
fn heaps_go_to_tiles_only_with_the_switch_and_only_for_buffers() {
    TEST_ON.with(|t| t.set(Some(false)));
    assert!(!takes(&physical(TILE)), "nothing with the switch off");
    TEST_ON.with(|t| t.set(Some(true)));
    assert!(takes(&physical(TILE)), "mangrove-gpu's physical heaps");
    let custom = |page, flags| D3D12_HEAP_DESC {
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: page,
            ..Default::default()
        },
        Flags: flags,
        ..physical(TILE)
    };
    let buffers = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    let none = D3D12_HEAP_FLAG_NONE;
    let (wb, wc) = (
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
    );
    let cases = [
        (of_type(D3D12_HEAP_TYPE_DEFAULT, buffers), true),
        (of_type(D3D12_HEAP_TYPE_UPLOAD, buffers), true),
        (of_type(D3D12_HEAP_TYPE_READBACK, buffers), true),
        (custom(wb, none), true),
        // Textures are not placed here: mangrove-gpu's texture heaps
        // (`placement`) and heaps of everything fail as before.
        (
            of_type(
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            ),
            false,
        ),
        (of_type(D3D12_HEAP_TYPE_DEFAULT, none), false),
        (custom(wc, none), false),
        (custom(wb, D3D12_HEAP_FLAG_DENY_BUFFERS), false),
    ];
    for (n, (desc, taken)) in cases.iter().enumerate() {
        assert_eq!(takes(desc), *taken, "case {n}: {desc:?}");
    }
}

#[test]
fn without_the_switch_heaps_are_as_before() {
    let Some(device) = device("without_the_switch_heaps_are_as_before", false) else {
        return;
    };
    let _one = one();
    // A CPU-visible heap is `memheap`'s, as before: not one of tiles.
    let h = heap(&device, &physical(TILE)).expect("memheap's heap, as before");
    assert!(
        heap_of(&h).is_none(),
        "no heap of tiles with the switch off"
    );
    drop(h);
    let textures = of_type(
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    );
    assert_eq!(refused(&device, &textures), Some(E_NOTIMPL));
    TEST_ON.with(|t| t.set(Some(true)));
    assert_eq!(
        refused(&device, &textures),
        Some(E_NOTIMPL),
        "a heap of textures fails with the switch too"
    );
}

#[test]
fn a_heap_is_its_memory_in_one_buffer() {
    let _one = one();
    let Some(device) = device("a_heap_is_its_memory_in_one_buffer", true) else {
        return;
    };
    let asked = 4 * TILE + 1;
    let h = heap(&device, &physical(asked)).expect("a heap");
    // SAFETY: a plain query.
    let desc = unsafe { h.GetDesc() };
    assert_eq!(desc.SizeInBytes, asked, "as asked for");
    assert_eq!(desc.Alignment, TILE, "64 KiB where it was 0");
    assert_eq!(desc.Flags, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
    let ours = heap_of(&h).expect("a heap of tiles");
    let on = if ours.metal == ours.buffer {
        "the stand-in (mangrovemsc has no tiles)"
    } else {
        "mangrovemsc's placement heap"
    };
    eprintln!("a_heap_is_its_memory_in_one_buffer: on {on}");
    assert_eq!(ours.size, 5 * TILE, "whole tiles");
    assert_eq!(
        BUFFERS.lock().unwrap().get(&ours.gpu).copied(),
        Some((ours.size, ours.buffer)),
        "its buffer is known by its GPU address"
    );
    assert_eq!(
        BUFFER_CPU.lock().unwrap().get(&ours.gpu).copied(),
        Some(ours.cpu)
    );
    // SAFETY: the heap's memory, `size` bytes.
    let memory = unsafe { std::slice::from_raw_parts(ours.cpu as *const u8, ours.size as usize) };
    assert!(memory.iter().all(|&b| b == 0), "a new heap reads zero");
    let odd = D3D12_HEAP_DESC {
        Alignment: 4096,
        ..physical(TILE)
    };
    assert_eq!(
        refused(&device, &odd),
        Some(E_INVALIDARG),
        "D3D12's alignments only"
    );
    assert_eq!(
        refused(&device, &physical(0)),
        Some(E_INVALIDARG),
        "no empty heap"
    );
}

#[test]
fn buffers_placed_in_a_heap_are_windows_into_its_memory() {
    let _one = one();
    let test = "buffers_placed_in_a_heap_are_windows_into_its_memory";
    let Some(device) = device(test, true) else {
        return;
    };
    let h = heap(&device, &physical(4 * TILE)).expect("a heap");
    let ours = heap_of(&h).expect("a heap of tiles");
    // As `alias::PhysicalHeap`: one buffer over the whole heap, mapped.
    let whole = place(&device, &h, 0, &buffer_desc(4 * TILE)).expect("placed over all of it");
    let part = place(&device, &h, TILE, &buffer_desc(TILE + 100)).expect("placed inside");
    assert_eq!(va(&whole), ours.gpu);
    assert_eq!(va(&part), ours.gpu + TILE);
    assert_eq!(
        mapped(&whole) as usize,
        ours.cpu,
        "Map hands out the heap's memory"
    );
    assert_eq!(
        mapped(&part) as usize,
        ours.cpu + TILE as usize,
        "plus the offset"
    );
    // SAFETY: inside both buffers' memory.
    unsafe {
        mapped(&part).add(7).write_volatile(0x5a);
        assert_eq!(mapped(&whole).add(TILE as usize + 7).read_volatile(), 0x5a);
    }
    let r = resource::of(Some(&part)).expect("ours");
    assert_eq!(
        (r.buffer, r.base),
        (ours.buffer, TILE),
        "a window into the heap's buffer"
    );
    assert_eq!(buffer_span(va(&part) + 5), Some((ours.buffer, TILE + 5)));
    assert_eq!(
        cpu_at(va(&part) + 5).map(|p| p as usize),
        Some(ours.cpu + TILE as usize + 5)
    );
    let code = |offset, desc: &D3D12_RESOURCE_DESC| {
        place(&device, &h, offset, desc).err().map(|e| e.code())
    };
    assert_eq!(
        code(4096, &buffer_desc(16)),
        Some(E_INVALIDARG),
        "buffers at 64 KiB"
    );
    assert_eq!(
        code(3 * TILE, &buffer_desc(TILE + 1)),
        Some(E_INVALIDARG),
        "inside the heap"
    );
    let texture = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 16,
        Height: 16,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..buffer_desc(0)
    };
    assert_eq!(code(0, &texture), Some(E_NOTIMPL), "no textures");
}

#[test]
fn a_heap_lives_while_a_buffer_is_placed_in_it() {
    let _one = one();
    let Some(device) = device("a_heap_lives_while_a_buffer_is_placed_in_it", true) else {
        return;
    };
    let h = heap(&device, &physical(2 * TILE)).expect("a heap");
    let (metal, gpu_va) = {
        let ours = heap_of(&h).expect("a heap of tiles");
        (ours.metal, ours.gpu)
    };
    // Releases from now on: Metal hands a released heap's handle out again,
    // so a heap of an earlier test may have had this one's.
    let since = RELEASED.lock().unwrap().len();
    let released = || {
        RELEASED.lock().unwrap()[since..]
            .iter()
            .filter(|&&m| m == metal)
            .count()
    };
    let r = place(&device, &h, TILE, &buffer_desc(TILE)).expect("placed");
    drop(h);
    assert_eq!(released(), 0, "held by the buffer placed in it");
    assert!(BUFFERS.lock().unwrap().contains_key(&gpu_va));
    // SAFETY: the placed buffer's memory, alive with it.
    unsafe { mapped(&r).write_volatile(1) };
    drop(r);
    assert_eq!(
        released(),
        1,
        "released once, with the last buffer placed in it"
    );
    assert!(
        !BUFFERS.lock().unwrap().contains_key(&gpu_va),
        "and forgotten"
    );
}

#[test]
fn the_gpu_copies_into_and_out_of_placed_buffers() {
    let _one = one();
    let Some(device) = device("the_gpu_copies_into_and_out_of_placed_buffers", true) else {
        return;
    };
    const N: usize = 4096;
    let h = heap(&device, &physical(4 * TILE)).expect("a heap");
    let a = place(&device, &h, TILE, &buffer_desc(TILE)).expect("placed");
    let b = place(&device, &h, 3 * TILE, &buffer_desc(TILE)).expect("placed");
    let up = committed(&device, D3D12_HEAP_TYPE_UPLOAD, N as u64);
    let back = committed(&device, D3D12_HEAP_TYPE_READBACK, N as u64);
    // SAFETY: inside each buffer's memory.
    unsafe {
        for i in 0..N {
            mapped(&up).add(i).write(i as u8 ^ 0x3c);
            mapped(&b).add(512 + i).write(i as u8 ^ 0xa5);
        }
    }
    // SAFETY: an open list; live buffers, ranges inside them.
    run(&device, |list| unsafe {
        list.CopyBufferRegion(&a, 256, &up, 0, N as u64);
        list.CopyBufferRegion(&back, 0, &b, 512, N as u64);
    });
    let ours = heap_of(&h).expect("a heap of tiles");
    // SAFETY: inside each buffer's memory, after the GPU is done.
    unsafe {
        for i in 0..N {
            assert_eq!(
                mapped(&a).add(256 + i).read(),
                i as u8 ^ 0x3c,
                "the GPU wrote byte {i}"
            );
            let at = (ours.cpu + TILE as usize + 256 + i) as *const u8;
            assert_eq!(at.read(), i as u8 ^ 0x3c, "in the heap's memory");
            assert_eq!(
                mapped(&back).add(i).read(),
                i as u8 ^ 0xa5,
                "the GPU read byte {i}"
            );
        }
    }
}

/// Each thread's word times 3 plus 1, from a root view to a table's view.
const TRIPLE: &str = r"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst.Store(id.x * 4, src.Load(id.x * 4) * 3 + 1);
}
";

fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("tiles"),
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

#[test]
fn shaders_reach_placed_buffers_by_their_addresses() {
    let _one = one();
    let test = "shaders_reach_placed_buffers_by_their_addresses";
    let Some(device) = device(test, true) else {
        return;
    };
    let h = heap(&device, &physical(4 * TILE)).expect("a heap");
    let src = place(&device, &h, TILE, &buffer_desc(TILE)).expect("placed");
    let dst = place(&device, &h, 2 * TILE, &buffer_desc(TILE)).expect("placed");
    // SAFETY: inside the buffers' memory.
    unsafe {
        let words = mapped(&src).cast::<u32>();
        for i in 0..64 + 4 {
            words.add(i).write(i as u32 * 10);
        }
        mapped(&dst).cast::<u32>().write_bytes(0, 128);
    }
    // The source by a root view 16 bytes in, the destination by a table's
    // raw view from its 16th word.
    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let code = compile(TRIPLE);
    // SAFETY: plain D3D12 calls; the descriptions and blobs outlive them.
    let (root, pso) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        crate::D3D12SerializeVersionedRootSignature(&root_desc, &mut blob, std::ptr::null_mut())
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
        let pso = device.CreateComputePipelineState::<ID3D12PipelineState>(
            &D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            },
        );
        (root, pso)
    };
    let pso = match pso {
        Ok(p) => p,
        Err(e) => {
            return skip(
                test,
                &format!("no compute pipeline ({e}): mangrovemsc not installed"),
            );
        }
    };
    // SAFETY: plain D3D12 calls.
    let views: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .expect("a view heap");
    // SAFETY: plain D3D12 calls.
    let (cpu, table) = unsafe {
        (
            views.GetCPUDescriptorHandleForHeapStart(),
            views.GetGPUDescriptorHandleForHeapStart(),
        )
    };
    let raw = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 16,
                NumElements: 64,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };
    // SAFETY: a live buffer, a view heap's first slot.
    unsafe { device.CreateUnorderedAccessView(&dst, None, Some(&raw), cpu) };
    // SAFETY: the slot's entry, in the heap's memory.
    let entry = unsafe { (cpu.ptr as *const mangrove_metal::DescriptorEntry).read_unaligned() };
    assert_eq!(
        entry.gpu_va,
        va(&dst) + 64,
        "the view by the heap's GPU address"
    );
    assert_eq!(entry.metadata & 0xffff_ffff, 256, "of 64 words");
    // SAFETY: an open list; the views and root view name live buffers.
    run(&device, |list| unsafe {
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        list.SetDescriptorHeaps(&[Some(views.clone())]);
        list.SetComputeRootShaderResourceView(0, va(&src) + 16);
        list.SetComputeRootDescriptorTable(1, table);
        list.Dispatch(1, 1, 1);
    });
    // SAFETY: inside the buffer's memory, after the GPU is done.
    let got: Vec<u32> = unsafe {
        let words = mapped(&dst).cast::<u32>();
        (0..16 + 64 + 4).map(|i| words.add(i).read()).collect()
    };
    let want: Vec<u32> = (0..16 + 64 + 4)
        .map(|i| match i {
            16..80 => (i as u32 - 16 + 4) * 10 * 3 + 1,
            _ => 0,
        })
        .collect();
    assert_eq!(
        got, want,
        "words 16.. of the destination: the source's from word 4, times 3 plus 1"
    );
}
