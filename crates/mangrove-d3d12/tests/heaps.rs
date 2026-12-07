//! A title's descriptor records translated into a shader-visible heap on
//! the GPU (`MangroveTranslateHeap`): the entries match those the views
//! write on the CPU, slots it cannot make are left and named, and a table
//! read in the same list sees what the translation wrote. Small buffers and
//! single thread groups: nothing that could fault or hang the GPU. Skipped
//! where winemetal is not installed. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test heaps`.

#![cfg(windows)]

use mangrove_d3d12::heaps::{HeapRange, HeapRow, HeapRun, HeapTranslate};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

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

fn buffer(device: &ID3D12Device, len: u64) -> ID3D12Resource {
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
    }
    r.expect("a buffer")
}

/// The buffer's memory (our buffers are shared memory, mappable).
fn mapped(r: &ID3D12Resource) -> *mut u8 {
    let mut p = std::ptr::null_mut();
    // SAFETY: a buffer of ours, mappable.
    unsafe { r.Map(0, None, Some(&mut p)).expect("mapped") };
    p.cast()
}

fn put<T: Copy>(r: &ID3D12Resource, values: &[T]) {
    // SAFETY: a mapped buffer the caller made big enough.
    unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), mapped(r).cast::<T>(), values.len()) };
}

fn get<T: Copy + Default>(r: &ID3D12Resource, n: usize) -> Vec<T> {
    // SAFETY: a mapped buffer of at least `n` values.
    unsafe { std::slice::from_raw_parts(mapped(r).cast::<T>(), n).to_vec() }
}

fn va(r: &ID3D12Resource) -> u64 {
    // SAFETY: a live buffer.
    unsafe { r.GetGPUVirtualAddress() }
}

fn heap(device: &ID3D12Device, n: u32, visible: bool) -> (ID3D12DescriptorHeap, usize, u64, usize) {
    // SAFETY: plain D3D12 calls.
    unsafe {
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
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let gpu = if visible {
            heap.GetGPUDescriptorHandleForHeapStart().ptr
        } else {
            0
        };
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        (heap, cpu, gpu, step as usize)
    }
}

fn raw_srv(words: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: words,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    }
}

fn raw_uav(words: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: words,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    }
}

/// The entry at a CPU handle of one of our heaps, through the export.
fn entry_at(cpu: usize) -> [u64; 3] {
    let mut e = [0u64; 3];
    // SAFETY: a handle of our heap and a place for three words.
    let hr = unsafe { mangrove_d3d12::heaps::MangroveDescriptorEntry(cpu, &mut e) };
    assert!(hr.is_ok(), "an entry of our heap");
    e
}

/// The entry a view writes, made in slot 0 of a CPU-only heap of ours.
fn srv_entry(
    device: &ID3D12Device,
    r: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
) -> [u64; 3] {
    let (_heap, cpu, _, _) = heap(device, 1, false);
    // SAFETY: a slot of our heap.
    unsafe {
        device.CreateShaderResourceView(r, Some(desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu })
    };
    entry_at(cpu)
}

fn uav_entry(
    device: &ID3D12Device,
    r: &ID3D12Resource,
    desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC,
) -> [u64; 3] {
    let (_heap, cpu, _, _) = heap(device, 1, false);
    // SAFETY: a slot of our heap.
    unsafe {
        device.CreateUnorderedAccessView(
            r,
            None,
            Some(desc),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
        )
    };
    entry_at(cpu)
}

/// A record naming a constant buffer view of `size` bytes at `address`
/// whole, as Mangrove writes one (`descriptor::constant_words`).
fn constant_record(address: u64, size: u32) -> [u32; 8] {
    assert!(size < 1 << 14);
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

fn row_record(index: u32, generation: u32) -> [u32; 8] {
    [TAG, index, generation, 0, 0, 0, 0, 0]
}

/// Runs what `record` puts in a fresh compute list and waits for it.
fn submit(device: &ID3D12Device, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    // SAFETY: plain D3D12 calls on objects that outlive them.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
            .expect("a list");
        record(&list);
        list.Close().expect("closed");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("signalled");
        fence
            .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
            .expect("waited");
        assert_eq!(fence.GetCompletedValue(), 1, "the work is done");
    }
}

fn translate(list: &ID3D12GraphicsCommandList, heap: &ID3D12DescriptorHeap, desc: &HeapTranslate) {
    // SAFETY: our list and heap, borrowed for the call; the description
    // outlives it.
    let hr =
        unsafe { mangrove_d3d12::heaps::MangroveTranslateHeap(list.as_raw(), heap.as_raw(), desc) };
    assert!(hr.is_ok(), "the translation is recorded: {hr:?}");
}

/// Records of every kind become the entries their views write, or null,
/// and the slots it cannot make are left as they were and named.
#[test]
fn records_become_the_entries_their_views_write() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let (a, b) = (buffer(&device, 256), buffer(&device, 1024));
    let rows = [
        HeapRow {
            entry: srv_entry(&device, &a, &raw_srv(64)),
            generation: 7,
            flags: 0,
        },
        HeapRow {
            entry: uav_entry(&device, &b, &raw_uav(256)),
            generation: 3,
            flags: 0,
        },
        HeapRow {
            entry: srv_entry(&device, &b, &raw_srv(256)),
            generation: 9,
            flags: 1,
        },
    ];
    assert_ne!(rows[0].entry, [0; 3]);
    let table = buffer(&device, 32 * rows.len() as u64);
    put(&table, &rows);
    // Title memory 0x1000_0000.. (1 KiB) is read through `b`.
    let title = 0x1000_0000u64;
    let ranges = buffer(&device, 32);
    put(
        &ranges,
        &[HeapRange {
            start: title,
            end: title + 1024,
            gpu: va(&b),
            unused: 0,
        }],
    );
    let slots: [[u32; 8]; 11] = [
        row_record(0, 7),
        row_record(1, 3),
        row_record(0, 8), // a stale generation
        [0; 8],
        [0xdead_beef, 1, 2, 0, 0, 0, 0, 0], // the title's own bytes
        constant_record(title + 0x100, 256),
        constant_record(title + 0x1000, 256), // in no range: left
        row_record(2, 9),                     // pending: left
        [TAG, 5, 2 << 30, 0, 0, 0, 0, 0],     // a placed view: left
        row_record(40, 1),                    // past the rows
        constant_record(title + 0x3f0, 64),   // past the range's end: left
    ];
    let records = buffer(&device, 32 * slots.len() as u64);
    put(&records, &slots);
    let misses = buffer(&device, 4 * 17);
    put(&misses, &[0u32; 17]);
    let (dst, cpu, _, step) = heap(&device, 16, true);
    // Every slot first holds a view of `a` at 16 words, which no record
    // makes: a slot left shows it.
    let left = srv_entry(&device, &a, &raw_srv(16));
    for i in 0..16 {
        // SAFETY: slots of our heap.
        unsafe {
            device.CreateShaderResourceView(
                &a,
                Some(&raw_srv(16)),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu + i * step,
                },
            )
        };
    }
    let desc = HeapTranslate {
        first: 0,
        count: slots.len() as u32,
        records: va(&records),
        record_stride: 32,
        tag: TAG,
        rows: va(&table),
        row_count: rows.len() as u32,
        range_count: 1,
        ranges: va(&ranges),
        misses: va(&misses),
        miss_capacity: 16,
        ..Default::default()
    };
    submit(&device, |list| translate(list, &dst, &desc));
    let got: Vec<[u64; 3]> = (0..16).map(|i| entry_at(cpu + i * step)).collect();
    let b_256 = [va(&b) + 0x100, 0, 256];
    let want = [
        rows[0].entry,
        rows[1].entry,
        [0; 3],
        [0; 3],
        [0; 3],
        b_256,
        left,
        left,
        left,
        [0; 3],
        left,
    ];
    assert_eq!(&got[..slots.len()], &want, "each slot as its record says");
    assert!(
        got[slots.len()..].iter().all(|e| *e == left),
        "slots past the range untouched"
    );
    let named = get::<u32>(&misses, 17);
    let mut missed = named[1..1 + named[0] as usize].to_vec();
    missed.sort_unstable();
    assert_eq!(missed, [6, 7, 8, 10], "the slots it left are named");

    // With `foreign`, zeros and the title's own bytes leave the slot as it
    // was (`MANGROVE_STALE_LEFT=1`); a stale record of ours still makes null.
    for i in 2..5 {
        // SAFETY: a slot of our heap.
        unsafe {
            device.CreateShaderResourceView(
                &a,
                Some(&raw_srv(16)),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu + i * step,
                },
            )
        };
    }
    let foreign = HeapTranslate {
        first: 2,
        count: 3,
        records: va(&records) + 2 * 32,
        misses: 0,
        miss_capacity: 0,
        foreign: 1,
        ..desc
    };
    submit(&device, |list| translate(list, &dst, &foreign));
    assert_eq!(
        entry_at(cpu + 2 * step),
        [0; 3],
        "a stale record of ours makes null"
    );
    assert_eq!(entry_at(cpu + 3 * step), left, "zeros leave it");
    assert_eq!(entry_at(cpu + 4 * step), left, "the title's bytes leave it");
}

/// Translations one after another in a list share an encoder: those of
/// other slots run side by side, and one over slots an earlier one wrote
/// runs after it (its entries win).
#[test]
fn translations_in_a_row_keep_their_order_where_they_meet() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let (a, b) = (buffer(&device, 256), buffer(&device, 256));
    let rows = [
        HeapRow {
            entry: srv_entry(&device, &a, &raw_srv(64)),
            generation: 1,
            flags: 0,
        },
        HeapRow {
            entry: srv_entry(&device, &b, &raw_srv(64)),
            generation: 1,
            flags: 0,
        },
    ];
    let table = buffer(&device, 64);
    put(&table, &rows);
    // Two title heaps' records: every slot row 0 in one, row 1 in the other.
    let (first, second) = (buffer(&device, 32 * 64), buffer(&device, 32 * 64));
    put(&first, &[row_record(0, 1); 64]);
    put(&second, &[row_record(1, 1); 64]);
    let (dst, cpu, _, step) = heap(&device, 64, true);
    let over = |records: &ID3D12Resource, from: u32, n: u32| HeapTranslate {
        first: from,
        count: n,
        records: va(records) + u64::from(from) * 32,
        record_stride: 32,
        tag: TAG,
        rows: va(&table),
        row_count: 2,
        ..Default::default()
    };
    submit(&device, |list| {
        translate(list, &dst, &over(&first, 0, 32));
        translate(list, &dst, &over(&second, 40, 8));
        // Over slots the first wrote, not the one just before.
        translate(list, &dst, &over(&second, 16, 8));
        translate(list, &dst, &over(&first, 56, 8));
    });
    let got: Vec<[u64; 3]> = (0..64).map(|i| entry_at(cpu + i * step)).collect();
    for (i, e) in got.iter().enumerate() {
        let want = match i {
            16..24 | 40..48 => rows[1].entry,
            0..32 | 56..64 => rows[0].entry,
            _ => [0; 3],
        };
        assert_eq!(*e, want, "slot {i}");
    }
}

/// With runs, one translation makes only its runs' slots, and none past
/// its span however long a run says it is.
#[test]
fn runs_translate_only_their_slots() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let a = buffer(&device, 256);
    let row = HeapRow {
        entry: srv_entry(&device, &a, &raw_srv(64)),
        generation: 1,
        flags: 0,
    };
    let table = buffer(&device, 32);
    put(&table, &[row]);
    let records = buffer(&device, 32 * 64);
    put(&records, &[row_record(0, 1); 64]);
    let (dst, cpu, _, step) = heap(&device, 72, true);
    let left = srv_entry(&device, &a, &raw_srv(16));
    for i in 0..72 {
        // SAFETY: slots of our heap.
        unsafe {
            device.CreateShaderResourceView(
                &a,
                Some(&raw_srv(16)),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu + i * step,
                },
            )
        };
    }
    let runs = buffer(&device, 8 * 3);
    let list = [
        HeapRun { first: 4, count: 4 },
        HeapRun {
            first: 20,
            count: 8,
        },
        HeapRun {
            first: 60,
            count: 10,
        },
    ];
    put(&runs, &list);
    let desc = HeapTranslate {
        first: 0,
        count: 64,
        records: va(&records),
        record_stride: 32,
        tag: TAG,
        rows: va(&table),
        row_count: 1,
        runs: va(&runs),
        run_count: 3,
        run_max: 10,
        ..Default::default()
    };
    submit(&device, |l| translate(l, &dst, &desc));
    for i in 0..72 {
        let made = (4..8).contains(&i) || (20..28).contains(&i) || (60..64).contains(&i);
        let want = if made { row.entry } else { left };
        assert_eq!(entry_at(cpu + i * step), want, "slot {i}");
    }
}

/// Arguments that name what is not there are refused, and record nothing.
#[test]
fn translations_past_the_heap_or_outside_our_buffers_are_refused() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let records = buffer(&device, 256);
    let (dst, _, _, _) = heap(&device, 8, true);
    let (cpu_only, _, _, _) = heap(&device, 8, false);
    let ok = HeapTranslate {
        first: 0,
        count: 8,
        records: va(&records),
        record_stride: 32,
        tag: TAG,
        ..Default::default()
    };
    // SAFETY: plain D3D12 calls; our list and heaps.
    unsafe {
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
            .expect("a list");
        let call = |heap: &ID3D12DescriptorHeap, d: HeapTranslate| {
            mangrove_d3d12::heaps::MangroveTranslateHeap(list.as_raw(), heap.as_raw(), &d).is_ok()
        };
        assert!(call(&dst, ok));
        assert!(
            !call(&dst, HeapTranslate { count: 9, ..ok }),
            "past the heap"
        );
        assert!(
            !call(
                &dst,
                HeapTranslate {
                    records: va(&records) + 64,
                    ..ok
                }
            ),
            "records past their buffer"
        );
        assert!(
            !call(
                &dst,
                HeapTranslate {
                    records: 0x10,
                    ..ok
                }
            ),
            "records in no buffer"
        );
        assert!(
            !call(
                &dst,
                HeapTranslate {
                    record_stride: 6,
                    ..ok
                }
            ),
            "a stride of no record"
        );
        assert!(!call(&cpu_only, ok), "a heap shaders do not see");
        assert!(
            !call(
                &dst,
                HeapTranslate {
                    rows: va(&records),
                    row_count: 9,
                    ..ok
                }
            ),
            "rows past their buffer"
        );
        list.Close().expect("closed");
    }
}

const COPY: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst.Store(id.x * 4, src.Load(id.x * 4) + 1); }
"#;

fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("heaps"),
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

/// A compute pipeline reading `t0` and writing `u0` through one table.
fn copy_pipeline(device: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let ranges = [
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
    ]
    .map(|kind| D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: 1,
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
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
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
    let code = compile(COPY);
    // SAFETY: plain D3D12 calls; the descriptions and blobs outlive them.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &desc,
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
    }
}

/// A table read in the list that translated its slots sees their views,
/// and once the title rewrites a record, the next submission's
/// translation shows the new view: no CPU work on the heap in between.
#[test]
fn a_table_reads_the_views_its_list_translated() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let (src, src2, dst) = (
        buffer(&device, 256),
        buffer(&device, 256),
        buffer(&device, 256),
    );
    put(&src, &[10u32, 20, 30, 40]);
    put(&src2, &[100u32, 200, 300, 400]);
    let rows = [
        HeapRow {
            entry: srv_entry(&device, &src, &raw_srv(64)),
            generation: 1,
            flags: 0,
        },
        HeapRow {
            entry: uav_entry(&device, &dst, &raw_uav(64)),
            generation: 1,
            flags: 0,
        },
        HeapRow {
            entry: srv_entry(&device, &src2, &raw_srv(64)),
            generation: 4,
            flags: 0,
        },
    ];
    let table = buffer(&device, 32 * 3);
    put(&table, &rows);
    // The title's heap: slot 5 the source, slot 6 the destination.
    let records = buffer(&device, 32 * 8);
    put(&records, &[[0u32; 8]; 8]);
    let title = mapped(&records).cast::<[u32; 8]>();
    // SAFETY: slots of the mapped records.
    unsafe {
        title.add(5).write(row_record(0, 1));
        title.add(6).write(row_record(1, 1));
    }
    let (dst_heap, _, gpu, step) = heap(&device, 8, true);
    let (root, pso) = copy_pipeline(&device);
    let desc = HeapTranslate {
        first: 0,
        count: 8,
        records: va(&records),
        record_stride: 32,
        tag: TAG,
        rows: va(&table),
        row_count: 3,
        ..Default::default()
    };
    let run = || {
        // SAFETY: an open list; the heap's slots are made before the dispatch.
        submit(&device, |list| unsafe {
            translate(list, &dst_heap, &desc);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetDescriptorHeaps(&[Some(dst_heap.clone())]);
            list.SetComputeRootDescriptorTable(
                0,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: gpu + 5 * step as u64,
                },
            );
            list.Dispatch(1, 1, 1);
        });
    };
    run();
    assert_eq!(
        get::<u32>(&dst, 4),
        [11, 21, 31, 41],
        "read through the translated slots"
    );
    // The title copies another record into slot 5, as bytes.
    // SAFETY: a slot of the mapped records.
    unsafe { title.add(5).write(row_record(2, 4)) };
    run();
    assert_eq!(
        get::<u32>(&dst, 4),
        [101, 201, 301, 401],
        "the new record's view"
    );
}

/// A buffer over title memory that is write-watched (Wine's watch) and
/// guarded (Mangrove's: read-only, then writable again at the first write)
/// shows the translation every record written since, cycle after cycle:
/// the GPU can read the title's heap where it lies while the CPU's sync
/// keeps watching its pages (design-descriptor-heaps.md 7.1, step 2).
#[test]
fn records_in_watched_guarded_memory_reach_the_translation() {
    use windows::Win32::System::Memory::*;
    /// `MEM_WRITE_WATCH` (`windows` names it only for `VirtualAlloc2`).
    const WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = VIRTUAL_ALLOCATION_TYPE(0x0020_0000);
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const LEN: usize = 64 << 10;
    // SAFETY: a fresh allocation, freed below once the buffer over it goes.
    let at = unsafe {
        VirtualAlloc(
            None,
            LEN,
            MEM_RESERVE | MEM_COMMIT | WRITE_WATCH,
            PAGE_READWRITE,
        )
    }
    .cast::<u8>();
    assert!(!at.is_null());
    // The title's heap memory in place, as `OpenExistingHeapFromAddress`
    // and a placed buffer give it.
    // SAFETY: the memory is committed and outlives the buffer.
    let records = unsafe {
        let heap: ID3D12Heap = device
            .cast::<ID3D12Device3>()
            .expect("ID3D12Device3")
            .OpenExistingHeapFromAddress(at.cast())
            .expect("a heap over our memory");
        let mut r: Option<ID3D12Resource> = None;
        device
            .CreatePlacedResource(
                &heap,
                0,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: LEN as u64,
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
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .expect("a buffer over the title's heap");
        r.expect("a buffer")
    };
    let constants = buffer(&device, 64 << 10);
    let title = 0x2000_0000u64;
    let ranges = buffer(&device, 32);
    put(
        &ranges,
        &[HeapRange {
            start: title,
            end: title + (64 << 10),
            gpu: va(&constants),
            unused: 0,
        }],
    );
    let (heap, cpu, _, step) = heap(&device, 16, true);
    let desc = HeapTranslate {
        first: 0,
        count: 16,
        records: va(&records),
        record_stride: 32,
        tag: TAG,
        ranges: va(&ranges),
        range_count: 1,
        foreign: 1,
        ..Default::default()
    };
    let slots = at.cast::<[u32; 8]>();
    let mut old = PAGE_PROTECTION_FLAGS(0);
    for cycle in 0..6u64 {
        // SAFETY: pages of our allocation. Mangrove's guard, then its fault
        // handler's opening at the title's first write; Wine's watch reset
        // (its pages read-only until written, its own handler opening them).
        unsafe {
            VirtualProtect(at.cast(), LEN, PAGE_READONLY, &mut old).expect("guarded");
            VirtualProtect(at.cast(), LEN, PAGE_READWRITE, &mut old).expect("opened");
            if cycle % 2 == 1 {
                let _ = ResetWriteWatch(at.cast(), LEN);
            }
        }
        let slot = (cycle as usize * 5) % 16;
        let offset = 0x400 * (cycle + 1);
        // SAFETY: a slot of the allocation, written as the title copies a
        // record, as bytes.
        unsafe {
            slots
                .add(slot)
                .write_volatile(constant_record(title + offset, 512))
        };
        // SAFETY: an open list; the heap and buffers outlive its work.
        submit(&device, |list| translate(list, &heap, &desc));
        assert_eq!(
            entry_at(cpu + slot * step),
            [va(&constants) + offset, 0, 512],
            "cycle {cycle}: the record written after the guard"
        );
    }
    drop(records);
    // SAFETY: the buffer over it went.
    unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE).expect("freed") };
}

/// Translations as a world frame's heap syncs have them (GTA: ~690
/// pages of 2,048 slots a frame over a heap of two million, 9.4 syncs):
/// constant buffer views named whole into one ring of constants and table
/// rows, with zeros between. Prints the time of a sync's pages translated
/// in one list (recording, encoding, the GPU and the wait), and of the
/// whole heap in one translation. `--ignored --nocapture`.
#[test]
#[ignore = "times heap translations on the GPU"]
fn bench_heap_translate() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const SLOTS: u32 = 1 << 21;
    const PAGE: u32 = 2_048;
    const PAGES: u32 = 700;
    const RING: u64 = 4 << 20;
    let ring = buffer(&device, RING);
    let title = 0x2_0000_0000u64;
    let ranges = buffer(&device, 32);
    put(
        &ranges,
        &[HeapRange {
            start: title,
            end: title + RING,
            gpu: va(&ring),
            unused: 0,
        }],
    );
    let views: Vec<ID3D12Resource> = (0..64).map(|_| buffer(&device, 256)).collect();
    let rows: Vec<HeapRow> = views
        .iter()
        .map(|v| HeapRow {
            entry: srv_entry(&device, v, &raw_srv(64)),
            generation: 1,
            flags: 0,
        })
        .collect();
    let table = buffer(&device, 32 * rows.len() as u64);
    put(&table, &rows);
    let records = buffer(&device, 32 * u64::from(SLOTS));
    let mut seed = 0x9e37_79b9_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    let all: Vec<[u32; 8]> = (0..SLOTS as usize)
        .map(|i| match next() % 3 {
            0 => [0; 8],
            1 => row_record((next() % 64) as u32, 1),
            _ => constant_record(title + (i % 8192) as u64 * 512, 256),
        })
        .collect();
    put(&records, &all);
    let (dst, _, _, _) = heap(&device, SLOTS, true);
    let pages: Vec<u32> = (0..PAGES).map(|p| (p * 977) % (SLOTS / PAGE)).collect();
    let page = |p: u32| HeapTranslate {
        first: p * PAGE,
        count: PAGE,
        records: va(&records) + u64::from(p * PAGE) * 32,
        record_stride: 32,
        tag: TAG,
        rows: va(&table),
        row_count: rows.len() as u32,
        range_count: 1,
        ranges: va(&ranges),
        ..Default::default()
    };
    let whole = HeapTranslate {
        first: 0,
        count: SLOTS,
        records: va(&records),
        ..page(0)
    };
    let time = |what: &str, passes: u32, record: &dyn Fn(&ID3D12GraphicsCommandList)| {
        submit(&device, record);
        let started = std::time::Instant::now();
        for _ in 0..passes {
            submit(&device, record);
        }
        let ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(passes);
        eprintln!("heap translation, {what}: {ms:.3} ms a pass");
        ms
    };
    let empty = time("an empty list (the submission's own cost)", 20, &|_| {});
    let one = time("one page", 20, &|list| {
        translate(list, &dst, &page(pages[0]))
    });
    let sync = time(
        &format!("{PAGES} pages of {PAGE} slots, one translation each"),
        20,
        &|list| {
            for &p in &pages {
                translate(list, &dst, &page(p));
            }
        },
    );
    let runs = buffer(&device, 8 * u64::from(PAGES));
    let list: Vec<HeapRun> = pages
        .iter()
        .map(|&p| HeapRun {
            first: p * PAGE,
            count: PAGE,
        })
        .collect();
    put(&runs, &list);
    let in_runs = HeapTranslate {
        runs: va(&runs),
        run_count: PAGES,
        run_max: PAGE,
        ..whole
    };
    let runs_ms = time(
        &format!("{PAGES} pages as runs of one translation"),
        20,
        &|list| translate(list, &dst, &in_runs),
    );
    let heap_ms = time(
        &format!("the whole heap, {SLOTS} slots, one translation"),
        20,
        &|list| translate(list, &dst, &whole),
    );
    eprintln!(
        "heap translation: a sync's {PAGES} pages as runs of one translation {:.3} ms over an empty submission ({:.2} ns a slot)",
        runs_ms - empty,
        (runs_ms - empty) * 1e6 / f64::from(PAGES * PAGE),
    );
    eprintln!(
        "heap translation: a sync's {PAGES} pages {:.3} ms over an empty submission ({:.1} ns a slot), a page {:.3} ms, the whole heap {:.3} ms ({:.2} ns a slot)",
        sync - empty,
        (sync - empty) * 1e6 / f64::from(PAGES * PAGE),
        one - empty,
        heap_ms - empty,
        (heap_ms - empty) * 1e6 / f64::from(SLOTS),
    );
}
