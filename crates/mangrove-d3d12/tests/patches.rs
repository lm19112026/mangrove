//! Shader-visible heaps written in GPU order (`MANGROVE_HEAP_PATCHES=1`,
//! `src/patches.rs`): a view written while earlier work is in flight is not
//! seen by that work, and is by the next submission's; a copy out of a slot
//! written since the last submission takes the new view (Mangrove's tables
//! made afresh); thousands of slots written between two submissions all
//! land. Small dispatches and plain copies: nothing that could fault or
//! hang the GPU. Skipped where winemetal is not installed. Run with the
//! Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test patches`.

#![cfg(windows)]

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

/// The switch is read when a heap is made: tests that turn it off for one
/// heap go one at a time.
static SWITCH: Mutex<()> = Mutex::new(());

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

fn mapped(r: &ID3D12Resource) -> *mut u8 {
    let mut p = std::ptr::null_mut();
    // SAFETY: a buffer of ours, mappable.
    unsafe { r.Map(0, None, Some(&mut p)).expect("mapped") };
    p.cast()
}

fn put(r: &ID3D12Resource, values: &[u32]) {
    // SAFETY: a mapped buffer the caller made big enough.
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), mapped(r).cast::<u32>(), values.len())
    };
}

fn va(r: &ID3D12Resource) -> u64 {
    // SAFETY: a live buffer.
    unsafe { r.GetGPUVirtualAddress() }
}

fn get(r: &ID3D12Resource) -> [u32; 4] {
    // SAFETY: a mapped buffer of at least four values.
    unsafe { mapped(r).cast::<[u32; 4]>().read() }
}

/// A view heap of `n` slots (shader-visible where `visible`), written in
/// GPU order where `patched`: (heap, first CPU handle, first GPU handle).
fn view_heap(
    device: &ID3D12Device,
    n: u32,
    visible: bool,
    patched: bool,
) -> (ID3D12DescriptorHeap, usize, u64) {
    // SAFETY: the switch is read in the call; tests that change it hold
    // `SWITCH`. Plain D3D12 calls.
    unsafe {
        if patched {
            std::env::set_var("MANGROVE_HEAP_PATCHES", "1");
        } else {
            std::env::remove_var("MANGROVE_HEAP_PATCHES");
        }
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

fn srv(device: &ID3D12Device, r: &ID3D12Resource, at: usize) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: 4,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    // SAFETY: a slot of our heap.
    unsafe {
        device.CreateShaderResourceView(r, Some(&desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at })
    };
}

fn uav(device: &ID3D12Device, r: &ID3D12Resource, at: usize) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: 4,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };
    // SAFETY: a slot of our heap.
    unsafe {
        device.CreateUnorderedAccessView(
            r,
            None,
            Some(&desc),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at },
        )
    };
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
            s!("patches"),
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

/// A compute pipeline reading `t0` and writing `u0` (`t0` + 1) through one
/// table of two slots.
fn copy_pipeline(device: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState) {
    table_pipeline(device, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, COPY)
}

const CONSTANTS: &str = r#"
cbuffer C : register(b0) { uint4 v; };
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() { dst.Store4(0, v + 1); }
"#;

/// A compute pipeline reading a view of `first`'s kind at register 0 and
/// writing `u0`, through one table of two slots.
fn table_pipeline(
    device: &ID3D12Device,
    first: D3D12_DESCRIPTOR_RANGE_TYPE,
    source: &str,
) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let ranges = [first, D3D12_DESCRIPTOR_RANGE_TYPE_UAV].map(|kind| D3D12_DESCRIPTOR_RANGE1 {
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
    let code = compile(source);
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

/// A queue with a list to record into and a fence to wait with.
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

    /// Submits what `record` puts in a fresh list, without waiting.
    fn execute(&self, device: &ID3D12Device, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: plain D3D12 calls on objects that outlive them.
        unsafe {
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &self.allocator, None)
                .expect("a list");
            record(&list);
            list.Close().expect("closed");
            self.queue
                .ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        }
    }

    /// Waits for everything submitted so far.
    fn wait(&self) {
        let value = self.value.get() + 1;
        self.value.set(value);
        // SAFETY: plain D3D12 calls.
        unsafe {
            self.queue.Signal(&self.fence, value).expect("signalled");
            self.fence
                .SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())
                .expect("waited");
            assert_eq!(self.fence.GetCompletedValue(), value, "the work is done");
        }
    }
}

/// Records the copy pipeline's dispatch through the table at `table`.
fn dispatch(
    list: &ID3D12GraphicsCommandList,
    (root, pso): &(ID3D12RootSignature, ID3D12PipelineState),
    heap: &ID3D12DescriptorHeap,
    table: u64,
) {
    // SAFETY: an open list; the objects outlive its work.
    unsafe {
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: table });
        list.Dispatch(1, 1, 1);
    }
}

/// What a dispatch read through slot 0 when the view there was rewritten
/// while the dispatch was submitted but not yet run (held back behind
/// copies of 4 x 128 MiB), and what the next submission read.
fn rewritten_in_flight(device: &ID3D12Device, patched: bool) -> ([u32; 4], [u32; 4]) {
    let (a, b, dst) = (
        buffer(device, 256),
        buffer(device, 256),
        buffer(device, 256),
    );
    put(&a, &[10, 20, 30, 40]);
    put(&b, &[100, 200, 300, 400]);
    put(&dst, &[0; 4]);
    const BIG: u64 = 128 << 20;
    let (big0, big1) = (buffer(device, BIG), buffer(device, BIG));
    let (heap, cpu, gpu) = view_heap(device, 4, true, patched);
    let step = step(device);
    srv(device, &a, cpu);
    uav(device, &dst, cpu + step);
    let pipeline = copy_pipeline(device);
    let queue = Queue::new(device);
    queue.execute(device, |list| {
        // SAFETY: an open list; the buffers outlive its work.
        unsafe {
            for k in 0..4 {
                let (to, from) = if k % 2 == 0 {
                    (&big1, &big0)
                } else {
                    (&big0, &big1)
                };
                list.CopyBufferRegion(to, 0, from, 0, BIG);
            }
        }
        dispatch(list, &pipeline, &heap, gpu);
    });
    // The title's next frame: another view in the slot the work in flight
    // reads.
    srv(device, &b, cpu);
    queue.wait();
    let first = get(&dst);
    queue.execute(device, |list| dispatch(list, &pipeline, &heap, gpu));
    queue.wait();
    (first, get(&dst))
}

/// Work in flight reads the view its submission saw, not one written
/// after it; the next submission reads the new one. In place (no switch)
/// the work in flight reads the later view where the GPU is slower than
/// the CPU, as GTA's interiors did on the Metal route.
#[test]
fn a_view_written_while_work_runs_reaches_only_later_submissions() {
    let _one = SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let before = mangrove_d3d12::patches::PATCHED.load(std::sync::atomic::Ordering::Relaxed);
    let (first, next) = rewritten_in_flight(&device, true);
    assert_eq!(
        first,
        [11, 21, 31, 41],
        "the work in flight read the view of its submission"
    );
    assert_eq!(
        next,
        [101, 201, 301, 401],
        "the next submission read the new view"
    );
    let after = mangrove_d3d12::patches::PATCHED.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        after >= before + 3,
        "the views went in as patches: {before} -> {after}"
    );
    // For comparison, not asserted (it depends on timing): in place.
    let (first, next) = rewritten_in_flight(&device, false);
    eprintln!("in place, the work in flight read {first:?}, the next submission {next:?}");
}

/// A copy out of a slot written since the last submission takes the view
/// written there (Mangrove's tables made afresh copy title slots so), into
/// the same heap one by one and from a CPU-only heap in runs; the next
/// submission reads both.
#[test]
fn copies_out_of_slots_written_since_the_last_submission_take_their_views() {
    let _one = SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let (a, b, d0, d1, d2) = (
        buffer(&device, 256),
        buffer(&device, 256),
        buffer(&device, 256),
        buffer(&device, 256),
        buffer(&device, 256),
    );
    put(&a, &[10, 20, 30, 40]);
    put(&b, &[100, 200, 300, 400]);
    let (heap, cpu, gpu) = view_heap(&device, 16, true, true);
    let step = step(&device);
    let at = |i: usize| cpu + i * step;
    let table = |i: u64| gpu + i * step as u64;
    srv(&device, &a, at(0));
    uav(&device, &d0, at(1));
    let pipeline = copy_pipeline(&device);
    let queue = Queue::new(&device);
    queue.execute(&device, |list| dispatch(list, &pipeline, &heap, table(0)));
    queue.wait();
    assert_eq!(get(&d0), [11, 21, 31, 41]);
    // Slot 0 gets another view; slots 4-5 are copied from slots 0-1 one by
    // one (a heap's copy out of itself), with slot 5 then made d1's.
    srv(&device, &b, at(0));
    // SAFETY: slots of our heap.
    unsafe {
        device.CopyDescriptorsSimple(
            2,
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at(4) },
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at(0) },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    };
    uav(&device, &d1, at(5));
    // Slots 8 and 9 from a CPU-only heap in two runs of one (the batched
    // copy of a heap sync from its templates).
    let (_staging, staging, _) = view_heap(&device, 4, false, false);
    srv(&device, &b, staging + 2 * step);
    uav(&device, &d2, staging);
    let (dst, src) = (
        [at(8), at(9)].map(|ptr| D3D12_CPU_DESCRIPTOR_HANDLE { ptr }),
        [staging + 2 * step, staging].map(|ptr| D3D12_CPU_DESCRIPTOR_HANDLE { ptr }),
    );
    // SAFETY: slots of our heaps, ranges of one.
    unsafe {
        device.CopyDescriptors(
            2,
            dst.as_ptr(),
            None,
            2,
            src.as_ptr(),
            None,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    };
    queue.execute(&device, |list| {
        dispatch(list, &pipeline, &heap, table(4));
        dispatch(list, &pipeline, &heap, table(8));
    });
    queue.wait();
    assert_eq!(
        get(&d1),
        [101, 201, 301, 401],
        "the copy took the view written since"
    );
    assert_eq!(
        get(&d2),
        [101, 201, 301, 401],
        "the runs from the CPU-only heap landed"
    );
}

/// Slots written between two submissions land, more than one dispatch of
/// patches holds.
#[test]
fn thousands_of_slots_written_between_submissions_all_land() {
    let _one = SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let src = buffer(&device, 256);
    put(&src, &[7, 8, 9, 10]);
    const N: usize = 5000;
    let (heap, cpu, gpu) = view_heap(&device, N as u32, true, true);
    let step = step(&device);
    for i in 0..N {
        srv(&device, &src, cpu + i * step);
    }
    let probes = [0usize, 2045, 2047, 2049, 4093, 4095, 4997];
    let dsts: Vec<ID3D12Resource> = probes.iter().map(|_| buffer(&device, 256)).collect();
    for (&p, d) in probes.iter().zip(&dsts) {
        uav(&device, d, cpu + (p + 1) * step);
    }
    let pipeline = copy_pipeline(&device);
    let queue = Queue::new(&device);
    queue.execute(&device, |list| {
        for &p in &probes {
            dispatch(list, &pipeline, &heap, gpu + (p * step) as u64);
        }
    });
    queue.wait();
    for (p, d) in probes.iter().zip(&dsts) {
        assert_eq!(get(d), [8, 9, 10, 11], "through slot {p}");
    }
}

/// A translation queued ahead (`MangroveTranslateHeapAhead`, as Mangrove's
/// sync queues constants named whole with `MANGROVE_GPU_HEAPS=1`) runs at
/// the next submission's head, after the slots the CPU wrote; a copy out
/// of a slot it wrote, made by the CPU before the head, takes what it
/// wrote (on the GPU); other records are left to the CPU.
#[test]
fn translations_queued_ahead_run_at_the_head_and_copies_follow_them() {
    use mangrove_d3d12::heaps::{HeapRange, HeapRun, HeapTranslate, MODE_CONSTANTS_ONLY};
    let _one = SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let tag = u32::from_le_bytes(*b"vVIE");
    let constant = |address: u64, size: u32| {
        let payload = u64::from(size) << 47 | address;
        [
            tag,
            payload as u32,
            1 << 30 | (payload >> 32) as u32,
            0,
            0,
            0,
            0,
            0,
        ]
    };
    let (c, dst, other) = (
        buffer(&device, 4096),
        buffer(&device, 256),
        buffer(&device, 256),
    );
    put(&c, &[0; 1024]);
    // SAFETY: inside the mapped 4 KiB.
    unsafe {
        mapped(&c).add(0x100).cast::<[u32; 4]>().write([5, 6, 7, 8]);
        mapped(&c)
            .add(0x200)
            .cast::<[u32; 4]>()
            .write([50, 60, 70, 80]);
    }
    put(&other, &[1, 2, 3, 4]);
    let title = 0x3000_0000u64;
    let records = buffer(&device, 32 * 16);
    let slots = mapped(&records).cast::<[u32; 8]>();
    // SAFETY: slots of the mapped records.
    unsafe {
        for i in 0..16 {
            slots.add(i).write([0; 8]);
        }
        slots.add(0).write(constant(title + 0x100, 256));
        // A table entry's record: left to the CPU, which wrote slot 3.
        slots.add(3).write([tag, 0, 1, 0, 0, 0, 0, 0]);
    }
    let (heap, cpu, gpu) = view_heap(&device, 16, true, true);
    let step = step(&device);
    let at = |i: usize| cpu + i * step;
    let range = [HeapRange {
        start: title,
        end: title + 4096,
        gpu: va(&c),
        unused: 0,
    }];
    let queue_ahead = || {
        let desc = HeapTranslate {
            first: 0,
            count: 16,
            records: va(&records),
            record_stride: 32,
            tag,
            foreign: 1,
            run_max: 16,
            mode: MODE_CONSTANTS_ONLY,
            ..Default::default()
        };
        let runs = [HeapRun {
            first: 0,
            count: 16,
        }];
        // SAFETY: our heap, borrowed; the arrays are read in the call.
        let hr = unsafe {
            mangrove_d3d12::heaps::MangroveTranslateHeapAhead(
                heap.as_raw(),
                &desc,
                runs.as_ptr(),
                1,
                range.as_ptr(),
                1,
            )
        };
        assert!(hr.is_ok(), "queued: {hr:?}");
    };
    queue_ahead();
    uav(&device, &dst, at(1));
    srv(&device, &other, at(3));
    // Slots 4-5 copied from 0-1 before any submission: slot 0 is the
    // translation's, so the copy goes on the GPU behind it.
    // SAFETY: slots of our heap.
    unsafe {
        device.CopyDescriptorsSimple(
            2,
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at(4) },
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at(0) },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    };
    let constants = table_pipeline(&device, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, CONSTANTS);
    let copy = copy_pipeline(&device);
    let dst2 = buffer(&device, 256);
    uav(&device, &dst2, at(7));
    let queue = Queue::new(&device);
    // SAFETY: slots 6-7 as a table of the copy pipeline: 6 = slot 3's view.
    unsafe {
        device.CopyDescriptorsSimple(
            1,
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at(6) },
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at(3) },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    };
    queue.execute(&device, |list| {
        dispatch(list, &constants, &heap, gpu + 4 * step as u64);
        dispatch(list, &copy, &heap, gpu + 6 * step as u64);
    });
    queue.wait();
    assert_eq!(
        get(&dst),
        [6, 7, 8, 9],
        "the copy of the translated slot, behind it"
    );
    assert_eq!(
        get(&dst2),
        [2, 3, 4, 5],
        "the CPU's view of a table entry's slot, left by the translation"
    );
    // The title copies another record into slot 0; the next sync queues
    // its translation again.
    // SAFETY: a slot of the mapped records.
    unsafe { slots.add(0).write(constant(title + 0x200, 256)) };
    queue_ahead();
    queue.execute(&device, |list| dispatch(list, &constants, &heap, gpu));
    queue.wait();
    assert_eq!(get(&dst), [51, 61, 71, 81], "the new record's constants");
}
