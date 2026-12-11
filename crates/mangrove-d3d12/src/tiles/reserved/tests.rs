//! Reserved buffers against a stub of mangrovemsc's tiles calls: how D3D12's
//! regions and ranges become Metal's ops, and where a mapping goes among
//! the command buffers of our queue. (Under Wine; the tests that encode
//! need winemetal, and skip without it unless `MANGROVE_TEST_NO_SKIP=1`.)

use super::*;

thread_local! {
    /// [`api`] on this test's thread.
    pub(crate) static TEST_API: std::cell::Cell<Option<&'static dyn Api>> = const { std::cell::Cell::new(None) };
    /// [`super::cpu_wait`] on this test's thread.
    pub(crate) static TEST_CPU_WAIT: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// A heap the tests map tiles of: a Metal heap's handle (none behind it)
/// and its tiles.
#[implement(ID3D12Heap)]
pub(crate) struct FakeHeap {
    pub metal: Handle,
    pub tiles: u32,
}

impl ID3D12Heap_Impl for FakeHeap_Impl {
    fn GetDesc(&self) -> D3D12_HEAP_DESC {
        D3D12_HEAP_DESC {
            SizeInBytes: u64::from(self.tiles) * TILE,
            ..Default::default()
        }
    }
}

impl ID3D12Pageable_Impl for FakeHeap_Impl {}

impl ID3D12DeviceChild_Impl for FakeHeap_Impl {
    fn GetDevice(
        &self,
        _riid: *const windows_core::GUID,
        _ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        Err(E_NOTIMPL.into())
    }
}

impl ID3D12Object_Impl for FakeHeap_Impl {
    fn GetPrivateData(
        &self,
        _guid: *const windows_core::GUID,
        _pdatasize: *mut u32,
        _pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        _guid: *const windows_core::GUID,
        _datasize: u32,
        _pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateDataInterface(
        &self,
        _guid: *const windows_core::GUID,
        _pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        Err(E_NOTIMPL.into())
    }
    fn SetName(&self, _name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

/// A call the stub saw.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    Create(u64),
    Release(Handle),
    Signal(Handle, u64),
    Wait(Handle, u64),
    /// A wait on the CPU for the value.
    WaitCpu(u64),
    Map {
        buffer: Handle,
        ops: Vec<Op>,
        unmaps: Vec<Unmap>,
        after: u64,
        signal: u64,
        /// Command buffers committed on our queue by then.
        committed: u64,
    },
}

/// mangrovemsc's tiles calls as a list of what was asked: a sparse buffer
/// is a plain shared buffer, and nothing is mapped.
#[derive(Default)]
pub(super) struct Stub {
    calls: Mutex<Vec<Call>>,
}

impl Stub {
    pub(super) fn new() -> &'static Stub {
        Box::leak(Box::default())
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    fn clear(&self) {
        self.calls.lock().unwrap().clear();
    }
}

impl Api for Stub {
    fn buffer_create(&self, gpu: &Gpu, len: u64) -> Result<Sparse, String> {
        self.calls.lock().unwrap().push(Call::Create(len));
        let (buffer, va, _) = gpu
            .wm
            .new_buffer(gpu.device, len, mangrove_metal::STORAGE_SHARED)
            .ok_or("no buffer")?;
        Ok(Sparse {
            buffer,
            gpu: va,
            len,
        })
    }
    fn buffer_release(&self, gpu: &Gpu, buffer: &Sparse) {
        self.calls
            .lock()
            .unwrap()
            .push(Call::Release(buffer.buffer));
        // SAFETY: the stub's buffer, released once.
        unsafe { (gpu.wm.NSObject_release)(buffer.buffer) };
    }
    fn signal(&self, cmdbuf: Handle, value: u64) -> Result<(), String> {
        self.calls.lock().unwrap().push(Call::Signal(cmdbuf, value));
        Ok(())
    }
    fn wait(&self, cmdbuf: Handle, value: u64) -> Result<(), String> {
        self.calls.lock().unwrap().push(Call::Wait(cmdbuf, value));
        Ok(())
    }
    fn map(
        &self,
        queue: Handle,
        buffer: Handle,
        ops: &[Op],
        unmap: &[Unmap],
        after: u64,
        signal: u64,
    ) -> Result<(), String> {
        assert_eq!(Some(queue), gpu().map(|g| g.queue), "our queue's mappings");
        self.calls.lock().unwrap().push(Call::Map {
            buffer,
            ops: ops.to_vec(),
            unmaps: unmap.to_vec(),
            after,
            signal,
            committed: submit::committed_seq(),
        });
        Ok(())
    }
    fn reached(&self, _queue: Handle) -> u64 {
        u64::MAX
    }
    fn wait_cpu(&self, _queue: Handle, value: u64, _timeout_ms: u64) -> bool {
        self.calls.lock().unwrap().push(Call::WaitCpu(value));
        true
    }
}

fn map(offset: u32, count: u32) -> Range {
    Range::Map { offset, count }
}

#[test]
fn ranges_take_their_tiles_across_regions_in_order() {
    // D3D11's complex example: regions of 4, 3 and 4 tiles; ranges of 3
    // mapped, 2 skipped, 2 null, 2 onto one tile, 2 mapped.
    let regions = [(0, 4), (10, 3), (20, 4)];
    let ranges = [
        map(5, 3),
        Range::Skip(2),
        Range::Null(2),
        Range::Reuse {
            offset: 7,
            count: 2,
        },
        map(0, 2),
    ];
    let got: Vec<(u32, Change)> = assign(&regions, &ranges, 64, 16).into_iter().collect();
    use Change::*;
    assert_eq!(
        got,
        vec![
            (0, Map(5)),
            (1, Map(6)),
            (2, Map(7)),
            // 3 and 10 skipped
            (11, Null),
            (12, Null),
            (20, Map(7)),
            (21, Map(7)),
            (22, Map(0)),
            (23, Map(1)),
        ]
    );
}

#[test]
fn tiles_past_the_buffer_or_the_heap_are_left() {
    // A region past the buffer's 4 tiles, a heap tile past the heap's 3.
    let got: Vec<(u32, Change)> = assign(&[(2, 4)], &[map(0, 4)], 4, 3).into_iter().collect();
    assert_eq!(got, vec![(2, Change::Map(0)), (3, Change::Map(1))]);
    let got: Vec<(u32, Change)> = assign(&[(0, 4)], &[map(1, 4)], 4, 3).into_iter().collect();
    assert_eq!(got, vec![(0, Change::Map(1)), (1, Change::Map(2))]);
    // Ranges run out before the regions do: the rest is left.
    let got = assign(&[(0, 4)], &[map(0, 2)], 4, 8);
    assert_eq!(got.len(), 2);
    // A later region over an earlier one wins.
    let got: Vec<(u32, Change)> = assign(&[(0, 2), (1, 1)], &[map(4, 2), Range::Null(1)], 4, 8)
        .into_iter()
        .collect();
    assert_eq!(got, vec![(0, Change::Map(4)), (1, Change::Null)]);
}

#[test]
fn missing_arrays_take_d3d12s_defaults() {
    // SAFETY: null arrays, and arrays of the count passed.
    unsafe {
        // Neither coordinates nor sizes: the whole buffer.
        assert_eq!(
            regions(1, std::ptr::null(), std::ptr::null(), 9),
            vec![(0, 9)]
        );
        // Coordinates without sizes: a tile at each.
        let starts = [
            D3D12_TILED_RESOURCE_COORDINATE {
                X: 3,
                ..Default::default()
            },
            D3D12_TILED_RESOURCE_COORDINATE {
                X: 7,
                ..Default::default()
            },
        ];
        assert_eq!(
            regions(2, starts.as_ptr(), std::ptr::null(), 9),
            vec![(3, 1), (7, 1)]
        );
        // A box of a buffer: its width.
        let sizes = [D3D12_TILE_REGION_SIZE {
            NumTiles: 0,
            UseBox: true.into(),
            Width: 5,
            Height: 1,
            Depth: 1,
        }];
        assert_eq!(regions(1, starts.as_ptr(), sizes.as_ptr(), 9), vec![(3, 5)]);
        // One range without a count takes every tile; without flags it
        // maps, without offsets from tile 0.
        assert_eq!(
            ranges(1, std::ptr::null(), std::ptr::null(), std::ptr::null(), 9),
            vec![map(0, 9)]
        );
        let flags = [
            D3D12_TILE_RANGE_FLAG_NULL,
            D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE,
        ];
        let offsets = [4, 6];
        assert_eq!(
            ranges(2, flags.as_ptr(), offsets.as_ptr(), std::ptr::null(), 9),
            vec![
                Range::Null(1),
                Range::Reuse {
                    offset: 6,
                    count: 1
                }
            ]
        );
    }
}

#[test]
fn ops_take_runs_of_one_heap_in_one() {
    let (a, b) = (0xa000, 0xb000);
    let changed = [
        (0, Some((a, 4))),
        (1, Some((a, 5))),
        (2, Some((a, 5))),
        (3, Some((b, 6))),
        (5, Some((b, 7))),
        (6, None),
        (7, None),
        (9, None),
    ];
    let (ops, unmaps) = ops(&changed);
    let op = |buffer_page, heap, heap_page, count| Op {
        buffer_page,
        heap,
        heap_page,
        count,
    };
    assert_eq!(
        ops,
        vec![
            op(0, a, 4, 2),
            op(2, a, 5, 1),
            op(3, b, 6, 1),
            op(5, b, 7, 1)
        ]
    );
    assert_eq!(
        unmaps,
        vec![
            Unmap {
                buffer_page: 6,
                count: 2
            },
            Unmap {
                buffer_page: 9,
                count: 1
            }
        ]
    );
}

/// Our device with the tiles on and `stub` as mangrovemsc's calls on this
/// thread, or `None` without winemetal.
fn device(stub: &'static Stub) -> Option<ID3D12Device> {
    super::super::TEST_ON.with(|c| c.set(Some(true)));
    TEST_API.with(|c| c.set(Some(stub)));
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        crate::D3D12CreateDevice(
            std::ptr::null_mut(),
            windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
    };
    if hr.is_err() || out.is_null() {
        assert!(
            std::env::var("MANGROVE_TEST_NO_SKIP").is_err(),
            "no Metal device"
        );
        eprintln!("no Metal device (winemetal not installed): skipped");
        return None;
    }
    // SAFETY: on success `out` is an ID3D12Device we own.
    Some(unsafe { ID3D12Device::from_raw(out) })
}

fn buffer_desc(len: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn reserved(device: &ID3D12Device, len: u64) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe {
        device
            .CreateReservedResource(&buffer_desc(len), D3D12_RESOURCE_STATE_COMMON, None, &mut r)
            .expect("a reserved buffer");
    }
    r.expect("a reserved buffer")
}

/// Maps `count` tiles of `r` from `at` on onto `heap`'s from `offset` on.
fn update(
    queue: &ID3D12CommandQueue,
    r: &ID3D12Resource,
    at: u32,
    heap: &ID3D12Heap,
    offset: u32,
    count: u32,
) {
    update_with(
        queue,
        r,
        at,
        heap,
        offset,
        count,
        D3D12_TILE_MAPPING_FLAG_NONE,
    );
}

/// [`update`] with the call's `flags`.
fn update_with(
    queue: &ID3D12CommandQueue,
    r: &ID3D12Resource,
    at: u32,
    heap: &ID3D12Heap,
    offset: u32,
    count: u32,
    flags: D3D12_TILE_MAPPING_FLAGS,
) {
    let start = D3D12_TILED_RESOURCE_COORDINATE {
        X: at,
        ..Default::default()
    };
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: count,
        ..Default::default()
    };
    // SAFETY: arrays of one on this stack.
    unsafe {
        queue.UpdateTileMappings(
            r,
            1,
            Some(&start),
            Some(&size),
            heap,
            1,
            None,
            Some(&offset),
            Some(&count),
            flags,
        );
    }
}

/// A committed buffer of `len` bytes in the default heap.
fn committed(device: &ID3D12Device, len: u64) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe {
        device
            .CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(len),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .unwrap();
    }
    r.unwrap()
}

/// The tests that count our queue's command buffers, one at a time and
/// apart from every other test that submits work.
fn gpu_tests() -> std::sync::MutexGuard<'static, ()> {
    super::super::one_queue_test()
}

/// A list that copies `len` bytes between two buffers, executed on `queue`.
fn execute_copy(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    dst: &ID3D12Resource,
    src: &ID3D12Resource,
    len: u64,
) {
    // SAFETY: plain D3D12 calls on objects that outlive them.
    unsafe {
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .unwrap();
        list.CopyBufferRegion(dst, 0, src, 0, len);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
    }
}

#[test]
fn a_mapping_is_a_submission_of_its_own_where_it_was_made() {
    let _one = gpu_tests();
    let stub = Stub::new();
    let Some(device) = device(stub) else { return };
    // SAFETY: plain D3D12 calls.
    let queue: ID3D12CommandQueue =
        unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let metal = 0x4ea9_0000;
    let heap: ID3D12Heap = FakeHeap { metal, tiles: 8 }.into();
    let r = reserved(&device, 4 * TILE - 100);
    let (sparse, va) = {
        let ours = reserved_of(Some(&r)).expect("ours");
        (ours.sparse.buffer, ours.sparse.gpu)
    };
    assert_eq!(stub.calls(), vec![Call::Create(4 * TILE)]);
    // SAFETY: a live resource.
    assert_eq!(unsafe { r.GetGPUVirtualAddress() }, va);
    assert_eq!(
        buffer_at(va + 3 * TILE),
        Some(sparse),
        "views by address find it"
    );
    let mut p = std::ptr::null_mut();
    // SAFETY: an out-pointer on this stack.
    let mapped = unsafe { r.Map(0, None, Some(&mut p)) };
    assert!(mapped.is_err(), "no CPU address");

    // Tiling: one subresource of four 64 KiB tiles.
    let (mut total, mut packed, mut shape, mut n, mut sub) = (
        0u32,
        D3D12_PACKED_MIP_INFO::default(),
        D3D12_TILE_SHAPE::default(),
        4u32,
        [D3D12_SUBRESOURCE_TILING::default(); 4],
    );
    // SAFETY: outputs on this stack, `n` tilings.
    unsafe {
        device.GetResourceTiling(
            &r,
            Some(&mut total),
            Some(&mut packed),
            Some(&mut shape),
            Some(&mut n),
            0,
            sub.as_mut_ptr(),
        );
    }
    assert_eq!(
        (total, n, shape.WidthInTexels, shape.HeightInTexels),
        (4, 1, 65536, 1)
    );
    assert_eq!(
        (
            sub[0].WidthInTiles,
            sub[0].HeightInTiles,
            sub[0].DepthInTiles
        ),
        (4, 1, 1)
    );
    assert_eq!(packed.NumPackedMips, 0);

    // Work before, the mapping, work after: the mapping's command buffer
    // is committed after the work before and before the work after, and
    // waits for `after`, which it signals itself, before the mapping.
    let a = committed(&device, 1 << 20);
    let b = committed(&device, 1 << 20);
    stub.clear();
    execute_copy(&device, &queue, &a, &b, 1 << 20);
    let before = submit::committed_seq();
    update(&queue, &r, 0, &heap, 2, 3);
    let after_mapping = submit::committed_seq();
    execute_copy(&device, &queue, &b, &a, 1 << 20);
    assert!(submit::committed_seq() > after_mapping);
    let calls = stub.calls();
    let [
        Call::Signal(cb, after),
        Call::Map {
            buffer,
            ops,
            unmaps,
            after: map_after,
            signal,
            committed,
        },
        Call::Wait(cb2, waited),
    ] = calls.as_slice()
    else {
        panic!("a signal, the mapping and a wait: {calls:?}");
    };
    assert_eq!(cb, cb2, "one command buffer signals and waits");
    assert_eq!((map_after, waited), (after, signal));
    assert!(after < signal);
    assert_eq!(*buffer, sparse);
    assert_eq!(
        *committed, before,
        "encoded after all work before it was committed"
    );
    assert_eq!(
        after_mapping,
        before + 1,
        "committed before the call returned, alone"
    );
    assert_eq!(
        ops,
        &vec![Op {
            buffer_page: 0,
            heap: metal,
            heap_page: 2,
            count: 3
        }]
    );
    assert!(unmaps.is_empty());

    // The same again changes nothing: nothing is submitted.
    stub.clear();
    update(&queue, &r, 0, &heap, 2, 3);
    assert_eq!(stub.calls(), vec![]);

    // Only what changes is mapped; a null range unmaps.
    update(&queue, &r, 1, &heap, 3, 3);
    let calls = stub.calls();
    let Call::Map {
        ops, after: next, ..
    } = &calls[1]
    else {
        panic!("{calls:?}")
    };
    assert!(*next > *signal, "values only grow");
    assert_eq!(
        ops,
        &vec![Op {
            buffer_page: 3,
            heap: metal,
            heap_page: 5,
            count: 1
        }]
    );
    stub.clear();
    let null = D3D12_TILE_RANGE_FLAG_NULL;
    let start = D3D12_TILED_RESOURCE_COORDINATE::default();
    // SAFETY: arrays of one on this stack; no heap for a null range.
    unsafe {
        queue.UpdateTileMappings(
            &r,
            1,
            Some(&start),
            None,
            None::<&ID3D12Heap>,
            1,
            Some(&null),
            None,
            Some(&1),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    let calls = stub.calls();
    let Call::Map { ops, unmaps, .. } = &calls[1] else {
        panic!("{calls:?}")
    };
    assert!(ops.is_empty());
    assert_eq!(
        unmaps,
        &vec![Unmap {
            buffer_page: 0,
            count: 1
        }]
    );

    // Fresh tiles, vouched for (`NO_HAZARD`): no wait for the work before,
    // the work after still waits for the mapping.
    let fresh = reserved(&device, 2 * TILE);
    stub.clear();
    update_with(
        &queue,
        &fresh,
        0,
        &heap,
        6,
        2,
        D3D12_TILE_MAPPING_FLAG_NO_HAZARD,
    );
    let calls = stub.calls();
    let [
        Call::Map {
            after: 0, signal, ..
        },
        Call::Wait(_, waited),
    ] = calls.as_slice()
    else {
        panic!("the mapping unordered against the work before, then a wait: {calls:?}");
    };
    assert_eq!(waited, signal);
    drop(fresh);

    // The same waited for on the CPU (`MANGROVE_D3D12_TILES_CPU_WAIT=1`): no
    // command buffer of ours, the mapping and a wait for its value here; a
    // mapping that waits for the work before it goes as before.
    TEST_CPU_WAIT.with(|c| c.set(Some(1)));
    let fresh = reserved(&device, 2 * TILE);
    stub.clear();
    let committed = submit::committed_seq();
    update_with(
        &queue,
        &fresh,
        0,
        &heap,
        6,
        2,
        D3D12_TILE_MAPPING_FLAG_NO_HAZARD,
    );
    let calls = stub.calls();
    let [
        Call::Map {
            after: 0, signal, ..
        },
        Call::WaitCpu(waited),
    ] = calls.as_slice()
    else {
        panic!("the mapping, then a wait on the CPU: {calls:?}");
    };
    assert_eq!(waited, signal);
    assert_eq!(submit::committed_seq(), committed, "no command buffer");
    stub.clear();
    update(&queue, &fresh, 0, &heap, 3, 2);
    let calls = stub.calls();
    assert!(
        matches!(
            calls.as_slice(),
            [Call::Signal(..), Call::Map { .. }, Call::Wait(..)]
        ),
        "{calls:?}"
    );
    // With 2, a mapping that waits for the work before it too: that work
    // is waited for here (none is in flight), then it maps as the other.
    TEST_CPU_WAIT.with(|c| c.set(Some(2)));
    stub.clear();
    let committed = submit::committed_seq();
    update(&queue, &fresh, 0, &heap, 5, 2);
    let calls = stub.calls();
    let [
        Call::Map {
            after: 0, signal, ..
        },
        Call::WaitCpu(waited),
    ] = calls.as_slice()
    else {
        panic!("the mapping, then a wait on the CPU: {calls:?}");
    };
    assert_eq!(waited, signal);
    assert_eq!(submit::committed_seq(), committed, "no command buffer");
    TEST_CPU_WAIT.with(|c| c.set(None));
    drop(fresh);

    // Copied mappings: what `r` shows now (tiles 1..4 onto 3, 4, 5).
    let r2 = reserved(&device, 8 * TILE);
    stub.clear();
    let dst = D3D12_TILED_RESOURCE_COORDINATE {
        X: 4,
        ..Default::default()
    };
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: 4,
        ..Default::default()
    };
    // SAFETY: coordinates and a size on this stack.
    unsafe { queue.CopyTileMappings(&r2, &dst, &r, &start, &size, D3D12_TILE_MAPPING_FLAG_NONE) };
    let calls = stub.calls();
    let Call::Map {
        buffer,
        ops,
        unmaps,
        ..
    } = &calls[1]
    else {
        panic!("{calls:?}")
    };
    assert_eq!(*buffer, reserved_of(Some(&r2)).unwrap().sparse.buffer);
    assert_eq!(
        ops,
        &vec![Op {
            buffer_page: 5,
            heap: metal,
            heap_page: 3,
            count: 3
        }]
    );
    assert!(unmaps.is_empty(), "a tile never mapped stays as it is");

    // Released: out of the buffers, its sparse buffer let go.
    stub.clear();
    drop(r);
    assert_eq!(stub.calls(), vec![Call::Release(sparse)]);
    assert_eq!(buffer_at(va), None);
    super::super::TEST_ON.with(|c| c.set(None));
    TEST_API.with(|c| c.set(None));
}

#[test]
fn values_grow_in_the_order_mappings_are_submitted_from_many_threads() {
    let _one = gpu_tests();
    let stub = Stub::new();
    let Some(device) = device(stub) else { return };
    // SAFETY: plain D3D12 calls.
    let queue: ID3D12CommandQueue =
        unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
    let heap: ID3D12Heap = FakeHeap {
        metal: 0x4ea9_1000,
        tiles: 64,
    }
    .into();
    let buffers: Vec<ID3D12Resource> = (0..4).map(|_| reserved(&device, 64 * TILE)).collect();
    stub.clear();
    std::thread::scope(|s| {
        for r in &buffers {
            let (queue, heap) = (queue.clone(), heap.clone());
            s.spawn(move || {
                super::super::TEST_ON.with(|c| c.set(Some(true)));
                for k in 0..50u32 {
                    update(&queue, r, k % 64, &heap, (k * 7) % 64, 1);
                }
            });
        }
    });
    let calls = stub.calls();
    let mut last = 0;
    let mut maps = 0;
    for w in calls.windows(3) {
        if let [
            Call::Signal(c, a),
            Call::Map { after, signal, .. },
            Call::Wait(c2, s),
        ] = w
        {
            assert_eq!((c, a, s), (c2, after, signal));
            assert!(*a > last && a < s, "after {a} following {last}");
            last = *s;
            maps += 1;
        }
    }
    assert_eq!(maps, 200);
    assert_eq!(
        calls.len(),
        600,
        "signal, map and wait, one mapping after another"
    );
    super::super::TEST_ON.with(|c| c.set(None));
    TEST_API.with(|c| c.set(None));
}
