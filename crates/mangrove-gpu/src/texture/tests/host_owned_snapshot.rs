use super::*;
use crate::backend::{HostGpu, HostMemory};
use crate::compute::{Param, srv};
use crate::list::CopyLocation;
use crate::object::{HRESULT, S_OK, guid, slot};
use crate::resource::PlacedFootprint;

#[test]
fn host_copy_discards_untracked_comparison_bytes_without_reuploading() {
    const CHILD: &str = "MANGROVE_TEST_HOST_OWNED_SNAPSHOT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Isolate the submission staging pool and fault-tracking settings.
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "texture::tests::host_owned_snapshot::host_copy_discards_untracked_comparison_bytes_without_reuploading",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("MANGROVE_FAULT_TRACKING", "0")
            .env("MANGROVE_TEXTURE_ONCE_PER_FRAME", "0")
            .output()
            .expect("run host ownership fixture in a child");
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{stdout}{stderr}"
        );
        print!("{stdout}{stderr}");
        return;
    }
    let Some(host) = host() else {
        assert!(
            std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_none(),
            "host ownership acceptance requires a real D3D12 device"
        );
        eprintln!("skipped host ownership GPU readback: no D3D12 device");
        return;
    };
    let _mode = crate::host::ModeGuard::new(false, false);
    const WIDTH: u32 = 2048;
    const HEIGHT: u32 = 1024;
    const SIZE: usize = (WIDTH * HEIGHT * 4) as usize;
    let mut title = vec![0x27u8; SIZE];
    let (object, staging) = linear_rgba8_staging(title.as_mut_ptr() as usize, WIDTH, HEIGHT, 1)
        .expect("untracked staging state");
    assert!(staging.tracked.is_none());
    assert_eq!(staging.layout.size as usize, SIZE);
    let texture = crate::resource::host_copy(object).expect("real texture");
    let snapshot_capacity = || staging.last.lock().unwrap().read.capacity();
    let null = std::ptr::null();
    let allocator_iid = guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    );
    let mut allocator = null;
    assert_eq!(
        crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
        S_OK
    );
    let list_iid = guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    );
    let list = || {
        let mut out = null;
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut out),
            S_OK
        );
        out
    };
    let buffer = || {
        let mut out = null;
        let desc = [
            1u32,
            0,
            0,
            0,
            SIZE as u32,
            0,
            1,
            1 | 1 << 16,
            0,
            1,
            0,
            1,
            0,
            0,
        ];
        let properties = [1u32, 0, 0, 0, 0];
        let iid = guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        assert_eq!(
            crate::resource::create_committed(
                null,
                properties.as_ptr().cast(),
                0,
                desc.as_ptr().cast(),
                0,
                null.cast(),
                &iid,
                &mut out
            ),
            S_OK
        );
        let (data, len) = crate::resource::buffer_bytes(out).expect("title buffer");
        assert_eq!(len, SIZE as u64);
        (out, data)
    };
    let (output, observed) = buffer();
    let (replacement, source) = buffer();
    // SAFETY: the two title buffers each hold SIZE writable bytes.
    unsafe {
        source.write_bytes(0x4F, SIZE);
        observed.write_bytes(0xA1, SIZE);
    }
    let footprint = PlacedFootprint::new(0, 28, WIDTH, HEIGHT, WIDTH * 4);
    let tex = CopyLocation::whole(object);
    let destination = CopyLocation::placed(output, footprint);
    let new_source = CopyLocation::placed(replacement, footprint);
    type Copy = extern "system" fn(
        This,
        *const CopyLocation,
        u32,
        u32,
        u32,
        *const CopyLocation,
        *const [u32; 6],
    );
    let record = |out: &CopyLocation, from: &CopyLocation| {
        let list = list();
        slot::<Copy>(list, 0x80)(list, out, 0, 0, 0, from, null.cast());
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        list
    };
    let submit = |list| host.execute(&[crate::list::host_list(list).expect("real list")]);
    let verify = |expected| {
        // SAFETY: submitted and landed through the real texture-to-buffer path.
        let got = unsafe { std::slice::from_raw_parts(observed, SIZE) };
        assert!(
            got.iter().all(|&byte| byte == expected),
            "expected {expected:#04x}, first byte {:#04x}",
            got[0]
        );
    };

    let initial = record(&destination, &tex);
    submit(initial);
    verify(0x27);
    let before = snapshot_capacity();
    assert_eq!(before, SIZE);
    title.fill(0xE4);
    let late = record(&destination, &tex);
    let copying = record(&tex, &new_source);
    assert!(
        !texture
            .host_written
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    assert_eq!(
        snapshot_capacity(),
        before,
        "recording a copy preserves the earlier snapshot"
    );
    submit(copying);
    assert!(
        texture
            .host_written
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    let after = snapshot_capacity();
    assert!(Arc::ptr_eq(
        texture.staging.lock().unwrap().as_ref().unwrap(),
        &staging
    ));
    submit(late);
    verify(0x4F);
    let after_late = snapshot_capacity();
    worker_reads_host_pixels(host, &texture, title.as_ptr() as u64, WIDTH, HEIGHT);
    // SAFETY: a live D3D12 device used in the submitted lists.
    unsafe { host.device.GetDeviceRemovedReason() }.expect("completed real D3D12 copies");
    eprintln!(
        "untracked texture comparison bytes {before} -> {after} -> {after_late}; checked {SIZE} bytes per GPU readback"
    );
    for object in [
        initial,
        copying,
        late,
        allocator,
        object,
        output,
        replacement,
    ] {
        crate::object::release_ref(object);
    }
    assert_eq!(after, 0, "the host write retires the CPU comparison Vec");
    assert_eq!(
        after_late, 0,
        "a previously recorded read leaves it retired"
    );
    assert_eq!(
        snapshot_capacity(),
        0,
        "worker publication leaves it retired"
    );
}

/// The worker still needs to publish a placed view of a host-owned texture.
fn worker_reads_host_pixels(
    host: &crate::host::Host,
    copy: &Arc<crate::resource::HostTexture>,
    address: u64,
    width: u32,
    height: u32,
) {
    let worker = crate::heap_worker::EnableForTest::new();
    let null = std::ptr::null();
    let heap_desc: [u32; 8] = [0, 16, 1, 0, 0, 0, 0, 0];
    let iid = guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    let mut heap = null;
    assert_eq!(
        crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
        S_OK
    );
    let title = crate::descriptor::heap(heap);
    let shader_heap = title.host().expect("host descriptor heap");
    let placed = [
        3u32,
        0,
        0,
        0,
        width,
        0,
        height,
        1 | 1 << 16,
        28,
        1,
        0,
        0x100,
        0,
        0,
    ];
    let mut view = [0u32; 16];
    (view[0], view[1], view[2], view[5]) = (28, 4, 0x1688, 1);
    (view[10], view[11]) = (address as u32, (address >> 32) as u32);
    crate::descriptor::create_placed_srv(null, &placed, &view, title.start);
    assert!(!shader_heap.kept(0), "slot starts unpublished");
    worker.step_heap(title);
    assert!(
        crate::heap_worker::has_ready(),
        "host-owned view is ready to publish"
    );

    const SAMPLE: &str = r#"
Texture2D<float4> tex : register(t0);
RWByteAddressBuffer dest : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dest.Store(4 * id.x, (uint)round(tex.Load(int3(id.x, 0, 0)).x * 255.0));
}
"#;
    let params = &[
        Param::Table(&[srv(0, 1).volatile()]),
        Param::Uav { register: 0 },
    ];
    let (root, pipeline) =
        crate::compute::pipeline(SAMPLE, windows::core::s!("host_owned_snapshot"), 0, params)
            .expect("descriptor sampling pipeline");
    let (out, mapped) = host.shared_buffer(64).expect("sampled output");
    let list = host.new_list().expect("sampling command list");
    // SAFETY: this open list uses live resources and an aligned mapped buffer.
    unsafe {
        mapped.write_bytes(0xff, 64);
        if let Some(barrier) = list.move_texture(
            copy,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32,
        ) {
            list.list.ResourceBarrier(&[barrier]);
        }
        list.list.SetComputeRootSignature(&root);
        list.list.SetPipelineState(&pipeline);
        list.list
            .SetDescriptorHeaps(&[Some(shader_heap.heap.clone())]);
        list.list
            .SetComputeRootDescriptorTable(0, shader_heap.gpu(0));
        list.list
            .SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
        list.list.Dispatch(1, 1, 1);
    }
    list.keep(&out);
    list.close();
    host.execute(&[&list]);
    assert!(
        shader_heap.kept(0),
        "the worker published the host-owned texture"
    );
    // SAFETY: the GPU submission completed to the mapped output.
    let sampled = unsafe { std::slice::from_raw_parts(mapped.cast::<u32>(), 4) };
    assert_eq!(sampled, &[0x4F; 4]);
    crate::object::release_ref(heap);
}

#[test]
fn retirement_while_parallel_compare_owns_the_bytes_does_not_restore_them() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let size = COMPARE_PART + 1;
    let state = Mutex::new(Last {
        read: vec![0; size],
        valid: true,
        ..Last::default()
    });
    let retired = std::sync::atomic::AtomicBool::new(false);
    let guarded = state.lock().unwrap();
    let read = |_, bytes: &mut [u8]| {
        if !retired.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let mut last = state.lock().unwrap();
            assert!(last.comparing && last.read.is_empty());
            assert!(last.retire_snapshot().is_empty());
        }
        bytes.fill(0x37);
        true
    };
    let (last, changes) = read_changed_in_parts(&state, guarded, size, &pool, read);
    assert!(retired.load(std::sync::atomic::Ordering::Relaxed));
    assert!(last.snapshot_retired && !last.comparing && !last.valid);
    assert_eq!(last.read.capacity(), 0);
    assert_eq!(changes, Some(Vec::new()));
}
