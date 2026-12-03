use super::*;
use crate::backend::{HostCompute, HostExecution, HostGpu, HostGraphicsBindings, HostMemory};
use crate::compute::{Param, srv};

#[test]
fn heap_worker_limits_ready_backing_width_and_resumes_after_drain() {
    const CHILD: &str = "MANGROVE_TEST_HEAP_WORKER_WIDTH_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // The staging pool, queues, and retained descriptor heaps are process globals.
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "bindless::tests::worker_width::heap_worker_limits_ready_backing_width_and_resumes_after_drain",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("MANGROVE_FAULT_TRACKING", "1")
            .output()
            .expect("run worker backing width test in a child");
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{stdout}{stderr}"
        );
        print!("{stdout}{stderr}");
        return;
    }
    let Some(host) = crate::host::host() else {
        assert!(
            std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_none(),
            "heap worker budget acceptance requires a real D3D12 device"
        );
        eprintln!("skipped heap worker GPU sample: no D3D12 host");
        return;
    };
    let _mode = crate::host::ModeGuard::new(false, false);
    let worker = crate::heap_worker::EnableForTest::new();
    const HEAPS: usize = 14;
    const CAP: u64 = 192 << 20;
    const STRIDE: usize = 64;
    let null = std::ptr::null();
    let heap_desc: [u32; 8] = [0, 16, 1, 0, 0, 0, 0, 0];
    let heap_iid = crate::object::guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    let texture = [3u32, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, LINEAR, 0, 0];
    let pool = crate::watch::tests::pool(HEAPS);
    let pattern = |heap: usize| (17 + heap * 11) as u8;
    let mut title = Vec::new();
    for i in 0..HEAPS {
        let at = (pool + i * PAGE_BYTES) as u64;
        // SAFETY: one dedicated title page per heap.
        unsafe { (at as *mut u8).write_bytes(pattern(i), PAGE_BYTES) };
        let mut heap = null;
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &heap_iid, &mut heap),
            S_OK
        );
        let h = crate::descriptor::heap(heap);
        let host_heap = h.host().expect("host descriptor heap");
        let mut view = [0u32; 16];
        (view[0], view[1], view[2], view[5]) = (28, 4, 0x1688, 1);
        (view[10], view[11]) = (at as u32, (at >> 32) as u32);
        crate::descriptor::create_placed_srv(null, &texture, &view, h.start);
        assert!(!host_heap.kept(0), "worker texture starts unpublished");
        title.push(heap);
    }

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
    let (root, pipeline) = crate::compute::pipeline(SAMPLE, s!("heap_worker_width"), 0, params)
        .expect("texture sampling pipeline");
    let (out, mapped) = host
        .shared_buffer((HEAPS * STRIDE) as u64)
        .expect("sampled output");
    // SAFETY: write only to the dedicated mapped output before submission.
    unsafe { mapped.write_bytes(0xff, HEAPS * STRIDE) };
    // SAFETY: out is a live D3D12 buffer.
    let out_va = unsafe { out.GetGPUVirtualAddress() };

    let mut done = 0;
    let mut first = None;
    while done < HEAPS {
        for &heap in &title[done..] {
            worker.step_heap(crate::descriptor::heap(heap));
        }
        let (ready, charged, native) = crate::heap_worker::ready_widths_for_test();
        assert!(ready != 0 && ready <= HEAPS - done, "worker must progress");
        first.get_or_insert((ready, charged, native));
        eprintln!("worker batches={ready} charge={charged} D3D12 staging widths={native}");
        let list = host.new_list().expect("texture sampling command list");
        HostCompute::set_compute_root_signature(&list, &root);
        HostCompute::set_pipeline_state(&list, &pipeline);
        for (i, &heap) in title.iter().enumerate().skip(done).take(ready) {
            let heap = crate::descriptor::heap(heap).host().unwrap();
            HostExecution::set_descriptor_heaps(&list, &[&heap.heap]);
            HostGraphicsBindings::set_compute_descriptor_table(&list, 0, &heap.gpu(0));
            HostCompute::set_compute_uav(&list, 1, out_va + (i * STRIDE) as u64);
            HostCompute::dispatch(&list, 1, 1, 1);
        }
        list.keep(&out);
        list.close();
        // READY is drained and published by normal submission preparation.
        // No explicit defer_heap: that would start the asynchronous sweep
        // on top of the deterministic worker stepping in this fixture.
        host.execute(&[&list]);
        assert_eq!(crate::heap_worker::ready_widths_for_test(), (0, 0, 0));
        for (i, &heap) in title.iter().enumerate().skip(done).take(ready) {
            let heap = crate::descriptor::heap(heap).host().unwrap();
            assert!(heap.kept(0), "worker publishes slot {i}");
            // SAFETY: the synchronous GPU submission completed into this buffer.
            let words =
                unsafe { std::slice::from_raw_parts(mapped.add(i * STRIDE).cast::<u32>(), 4) };
            assert_eq!(words, &[u32::from(pattern(i)); 4], "sampled slot {i}");
        }
        done += ready;
    }
    // SAFETY: the device is live and was used for the completed submissions.
    unsafe { host.device.GetDeviceRemovedReason() }.expect("real D3D12 submissions completed");
    eprintln!("checked {done} actual staged descriptor textures on D3D12");
    for heap in title {
        crate::object::release_ref(heap);
    }
    crate::watch::tests::free(pool);

    let (count, charge, native) = first.unwrap();
    assert_eq!(
        charge, native,
        "ready admission must charge native staging capacity"
    );
    assert_eq!(
        native, CAP,
        "first prefix should fill the native byte budget"
    );
    assert_eq!(count, 12, "later slots must resume after the first drain");
}
