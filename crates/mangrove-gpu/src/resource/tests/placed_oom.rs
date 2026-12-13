use super::*;
use crate::backend::{HostGpu, HostMemory};
use crate::compute::{Param, srv};
use crate::object::guid;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;

#[test]
fn cached_placed_texture_recovers_from_out_of_memory() {
    const CHILD: &str = "MANGROVE_TEST_PLACED_TEXTURE_OOM_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "resource::tests::placed_oom::cached_placed_texture_recovers_from_out_of_memory",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("MANGROVE_HEAP_WORKER", "0")
            .env("MANGROVE_FAULT_TRACKING", "1")
            .output()
            .expect("run placed texture allocation fixture in a child");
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
            "recovered placed texture acceptance requires D3D12"
        );
        eprintln!("skipped placed texture allocation fixture: no D3D12 device");
        return;
    };
    let _mode = crate::host::ModeGuard::new(false, false);
    let page = crate::watch::PAGE;
    let memory = crate::watch::tests::pool(3);
    // SAFETY: three dedicated runtime title pages in this process.
    unsafe {
        (memory as *mut u8).write_bytes(0x19, page);
        ((memory + page) as *mut u8).write_bytes(0x27, page);
        ((memory + 2 * page) as *mut u8).write_bytes(0x63, page);
    }
    let desc = [3u32, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
    let initial = texture_at(memory as u64, &desc).expect("good control texture");
    sample_placed(host, initial, memory as u64, &desc, 0x19, None);
    eprintln!("control sampled the good placed texture on D3D12");

    let permanent = (memory + page) as u64;
    TEST_HOST_TEXTURE_ATTEMPTS.set(0);
    TEST_HOST_TEXTURE_CLOCK.set(Some(1000));
    TEST_HOST_TEXTURE_ERROR.set(Some(E_INVALIDARG));
    assert!(texture_at(permanent, &desc).is_none());
    let permanent_object = texture_at(permanent, &desc).expect("cached title wrapper");
    TEST_HOST_TEXTURE_CLOCK.set(Some(20_000));
    for _ in 0..32 {
        assert!(host_copy(permanent_object).is_none());
    }
    assert_eq!(
        TEST_HOST_TEXTURE_ATTEMPTS.get(),
        1,
        "a definitive native error stays cached"
    );

    let temporary = (memory + 2 * page) as u64;
    TEST_HOST_TEXTURE_ATTEMPTS.set(0);
    TEST_HOST_TEXTURE_CLOCK.set(Some(30_000));
    TEST_HOST_TEXTURE_ERROR.set(Some(E_OUTOFMEMORY));
    assert!(texture_at(temporary, &desc).is_none());
    let pending = texture_at(temporary, &desc).expect("cached title wrapper");
    for _ in 0..32 {
        assert!(host_copy(pending).is_none());
    }
    assert_eq!(
        TEST_HOST_TEXTURE_ATTEMPTS.get(),
        1,
        "requests during cooldown skip creation"
    );

    TEST_HOST_TEXTURE_CLOCK.set(Some(31_000));
    TEST_HOST_TEXTURE_ERROR.set(Some(E_OUTOFMEMORY));
    TEST_HOST_TEXTURE_DURING_CREATE.set(Some(Box::new(move || {
        // Keep this attempt in progress past a normal cooldown, with no
        // actual sleeping or pressure. Competing checks must do no work.
        TEST_HOST_TEXTURE_CLOCK.set(Some(31_600));
        assert!(matches!(
            *resource(pending).host.lock().unwrap(),
            HostTextureState::Retrying
        ));
        for _ in 0..32 {
            assert!(host_copy(pending).is_none());
        }
        assert_eq!(TEST_HOST_TEXTURE_ATTEMPTS.get(), 2);
    })));
    assert!(host_copy(pending).is_none());
    eprintln!(
        "attempts after explicit OOM and clock advance={}",
        TEST_HOST_TEXTURE_ATTEMPTS.get()
    );
    assert_eq!(
        TEST_HOST_TEXTURE_ATTEMPTS.get(),
        2,
        "a transient failure starts a new attempt"
    );
    for _ in 0..32 {
        assert!(host_copy(pending).is_none());
    }
    assert_eq!(
        TEST_HOST_TEXTURE_ATTEMPTS.get(),
        2,
        "repeated OOM backs off again"
    );

    sample_placed(host, pending, temporary, &desc, 0x63, Some(32_000));
    let recovered = made_copy(pending).expect("the draw's placed lookup allocates a real texture");
    assert_eq!(texture_at(temporary, &desc), Some(pending));
    assert!(Arc::ptr_eq(&host_copy(pending).unwrap(), &recovered));
    assert_eq!(TEST_HOST_TEXTURE_ATTEMPTS.get(), 3);
    // SAFETY: a live D3D12 device used by the strict control and recovery draws.
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("sampled the recovered texture using D3D12");
    eprintln!(
        "permanent attempts=1; OOM attempts=3; cached slot read back 4 exact recovered texels"
    );
    crate::watch::tests::free(memory);
}

fn sample_placed(
    host: &crate::host::Host,
    object: This,
    address: u64,
    desc: &[u32; 14],
    expected: u32,
    retry_at: Option<u64>,
) {
    let null = std::ptr::null();
    let heap_desc: [u32; 8] = [0, 16, 1, 0, 0, 0, 0, 0];
    let heap_iid = guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    let mut heap = null;
    assert_eq!(
        crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &heap_iid, &mut heap),
        S_OK
    );
    let title_heap = crate::descriptor::heap(heap);
    let heap_gpu = title_heap.host().expect("host descriptor heap");
    let mut view = [0u32; 16];
    (view[0], view[1], view[2], view[5]) = (28, 4, 0x1688, 1);
    (view[10], view[11]) = (address as u32, (address >> 32) as u32);
    crate::descriptor::create_placed_srv(null, desc, &view, title_heap.start);
    if let Some(retry_at) = retry_at {
        let _ = heap_gpu.mirror(0, title_heap.start, true);
        assert!(
            !heap_gpu.kept(0),
            "the same table slot is null during cooldown"
        );
        assert_eq!(TEST_HOST_TEXTURE_ATTEMPTS.get(), 2);
        TEST_HOST_TEXTURE_CLOCK.set(Some(retry_at));
    }
    assert!(heap_gpu.mirror(0, title_heap.start, true).is_some());
    assert!(
        heap_gpu.kept(0),
        "a real placed descriptor was materialized"
    );
    let copy = made_copy(object).expect("descriptor lookup created the host resource");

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
        crate::compute::pipeline(SAMPLE, windows::core::s!("placed_oom"), 0, params)
            .expect("texture sample pipeline");
    let (out, data) = host.shared_buffer(64).expect("GPU output");
    let list = host.new_list().expect("sampling command list");
    crate::texture::upload(&list, object, &copy.texture);
    // SAFETY: this open list references live D3D12 objects and an aligned GPU address.
    unsafe {
        data.write_bytes(0xff, 64);
        if let Some(barrier) = list.move_texture(
            &copy,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32,
        ) {
            list.list.ResourceBarrier(&[barrier]);
        }
        list.list.SetComputeRootSignature(&root);
        list.list.SetPipelineState(&pipeline);
        list.list.SetDescriptorHeaps(&[Some(heap_gpu.heap.clone())]);
        list.list.SetComputeRootDescriptorTable(0, heap_gpu.gpu(0));
        list.list
            .SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
        list.list.Dispatch(1, 1, 1);
    }
    list.keep(&out);
    list.close();
    host.execute(&[&list]);
    // SAFETY: this GPU submission completed into the live mapped output.
    let words = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), 4) };
    assert_eq!(words, &[expected; 4]);
    crate::object::release_ref(heap);
}
