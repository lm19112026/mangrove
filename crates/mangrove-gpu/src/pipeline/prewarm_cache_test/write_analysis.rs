use super::*;
use crate::pipeline::{hand_out, host::GraphicsState, shader};

#[cfg(feature = "diagnostics")]
thread_local! {
    static SCANS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "diagnostics")]
pub(in crate::pipeline) fn record_scan() {
    SCANS.with(|count| count.set(count.get() + 1));
}

const ROUNDS: u32 = 64;

#[test]
fn analysis_keeps_table_uav_writes_and_no_table_uav_draws() {
    const CHILD: &str = "MANGROVE_TEST_WRITE_SCAN_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let test = module_path!().split_once("::").unwrap().1.to_owned()
            + "::analysis_keeps_table_uav_writes_and_no_table_uav_draws";
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &test, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .expect("start isolated write-analysis regression");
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
            "D3D12 required"
        );
        eprintln!("skipped: no D3D12 device");
        return;
    };

    let vs_bytes = gfx10::prewarm_vertex();
    let ps_bytes = gfx10::write_scan_pixel(7, ROUNDS);
    let cs_bytes = gfx10::write_scan_compute();
    let warm = std::env::var_os("MANGROVE_TEST_WRITE_SCAN_WARM").is_some();
    let cache = warm.then(|| {
        let dir = tempfile::tempdir().unwrap();
        crate::shader_cache::use_shader_cache(dir.path().to_owned()).expect("open disk cache");
        for bytes in [&vs_bytes, &ps_bytes, &cs_bytes] {
            let (output, hit) = crate::shader_cache::host_shader(bytes);
            assert!(output.is_ok() && !hit, "seed each original shader");
        }
        dir
    });
    let before = crate::shader_cache::counts();
    let vs = shader("vertex", &vs_bytes);
    let ps = shader("pixel", &ps_bytes);
    for s in [&vs, &ps] {
        assert!(
            s.translated()
                .expect("production translation")
                .used
                .is_empty()
        );
    }
    #[cfg(feature = "diagnostics")]
    let graphics_scans = SCANS.with(std::cell::Cell::get);
    let mut graphics = GraphicsState {
        topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        ..GraphicsState::default()
    };
    graphics.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
    graphics.depth.DepthEnable = false.into();
    graphics.targets.NumRenderTargets = 1;
    graphics.targets.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mut pipeline = null();
    assert_eq!(
        hand_out(
            vec![vs, ps],
            Some(Box::new(graphics)),
            &[],
            &PIPELINE_IIDS[0],
            &mut pipeline
        ),
        S_OK
    );
    let pipeline = Guest(pipeline);
    wait_for_pipeline(&pipeline);
    let mut bits = 7u32;
    for round in 0..ROUNDS {
        bits = bits.wrapping_add(gfx10::mix_constant(7, round));
        bits ^= bits >> 13;
    }
    let red = f32::from_bits(1.0f32.to_bits() | (bits & 0x007F_FFFF));
    assert_eq!(
        draw(host, &pipeline, 0),
        vec![[red, 0.0, 0.5, 1.0]; TEXELS as usize]
    );

    let compute = shader("compute", &cs_bytes);
    let translation = compute.translated().expect("table UAV translation");
    if warm {
        let after = crate::shader_cache::counts();
        assert_eq!(after, (before.0 + 3, before.1), "all three used disk cache");
    }
    assert_eq!(translation.used_written, [false, true]);
    assert!(!translation.write_unknown);
    #[cfg(feature = "diagnostics")]
    {
        let compute_scans = SCANS.with(std::cell::Cell::get) - graphics_scans;
        eprintln!("full write analyses: graphics={graphics_scans} compute={compute_scans}");
        assert_eq!(compute_scans, 1);
        if let Ok(expected) = std::env::var("MANGROVE_TEST_WRITE_SCAN_EXPECT") {
            assert_eq!(graphics_scans, expected.parse::<u32>().unwrap());
        }
    }
    check_table_dispatch(host, &cs_bytes);
    drop(cache);
    eprintln!(
        "verified one no-table-UAV draw ({TEXELS} pixels) and one table-UAV dispatch (8 dwords)"
    );
}

fn check_table_dispatch(host: &crate::host::Host, bytes: &[u8]) {
    const INPUT: [u32; 4] = [0x1357_2468, 0x2468_1357, 0xABC0_1357, 0xA0FF_1357];
    let pso = make_compute(bytes);
    wait_for_pipeline(&pso);
    let page = crate::watch::PAGE;
    let memory = crate::memory::tests::pool(2);
    // SAFETY: two committed writable pages, initialized before recording the GPU use.
    unsafe {
        (memory as *mut [u32; 4]).write(INPUT);
        ((memory + page) as *mut [u32; 4]).write([0xDEAD_BEEF; 4]);
    }
    let buffers = [memory, memory + page].map(|address| {
        let desc = [
            1u32,
            0,
            0,
            0,
            page as u32,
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
        let iid = guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = null();
        assert_eq!(
            crate::resource::create_at_address(
                null(),
                address as u64,
                desc.as_ptr().cast(),
                0,
                null(),
                &iid,
                &mut out
            ),
            S_OK
        );
        (Guest(out), address)
    });
    let desc = [0u32, 3, 1, 0, 0, 0, 0, 0];
    let iid = ID3D12DescriptorHeap::IID;
    let mut views = null();
    assert_eq!(
        crate::descriptor::create_heap(
            null(),
            desc.as_ptr().cast(),
            &guid(iid.data1, iid.data2, iid.data3, iid.data4),
            &mut views
        ),
        S_OK
    );
    let views = Guest(views);
    let handle = crate::descriptor::heap(views.0).start + 32;
    for (i, (resource, _)) in buffers.iter().enumerate() {
        let raw_uav = [39, 1, 0, 0, 4, 0, 0, 0, 1, 0];
        crate::descriptor::create_uav(null(), resource.0, null(), &raw_uav, handle + 32 * i as u64);
    }
    let list = host.new_list().unwrap();
    let mut state = crate::draw::State::default();
    state.set_pipeline(pso.0);
    state.set_heaps(&[views.0]);
    state.set_table(true, 0, handle);
    let dispatches = crate::draw::dispatched();
    state.dispatch(&list, 1, 1, 1);
    assert_eq!(crate::draw::dispatched(), dispatches + 1);
    list.close();
    host.execute(&[&list]);
    drop(list);
    for (slot, (resource, address)) in buffers.into_iter().enumerate() {
        let shadow = crate::shadow::find(address as u64, page as u64).expect("buffer shadow");
        assert_eq!(
            shadow.read_host(address as u64, INPUT.len()),
            INPUT,
            "buffer {slot}"
        );
        // SAFETY: the live committed title page remains mapped after GPU landing.
        let title = unsafe { (address as *const [u32; INPUT.len()]).read() };
        assert_eq!(title, INPUT, "title buffer {slot}");
        crate::shadow::unregister(resource.0 as usize, address as u64);
    }
    drop(views);
    crate::watch::tests::free(memory);
}

#[test]
#[ignore = "fresh-process Mac shader translation benchmark"]
fn benchmark_cached_shader_write_analysis() {
    const WARMUP: u32 = 16;
    const PROGRAMS: u32 = 256;
    let _host = crate::host::host().expect("D3D12 device required");
    assert!(crate::under_wine());
    let cache = PathBuf::from(std::env::var_os("MANGROVE_TEST_WRITE_SCAN_CACHE").unwrap());
    crate::shader_cache::use_shader_cache(cache).expect("open disk cache");
    let programs: Vec<_> = (0..PROGRAMS + WARMUP)
        .map(|id| gfx10::write_scan_pixel(id, ROUNDS))
        .collect();
    let mode = std::env::var("MANGROVE_TEST_WRITE_SCAN_MODE").unwrap();
    if mode == "populate" {
        for bytes in &programs {
            assert!(crate::shader_cache::host_shader(bytes).0.is_ok());
        }
        return;
    }
    assert!(matches!(mode.as_str(), "warm" | "cold"));
    let translate = |bytes: &Vec<u8>| {
        let s = shader("pixel", bytes);
        let result = s.translated().expect("pixel translation");
        assert!(result.used.is_empty());
        result.host.dxil.len()
    };
    for bytes in &programs[..WARMUP as usize] {
        std::hint::black_box(translate(bytes));
    }
    let (hits, misses) = crate::shader_cache::counts();
    let started = Instant::now();
    let total: usize = programs[WARMUP as usize..].iter().map(translate).sum();
    let elapsed = started.elapsed();
    let (end_hits, end_misses) = crate::shader_cache::counts();
    let (new_hits, new_misses) = (end_hits - hits, end_misses - misses);
    let expected = if mode == "warm" {
        (u64::from(PROGRAMS), 0)
    } else {
        (0, u64::from(PROGRAMS))
    };
    assert_eq!((new_hits, new_misses), expected);
    eprintln!(
        "shader-write-scan mode={mode} programs={PROGRAMS} hits={new_hits} misses={new_misses} wall_ns={} dxil_bytes={total}",
        elapsed.as_nanos()
    );
}
