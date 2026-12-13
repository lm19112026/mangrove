use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use super::host::{GraphicsState, HostPipeline};
use super::{LinkedKey, Shader, shader, translate_linked};
use crate::backend::HostGpu;
use crate::host::{Host, transition};
use crate::list_bench::gfx10;

const TEXELS: u32 = 16;
const REQUESTS: usize = 2;

struct Probe {
    key: LinkedKey,
    arrived: Mutex<usize>,
    ready: Condvar,
    translations: AtomicUsize,
}

static PROBE: Mutex<Option<Arc<Probe>>> = Mutex::new(None);

fn probe(key: LinkedKey) -> Option<Arc<Probe>> {
    PROBE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|probe| probe.key == key)
        .cloned()
}

/// Let both callers reach the cold cache before either can translate.
pub(super) fn cache_ready(key: LinkedKey) {
    let Some(probe) = probe(key) else { return };
    let mut arrived = probe.arrived.lock().unwrap();
    if *arrived >= REQUESTS {
        return;
    }
    *arrived += 1;
    probe.ready.notify_all();
    let (arrived, _) = probe
        .ready
        .wait_timeout_while(arrived, Duration::from_secs(10), |arrived| {
            *arrived < REQUESTS
        })
        .unwrap();
    assert_eq!(
        *arrived, REQUESTS,
        "both requests must reach the linked cache"
    );
}

pub(super) fn count_translation(key: LinkedKey) {
    if let Some(probe) = probe(key) {
        probe.translations.fetch_add(1, Ordering::Relaxed);
    }
}

fn linked_fixture() -> [Arc<Shader>; 2] {
    let ms = shader("mesh", &gfx10::linked_mesh_fixture());
    let ps = shader("pixel", &gfx10::prewarm_pixel());
    let standalone = ms.translated().expect("standalone mesh translation");
    ps.translated().expect("standalone pixel translation");
    assert!(
        mangrove_shader::emit::over_limit_mesh_output_bytes(&standalone.host.dxil).is_some(),
        "fixture must be over the aligned mesh limit and need linking"
    );
    [ms, ps]
}

fn watch_translations(shaders: &[Arc<Shader>; 2]) -> Arc<Probe> {
    let probe = Arc::new(Probe {
        key: (shaders[0].full_hash, Some(shaders[1].full_hash), false),
        arrived: Mutex::new(0),
        ready: Condvar::new(),
        translations: AtomicUsize::new(0),
    });
    *PROBE.lock().unwrap() = Some(probe.clone());
    probe
}

fn run_in_fresh_process(test: &str, child: &str, cpu_only: bool) -> bool {
    if std::env::var_os(child).is_some() {
        return false;
    }
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", test, "--nocapture"])
        .env(child, "1")
        .env("MANGROVE_LINK_MESH_OUTPUTS", "1");
    if cpu_only {
        command.env("MANGROVE_TEST_CPU_SHADER_TRANSLATION", "1");
    } else {
        command
            .arg("--ignored")
            .env_remove("MANGROVE_TEST_CPU_SHADER_TRANSLATION");
    }
    let result = command
        .output()
        .expect("run the fixture in a fresh process");
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.success() && stdout.contains("1 passed"),
        "{test} child exited with {}\n{stdout}{stderr}",
        result.status
    );
    print!("{stdout}{stderr}");
    true
}

#[test]
fn concurrent_requests_share_one_linked_translation() {
    if run_in_fresh_process(
        "pipeline::linked_tests::concurrent_requests_share_one_linked_translation",
        "MANGROVE_TEST_LINKED_CPU_CHILD",
        true,
    ) {
        return;
    }
    let shaders = linked_fixture();
    let probe = watch_translations(&shaders);
    let [first, second] = std::thread::scope(|scope| {
        let link = || {
            let (mesh, pixel) = translate_linked(&shaders[0], Some(&shaders[1]), false)
                .expect("translated mesh and pixel pair");
            (mesh, pixel.expect("translated pixel shader"))
        };
        [scope.spawn(link), scope.spawn(link)].map(|worker| worker.join().unwrap())
    });
    let translations = probe.translations.load(Ordering::Relaxed);
    eprintln!("{translations} linked translations for {REQUESTS} CPU requests");
    assert_eq!(
        translations, 1,
        "both requests must share their translation"
    );
    assert!(Arc::ptr_eq(&first.0, &second.0));
    assert!(Arc::ptr_eq(&first.1, &second.1));
}

/// Use both host PSOs through a real mesh dispatch and a checked GPU copy.
fn draw(host: &Host, pipeline: &HostPipeline) -> Vec<[f32; 4]> {
    let mut target = None;
    // SAFETY: creation with valid single-sample 2D render-target parameters.
    unsafe {
        host.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(TEXELS),
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut target,
            )
            .unwrap();
    }
    let target = target.expect("render target");
    let rtv = host.rtv(&target, None);
    let list = host.new_list().unwrap();
    let mesh = list
        .list
        .cast::<ID3D12GraphicsCommandList6>()
        .expect("mesh command list");
    // SAFETY: the list and pipeline are live, with one cleared RGBA render target.
    unsafe {
        mesh.ClearRenderTargetView(rtv, &[0.0; 4], None);
        mesh.OMSetRenderTargets(1, Some(&rtv), false, None);
        mesh.RSSetViewports(&[D3D12_VIEWPORT {
            Width: TEXELS as f32,
            Height: 1.0,
            MaxDepth: 1.0,
            ..Default::default()
        }]);
        mesh.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: TEXELS as i32,
            bottom: 1,
        }]);
        mesh.SetGraphicsRootSignature(&pipeline.root);
        mesh.SetPipelineState(&pipeline.pso);
        for stage in &pipeline.stages {
            if let Some((root, count)) = stage.user_data {
                let zeros = vec![0u32; count as usize];
                mesh.SetGraphicsRoot32BitConstants(root, count, zeros.as_ptr().cast(), 0);
            }
        }
        mesh.DispatchMesh(1, 1, 1);
        mesh.ResourceBarrier(&[transition(
            &target,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    super::thread_dispatch_tests::read_texture_row(host, &list, &target, TEXELS)
}

#[test]
#[ignore = "requires a D3D12 mesh-capable device and GPU readback"]
fn distinct_graphics_pipelines_share_a_cold_mesh_link() {
    if run_in_fresh_process(
        "pipeline::linked_tests::distinct_graphics_pipelines_share_a_cold_mesh_link",
        "MANGROVE_TEST_LINKED_MESH_CHILD",
        false,
    ) {
        return;
    }
    eprintln!("obtaining the D3D12 device and checking mesh support");
    let host = crate::host::host()
        .filter(|host| host.mesh_support().supported())
        .expect("a real D3D12 mesh-capable device is required");
    eprintln!("translating the original mesh and pixel fixture");
    let shaders = linked_fixture();
    let probe = watch_translations(&shaders);
    eprintln!("creating the two linked graphics pipelines");
    let pipelines = std::thread::scope(|scope| {
        let shaders = &shaders;
        [D3D12_COLOR_WRITE_ENABLE_ALL, D3D12_COLOR_WRITE_ENABLE_RED]
            .map(|mask| {
                scope.spawn(move || {
                    let mut state = GraphicsState {
                        topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                        ..Default::default()
                    };
                    state.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
                    state.depth.DepthEnable = false.into();
                    state.targets.NumRenderTargets = 1;
                    state.targets.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
                    state.blend.RenderTarget[0].RenderTargetWriteMask = mask.0 as u8;
                    HostPipeline::new(shaders, Some(&state), |reason, code| {
                        eprintln!("host pipeline refused: {reason} {code:?}");
                    })
                    .expect("linked mesh host pipeline")
                })
            })
            .map(|worker| worker.join().unwrap())
    });

    let translations = probe.translations.load(Ordering::Relaxed);
    eprintln!("dispatching both linked pipelines for checked readback");
    for (pipeline, expected) in pipelines
        .iter()
        .zip([[1.0, 0.0, 0.5, 1.0], [1.0, 0.0, 0.0, 0.0]])
    {
        assert!(pipeline.mesh);
        let pixels = draw(host, pipeline);
        assert_eq!(pixels, vec![expected; TEXELS as usize]);
    }
    // SAFETY: queries the live device after both GPU copies completed.
    unsafe { host.device.GetDeviceRemovedReason() }.expect("device survived both mesh draws");
    eprintln!(
        "{translations} linked translations, two checked mesh draws, {} checked pixels",
        TEXELS * 2
    );
    assert_eq!(
        translations, 1,
        "both PSOs must share their linked translation"
    );
}
