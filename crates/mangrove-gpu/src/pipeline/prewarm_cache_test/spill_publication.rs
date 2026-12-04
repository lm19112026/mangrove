use super::*;
use crate::pipeline::{SPILL_DIR, Shader, hand_out, host::GraphicsState, spill_path, spill_to};
use std::os::windows::fs::OpenOptionsExt;
use std::sync::Arc;

#[test]
fn delayed_shader_spill_preserves_next_run_translation() {
    const CHILD: &str = "MANGROVE_TEST_SPILL_PUBLICATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let test = module_path!().split_once("::").unwrap().1.to_owned()
            + "::delayed_shader_spill_preserves_next_run_translation";
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &test, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .expect("start isolated shader-spill regression");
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
    let dir = tempfile::tempdir().unwrap();
    SPILL_DIR.set(dir.path().to_owned()).unwrap();
    let vertex_bytes = gfx10::prewarm_vertex();
    let pixel_bytes = gfx10::prewarm_pixel();
    let full = *blake3::hash(&vertex_bytes).as_bytes();
    let path = spill_path(dir.path(), &full);
    let reconstruct = |next: Arc<Shader>| {
        if next.translated().is_none() {
            return false;
        }
        let pixel = Arc::new(Shader::new("pixel", &pixel_bytes));
        let mut graphics = GraphicsState {
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ..GraphicsState::default()
        };
        graphics.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        graphics.depth.DepthEnable = false.into();
        graphics.targets.NumRenderTargets = 1;
        graphics.targets.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let mut out = null();
        assert_eq!(
            hand_out(
                vec![next, pixel],
                Some(Box::new(graphics)),
                &[],
                &PIPELINE_IIDS[0],
                &mut out
            ),
            S_OK
        );
        let pipeline = Guest(out);
        wait_for_pipeline(&pipeline);
        assert_eq!(
            draw(host, &pipeline, 0),
            vec![[1.0, 0.0, 0.5, 1.0]; TEXELS as usize]
        );
        true
    };

    let spill_new = || {
        let next = Arc::new(Shader::new("vertex", &vertex_bytes));
        spill_to(dir.path(), &next, &full);
        next
    };

    // The interned shader can be taken by another pipeline thread before
    // the creating thread reaches spill. Model that order without a race.
    let first = Shader::new("vertex", &vertex_bytes);
    assert!(first.translated().is_some(), "ordinary vertex translation");
    assert!(first.container.lock().unwrap().is_empty());
    spill_to(dir.path(), &first, &full);
    let delayed_spill = path.exists();
    let delayed_draw = reconstruct(spill_new());
    eprintln!("delayed spill published={delayed_spill} next-run draw={delayed_draw}");

    // An empty artifact from a prior run must never discard the only copy
    // of the valid container, or supply empty input to translation.
    fs::write(&path, []).unwrap();
    let deny_replace = || {
        fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&path)
            .unwrap()
    };
    let blocked = deny_replace();
    let memory = spill_new();
    let kept_memory =
        memory.spilled.get().is_none() && *memory.container.lock().unwrap() == vertex_bytes;
    let kept_draw = reconstruct(memory);
    drop(blocked);
    eprintln!("locked empty spill kept original={kept_memory} draw={kept_draw}");

    let repaired_draw = reconstruct(spill_new());
    eprintln!("legacy empty spill next-run draw={repaired_draw}");

    // A valid spill held open without delete sharing can be read, while
    // an attempt to rewrite it would fail on Windows.
    fs::write(&path, &vertex_bytes).unwrap();
    let held = deny_replace();
    let ordinary = spill_new();
    assert!(ordinary.container.lock().unwrap().is_empty());
    assert_eq!(ordinary.spilled.get(), Some(&full));
    assert_eq!(crate::read_file(&path).unwrap(), vertex_bytes);
    assert!(
        reconstruct(ordinary),
        "valid held spill must translate and draw"
    );
    drop(held);
    assert!(!delayed_spill && delayed_draw && repaired_draw && kept_memory && kept_draw);
}
