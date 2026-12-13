//! Dual-source blending: a pixel shader's second output (`SV_Target1`)
//! as the blend's source 1 (D3D12's `SRC1_*` factors) on target 0. Metal
//! takes it as `[[color(0), index(1)]]`, and refuses a pipeline whose
//! blending names source 1 while its fragment function writes no such
//! output (as the Metal host did before its converter was told).
//! Also checked here: `GetResourceAllocationInfo`, which the Metal host
//! answers with Metal's heap sizes.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::host::{Draw, Host};
use super::shader::Shader;

/// Whether these tests run on D3DMetal (under Wine with a `d3d12.dll` that
/// is not Mangrove's own, which exports `MangrovePresentReadback`): D3DMetal
/// stops the process on them (a texture descriptor of pixel format 0).
fn on_d3dmetal() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
    if !super::host::under_wine() {
        return false;
    }
    // SAFETY: plain module queries with NUL-terminated names.
    unsafe {
        let module = LoadLibraryA(c"d3d12.dll".as_ptr().cast());
        module.is_null()
            || GetProcAddress(module, c"MangrovePresentReadback".as_ptr().cast()).is_none()
    }
}

fn element(name: &str, index: u32, kind: u8, interp: u8, row: u32, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp: 9,
        interp,
        row: Some(row),
        col: 0,
        cols,
        usage: (1 << cols) - 1,
        half: false,
    }
}

/// A vertex shader passing POSITION through.
fn vertex() -> Vec<u8> {
    let mut s = Shader::new(false);
    let b = s.entry;
    for col in 0..4 {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
        let v = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), v];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.inputs = vec![element("POSITION", 0, 0, 0, 0, 4)];
    s.outputs = vec![element("SV_Position", 0, 3, 0, 0, 4)];
    s.m.terminate(b, Term::Ret);
    s.finish()
}

/// A pixel shader writing `first` to `SV_Target0` and `second` to
/// `SV_Target1`.
fn pixel(first: [f32; 4], second: [f32; 4]) -> Vec<u8> {
    let mut s = Shader::new(true);
    let b = s.entry;
    for (id, values) in [first, second].into_iter().enumerate() {
        for (col, v) in values.into_iter().enumerate() {
            let v = s.m.f32(v.to_bits());
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col as u8), v];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    s.inputs = vec![element("SV_Position", 0, 3, 4, 0, 4)];
    s.outputs = vec![
        element("SV_Target", 0, 16, 0, 0, 4),
        element("SV_Target", 1, 16, 0, 1, 4),
    ];
    s.m.terminate(b, Term::Ret);
    s.finish()
}

/// Target 0 takes the first output times the second (`SRC1_COLOR` and
/// `SRC1_ALPHA` as source factors, nothing of the target), over a triangle
/// that covers it, for blending in color and alpha both.
#[test]
fn the_second_output_blends_as_source_one() {
    if on_d3dmetal() {
        eprintln!("D3DMetal: skipped (Mangrove's own D3D12 on Metal runs it)");
        return;
    }
    let (first, second) = ([0.5, 0.75, 0.25, 1.0], [0.5, 2.0, 4.0, 0.5]);
    let (vs, ps) = (vertex(), pixel(first, second));
    for warp in [false, true] {
        let Ok(host) = Host::new(warp) else { continue };
        let root = host.root_signature_for(&[]).unwrap();
        let pso = host
            .pipeline_tweaked(&root, &vs, &[], &ps, |d| {
                // Dual-source blending takes target 0 only.
                d.NumRenderTargets = 1;
                d.RTVFormats[1] = DXGI_FORMAT_UNKNOWN;
                let rt = &mut d.BlendState.RenderTarget[0];
                rt.BlendEnable = true.into();
                rt.SrcBlend = D3D12_BLEND_SRC1_COLOR;
                rt.DestBlend = D3D12_BLEND_ZERO;
                rt.BlendOp = D3D12_BLEND_OP_ADD;
                rt.SrcBlendAlpha = D3D12_BLEND_SRC1_ALPHA;
                rt.DestBlendAlpha = D3D12_BLEND_ZERO;
                rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            })
            .unwrap_or_else(|e| panic!("warp {warp}: no dual-source pipeline: {e}"));
        let vertices = [
            -1.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0,
        ];
        let draw = Draw {
            roots: Vec::new(),
            textures: &[],
            samplers: &[],
            vertices: &vertices,
            stride: 16,
            size: (8, 8),
            mesh_groups: 0,
        };
        let texels = host.draw(&root, &pso, &draw).unwrap();
        let want = [0.25, 1.5, 1.0, 0.5];
        for (i, t) in texels.iter().enumerate() {
            let near = t.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5);
            assert!(near, "warp {warp} pixel {i}: {t:?}, want {want:?}");
        }
    }
}

/// `GetResourceAllocationInfo`: a buffer, textures with and without
/// levels, several resources at once (each aligned after the last) and a
/// texture of no format the device has.
#[test]
fn allocation_info_holds_the_resources() {
    if on_d3dmetal() {
        eprintln!("D3DMetal: skipped (Mangrove's own D3D12 on Metal runs it)");
        return;
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no hardware D3D12: skipped");
        return;
    };
    let device = &host.device;
    let texture = |w: u64, h: u32, mips: u16, format| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w,
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: mips,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let buffer = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 100_000,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let one = texture(256, 256, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
    let levels = texture(256, 256, 9, DXGI_FORMAT_R8G8B8A8_UNORM);
    // SAFETY: plain queries with live descriptions.
    let info =
        |descs: &[D3D12_RESOURCE_DESC]| unsafe { device.GetResourceAllocationInfo(0, descs) };
    let checked = |what: &str, i: D3D12_RESOURCE_ALLOCATION_INFO, least: u64| {
        eprintln!(
            "{what}: {} bytes, aligned to {}",
            i.SizeInBytes, i.Alignment
        );
        assert!(i.SizeInBytes >= least, "{what}: {i:?}");
        assert!(
            i.Alignment >= 4096 && i.Alignment.is_power_of_two(),
            "{what}: {i:?}"
        );
        assert_eq!(i.SizeInBytes % i.Alignment, 0, "{what}: {i:?}");
        i
    };
    let b = checked("buffer", info(&[buffer]), 100_000);
    assert!(
        b.Alignment >= 65536,
        "buffers take D3D12's 64 KiB placement"
    );
    let t = checked("texture", info(&[one]), 256 * 256 * 4);
    let m = checked(
        "texture with levels",
        info(&[levels]),
        256 * 256 * 4 * 4 / 3,
    );
    assert!(m.SizeInBytes > t.SizeInBytes, "levels take room");
    let both = checked("both", info(&[buffer, one]), 0);
    assert!(
        both.SizeInBytes >= b.SizeInBytes.next_multiple_of(t.Alignment) + t.SizeInBytes,
        "{both:?}"
    );
    assert_eq!(both.Alignment, b.Alignment.max(t.Alignment));
    let none = info(&[texture(16, 16, 1, DXGI_FORMAT(0x7fff_0000))]);
    assert_eq!(none.SizeInBytes, u64::MAX, "an unknown format: {none:?}");
}
