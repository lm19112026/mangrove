//! The depth bounds test in the pixel shader (`Options::depth_bounds`, for
//! hosts without the hardware test): a pixel whose stored depth is outside
//! the bounds is discarded; the others run. The "depth buffer" here is an
//! RGBA32F texture of the heap (channel 0 the depth), which is what the
//! host's view of the real depth buffer reads as.

use windows::Win32::Graphics::Direct3D12::*;

use super::bitcode::{Attr, Term};
use super::container::{self, SigElement};
use super::host::{Draw, Host, Root};
use super::shader::Shader;
use super::{HostShader, Options, USER_DEPTH_BOUNDS};
use crate::dxbc::FourCC;
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

fn element(name: &str, index: u32, kind: u8, row: u32, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp: 9,
        interp: 0,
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
    s.inputs = vec![element("POSITION", 0, 0, 0, 4)];
    s.outputs = vec![element("SV_Position", 0, 3, 0, 4)];
    s.m.terminate(b, Term::Ret);
    s.finish()
}

/// A console pixel program writing (1, 0.5, 0.25, 1) to target 0, and
/// reading nothing (its signature lists no position).
fn pixel(options: Options) -> HostShader {
    let words = [
        0x7E00_02F2u32, // v_mov_b32 v0, 1.0
        0x7E02_02F0,    // v_mov_b32 v1, 0.5
        0x7E04_02FF,    // v_mov_b32 v2, 0.25
        0.25f32.to_bits(),
        0x7E06_02F2, // v_mov_b32 v3, 1.0
        0xF800_180F, // exp mrt0 v0, v1, v2, v3 done vm
        0x0302_0100,
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let isg1 = container::signature(&[], false);
    let osg1 = container::signature(&[element("SV_Target", 0, 16, 0, 4)], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = crate::dxbc::Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    super::emit_with(&c, &native, &p, &st, &io, &res, options).unwrap()
}

/// Four pixels with the stored depths .1, .4, .6 and .9, bounds [.3, .7]:
/// the middle two run, the outer two keep what the target had (zero).
/// Without the option, every pixel runs.
#[test]
fn pixels_outside_the_bounds_are_discarded() {
    let tested = pixel(Options {
        depth_bounds: true,
        ..Options::default()
    });
    let words: Vec<_> = tested
        .user_data
        .iter()
        .filter(|u| u.root == crate::native::RootType::Other(USER_DEPTH_BOUNDS))
        .collect();
    assert_eq!(words.len(), 3);
    let mut constants = vec![0u32; tested.user_data_dwords() as usize];
    let (min, max) = (0.3f32, 0.7f32);
    for u in &words {
        constants[u.index as usize] = match u.dword {
            0 => 0, // heap index of the depth view
            1 => min.to_bits(),
            _ => max.to_bits(),
        };
    }
    let plain = pixel(Options::default());
    let depths: Vec<[f32; 4]> = [0.1, 0.4, 0.6, 0.9]
        .iter()
        .map(|&d| [d, 0.0, 0.0, 0.0])
        .collect();
    let vs = vertex();
    let vertices = [
        -1.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0,
    ];
    let mut drawn = false;
    for warp in [false, true] {
        let Ok(host) = Host::new(warp) else { continue };
        for (shader, constants, want) in [
            (&tested, constants.clone(), [0.0, 1.0, 1.0, 0.0]),
            (&plain, vec![0; 4], [1.0, 1.0, 1.0, 1.0]),
        ] {
            let root = host
                .root_signature_for(&[(shader, D3D12_SHADER_VISIBILITY_PIXEL)])
                .unwrap();
            let pso = host.pipeline_with(&root, &vs, &shader.dxil).unwrap();
            let draw = Draw {
                roots: vec![(0, Root::Constants(constants))],
                textures: &[(4, 1, &depths)],
                samplers: &[],
                vertices: &vertices,
                stride: 16,
                size: (4, 1),
                mesh_groups: 0,
            };
            let texels = host.draw(&root, &pso, &draw).unwrap();
            for (x, t) in texels.iter().enumerate() {
                assert_eq!(t[0], want[x], "warp {warp} pixel {x}: {t:?}");
            }
        }
        drawn = true;
    }
    assert!(drawn, "no device");
}
