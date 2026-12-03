//! The translator's DXIL through Apple's Metal Shader Converter (`crate::msc`):
//! a synthetic compute program (gathers from a texture with a sampler, a raw
//! buffer load and stores, as `synthetic_tests` uses) becomes a Metal library
//! with reflection. Runs where the converter is, as an x86-64 Mac process
//! (`cargo test -p mangrove-shader --target x86_64-apple-darwin --lib msc`);
//! skipped elsewhere.

use super::lower;
use crate::msc::Converter;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// `synthetic_tests::program(true)`: per lane, a record from a buffer at
/// entry 1 of the table at s0, its level made whole, gathers from the texture at entry 0 with an
/// immediate sampler, stores to the raw UAV at entry 2.
fn program() -> Vec<u32> {
    vec![
        0xBE84_0300,
        0xBE85_0380,
        0xF40C_0302,
        0xFA00_0000,
        0xF408_0502,
        0xFA00_0020,
        0xF408_0A02,
        0xFA00_0040,
        0xB008_01B6,
        0xBE89_03FF,
        0x00C0_0000,
        0xBE8A_03FF,
        0x1850_0000,
        0xBE8B_0380,
        0x3420_0084,
        0x1628_00B0,
        0xBF8C_C07F,
        0xE038_1000,
        0x8005_0C10,
        0xBF8C_3F70,
        0x7E1E_0D0F,
        0xF110_0108,
        0x0043_040D,
        0xF150_0108,
        0x0043_080C,
        0xF11C_0108,
        0x0043_100D,
        0xBF8C_3F70,
        0xE078_1000,
        0x800A_0414,
        0xE078_1010,
        0x800A_0814,
        0xE078_1020,
        0x800A_1014,
        0xBF81_0000,
    ]
}

fn dxil(words: &[u32]) -> Vec<u8> {
    let range = |kind, table_offset_dwords, dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Srv, 8, 4, 16),
            range(ResourceType::Uav, 16, 4, 0),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        halves_rendezvous: false,
        halves_first_meet: false,
        halves_reduce_meet: false,
        halves_wide_meet: false,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        racy_minmax: false,
        bias_as_gradients: false,
        host_wave32: true,
        narrow_waves: false,
        uav_size_level0: false,
        view_marks: false,
        write_marks: Default::default(),
    })
    .expect("lower");
    lowered.dxil
}

#[test]
fn the_converter_makes_a_metal_library_of_translated_compute() {
    let path = Converter::default_path();
    let converter = match Converter::load(&path) {
        Ok(c) => c,
        Err(why) => {
            eprintln!("Metal Shader Converter not loaded ({why}): skipped");
            return;
        }
    };
    let dxil = dxil(&program());
    let out = converter.convert(&dxil, "main").expect("converted");
    eprintln!(
        "stage {}, {} bytes of DXIL, {} bytes of metallib",
        out.stage,
        dxil.len(),
        out.metallib.len()
    );
    eprintln!("{}", out.reflection);
    assert_eq!(&out.metallib[..4], b"MTLB", "a Metal library");
    assert!(
        out.reflection.contains("main"),
        "the reflection names the entry point"
    );
}

/// Whether loading and running the converter replaces the process's
/// `SIGSEGV` and `SIGBUS` handlers (LLVM's crash handlers would): inside Wine,
/// whose own handlers must see every fault, that would be fatal.
#[test]
fn the_converter_leaves_fault_handlers_alone() {
    #[repr(C)]
    struct Action {
        handler: usize,
        mask: u32,
        flags: i32,
    }
    unsafe extern "C" {
        fn sigaction(sig: i32, act: *const Action, old: *mut Action) -> i32;
    }
    const SIGBUS: i32 = 10;
    const SIGSEGV: i32 = 11;
    let now = |sig: i32| {
        let mut old = Action {
            handler: 0,
            mask: 0,
            flags: 0,
        };
        // SAFETY: a query only; `old` outlives the call.
        unsafe { sigaction(sig, std::ptr::null(), &mut old) };
        old.handler
    };
    let before = (now(SIGSEGV), now(SIGBUS));
    let Ok(converter) = Converter::load(&Converter::default_path()) else {
        eprintln!("Metal Shader Converter not loaded: skipped");
        return;
    };
    let _ = converter.convert(&dxil(&program()), "main");
    let after = (now(SIGSEGV), now(SIGBUS));
    eprintln!("SIGSEGV/SIGBUS handlers before {before:x?}, after {after:x?}");
    assert_eq!(before, after, "the converter replaced the fault handlers");
}
