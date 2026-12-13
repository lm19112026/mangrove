//! Compiles the tests' Metal kernel, frame generation's kernels
//! (`src/framegen_msl.rs`) and MVFG's kernels (`src/mvfg_msl.rs`) where
//! Apple's Metal compiler is (a Mac with Xcode). Without `xcrun metal`,
//! `framegen.metal` and `mvfg.metal` are compiled at run time
//! through `mangrovemsc` (`newLibraryWithSource:`, as in `mangrove-d3d12`),
//! while the GPU test `no_copy` stays behind `mangrove_test_metallib`. The
//! sources live in Rust strings, so that the repository holds only file
//! types its asset policy allows.

use std::path::PathBuf;
use std::process::Command;

/// The test kernel: every word becomes twice itself plus one, in place.
const KERNEL: &str = r#"#include <metal_stdlib>
using namespace metal;

kernel void double_plus_one(device uint *words [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    words[i] = words[i] * 2 + 1;
}
"#;

include!("src/framegen_msl.rs");
include!("src/mvfg_msl.rs");

/// Compiles `source` into `<name>.metallib` in `out`; whether it was.
fn metallib(out: &std::path::Path, name: &str, source: &str) -> bool {
    let (metal, air, lib) = (
        out.join(format!("{name}.metal")),
        out.join(format!("{name}.air")),
        out.join(format!("{name}.metallib")),
    );
    std::fs::write(&metal, source).expect("OUT_DIR is writable");
    let ran = |args: &[&std::ffi::OsStr]| {
        Command::new("xcrun")
            .args(args)
            .status()
            .is_ok_and(|s| s.success())
    };
    ran(&[
        "-sdk".as_ref(),
        "macosx".as_ref(),
        "metal".as_ref(),
        "-c".as_ref(),
        metal.as_os_str(),
        "-o".as_ref(),
        air.as_os_str(),
    ]) && ran(&[
        "-sdk".as_ref(),
        "macosx".as_ref(),
        "metallib".as_ref(),
        air.as_os_str(),
        "-o".as_ref(),
        lib.as_os_str(),
    ])
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(mangrove_test_metallib)");
    println!("cargo::rustc-check-cfg=cfg(mangrove_framegen_kernel)");
    println!("cargo::rustc-check-cfg=cfg(mangrove_mvfg_kernel)");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/framegen_msl.rs");
    println!("cargo::rerun-if-changed=src/mvfg_msl.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    if metallib(&out, "double", KERNEL) {
        println!("cargo::rustc-cfg=mangrove_test_metallib");
    } else {
        println!(
            "cargo::warning=no Metal compiler (xcrun metal): the GPU test of mangrove-metal is left out"
        );
    }
    if metallib(&out, "framegen", FRAMEGEN_MSL) {
        println!("cargo::rustc-cfg=mangrove_framegen_kernel");
    }
    if metallib(&out, "mvfg", MVFG_MSL) {
        println!("cargo::rustc-cfg=mangrove_mvfg_kernel");
    } else {
        println!(
            "cargo::warning=no Metal compiler (xcrun metal): MVFG's kernels are compiled at run time through mangrovemsc"
        );
    }
}
