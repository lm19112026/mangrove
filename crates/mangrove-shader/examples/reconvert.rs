//! `reconvert <dump-dir> <out-dir> [hash-prefix-file]`: converts the DXIL
//! containers (`<digest>.in`) of a shader dump again with the converter's own
//! root-signature layout (no root signature), under whatever
//! `MANGROVE_IR_BOUNDS_CHECK*` and `MANGROVE_MSC_COMPAT_OFF*` say, and writes
//! `<digest>.metallib` plus the dump's `<digest>.json` into the out folder.
//! For offline A/B of what a converter option does to a pipeline (register
//! spills, `tools/perf`-style): x86-64 only, like the converter
//! (`MANGROVE_MSC_DYLIB` or the Wine's D3DMetal copy).
#[cfg(target_os = "macos")]
use mangrove_shader::msc::Converter;
#[cfg(target_os = "macos")]
use std::path::PathBuf;

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("reconvert needs the macOS converter");
}

#[cfg(target_os = "macos")]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dump, out) = (PathBuf::from(&args[1]), PathBuf::from(&args[2]));
    let want: Option<Vec<String>> = args.get(3).map(|f| {
        std::fs::read_to_string(f)
            .unwrap_or_default()
            .split_whitespace()
            .map(str::to_string)
            .collect()
    });
    std::fs::create_dir_all(&out).expect("out folder");
    let converter = Converter::load(&Converter::default_path()).expect("the converter");
    let (mut done, mut failed) = (0, 0);
    let mut names: Vec<_> = std::fs::read_dir(&dump)
        .expect("dump folder")
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".in"))
        .collect();
    names.sort();
    for name in names {
        let digest = name.trim_end_matches(".in");
        if let Some(w) = &want
            && !w.iter().any(|p| digest.starts_with(p.as_str()))
        {
            continue;
        }
        let Ok(dxil) = std::fs::read(dump.join(&name)) else {
            continue;
        };
        match converter.convert(&dxil, "main") {
            Ok(c) => {
                std::fs::write(out.join(format!("{digest}.metallib")), &c.metallib).expect("write");
                let _ = std::fs::copy(
                    dump.join(format!("{digest}.json")),
                    out.join(format!("{digest}.json")),
                );
                done += 1;
            }
            Err(e) => {
                eprintln!("{digest}: {e}");
                failed += 1;
            }
        }
    }
    println!("converted {done}, failed {failed}");
}
