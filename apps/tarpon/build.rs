//! Writes the list of the `TARPON_*` names the source reads (`known_env.rs`
//! in `OUT_DIR`), for the startup check that names switches nothing reads
//! (`env_check`). A name counts as read when it stands alone in a string
//! literal, `"TARPON_X"` or `c"TARPON_X"`, in any crate or app of the
//! workspace (the way every switch is read), so a switch set in a line that
//! only appears in comments or in a message is reported.

use std::collections::BTreeSet;
use std::path::Path;

fn scan(dir: &Path, out: &mut BTreeSet<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if path.is_dir() {
            if name == "target" || name == ".git" {
                continue;
            }
            scan(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs")
            && let Ok(text) = std::fs::read_to_string(&path)
        {
            let bytes = text.as_bytes();
            let mut i = 0;
            while let Some(at) = text[i..].find("\"TARPON_") {
                let start = i + at + 1;
                let end = start
                    + bytes[start..]
                        .iter()
                        .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || **b == b'_')
                        .count();
                if bytes.get(end) == Some(&b'"') {
                    out.insert(text[start..end].to_string());
                }
                i = start;
            }
        }
    }
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut names = BTreeSet::new();
    for dir in ["crates", "apps", "xtask"] {
        println!("cargo:rerun-if-changed=../../{dir}");
        scan(&root.join(dir), &mut names);
    }
    let mut text = String::from("/// The `TARPON_*` names the source reads, sorted.\npub const KNOWN: &[&str] = &[\n");
    for n in &names {
        text += &format!("    {n:?},\n");
    }
    text += "];\n";
    let out = Path::new(&std::env::var("OUT_DIR").unwrap()).join("known_env.rs");
    std::fs::write(out, text).unwrap();
}
