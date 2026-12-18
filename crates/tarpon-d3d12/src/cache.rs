//! Shaders converted for Metal, kept on disk: a pipeline whose stages were
//! converted before (in this run, an earlier one, or a pre-build such as
//! `tarpon translate --cache --pipelines` on this D3D12) reads the
//! converter's Metal library and reflection back instead of converting
//! again. Tarpon makes many pipelines of the same shader (GTA's world, one
//! mesh shader in 40 of them), and the conversion is the part of making a
//! pipeline that Metal's own shader cache does not keep.
//!
//! A conversion is found by a 128-bit FNV-1a hash of what it was made from:
//! this format's version, tarponmsc's file (size and time, so another
//! converter misses), what it was converted for, the shader and the root
//! signature. `TARPON_D3D12_CACHE` names the folder (`0` turns it off);
//! by default it is `%LOCALAPPDATA%\tarpon\cache\metal`. Removing the
//! folder starts it again.

use std::path::{Path, PathBuf};

use super::*;
use tarpon_metal::Converted;

/// What a file holds and how; a new one misses every old file. 2: the
/// converter's key takes in its unix library, and conversions made before
/// it (by a converter that did not follow typed buffer views' offsets) go.
const FORMAT: u32 = 2;
const MAGIC: &[u8; 4] = b"VMSC";
const HEADER: usize = 4 + 4 + 4 + 4 + 8 * 3;

pub(crate) fn dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = match std::env::var_os("TARPON_D3D12_CACHE") {
            Some(v) if v == "0" => return None,
            Some(v) => PathBuf::from(v),
            None => {
                let base = PathBuf::from(std::env::var_os("LOCALAPPDATA")?);
                let new = base.join("tarpon").join("cache").join("metal");
                // Pre-rename caches keep serving until the new directory exists.
                let old = base.join("mangrove").join("cache").join("metal");
                if !new.exists() && old.exists() {
                    old
                } else {
                    new
                }
            }
        };
        if let Err(e) = std::fs::create_dir_all(&dir) {
            eprintln!("tarpon-d3d12: no shader cache in {} ({e})", dir.display());
            return None;
        }
        eprintln!(
            "tarpon-d3d12: converted shaders kept in {} (TARPON_D3D12_CACHE=0 turns it off)",
            dir.display()
        );
        Some(dir)
    })
    .as_deref()
}

/// `TARPON_NO_VOLUME_QUERY=1` (off by default; `tarpon_gpu::no_volume_query`): no file call that
/// Wine answers through its mount manager (issue #50).
fn no_volume_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_NO_VOLUME_QUERY").is_some_and(|v| v != "0"))
}

/// A file's size and modification time, as one number (0 if it is not there).
fn identity(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| {
        let time = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        m.len() ^ time.rotate_left(32)
    })
}

/// The converter: tarponmsc.dll's identity and its unix library's,
/// `tarponmsc.so`, which holds the converter and its settings (a new one
/// with the DLL unchanged kept handing out conversions made by the old,
/// as a fix of typed buffer offsets in tarponmsc once did not reach the
/// title).
/// Wine names its library folders in `WINEDLLDIR0`, `WINEDLLDIR1`, …
fn converter() -> u64 {
    static ID: OnceLock<u64> = OnceLock::new();
    *ID.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
        let mut path = [0u16; 1024];
        // SAFETY: a module of this process by name; the buffer is ours.
        let n = unsafe {
            match GetModuleHandleW(windows_core::w!("tarponmsc.dll")) {
                Ok(m) => GetModuleFileNameW(Some(m), &mut path) as usize,
                Err(_) => 0,
            }
        };
        let dll = identity(Path::new(&String::from_utf16_lossy(
            &path[..n.min(path.len())],
        )));
        dll ^ unix_library().map_or(0, |so| identity(&so).rotate_left(17))
    })
}

/// Where Wine loads `tarponmsc.so` from: the first of its library folders
/// (`WINEDLLDIR<n>`, NT paths such as `\??\Z:\…\lib\wine`) holding it.
fn unix_library() -> Option<PathBuf> {
    (0..10).find_map(|k| {
        let dir = std::env::var(format!("WINEDLLDIR{k}")).ok()?;
        let dir = dir.strip_prefix(r"\??\").unwrap_or(&dir);
        let so = Path::new(dir).join("x86_64-unix").join("tarponmsc.so");
        so.is_file().then_some(so)
    })
}

/// FNV-1a over `parts`, 128 bits, each part's length first.
fn key(parts: &[&[u8]]) -> u128 {
    key_with(parts, &|name| std::env::var(name).ok())
}

/// The converter switches that change what a conversion makes: read in its
/// unix library from the same environment, so part of every key.
/// `TARPON_MSC_TARGET` names the GPU family and macOS the converter
/// compiles for (`tarpon_shader::msc::target_tag`): a library made for
/// another target is another conversion.
const CONVERTER_SWITCHES: [&str; 3] = [
    "TARPON_IR_BOUNDS_CHECK",
    "TARPON_IR_BOUNDS_CHECK_OFF",
    "TARPON_MSC_TARGET",
];

/// [`key`] with the environment read through `env`.
fn key_with(parts: &[&[u8]], env: &dyn Fn(&str) -> Option<String>) -> u128 {
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013B;
    let mut h: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u128::from(b);
            h = h.wrapping_mul(PRIME);
        }
    };
    eat(&FORMAT.to_le_bytes());
    eat(&converter().to_le_bytes());
    // The converter's switches are read in its unix library, from the same
    // environment: a conversion made with another setting is another one.
    for name in CONVERTER_SWITCHES {
        // Unset adds nothing: the conversions made before stay found.
        if let Some(value) = env(name) {
            eat(name.as_bytes());
            eat(&(value.len() as u64).to_le_bytes());
            eat(value.as_bytes());
        }
    }
    // The threadgroup-size hint (`TARPON_TG_HINT=1`) changes the pipelines
    // made of a conversion: on and off keep their own entries. Off, and
    // `check` (which changes nothing), add nothing.
    // `TARPON_REG_BUDGET=1` asks for the same hint (the older switch wins
    // where both are set), `TARPON_REG_BUDGET_SKIP` takes shaders out.
    let hint_off = env("TARPON_TG_HINT").is_some_and(|v| v != "1" && v != "check");
    if env("TARPON_TG_HINT").is_some_and(|v| v == "1")
        || (!hint_off
            && env("TARPON_TG_HINT").is_none()
            && env("TARPON_REG_BUDGET").is_some_and(|v| v == "1"))
    {
        eat(b"TARPON_TG_HINT=1");
        if let Some(skip) = env("TARPON_REG_BUDGET_SKIP") {
            eat(skip.as_bytes());
        }
    }
    for p in parts {
        eat(&(p.len() as u64).to_le_bytes());
        eat(p);
    }
    h
}

fn read(path: &Path) -> Option<Converted> {
    let bytes = if no_volume_query() {
        // `fs::read` asks the file's metadata for a size hint: a mount manager call under Wine.
        use std::io::Read;
        let mut file = std::fs::File::open(path).ok()?;
        let mut out = Vec::new();
        let mut chunk = vec![0u8; 1 << 16];
        loop {
            match file.read(&mut chunk) {
                Ok(0) => break out,
                Ok(n) => out.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
    } else {
        std::fs::read(path).ok()?
    };
    let word = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let long = |at: usize| -> Option<usize> {
        Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?) as usize)
    };
    if bytes.get(..4)? != MAGIC || word(4)? != FORMAT {
        return None;
    }
    let stage = word(8)?;
    let (lib, json, stage_in) = (long(16)?, long(24)?, long(32)?);
    if HEADER
        .checked_add(lib)?
        .checked_add(json)?
        .checked_add(stage_in)?
        != bytes.len()
    {
        return None;
    }
    let (a, b) = (HEADER + lib, HEADER + lib + json);
    Some(Converted {
        stage,
        metallib: bytes[HEADER..a].to_vec(),
        reflection: String::from_utf8(bytes[a..b].to_vec()).ok()?,
        stage_in: bytes[b..].to_vec(),
    })
}

fn write(path: &Path, c: &Converted) {
    let mut bytes =
        Vec::with_capacity(HEADER + c.metallib.len() + c.reflection.len() + c.stage_in.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&FORMAT.to_le_bytes());
    bytes.extend_from_slice(&c.stage.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    for n in [c.metallib.len(), c.reflection.len(), c.stage_in.len()] {
        bytes.extend_from_slice(&(n as u64).to_le_bytes());
    }
    bytes.extend_from_slice(&c.metallib);
    bytes.extend_from_slice(c.reflection.as_bytes());
    bytes.extend_from_slice(&c.stage_in);
    // Whole or not at all: another thread or process may read it meanwhile.
    let part = path.with_extension(format!("part{}", std::process::id()));
    if std::fs::write(&part, &bytes).is_ok() && std::fs::rename(&part, path).is_err() {
        let _ = std::fs::remove_file(&part);
    }
}

/// The conversion `parts` name (what it is for, the shader, the root
/// signature, and whatever else it is made from), from the cache, or made
/// by `convert` and kept.
pub(crate) fn converted(
    parts: &[&[u8]],
    convert: impl FnOnce() -> Result<Converted, String>,
) -> Result<Converted, String> {
    let started = std::time::Instant::now();
    let c = converted_timed(parts, convert);
    submit::add_since(submit::S::ConvertUs, started);
    c
}

fn converted_timed(
    parts: &[&[u8]],
    convert: impl FnOnce() -> Result<Converted, String>,
) -> Result<Converted, String> {
    let Some(dir) = dir() else {
        return convert();
    };
    let path = dir.join(format!("{:032x}.msc", key(parts)));
    if let Some(c) = read(&path) {
        submit::add(submit::S::CacheHits, 1);
        return Ok(c);
    }
    let c = convert()?;
    submit::add_kept(submit::S::CacheMisses, 1);
    write(&path, &c);
    Ok(c)
}

/// A vertex layout's bytes for a key: each element's semantic name and
/// numbers.
pub(crate) fn layout_bytes(layout: &[tarpon_metal::LayoutElement]) -> Vec<u8> {
    let mut out = Vec::new();
    for e in layout {
        if !e.name.is_null() {
            // SAFETY: the caller's NUL-terminated semantic name.
            out.extend_from_slice(unsafe { std::ffi::CStr::from_ptr(e.name) }.to_bytes());
        }
        out.push(0);
        for w in [
            e.semantic_index,
            e.format,
            e.slot,
            e.offset,
            e.class,
            e.step_rate,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod key_tests {
    use super::*;

    #[test]
    fn the_msc_target_is_part_of_the_conversion_key() {
        let parts: [&[u8]; 2] = [b"dxil", b"main"];
        let none = key_with(&parts, &|_| None);
        let a = key_with(&parts, &|n| {
            (n == "TARPON_MSC_TARGET").then(|| "apple9".into())
        });
        let b = key_with(&parts, &|n| {
            (n == "TARPON_MSC_TARGET").then(|| "apple7".into())
        });
        assert_ne!(none, a, "a target changes the key");
        assert_ne!(a, b, "another target is another key");
        assert_eq!(none, key_with(&parts, &|_| None), "unset stays as it was");
    }

    #[test]
    fn the_threadgroup_hint_is_part_of_the_key_only_when_on() {
        let parts: [&[u8]; 2] = [b"dxil", b"main"];
        let off = key_with(&parts, &|_| None);
        let on = key_with(&parts, &|n| (n == "TARPON_TG_HINT").then(|| "1".into()));
        let check = key_with(&parts, &|n| (n == "TARPON_TG_HINT").then(|| "check".into()));
        assert_ne!(off, on, "on and off do not share entries");
        assert_eq!(off, check, "check changes nothing");
        let budget = key_with(&parts, &|n| (n == "TARPON_REG_BUDGET").then(|| "1".into()));
        assert_eq!(on, budget, "the register budget switch is the hint");
        assert_eq!(
            off,
            key_with(&parts, &|n| (n == "TARPON_TG_HINT").then(|| "0".into()))
        );
    }
}
