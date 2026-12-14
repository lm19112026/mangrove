//! `rootconvert <dxil.in> <root.bin> <out.metallib> [out.json]`: converts one
//! DXIL container with the root signature `root.bin` (the serialised bytes the
//! game's pipeline was made with: `VRS1`, flags, parameter and static sampler
//! counts, parameters, samplers; all little-endian words), under whatever
//! `MANGROVE_IR_BOUNDS_CHECK*` says, exactly as `pipeline::compute` of the
//! game does (`Converter::convert_with` with the description). `reconvert`
//! has no root signature and so makes another argument layout (24-byte
//! descriptors): a replay of that library with the game's raw argument buffer
//! is not the game's dispatch. x86-64 only, like the converter.
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("rootconvert needs Apple's Metal shader converter and runs on macOS only");
    std::process::exit(2);
}

#[cfg(target_os = "macos")]
fn main() {
    imp::main();
}

#[cfg(target_os = "macos")]
mod imp {
    use mangrove_shader::msc::Converter;
    use std::ffi::c_void;

    const MAGIC: u32 = u32::from_le_bytes(*b"VRS1");
    const TABLE: u32 = 0;
    const CONSTANTS: u32 = 1;

    /// `D3D12_ROOT_PARAMETER1`: type, the 16-byte union (a table's count and
    /// range pointer, or the three words of constants and descriptors), visibility.
    #[repr(C)]
    struct Param {
        kind: u32,
        pad: u32,
        union: [u64; 2],
        vis: u32,
        pad2: u32,
    }

    #[repr(C)]
    struct Desc {
        version: u32,
        pad0: u32,
        n_params: u32,
        pad1: u32,
        params: *const Param,
        n_samplers: u32,
        pad2: u32,
        samplers: *const u8,
        flags: u32,
        pad3: u32,
    }

    pub fn main() {
        let a: Vec<String> = std::env::args().collect();
        let dxil = std::fs::read(&a[1]).expect("dxil");
        let bytes = std::fs::read(&a[2]).expect("root signature");
        let mut w = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c));
        assert_eq!(w.next(), Some(MAGIC), "not a VRS1 root signature");
        let flags = w.next().unwrap();
        let (np, ns) = (w.next().unwrap(), w.next().unwrap());
        let mut ranges: Vec<Vec<u32>> = Vec::new();
        let mut raw: Vec<(u32, u32, [u32; 3], u32)> = Vec::new();
        for _ in 0..np {
            let kind = w.next().unwrap();
            let vis = w.next().unwrap();
            if kind == TABLE {
                let n = w.next().unwrap();
                let r: Vec<u32> = (0..n * 6).map(|_| w.next().unwrap()).collect();
                ranges.push(r);
                raw.push((kind, vis, [n, 0, 0], ranges.len() as u32 - 1));
            } else {
                let x = [w.next().unwrap(), w.next().unwrap(), w.next().unwrap()];
                raw.push((kind, vis, x, 0));
            }
        }
        let samplers: Vec<u32> = (0..ns * 13).map(|_| w.next().unwrap()).collect();
        let params: Vec<Param> = raw
            .iter()
            .map(|&(kind, vis, x, r)| {
                let _ = CONSTANTS;
                let union = if kind == TABLE {
                    [u64::from(x[0]), ranges[r as usize].as_ptr() as u64]
                } else {
                    [u64::from(x[0]) | u64::from(x[1]) << 32, u64::from(x[2])]
                };
                Param {
                    kind,
                    pad: 0,
                    union,
                    vis,
                    pad2: 0,
                }
            })
            .collect();
        let desc = Desc {
            version: 2,
            pad0: 0,
            n_params: np,
            pad1: 0,
            params: params.as_ptr(),
            n_samplers: ns,
            pad2: 0,
            samplers: samplers.as_ptr().cast(),
            flags,
            pad3: 0,
        };
        let converter = Converter::load(&Converter::default_path()).expect("the converter");
        // `ROOTCONVERT_COMPAT=<hex>`: other compatibility flags (measurement only).
        if let Ok(v) = std::env::var("ROOTCONVERT_COMPAT") {
            let flags = u32::from_str_radix(v.trim_start_matches("0x"), 16).expect("hex flags");
            mangrove_shader::msc::COMPATIBILITY_OVERRIDE
                .store(flags, std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: `desc` and what it points to outlive the call.
        let c =
            unsafe { converter.convert_with(&dxil, "main", (&raw const desc).cast::<c_void>()) }
                .expect("conversion");
        std::fs::write(&a[3], &c.metallib).expect("write");
        if let Some(j) = a.get(4) {
            std::fs::write(j, &c.reflection).expect("write");
        }
        println!("converted: {} bytes of library", c.metallib.len());
    }
}
