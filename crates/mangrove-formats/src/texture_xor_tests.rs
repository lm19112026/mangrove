//! The XOR modes' addresses (`_X` and `_T`): equations from addrlib's tables, checked against the
//! modes without XOR, against a reference computed from the header's text, and for bijection and
//! round trips. Ported from BareMetalVI cc4ca217 by LakshanSivakumar, with tests of 5676e1b7 by
//! a-sheff, 85e14c1c by bulbulogludemir and 5b0e3233 by froziiik (GPL-3.0).

use super::*;

include!("texture_xor_golden.rs");

fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
    Desc {
        dimension: Dimension::Tex2d,
        width: w,
        height: h,
        depth: 1,
        mips,
        element_bytes: bpe,
        block: 1,
        samples: 1,
        swizzle,
    }
}

/// Every XOR mode with equations.
const XOR_MODES: [Swizzle; 8] = [
    Swizzle::SW_64KB_S_T,
    Swizzle::SW_64KB_D_T,
    Swizzle::SW_4KB_S_X,
    Swizzle::SW_4KB_D_X,
    Swizzle::SW_64KB_Z_X,
    Swizzle::SW_64KB_S_X,
    Swizzle::SW_64KB_D_X,
    Swizzle::SW_64KB_R_X,
];

fn lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 33) as u32
}

/// The equations extracted from addrlib's tables give the addresses of the modes without XOR that
/// this module computes from its own micro-tile patterns, for every element size, in 2D and thick
/// 3D: the two came from different data, so this checks the extraction and the coordinates.
#[test]
fn equations_reproduce_the_modes_without_xor() {
    let cases: [(Swizzle, bool, &[[u16; 4]; 75]); 8] = [
        (Swizzle::SW_256B_S, false, &xor_tables::SW_256B_S),
        (Swizzle::SW_256B_D, false, &xor_tables::SW_256B_D),
        (Swizzle::SW_4KB_S, false, &xor_tables::SW_4KB_S),
        (Swizzle::SW_4KB_D, false, &xor_tables::SW_4KB_D),
        (Swizzle::SW_64KB_S, false, &xor_tables::SW_64KB_S),
        (Swizzle::SW_64KB_D, false, &xor_tables::SW_64KB_D),
        (Swizzle::SW_4KB_S, true, &xor_tables::SW_4KB_S3),
        (Swizzle::SW_64KB_S, true, &xor_tables::SW_64KB_S3),
    ];
    let mut seed = 1;
    for (swizzle, three_d, table) in cases {
        for e in 0..5u32 {
            let bpe = 1 << e;
            let shape = |w, h| Desc {
                dimension: if three_d {
                    Dimension::Tex3d
                } else {
                    Dimension::Tex2d
                },
                depth: if three_d { 40 } else { 1 },
                ..desc(w, h, 1, bpe, swizzle)
            };
            let [bw, bh, _] = Layout::new(&shape(1, 1)).unwrap().block;
            let d = shape(2 * bw + 1, 2 * bh + 1);
            let l = Layout::new(&d).unwrap();
            let row = table[PipeConfig::DEFAULT.row().unwrap() * 5 + e as usize];
            let xor = Xor::new(xor_bits(row, swizzle.block_log2().unwrap()));
            let m = &l.mips[0];
            for _ in 0..4000 {
                let (x, y) = (lcg(&mut seed) % m.width, lcg(&mut seed) % m.height);
                let z = lcg(&mut seed) % d.depth;
                let (slice, _) = l.split(z);
                let at = u64::from(slice) * l.slice_size + l.xor_address(&xor, m, x, y, z);
                let want = l.offset(0, x, y, z).unwrap();
                assert_eq!(at, want, "{swizzle:?} {bpe} B 3D {three_d} ({x},{y},{z})");
            }
        }
    }
}

/// Addresses of the XOR modes against a reference that evaluates addrlib's tables as text (the
/// `xor_reference` example, which shares no code with the table generator but the header's
/// reading).
#[test]
fn addresses_match_the_reference() {
    for &(mode, three_d, e, packers_log2, pipes_log2, x, y, z, address, slice) in REFERENCE {
        let config = PipeConfig {
            pipes_log2,
            packers_log2,
        };
        let shape = |w, h| Desc {
            dimension: if three_d {
                Dimension::Tex3d
            } else {
                Dimension::Tex2d
            },
            depth: 8,
            ..desc(w, h, 1, 1 << e, Swizzle(mode))
        };
        let [bw, bh, _] = Layout::new_for(&shape(1, 1), config).unwrap().block;
        let l = Layout::new_for(&shape(3 * bw, 2 * bh), config).unwrap();
        assert!(l.addressable(), "{mode} {e}");
        let at = l.offset(0, x, y, z).unwrap();
        assert_eq!(
            at,
            u64::from(slice) * l.slice_size + address,
            "mode {mode} 3D {three_d} e {e} {config:?} ({x},{y},{z})"
        );
    }
}

/// The expected digests come from XCL's tiler using the same synthetic ramp.
#[test]
fn r32_xor_texels_match_each_console_layout() {
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 256,
        height: 256,
        depth_or_array: 1,
        mips: 1,
        format: 41, // R32_FLOAT, treated as four opaque bytes per element
        samples: 1,
        swizzle: Swizzle::SW_64KB_R_X,
    };
    let linear: Vec<u8> = (0..256_u32 * 256).flat_map(u32::to_le_bytes).collect();
    let row = 256 * 4;
    for (pipes, expected) in [
        (PipeConfig::SERIES_X, 0x4952_7ce7_01b6_e325),
        (PipeConfig::SERIES_S, 0xc0e9_4c4e_1b16_af25),
    ] {
        let texture = Texture::new_for(&desc, pipes).unwrap();
        let layout = &texture.planes[0].layout;
        let mut tiled = vec![0; layout.size as usize];
        layout
            .tile(&mut tiled, 0, 0, &linear, row, linear.len())
            .unwrap();
        let digest = tiled.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
        assert_eq!(digest, expected, "{pipes:?}");

        let mut detiled = vec![0; linear.len()];
        layout
            .detile(&tiled, 0, 0, &mut detiled, row, linear.len())
            .unwrap();
        assert_eq!(detiled, linear, "{pipes:?}");
    }
}

/// Tiles and detiles every mip of every slice of `d` through `l`, and checks that each element has
/// its own address inside the texture.
fn round_trips(l: &Layout, d: &Desc) {
    let mut seen = vec![false; l.size as usize];
    let mut tiled = vec![0u8; l.size as usize];
    let n = d.element_bytes as usize;
    let slices = if d.dimension == Dimension::Tex3d {
        1
    } else {
        d.depth
    };
    for slice in 0..slices {
        for mip in 0..d.mips {
            let m = l.mips[mip as usize];
            let active = m.width as usize * n;
            let row = active + 13;
            let plane = row * m.height as usize + 11;
            let linear: Vec<u8> = (0..plane * m.depth as usize)
                .map(|i| (i * 7 + mip as usize * 13 + slice as usize) as u8)
                .collect();
            l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
            let mut back = vec![0xcc; linear.len()];
            l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
            for z in 0..m.depth {
                let base = z as usize * plane;
                for y in 0..m.height {
                    let start = base + y as usize * row;
                    assert_eq!(back[start..start + active], linear[start..start + active]);
                    assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                    for x in 0..m.width {
                        let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                        let source = start + x as usize * n;
                        assert_eq!(tiled[at..at + n], linear[source..source + n]);
                        assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                        assert!(at.is_multiple_of(n));
                        assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                        seen[at] = true;
                    }
                }
            }
        }
    }
}

/// Addresses are a bijection and copies round trip in every XOR mode, with mips (and their tails),
/// array slices and 3D depth, odd sizes and block compression, for two pipe configurations.
#[test]
fn modes_are_bijections_and_copies_round_trip() {
    let mut cases = vec![];
    for (i, swizzle) in XOR_MODES.into_iter().enumerate() {
        cases.push(desc(
            100 + 37 * i as u32,
            60 + 11 * i as u32,
            7,
            1 << (i % 5),
            swizzle,
        ));
        cases.push(Desc {
            depth: 3,
            ..desc(70, 33, 5, 4, swizzle)
        });
        cases.push(Desc {
            block: 4,
            ..desc(109, 71, 6, 16, swizzle)
        });
    }
    for swizzle in [
        Swizzle::SW_64KB_S_X,
        Swizzle::SW_4KB_S_X,
        Swizzle::SW_64KB_Z_X,
        Swizzle::SW_64KB_S_T,
    ] {
        cases.push(Desc {
            dimension: Dimension::Tex3d,
            depth: 13,
            ..desc(40, 20, 4, 4, swizzle)
        });
    }
    let other = PipeConfig {
        pipes_log2: 4,
        packers_log2: 3,
    };
    for config in [PipeConfig::DEFAULT, other] {
        for d in &cases {
            let l = Layout::new_for(d, config).unwrap();
            assert!(l.addressable(), "{d:?}");
            round_trips(&l, d);
        }
    }
}

/// The surface's pipe-bank XOR flips pipe and bank bits of the address inside a block, and nothing
/// else; the addresses stay a bijection.
#[test]
fn the_pipe_bank_xor_flips_the_pipe_and_bank_bits() {
    let config = PipeConfig::DEFAULT;
    let d = desc(300, 200, 3, 4, Swizzle::SW_64KB_D_X);
    let plain = Layout::new_for(&d, config).unwrap();
    // 8 pipes: bits 8-10 are the pipe, 11-12 the column (never XORed), 13-15 the bank.
    let flipped = plain.clone().with_pipe_bank_xor(0b1_1111_1111, config);
    assert_ne!(plain, flipped);
    let mut seed = 5;
    for _ in 0..2000 {
        let (x, y) = (lcg(&mut seed) % 300, lcg(&mut seed) % 200);
        let (a, b) = (
            plain.offset(0, x, y, 0).unwrap(),
            flipped.offset(0, x, y, 0).unwrap(),
        );
        assert_eq!(a ^ b, 0xE700, "({x},{y})");
    }
    round_trips(&flipped, &d);
    // Modes without XOR ignore it.
    let s = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
    assert_eq!(s.clone().with_pipe_bank_xor(0xFF, config), s);
}

/// What has no equations stays unaddressable, and says so.
#[test]
fn modes_without_tables_and_msaa_are_not_addressable() {
    let r = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_R_X)).unwrap();
    assert!(!r.addressable());
    assert_eq!(r.offset(0, 0, 0, 0), Err(Error::Unsupported));
    let msaa = Layout::new(&Desc {
        samples: 4,
        ..desc(64, 64, 1, 4, Swizzle::SW_64KB_R_X)
    })
    .unwrap();
    assert!(!msaa.addressable());
    // A pipe configuration without tables.
    let bad = PipeConfig {
        pipes_log2: 1,
        packers_log2: 4,
    };
    let l = Layout::new_for(&desc(64, 64, 1, 4, Swizzle::SW_64KB_D_X), bad).unwrap();
    assert!(!l.addressable());
}

/// `Layout::walk` visits each active element once and pairs its linear byte offset with the exact
/// per-element `Layout::xor_address` across every addressable XOR mode (`_X` and `_T`),
/// power-of-two element byte width (`1, 2, 4, 8, 16`), 2D array and 3D depth layout, mip chain
/// (including tail mips), pipe configuration, and pipe-bank XOR.
#[test]
fn walk_matches_per_element_xor_address_across_modes() {
    fn check_walk(l: &Layout, d: &Desc) {
        let xor = l.xor.as_deref().expect("XOR layout");
        let n = d.element_bytes as usize;
        let slices = if d.dimension == Dimension::Tex3d {
            1
        } else {
            d.depth
        };
        for slice in 0..slices {
            for mip in 0..d.mips {
                let m = l.mips[mip as usize];
                let row = m.width as usize * n + 13;
                let plane = row * m.height as usize + 11;
                let linear_len = plane * m.depth as usize;
                let mut got = vec![None::<usize>; linear_len];
                let mut total_elems = 0usize;
                let mut visit = |tiled_off: usize, linear_off: usize, len: usize| {
                    assert!(len >= n && len.is_multiple_of(n));
                    for step in (0..len).step_by(n) {
                        let slot = &mut got[linear_off + step];
                        assert!(
                            slot.is_none(),
                            "{d:?} mip {mip} slice {slice} linear byte {} visited twice",
                            linear_off + step
                        );
                        *slot = Some(tiled_off + step);
                        total_elems += 1;
                    }
                };
                let copy = Buffers::Visit {
                    tiled: l.size as usize,
                    linear: linear_len,
                    visit: &mut visit,
                };
                l.walk(copy, mip, slice, row, plane, None).unwrap();
                assert_eq!(
                    total_elems,
                    m.width as usize * m.height as usize * m.depth as usize
                );
                for z in 0..m.depth {
                    let (slab, _) = l.split(slice + z);
                    let slab_base = u64::from(slab) * l.slice_size + m.offset;
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let lin = z as usize * plane + y as usize * row + x as usize * n;
                            let want =
                                (slab_base + l.xor_address(xor, &m, x, y, slice + z)) as usize;
                            assert_eq!(
                                got[lin],
                                Some(want),
                                "{d:?} mip {mip} slice {slice} ({x},{y},{z})"
                            );
                        }
                    }
                }
            }
        }
    }

    let other = PipeConfig {
        pipes_log2: 4,
        packers_log2: 3,
    };
    for config in [PipeConfig::DEFAULT, other] {
        for flip in [0u32, 0x1AB] {
            for swizzle in XOR_MODES {
                for e in 0..5u32 {
                    let d = Desc {
                        depth: 2,
                        ..desc(67, 35, 6, 1 << e, swizzle)
                    };
                    let l = Layout::new_for(&d, config)
                        .unwrap()
                        .with_pipe_bank_xor(flip, config);
                    check_walk(&l, &d);
                }
            }
            for swizzle in [
                Swizzle::SW_64KB_S_T,
                Swizzle::SW_4KB_S_X,
                Swizzle::SW_64KB_Z_X,
                Swizzle::SW_64KB_S_X,
                Swizzle::SW_64KB_D_X,
                Swizzle::SW_64KB_R_X,
            ] {
                for e in [0u32, 2, 4] {
                    let d = Desc {
                        dimension: Dimension::Tex3d,
                        depth: 9,
                        ..desc(35, 19, 4, 1 << e, swizzle)
                    };
                    let l = Layout::new_for(&d, config)
                        .unwrap()
                        .with_pipe_bank_xor(flip, config);
                    check_walk(&l, &d);
                }
            }
        }
    }
    // Non-power-of-two element byte widths (`3, 6, 12`) are rejected by `Layout::new_for`.
    for swizzle in XOR_MODES {
        for bpe in [3u32, 6, 12] {
            assert_eq!(
                Layout::new(&desc(4, 4, 1, bpe, swizzle)),
                Err(Error::Invalid)
            );
        }
    }
}

/// Partial trailing micro-runs (widths not divisible by the 16-byte micro-run length) with a
/// non-zero pipe-bank XOR round-trip across every element byte width (`1, 2, 4, 8, 16`), including
/// mip tails.
#[test]
fn partial_xor_runs_with_pipe_bank_xor_round_trip_every_element_size() {
    let config = PipeConfig::DEFAULT;
    for e in 0..5u32 {
        let bpe = 1 << e;
        for swizzle in [
            Swizzle::SW_64KB_S_X,
            Swizzle::SW_64KB_D_X,
            Swizzle::SW_4KB_S_X,
        ] {
            let d = desc(67, 35, 6, bpe, swizzle);
            let l = Layout::new_for(&d, config)
                .unwrap()
                .with_pipe_bank_xor(0x1AB, config);
            round_trips(&l, &d);
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn xor_detile_throughput() {
    for bpe in [4u32, 16] {
        let d = desc(2048, 2048, 1, bpe, Swizzle::SW_64KB_S_X);
        let l = Layout::new(&d)
            .unwrap()
            .with_pipe_bank_xor(0x155, PipeConfig::DEFAULT);
        let tiled = vec![0xA5u8; l.size as usize];
        let row = 2048 * bpe as usize;
        let slice_pitch = row * 2048;
        let mut linear = vec![0u8; slice_pitch];
        let iters = 20u32;
        let started = std::time::Instant::now();
        for _ in 0..iters {
            l.detile(&tiled, 0, 0, &mut linear, row, slice_pitch)
                .unwrap();
            std::hint::black_box(&linear);
        }
        let per_ms = started.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        eprintln!("2048x2048 SW_64KB_S_X {bpe}B detile: {per_ms:.2} ms");
    }
}

/// Layouts of one pattern row share its lookup tables, whatever their extent, mips or pipe-bank
/// XOR; another element size has its own (BareMetalVI 5b0e3233).
#[test]
fn xor_layouts_share_lookup_tables_across_extents_and_rotations() {
    let mode = Swizzle::SW_64KB_R_X;
    let first = Layout::new(&desc(128, 128, 1, 4, mode)).unwrap();
    let second = Layout::new(&desc(256, 128, 2, 4, mode)).unwrap();
    let rotated = first.clone().with_pipe_bank_xor(3, PipeConfig::SERIES_S);
    let other_format = Layout::new(&desc(128, 128, 1, 2, mode)).unwrap();
    let tables = first.xor.as_ref().unwrap();
    assert!(Arc::ptr_eq(tables, second.xor.as_ref().unwrap()));
    assert!(Arc::ptr_eq(tables, rotated.xor.as_ref().unwrap()));
    assert!(!Arc::ptr_eq(tables, other_format.xor.as_ref().unwrap()));
    assert_ne!(first, rotated);
    for (x, y) in [(0, 0), (31, 63), (127, 127)] {
        let offset = first.offset(0, x, y, 0).unwrap();
        assert_eq!(rotated.offset(0, x, y, 0).unwrap(), offset ^ 0x300);
    }
}

/// The rows `touched_rows` gives for an XOR layout hold every row with an element byte in the
/// ranges, and its span every byte of those rows: the bands of block rows it works in are more
/// than the rows touched, never fewer.
#[test]
fn touched_rows_of_xor_layouts_cover_the_rows_the_ranges_touch() {
    let mut seed = 11;
    let config = PipeConfig::DEFAULT;
    let mut cases = vec![];
    for swizzle in XOR_MODES {
        cases.push(desc(259, 137, 7, 4, swizzle));
        cases.push(Desc {
            depth: 3,
            block: 4,
            ..desc(150, 90, 5, 16, swizzle)
        });
    }
    for swizzle in [
        Swizzle::SW_64KB_S_X,
        Swizzle::SW_4KB_S_X,
        Swizzle::SW_64KB_R_X,
    ] {
        cases.push(Desc {
            dimension: Dimension::Tex3d,
            depth: 9,
            ..desc(70, 40, 4, 2, swizzle)
        });
    }
    let mut partial = 0;
    for d in &cases {
        let l = Layout::new_for(d, config)
            .unwrap()
            .with_pipe_bank_xor(0x1AB, config);
        let n = d.element_bytes as usize;
        let slices = if d.dimension == Dimension::Tex3d {
            1
        } else {
            d.depth
        };
        for slice in 0..slices {
            for (mip, m) in l.mips.iter().enumerate() {
                let mip = mip as u32;
                // Each row's element bytes.
                let rows: Vec<Vec<usize>> = (0..m.height)
                    .map(|y| {
                        (0..m.depth)
                            .flat_map(|z| (0..m.width).map(move |x| (x, z)))
                            .map(|(x, z)| l.offset(mip, x, y, slice + z).unwrap() as usize)
                            .collect()
                    })
                    .collect();
                for _ in 0..8 {
                    let from = lcg(&mut seed) as usize % l.size as usize;
                    let ranges = [(
                        from,
                        (from + 1 + lcg(&mut seed) as usize % 3000).min(l.size as usize),
                    )];
                    let (got, span) = l.touched_rows(mip, slice, &ranges).unwrap();
                    for (y, at) in rows.iter().enumerate() {
                        let hit = at.iter().any(|&a| a < ranges[0].1 && ranges[0].0 < a + n);
                        assert!(!hit || got.contains(&(y as u32)), "{d:?} mip {mip} row {y}");
                        if got.contains(&(y as u32)) {
                            assert!(at.iter().all(|&a| span.start <= a && a + n <= span.end));
                        }
                    }
                    assert!(span.end <= l.size as usize);
                    partial += usize::from(!got.is_empty() && got.len() < m.height as usize);
                }
            }
        }
    }
    assert!(partial > 50, "only {partial} partial row ranges");
}

/// A band of rows of an XOR layout detiles into its rows (`detile_rows`) and into rows packed from
/// the first (`detile_packed_rows`) as the whole detile has them, odd first rows and tails
/// included.
#[test]
fn xor_row_bands_match_the_whole_detile() {
    let config = PipeConfig::DEFAULT;
    for swizzle in XOR_MODES {
        for e in [0u32, 2, 4] {
            let d = Desc {
                depth: 2,
                ..desc(131, 77, 6, 1 << e, swizzle)
            };
            let l = Layout::new_for(&d, config)
                .unwrap()
                .with_pipe_bank_xor(0x55, config);
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i * 31 + i / 251) as u8)
                .collect();
            let n = d.element_bytes as usize;
            for slice in 0..2 {
                for (mip, m) in l.mips.iter().enumerate() {
                    let mip = mip as u32;
                    let row = m.width as usize * n + 7;
                    let len = row * m.height as usize;
                    let mut whole = vec![0u8; len];
                    l.detile(&tiled, mip, slice, &mut whole, row, len).unwrap();
                    let lo = m.height / 3;
                    let band = lo..(lo + 1).max(m.height * 2 / 3);
                    let mut part = vec![0xcc; len];
                    l.detile_rows(&tiled, mip, slice, &mut part, row, len, band.clone())
                        .unwrap();
                    let mut packed = vec![0xcc; row * band.len()];
                    l.detile_packed_rows(&tiled, mip, slice, &mut packed, row, band.clone())
                        .unwrap();
                    for y in 0..m.height {
                        let r = y as usize * row..y as usize * row + m.width as usize * n;
                        if band.contains(&y) {
                            assert_eq!(
                                part[r.clone()],
                                whole[r.clone()],
                                "{d:?} mip {mip} row {y}"
                            );
                            let p = (y - band.start) as usize * row;
                            assert_eq!(packed[p..p + r.len()], whole[r], "{d:?} mip {mip} row {y}");
                        } else {
                            assert!(
                                part[r].iter().all(|&b| b == 0xcc),
                                "{d:?} mip {mip} row {y}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The water read-back's shape in BareMetalVI's test (ba2fa6d9 by theappartment): a 256x256
/// R32_FLOAT texture in `SW_64KB_D_X`, as `texback` lays out the ocean's height map in title memory.
/// Tiled and detiled through the texture's layout, every texel comes back, and it is spread over
/// the four 64 KiB blocks of the texture as the equations say.
#[test]
fn the_water_height_map_shape_round_trips() {
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 256,
        height: 256,
        depth_or_array: 1,
        mips: 1,
        format: 41,
        samples: 1,
        swizzle: Swizzle::SW_64KB_D_X,
    };
    for config in [PipeConfig::DEFAULT, PipeConfig::SERIES_X] {
        let t = Texture::new_for(&desc, config).unwrap();
        let l = &t.planes[0].layout;
        assert!(l.addressable());
        assert_eq!(l.size, 4 << 16);
        let heights: Vec<u8> = (0..256u32 * 256)
            .flat_map(|i| (i as f32 / 255.0).to_le_bytes())
            .collect();
        let mut tiled = vec![0u8; l.size as usize];
        l.tile(&mut tiled, 0, 0, &heights, 256 * 4, heights.len())
            .unwrap();
        for (x, y) in [(0, 0), (1, 0), (0, 1), (17, 200), (255, 255)] {
            let at = l.offset(0, x, y, 0).unwrap() as usize;
            let i = (y * 256 + x) as usize * 4;
            assert_eq!(tiled[at..at + 4], heights[i..i + 4], "{config:?} ({x},{y})");
        }
        let mut back = vec![0u8; heights.len()];
        l.detile(&tiled, 0, 0, &mut back, 256 * 4, heights.len())
            .unwrap();
        assert_eq!(back, heights, "{config:?}");
    }
}

/// `MANGROVE_TEXTURE_PIPES`' form: `<pipes>x<packers>`, powers of two the tables have.
#[test]
fn pipe_configurations_parse() {
    assert_eq!(PipeConfig::parse("8x4"), Some(PipeConfig::DEFAULT));
    assert_eq!(PipeConfig::parse(" 32x8 "), Some(PipeConfig::SERIES_X));
    assert_eq!(
        PipeConfig::parse("1x1"),
        Some(PipeConfig {
            pipes_log2: 0,
            packers_log2: 0
        })
    );
    for bad in [
        "",
        "8",
        "x4",
        "8x",
        "6x4",
        "8x0",
        "2x16",
        "128x8",
        "eightxfour",
    ] {
        assert_eq!(PipeConfig::parse(bad), None, "{bad}");
    }
}
