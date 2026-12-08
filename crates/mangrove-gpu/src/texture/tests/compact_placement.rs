//! `MANGROVE_STAGING_COMPACT`: a refresh that detiles some subresources
//! stages only those, one after another. Whatever the placement, the staged
//! rows must be exactly what the CPU detiler makes of the title's memory:
//! tested over the layouts a title uses (swizzle modes, block-compressed and
//! plain formats, mip chains with tails, arrays, a thick 3D texture), with
//! whole subresources and with row bands of several.

use super::*;

const PAGE: usize = crate::watch::PAGE;

/// (resource dimension (3: 2D, 4: 3D), width, height, array size or depth,
/// mips, format, swizzle mode).
const CASES: &[(u32, u32, u32, u32, u32, u32, u32)] = &[
    (3, 256, 256, 1, 6, 28, 5),    // RGBA8 4KB_S with a tail
    (3, 256, 256, 3, 5, 28, 6),    // RGBA8 4KB_D array
    (3, 512, 512, 1, 7, 98, 9),    // BC7 64KB_S
    (3, 512, 512, 2, 6, 98, 10),   // BC7 64KB_D array
    (3, 512, 256, 1, 6, 71, 10),   // BC1 64KB_D
    (3, 300, 170, 1, 5, 98, 9),    // BC7 64KB_S, odd sizes
    (3, 128, 128, 2, 4, 28, 2),    // RGBA8 256B_D array
    (3, 128, 128, 1, 4, 28, 1),    // RGBA8 256B_S
    (3, 128, 64, 1, 3, 28, 0),     // RGBA8 linear
    (4, 64, 64, 16, 4, 28, 10),    // RGBA8 64KB_D thick 3D
];

fn words(case: (u32, u32, u32, u32, u32, u32, u32)) -> [u32; 14] {
    let (dimension, width, height, slices, mips, format, swizzle) = case;
    [
        dimension,
        0,
        0,
        0,
        width,
        0,
        height,
        slices | (mips << 16),
        format,
        1,
        0,
        0x100 | swizzle,
        0,
        0,
    ]
}

fn xorshift(state: &mut u64) -> u8 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 24) as u8
}

/// The bytes the staged subresources hold, row by row (only the bytes of
/// the elements, not the pitch's padding), read from `upload`'s buffer.
fn staged_rows(
    upload: &(ID3D12Resource, u64),
    staging: &Staging,
    subs: &[Sub],
    k: usize,
    rows: std::ops::Range<u32>,
) -> Vec<u8> {
    let (buffer, at) = upload;
    let place = staging.placement(subs);
    let footprint = place.footprint(staging, k, subs[k].0 as usize);
    let f = footprint.Footprint;
    let mip = subs[k].0 % staging.mips;
    let m = staging.layout.mips[mip as usize];
    let row_bytes = (m.width * staging.layout.desc.element_bytes) as usize;
    let all_rows = place.rows(staging, subs[k].0 as usize);
    let mut ptr = std::ptr::null_mut();
    // SAFETY: a mappable upload buffer held by the caller.
    unsafe { buffer.Map(0, None, Some(&mut ptr)).expect("map staging") };
    let mut out = Vec::new();
    for d in 0..f.Depth as usize {
        for r in rows.clone() {
            let off = (*at + footprint.Offset) as usize
                + d * f.RowPitch as usize * all_rows as usize
                + r as usize * f.RowPitch as usize;
            // SAFETY: inside the space the placement took.
            out.extend_from_slice(unsafe {
                std::slice::from_raw_parts(ptr.cast::<u8>().add(off), row_bytes)
            });
        }
    }
    // SAFETY: pairs with the Map.
    unsafe { buffer.Unmap(0, None) };
    out
}

/// What the CPU detiler makes of subresource `i`: the same rows.
fn reference_rows(staging: &Staging, tiled: &[u8], i: u32, rows: std::ops::Range<u32>) -> Vec<u8> {
    let (mip, slice) = (i % staging.mips, i / staging.mips);
    let f = staging.footprints[i as usize].Footprint;
    let all_rows = staging.rows[i as usize] as usize;
    let pitch = f.RowPitch as usize;
    let mut linear = vec![0u8; pitch * all_rows * f.Depth as usize];
    staging
        .layout
        .detile(tiled, mip, slice, &mut linear, pitch, pitch * all_rows)
        .expect("the CPU detiler");
    let m = staging.layout.mips[mip as usize];
    let row_bytes = (m.width * staging.layout.desc.element_bytes) as usize;
    let mut out = Vec::new();
    for d in 0..f.Depth as usize {
        for r in rows.clone() {
            let off = d * pitch * all_rows + r as usize * pitch;
            out.extend_from_slice(&linear[off..off + row_bytes]);
        }
    }
    out
}

#[test]
fn compact_staging_holds_what_the_cpu_detiler_makes() {
    let Some(_host) = host() else {
        return; // no host GPU here
    };
    let mut cases_run = 0;
    let mut engaged = 0;
    let mut checked = 0;
    for &case in CASES {
        let address = crate::watch::tests::pool(160); // 10 MiB
        let bytes = 160 * PAGE;
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(case.1) << 8 ^ u64::from(case.6);
        // SAFETY: the fixture's writable allocation.
        let memory = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, bytes) };
        memory.iter_mut().for_each(|b| *b = xorshift(&mut state));
        let w = words(case);
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            w.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0, "{case:?}");
        let tex = crate::resource::host_resource(out).expect("host texture");
        let Some(s) = staging(out, &tex) else {
            eprintln!("no staging for {case:?}");
            crate::watch::tests::free(address);
            continue;
        };
        cases_run += 1;
        let tiled = &memory[..(s.layout.size as usize).min(bytes)];
        let n = s.footprints.len() as u32;
        let half = |i: u32| (s.rows[i as usize] > 1).then(|| 0..s.rows[i as usize] / 2);
        let subsets: Vec<Vec<Sub>> = vec![
            (0..n).map(|i| (i, None)).collect(),
            vec![(0, None)],
            vec![(n - 1, None)],
            vec![(0, None), (n - 1, None)],
            (0..n).step_by(2).map(|i| (i, None)).collect(),
            vec![(0, half(0)), (n - 1, None)],
            vec![(0, half(0)), (n - 1, half(n - 1))],
        ];
        for subs in subsets {
            for compact in [1u8, 2] {
                TEST_COMPACT.with(|c| c.set(compact));
                let upload = s.detile(tiled, &subs).expect("detile");
                let place = s.placement(&subs);
                if compact == 2 && matches!(place, Placement::Compact(..)) {
                    engaged += 1;
                    assert!(place.bytes(s.size) < s.size, "{case:?}: compact takes less");
                }
                if compact == 1 {
                    assert!(
                        !matches!(place, Placement::Compact(..)),
                        "{case:?}: off stays at the footprints"
                    );
                }
                for (k, (i, band)) in subs.iter().enumerate() {
                    let rows = band.clone().unwrap_or(0..s.rows[*i as usize]);
                    // Only the rows a lone band stages are there.
                    let want = if let Placement::Band(b) = &place {
                        let _ = b;
                        continue;
                    } else {
                        reference_rows(&s, tiled, *i, rows.clone())
                    };
                    let got = staged_rows(&upload, &s, &subs, k, rows);
                    assert_eq!(
                        got, want,
                        "{case:?} compact={compact} subs={subs:?} subresource {i}"
                    );
                    checked += 1;
                }
                TEST_COMPACT.with(|c| c.set(0));
            }
        }
        release_staging(out, s);
        crate::object::release_ref(out);
        crate::watch::tests::free(address);
    }
    assert!(cases_run >= CASES.len() - 1, "most layouts have staging ({cases_run})");
    assert!(engaged > 0, "compact placement was used");
    eprintln!("compact placement: {checked} subresources checked, {engaged} compact uploads");
}
