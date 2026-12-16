//! Typed buffer views made raw (`TARPON_TYPED_AS_RAW`) against the host's
//! own typed views and a model of D3D12's conversions: every format the
//! shader converts, loads through shader and unordered views and stores,
//! inside and outside the view, from element offsets that put sub-dword
//! elements at every phase.

use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::host::{Dispatch, Host, Root, Stride, View, view_strides};
use super::typed_raw::{TypedRawFormat, layout, numeric, typed_raw_format, with_typed_as_raw};
use super::{HostShader, typed_buffer_tests};

/// Lanes of the round-trip program (`typed_buffer_tests`): each stores its
/// four dwords to its element of the typed UAV, loads the element back
/// through the UAV and its element of the typed SRV.
const LANES: usize = 32;

fn half_to_f32(h: u32) -> u32 {
    let (sign, e, m) = ((h >> 15 & 1) << 31, h >> 10 & 31, h & 0x3FF);
    match (e, m) {
        (0, 0) => sign,
        (0, _) => {
            // A denormal: normalised.
            let lead = 31 - m.leading_zeros();
            sign | (lead + 127 - 24) << 23 | (m << (23 - lead) & 0x7F_FFFF)
        }
        (31, 0) => sign | 0x7F80_0000,
        (31, _) => sign | 0x7FC0_0000 | m << 13,
        _ => sign | (e + 112) << 23 | m << 13,
    }
}

/// The field of `width` bits at bit `at` of `bytes`.
fn bits_at(bytes: &[u8], at: u32, width: u32) -> u32 {
    let mut x = 0u64;
    for k in 0..8 {
        x |= u64::from(*bytes.get((at / 8) as usize + k).unwrap_or(&0)) << (8 * k);
    }
    ((x >> (at % 8)) & ((1u64 << width) - 1)) as u32
}

/// What D3D12 loads from element `element` of a typed view of `count`
/// elements from element `first` of `data`: four channels' bits.
pub(super) fn model_load(
    data: &[u32],
    f: TypedRawFormat,
    first: u32,
    count: u32,
    element: u32,
) -> [u32; 4] {
    let integer = matches!(f.numeric, numeric::UINT | numeric::SINT);
    let one = if integer { 1 } else { 1.0f32.to_bits() };
    let mut out = [0, 0, 0, one];
    let widths = f.widths();
    let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
    let at = ((first + element) * f.element) as usize;
    let mut bit = 0;
    for (n, &w) in widths.iter().enumerate() {
        let field = bits_at(&bytes[at.min(bytes.len())..], bit, w);
        bit += w;
        let signed = ((field << (32 - w)) as i32) >> (32 - w);
        let value = match f.numeric {
            numeric::UINT => field,
            numeric::SINT => signed as u32,
            numeric::UNORM => {
                ((f64::from(field) / f64::from((1u64 << w) as u32 - 1)) as f32).to_bits()
            }
            numeric::SNORM => {
                let top = (1i32 << (w - 1)) - 1;
                ((f64::from(signed.max(-top)) / f64::from(top)) as f32).to_bits()
            }
            _ => match w {
                32 => field,
                16 => half_to_f32(field),
                _ => half_to_f32(field << (15 - w)),
            },
        };
        // Blue lies first in B8G8R8A8.
        let ch = if f.layout == layout::B8G8R8A8 {
            [2, 1, 0, 3][n]
        } else {
            n
        };
        out[ch] = if element < count { value } else { 0 };
    }
    out
}

/// The bytes D3D12 stores for the four whole values `x` in an element of
/// format `f`: integers clamped to their channel, floats as they are or
/// as halves to nearest even, normalised ones clamped, scaled and rounded
/// half away from zero (in f32, as the specification's steps are).
pub(super) fn model_store(f: TypedRawFormat, x: [u32; 4]) -> Vec<u8> {
    let mut element = 0u128;
    let mut bit = 0;
    for (n, &w) in f.widths().iter().enumerate() {
        let ch = if f.layout == layout::B8G8R8A8 {
            [2, 1, 0, 3][n]
        } else {
            n
        };
        let (x, mask) = (x[ch], ((1u64 << w) - 1) as u32);
        let v = f32::from_bits(x);
        let field = match f.numeric {
            numeric::UINT => x.min(mask),
            numeric::SINT => {
                i64::from(x as i32).clamp(-(1 << (w - 1)), (1 << (w - 1)) - 1) as u32 & mask
            }
            numeric::UNORM => {
                let t = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
                (t * mask as f32 + 0.5) as u32
            }
            numeric::SNORM => {
                let t = if v.is_nan() { 0.0 } else { v.clamp(-1.0, 1.0) };
                let y = t * (mask >> 1) as f32;
                ((y + if y >= 0.0 { 0.5 } else { -0.5 }) as i32) as u32 & mask
            }
            _ => match w {
                32 => x,
                16 => super::lower::narrow::model(x) & 0xFFFF,
                _ => small_float(x, w),
            },
        };
        element |= u128::from(field) << bit;
        bit += w;
    }
    element.to_le_bytes()[..f.element as usize].to_vec()
}

/// The float `x` as D3D12 stores it in an unsigned float of `w` bits (11
/// or 10), as DirectXMath's `XMStoreFloat3PK` does: to nearest even.
fn small_float(x: u32, w: u32) -> u32 {
    let drop = 28 - w;
    let (inf, a) = (31 << (w - 5), x & 0x7FFF_FFFF);
    if a > 0x7F80_0000 {
        return (1 << w) - 1;
    }
    if x >> 31 != 0 {
        return 0;
    }
    if a == 0x7F80_0000 {
        return inf;
    }
    let i = if x < 0x3880_0000 {
        let shift = 113 - (x >> 23);
        if shift >= 24 {
            0
        } else {
            (0x80_0000 | x & 0x7F_FFFF) >> shift
        }
    } else {
        x.wrapping_add(0xC800_0000)
    };
    let r = (i + ((1 << (drop - 1)) - 1) + (i >> drop & 1)) >> drop;
    r.min(inf - 1)
}

fn shader(raw: bool) -> HostShader {
    with_typed_as_raw(raw, typed_buffer_tests::shader)
}

/// Equal, or both NaNs of a float format (hosts differ in a NaN's bits).
fn same(a: u32, b: u32, float: bool) -> bool {
    let nan = |x: u32| x & 0x7F80_0000 == 0x7F80_0000 && x & 0x7F_FFFF != 0;
    a == b || float && nan(a) && nan(b)
}

fn mix(i: u32) -> u32 {
    let mut x = i.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^ x >> 13
}

#[test]
fn the_lowering_reads_typed_views_through_raw_handles() {
    let lowered = with_typed_as_raw(true, typed_buffer_tests::lowered);
    let calls = lowered.typed_buffer_calls;
    assert_eq!(
        calls.loads.iter().map(Vec::len).sum::<usize>(),
        0,
        "no typed loads"
    );
    assert_eq!(
        calls.stores.iter().map(Vec::len).sum::<usize>(),
        0,
        "no typed stores"
    );
    assert!(lowered.half_views.is_empty());
    assert_eq!(
        lowered.root_srvs,
        [super::VIEW_STRIDES],
        "the view-stride table is read"
    );
    // Without the switch the translation is the one before.
    let off = with_typed_as_raw(false, typed_buffer_tests::lowered);
    assert_eq!(
        off.typed_buffer_calls
            .loads
            .iter()
            .map(Vec::len)
            .sum::<usize>(),
        4
    );
}

#[test]
fn typed_as_raw_validates() {
    let mut shader = shader(true);
    let Ok(mut validator) = super::validator::Validator::load(None) else {
        eprintln!("no dxil.dll; DXIL validation skipped");
        return;
    };
    validator
        .validate(&mut shader.dxil)
        .expect("the typed-as-raw module validates");
}

/// One run of the round trip: the typed UAV's buffer after it, and the
/// program's output.
#[allow(clippy::too_many_arguments)]
fn run(
    host: &Host,
    shader: &HostShader,
    raw: bool,
    format: DXGI_FORMAT,
    bytes: u32,
    (first, count): (u32, u32),
    (uav_data, srv_data, input): (&[u32], &[u32], &[u32]),
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let (root, pso) = host.compute_pipeline(shader)?;
    let typed = |data, uav| View::TypedAt {
        data,
        format,
        bytes,
        first,
        count,
        uav,
        raw,
    };
    let views = [
        typed(uav_data, true),
        View::Buffer {
            data: input,
            stride: Stride::Raw,
        },
        View::RawUav(12 * LANES as u32),
        typed(srv_data, false),
    ];
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        ud[u.index as usize] = 32 * u32::from(u.slot);
    }
    let mut words = host.dispatch(
        &root,
        &pso,
        &Dispatch {
            roots: vec![
                (0, Root::Constants(ud)),
                (
                    1,
                    Root::View {
                        srv: true,
                        data: view_strides(&views),
                    },
                ),
            ],
            views: &views,
            samplers: &[],
            groups: [1, 1, 1],
        },
    )?;
    let out = words.pop().ok_or("no output")?;
    Ok((words.pop().ok_or("no typed buffer")?, out))
}

#[test]
fn typed_views_made_raw_load_and_store_as_typed_views_do() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return;
    };
    let (typed, raw) = (shader(false), shader(true));
    let floats: Vec<u32> = [
        0.0f32, 1.0, -1.0, 0.5, 0.25, 0.75, 2.0, -0.5, 0.1, 0.9999, 1.0e-3, 100.5, -3.0, 0.3, 0.7,
        -0.2, 0.002, 0.498, 0.502, -0.999, 0.33333334, 65504.0, 1.0e-6, -0.0,
    ]
    .iter()
    .map(|f| f.to_bits())
    .chain([0x7F80_0000, 0xFF80_0000, 0x7FC0_0000])
    .collect();
    let ints: Vec<u32> = vec![
        0,
        1,
        2,
        3,
        127,
        128,
        255,
        256,
        511,
        1023,
        1024,
        32767,
        32768,
        65535,
        65536,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFF,
        0xFFFF_FF80,
        0xFFFF_8000,
        0xFFFF_FFFE,
        77,
        200,
        40000,
    ];
    // Elements in each buffer; the views start `first` in, so that those
    // of 1 and 2 bytes start at every byte of a dword in turn.
    const ELEMENTS: u32 = 48;
    let mut ran = 0;
    let mut differences = Vec::new();
    for dxgi in 0..100u32 {
        let Some(f) = typed_raw_format(dxgi) else {
            continue;
        };
        let format = DXGI_FORMAT(dxgi as i32);
        let integer = matches!(f.numeric, numeric::UINT | numeric::SINT);
        let float = !integer;
        for (first, count) in [(0, 40), (3, 20), (6, 21), (9, 7)] {
            let dwords = (ELEMENTS * f.element).div_ceil(4) as usize;
            let uav_data: Vec<u32> = (0..dwords as u32).map(|i| 0xA5C3_0000 | i).collect();
            let srv_data: Vec<u32> = (0..dwords as u32).map(|i| mix(i ^ dxgi << 16)).collect();
            let source = if integer { &ints } else { &floats };
            let input: Vec<u32> = (0..4 * LANES)
                .map(|i| source[(i * 7 + i / 4) % source.len()])
                .collect();
            let what = format!("format {dxgi} from element {first}, {count} elements");
            let data = (&uav_data[..], &srv_data[..], &input[..]);
            let (buffer, out) = run(&host, &raw, true, format, f.element, (first, count), data)
                .unwrap_or_else(|e| panic!("{what}: raw: {e}"));
            // The model: loads through the SRV, and through the UAV of what
            // the stores left; nothing written outside the view.
            for lane in 0..LANES {
                let want = model_load(&srv_data, f, first, count, lane as u32);
                assert!(
                    (0..4).all(|ch| same(out[12 * lane + 8 + ch], want[ch], float)),
                    "{what}: SRV element {lane}: {:x?}, want {want:x?}",
                    &out[12 * lane + 8..12 * lane + 12]
                );
                let want = model_load(&buffer, f, first, count, lane as u32);
                assert!(
                    (0..4).all(|ch| same(out[12 * lane + 4 + ch], want[ch], float)),
                    "{what}: UAV element {lane}: {:x?}, want {want:x?} of {:x?}",
                    &out[12 * lane + 4..12 * lane + 8],
                    &input[4 * lane..4 * lane + 4]
                );
                assert_eq!(
                    out[12 * lane..12 * lane + 4],
                    input[4 * lane..4 * lane + 4],
                    "{what}: lane {lane}"
                );
            }
            let bytes = |d: &[u32]| d.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
            let (before, after) = (bytes(&uav_data), bytes(&buffer));
            let view = (first * f.element) as usize
                ..((first + count.min(LANES as u32)) * f.element) as usize;
            for (at, (b, a)) in before.iter().zip(&after).enumerate() {
                assert!(
                    view.contains(&at) || a == b,
                    "{what}: byte {at} outside the stores changed: {b:#x} to {a:#x}"
                );
            }
            // What the stores left: D3D12's conversions of each lane's values.
            for lane in 0..(count as usize).min(LANES) {
                let x: [u32; 4] = input[4 * lane..4 * lane + 4].try_into().unwrap();
                let at = (first as usize + lane) * f.element as usize;
                let (got, want) = (&after[at..at + f.element as usize], model_store(f, x));
                let nan = float
                    && f.numeric == numeric::FLOAT
                    && x.iter().any(|&x| f32::from_bits(x).is_nan());
                assert!(
                    got == want || nan,
                    "{what}: element {lane} stored {got:x?}, want {want:x?} of {x:x?}"
                );
            }
            ran += 1;
            // The host's own typed views, where it has them.
            if !host.typed_buffer_access(format, false) {
                continue;
            }
            let Ok((typed_buffer, typed_out)) = run(
                &host,
                &typed,
                false,
                format,
                f.element,
                (first, count),
                data,
            ) else {
                continue;
            };
            let inside = (count as usize).min(LANES);
            let stored = (0..after.len())
                .filter(|at| bytes(&typed_buffer)[*at] != after[*at])
                .count();
            let loaded = (0..12 * inside)
                .filter(|&i| !same(typed_out[i], out[i], float))
                .count();
            let outside = (12 * inside..12 * LANES)
                .filter(|&i| !same(typed_out[i], out[i], float))
                .count();
            // Loads of the same bytes must agree with the host's; what the
            // host's own stores round differently is only listed.
            for lane in 0..LANES {
                for i in 12 * lane + 8..12 * lane + 12 {
                    assert!(
                        same(typed_out[i], out[i], float),
                        "{what}: SRV element {lane}: {:x} raw, {:x} typed",
                        out[i],
                        typed_out[i]
                    );
                }
            }
            assert_eq!(outside, 0, "{what}: elements outside the view");
            // Integers, those past their channel's range too (clamped):
            // the host's own stores agree.
            assert!(
                !integer || stored + loaded == 0,
                "{what}: integer stores differ from the typed view's"
            );
            if stored + loaded + outside > 0 {
                differences.push(format!(
                    "{what}: {stored} stored bytes, {loaded} loaded dwords inside, {outside} outside differ from the typed view's"
                ));
                if differences.len() <= 12 {
                    for lane in 0..LANES {
                        let (a, b) = (
                            &typed_out[12 * lane..12 * lane + 12],
                            &out[12 * lane..12 * lane + 12],
                        );
                        if (0..12).any(|i| !same(a[i], b[i], float)) {
                            eprintln!("{what}: lane {lane}: typed {a:x?}\n   raw {b:x?}");
                            break;
                        }
                    }
                }
            }
        }
    }
    assert!(ran > 0);
    eprintln!(
        "{ran} cases ran; {} differ from the host's typed views",
        differences.len()
    );
    for d in &differences {
        eprintln!("{d}");
    }
    // (Known on Metal: a normalised store whose scaled value rounds onto a
    // half in f32, and halves below the f16 normals, which it truncates.)
}

/// A synthetic program of `native` lowered with typed views made raw or
/// not, for a draw.
fn stage(
    native: &crate::native::NativeProgram,
    inputs: Vec<super::container::SigElement>,
    outputs: Vec<super::container::SigElement>,
    raw: bool,
) -> HostShader {
    use crate::{io, ir, resource, structure};
    with_typed_as_raw(raw, || {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        let io = io::raise(&p, native).expect("io");
        let l = super::lower::lower(&super::lower::Parts {
            halves_rendezvous: false,
            halves_first_meet: false,
            halves_reduce_meet: false,
            halves_wide_meet: false,
            halves_free_flow: false,
            halves_exchange: 0,
            depth_bounds: false,
            halves_paired: false,
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs,
            outputs,
            prims: Vec::new(),
            mesh_stride: 0,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            racy_minmax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            uav_size_level0: false,
            host_wave32: false,
            view_marks: false,
            write_marks: Default::default(),
            bounds_proof: Default::default(),
        })
        .expect("lower");
        HostShader {
            stage: native.stage,
            dxil: l.dxil,
            user_data: l.user_data,
            samplers: l.samplers,
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_srv_bytes: l.root_srv_bytes,
            memory: l.memory,
            memory_writes: l.memory_writes,
            memory_stores: l.memory_stores,
            view_addresses: l.view_addresses,
            heap: l.heap,
            heap_writes: l.heap_writes,
            heap_index_sources: Vec::new(),
            view_marks: false,
            half_views: l.half_views,
        }
    })
}

fn sig(name: &str, kind: u8, interp: u8) -> super::container::SigElement {
    super::container::SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    }
}

/// A program of `stage` whose user data s0 is a table with one typed SRV.
fn with_table(
    stage: crate::native::HwStage,
    io: crate::native::StageIo,
    code: &[u32],
) -> crate::native::NativeProgram {
    use crate::native::{NativeProgram, ResourceType, RootParam, RootType, UsedResource};
    NativeProgram {
        stage,
        wave64: true,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io,
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Draws with `vs` and `ps`, one of which reads the typed view `buffer`
/// at heap index 0 through a table: the target's texels.
fn draw_typed(
    host: &Host,
    (vs, ps): (&HostShader, &HostShader),
    buffer: super::host::DrawBuffer,
    vertices: &[f32],
    size: (u32, u32),
) -> Result<Vec<[f32; 4]>, String> {
    use super::host::{Draw, with_draw_buffers};
    let (root, pso) = host.pipeline(vs, ps)?;
    let view = View::TypedAt {
        data: &[],
        format: buffer.format,
        bytes: buffer.bytes,
        first: buffer.first,
        count: buffer.count,
        uav: false,
        raw: buffer.raw,
    };
    // A constants parameter a stage (the table's place in the heap: 0),
    // then the view-stride table where a stage reads it.
    let mut roots: Vec<(u32, Root)> = [vs, ps]
        .iter()
        .enumerate()
        .map(|(n, s)| {
            (
                n as u32,
                Root::Constants(vec![0; s.user_data_dwords().max(1) as usize]),
            )
        })
        .collect();
    if vs.root_srvs.contains(&super::VIEW_STRIDES) || ps.root_srvs.contains(&super::VIEW_STRIDES) {
        roots.push((
            2,
            Root::View {
                srv: true,
                data: view_strides(&[view]),
            },
        ));
    }
    with_draw_buffers(vec![buffer], || {
        host.draw(
            &root,
            &pso,
            &Draw {
                roots,
                textures: &[],
                samplers: &[],
                vertices,
                stride: if vertices.is_empty() { 0 } else { 16 },
                size,
                mesh_groups: 0,
            },
        )
    })
}

/// A vertex shader passing its position attribute on.
fn pass_vs(raw: bool) -> HostShader {
    use crate::native::{HwStage, NativeProgram, StageIo, Usage, VsInput};
    let code = [
        0xF800_08CFu32,
        0x0706_0504, // exp pos0, v4, v5, v6, v7 done
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: vec![VsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xF,
                vgpr: 4,
            }],
            outputs: Vec::new(),
        },
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    stage(
        &native,
        vec![sig("POSITION", 0, 0)],
        vec![sig("SV_Position", 3, 4)],
        raw,
    )
}

/// A pixel shader loading element `floor(SV_Position.x)` of the typed
/// view and exporting its four channels.
fn load_ps(raw: bool) -> HostShader {
    use crate::native::{HwStage, StageIo};
    let code = [
        0xBE84_0300u32, // s_mov_b32 s4, s0
        0xBE85_0380,    // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0x7E02_0F00, // v_cvt_u32_f32 v1, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE00C_2000,
        0x8002_0401, // buffer_load_format_xyzw v[4:7], v1, s[8:11], 0 idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_180F,
        0x0706_0504, // exp mrt0, v4, v5, v6, v7 done vm
        0xBF81_0000, // s_endpgm
    ];
    let io = StageIo::Ps {
        inputs: Vec::new(),
        input_addr: 1 << 8,
        db_shader_control: 0,
        patches: Vec::new(),
    };
    stage(
        &with_table(HwStage::Ps, io, &code),
        vec![sig("SV_Position", 3, 4)],
        vec![sig("SV_Target", 16, 0)],
        raw,
    )
}

/// A float that a host may not carry through a render target as it is.
fn fragile(bits: u32) -> bool {
    let e = bits >> 23 & 0xFF;
    e == 0xFF || e == 0 && bits << 1 != 0
}

#[test]
fn pixel_shaders_load_typed_views_made_raw() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return;
    };
    const WIDTH: u32 = 16;
    let full = [
        -1.0f32, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0,
    ];
    let (mut ran, mut checked, mut against_typed) = (0, 0, 0);
    for dxgi in 0..100u32 {
        let Some(f) = typed_raw_format(dxgi) else {
            continue;
        };
        let format = DXGI_FORMAT(dxgi as i32);
        for (first, count) in [(0, 16), (3, 11), (6, 5)] {
            let what = format!("format {dxgi} from element {first}, {count} elements");
            let dwords = (32 * f.element).div_ceil(4);
            let data: Vec<u32> = (0..dwords).map(|i| mix(i ^ dxgi << 16)).collect();
            let buffer = |raw| super::host::DrawBuffer {
                data: data.clone(),
                format,
                bytes: f.element,
                first,
                count,
                raw,
            };
            let got = draw_typed(
                &host,
                (&pass_vs(true), &load_ps(true)),
                buffer(true),
                &full,
                (WIDTH, 1),
            )
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            for (x, texel) in got.iter().enumerate() {
                let want = model_load(&data, f, first, count, x as u32);
                for ch in 0..4 {
                    if !fragile(want[ch]) {
                        assert_eq!(
                            texel[ch].to_bits(),
                            want[ch],
                            "{what}: pixel {x}, channel {ch}"
                        );
                        checked += 1;
                    }
                }
            }
            ran += 1;
            if !host.typed_buffer_access(format, false) {
                continue;
            }
            // The host's own typed view, whatever a target does to the bits.
            if let Ok(typed) = draw_typed(
                &host,
                (&pass_vs(false), &load_ps(false)),
                buffer(false),
                &full,
                (WIDTH, 1),
            ) {
                let bits = |t: &[[f32; 4]]| {
                    t.iter()
                        .flatten()
                        .map(|x| x.to_bits())
                        .collect::<Vec<u32>>()
                };
                let (a, b) = (bits(&typed), bits(&got));
                let float = !matches!(f.numeric, numeric::UINT | numeric::SINT);
                assert!(
                    a.iter().zip(&b).all(|(&a, &b)| same(a, b, float)),
                    "{what}: typed {a:x?}\n raw {b:x?}"
                );
                against_typed += 1;
            }
        }
    }
    eprintln!(
        "{ran} cases ran, {checked} channels checked against the model, {against_typed} cases against the host's typed views"
    );
    assert!(ran > 0 && checked > 0);
}

/// A vertex shader whose position is element `SV_VertexID` of the typed
/// view.
fn load_vs(raw: bool) -> HostShader {
    use crate::native::{HwStage, StageIo};
    let code = [
        0xBE84_0300u32, // s_mov_b32 s4, s0
        0xBE85_0380,    // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE00C_2000,
        0x8002_0400, // buffer_load_format_xyzw v[4:7], v0, s[8:11], 0 idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_08CF,
        0x0706_0504, // exp pos0, v4, v5, v6, v7 done
        0xBF81_0000, // s_endpgm
    ];
    let io = StageIo::Vs {
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    stage(
        &with_table(HwStage::Vs, io, &code),
        Vec::new(),
        vec![sig("SV_Position", 3, 4)],
        raw,
    )
}

/// A pixel shader exporting 1 in every channel.
fn one_ps() -> HostShader {
    use crate::native::{HwStage, NativeProgram, StageIo};
    let code = [
        0x7E08_02F2u32, // v_mov_b32 v4, 1.0
        0xF800_180F,
        0x0404_0404, // exp mrt0, v4, v4, v4, v4 done vm
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    stage(
        &native,
        vec![sig("SV_Position", 3, 4)],
        vec![sig("SV_Target", 16, 0)],
        true,
    )
}

#[test]
fn vertex_shaders_load_typed_views_made_raw() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return;
    };
    const SIZE: (u32, u32) = (8, 8);
    let ps = one_ps();
    // Three vertices' positions as each format holds them, from element 2
    // on (so that small elements start inside a dword): corners of the
    // square from -1 or from 0 (formats without negative values) to 1.
    let positions = |low: f32| [[low, low], [low, 1.0], [1.0, low]];
    let covered = |texels: &[[f32; 4]]| texels.iter().map(|t| t[0] == 1.0).collect::<Vec<bool>>();
    // What the triangles cover, from positions in memory of ours.
    // (A vertex outside a view without a fourth channel reads that
    // channel's 1: the point 0, 0, as from memory holding it.)
    let reference = |low: f32, vertices: usize, one: bool| {
        let mut data = vec![0u32; 2 * 16 / 4];
        for p in positions(low).iter().take(vertices) {
            data.extend([p[0], p[1], 0.0, 1.0].map(f32::to_bits));
        }
        let count = if one && vertices < 3 {
            data.extend([0.0, 0.0, 0.0, 1.0f32].map(f32::to_bits));
            3
        } else {
            vertices as u32
        };
        data.resize(64, 0);
        let buffer = super::host::DrawBuffer {
            data,
            format: DXGI_FORMAT(2),
            bytes: 16,
            first: 2,
            count,
            raw: false,
        };
        covered(
            &draw_typed(&host, (&load_vs(false), &ps), buffer, &[], SIZE)
                .expect("the reference draw"),
        )
    };
    let mut ran = 0;
    for dxgi in 0..100u32 {
        let Some(f) = typed_raw_format(dxgi) else {
            continue;
        };
        // Positions need two channels of numbers between 0 and 1.
        if matches!(f.numeric, numeric::UINT | numeric::SINT) || f.widths().len() < 2 {
            continue;
        }
        let low = if matches!(f.numeric, numeric::UNORM) || f.layout == layout::R11G11B10 {
            0.0
        } else {
            -1.0
        };
        // All three vertices, then the third outside the view (it reads
        // 0, 0, 0 and the format's 1).
        for vertices in [3, 2] {
            let mut bytes = vec![0u8; 2 * f.element as usize];
            for p in positions(low) {
                bytes.extend(model_store(f, [p[0], p[1], 0.0, 1.0].map(f32::to_bits)));
            }
            bytes.resize(bytes.len().next_multiple_of(4) + 16, 0);
            let data: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let buffer = super::host::DrawBuffer {
                data,
                format: DXGI_FORMAT(dxgi as i32),
                bytes: f.element,
                first: 2,
                count: vertices,
                raw: true,
            };
            let got = covered(
                &draw_typed(&host, (&load_vs(true), &ps), buffer, &[], SIZE)
                    .unwrap_or_else(|e| panic!("format {dxgi}: {e}")),
            );
            let want = reference(low, vertices as usize, f.widths().len() < 4);
            assert!(
                want.iter().any(|&c| c) || vertices == 2,
                "format {dxgi}: the reference covers pixels"
            );
            assert_eq!(
                got, want,
                "format {dxgi}, {vertices} vertices inside: the pixels the triangle covers"
            );
            ran += 1;
        }
    }
    eprintln!("{ran} cases ran");
    assert!(ran > 0);
}

/// A compute program (32 lanes) loading `channels` channels of element
/// `lane` of the typed SRV (table 0) into zeroed registers and storing
/// four dwords to `16 * lane` of the raw UAV (table 1). With `picked` the
/// descriptor is loaded at an offset taken from the first lane's index at
/// run time (0), so its handle is not one made in the entry block.
fn load_cs(channels: u32, picked: bool, raw: bool) -> HostShader {
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    let mut code = vec![
        0xBE84_0300u32, // s_mov_b32 s4, s0
        0xBE85_0380,    // s_mov_b32 s5, 0
    ];
    if picked {
        code.extend([
            0x7E28_0500, // v_readfirstlane_b32 s20, v0
            0xF408_0202,
            0x2800_0000, // s_load_dwordx4 s[8:11], s[4:5], s20
        ]);
    } else {
        code.extend([0xF408_0202, 0xFA00_0000]); // s_load_dwordx4 s[8:11], s[4:5], 0x0
    }
    code.extend([
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0403,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0x0
        0x3406_0084, // v_lshlrev_b32 v3, 4, v0
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E0C_0280, // v_mov_b32 v6, 0
        0x7E0E_0280, // v_mov_b32 v7, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE000_2000 | (channels - 1) << 18,
        0x8002_0400, // buffer_load_format_x.. v[4:], v0, s[8:11], 0 idxen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_1000,
        0x8004_0403, // buffer_store_dwordx4 v[4:7], v3, s[16:19], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let param = |slot| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: slot,
        slot,
    };
    let used = |kind, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: slot,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![param(0), param(1)],
        used: vec![used(ResourceType::Srv, 0), used(ResourceType::Uav, 1)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1,
            threads: [32, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    stage(&native, Vec::new(), Vec::new(), raw)
}

/// Loads of one, two and three channels (most of a title's typed loads
/// are of one), through a handle made in the entry block and through one
/// made where the descriptor is picked at run time.
#[test]
fn loads_of_some_channels_read_typed_views_made_raw() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return;
    };
    let mut ran = 0;
    for picked in [false, true] {
        for channels in 1..=4u32 {
            let shader = load_cs(channels, picked, true);
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            for dxgi in 0..100u32 {
                let Some(f) = typed_raw_format(dxgi) else {
                    continue;
                };
                let format = DXGI_FORMAT(dxgi as i32);
                let float = !matches!(f.numeric, numeric::UINT | numeric::SINT);
                for (first, count) in [(0, 40), (5, 27)] {
                    let what = format!(
                        "format {dxgi}, {channels} channels, picked {picked}, from element {first}, {count} elements"
                    );
                    let dwords = (48 * f.element).div_ceil(4);
                    let data: Vec<u32> = (0..dwords)
                        .map(|i| mix(i ^ dxgi << 16 ^ channels << 8))
                        .collect();
                    let views = [
                        View::TypedAt {
                            data: &data,
                            format,
                            bytes: f.element,
                            first,
                            count,
                            uav: false,
                            raw: true,
                        },
                        View::RawUav(4 * LANES as u32),
                    ];
                    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
                    for u in &shader.user_data {
                        ud[u.index as usize] = 32 * u32::from(u.slot);
                    }
                    let words = host
                        .dispatch(
                            &root,
                            &pso,
                            &Dispatch {
                                roots: vec![
                                    (0, Root::Constants(ud)),
                                    (
                                        1,
                                        Root::View {
                                            srv: true,
                                            data: view_strides(&views),
                                        },
                                    ),
                                ],
                                views: &views,
                                samplers: &[],
                                groups: [1, 1, 1],
                            },
                        )
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    for lane in 0..LANES {
                        let mut want = model_load(&data, f, first, count, lane as u32);
                        for w in want.iter_mut().skip(channels as usize) {
                            *w = 0;
                        }
                        let got = &words[0][4 * lane..4 * lane + 4];
                        assert!(
                            (0..4).all(|ch| same(got[ch], want[ch], float)),
                            "{what}: element {lane}: {got:x?}, want {want:x?}"
                        );
                    }
                    ran += 1;
                }
            }
        }
    }
    eprintln!("{ran} cases ran");
}
