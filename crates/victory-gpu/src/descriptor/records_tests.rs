//! Records mode through the whole host (`crate::records`, `VICTORY_RECORDS`):
//! one console compute program, translated with records mode off, on and
//! checked, reads a texture, a typed buffer, a raw buffer and a constant
//! buffer through a descriptor table of a title view heap and writes what
//! it read through a raw unordered view of the same table. What it writes
//! must be the same in every mode, and what the title's memory holds:
//! - through heaps in memory of ours (written through view calls), in the
//!   title's memory tracked by its pages (the page syncs, as without the
//!   descriptor store hooks) and adopted (`VICTORY_DESCRIPTOR_STORES`: the
//!   round is told by the marks, and the title slots are made no more);
//! - with table slots rewritten by each kind of the title's writers (a
//!   record store, the 128-byte copy, the title's `memcpy` of a table, the
//!   C runtime's copy, our calls and descriptor copies);
//! - with views replaced while a submission that read the old ones counts
//!   as in the air: the canonical slot given up stays as it is until then,
//!   is null after, and is reused only after that;
//! - with a texture given up and made again while a title slot names it,
//!   and a buffer's views made again after a remap.
//!
//! Each scenario also runs with records v2 (`VICTORY_RECORDS=2`), whose
//! rounds are told of an adopted heap's slots by the hooks' marks alone and
//! whose program reads each of the table's views at a heap index the
//! dispatch passes it: the texture's and the typed buffer's canonical
//! slots, and slots made for the list for the raw buffers and the
//! constants.
//!
//! The tests choose records mode for the whole process, so they run alone:
//! `--ignored records_tests --test-threads=1`.

use super::stores::tests::{create, writers};
use super::*;
use crate::backend::HostGpu;
use crate::object::{S_OK, slot};
use victory_shader::FourCC;
use victory_shader::emit::{RECORD_SLOTS, RECORDS_CANON};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `op` (2, 3: `s_load_dwordx4`, `x8`; 10: `s_buffer_load_dwordx4`) of
/// `s[sdata..]` from `s[sbase..]` + `offset`.
const fn smem(op: u32, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | op << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// VOP1 `v_mov_b32 vdst, src` (an SGPR, or 128 + n for the constant n).
const fn v_mov_b32(vdst: u8, src: u8) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | src as u32
}

/// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:offset` (3:
/// `buffer_load_format_xyzw`, 12: `buffer_load_dword`, 28:
/// `buffer_store_dword`).
const fn mubuf(op: u32, vdata: u8, vaddr: u8, srsrc: u8, offset: u32, idxen: bool) -> [u32; 2] {
    [
        0x38 << 26 | op << 18 | (idxen as u32) << 13 | (offset & 0xFFF),
        0x80 << 24 | (srsrc as u32 >> 2) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// MIMG `image_load vdata, vaddr, s[srsrc:srsrc+7] dmask:0xf dim:2D`.
const fn image_load(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x3C << 26 | 1 << 12 | 0xF << 8 | 1 << 3,
        (srsrc as u32 >> 2) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// The table's entries: kind (0: shader view, 2: constants, 3: unordered),
/// dwords the program loads of each, the SGPR they go to.
const ENTRIES: [(u8, u8, u8); 5] = [
    (3, 4, 8),  // 0: the output, a raw buffer
    (0, 8, 12), // 1: a texture
    (0, 4, 20), // 2: a typed buffer
    (0, 4, 24), // 3: a raw buffer
    (2, 4, 28), // 4: a constant buffer
];
/// Dwords the program writes: texel (1, 2), element 1 of the typed buffer,
/// the raw buffer's dword at byte 8, the constants at bytes 0x10 to 0x1f.
const OUT: usize = 13;
const TEXEL: (usize, usize) = (1, 2);

/// SMEM `s_load_dwordx8 s[sdata:sdata+7], s[sbase:sbase+1], s[soffset]`.
const fn s_load_x8_at(sdata: u8, sbase: u8, soffset: u8) -> [u32; 2] {
    [
        0x3D << 26 | 3 << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        (soffset as u32) << 25,
    ]
}

/// The dword of the constants that holds the texture's byte offset in the
/// table, for the program that picks it by data ([`container_of`]).
const PICK: usize = 40;

/// A console container (an `ACCC` part) of the program; `variant` makes its
/// bytes another program's, so that each mode translates its own.
fn container(variant: u8) -> Vec<u8> {
    container_of(variant, false)
}

/// [`container`]; with `picked` the program takes the texture's descriptor
/// at a byte offset of the table it reads out of the constants (dword
/// [`PICK`]): a view picked by data, at a place root parameters do not give.
fn container_of(variant: u8, picked: bool) -> Vec<u8> {
    let mut w = vec![s_mov_b32(5, 128), v_mov_b32(23, 129 + variant)];
    for (k, &(_, dwords, sdata)) in ENTRIES.iter().enumerate() {
        if picked && k == 1 {
            continue;
        }
        w.extend(smem(
            if dwords == 8 { 3 } else { 2 },
            sdata,
            4,
            32 * k as u32,
        ));
    }
    if picked {
        w.push(S_WAITCNT_ALL);
        w.extend(smem(8, 40, 28, 4 * PICK as u32)); // s40: the offset
        w.push(S_WAITCNT_ALL);
        w.extend(s_load_x8_at(12, 4, 40));
    }
    w.push(S_WAITCNT_ALL);
    w.extend([
        v_mov_b32(0, 128 + TEXEL.0 as u8),
        v_mov_b32(1, 128 + TEXEL.1 as u8),
        v_mov_b32(6, 129),
    ]);
    w.extend(image_load(2, 0, 12)); // v[2:5]: the texel
    w.extend(mubuf(3, 7, 6, 20, 0, true)); // v[7:10]: typed element 1
    w.extend(mubuf(12, 12, 0, 24, 8, false)); // v12: the raw buffer's byte 8
    w.extend(smem(10, 52, 28, 0x10)); // s[52:55]: constants 0x10-0x1f
    w.push(S_WAITCNT_ALL);
    for k in 0..4u8 {
        w.push(v_mov_b32(19 + k, 52 + k));
    }
    let order = [2, 3, 4, 5, 7, 8, 9, 10, 12, 19, 20, 21, 22];
    assert_eq!(order.len(), OUT);
    for (k, v) in order.into_iter().enumerate() {
        w.extend(mubuf(28, v, 0, 8, 4 * k as u32, false));
    }
    w.push(S_ENDPGM);
    let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let le = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    // Wave32, one thread, 24 VGPRs, five user SGPRs (the table at s4).
    let packet = le(&[0, 0, 0, 1 | 1 << 16, 1 | (1 << 4) << 16, 2, 5 << 1]);
    let mut meta = le(&[0x403, 0, w.len() as u32, 0, 0]);
    meta.extend_from_slice(&[0x40, 4, 1, 0]);
    for (k, &(kind, dwords, _)) in ENTRIES.iter().enumerate() {
        // A table entry: user data 4, root parameter 0.
        let mut used = [0u8; 32];
        used[0] = 0x41;
        used[4..6].copy_from_slice(&[kind, 3]);
        used[8..12].copy_from_slice(&(8 * k as u32).to_le_bytes());
        used[16] = 4;
        used[20..23].copy_from_slice(&[dwords, 4, 0]);
        used[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        meta.extend_from_slice(&used);
    }
    let mut hash = [0u8; 32];
    hash[0] = 0x43;
    meta.extend_from_slice(&hash);
    let len = meta.len() as u32 - 0x14;
    meta[4..8].copy_from_slice(&len.to_le_bytes());
    let blobs: [(u32, &[u8]); 4] = [(0, &packet), (1, &[0; 0x14]), (6, &code), (7, &meta)];
    let mut part = vec![0u8; 0x10 + 16 * blobs.len()];
    for (i, (kind, blob)) in blobs.iter().enumerate() {
        let at = part.len().next_multiple_of(16);
        part.resize(at, 0);
        let entry = le(&[*kind, at as u32, blob.len() as u32, 0]);
        part[0x10 + 16 * i..][..16].copy_from_slice(&entry);
        part.extend_from_slice(blob);
    }
    let header = le(&[u32::from_le_bytes(*b"FSPX"), 1, 4, part.len() as u32]);
    part[..16].copy_from_slice(&header);
    let total = 0x20 + 4 + 8 + part.len();
    let mut out = b"DXBC".to_vec();
    out.extend([0; 16]);
    out.extend(le(&[1, total as u32, 1, 0x24]));
    out.extend(FourCC::ACCC.0);
    out.extend((part.len() as u32).to_le_bytes());
    out.extend(part);
    out
}

/// Records mode for a run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    On,
    Check,
    /// Records v2 (`VICTORY_RECORDS=2`, `crate::records::v2`).
    V2,
}

/// The process in `Mode`, back to the variable's choice when dropped.
struct In(Mode);

impl In {
    fn new(mode: Mode) -> In {
        crate::records::force(Some(mode != Mode::Off), mode == Mode::Check);
        crate::records::force_v2(mode == Mode::V2);
        crate::records::hold_submissions(None);
        In(mode)
    }

    fn records(&self) -> bool {
        self.0 != Mode::Off
    }
}

impl Drop for In {
    fn drop(&mut self) {
        crate::records::hold_submissions(None);
        crate::records::force_v2(false);
        crate::records::force(None, false);
    }
}

/// Where a title view heap's slots lie.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Place {
    /// Memory of ours, written through view calls.
    Ours,
    /// The title's memory, tracked by its pages.
    Tracked,
    /// The title's memory, adopted: its writers mark their slots.
    Adopted,
}

const SLOTS: u32 = 4096;
const PAGE: usize = crate::watch::PAGE;

/// A title's objects for the program: a view heap, two textures, a buffer
/// with two sets of typed, raw and constant data, and the output's buffer.
struct Title {
    heap: This,
    start: u64,
    textures: [u64; 2],
    buffer: (This, u64),
    out: (This, u64),
    pipeline: This,
    _stores: Option<crate::port_descriptors::tests::ModeFor>,
}

fn release(this: This) {
    slot::<extern "system" fn(This) -> u32>(this, 0x10)(this);
}

/// A title resource (a buffer of `bytes`, or a 64 x 64 RGBA8 texture) over
/// title memory at `address`.
fn resource_at(address: u64, bytes: Option<u64>) -> This {
    let words: [u32; 14] = match bytes {
        Some(bytes) => [
            1,
            0,
            0,
            0,
            bytes as u32,
            (bytes >> 32) as u32,
            1,
            1 | 1 << 16,
            0,
            1,
            0,
            1,
            0,
            0,
        ],
        None => [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0],
    };
    let iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let mut out = std::ptr::null();
    let made = crate::resource::create_at_address(
        std::ptr::null(),
        address,
        words.as_ptr().cast(),
        0,
        std::ptr::null(),
        &iid,
        &mut out,
    );
    assert_eq!(made, S_OK);
    out
}

/// Texel (x, y) of texture `n`, as bytes.
fn texel(n: usize, x: usize, y: usize) -> [u8; 4] {
    [
        (3 * x + y + 40 * n) as u8,
        (x + 7 * y + 1) as u8,
        (0x40 + x + 16 * n) as u8,
        (0xFF - y) as u8,
    ]
}

/// Component `c` of element `e` of typed data set `k`.
fn typed(k: usize, e: usize, c: usize) -> f32 {
    (100 * k + 10 * e + c) as f32 + 0.25
}

fn raw(k: usize, i: usize) -> u32 {
    0xA000_0000 | (k as u32) << 16 | i as u32
}

fn constant(k: usize, i: usize) -> u32 {
    0xC000_0000 | (k as u32) << 16 | i as u32
}

/// What the program writes with texture `texture` and data sets `typed_set`,
/// `raw_set` and `constants`.
fn expected(texture: usize, typed_set: usize, raw_set: usize, constants: usize) -> Vec<u32> {
    let mut out = Vec::new();
    out.extend(texel(texture, TEXEL.0, TEXEL.1).map(|b| (f32::from(b) / 255.0).to_bits()));
    out.extend((0..4).map(|c| typed(typed_set, 1, c).to_bits()));
    out.push(raw(raw_set, 2));
    out.extend((4..8).map(|i| constant(constants, i)));
    out
}

impl Title {
    fn new(mode: &In, place: Place, variant: u8) -> Title {
        Title::with(mode, place, &container(variant))
    }

    /// [`Title::new`] for the program of `container`.
    fn with(mode: &In, place: Place, container: &[u8]) -> Title {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: SLOTS,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let bytes = SLOTS as usize * 32;
        let stores = (place == Place::Adopted).then(crate::port_descriptors::tests::ModeFor::on);
        let placement = match place {
            Place::Ours => Placement {
                address: 0,
                size: 0,
            },
            _ => Placement {
                address: crate::watch::tests::pool(bytes / PAGE) as u64,
                size: bytes as u64,
            },
        };
        let mut heap = null;
        assert_eq!(create(desc, placement, &mut heap), S_OK);
        let h = super::heap(heap);
        assert_eq!(h.told.is_some(), place == Place::Adopted, "adopted");
        assert_eq!(
            h.written.is_some(),
            place == Place::Tracked,
            "tracked by its pages"
        );
        // Title memory below 2^40, as programs reading it by address need.
        let pool = || crate::memory::tests::pool(1) as u64;
        let textures = [pool(), pool()];
        for (n, &at) in textures.iter().enumerate() {
            for y in 0..64 {
                for x in 0..64 {
                    // SAFETY: the texture's memory, 256-byte rows of 64 texels.
                    unsafe {
                        ((at as usize + 256 * y + 4 * x) as *mut [u8; 4]).write(texel(n, x, y))
                    };
                }
            }
        }
        let buffer = pool();
        for k in 0..2usize {
            let set = buffer as usize + 0x1000 * k;
            // SAFETY: inside the buffer's page.
            unsafe {
                for e in 0..4 {
                    for c in 0..4 {
                        ((set + 0x100 + 16 * e + 4 * c) as *mut f32).write(typed(k, e, c));
                    }
                }
                for i in 0..16 {
                    ((set + 0x400 + 4 * i) as *mut u32).write(raw(k, i));
                }
                for i in 0..64 {
                    ((set + 0x800 + 4 * i) as *mut u32).write(constant(k, i));
                }
            }
        }
        let out = pool();
        let (pipeline, by_record) = crate::pipeline::test_compute(container);
        assert_eq!(
            by_record,
            mode.records(),
            "the program reads its views by record only in records mode"
        );
        let host = h.host().expect("a host view heap");
        assert_eq!(
            host.records_region_made().is_some(),
            mode.records(),
            "canonical slots only in records mode"
        );
        Title {
            heap,
            start: h.start,
            textures,
            buffer: (resource_at(buffer, Some(PAGE as u64)), buffer),
            out: (resource_at(out, Some(PAGE as u64)), out),
            pipeline,
            _stores: stores,
        }
    }

    fn host(&self) -> &'static host::HostHeap {
        super::heap(self.heap).host().expect("a host view heap")
    }

    fn at(&self, index: u32) -> u64 {
        self.start + u64::from(index) * 32
    }

    /// A texture object over texture `n`'s memory.
    fn texture(&self, n: usize) -> This {
        resource_at(self.textures[n], None)
    }

    /// The views of a table written through our calls at `handle` and on:
    /// the output, texture object `texture`, and data sets `sets` (typed,
    /// raw, constants).
    fn table(&self, handle: u64, texture: This, sets: [usize; 3]) {
        self.out_view(handle);
        self.texture_view(handle + 32, texture);
        self.typed_view(handle + 64, sets[0]);
        self.raw_view(handle + 96, sets[1]);
        self.constants_view(handle + 128, sets[2]);
    }

    fn out_view(&self, handle: u64) {
        let desc: [u32; 10] = [39, 1, 0, 0, 16, 0, 0, 0, 1, 0];
        create_uav(
            std::ptr::null(),
            self.out.0,
            std::ptr::null(),
            &desc,
            handle,
        );
    }

    fn texture_view(&self, handle: u64, texture: This) {
        let desc: [u32; 10] = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
        create_srv(std::ptr::null(), texture, &desc, handle);
    }

    fn typed_view(&self, handle: u64, set: usize) {
        let first = (0x1000 * set as u32 + 0x100) / 16;
        let desc: [u32; 10] = [2, 1, 0x1688, 0, first, 0, 4, 0, 0, 0];
        create_srv(std::ptr::null(), self.buffer.0, &desc, handle);
    }

    fn raw_view(&self, handle: u64, set: usize) {
        let first = (0x1000 * set as u32 + 0x400) / 4;
        let desc: [u32; 10] = [39, 1, 0x1688, 0, first, 0, 16, 0, 1, 0];
        create_srv(std::ptr::null(), self.buffer.0, &desc, handle);
    }

    fn constants_view(&self, handle: u64, set: usize) {
        let address = self.buffer.1 + 0x1000 * set as u64 + 0x800;
        create_cbv(
            std::ptr::null(),
            &[address as u32, (address >> 32) as u32, 256, 0],
            handle,
        );
    }

    /// A submission of one dispatch of the program with its table at title
    /// slot `table`: what it wrote.
    fn run(&self, table: u32) -> Vec<u32> {
        self.run_times(table, 1)
    }

    /// [`Title::run`] with `times` dispatches in the one list (the later
    /// ones find the table's entries in the list's memo, with
    /// `VICTORY_TABLE_MEMO=1`).
    fn run_times(&self, table: u32, times: u32) -> Vec<u32> {
        self.run_as(table, times, true)
    }

    /// [`Title::run_times`]; without `sync` no heap sync (and so no round of
    /// the records) runs before the list is recorded.
    fn run_as(&self, table: u32, times: u32, sync: bool) -> Vec<u32> {
        let host = crate::host::host().unwrap();
        // SAFETY: the output's page.
        unsafe { std::ptr::write_bytes(self.out.1 as *mut u8, 0, 4 * OUT) };
        // As the title's submit asks for.
        if sync {
            sync_heaps();
        }
        let list = host.new_list().unwrap();
        let mut state = crate::draw::State::default();
        state.set_pipeline(self.pipeline);
        state.set_heaps(&[self.heap]);
        state.set_table(true, 0, self.at(table));
        for _ in 0..times {
            let before = crate::draw::dispatched();
            state.dispatch(&list, 1, 1, 1);
            assert!(
                crate::draw::dispatched() > before,
                "the dispatch was recorded"
            );
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: a plain query; the output's page, the submission done.
        unsafe {
            host.device.GetDeviceRemovedReason().unwrap();
            (0..OUT)
                .map(|i| ((self.out.1 as usize + 4 * i) as *const u32).read_volatile())
                .collect()
        }
    }

    fn end(self) {
        release(self.pipeline);
        release(self.heap);
    }
}

/// The record at `handle`: its key, and the canonical slot its hint names.
fn record(handle: u64) -> (u64, u32) {
    // SAFETY: a view slot of a live heap.
    let [_, first, second, hint] = unsafe { (handle as *const [u32; 4]).read_unaligned() };
    (
        crate::records::key_of(first, second),
        hint & (RECORD_SLOTS - 1),
    )
}

/// Whether the tests can run here: a host GPU, and shader model 6.6.
fn ready() -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else {
        crate::skipped_gpu_test("no host GPU");
        return false;
    };
    let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    // SAFETY: an output value of the size required for this feature query.
    let asked = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            (&raw mut sm).cast(),
            size_of_val(&sm) as u32,
        )
    };
    if asked.is_err() || sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
        crate::skipped_gpu_test("translated programs need shader model 6.6");
        return false;
    }
    true
}

/// [`ready`], and the host reads title memory in place, as records mode
/// needs (`crate::records::on` stays off where it cannot: D3DMetal).
fn records_ready() -> bool {
    if !ready() {
        return false;
    }
    if !crate::host::host().is_some_and(|host| host.open_existing_heap_supported()) {
        crate::skipped_gpu_test(
            "the host reads no title memory in place: records mode stays off there",
        );
        return false;
    }
    true
}

fn locks() -> (
    std::sync::MutexGuard<'static, ()>,
    std::sync::MutexGuard<'static, ()>,
) {
    (
        crate::port_descriptors::tests::SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
        crate::memory::tests::gpu_test_lock(),
    )
}

/// Each mode's result of `scenario` (given the mode and a variant number
/// of its own for the program's bytes); all the same.
fn same_in_every_mode(
    first_variant: u8,
    scenario: impl Fn(&In, u8) -> Vec<Vec<u32>>,
) -> Vec<Vec<u32>> {
    let mut results = Vec::new();
    for (n, mode) in [Mode::Off, Mode::On, Mode::Check, Mode::V2]
        .into_iter()
        .enumerate()
    {
        let different = crate::records::stat("different");
        let mode = In::new(mode);
        results.push((mode.0, scenario(&mode, first_variant + n as u8)));
        assert_eq!(
            crate::records::stat("different"),
            different,
            "{:?}: the check found a table entry different",
            mode.0
        );
    }
    let (_, off) = &results[0];
    for (mode, result) in &results[1..] {
        assert_eq!(result, off, "records {mode:?} against records off");
    }
    results.swap_remove(0).1
}

/// Textures, typed, raw and constant buffers through a table, in heaps of
/// each kind: the same with records off, on and checked, and what title
/// memory holds. With records on, the adopted heap's title slots are not
/// made; checked, they are, and each entry was compared.
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn views_through_tables_read_the_same_with_records() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    for (n, place) in [Place::Ours, Place::Tracked, Place::Adopted]
        .into_iter()
        .enumerate()
    {
        let results = same_in_every_mode(4 * n as u8, |mode, variant| {
            let checked = crate::records::stat("checked");
            let t = Title::new(mode, place, variant);
            let texture = t.texture(0);
            t.table(t.at(16), texture, [0, 0, 0]);
            let first = t.run(16);
            // Another table, the other texture and other data.
            let other = t.texture(1);
            t.table(t.at(900), other, [1, 0, 1]);
            let _ = crate::draw::record_view_slots();
            let second = t.run_times(900, 3);
            // Records v2: the constants have a slot made for the list, once
            // for its three dispatches (the raw buffers are canonical).
            let slots = crate::draw::record_view_slots();
            assert_eq!(
                slots,
                if mode.0 == Mode::V2 { 1 } else { 0 },
                "{place:?} {:?}: slots made for buffer views",
                mode.0
            );
            let host = t.host();
            match mode.0 {
                Mode::Off => {}
                Mode::On | Mode::Check | Mode::V2 => {
                    let (key, canonical) = record(t.at(17));
                    let region = host.records_region_made().unwrap();
                    assert_ne!(
                        canonical, 0,
                        "{place:?}: the texture's record names a canonical slot"
                    );
                    assert_eq!(
                        region.synced_key(canonical),
                        key,
                        "{place:?}: made in the heap's canonical slots"
                    );
                    assert!(region.kept(canonical), "{place:?}: with its texture");
                    let made = host.made(17);
                    if place == Place::Adopted {
                        assert_eq!(
                            made,
                            mode.0 == Mode::Check,
                            "the adopted heap's title slots are made only when checked"
                        );
                    }
                    if mode.0 == Mode::Check {
                        assert!(
                            crate::records::stat("checked") >= checked + 20,
                            "each table entry compared at each dispatch"
                        );
                        // The view addresses hold the same at the canonical
                        // slot as at the title's.
                        assert!(host.view_addresses().is_some());
                        for index in [17, 18] {
                            let (_, canonical) = record(t.at(index));
                            assert_eq!(
                                host.address_at(RECORDS_CANON + canonical),
                                host.address_at(index),
                                "slot {index}"
                            );
                        }
                    }
                }
            }
            release(texture);
            release(other);
            t.end();
            vec![first, second]
        });
        assert_eq!(results[0], expected(0, 0, 0, 0), "{place:?}");
        assert_eq!(results[1], expected(1, 1, 0, 1), "{place:?}");
    }
}

/// Two title buffers in one 64 KiB page, both read through one table: a
/// typed view of the first, a raw view and constants of the second. By
/// record the raw and constant reads go by address through the page table,
/// which gives a page to one copy: they must read the second buffer's
/// bytes all the same, also after the title rewrote them (the refresh and
/// the read must meet in one copy). The same with records off, on, checked.
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn two_buffers_sharing_a_page_read_the_same_with_records() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    const NEW: u32 = 0xB00F_0042;
    let results = same_in_every_mode(40, |mode, variant| {
        let t = Title::new(mode, Place::Adopted, variant);
        // Data set 0 lies in the page's first 4 KiB, set 1 in its second.
        let a = resource_at(t.buffer.1, Some(0x1000));
        let b = resource_at(t.buffer.1 + 0x1000, Some(0x1000));
        let texture = t.texture(0);
        let h = t.at(16);
        t.out_view(h);
        t.texture_view(h + 32, texture);
        let typed: [u32; 10] = [2, 1, 0x1688, 0, 0x100 / 16, 0, 4, 0, 0, 0];
        create_srv(std::ptr::null(), a, &typed, h + 64);
        let raw_view: [u32; 10] = [39, 1, 0x1688, 0, 0x400 / 4, 0, 16, 0, 1, 0];
        create_srv(std::ptr::null(), b, &raw_view, h + 96);
        t.constants_view(h + 128, 1);
        let first = t.run(16);
        // The title rewrites the word the program reads of the raw view.
        let at = (t.buffer.1 + 0x1000 + 0x400 + 4 * 2) as *mut u32;
        // SAFETY: inside the buffer's page; nothing in the air.
        let old = unsafe { at.replace(NEW) };
        let second = t.run(16);
        // SAFETY: as above.
        unsafe { at.write(old) };
        release(texture);
        release(a);
        release(b);
        t.end();
        vec![first, second]
    });
    assert_eq!(results[0], expected(0, 0, 1, 1), "two buffers in one page");
    let mut rewritten = expected(0, 0, 1, 1);
    rewritten[8] = NEW;
    assert_eq!(
        results[1], rewritten,
        "after the title rewrote the second buffer's word"
    );
}

/// A table slot rewritten by each kind of the title's writers that the
/// descriptor store hooks know, in an adopted heap, and a whole table copied
/// by the title's `memcpy`: the next submission reads the new views, the
/// same with records off, on and checked; with records on the rounds were
/// told of the slots by the marks alone.
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn slots_the_titles_writers_rewrite_read_the_same_with_records() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    let results = same_in_every_mode(20, |mode, variant| {
        let t = Title::new(mode, Place::Adopted, variant);
        let hooked = writers(true);
        let textures = [t.texture(0), t.texture(1)];
        let scratch = [0u8; 64];
        // Records made elsewhere, as the title keeps them: each view of
        // both sets.
        let mut records = vec![[0u8; 32]; 16];
        let at = |records: &mut Vec<[u8; 32]>, k: usize| records[k].as_mut_ptr() as u64;
        t.out_view(at(&mut records, 0));
        for (n, &texture) in textures.iter().enumerate() {
            t.texture_view(at(&mut records, 1 + n), texture);
            t.typed_view(at(&mut records, 3 + n), n);
            t.raw_view(at(&mut records, 5 + n), n);
            t.constants_view(at(&mut records, 7 + n), n);
        }
        let mut results = Vec::new();
        let told = |what: &str, from: u64, slots: &[u32]| {
            if !mode.records() {
                return;
            }
            // The round, as a submission's heap sync runs it.
            sync_heaps();
            assert!(
                crate::records::stat("told") >= from + slots.len() as u64,
                "{what}: the round was told of its slots"
            );
            let region = t.host().records_region_made().unwrap();
            for &index in slots {
                let (key, canonical) = record(t.at(index));
                if canonical != 0 {
                    assert_eq!(
                        region.synced_key(canonical),
                        key,
                        "{what}: slot {index}'s view made by the round"
                    );
                }
                assert_eq!(
                    t.host().made(index),
                    mode.0 == Mode::Check,
                    "{what}: title slot {index} made only when checked"
                );
            }
        };
        // Our calls.
        let from = crate::records::stat("told");
        t.table(t.at(64), textures[0], [0, 0, 0]);
        told("our calls", from, &[64, 65, 66, 67, 68]);
        results.push(t.run(64));
        // SAFETY: the writers' arguments are slots of the heap and our
        // records; each writes 32 bytes a slot there.
        unsafe {
            // A record store: the other texture into the table's slot 1.
            let from = crate::records::stat("told");
            (hooked.store)(
                0x20,
                t.at(64) as *mut u8,
                records[2].as_ptr(),
                scratch.as_ptr().cast_mut(),
            );
            told("a record store", from, &[65]);
            results.push(t.run(64));
            // The 128-byte copy: the other data sets into slots 2 to 4 (and
            // a record past the table).
            let from = crate::records::stat("told");
            let four: Vec<u8> = [4, 6, 8, 0].iter().flat_map(|&k| records[k]).collect();
            (hooked.copy_128)(t.at(66) as *mut u8, four.as_ptr(), 0);
            told("the 128-byte copy", from, &[66, 67, 68, 69]);
            results.push(t.run(64));
            // The title's memcpy of a whole table to another place.
            let from = crate::records::stat("told");
            let five: Vec<u8> = [0, 1, 4, 5, 7].iter().flat_map(|&k| records[k]).collect();
            (hooked.copy)(t.at(600) as *mut u8, five.as_ptr(), 5 * 32);
            told("the title's memcpy", from, &[600, 601, 602, 603, 604]);
            results.push(t.run(600));
            // The C runtime's copy (`victory_hle`'s wrapper tells of it).
            let from = crate::records::stat("told");
            std::ptr::copy_nonoverlapping(records[2].as_ptr(), t.at(601) as *mut u8, 32);
            crate::port_descriptors::copied(t.at(601) as usize, 32);
            told("the C runtime's copy", from, &[601]);
            results.push(t.run(600));
        }
        // Our descriptor copies: the first table to a third place.
        let from = crate::records::stat("told");
        copy_simple(std::ptr::null(), 5, t.at(2100), t.at(64), VIEWS_KIND);
        told(
            "our descriptor copies",
            from,
            &[2100, 2101, 2102, 2103, 2104],
        );
        results.push(t.run(2100));
        textures.into_iter().for_each(release);
        t.end();
        results
    });
    assert_eq!(results[0], expected(0, 0, 0, 0), "our calls");
    assert_eq!(results[1], expected(1, 0, 0, 0), "a record store");
    assert_eq!(results[2], expected(1, 1, 1, 1), "the 128-byte copy");
    assert_eq!(
        results[3],
        expected(0, 1, 0, 0),
        "the title's memcpy of a table"
    );
    assert_eq!(results[4], expected(1, 1, 0, 0), "the C runtime's copy");
    assert_eq!(results[5], expected(1, 1, 1, 1), "our descriptor copies");
}

/// Records v2: the rounds are told of an adopted heap's slots by the store
/// hooks' marks alone. A slot a hooked writer wrote is told at the next
/// sync. Title data stored over a dead record, which only the write
/// tracking hears of (a fault on a page a buffer's copy guards), is told to
/// no round: with `VICTORY_RECORDS=1` the notice has the page's 2,048 slots
/// checked. A record no mark told of, in a slot a draw names through its
/// table, is read by the draw all the same (made as the list is recorded):
/// the same with records off, on, checked and v2.
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn rounds_are_told_by_the_marks_alone_and_draws_read_every_record() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    let results = same_in_every_mode(90, |mode, variant| {
        let t = Title::new(mode, Place::Adopted, variant);
        assert_eq!(
            crate::port_descriptors::told_by_marks_only(),
            mode.0 == Mode::V2,
            "the marks alone only with v2"
        );
        let hooked = writers(true);
        let textures = [t.texture(0), t.texture(1)];
        let scratch = [0u8; 64];
        let mut records = vec![[0u8; 32]; 8];
        let at = |records: &mut Vec<[u8; 32]>, k: usize| records[k].as_mut_ptr() as u64;
        t.texture_view(at(&mut records, 0), textures[1]);
        t.typed_view(at(&mut records, 1), 1);
        t.raw_view(at(&mut records, 2), 1);
        t.constants_view(at(&mut records, 3), 1);
        let mut results = Vec::new();
        t.table(t.at(64), textures[0], [0, 0, 0]);
        results.push(t.run(64));
        // A record far from the table, on the heap's second 64 KiB page:
        // told by its writer's mark.
        const DEAD: u32 = 3000;
        // SAFETY: the writers' arguments are slots of the heap and our
        // records; each writes 32 bytes a slot there.
        unsafe {
            (hooked.store)(
                0x20,
                t.at(DEAD - 1) as *mut u8,
                records[0].as_ptr(),
                scratch.as_ptr().cast_mut(),
            )
        };
        sync_heaps();
        let canon = mode.records().then(|| crate::records::canon().unwrap());
        let (_, named) = record(t.at(DEAD));
        let refs = canon.map(|c| c.refs(named));
        if mode.records() {
            assert_ne!(named, 0, "the record names a canonical slot");
            assert!(refs.unwrap() >= 1, "which its title slot holds");
        }
        // The title's data over the dead record (its view index word gone,
        // as the frame allocator's writers leave them), by a store no hook
        // knows; the write tracking hears of the page, as when a buffer's
        // copy guards it.
        let from = crate::records::stat("told");
        // SAFETY: slot DEAD of the heap.
        unsafe { ((t.at(DEAD) + 4) as *mut [u32; 2]).write_unaligned([0, 0]) };
        let page = (t.at(DEAD) as usize) & !(PAGE - 1);
        crate::port_descriptors::pages_changed(page, page + PAGE, true);
        sync_heaps();
        let told = crate::records::stat("told") - from;
        match mode.0 {
            Mode::Off => assert_eq!(told, 0, "no round"),
            Mode::On | Mode::Check => {
                assert!(told >= 2048, "the notice has its whole page told ({told})")
            }
            Mode::V2 => {
                assert_eq!(
                    told, 0,
                    "data only the tracking heard of is told to no round"
                );
                assert_eq!(
                    canon.unwrap().refs(named),
                    refs.unwrap(),
                    "the slot's cell is as the last mark left it"
                );
            }
        }
        // A hooked store: the other texture into the table's slot 1.
        let from = crate::records::stat("told");
        // SAFETY: as above.
        unsafe {
            (hooked.store)(
                0x20,
                t.at(64) as *mut u8,
                records[0].as_ptr(),
                scratch.as_ptr().cast_mut(),
            )
        };
        sync_heaps();
        let told = crate::records::stat("told") - from;
        match mode.0 {
            Mode::Off => {}
            Mode::V2 => assert_eq!(told, 1, "the hooked writer's slot, and no other"),
            Mode::On | Mode::Check => assert!(told >= 1, "the hooked writer's slot"),
        }
        results.push(t.run(64));
        // Records no mark tells of and no notice, in slots the draw's table
        // names (typed, raw, constants of the other set): no round hears of
        // them, the draw reads them.
        let from = crate::records::stat("told");
        for (k, slot) in [(1usize, 66u32), (2, 67), (3, 68)] {
            // SAFETY: slots of the heap; our records.
            unsafe {
                std::ptr::copy_nonoverlapping(records[k].as_ptr(), t.at(slot) as *mut u8, 32)
            };
        }
        results.push(t.run(64));
        if mode.0 == Mode::V2 {
            assert_eq!(
                crate::records::stat("told"),
                from,
                "no round was told of them"
            );
        }
        // And again from the list's memo, after a round that was told nothing.
        results.push(t.run_times(64, 2));
        textures.into_iter().for_each(release);
        t.end();
        results
    });
    assert_eq!(results[0], expected(0, 0, 0, 0), "our calls");
    assert_eq!(results[1], expected(1, 0, 0, 0), "a hooked store");
    assert_eq!(
        results[2],
        expected(1, 1, 1, 1),
        "records no mark told of, through the draw's table"
    );
    assert_eq!(results[3], expected(1, 1, 1, 1), "and again");
}

/// A view picked by data: the program takes the texture's descriptor at an
/// offset of its table that it reads out of a buffer. Records v2 finds its
/// canonical slot in the title heap's cells, which the rounds write: the
/// same texel with records off, on, checked and v2, also after the title
/// rewrote the slot (the next round tells its cell), and when it rewrote it
/// with no round before the dispatch (the draw tells the slots its tables
/// name that its program reads by record).
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn a_view_picked_by_data_reads_the_same_with_records() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    let results = same_in_every_mode(110, |mode, variant| {
        let t = Title::with(mode, Place::Adopted, &container_of(variant, true));
        for k in 0..2usize {
            // SAFETY: inside the buffer's page: the constants' dword PICK.
            unsafe {
                ((t.buffer.1 as usize + 0x1000 * k + 0x800 + 4 * PICK) as *mut u32).write(32)
            };
        }
        let textures = [t.texture(0), t.texture(1)];
        t.table(t.at(16), textures[0], [0, 0, 0]);
        let mut results = vec![t.run(16)];
        let cell = |what: &str| {
            if mode.0 != Mode::V2 {
                return;
            }
            let (_, canonical) = record(t.at(17));
            let shown = crate::records::shown_cell(t.heap as usize, t.start, SLOTS, 17);
            assert_eq!(
                shown,
                Some(RECORDS_CANON + canonical),
                "{what}: the cell programs read names the record's canonical slot"
            );
        };
        cell("first");
        // The title rewrites the slot; the next submission's round tells it.
        t.texture_view(t.at(17), textures[1]);
        results.push(t.run(16));
        cell("rewritten");
        // Rewritten again with no round before the dispatch.
        t.texture_view(t.at(17), textures[0]);
        results.push(t.run_as(16, 1, false));
        cell("rewritten with no round");
        textures.into_iter().for_each(release);
        t.end();
        results
    });
    assert_eq!(results[0], expected(0, 0, 0, 0));
    assert_eq!(
        results[1],
        expected(1, 0, 0, 0),
        "after the slot was rewritten"
    );
    assert_eq!(
        results[2],
        expected(0, 0, 0, 0),
        "rewritten with no round before the dispatch"
    );
}

/// Not a check, a measurement: what recording a dispatch costs the
/// recording thread in each mode (printed), 2,000 dispatches over 200
/// tables in one list, each table gone through ten times (the list's memo
/// serves nine of them).
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn recording_a_dispatch_costs() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    for (n, mode) in [Mode::Off, Mode::On, Mode::V2].into_iter().enumerate() {
        let mode = In::new(mode);
        let t = Title::new(&mode, Place::Adopted, 30 + n as u8);
        let textures = [t.texture(0), t.texture(1)];
        const TABLES: u32 = 200;
        for k in 0..TABLES {
            t.table(
                t.at(16 + 8 * k),
                textures[k as usize % 2],
                [k as usize % 2, 0, k as usize % 2],
            );
        }
        sync_heaps();
        let host = crate::host::host().unwrap();
        for round in 0..3 {
            let list = host.new_list().unwrap();
            let mut state = crate::draw::State::default();
            state.set_pipeline(t.pipeline);
            state.set_heaps(&[t.heap]);
            let began = std::time::Instant::now();
            for pass in 0..10 {
                for k in 0..TABLES {
                    state.set_table(true, 0, t.at(16 + 8 * k));
                    state.dispatch(&list, 1, 1, 1);
                }
                if pass == 0 {
                    eprintln!(
                        "{:?} round {round}: first pass {:.2} us a dispatch",
                        mode.0,
                        began.elapsed().as_secs_f64() * 1e6 / f64::from(TABLES)
                    );
                }
            }
            let took = began.elapsed().as_secs_f64() * 1e6 / f64::from(10 * TABLES);
            let closing = std::time::Instant::now();
            list.close();
            host.execute(&[&list]);
            eprintln!(
                "{:?} round {round}: {took:.2} us a dispatch recorded; close and execute {:.1} ms",
                mode.0,
                closing.elapsed().as_secs_f64() * 1e3
            );
            drop(state);
        }
        textures.into_iter().for_each(release);
        t.end();
    }
}

/// A table's slots rewritten between two dispatches of one list: the second
/// dispatch reads the new views (what the first read is not asked: both
/// write the same output, and the slots of a table are the title's to
/// change only between the work that reads them). Records v2 settles what a
/// record names as each dispatch is recorded: the list's memo must not
/// serve the second one the first one's indices. The same with records
/// off, on, checked and v2.
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn slots_rewritten_between_two_dispatches_of_a_list_are_read_anew() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    let results = same_in_every_mode(100, |mode, variant| {
        let t = Title::new(mode, Place::Adopted, variant);
        let textures = [t.texture(0), t.texture(1)];
        t.table(t.at(48), textures[0], [0, 0, 0]);
        let host = crate::host::host().unwrap();
        // SAFETY: the output's page.
        unsafe { std::ptr::write_bytes(t.out.1 as *mut u8, 0, 4 * OUT) };
        sync_heaps();
        let list = host.new_list().unwrap();
        let mut state = crate::draw::State::default();
        state.set_pipeline(t.pipeline);
        state.set_heaps(&[t.heap]);
        state.set_table(true, 0, t.at(48));
        state.dispatch(&list, 1, 1, 1);
        state.dispatch(&list, 1, 1, 1);
        // The title rewrites the texture's, the typed buffer's, the raw
        // buffer's and the constants' slots, and the list goes on.
        t.texture_view(t.at(49), textures[1]);
        t.typed_view(t.at(50), 1);
        t.raw_view(t.at(51), 1);
        t.constants_view(t.at(52), 1);
        let _ = crate::draw::record_view_slots();
        state.dispatch(&list, 1, 1, 1);
        if mode.0 == Mode::V2 {
            assert_eq!(
                crate::draw::record_view_slots(),
                1,
                "the constants' new view has a slot of its own"
            );
        }
        state.dispatch(&list, 1, 1, 1);
        list.close();
        host.execute(&[&list]);
        // SAFETY: a plain query; the output's page, the submission done.
        let out: Vec<u32> = unsafe {
            host.device.GetDeviceRemovedReason().unwrap();
            (0..OUT)
                .map(|i| ((t.out.1 as usize + 4 * i) as *const u32).read_volatile())
                .collect()
        };
        drop(state);
        textures.into_iter().for_each(release);
        t.end();
        vec![out]
    });
    assert_eq!(
        results[0],
        expected(1, 1, 1, 1),
        "the views the slots held when the later dispatches were recorded"
    );
}

/// Views replaced between two submissions while the first counts as in the
/// air, and the old texture released: both submissions read what their
/// records named, the same with records off and on. With records on the
/// canonical slot given up keeps its view while the first submission may
/// read it, is null once it cannot, and takes another view only after that.
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn a_view_replaced_under_a_submission_in_the_air_keeps_its_canonical_slot() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    let results = same_in_every_mode(40, |mode, variant| {
        let t = Title::new(mode, Place::Ours, variant);
        let old = t.texture(0);
        t.table(t.at(32), old, [0, 0, 0]);
        let (old_key, old_slot) = record(t.at(33));
        // From here on no submission counts as finished.
        crate::records::hold_submissions(Some(crate::host::submissions_done()));
        let mut results = vec![t.run(32)];
        // The title replaces the texture and the buffers' views, and
        // releases the old texture.
        let new = t.texture(1);
        t.texture_view(t.at(33), new);
        t.typed_view(t.at(34), 1);
        t.raw_view(t.at(35), 1);
        release(old);
        let records = mode.records().then(|| {
            (
                crate::records::canon().unwrap(),
                t.host().records_region_made().unwrap(),
            )
        });
        if let Some((c, region)) = records {
            sync_heaps();
            assert_eq!(
                c.key_of_slot(old_slot),
                0,
                "the old view's slot is given up"
            );
            assert_eq!(
                c.places.find(c, old_key),
                0,
                "and found by no program from now on"
            );
            assert_eq!(
                region.synced_key(old_slot),
                old_key,
                "but keeps its view while the first submission is in the air"
            );
            assert!(region.kept(old_slot), "and its texture");
            let (_, new_slot) = record(t.at(33));
            assert!(
                new_slot != 0 && new_slot != old_slot,
                "the new view has a slot of its own"
            );
        }
        results.push(t.run(32));
        if let Some((_, region)) = records {
            // Submissions run and rounds go by: the slot stays as it is.
            results.push(t.run(32));
            results.push(t.run(32));
            assert_eq!(
                region.synced_key(old_slot),
                old_key,
                "still, however many are begun"
            );
        } else {
            results.push(t.run(32));
            results.push(t.run(32));
        }
        // The submissions finish: null after the first wait, free after
        // the second.
        crate::records::hold_submissions(None);
        let reused = crate::records::stat("reused");
        for _ in 0..3 {
            results.push(t.run(32));
        }
        if let Some((_, region)) = records {
            assert_eq!(
                region.synced_key(old_slot),
                0,
                "made null once no submission can read it"
            );
            assert!(!region.kept(old_slot), "its texture let go");
            assert_eq!(crate::records::stat("reused"), reused, "not reused yet");
        }
        for _ in 0..3 {
            results.push(t.run(32));
        }
        // A view new now may take the slot (after those other tests freed
        // before it): the first texture's memory again, through other
        // objects.
        let mut again = Vec::new();
        for _ in 0..64 {
            again.push(t.texture(0));
            t.texture_view(t.at(33), again[again.len() - 1]);
            if records.is_none() || record(t.at(33)).1 == old_slot {
                break;
            }
        }
        if records.is_some() {
            assert_eq!(
                record(t.at(33)).1,
                old_slot,
                "the slot is free for another view after both waits"
            );
            assert!(crate::records::stat("reused") > reused);
        }
        results.push(t.run(32));
        release(new);
        again.into_iter().for_each(release);
        t.end();
        results
    });
    assert_eq!(results[0], expected(0, 0, 0, 0), "the first submission");
    for (n, result) in results[1..results.len() - 1].iter().enumerate() {
        assert_eq!(
            *result,
            expected(1, 1, 1, 0),
            "submission {} after the views were replaced",
            n + 1
        );
    }
    assert_eq!(
        *results.last().unwrap(),
        expected(0, 1, 1, 0),
        "the view that took the slot"
    );
}

/// A texture given up while a title slot names it is made again for the
/// next draw (and for a program's read mark): the same with records off, on
/// and checked.
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn a_texture_given_up_is_made_again_with_records() {
    let _locks = locks();
    if !records_ready() {
        return;
    }
    let results = same_in_every_mode(60, |mode, variant| {
        let t = Title::new(mode, Place::Ours, variant);
        let texture = t.texture(0);
        t.table(t.at(8), texture, [0, 0, 0]);
        let mut results = vec![t.run(8)];
        let (key, canonical) = record(t.at(9));
        let region = mode
            .records()
            .then(|| t.host().records_region_made().unwrap());
        // Given up: the slot naming it is left null.
        assert!(
            crate::resource::give_up_now(texture),
            "fed from title memory"
        );
        if let Some(region) = region {
            assert!(
                !region.kept(canonical),
                "the canonical slot holds the texture no more"
            );
            assert_eq!(
                crate::records::canon().unwrap().key_of_slot(canonical),
                key,
                "and stays its key's"
            );
        }
        // The title writes the texture's memory meanwhile.
        let texel_at = (t.textures[0] as usize + 256 * TEXEL.1 + 4 * TEXEL.0) as *mut [u8; 4];
        // SAFETY: texel (1, 2) of the texture's memory.
        unsafe { texel_at.write([9, 8, 7, 6]) };
        results.push(t.run(8));
        if let Some(region) = region {
            assert!(region.kept(canonical), "made again for the draw");
            // Given up again: a program's read mark makes it too.
            assert!(crate::resource::give_up_now(texture));
            assert!(!region.kept(canonical));
            make_read(&[canonical]);
            assert!(region.kept(canonical), "made again for a read mark");
        }
        // SAFETY: as above.
        unsafe { texel_at.write(texel(0, TEXEL.0, TEXEL.1)) };
        results.push(t.run(8));
        release(texture);
        t.end();
        results
    });
    assert_eq!(results[0], expected(0, 0, 0, 0));
    let mut written = expected(0, 0, 0, 0);
    written[..4].copy_from_slice(&[9u8, 8, 7, 6].map(|b| (f32::from(b) / 255.0).to_bits()));
    assert_eq!(
        results[1], written,
        "the texture made again with the title's bytes"
    );
    assert_eq!(results[2], expected(0, 0, 0, 0));
}

/// With the switch off nothing of records mode exists: records stay twelve
/// bytes, a view heap has no canonical slots, the program asks for no
/// records dword, and no round is told.
#[test]
#[ignore = "chooses records mode for the whole process: run alone (--ignored records_tests --test-threads=1)"]
fn nothing_changes_with_records_off() {
    let _locks = locks();
    if !ready() {
        return;
    }
    let mode = In::new(Mode::Off);
    let told = crate::records::stat("told");
    let t = Title::new(&mode, Place::Adopted, 80);
    let texture = t.texture(0);
    // SAFETY: slot 17 of the heap.
    unsafe { ((t.at(17) + 12) as *mut u32).write(0xAAAA_AAAA) };
    t.table(t.at(16), texture, [0, 0, 0]);
    assert_eq!(
        // SAFETY: as above.
        unsafe { ((t.at(17) + 12) as *const u32).read() },
        0xAAAA_AAAA,
        "a record is twelve bytes"
    );
    assert_eq!(t.run(16), expected(0, 0, 0, 0));
    assert!(
        t.host().made(17),
        "the title's slots are made by the heap syncs"
    );
    assert_eq!(crate::records::stat("told"), told, "no round");
    assert!(!crate::records::on());
    release(texture);
    t.end();
}
