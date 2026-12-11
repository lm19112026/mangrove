//! `MANGROVE_STAGING_BEHIND` (`super::super::staging_behind`): a flight behind
//! one in the air whose landing writes the title memory a texture it reads
//! is staged from. Off and with `check` the preparation lands the flight
//! first; with `1` the staging is queued on it and run by its landing, the
//! copies run on a queue of our own, and the new flight waits on the GPU for
//! that landing: two in the air, and the GPU reads exactly the texels a landing
//! first gives, never the texels from before the landing.
//! Need the host GPU (Wine), as the other flight tests.

use super::*;
use crate::backend::HostTextures;
use crate::host::flight::staging_behind::{self, Mode, TEST_MODE};
use crate::host::overlap;
use windows::Win32::Graphics::Direct3D12::*;

/// The test's modes: Flight-1 with `MANGROVE_PREP_AHEAD=ranges`,
/// `MANGROVE_BOTTOM_OF_PIPE_KNOWN`, `MANGROVE_FLIGHTS_OVERLAP=1` and the mode
/// under test. Lands everything and puts the modes back when dropped.
struct StagingMode {
    prev: u8,
    overlap_prev: u8,
    _known: KnownGuard,
    _mode: ModeGuard,
}

impl StagingMode {
    fn new(mode: Mode) -> StagingMode {
        let guard = ModeGuard::with_prep_ranges();
        let known = KnownGuard::set(&[Known::BottomOfPipe]);
        let overlap_prev = overlap::TEST_MODE.swap(1 + overlap::Mode::On as u8, Ordering::AcqRel);
        let prev = TEST_MODE.swap(1 + mode as u8, Ordering::AcqRel);
        StagingMode {
            prev,
            overlap_prev,
            _known: known,
            _mode: guard,
        }
    }
}

impl Drop for StagingMode {
    fn drop(&mut self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        TEST_MODE.store(self.prev, Ordering::Release);
        overlap::TEST_MODE.store(self.overlap_prev, Ordering::Release);
    }
}

/// Pages of plain private memory, the kind the title's textures lie in
/// (freed when dropped).
struct Pages(usize);

impl Pages {
    fn new(len: usize) -> Pages {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // SAFETY: a fresh allocation of the test's, freed when dropped.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base != 0 && base.is_multiple_of(crate::watch::PAGE));
        Pages(base)
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: ours; nothing holds it now.
        unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
    }
}

/// Waits up to `limit` for `done`.
fn until(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while !done() {
        if start.elapsed() > limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// A texture shape: the D3D12 resource dimension, width, height, and the
/// array size or depth. Widths are 64 texels of 4 bytes, rows of 256 bytes,
/// the pitch the staging buffer has too.
#[derive(Clone, Copy, Debug)]
struct Shape {
    dimension: u32,
    width: u32,
    height: u32,
    slices: u32,
}

const TEXTURE_2D: Shape = Shape {
    dimension: 3,
    width: 64,
    height: 16,
    slices: 1,
};
const TEXTURE_2D_ARRAY: Shape = Shape {
    dimension: 3,
    width: 64,
    height: 8,
    slices: 3,
};
const TEXTURE_3D: Shape = Shape {
    dimension: 4,
    width: 64,
    height: 8,
    slices: 4,
};
const TEXTURE_1D: Shape = Shape {
    dimension: 2,
    width: 64,
    height: 1,
    slices: 1,
};
/// DXGI_FORMAT_R8G8B8A8_UNORM.
const RGBA8: u32 = 28;

/// A texture over `address`: its title object, staging and host texture,
/// brought up to date with the memory as it is.
struct Fixture {
    object: crate::object::This,
    staging: Arc<crate::texture::Staging>,
    copy: Arc<crate::resource::HostTexture>,
}

impl Fixture {
    fn new(host: &Host, address: usize, shape: Shape) -> Option<Fixture> {
        let (object, staging) = crate::texture::tests::linear_staging_dimension(
            address,
            shape.dimension,
            shape.width,
            shape.height,
            shape.slices,
            RGBA8,
        )?;
        let copy = crate::resource::host_copy(object).expect("host texture");
        let fixture = Fixture {
            object,
            staging,
            copy,
        };
        fixture.upload_now(host);
        Some(fixture)
    }

    /// What a submission's upload list does, run on its own and waited for.
    fn upload_now(&self, host: &Host) {
        let work = [(self.staging.clone(), self.copy.clone())];
        let refreshed = crate::texture::refresh_all(&work);
        let list = host.new_list().expect("upload list");
        let mut barriers = Vec::new();
        for upload in refreshed.iter().flatten() {
            barriers.extend(crate::texture::record_upload(
                &list,
                &self.copy,
                &self.staging,
                upload,
            ));
        }
        let barriers: Vec<_> = barriers.iter().map(|(r, b, a)| (r, *b, *a)).collect();
        list.texture_barriers(&barriers);
        list.close();
        host.execute(&[&list]);
    }

    /// Leaves the host texture in the state shaders read a heap's textures
    /// in (as the title's own transitions do).
    fn to_shader_resource(&self, host: &Host) {
        let list = host.new_list().expect("state list");
        let _ = list.move_texture(&self.copy, crate::backend::TextureState::SHADER_RESOURCE.0);
        list.keep(&self.copy.texture);
        list.close();
        host.execute(&[&list]);
    }

    /// A closed list that reads the texture on the GPU: its staging is
    /// brought up to date by the submission (`defer_texture`) and every
    /// subresource is copied into `out` at its footprint.
    fn reader(&self, host: &Host, out: &ID3D12Resource) -> Arc<HostList> {
        self.reader_via(host, out, Via::List)
    }

    /// [`Fixture::reader`], the texture brought up to date as the list's own
    /// (`Via::List`) or as one a heap views (`Via::Heap`: the list takes
    /// views from the heap, as a bindless draw does).
    fn reader_via(&self, host: &Host, out: &ID3D12Resource, via: Via) -> Arc<HostList> {
        self.reader_writing(host, out, via, None)
    }

    /// [`Fixture::reader_via`], the same list also writing `value` into the
    /// first word of memory at `address` at its landing (bottom of pipe).
    fn reader_writing(
        &self,
        host: &Host,
        out: &ID3D12Resource,
        via: Via,
        write: Option<(usize, u32)>,
    ) -> Arc<HostList> {
        let list = Arc::new(host.new_list().expect("reader list"));
        if let Some((address, value)) = write {
            list.defer_write(address as *mut u8, Written::Value(u64::from(value)), 4);
        }
        match via {
            Via::List => list.defer_texture(self.staging.clone(), self.copy.clone()),
            Via::Heap | Via::HeapAway => {
                let viewed = Arc::new(crate::bindless::Viewed::default());
                viewed.set_texture_slot(3, self.object as usize);
                // What shaders read lately is what a heap brings up.
                self.copy.stamp();
                list.defer_heap(&viewed);
            }
        }
        if let Some(barrier) =
            list.move_texture(&self.copy, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32)
        {
            // SAFETY: an open list and a retained texture.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
        }
        for i in 0..self.staging.subresource_count() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(out) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: self.staging.footprint(i),
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(&self.copy.texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: i as u32,
                },
            };
            // SAFETY: the footprint lies in `out`; both resources are kept.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
        list.keep(out);
        list.keep(&self.copy.texture);
        list.close();
        list
    }

    /// The texels the GPU holds in `out` (subresource by subresource, only
    /// the bytes of each row), and those the memory holds now, read through
    /// a fresh staging of the same memory.
    fn texels(&self, out: *const u8) -> Vec<u8> {
        let mut bytes = Vec::new();
        for i in 0..self.staging.subresource_count() {
            let f = self.staging.footprint(i);
            let (width, rows, depth) = (
                f.Footprint.Width as usize * 4,
                self.staging.rows_of(i) as usize,
                f.Footprint.Depth as usize,
            );
            let pitch = f.Footprint.RowPitch as usize;
            for slice in 0..depth {
                for row in 0..rows {
                    let at = f.Offset as usize + (slice * rows + row) * pitch;
                    // SAFETY: inside the readback buffer, as the footprint says.
                    bytes.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(out.add(at), width)
                    });
                }
            }
        }
        bytes
    }

    fn release(self) {
        crate::texture::tests::release_staging(self.object, self.staging);
        crate::object::release_ref(self.object);
    }
}

/// Whether the flight behind flies whole on the second host queue
/// (`MANGROVE_ASYNC_COMPUTE_DIRECT=1`), where the staging copies of the
/// landing it waits for run too.
/// B is taken for a title compute queue, so its flight is cut over both host
/// queues (`split::note_queue`; needs `AnyMemory`).
static B_CUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static B_ON_SECOND_QUEUE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How a list's texture is brought up to date.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Via {
    List,
    Heap,
    /// As `Heap`, the host texture left in a state shaders do not read it
    /// in (the landing moves it, `MANGROVE_FLIGHT_LEDGER`).
    HeapAway,
}

/// What the test makes the landing do to the texture's memory.
#[derive(Clone, Copy, Debug)]
enum Writes {
    /// The flight in the air writes the first word of the texture's memory.
    TheTexture,
    /// It writes a word of a page the texture does not lie in.
    Elsewhere,
}

/// A writes `value` bottom-of-pipe, its landing paused; B reads a texture
/// over memory as `writes` says. Returns whether the flights were as the
/// decision under test wants (false: another thread landed A first, try
/// again). What B's GPU read is checked against the memory every time.
fn once(host: &Host, mode: Mode, shape: Shape, writes: Writes, pause: bool, via: Via) -> bool {
    crate::resource::evict_unused();
    let (texture_pages, other_pages) = (
        Pages::new(crate::watch::PAGE),
        Pages::new(crate::watch::PAGE),
    );
    let (page, other) = (texture_pages.0, other_pages.0);
    // The texture lies at the start of its page; what is in the page is
    // the title's, made to differ by byte.
    let size = crate::watch::PAGE;
    // SAFETY: the page is ours, mapped.
    unsafe {
        let bytes = std::slice::from_raw_parts_mut(page as *mut u8, size);
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8 ^ 0x5A;
        }
    }
    let fixture = Fixture::new(host, page, shape).expect("texture");
    {
        // The texture holds the memory before any flight: the harness itself.
        let (probe, probe_ptr) = host
            .readback_buffer(fixture.staging.size_bytes())
            .expect("probe");
        // SAFETY: our mapped buffer.
        unsafe { probe_ptr.write_bytes(0, fixture.staging.size_bytes() as usize) };
        let list = fixture.reader(host, &probe);
        host.execute(&[&*list]);
        let held = fixture.texels(probe_ptr);
        assert!(
            held.iter().any(|&b| b != 0),
            "the texture is empty before the flights ({shape:?}), given up {}",
            fixture.copy.is_given_up()
        );
    }
    if via == Via::Heap {
        fixture.to_shader_resource(host);
    }
    let (out, out_ptr) = host
        .readback_buffer(fixture.staging.size_bytes())
        .expect("out");
    // SAFETY: our mapped buffer.
    unsafe { out_ptr.write_bytes(0, fixture.staging.size_bytes() as usize) };
    let value = 0xA1B2_C3D4_u32 ^ (mode as u32) << 8;
    let at = match writes {
        Writes::TheTexture => page,
        Writes::Elsewhere => other + 0x40,
    };

    TEST_PAUSE_LANDING.store(pause, Ordering::Release);
    let a = Arc::new(host.new_list().expect("a list"));
    a.defer_write(at as *mut u8, Written::Value(u64::from(value)), 4);
    a.close();
    host.execute_flight1(vec![a.clone()], vec![]);
    let first = flights_in_air(host) == 1;

    let b = fixture.reader_via(host, &out, via);
    let by_preparing = super::super::landed_by_preparing();
    let second = B_ON_SECOND_QUEUE.load(Ordering::Acquire);
    let cut = B_CUT.load(Ordering::Acquire);
    if cut {
        super::super::split::note_queue(&b, true);
        host.execute_flight1(vec![b.clone()], vec![]);
        super::super::split::note_queue(&b, false);
    } else if second {
        host.execute_flight1_on(vec![b], vec![], true, &[]);
    } else {
        host.execute_flight1(vec![b], vec![]);
    }
    let by_preparing = super::super::landed_by_preparing() - by_preparing;
    let in_air = flights_in_air(host);
    let queued = host
        .flight
        .lock()
        .unwrap()
        .flights
        .front()
        .map_or(0, |f| f.ledger.stages());
    // On, a texture the flight writes is queued for its landing and the
    // flight behind it waits for that landing on the GPU; one it does not
    // write is staged at once, and the flight is behind it all the same.
    // Without the second Metal queue of our D3D12 (`MANGROVE_ASYNC_QUEUE=1`)
    // there is nowhere to run the copies, and the flight lands first.
    let queued_on = mode == Mode::On && staging_behind::available(host);
    // A flight asked for the second host queue cannot wait there for a
    // landing whose staging copies run on that queue: it flies on the host
    // queue, behind the flight in the air all the same.
    let expected_in_air = match (queued_on, writes) {
        // A flight cut over both queues behind a landing that stages
        // textures lands it first, unless it flies whole
        // (`MANGROVE_CUT_STAGING_WHOLE`).
        (true, Writes::TheTexture) if cut && !overlap::cut_staging_whole() => 1,
        (true, _) | (_, Writes::Elsewhere) => 2,
        _ => 1,
    };
    let expected_queued =
        usize::from(queued_on && matches!(writes, Writes::TheTexture) && expected_in_air == 2);
    let taken = first && in_air == expected_in_air;
    if taken && queued_on && matches!(writes, Writes::TheTexture) && expected_in_air == 2 {
        assert_eq!(
            by_preparing, 0,
            "the preparation landed the flight in the air ({mode:?}, {writes:?}, {shape:?}, {via:?})"
        );
    }
    if taken {
        assert_eq!(
            queued, expected_queued,
            "textures queued on the newest flight ({mode:?}, {writes:?}, {shape:?})"
        );
    }
    if taken && pause && expected_in_air == 2 {
        // A ran on the GPU; its landing is paused: B waits for it on the
        // GPU and nothing it reads was staged or copied yet.
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            expected_queued == 0 || fixture.texels(out_ptr).iter().all(|&b| b == 0),
            "the flight behind ran before the landing ({mode:?}, {writes:?}, {shape:?})"
        );
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        assert!(
            until(Duration::from_secs(5), || !host.has_in_flight()),
            "the finisher landed both"
        );
    } else {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
    }
    // Whatever the flights did, the texels the GPU read are those of a
    // staging made after the landing: the oracle brings the whole texture up
    // from the memory as it is now and reads it back the same way.
    let got = fixture.texels(out_ptr);
    fixture.staging.invalidate();
    fixture.upload_now(host);
    // SAFETY: our mapped buffer.
    unsafe { out_ptr.write_bytes(0, fixture.staging.size_bytes() as usize) };
    let oracle = fixture.reader(host, &out);
    host.execute(&[&*oracle]);
    let want = fixture.texels(out_ptr);
    assert!(
        got == want,
        "{} nonzero of {}; got {:02x?} want {:02x?}",
        got.iter().filter(|&&b| b != 0).count(),
        got.len(),
        &got[..8],
        &want[..8]
    );
    assert!(
        got == want,
        "the GPU read texels other than a staging after the landing gives ({mode:?}, {writes:?}, {shape:?}, \
         taken {taken}): first difference at {:?}",
        got.iter().zip(&want).position(|(a, b)| a != b)
    );
    drop(out);
    fixture.release();
    a.reset();
    taken
}

/// With the host's queue wait for a landing on the GPU (else skipped, or
/// failing where `MANGROVE_TEST_NO_SKIP` is set).
fn needs_gpu_wait(host: &Host) -> bool {
    if overlap::gpu_wait_available(host) {
        return true;
    }
    assert!(
        std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
        "SKIPPED GPU TEST: no queue wait for a landing on the GPU"
    );
    eprintln!("SKIPPED GPU TEST: no queue wait for a landing on the GPU");
    false
}

fn run(mode: Mode, shape: Shape, writes: Writes) {
    run_via(mode, shape, writes, Via::List);
}

fn run_via(mode: Mode, shape: Shape, writes: Writes, via: Via) {
    let Some(host) = host() else {
        return;
    };
    if mode == Mode::On
        && !crate::needs_metal(
            "staging copies at a landing: the software adapter removes the device",
        )
    {
        return;
    }
    let _mode = StagingMode::new(mode);
    if needs_gpu_wait(host) {
        until_taken(|| once(host, mode, shape, writes, true, via));
    }
}

#[test]
fn off_staging_a_texture_the_flight_writes_lands_the_flight_first() {
    run(Mode::Off, TEXTURE_2D, Writes::TheTexture);
}

#[test]
fn check_staging_still_lands_the_flight_first() {
    run(Mode::Check, TEXTURE_2D, Writes::TheTexture);
}

#[test]
fn on_a_2d_texture_is_staged_at_the_landing_with_the_texels_a_landing_first_gives() {
    run(Mode::On, TEXTURE_2D, Writes::TheTexture);
}

#[test]
fn on_a_2d_array_is_staged_at_the_landing_with_every_slice_exact() {
    run(Mode::On, TEXTURE_2D_ARRAY, Writes::TheTexture);
}

#[test]
fn on_a_3d_texture_is_staged_at_the_landing_with_every_slice_exact() {
    run(Mode::On, TEXTURE_3D, Writes::TheTexture);
}

#[test]
fn on_a_1d_texture_is_staged_at_the_landing_exactly() {
    run(Mode::On, TEXTURE_1D, Writes::TheTexture);
}

#[test]
fn on_a_texture_the_flight_does_not_write_is_staged_at_once_and_not_queued() {
    run(Mode::On, TEXTURE_2D, Writes::Elsewhere);
}

#[test]
fn off_a_texture_the_flight_does_not_write_is_staged_at_once() {
    run(Mode::Off, TEXTURE_2D, Writes::Elsewhere);
}

/// The landings of the flights run without a pause: the staging, its copies
/// on the queue of our own and the landing signal never hold each other, the
/// watchdog (a wait it has to let go) stays at zero, and no texel is ever
/// stale.
#[test]
fn on_many_flights_with_staged_landings_never_hang_and_never_read_a_stale_texel() {
    let Some(host) = host() else {
        return;
    };
    if !crate::needs_metal("staging copies at a landing: the software adapter removes the device") {
        return;
    }
    let _mode = StagingMode::new(Mode::On);
    if !needs_gpu_wait(host) {
        return;
    }
    let forced = || overlap::counts()[overlap::Count::Forced as usize];
    let before = forced();
    let mut taken = 0;
    for i in 0..60 {
        let shape = [TEXTURE_2D, TEXTURE_2D_ARRAY, TEXTURE_3D, TEXTURE_1D][i % 4];
        let via = [Via::List, Via::Heap][(i / 4) % 2];
        if once(host, Mode::On, shape, Writes::TheTexture, false, via) {
            taken += 1;
        }
    }
    assert!(taken > 0, "some flights were behind one in the air");
    assert_eq!(forced(), before, "the watchdog let go of a wait");
    // The mode is read once per process outside tests: the unit module checks
    // its parsing; here only that the type is used.
    assert!(staging_behind::on());
}

#[test]
fn off_a_heap_texture_the_flight_writes_lands_the_flight_first() {
    run_via(Mode::Off, TEXTURE_2D, Writes::TheTexture, Via::Heap);
}

#[test]
fn on_a_heap_texture_is_staged_at_the_landing_with_the_texels_a_landing_first_gives() {
    run_via(Mode::On, TEXTURE_2D, Writes::TheTexture, Via::Heap);
}

#[test]
fn on_a_heap_3d_texture_is_staged_at_the_landing_with_every_slice_exact() {
    run_via(Mode::On, TEXTURE_3D, Writes::TheTexture, Via::Heap);
}

#[test]
fn on_a_heap_texture_the_flight_does_not_write_is_staged_at_once_and_not_queued() {
    run_via(Mode::On, TEXTURE_2D, Writes::Elsewhere, Via::Heap);
}

/// A frame's worth of flights: each writes the memory the next one reads as
/// a texture (through its own list or a heap), and all stay in the air (the
/// landings are paused). With the switch on no preparation lands the flight
/// ahead of it: the staging of every texture is queued on it, the flights
/// behind wait for the landings on the GPU, and when all are let go each
/// read exactly the texels a landing first gives.
#[test]
fn on_a_chain_of_flights_reading_what_the_one_before_writes_lands_none_in_a_preparation() {
    let Some(host) = host() else {
        return;
    };
    if !crate::needs_metal("staging copies at a landing: the software adapter removes the device") {
        return;
    }
    let _mode = StagingMode::new(Mode::On);
    if !needs_gpu_wait(host) || !staging_behind::available(host) {
        return;
    }
    const FLIGHTS: usize = 4;
    let forced = || overlap::counts()[overlap::Count::Forced as usize];
    let forced_before = forced();
    let ok = with_max_flights(FLIGHTS, || {
        (0..20).any(|_| {
            crate::resource::evict_unused();
            let pages: Vec<Pages> = (0..FLIGHTS)
                .map(|_| Pages::new(crate::watch::PAGE))
                .collect();
            for p in &pages {
                // SAFETY: the page is ours, mapped.
                unsafe {
                    let bytes = std::slice::from_raw_parts_mut(p.0 as *mut u8, crate::watch::PAGE);
                    for (i, b) in bytes.iter_mut().enumerate() {
                        *b = (i % 247) as u8 ^ 0x33;
                    }
                }
            }
            let fixtures: Vec<Fixture> = pages
                .iter()
                .map(|p| Fixture::new(host, p.0, TEXTURE_2D).expect("texture"))
                .collect();
            let outs: Vec<_> = fixtures
                .iter()
                .map(|f| {
                    let (out, ptr) = host.readback_buffer(f.staging.size_bytes()).expect("out");
                    // SAFETY: our mapped buffer.
                    unsafe { ptr.write_bytes(0, f.staging.size_bytes() as usize) };
                    (out, ptr)
                })
                .collect();
            for f in &fixtures {
                f.to_shader_resource(host);
            }
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            let before = super::super::landed_by_preparing();
            // Flight 0 writes page 0; flight i reads texture i - 1 (page i - 1,
            // written by the flight before it) and writes page i.
            let first = Arc::new(host.new_list().expect("first list"));
            first.defer_write(pages[0].0 as *mut u8, Written::Value(0x1000_0001), 4);
            first.close();
            host.execute_flight1(vec![first.clone()], vec![]);
            for i in 1..FLIGHTS {
                let via = if i % 2 == 0 { Via::Heap } else { Via::List };
                let list = fixtures[i - 1].reader_writing(
                    host,
                    &outs[i].0,
                    via,
                    Some((pages[i].0, 0x1000_0001 + i as u32)),
                );
                host.execute_flight1(vec![list], vec![]);
            }
            let in_air = flights_in_air(host);
            let landed = super::super::landed_by_preparing() - before;
            let queued: usize = host
                .flight
                .lock()
                .unwrap()
                .flights
                .iter()
                .map(|f| f.ledger.stages())
                .sum();
            let taken = in_air == FLIGHTS;
            if taken {
                assert_eq!(landed, 0, "a preparation landed a flight in the air");
                assert_eq!(queued, FLIGHTS - 1, "one staging queued behind each flight");
            }
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            assert!(
                until(Duration::from_secs(10), || !host.has_in_flight()),
                "the finisher landed every flight"
            );
            if taken {
                for i in 1..FLIGHTS {
                    let f = &fixtures[i - 1];
                    let got = f.texels(outs[i].1);
                    f.staging.invalidate();
                    f.upload_now(host);
                    // SAFETY: our mapped buffer.
                    unsafe { outs[i].1.write_bytes(0, f.staging.size_bytes() as usize) };
                    let oracle = f.reader(host, &outs[i].0);
                    host.execute(&[&*oracle]);
                    assert!(
                        got == f.texels(outs[i].1),
                        "flight {i} read texels other than a staging after the landing gives"
                    );
                }
            }
            drop(outs);
            for f in fixtures {
                f.release();
            }
            first.reset();
            taken
        })
    });
    assert!(ok, "the chain was always landed by another thread first");
    assert_eq!(forced(), forced_before, "the watchdog let go of a wait");
}

/// With the ledger on, a heap's texture in another state than the one shaders
/// read it in is staged at the landing and moved there by the landing's own
/// list: no landing in the preparation, the texels as a landing first gives,
/// and the host texture ends in the readable state.
#[test]
fn ledger_on_a_heap_texture_in_another_state_is_moved_and_staged_at_the_landing() {
    let Some(host) = host() else {
        return;
    };
    // A host texture moved between states by the landing's own list. A CI
    // run on the software adapter ended in a device removed with
    // `DXGI_ERROR_INVALID_CALL` among the staging tests, before the
    // harness could name the test; this is the one that moves states, and
    // D3DMetal takes what that adapter refuses. Unconfirmed: run it with
    // `MANGROVE_TEST_ANY_ADAPTER=1` to see.
    if !crate::needs_metal("a heap texture in another state moved by a landing's list") {
        return;
    }
    struct Ledger(u8);
    impl Drop for Ledger {
        fn drop(&mut self) {
            crate::host::flight::ledger::TEST_MODE.store(self.0, Ordering::Release);
        }
    }
    let _ledger = Ledger(crate::host::flight::ledger::TEST_MODE.swap(
        1 + crate::host::flight::ledger::Mode::On as u8,
        Ordering::AcqRel,
    ));
    let _mode = StagingMode::new(Mode::On);
    if needs_gpu_wait(host) {
        until_taken(|| {
            once(
                host,
                Mode::On,
                TEXTURE_2D,
                Writes::TheTexture,
                true,
                Via::HeapAway,
            )
        });
    }
}

/// A flight asked for the second host queue behind a landing with staging
/// copies: the queue would wait for the landing ahead of the very copies the
/// landing waits for (both on the second Metal lane), and only the
/// watchdog's let-go (3 s) ended it. It flies on the host queue now, behind
/// the flight in the air: no wait let go, the texels a landing first gives,
/// and fast.
#[test]
fn ledger_on_a_flight_on_the_second_queue_never_waits_for_a_landing_that_stages_there() {
    let Some(host) = host() else {
        return;
    };
    struct Ledger(u8);
    impl Drop for Ledger {
        fn drop(&mut self) {
            crate::host::flight::ledger::TEST_MODE.store(self.0, Ordering::Release);
            B_ON_SECOND_QUEUE.store(false, Ordering::Release);
        }
    }
    let _ledger = Ledger(crate::host::flight::ledger::TEST_MODE.swap(
        1 + crate::host::flight::ledger::Mode::On as u8,
        Ordering::AcqRel,
    ));
    let _mode = StagingMode::new(Mode::On);
    if !needs_gpu_wait(host)
        || !staging_behind::available(host)
        || !crate::host::gpu_copies::async_queue()
    {
        return;
    }
    let forced = || overlap::counts()[overlap::Count::Forced as usize];
    let before = forced();
    B_ON_SECOND_QUEUE.store(true, Ordering::Release);
    crate::host::with_async_compute(true, || {
        crate::host::with_async_compute_direct(true, || {
            let started = Instant::now();
            for via in [Via::List, Via::Heap] {
                until_taken(|| once(host, Mode::On, TEXTURE_2D, Writes::TheTexture, true, via));
            }
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "the flights waited for each other"
            );
        });
    });
    assert_eq!(forced(), before, "the watchdog let go of a wait");
}

/// `MANGROVE_CUT_STAGING_WHOLE=1`: a flight that would be cut over both host
/// queues, behind a landing that stages the texture it reads on the second
/// lane, flies whole on the host queue behind the GPU wait (no landing on the
/// CPU, the texels those of a staging after the landing, nothing waits for
/// anything); off, it lands that flight first, as before. Fast either way.
#[test]
fn a_cut_flight_behind_a_landing_with_stages_flies_whole_with_the_switch() {
    let Some(host) = host() else {
        return;
    };
    if !crate::needs_metal("staging copies at a landing: the software adapter removes the device") {
        return;
    }
    struct Reset(u8, u8);
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::host::flight::ledger::TEST_MODE.store(self.0, Ordering::Release);
            overlap::TEST_SPLIT_WAIT.store(self.1, Ordering::Release);
            overlap::TEST_CUT_WHOLE.store(0, Ordering::Release);
            B_CUT.store(false, Ordering::Release);
        }
    }
    let _reset = Reset(
        crate::host::flight::ledger::TEST_MODE.swap(
            1 + crate::host::flight::ledger::Mode::On as u8,
            Ordering::AcqRel,
        ),
        overlap::TEST_SPLIT_WAIT.swap(2, Ordering::AcqRel),
    );
    let _mode = StagingMode::new(Mode::On);
    let _any = super::frame_pattern_tests::AnyMemory::on();
    if !needs_gpu_wait(host)
        || !staging_behind::available(host)
        || !crate::host::gpu_copies::async_queue()
    {
        return;
    }
    let forced = || overlap::counts()[overlap::Count::Forced as usize];
    let before = forced();
    B_CUT.store(true, Ordering::Release);
    for whole in [false, true] {
        overlap::TEST_CUT_WHOLE.store(if whole { 2 } else { 1 }, Ordering::Release);
        let flown = || overlap::counts()[overlap::Count::CutWhole as usize];
        let seen = || overlap::counts()[overlap::Count::CutWithStages as usize];
        let (whole_before, seen_before) = (flown(), seen());
        let started = Instant::now();
        for via in [Via::List, Via::Heap] {
            until_taken(|| once(host, Mode::On, TEXTURE_2D, Writes::TheTexture, true, via));
        }
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the flights waited for each other"
        );
        assert!(
            seen() > seen_before,
            "a cut flight met a landing with stages"
        );
        assert_eq!(
            flown() > whole_before,
            whole,
            "flown whole only with the switch"
        );
    }
    assert_eq!(forced(), before, "the watchdog let go of a wait");
}
