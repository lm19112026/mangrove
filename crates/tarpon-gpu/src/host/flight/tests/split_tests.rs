//! A flight cut over two host queues (`TARPON_ASYNC_QUEUE=1` under direct
//! title memory, `split`): the title's graphics and compute queues, each
//! list held behind a gate the test opens, so that what the queues hold is
//! taken as one piece, one flight.
//!
//! With the switch in the environment (read by our D3D12 too) and our
//! D3D12, the flight is cut ([`split::TEST_ANY_MEMORY`] stands in for direct
//! title memory): a reader behind the title's wait for a slow writer on the
//! other queue reads the writer's value, and two unlinked writers run at
//! once on our D3D12's two Metal queues. Without it the same flights run on
//! one host queue and read the same values.

use super::*;
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
    D3D12_ROOT_DESCRIPTOR1, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV,
    D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_0, D3D12_ROOT_SIGNATURE_DESC1,
    D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_VISIBILITY_ALL,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0,
    D3D12SerializeVersionedRootSignature, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};

/// Spins `p[0]` rounds from `p[1]`, then writes `p[1]` (plus `x & p[2]`,
/// zero, so the write waits for the loop) to word 0 of `data`: `p` is t0,
/// `data` u0.
const WRITER: &[u8] = b"StructuredBuffer<uint> p : register(t0);
RWByteAddressBuffer data : register(u0);
[numthreads(1, 1, 1)]
void main() {
    uint n = p[0];
    uint x = p[1];
    [loop] for (uint i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; }
    data.Store(12, x);
    data.Store(0, p[1] + (x & p[2]));
}";

/// Copies word 0 of t0 to word 0 of u0.
const READER: &[u8] = b"StructuredBuffer<uint> src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() { dst.Store(0, src[0]); }";

/// Rounds of [`WRITER`]: about 50 ms on an M5 Max's GPU
/// (`TARPON_TEST_SPIN`).
fn spin_rounds() -> u32 {
    std::env::var("TARPON_TEST_SPIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4_000_000)
}

const GREATER_EQUAL: u32 = 7;

/// The kernels and what they bind: a root SRV (t0) and a root UAV (u0).
struct Kit {
    root: ID3D12RootSignature,
    writer: ID3D12PipelineState,
    reader: ID3D12PipelineState,
}

fn compile(src: &[u8]) -> Vec<u8> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::s;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source.
    let made = unsafe {
        D3DCompile(
            src.as_ptr().cast(),
            src.len(),
            None,
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = made {
        // SAFETY: the error blob holds the compiler's message.
        let message = errors.map(|b| unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(
                b.GetBufferPointer().cast::<u8>(),
                b.GetBufferSize(),
            ))
            .into_owned()
        });
        panic!("D3DCompile cs_5_1: {e} {message:?}");
    }
    let code = code.expect("bytecode");
    // SAFETY: the blob owns its bytes.
    unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    }
    .to_vec()
}

impl Kit {
    fn new(host: &Host) -> Kit {
        use crate::backend::HostPipelines;
        let param = |kind| D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            param(D3D12_ROOT_PARAMETER_TYPE_SRV),
            param(D3D12_ROOT_PARAMETER_TYPE_UAV),
        ];
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                },
            },
        };
        let mut blob = None;
        // SAFETY: a valid description; the parameters outlive the call.
        unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }
            .expect("root signature");
        let blob = blob.expect("root signature blob");
        // SAFETY: the blob owns its bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        let root = host.create_root_signature(bytes).expect("root signature");
        let writer = host
            .create_compute_pipeline(&root, &compile(WRITER))
            .expect("writer");
        let reader = host
            .create_compute_pipeline(&root, &compile(READER))
            .expect("reader");
        Kit {
            root,
            writer,
            reader,
        }
    }
}

/// A buffer the CPU sees: the buffer and its words.
struct Words {
    buffer: ID3D12Resource,
    at: *mut u32,
}

impl Words {
    fn new(host: &Host, words: &[u32]) -> Words {
        let (buffer, at) = HostMemory::shared_buffer(host, 64).expect("shared buffer");
        let at = at.cast::<u32>();
        for i in 0..16 {
            // SAFETY: a mapped 64-byte buffer.
            unsafe { at.add(i).write_volatile(words.get(i).copied().unwrap_or(0)) };
        }
        Words { buffer, at }
    }

    fn word(&self, i: usize) -> u32 {
        // SAFETY: a mapped 64-byte buffer.
        unsafe { self.at.add(i).read_volatile() }
    }

    fn gpu(&self) -> u64 {
        // SAFETY: a live buffer.
        unsafe { self.buffer.GetGPUVirtualAddress() }
    }
}

/// A title queue of `kind` (0 graphics, 2 compute).
fn title_queue(kind: u32) -> This {
    if kind == 0 {
        return crate::queue::create_direct_for_test();
    }
    let mut q = std::ptr::null();
    assert_eq!(
        crate::queue::create(
            std::ptr::null(),
            &crate::queue::QueueDesc::compute(),
            &crate::queue::QUEUE_IID,
            &mut q
        ),
        S_OK
    );
    q
}

fn title_fence() -> This {
    let mut f = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f),
        S_OK
    );
    f
}

/// An open title list of `kind`, and its allocator.
fn title_list(kind: u32) -> (This, This) {
    let null = std::ptr::null();
    let alloc_iid = crate::object::guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    );
    let list_iid = crate::object::guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    );
    let mut alloc = null;
    assert_eq!(
        crate::list::create_allocator(null, kind, &alloc_iid, &mut alloc),
        S_OK
    );
    let mut list = null;
    assert_eq!(
        crate::list::create_list(null, 0, kind, alloc, null, &list_iid, &mut list),
        S_OK
    );
    (alloc, list)
}

/// Records into title list `list` one dispatch of `pso` reading `src` (t0)
/// and writing `dst` (u0).
fn dispatch(list: This, kit: &Kit, pso: &ID3D12PipelineState, src: &Words, dst: &Words) {
    let host_list = crate::list::host_list(list).expect("host list");
    // SAFETY: an open host list; live root signature, pipeline and buffers
    // (the list keeps them).
    unsafe {
        host_list.list.SetComputeRootSignature(&kit.root);
        host_list.list.SetPipelineState(pso);
        host_list
            .list
            .SetComputeRootShaderResourceView(0, src.gpu());
        host_list
            .list
            .SetComputeRootUnorderedAccessView(1, dst.gpu());
        host_list.list.Dispatch(1, 1, 1);
    }
    for w in [src, dst] {
        host_list.keep(&w.buffer);
    }
}

/// The gate every first list waits behind, opened once all is submitted.
struct Flag(Box<std::sync::atomic::AtomicU64>);

impl Flag {
    fn new() -> Flag {
        Flag(Box::new(std::sync::atomic::AtomicU64::new(0)))
    }

    fn address(&self) -> u64 {
        std::ptr::from_ref(&*self.0) as u64
    }

    fn open(&self) {
        self.0.store(1, Ordering::Release);
    }
}

/// [`split::TEST_ANY_MEMORY`] on while it lives.
struct AnyMemory;

impl AnyMemory {
    fn on() -> AnyMemory {
        split::TEST_ANY_MEMORY.store(true, Ordering::Release);
        AnyMemory
    }
}

impl Drop for AnyMemory {
    fn drop(&mut self) {
        split::TEST_ANY_MEMORY.store(false, Ordering::Release);
    }
}

/// Our D3D12's Metal queues' GPU nanoseconds since the start: the first's,
/// the second's, both at once (`TarponLaneTotals`); `None` on another
/// D3D12.
fn lane_totals() -> Option<[u64; 3]> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain module queries with NUL-terminated names.
    let f = unsafe {
        let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
        if module.is_null() {
            return None;
        }
        GetProcAddress(module, c"TarponLaneTotals".as_ptr().cast())?
    };
    // SAFETY: the export's ABI (`extern "system" fn(u32) -> u64`).
    let f = unsafe {
        std::mem::transmute::<unsafe extern "system" fn() -> isize, extern "system" fn(u32) -> u64>(
            f,
        )
    };
    Some([f(0), f(1), f(2)])
}

/// How the reader is linked to the writer: by a fence the writer's queue
/// signals and the reader's queue waits for, or by a bottom-of-pipe value
/// the writer's list writes and the reader's list waits for.
#[derive(Clone, Copy, Debug)]
enum Link {
    Fence,
    Value,
}

/// A slow writer on one title queue, the reader on the other behind
/// `link`, both held behind a gate and taken as one piece: the reader reads
/// the round's value every time. With the flight cut, the reader ran on the
/// other host queue than the writer, ordered only by the GPU wait the cut
/// put in.
fn reader_waits_for_the_writer(writer_compute: bool, link: Link) {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, false);
    let _any = AnyMemory::on();
    let cut = split::applies();
    let kit = Kit::new(host);
    let (writer_kind, reader_kind) = if writer_compute { (2, 0) } else { (0, 2) };
    let wq = title_queue(writer_kind);
    let rq = title_queue(reader_kind);
    // With the flight cut, three more rounds without the waits within it:
    // how often the reader then reads before the write (printed: how far
    // it gets is the GPU's).
    let mut early = 0;
    for round in 1..=if cut { 6 } else { 3 } {
        let waits = round <= 3;
        let _no_waits = (!waits).then(NoWaits::on);
        let value = 0x5100 + round;
        let flag = Flag::new();
        let p = Words::new(host, &[spin_rounds(), value]);
        let data = Words::new(host, &[]);
        let out = Words::new(host, &[]);
        let written = Box::new(0u64);
        let (_wa, wl) = title_list(writer_kind);
        let (_ra, rl) = title_list(reader_kind);
        let (link_fence, done) = (title_fence(), title_fence());
        crate::list::wait64(wl, flag.address(), GREATER_EQUAL, 1, 0);
        dispatch(wl, &kit, &kit.writer, &p, &data);
        if let Link::Value = link {
            crate::list::host_list(wl).expect("host list").defer_write(
                std::ptr::from_ref(&*written).cast_mut().cast(),
                Written::Value(u64::from(round)),
                8,
            );
            crate::list::wait64(
                rl,
                std::ptr::from_ref(&*written) as u64,
                GREATER_EQUAL,
                u64::from(round),
                0,
            );
        }
        dispatch(rl, &kit, &kit.reader, &data, &out);
        close_title_list(wl);
        close_title_list(rl);
        queue_execute(wq, &[wl]);
        if let Link::Fence = link {
            queue_signal(wq, link_fence, 1);
            assert_eq!(crate::queue::wait_for_test(rq, link_fence, 1), S_OK);
        }
        queue_execute(rq, &[rl]);
        queue_signal(rq, done, 1);
        let before = split::totals();
        flag.open();
        assert!(
            wait_fence(done, 1, Duration::from_secs(20)),
            "the reader's queue did not finish"
        );
        host.finish_flight_now();
        let after = split::totals();
        assert_eq!(data.word(0), value, "round {round}: the writer ran");
        if !waits {
            early += u32::from(out.word(0) != value);
            continue;
        }
        assert_eq!(
            out.word(0),
            value,
            "round {round}: the reader read before the write ({link:?}, writer on the compute queue: {writer_compute})"
        );
        if cut {
            assert!(after[0] > before[0], "round {round}: a flight was cut");
            assert!(
                after[1] > before[1],
                "round {round}: a compute queue's segment went to the second host queue"
            );
        }
        eprintln!(
            "reader behind a slow writer ({link:?}, writer on the {} queue): round {round} read {:#x}; flights cut {}, \
             hand-offs {}, host queue waits within a flight {}",
            if writer_compute {
                "compute"
            } else {
                "graphics"
            },
            out.word(0),
            after[0] - before[0],
            after[3] - before[3],
            after[4] - before[4]
        );
    }
    if cut {
        eprintln!(
            "reader behind a slow writer ({link:?}, writer on the {} queue): without the waits within the flight \
             {early} of 3 reads came before the write",
            if writer_compute {
                "compute"
            } else {
                "graphics"
            },
        );
    }
}

/// [`split::TEST_NO_WAITS`] on while it lives.
struct NoWaits;

impl NoWaits {
    fn on() -> NoWaits {
        split::TEST_NO_WAITS.store(true, Ordering::Release);
        NoWaits
    }
}

impl Drop for NoWaits {
    fn drop(&mut self) {
        split::TEST_NO_WAITS.store(false, Ordering::Release);
    }
}

#[test]
fn compute_waits_for_a_graphics_write_behind_a_title_fence() {
    reader_waits_for_the_writer(false, Link::Fence);
}

#[test]
fn graphics_waits_for_a_compute_write_behind_a_title_fence() {
    reader_waits_for_the_writer(true, Link::Fence);
}

#[test]
fn compute_waits_for_a_graphics_bottom_of_pipe_value() {
    reader_waits_for_the_writer(false, Link::Value);
}

#[test]
fn graphics_waits_for_a_compute_bottom_of_pipe_value() {
    reader_waits_for_the_writer(true, Link::Value);
}

/// Two slow writers, one on each title queue, that nothing links, taken as
/// one piece: with the flight cut on our D3D12, its two Metal queues ran at
/// once for most of the shorter one's GPU time (their command buffers' GPU
/// timestamps); without the cut, they ran one after the other on one.
#[test]
fn unlinked_queues_run_at_once_in_one_flight() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, false);
    let _any = AnyMemory::on();
    let cut = split::applies();
    let kit = Kit::new(host);
    let (gq, cq) = (title_queue(0), title_queue(2));
    let flag = Flag::new();
    let (pg, pc) = (
        Words::new(host, &[spin_rounds(), 11]),
        Words::new(host, &[spin_rounds(), 22]),
    );
    let (dg, dc) = (Words::new(host, &[]), Words::new(host, &[]));
    let (_ga, gl) = title_list(0);
    let (_ca, cl) = title_list(2);
    crate::list::wait64(gl, flag.address(), GREATER_EQUAL, 1, 0);
    crate::list::wait64(cl, flag.address(), GREATER_EQUAL, 1, 0);
    dispatch(gl, &kit, &kit.writer, &pg, &dg);
    dispatch(cl, &kit, &kit.writer, &pc, &dc);
    close_title_list(gl);
    close_title_list(cl);
    let (gd, cd) = (title_fence(), title_fence());
    queue_execute(gq, &[gl]);
    queue_signal(gq, gd, 1);
    queue_execute(cq, &[cl]);
    queue_signal(cq, cd, 1);
    let lanes_before = lane_totals();
    let before = split::totals();
    let started = Instant::now();
    flag.open();
    assert!(
        wait_fence(gd, 1, Duration::from_secs(20)) && wait_fence(cd, 1, Duration::from_secs(20))
    );
    let wall = started.elapsed();
    host.finish_flight_now();
    let after = split::totals();
    assert_eq!((dg.word(0), dc.word(0)), (11, 22), "both writers ran");
    let lanes = lane_totals()
        .zip(lanes_before)
        .map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]]);
    eprintln!(
        "unlinked queues in one flight: {:.1} ms on the wall clock; flights cut {}; GPU ms of the first Metal \
         queue, the second, both at once: {:?}",
        wall.as_secs_f64() * 1e3,
        after[0] - before[0],
        lanes.map(|l| l.map(|n| n as f64 / 1e6))
    );
    if cut {
        assert!(after[0] > before[0], "the flight was cut");
        let [first, second, both] = lanes.expect("our D3D12's lane times");
        let shorter = first.min(second);
        assert!(shorter > 0, "both Metal queues ran work");
        assert!(
            both * 2 > shorter,
            "the two Metal queues ran at once for {both} of {shorter} ns"
        );
    }
}

/// Cut flights launched on `tarpon-launch` (`TARPON_SPLIT_ASYNC_LAUNCH=1`)
/// with the plan worked out by the submitting thread: the same reads and
/// the same cuts as launched on the submitting thread.
struct SplitAsync {
    prev_async: u8,
    prev_split: u8,
}

impl SplitAsync {
    fn on() -> SplitAsync {
        SplitAsync {
            prev_async: TEST_ASYNC_LAUNCH.swap(2, Ordering::AcqRel),
            prev_split: TEST_SPLIT_ASYNC_LAUNCH.swap(2, Ordering::AcqRel),
        }
    }
}

impl Drop for SplitAsync {
    fn drop(&mut self) {
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        wait_all_launched();
        TEST_ASYNC_LAUNCH.store(self.prev_async, Ordering::Release);
        TEST_SPLIT_ASYNC_LAUNCH.store(self.prev_split, Ordering::Release);
    }
}

/// Runs `body` with the switch on and says whether `tarpon-launch` took a
/// cut flight meanwhile: it must, wherever the flights are cut.
fn with_split_async(body: impl FnOnce()) {
    let _on = SplitAsync::on();
    let before = split::ASYNC_TOTAL.load(Ordering::Acquire);
    body();
    if host().is_some() && crate::host::gpu_copies::async_queue() {
        assert!(
            split::ASYNC_TOTAL.load(Ordering::Acquire) > before,
            "the cut flights went to tarpon-launch with their plan"
        );
    }
}

#[test]
fn compute_waits_for_a_graphics_write_behind_a_title_fence_launched_async() {
    with_split_async(|| reader_waits_for_the_writer(false, Link::Fence));
}

#[test]
fn graphics_waits_for_a_compute_write_behind_a_title_fence_launched_async() {
    with_split_async(|| reader_waits_for_the_writer(true, Link::Fence));
}

#[test]
fn compute_waits_for_a_graphics_bottom_of_pipe_value_launched_async() {
    with_split_async(|| reader_waits_for_the_writer(false, Link::Value));
}

#[test]
fn graphics_waits_for_a_compute_bottom_of_pipe_value_launched_async() {
    with_split_async(|| reader_waits_for_the_writer(true, Link::Value));
}

#[test]
fn unlinked_queues_run_at_once_in_one_flight_launched_async() {
    with_split_async(unlinked_queues_run_at_once_in_one_flight);
}
