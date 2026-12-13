//! Holds (`MangroveExecuteHeld`, `MangroveRelease`, `MangroveHoldState`): a
//! submission encoded now runs only once it is released, with the fence
//! signals after it and whatever is submitted after it, on any queue; work
//! that needs the GPU done with what came before (a UAV clear on the CPU)
//! waits for the release in its `ExecuteCommandLists`; a hold nobody
//! releases is released by the watchdog. Mangrove's held launches
//! (`MANGROVE_LAUNCH_HELD`) encode the next host submission while the GPU
//! still runs the one before, and commit it once that one landed. Small
//! buffers and copies only. Skipped where winemetal is not installed
//! (`MANGROVE_TEST_NO_SKIP=1` fails instead). Holds are one for the process:
//! the tests take turns. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test hold`.

#![cfg(windows)]

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{S_FALSE, S_OK};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// Holds are one for all queues and devices: one test at a time.
fn one_at_a_time() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn device() -> Option<ID3D12Device> {
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        mangrove_d3d12::D3D12CreateDevice(
            std::ptr::null_mut(),
            D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
    };
    // SAFETY: on success `out` is an ID3D12Device we own.
    (hr.is_ok() && !out.is_null()).then(|| unsafe { ID3D12Device::from_raw(out) })
}

/// Fails where `MANGROVE_TEST_NO_SKIP` asks that nothing be skipped.
fn skipped(why: &str) {
    assert!(
        std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
        "SKIPPED GPU TEST: {why}"
    );
    eprintln!("SKIPPED GPU TEST: {why}");
}

/// A buffer of `len` bytes in a heap of `kind`.
fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    len: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: kind,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: len,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                    ..Default::default()
                },
                state,
                None,
                &mut r,
            )
            .expect("a buffer");
    }
    r.expect("a buffer")
}

/// A transition barrier of all of `r`.
fn transition(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    // SAFETY: a borrowed interface pointer, never released through the
    // barrier (it is in a `ManuallyDrop`).
    let resource = unsafe { std::mem::transmute_copy(r) };
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: resource,
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn hold_state() -> u32 {
    mangrove_d3d12::MangroveHoldState()
}

/// D3D12 objects are free-threaded: shared with a thread of the test.
struct Free<T>(T);
// SAFETY: D3D12 interfaces may be used from any thread.
unsafe impl<T> Send for Free<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Free<T> {}

/// What one test holds: a queue, a fence, a source of words (word `i` is
/// `i + 1`, then whatever a test writes) and a destination read on the CPU.
struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    src: ID3D12Resource,
    dst: ID3D12Resource,
}

const WORDS: u64 = 64;

impl Rig {
    fn new() -> Option<Rig> {
        let device = device()?;
        let (queue, fence) = Rig::queue_and_fence(&device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let src = buffer(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            WORDS * 4,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let dst = buffer(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            WORDS * 4,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let rig = Rig {
            device,
            queue,
            fence,
            src,
            dst,
        };
        rig.with_words(&rig.src, |w| {
            for (i, word) in w.iter_mut().enumerate() {
                *word = i as u32 + 1;
            }
        });
        Some(rig)
    }

    fn queue_and_fence(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
    ) -> Option<(ID3D12CommandQueue, ID3D12Fence)> {
        // SAFETY: plain D3D12 calls.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: kind,
                    ..Default::default()
                })
                .ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            Some((queue, fence))
        }
    }

    /// `f` over the words of `r`, mapped.
    fn with_words<T>(&self, r: &ID3D12Resource, f: impl FnOnce(&mut [u32]) -> T) -> T {
        let mut p = std::ptr::null_mut();
        // SAFETY: a mappable buffer of `WORDS` words, unmapped after.
        unsafe {
            r.Map(0, None, Some(&mut p)).expect("mapped");
            let out = f(std::slice::from_raw_parts_mut(
                p.cast::<u32>(),
                WORDS as usize,
            ));
            r.Unmap(0, None);
            out
        }
    }

    fn word(&self, i: usize) -> u32 {
        self.with_words(&self.dst, |w| w[i])
    }

    fn words(&self, from: usize, n: usize) -> Vec<u32> {
        self.with_words(&self.dst, |w| w[from..from + n].to_vec())
    }

    /// A closed list of type `kind` that `record` filled.
    fn list(
        &self,
        kind: D3D12_COMMAND_LIST_TYPE,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> ID3D12GraphicsCommandList {
        // SAFETY: plain D3D12 calls on live objects; the allocator is kept
        // by the list (ours keeps what it records).
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(kind)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, kind, &allocator, None)
                .expect("a list");
            record(&list);
            list.Close().expect("closed");
            std::mem::forget(allocator);
            list
        }
    }

    /// A closed list copying source words `from..from + n` to destination
    /// word `to`.
    fn copy(&self, from: u64, to: u64, n: u64) -> ID3D12GraphicsCommandList {
        self.list(D3D12_COMMAND_LIST_TYPE_DIRECT, |l| {
            // SAFETY: an open list; both buffers hold `WORDS` words.
            unsafe { l.CopyBufferRegion(&self.dst, to * 4, &self.src, from * 4, n * 4) }
        })
    }

    fn held(&self, lists: &[&ID3D12GraphicsCommandList]) -> windows::core::HRESULT {
        let lists: Vec<Option<ID3D12CommandList>> = lists.iter().map(|l| l.cast().ok()).collect();
        // SAFETY: our queue and lists.
        unsafe {
            mangrove_d3d12::MangroveExecuteHeld(
                self.queue.as_raw(),
                lists.as_ptr(),
                lists.len() as u32,
            )
        }
    }

    fn execute(&self, lists: &[&ID3D12GraphicsCommandList]) {
        let lists: Vec<Option<ID3D12CommandList>> = lists.iter().map(|l| l.cast().ok()).collect();
        // SAFETY: our queue and lists.
        unsafe { self.queue.ExecuteCommandLists(&lists) };
    }

    fn release(&self) -> windows::core::HRESULT {
        // SAFETY: our queue.
        unsafe { mangrove_d3d12::MangroveRelease(self.queue.as_raw()) }
    }

    fn signal(&self, value: u64) {
        // SAFETY: our queue and fence.
        unsafe { self.queue.Signal(&self.fence, value) }.expect("signalled");
    }

    fn reached(&self) -> u64 {
        // SAFETY: our fence.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// Waits up to `limit` for the fence to reach `value`.
    fn wait(&self, value: u64, limit: Duration) -> bool {
        until(limit, || self.reached() >= value)
    }

    /// Waits until everything submitted so far ran (a signal behind it).
    fn finish(&self, value: u64) {
        self.signal(value);
        assert!(
            self.wait(value, Duration::from_secs(5)),
            "the GPU ran what was submitted"
        );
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

/// Held work runs once released, with the signal after it; work executed
/// (normally) after it, and its signal, wait behind it.
#[test]
fn held_work_and_what_follows_it_run_once_released() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    rig.finish(1);
    assert_eq!(hold_state(), 0, "no hold yet");
    // Held: word 0 takes 1, word 2 takes 3.
    let held = rig.copy(0, 0, 1);
    let held_late = rig.copy(2, 2, 1);
    let hr = rig.held(&[&held]);
    if hr != S_OK {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    assert_eq!(hold_state(), 1, "a hold lasts, no encoding waits for it");
    rig.signal(2);
    // Submitted after the hold: held behind it. Word 0 takes 4 after the
    // held copy wrote 1.
    let over = rig.copy(3, 0, 1);
    rig.execute(&[&held_late, &over]);
    rig.signal(3);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        rig.reached(),
        1,
        "nothing behind the hold reached its signal"
    );
    assert_eq!(
        (rig.word(0), rig.word(2)),
        (0, 0),
        "the held copies did not run"
    );
    assert_eq!(rig.release(), S_OK);
    assert_eq!(hold_state(), 0, "released");
    assert!(
        rig.wait(3, Duration::from_secs(5)),
        "released: the signals behind it reached"
    );
    assert_eq!(
        rig.word(0),
        4,
        "the work submitted after the hold ran after the held copy"
    );
    assert_eq!(rig.word(2), 3, "and all of it ran");
    assert_eq!(rig.release(), S_FALSE, "nothing held now");
}

/// One hold at a time: a second asked while the first lasts is refused,
/// and nothing of it runs then.
#[test]
fn a_second_hold_is_refused_while_one_lasts() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let first = rig.copy(4, 4, 1);
    if rig.held(&[&first]) != S_OK {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    let second = rig.copy(5, 5, 1);
    assert_eq!(rig.held(&[&second]), S_FALSE, "refused");
    assert_eq!(rig.release(), S_OK);
    rig.finish(1);
    assert_eq!(
        (rig.word(4), rig.word(5)),
        (5, 0),
        "the first ran, the refused one not at all"
    );
}

/// A hold nobody releases is released by the watchdog after about 2 s: the
/// GPU does not wait for good.
#[test]
fn a_hold_left_is_released_by_the_watchdog() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let held = rig.copy(6, 6, 1);
    if rig.held(&[&held]) != S_OK {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    rig.signal(1);
    assert!(!rig.wait(1, Duration::from_millis(500)), "held for now");
    assert!(
        rig.wait(1, Duration::from_secs(4)),
        "the watchdog released it"
    );
    assert_eq!(rig.word(6), 7);
    assert_eq!(hold_state(), 0);
    assert_eq!(rig.release(), S_FALSE, "the watchdog released it already");
}

/// A hold begun with no lists (and a null array) returns at once; the work
/// and the signal submitted after it on its queue wait for the release.
#[test]
fn a_hold_begun_with_no_lists_holds_what_is_submitted_after_it() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    rig.finish(1);
    let begun = Instant::now();
    // SAFETY: our queue; no lists.
    let hr =
        unsafe { mangrove_d3d12::MangroveExecuteHeld(rig.queue.as_raw(), std::ptr::null(), 0) };
    if hr != S_OK {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    assert!(
        begun.elapsed() < Duration::from_millis(500),
        "returned at once ({:?})",
        begun.elapsed()
    );
    assert_eq!(hold_state(), 1);
    let after = rig.copy(8, 8, 1);
    rig.execute(&[&after]);
    rig.signal(2);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        rig.reached(),
        1,
        "the signal after the hold waits for the release"
    );
    assert_eq!(
        rig.word(8),
        0,
        "the work after the hold waits for the release"
    );
    assert_eq!(rig.release(), S_OK);
    assert!(
        rig.wait(2, Duration::from_secs(5)),
        "released: the signal reached"
    );
    assert_eq!(rig.word(8), 9, "and the work ran");
    assert_eq!(hold_state(), 0);
}

/// Work submitted on another queue (a copy queue) during a hold waits
/// behind the held work, its signal too, and runs after it: its copy over
/// the word the held copy wrote is the one that stays.
#[test]
fn work_on_another_queue_during_a_hold_stays_behind_it() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let Some((other, other_fence)) =
        Rig::queue_and_fence(&rig.device, D3D12_COMMAND_LIST_TYPE_COPY)
    else {
        return skipped("no copy queue");
    };
    rig.finish(1);
    // Held: word 10 takes 11.
    let held = rig.copy(10, 10, 1);
    if rig.held(&[&held]) != S_OK {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    rig.signal(2);
    // On the other queue: word 10 takes 12 (over the held copy's), word 11
    // takes 13.
    let behind = rig.list(D3D12_COMMAND_LIST_TYPE_COPY, |l| {
        // SAFETY: an open list; both buffers hold `WORDS` words.
        unsafe {
            l.CopyBufferRegion(&rig.dst, 10 * 4, &rig.src, 11 * 4, 4);
            l.CopyBufferRegion(&rig.dst, 11 * 4, &rig.src, 12 * 4, 4);
        }
    });
    let lists = [Some(behind.cast::<ID3D12CommandList>().expect("a list"))];
    // SAFETY: our queue, list and fence.
    unsafe {
        other.ExecuteCommandLists(&lists);
        other.Signal(&other_fence, 1).expect("signalled");
    }
    // SAFETY: our fence.
    let other_reached = || unsafe { other_fence.GetCompletedValue() };
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        other_reached(),
        0,
        "the other queue's signal waits behind the hold"
    );
    assert_eq!(rig.reached(), 1);
    assert_eq!(rig.words(10, 2), [0, 0], "nothing ran");
    assert_eq!(rig.release(), S_OK);
    assert!(
        until(Duration::from_secs(5), || other_reached() >= 1),
        "the other queue's signal reached"
    );
    assert!(rig.wait(2, Duration::from_secs(5)));
    assert_eq!(
        rig.words(10, 2),
        [12, 13],
        "the other queue's copies ran after the held one (word 10 is theirs)"
    );
}

/// Whether holds work here: one begun with no lists, released at once.
fn holds_work(rig: &Rig) -> bool {
    // SAFETY: our queue; no lists.
    let hr =
        unsafe { mangrove_d3d12::MangroveExecuteHeld(rig.queue.as_raw(), std::ptr::null(), 0) };
    hr == S_OK && rig.release() == S_OK
}

/// A word the CPU clear writes over the copy's bytes.
const CLEARED: u32 = 0xA1B2_C3D4;

/// What the drain test reads back: the source's words 16..20 copied into a
/// buffer, then bytes 2..14 of it cleared to [`CLEARED`] on the CPU.
fn copied_then_cleared() -> [u32; 4] {
    let mut bytes = [0u8; 16];
    for (i, w) in [17u32, 18, 19, 20].iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    for k in 0..3 {
        bytes[2 + 4 * k..6 + 4 * k].copy_from_slice(&CLEARED.to_le_bytes());
    }
    std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("4 bytes"))
    })
}

/// A list that needs a drain: `COPIES` copies (encoding them takes a
/// while), the source's words 16..20 copied into `target`, a UAV clear of
/// bytes 2..14 of it (a view from byte 2: not where a blit fills, so done
/// on the CPU once the GPU did all that came before), and `target` copied
/// to destination words 44..48. Word 40 takes 41 from the first copies.
fn draining_list(
    rig: &Rig,
    target: &ID3D12Resource,
    view: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> ID3D12GraphicsCommandList {
    const COPIES: usize = 4000;
    rig.list(D3D12_COMMAND_LIST_TYPE_DIRECT, |l| {
        // SAFETY: an open list; live buffers of at least the bytes copied;
        // `view` a UAV of `target`.
        unsafe {
            for _ in 0..COPIES {
                l.CopyBufferRegion(&rig.dst, 40 * 4, &rig.src, 40 * 4, 4);
            }
            l.CopyBufferRegion(target, 0, &rig.src, 16 * 4, 16);
            l.ResourceBarrier(&[transition(
                target,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            l.ClearUnorderedAccessViewUint(
                D3D12_GPU_DESCRIPTOR_HANDLE::default(),
                view,
                target,
                &[CLEARED; 4],
                &[],
            );
            l.ResourceBarrier(&[transition(
                target,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            l.CopyBufferRegion(&rig.dst, 44 * 4, target, 0, 16);
        }
    })
}

/// A held submission whose list needs a drain (a buffer UAV clear done on
/// the CPU) waits for the release in its `ExecuteCommandLists`, the encoder
/// lock kept (`MangroveHoldState` 2); nothing of it runs before the release,
/// the clear comes after the held copy before it ran on the GPU, and the
/// release is the caller's, not the watchdog's. With `begin_empty`, the
/// hold begins with no lists and the list is executed normally after it,
/// on another thread (Mangrove's held launches).
fn a_drain_waits_for_the_release(begin_empty: bool) {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let target = buffer(
        &rig.device,
        D3D12_HEAP_TYPE_DEFAULT,
        16,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    // SAFETY: plain D3D12 calls on live objects.
    let (_heap, view) = unsafe {
        let heap: ID3D12DescriptorHeap = rig
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("a heap");
        let view = heap.GetCPUDescriptorHandleForHeapStart();
        // Six elements of two bytes from element 1: bytes 2..14.
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 1,
                    NumElements: 6,
                    StructureByteStride: 2,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            },
        };
        rig.device
            .CreateUnorderedAccessView(&target, None, Some(&desc), view);
        (heap, view)
    };
    let draining = draining_list(&rig, &target, view);
    rig.finish(1);
    if !holds_work(&rig) {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    if begin_empty {
        // SAFETY: our queue; no lists.
        let hr =
            unsafe { mangrove_d3d12::MangroveExecuteHeld(rig.queue.as_raw(), std::ptr::null(), 0) };
        assert_eq!(hr, S_OK, "the hold begun");
    }
    let shared = Free((&rig, &draining));
    let begun = Instant::now();
    std::thread::scope(|scope| {
        let launch = scope.spawn(move || {
            let s = shared;
            let (rig, draining) = s.0;
            let hr = if begin_empty {
                rig.execute(&[draining]);
                S_OK
            } else {
                rig.held(&[draining])
            };
            (hr, Instant::now())
        });
        let reached_drain = until(Duration::from_secs(1), || hold_state() == 2);
        let state = hold_state();
        let held_words = (rig.word(40), rig.words(44, 4));
        let reached = rig.reached();
        let releasing = Instant::now();
        let released = rig.release();
        let held_for = begun.elapsed();
        let (hr, returned) = launch.join().expect("the launch thread");
        eprintln!("drain test (begin_empty {begin_empty}): the hold released after {held_for:?}");
        assert!(
            reached_drain,
            "the held encoding came to wait for the release"
        );
        assert_eq!(state, 2, "an encoding waits for the release");
        assert_eq!(
            held_words,
            (0, vec![0; 4]),
            "nothing held ran before the release"
        );
        assert_eq!(reached, 1);
        assert_eq!(released, S_OK, "released by the caller, not the watchdog");
        assert!(
            held_for < Duration::from_millis(1500),
            "well before the watchdog: {held_for:?}"
        );
        assert_eq!(hr, S_OK);
        assert!(
            returned >= releasing,
            "the launch returned after the release"
        );
    });
    rig.finish(2);
    assert_eq!(rig.word(40), 41, "the held copies ran");
    assert_eq!(
        rig.words(44, 4),
        copied_then_cleared(),
        "the CPU clear came after the held copy into the buffer ran"
    );
    assert_eq!(hold_state(), 0);
}

#[test]
fn a_held_list_that_needs_a_drain_waits_for_the_release() {
    a_drain_waits_for_the_release(false);
}

#[test]
fn a_list_after_a_hold_begun_empty_that_needs_a_drain_waits_for_the_release() {
    a_drain_waits_for_the_release(true);
}
