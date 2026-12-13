//! `MangroveQueueWaitCpu`: a queue's work submitted after the call waits on
//! the GPU until a fence only the CPU signals reaches the value, so it can
//! be encoded and committed before that signal (mangrove-gpu's flights
//! behind a landing, `MANGROVE_FLIGHTS_OVERLAP=1`). Work submitted before
//! the call is not held; a value the fence reached already holds nothing.
//! Small buffers and copies only. Skipped where winemetal is not installed
//! (`MANGROVE_TEST_NO_SKIP=1` fails instead). Run with the Metal route's
//! Wine: `tools/macos/test-wine.sh -p mangrove-d3d12 --test cpu_wait`.

#![cfg(windows)]

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{S_FALSE, S_OK};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// One test at a time: each holds its queue on the GPU for a while.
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

const WORDS: u64 = 16;

/// A queue, its fence, a fence only the CPU signals, a source of words
/// (word `i` is `i + 1`) and a destination read on the CPU (zeros).
struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    cpu: ID3D12Fence,
    src: ID3D12Resource,
    dst: ID3D12Resource,
}

impl Rig {
    fn new(kind: D3D12_COMMAND_LIST_TYPE) -> Option<Rig> {
        let device = device()?;
        // SAFETY: plain D3D12 calls.
        let (queue, fence, cpu) = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: kind,
                    ..Default::default()
                })
                .ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let cpu: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            (queue, fence, cpu)
        };
        let src = buffer(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let dst = buffer(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let rig = Rig {
            device,
            queue,
            fence,
            cpu,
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

    /// Runs a list copying source word `from` to destination word `to`.
    fn copy(&self, from: u64, to: u64) {
        let kind = if self.compute() {
            D3D12_COMMAND_LIST_TYPE_COMPUTE
        } else {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        };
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
            list.CopyBufferRegion(&self.dst, to * 4, &self.src, from * 4, 4);
            list.Close().expect("closed");
            std::mem::forget(allocator);
            self.queue.ExecuteCommandLists(&[list.cast().ok()]);
        }
    }

    fn compute(&self) -> bool {
        // SAFETY: a plain query.
        unsafe { self.queue.GetDesc() }.Type == D3D12_COMMAND_LIST_TYPE_COMPUTE
    }

    fn wait_cpu(&self, value: u64) -> windows::core::HRESULT {
        // SAFETY: our queue and fence.
        unsafe {
            mangrove_d3d12::MangroveQueueWaitCpu(self.queue.as_raw(), self.cpu.as_raw(), value)
        }
    }

    fn signal(&self, value: u64) {
        // SAFETY: our queue and fence.
        unsafe { self.queue.Signal(&self.fence, value) }.expect("signalled");
    }

    fn reached(&self) -> u64 {
        // SAFETY: our fence.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// The CPU signals the CPU fence.
    fn cpu_signal(&self, value: u64) {
        // SAFETY: our fence.
        unsafe { self.cpu.Signal(value) }.expect("CPU signal");
    }

    /// Waits up to `limit` for the queue's fence to reach `value`.
    fn wait(&self, value: u64, limit: Duration) -> bool {
        let start = Instant::now();
        while self.reached() < value {
            if start.elapsed() > limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }
}

/// A buffer of `WORDS` words in a heap of `kind`.
fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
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
                    Width: WORDS * 4,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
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

/// Work before the wait runs; work after it runs only once the CPU signals
/// the fence, with the queue's signal behind it; a later wait for a value
/// the fence reached holds nothing.
fn work_after_the_wait_runs_once_the_cpu_signals(kind: D3D12_COMMAND_LIST_TYPE) {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new(kind) else {
        return skipped("no Metal device");
    };
    // Before the wait: word 0 takes 1, done with the signal behind it.
    rig.copy(0, 0);
    rig.signal(1);
    let hr = rig.wait_cpu(1);
    if hr == S_FALSE {
        return skipped("queue waits for a CPU-signalled fence do not work here");
    }
    assert_eq!(hr, S_OK, "the wait is taken on the GPU");
    // After it: word 1 takes 2, behind the wait.
    rig.copy(1, 1);
    rig.signal(2);
    assert!(
        rig.wait(1, Duration::from_secs(5)),
        "work before the wait ran"
    );
    assert_eq!(rig.word(0), 1);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(rig.reached(), 1, "work after the wait waits for the CPU");
    assert_eq!(rig.word(1), 0, "the copy after the wait has not run");
    rig.cpu_signal(1);
    assert!(
        rig.wait(2, Duration::from_secs(5)),
        "work after the wait runs once the CPU signalled"
    );
    assert_eq!(rig.word(1), 2);
    // Reached already: nothing held.
    assert_eq!(rig.wait_cpu(1), S_OK);
    rig.copy(2, 2);
    rig.signal(3);
    assert!(
        rig.wait(3, Duration::from_secs(5)),
        "a wait for a value reached holds nothing"
    );
    assert_eq!(rig.word(2), 3);
    // A second wait, for a higher value, holds again.
    assert_eq!(rig.wait_cpu(5), S_OK);
    rig.copy(3, 3);
    rig.signal(4);
    std::thread::sleep(Duration::from_millis(50));
    rig.cpu_signal(4);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(rig.reached(), 3, "4 is not 5: still held");
    assert_eq!(rig.word(3), 0);
    rig.cpu_signal(5);
    assert!(rig.wait(4, Duration::from_secs(5)), "released at 5");
    assert_eq!(rig.word(3), 4);
}

#[test]
fn direct_queue_work_after_the_wait_runs_once_the_cpu_signals() {
    work_after_the_wait_runs_once_the_cpu_signals(D3D12_COMMAND_LIST_TYPE_DIRECT);
}

/// A compute queue: its own lane with `MANGROVE_ASYNC_QUEUE=1`, the first
/// otherwise.
#[test]
fn compute_queue_work_after_the_wait_runs_once_the_cpu_signals() {
    work_after_the_wait_runs_once_the_cpu_signals(D3D12_COMMAND_LIST_TYPE_COMPUTE);
}
