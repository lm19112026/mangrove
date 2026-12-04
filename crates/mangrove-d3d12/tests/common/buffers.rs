//! What `tests/buffers.rs` and `tests/pool.rs` share.

#![allow(dead_code)]

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// Lengths that end inside a 16 KiB page, on one and across many.
pub const LENGTHS: [u64; 8] = [
    1,
    256,
    4096 + 12,
    16 << 10,
    (64 << 10) + 3,
    (1 << 20) - 4,
    (4 << 20) + 256,
    100,
];

pub const HEAPS: [D3D12_HEAP_TYPE; 4] = [
    D3D12_HEAP_TYPE_UPLOAD,
    D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_CUSTOM,
];

pub struct Kit {
    pub device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
    pub fence: ID3D12Fence,
    pub value: std::cell::Cell<u64>,
}

pub fn buffer_desc(len: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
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
        ..Default::default()
    }
}

impl Kit {
    pub fn new() -> Option<Kit> {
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
        if hr.is_err() || out.is_null() {
            eprintln!("no Metal device (winemetal not installed): skipped");
            return None;
        }
        // SAFETY: on success `out` is an ID3D12Device we own.
        let device = unsafe { ID3D12Device::from_raw(out) };
        // SAFETY: plain D3D12 calls.
        let (queue, fence) = unsafe {
            (
                device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .expect("a queue"),
                device
                    .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                    .expect("a fence"),
            )
        };
        Some(Kit {
            device,
            queue,
            fence,
            value: std::cell::Cell::new(0),
        })
    }

    /// A committed buffer of `len` bytes in `heap`.
    pub fn buffer(&self, heap: D3D12_HEAP_TYPE, len: u64) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES {
            Type: heap,
            CPUPageProperty: if heap == D3D12_HEAP_TYPE_CUSTOM {
                D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
            } else {
                D3D12_CPU_PAGE_PROPERTY_UNKNOWN
            },
            MemoryPoolPreference: if heap == D3D12_HEAP_TYPE_CUSTOM {
                D3D12_MEMORY_POOL_L0
            } else {
                D3D12_MEMORY_POOL_UNKNOWN
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain D3D12 calls with descriptions that outlive them.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(len),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .expect("a buffer");
        }
        r.expect("a buffer")
    }

    /// `r`'s bytes, through its CPU address: the buffer's memory, not
    /// `self`'s or `r`'s, which a test writes and reads as D3D12 lets it.
    #[allow(clippy::mut_from_ref)]
    pub fn mapped(&self, r: &ID3D12Resource, len: u64) -> &mut [u8] {
        let mut p = std::ptr::null_mut();
        // SAFETY: our buffers are shared memory, mappable whole; the slice
        // is used while `r` lives.
        unsafe {
            r.Map(0, None, Some(&mut p)).expect("mapped");
            std::slice::from_raw_parts_mut(p.cast::<u8>(), len as usize)
        }
    }

    /// Runs `record` in a list and waits for it.
    pub fn run(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: plain D3D12 calls on objects that outlive them.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .expect("a list");
            record(&list);
            list.Close().expect("closed");
            let value = self.value.get() + 1;
            self.value.set(value);
            self.queue
                .ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            self.queue.Signal(&self.fence, value).expect("signalled");
            let began = Instant::now();
            while self.fence.GetCompletedValue() < value {
                assert!(
                    began.elapsed() < Duration::from_secs(30),
                    "the work is done"
                );
                std::thread::yield_now();
            }
        }
    }

    /// For `rounds` rounds, every length in every heap: a new buffer reads
    /// zero, then is written over with a pattern and released.
    pub fn zeroed_after_reuse(&self, rounds: u32) {
        for round in 0..rounds {
            for heap in HEAPS {
                for len in LENGTHS {
                    let b = self.buffer(heap, len);
                    let bytes = self.mapped(&b, len);
                    let stray = bytes.iter().position(|&x| x != 0);
                    assert_eq!(
                        stray, None,
                        "round {round}, heap {}, {len} bytes: a new buffer is not zero",
                        heap.0
                    );
                    bytes.fill(0xab ^ round as u8);
                    drop(b);
                }
            }
            // Let work done since release, so buffers are taken again
            // where the pool keeps them.
            self.run(|_| {});
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// For `rounds` rounds: a buffer the GPU fills with a pattern, released;
    /// the next of its length, copied by the GPU into a readback buffer,
    /// reads zero.
    pub fn gpu_sees_zero(&self, rounds: u32) {
        const LEN: u64 = (256 << 10) + 64;
        let pattern = self.buffer(D3D12_HEAP_TYPE_UPLOAD, LEN);
        self.mapped(&pattern, LEN).fill(0xcd);
        let back = self.buffer(D3D12_HEAP_TYPE_READBACK, LEN);
        for round in 0..rounds {
            let a = self.buffer(D3D12_HEAP_TYPE_DEFAULT, LEN);
            // SAFETY: an open list; buffers that outlive its run.
            self.run(|l| unsafe { l.CopyBufferRegion(&a, 0, &pattern, 0, LEN) });
            drop(a);
            self.run(|_| {});
            std::thread::sleep(Duration::from_millis(20));
            let b = self.buffer(D3D12_HEAP_TYPE_DEFAULT, LEN);
            // SAFETY: as above.
            self.run(|l| unsafe { l.CopyBufferRegion(&back, 0, &b, 0, LEN) });
            let bytes = self.mapped(&back, LEN);
            let stray = bytes.iter().position(|&x| x != 0);
            assert_eq!(
                stray, None,
                "round {round}: the GPU reads what the last buffer held"
            );
            bytes.fill(0x11);
        }
    }

    /// Per frame, 64 buffers of 64 KiB to 4 MiB made and released: upload
    /// buffers written whole by the CPU (as staging is), then GPU-only ones
    /// the CPU does not touch. Prints the CPU time a frame of each.
    pub fn churn(&self) {
        for (heap, write, what) in [
            (
                D3D12_HEAP_TYPE_UPLOAD,
                true,
                "upload buffers made, written whole and released",
            ),
            (
                D3D12_HEAP_TYPE_DEFAULT,
                false,
                "GPU-only buffers made and released",
            ),
        ] {
            let before = mangrove_d3d12::buffer_counts();
            let (median, best, mb) = self.churn_of(heap, write);
            println!(
                "bench_buffer_churn: 64 {what} a frame ({mb:.0} MB): {median:.2} ms a frame (best {best:.2}); \
                 before {before}, after {}",
                mangrove_d3d12::buffer_counts()
            );
        }
    }

    fn churn_of(&self, heap: D3D12_HEAP_TYPE, write: bool) -> (f64, f64, f64) {
        const SIZES: [u64; 4] = [64 << 10, 256 << 10, 1 << 20, 4 << 20];
        let frames: u32 = std::env::var("BUFFER_BENCH_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60);
        let mut times = Vec::new();
        for frame in 0..frames + 5 {
            let began = Instant::now();
            for i in 0..64 {
                let len = SIZES[i % SIZES.len()];
                let b = self.buffer(heap, len);
                if write {
                    self.mapped(&b, len).fill(frame as u8);
                }
                drop(b);
            }
            let spent = began.elapsed();
            // A frame's GPU work, so released buffers are taken again.
            self.run(|_| {});
            std::thread::sleep(Duration::from_millis(8));
            if frame >= 5 {
                times.push(spent.as_secs_f64() * 1e3);
            }
        }
        times.sort_by(f64::total_cmp);
        let bytes: u64 = (0..64).map(|i| SIZES[i % SIZES.len()]).sum();
        (
            times[times.len() / 2],
            times[0],
            bytes as f64 / (1 << 20) as f64,
        )
    }
}
