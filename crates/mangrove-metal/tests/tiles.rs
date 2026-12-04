//! mangrovemsc's tiles call from Windows code under Wine, as mangrove-d3d12
//! makes it (`MANGROVE_D3D12_TILES`, #1013): every operation of
//! [`Msc::tiles`] once, through `mangrovemsc.dll` and `mangrovemsc.so`. A
//! placement heap and a sparse buffer are made, pages are mapped (ordered
//! by the call, then by our own command buffers' signal and wait), a
//! kernel doubles words through the sparse buffer and the CPU finds them
//! doubled at the heap's own address. The native tests of the unix side
//! (`crates/mangrovemsc-unix`, `tiles_tests`) cover ordering and coherence
//! in depth.
//!
//! Needs `winemetal.dll` and a `mangrovemsc.dll` with `mangrove_msc_tiles`
//! (`tools/macos/build-mangrovemsc.sh`); skipped without them, unless
//! `MANGROVE_TEST_NO_SKIP=1`. Run with
//! `tools/macos/test-wine.sh -p mangrove-metal --test tiles`.

#![cfg(all(windows, mangrove_test_metallib))]

use mangrove_metal::{CommandBufferStatus, Msc, TileOp, TileUnmap, Winemetal};

static KERNEL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/double.metallib"));

const PAGE: u64 = 65_536;
const WORDS: usize = (PAGE / 4) as usize;

#[test]
fn our_d3d12_reaches_every_tiles_operation() {
    let no_skip = std::env::var("MANGROVE_TEST_NO_SKIP").is_ok_and(|v| v == "1");
    let (Some(wm), Some(msc)) = (Winemetal::get(), Msc::get()) else {
        assert!(!no_skip, "winemetal or mangrovemsc is not installed");
        eprintln!("winemetal or mangrovemsc is not installed: skipped");
        return;
    };
    if !msc.has_tiles() {
        assert!(!no_skip, "this mangrovemsc has no tiles call");
        eprintln!("this mangrovemsc has no tiles call: skipped");
        return;
    }
    let device = wm.default_device().expect("a Metal device");
    // SAFETY: winemetal and mangrovemsc calls on our own live objects; the
    // heap's memory is read and written only while no GPU work runs on it.
    unsafe {
        let queue = (wm.MTLDevice_newCommandQueue)(device, 16);
        assert_ne!(queue, 0);
        let pso = wm
            .compute_pipeline(device, KERNEL, c"double_plus_one")
            .expect("the test kernel");

        // HEAP_CREATE, BUFFER_CREATE.
        let heap = msc
            .tiles_heap_create(device, 4 * PAGE, PAGE)
            .expect("a placement heap");
        assert!(heap.heap != 0 && heap.buffer != 0 && heap.gpu != 0);
        assert_eq!(heap.size, 4 * PAGE);
        let cpu = msc.tiles_heap_cpu(&heap).cast::<u32>();
        assert!(!cpu.is_null());
        let sparse = msc
            .tiles_buffer_create(device, 4 * PAGE, PAGE)
            .expect("a sparse buffer");
        assert!(sparse.buffer != 0);
        assert_eq!(msc.tiles_buffer_gpu(&sparse), sparse.gpu);
        assert_ne!(sparse.gpu, 0);
        let mut set = 0;
        msc.residency(device, queue, &mut set, &[heap.heap, sparse.buffer], &[])
            .expect("resident");
        let word = |page: usize, w: usize| cpu.add(page * WORDS + w);
        for page in 0..4 {
            for w in 0..WORDS {
                word(page, w).write_volatile((page * WORDS + w) as u32);
            }
        }

        // MAP, ordered by the call; WAIT.
        let ops = [
            TileOp {
                buffer_page: 0,
                heap: heap.heap,
                heap_page: 2,
                count: 1,
            },
            TileOp {
                buffer_page: 1,
                heap: heap.heap,
                heap_page: 0,
                count: 1,
            },
        ];
        let v = msc
            .tiles_map(queue, sparse.buffer, &ops, &[])
            .expect("a mapping");
        assert!(msc.tiles_wait(queue, v, 5000), "the mapping is done");
        let groups = (2 * WORDS / 64) as u64;
        assert_eq!(
            wm.dispatch_and_wait(queue, pso, sparse.buffer, 64, groups),
            CommandBufferStatus::Completed
        );
        for (page, doubled) in [(0, true), (1, false), (2, true), (3, false)] {
            for w in [0, 99, WORDS - 1] {
                let was = (page * WORDS + w) as u32;
                let want = if doubled { was * 2 + 1 } else { was };
                assert_eq!(
                    word(page, w).read_volatile(),
                    want,
                    "heap page {page} word {w}"
                );
            }
        }

        // EVENT, CMDBUF_SIGNAL, MAP_ORDERED (with an unmap), CMDBUF_WAIT.
        let (event, at) = msc.tiles_event(queue).expect("the queue's event");
        assert_ne!(event, 0);
        assert!(at >= v);
        let (after, signal) = (at + 1, at + 2);
        let pool = (wm.NSAutoreleasePool_alloc_init)();
        let before = (wm.MTLCommandQueue_commandBuffer)(queue);
        msc.tiles_cmdbuf_signal(before, after).expect("a signal");
        (wm.MTLCommandBuffer_commit)(before);
        msc.tiles_map_ordered(
            queue,
            sparse.buffer,
            &[TileOp {
                buffer_page: 0,
                heap: heap.heap,
                heap_page: 1,
                count: 1,
            }],
            &[TileUnmap {
                buffer_page: 1,
                count: 1,
            }],
            after,
            signal,
        )
        .expect("an ordered mapping");
        let behind = (wm.MTLCommandQueue_commandBuffer)(queue);
        msc.tiles_cmdbuf_wait(behind, signal).expect("a wait");
        (wm.MTLCommandBuffer_commit)(behind);
        (wm.NSObject_release)(pool);
        assert_eq!(
            wm.dispatch_and_wait(queue, pso, sparse.buffer, 64, (WORDS / 64) as u64),
            CommandBufferStatus::Completed
        );
        assert!(msc.tiles_wait(queue, signal, 5000));
        assert_eq!(msc.tiles_event(queue).expect("the event").1, signal);
        let was = (WORDS + 5) as u32;
        assert_eq!(
            word(1, 5).read_volatile(),
            was * 2 + 1,
            "buffer page 0 is heap page 1 now"
        );
        let was = (2 * WORDS + 5) as u32;
        assert_eq!(
            word(2, 5).read_volatile(),
            was * 2 + 1,
            "heap page 2 untouched since"
        );
        assert!(
            !msc.tiles_wait(queue, signal + 100, 10),
            "a value nobody signals"
        );

        // BUFFER_RELEASE, HEAP_RELEASE, QUEUE_RELEASE.
        msc.residency(device, queue, &mut set, &[], &[heap.heap, sparse.buffer])
            .expect("not resident");
        msc.tiles_buffer_release(&sparse);
        msc.tiles_heap_release(&heap);
        msc.tiles_queue_release(queue);
        (wm.NSObject_release)(pso);
        (wm.NSObject_release)(queue);
        (wm.NSObject_release)(device);
    }
}
