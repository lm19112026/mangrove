//! Tile mappings in the shapes direct memory submits them
//! (`mangrove_gpu::direct::apply`), timed: no mapping may hold our queue up.
//! Two GTA runs died in the loading phase on a mapping whose
//! command buffer took 5.4 and 5.7 s of GPU time (the ones behind it
//! seconds each, then `kIOGPUCommandBufferCallbackErrorTimeout`), after
//! some seconds with nothing committed; two other runs passed the
//! same phase with larger batches. What the logs show of those moments is
//! replayed here on a small scale:
//!
//! - batches of many small runs over two reserved buffers and three heaps,
//!   nearly half of them onto one tile of zeros
//!   (`D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE`, a range a run), runs over
//!   pages that showed nothing or zeros as `NO_HAZARD`, a call per buffer,
//!   heap, hazard and zeros (one run's last logged batch: 868 runs, 2410
//!   tiles, 2277 to zeros, 21 calls);
//! - between them, copies and a dispatch that read the same buffers, not
//!   waited for (pipelined), and waited for;
//! - the reading work held back: the mappings asked for first and the
//!   lists executed some time later, and mappings asked for right behind
//!   long work in flight;
//! - a burst of mapping calls and one submission after seconds with
//!   nothing committed, and then nothing more while the CPU waits for the
//!   fence, as the title did.
//!
//! Every mapping's time at the head of our queue is taken from the library
//! (`mangrove_d3d12::tile_mapping_times`), which also tells any of 100 ms or more
//! (`src/tiles/reserved/trace.rs`); one of a second or more fails the test,
//! as does a read of a wrong tile. Only mapped pages are read (a GPU fault
//! restarts the GPU). Heaps of 4 MiB; the reserved buffers take no memory.
//!
//! With the Metal route's Wine and a mangrovemsc with tiles:
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --test tiles_stall -- --nocapture`.
//! `MANGROVE_TEST_STALL_IDLE_MS` (a list, `0,1000,4000` by default) sets the
//! idle times of the last case. Skipped where winemetal or mangrovemsc's
//! tiles are missing, unless `MANGROVE_TEST_NO_SKIP=1`.

#![cfg(windows)]

#[path = "common/buffers.rs"]
mod common;

use std::time::{Duration, Instant};

use common::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

const TILE: u64 = 64 << 10;
/// Tiles of each heap.
const HEAP_TILES: u32 = 64;
/// Tiles of each reserved buffer: 2 GiB, a piece of direct memory.
const PAGES: u32 = 32_768;
/// A mapping at the head of the queue this long fails the test.
const STALL: f64 = 1000.0;

fn skip(why: &str) {
    assert!(
        std::env::var("MANGROVE_TEST_NO_SKIP").is_err(),
        "not skipped: {why}"
    );
    eprintln!("{why}: skipped");
}

/// The word at word `w` of tile `tile` of heap `heap`.
fn word(heap: usize, tile: u32, w: usize) -> u32 {
    0x5100_0000 | ((heap as u32) << 20) | (tile << 12) | (w as u32 & 0xfff)
}

/// A heap of `tiles` CPU-visible tiles and a buffer placed over all of it,
/// with its CPU address.
fn heap(k: &Kit, tiles: u64) -> Option<(ID3D12Heap, ID3D12Resource, *mut u8)> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: tiles * TILE,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        },
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        ..Default::default()
    };
    let mut heap: Option<ID3D12Heap> = None;
    let mut placed: Option<ID3D12Resource> = None;
    let mut cpu = std::ptr::null_mut();
    // SAFETY: plain D3D12 creation with output slots on this stack.
    unsafe {
        k.device.CreateHeap(&desc, &mut heap).ok()?;
        let heap = heap.clone()?;
        k.device
            .CreatePlacedResource(
                &heap,
                0,
                &buffer_desc(tiles * TILE),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut placed,
            )
            .ok()?;
        placed.as_ref()?.Map(0, None, Some(&mut cpu)).ok()?;
    }
    (!cpu.is_null()).then(|| (heap.unwrap(), placed.unwrap(), cpu.cast()))
}

fn reserved(k: &Kit, len: u64) -> Option<ID3D12Resource> {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe {
        k.device
            .CreateReservedResource(&buffer_desc(len), D3D12_RESOURCE_STATE_COMMON, None, &mut r)
            .ok()?;
    }
    r
}

/// `dst[i] = src[i] + 1` for 64 words, one group, no loop.
const ADD: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst.Store(id.x * 4, src.Load(id.x * 4) + 1); }
"#;

/// [`ADD`] over a root view and a root unordered view.
fn add_pipeline(device: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState) {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let root = |kind| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        root(D3D12_ROOT_PARAMETER_TYPE_SRV),
        root(D3D12_ROOT_PARAMETER_TYPE_UAV),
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
    // SAFETY: plain D3D12 calls; the source, descriptions and blobs outlive them.
    unsafe {
        let mut code: Option<ID3DBlob> = None;
        D3DCompile(
            ADD.as_ptr().cast(),
            ADD.len(),
            windows::core::s!("tiles_stall"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )
        .expect("compiled");
        let code = code.expect("compiled");
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &desc,
            &mut blob,
            std::ptr::null_mut(),
        )
        .ok()
        .expect("a root signature");
        let blob = blob.expect("a root signature");
        let root: ID3D12RootSignature = k_root(device, &blob);
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline");
        (root, pso)
    }
}

/// The root signature in `blob`.
///
/// # Safety
/// `blob` holds a serialized root signature.
unsafe fn k_root(
    device: &ID3D12Device,
    blob: &windows::Win32::Graphics::Direct3D::ID3DBlob,
) -> ID3D12RootSignature {
    // SAFETY: by the caller.
    unsafe {
        device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature")
    }
}

/// What a page of a reserved buffer shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shown {
    Nothing,
    Zeros,
    /// Tile `1` of heap `0`.
    Tile(usize, u32),
}

/// A run of a batch, as `mangrove_gpu::direct::Run`: `count` pages of
/// buffer `buffer` from `page` on, onto heap `to`'s tiles from `tile` on,
/// or all onto the tile of zeros (`to` `None`).
#[derive(Clone, Copy, Debug)]
struct Run {
    buffer: usize,
    page: u32,
    count: u32,
    to: Option<(usize, u32)>,
    /// The pages showed nothing or zeros before.
    fresh: bool,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }
}

/// The reserved buffers, the heaps (the last one the tile of zeros), and
/// what every page shows after the batches asked for so far.
struct World {
    k: Kit,
    buffers: Vec<ID3D12Resource>,
    heaps: Vec<ID3D12Heap>,
    _placed: Vec<ID3D12Resource>,
    zeros: ID3D12Heap,
    shown: Vec<Vec<Shown>>,
    rng: Rng,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// What the copies write (16 bytes a read) and the dispatch (256 bytes).
    out: ID3D12Resource,
    sums: ID3D12Resource,
}

/// Reads a submission makes at most.
const READS: usize = 64;

impl World {
    fn new() -> Option<World> {
        // SAFETY: set before anything of d3d12 reads it, in this file's own
        // process, by its only test.
        unsafe { std::env::set_var("MANGROVE_D3D12_TILES", "1") };
        let k = Kit::new()?;
        let mut heaps = Vec::new();
        let mut placed = Vec::new();
        for h in 0..3 {
            let Some((heap, p, cpu)) = heap(&k, u64::from(HEAP_TILES)) else {
                skip("no CPU-visible tile heap (CreateHeap with MANGROVE_D3D12_TILES=1)");
                return None;
            };
            for t in 0..HEAP_TILES {
                for w in 0..64 {
                    // SAFETY: inside the heap's memory, which no GPU work
                    // touches yet.
                    unsafe {
                        cpu.add((u64::from(t) * TILE) as usize + 4 * w)
                            .cast::<u32>()
                            .write_unaligned(word(h, t, w));
                    }
                }
            }
            heaps.push(heap);
            placed.push(p);
        }
        // A new heap reads zeros.
        let (zeros, z, _) = heap(&k, 1)?;
        placed.push(z);
        let mut buffers = Vec::new();
        for _ in 0..2 {
            let Some(r) = reserved(&k, u64::from(PAGES) * TILE) else {
                skip("no reserved buffer (mangrovemsc without tiles?)");
                return None;
            };
            buffers.push(r);
        }
        let (root, pso) = add_pipeline(&k.device);
        let out = k.buffer(D3D12_HEAP_TYPE_READBACK, (READS * 16) as u64);
        let mut sums: Option<ID3D12Resource> = None;
        let mut desc = buffer_desc(TILE);
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        // SAFETY: plain creation with an output slot on this stack.
        unsafe {
            k.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut sums,
                )
                .expect("a buffer shaders write");
        }
        Some(World {
            k,
            buffers,
            heaps,
            _placed: placed,
            zeros,
            shown: vec![vec![Shown::Nothing; PAGES as usize]; 2],
            rng: Rng(0x9e37_79b9_7f4a_7c15),
            root,
            pso,
            out,
            sums: sums.expect("a buffer shaders write"),
        })
    }

    /// A batch of about `runs` disjoint runs, `zeros` in 100 of them onto
    /// zeros, over the first `span` pages of each buffer (so later batches
    /// remap what earlier ones mapped), and what the pages show after it.
    fn batch(&mut self, runs: usize, zeros: u32, span: u32) -> Vec<Run> {
        let mut taken = vec![vec![false; span as usize]; 2];
        let mut out = Vec::new();
        for _ in 0..runs {
            let buffer = self.rng.below(2) as usize;
            let to = if self.rng.below(100) < zeros {
                None
            } else {
                Some(self.rng.below(3) as usize)
            };
            let count = match self.rng.below(100) {
                0..60 => 1 + self.rng.below(2),
                60..90 => 3 + self.rng.below(6),
                90..98 => 9 + self.rng.below(24),
                _ => 64 + self.rng.below(65),
            }
            .min(if to.is_some() { HEAP_TILES } else { 128 });
            let to = to.map(|h| (h, self.rng.below(HEAP_TILES - count + 1)));
            let page = self.rng.below(span - count);
            let pages = page as usize..(page + count) as usize;
            if taken[buffer][pages.clone()].iter().any(|&t| t) {
                continue;
            }
            taken[buffer][pages.clone()].fill(true);
            let fresh = self.shown[buffer][pages]
                .iter()
                .all(|s| matches!(s, Shown::Nothing | Shown::Zeros));
            for (i, p) in (page..page + count).enumerate() {
                self.shown[buffer][p as usize] = match to {
                    None => Shown::Zeros,
                    Some((h, t)) => Shown::Tile(h, t + i as u32),
                };
            }
            out.push(Run {
                buffer,
                page,
                count,
                to,
                fresh,
            });
        }
        out
    }

    /// Asks for `runs` as `mangrove_gpu::direct::apply` does: a call per
    /// buffer, heap, hazard and zeros, of 1024 tiles at most, a region and
    /// a range a run, zeros as `REUSE_SINGLE_TILE` onto the zeros heap's
    /// tile 0, fresh pages as `NO_HAZARD`. (Tiles, to zeros, calls.)
    fn apply(&self, runs: &[Run]) -> (u32, u32, u32) {
        const CHUNK: u32 = 1024;
        type Group = (usize, Option<usize>, bool, Vec<(u32, u32, u32)>);
        let mut groups: Vec<Group> = Vec::new();
        let (mut tiles, mut zeros, mut calls) = (0, 0, 0);
        for r in runs {
            let (heap, tile, fresh) = match r.to {
                Some((h, t)) => (Some(h), t, r.fresh),
                None => (None, 0, false),
            };
            if heap.is_some() {
                tiles += r.count;
            } else {
                zeros += r.count;
            }
            match groups
                .iter_mut()
                .find(|g| g.0 == r.buffer && g.1 == heap && g.2 == fresh)
            {
                Some(g) => g.3.push((r.page, tile, r.count)),
                None => groups.push((r.buffer, heap, fresh, vec![(r.page, tile, r.count)])),
            }
        }
        for (buffer, heap, fresh, regions) in &groups {
            let mut calls_of: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new()];
            let mut in_call = 0;
            for &r in regions {
                if in_call + r.2 > CHUNK && !calls_of.last().is_some_and(Vec::is_empty) {
                    calls_of.push(Vec::new());
                    in_call = 0;
                }
                in_call += r.2;
                calls_of.last_mut().unwrap().push(r);
            }
            for regions in &calls_of {
                calls += 1;
                let starts: Vec<D3D12_TILED_RESOURCE_COORDINATE> = regions
                    .iter()
                    .map(|&(x, _, _)| D3D12_TILED_RESOURCE_COORDINATE {
                        X: x,
                        ..Default::default()
                    })
                    .collect();
                let sizes: Vec<D3D12_TILE_REGION_SIZE> = regions
                    .iter()
                    .map(|&(_, _, n)| D3D12_TILE_REGION_SIZE {
                        NumTiles: n,
                        ..Default::default()
                    })
                    .collect();
                let flags: Vec<D3D12_TILE_RANGE_FLAGS> = regions
                    .iter()
                    .map(|_| {
                        if heap.is_none() {
                            D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE
                        } else {
                            D3D12_TILE_RANGE_FLAG_NONE
                        }
                    })
                    .collect();
                let offsets: Vec<u32> = regions.iter().map(|&(_, t, _)| t).collect();
                let counts: Vec<u32> = regions.iter().map(|&(_, _, n)| n).collect();
                let n = regions.len() as u32;
                // SAFETY: regions of a live reserved buffer onto a live
                // heap's tiles, arrays of `n`.
                unsafe {
                    self.k.queue.UpdateTileMappings(
                        &self.buffers[*buffer],
                        n,
                        Some(starts.as_ptr()),
                        Some(sizes.as_ptr()),
                        heap.map_or(&self.zeros, |h| &self.heaps[h]),
                        n,
                        Some(flags.as_ptr()),
                        Some(offsets.as_ptr()),
                        Some(counts.as_ptr()),
                        if *fresh {
                            D3D12_TILE_MAPPING_FLAG_NO_HAZARD
                        } else {
                            D3D12_TILE_MAPPING_FLAG_NONE
                        },
                    );
                }
            }
        }
        (tiles, zeros, calls)
    }

    /// Up to [`READS`] mapped pages (buffer, page), spread over what is
    /// mapped among the first `span` pages.
    fn mapped_pages(&mut self, span: u32) -> Vec<(usize, u32)> {
        let mut all = Vec::new();
        for b in 0..2 {
            for p in 0..span {
                if self.shown[b][p as usize] != Shown::Nothing {
                    all.push((b, p));
                }
            }
        }
        if all.len() <= READS {
            return all;
        }
        (0..READS)
            .map(|_| all[self.rng.below(all.len() as u32) as usize])
            .collect()
    }

    /// Executes a list recorded by `record`, waiting for nothing.
    fn execute(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        let k = &self.k;
        // SAFETY: plain D3D12 calls on objects that outlive the work.
        unsafe {
            let allocator: ID3D12CommandAllocator = k
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let l: ID3D12GraphicsCommandList = k
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            record(&l);
            l.Close().unwrap();
            k.queue.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        }
    }

    /// Executes a list that reads the first 16 bytes of each of `pages`
    /// with a copy, and 64 words of the first with a dispatch.
    fn execute_reads(&self, pages: &[(usize, u32)]) {
        // SAFETY: an open list and live buffers; only mapped pages are
        // read, inside their buffers.
        self.execute(|l| unsafe {
            for (i, &(b, p)) in pages.iter().enumerate() {
                l.CopyBufferRegion(
                    &self.out,
                    (i * 16) as u64,
                    &self.buffers[b],
                    u64::from(p) * TILE,
                    16,
                );
            }
            if let Some(&(b, p)) = pages.first() {
                l.SetPipelineState(&self.pso);
                l.SetComputeRootSignature(&self.root);
                l.SetComputeRootShaderResourceView(
                    0,
                    self.buffers[b].GetGPUVirtualAddress() + u64::from(p) * TILE,
                );
                l.SetComputeRootUnorderedAccessView(1, self.sums.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
            }
        });
    }

    /// Signals the fence behind everything submitted so far.
    fn signal(&self) -> u64 {
        let value = self.k.value.get() + 1;
        self.k.value.set(value);
        // SAFETY: a plain D3D12 call.
        unsafe { self.k.queue.Signal(&self.k.fence, value).unwrap() };
        value
    }

    /// Waits for `value` as a title does, with nothing more submitted.
    fn wait(&self, value: u64) {
        let began = Instant::now();
        // SAFETY: a plain D3D12 query.
        while unsafe { self.k.fence.GetCompletedValue() } < value {
            assert!(
                began.elapsed() < Duration::from_secs(60),
                "the work is done within a minute"
            );
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// What the last submission's copies read of `pages`, against what
    /// the pages show (it must be done). Wrong reads.
    fn check(&self, pages: &[(usize, u32)], what: &str) -> usize {
        let got = self.k.mapped(&self.out, (READS * 16) as u64);
        let mut wrong = 0;
        for (i, &(b, p)) in pages.iter().enumerate() {
            let seen: Vec<u32> = got[i * 16..i * 16 + 16]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let want: Vec<u32> = match self.shown[b][p as usize] {
                Shown::Tile(h, t) => (0..4).map(|w| word(h, t, w)).collect(),
                _ => vec![0; 4],
            };
            if seen != want {
                wrong += 1;
                if wrong <= 4 {
                    eprintln!(
                        "{what}: buffer {b} page {p} shows {:?}: read {seen:x?}, want {want:x?}",
                        self.shown[b][p as usize]
                    );
                }
            }
        }
        wrong
    }
}

/// The mappings done since the last call, as a line; the longest time one
/// was at the head of the queue, in ms.
fn mappings(what: &str, wall: Duration) -> f64 {
    let (n, mean, most, slow) = mangrove_d3d12::tile_mapping_times();
    eprintln!(
        "{what}: {n} mappings in {:.1} ms, at the head of the queue {mean:.2} ms each, at most {most:.2} ms, {slow} of 100 ms or more",
        wall.as_secs_f64() * 1e3
    );
    most
}

/// One test at a time: they share the device and the library's counts.
static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// What direct memory may rely on to leave an unmap off the GPU (after
/// lobomfz's xmem fork's lazy mappings, by concept): a page left on its
/// tile after the title unmapped it costs nothing, a later map of the same
/// tile there is no mapping at all, the tile's heap stays alive while a
/// page shows it though its owner let it go, and the tile shown at another
/// page too reads the same there.
#[test]
fn a_page_left_on_its_tile_needs_no_mapping_and_keeps_its_heap() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut w) = World::new() else { return };
    let (b, page) = (0usize, 100u32);
    let run = |to: (usize, u32), page: u32| Run {
        buffer: b,
        page,
        count: 4,
        to: Some(to),
        fresh: true,
    };
    w.apply(&[run((1, 8), page)]);
    for i in 0..4 {
        w.shown[b][(page + i) as usize] = Shown::Tile(1, 8 + i);
    }
    let pages: Vec<(usize, u32)> = (0..4).map(|i| (b, page + i)).collect();
    w.execute_reads(&pages);
    w.wait(w.signal());
    assert_eq!(w.check(&pages, "mapped"), 0);
    assert_eq!(mangrove_d3d12::tile_mapping_times().0, 1, "one mapping");
    // The title unmaps the pages (nothing asked of the GPU) and maps the
    // same tiles there again: no mapping is made.
    w.apply(&[run((1, 8), page)]);
    w.execute_reads(&pages);
    w.wait(w.signal());
    assert_eq!(w.check(&pages, "mapped again onto the same tiles"), 0);
    assert_eq!(
        mangrove_d3d12::tile_mapping_times().0,
        0,
        "a map of what is there is no mapping"
    );
    // The tiles shown at other pages too: both read them.
    w.apply(&[run((1, 8), page + 64)]);
    for i in 0..4 {
        w.shown[b][(page + 64 + i) as usize] = Shown::Tile(1, 8 + i);
    }
    let both: Vec<(usize, u32)> = (0..4)
        .flat_map(|i| [(b, page + i), (b, page + 64 + i)])
        .collect();
    w.execute_reads(&both);
    w.wait(w.signal());
    assert_eq!(w.check(&both, "the tiles at two offsets"), 0);
    // The heap let go by its owner while the pages still show it: they
    // keep it, and read it.
    let (heap, placed) = (w.heaps.remove(1), w._placed.remove(1));
    drop((heap, placed));
    // Heap 2 is `heaps[1]` now; nothing below names a heap by index.
    w.execute_reads(&both);
    w.wait(w.signal());
    assert_eq!(w.check(&both, "after the heap was let go"), 0);
}

#[test]
fn mappings_in_direct_memorys_shapes_never_hold_the_queue_up() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut w) = World::new() else { return };
    // Mappings of the test before.
    let _ = mangrove_d3d12::tile_mapping_times();
    let mut worst = 0f64;
    let mut wrong = 0;
    let span = 4096;

    // The first batch: long fresh runs (one run's: 15 runs, 179333 tiles).
    let started = Instant::now();
    let first: Vec<Run> = (0..16)
        .map(|i| Run {
            buffer: i % 2,
            page: span + (i as u32 / 2) * 64,
            count: 64,
            to: Some((i % 3, 0)),
            fresh: true,
        })
        .collect();
    for r in &first {
        for i in 0..r.count {
            w.shown[r.buffer][(r.page + i) as usize] = Shown::Tile(r.to.unwrap().0, i);
        }
    }
    let shape = w.apply(&first);
    let pages: Vec<(usize, u32)> = first.iter().map(|r| (r.buffer, r.page + 7)).collect();
    w.execute_reads(&pages);
    w.wait(w.signal());
    wrong += w.check(&pages, "the first batch");
    worst = worst.max(mappings(
        &format!("the first batch {shape:?} (tiles, to zeros, calls)"),
        started.elapsed(),
    ));

    // Batches between reads, each waited for.
    let started = Instant::now();
    for round in 0..24 {
        let runs = w.batch(220, 45, span);
        w.apply(&runs);
        let pages = w.mapped_pages(span);
        w.execute_reads(&pages);
        w.wait(w.signal());
        wrong += w.check(&pages, &format!("waited round {round}"));
    }
    worst = worst.max(mappings(
        "24 batches of about 220 runs, 45 in 100 onto zeros, each with reads, waited for",
        started.elapsed(),
    ));

    // The same pipelined: nothing waited for until the end.
    let started = Instant::now();
    let mut last = (Vec::new(), 0);
    for _ in 0..24 {
        let runs = w.batch(220, 45, span);
        w.apply(&runs);
        let pages = w.mapped_pages(span);
        w.execute_reads(&pages);
        last = (pages, w.signal());
    }
    w.wait(last.1);
    wrong += w.check(&last.0, "the last pipelined round");
    worst = worst.max(mappings(
        "24 such batches pipelined with their reads",
        started.elapsed(),
    ));

    // One run's last logged batch in full: 868 runs, nearly all onto zeros.
    let started = Instant::now();
    let runs = w.batch(900, 94, span);
    let shape = w.apply(&runs);
    let pages = w.mapped_pages(span);
    w.execute_reads(&pages);
    w.wait(w.signal());
    wrong += w.check(&pages, "the batch onto zeros");
    worst = worst.max(mappings(
        &format!(
            "a batch of {} runs {shape:?} (tiles, to zeros, calls)",
            runs.len()
        ),
        started.elapsed(),
    ));

    // Held: the mappings asked for, the lists that read executed later; and
    // mappings right behind long work in flight (copies of 64 MiB).
    const BIG: u64 = 64 << 20;
    let (big_a, big_b) = (
        w.k.buffer(D3D12_HEAP_TYPE_DEFAULT, BIG),
        w.k.buffer(D3D12_HEAP_TYPE_DEFAULT, BIG),
    );
    let started = Instant::now();
    for round in 0..6 {
        let runs = w.batch(220, 45, span);
        w.apply(&runs);
        std::thread::sleep(Duration::from_millis(40 * (round % 3)));
        let pages = w.mapped_pages(span);
        w.execute_reads(&pages);
        let reads = w.signal();
        // Long work, and a batch behind it at once.
        w.execute(|l| {
            for _ in 0..4 {
                // SAFETY: an open list; buffers that outlive its run.
                unsafe {
                    l.CopyBufferRegion(&big_b, 0, &big_a, 0, BIG);
                    l.CopyBufferRegion(&big_a, 0, &big_b, 0, BIG);
                }
            }
        });
        // The reads' results before the next batch's reads overwrite them.
        w.wait(reads);
        wrong += w.check(&pages, &format!("held round {round}"));
        let runs = w.batch(220, 45, span);
        w.apply(&runs);
        let pages = w.mapped_pages(span);
        w.execute_reads(&pages);
        w.wait(w.signal());
        wrong += w.check(&pages, &format!("round {round} behind long work"));
    }
    worst = worst.max(mappings("6 rounds: a batch whose reads are executed up to 80 ms later, then a batch behind 512 MiB of copies in flight", started.elapsed()));

    // After seconds with nothing committed: a burst and one submission,
    // then nothing more while the CPU waits (in one run 11 mapping command
    // buffers 3.7 s after the last work, 16 s until they were done).
    let idles: Vec<u64> = std::env::var("MANGROVE_TEST_STALL_IDLE_MS")
        .unwrap_or_else(|_| "0,1000,4000".to_string())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    for idle in idles {
        std::thread::sleep(Duration::from_millis(idle));
        let started = Instant::now();
        let runs = w.batch(120, 45, span);
        let shape = w.apply(&runs);
        let pages = w.mapped_pages(span);
        w.execute_reads(&pages);
        w.wait(w.signal());
        wrong += w.check(&pages, &format!("after {idle} ms idle"));
        worst = worst.max(mappings(&format!("after {idle} ms with nothing committed, a batch {shape:?} (tiles, to zeros, calls) and its reads"), started.elapsed()));
    }

    assert_eq!(wrong, 0, "reads of a wrong tile");
    assert!(
        worst < STALL,
        "a tile mapping was at the head of the queue for {worst:.0} ms (the lines above name it)"
    );
}
