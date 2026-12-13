//! Tile mappings in submission order (`MANGROVE_D3D12_TILES=1`,
//! `src/tiles/reserved.rs`): a remap of a reserved buffer's tile waits on
//! the GPU for all work submitted before it, however long that work runs,
//! and the work submitted after it runs on the new tile. The race is
//! injected: the work before the remap writes its tile only after long
//! copies, while Metal would map the new tile at once, so a remap that
//! overtook it would send that write to the new tile (and one late for the
//! work after it would send that work's write to the old one). This file's
//! process turns the tiles on; run it again with
//! `MANGROVE_D3D12_ENCODER_ORDER=d3d12` for encoders that overlap.
//!
//! With the Metal route's Wine and a mangrovemsc with tiles:
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --test tiles_order`.
//! Skipped where winemetal or mangrovemsc's tiles are missing, unless
//! `MANGROVE_TEST_NO_SKIP=1`.

#![cfg(windows)]

#[path = "common/buffers.rs"]
mod common;

use std::time::{Duration, Instant};

use common::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

const TILE: u64 = 64 << 10;

fn skip(why: &str) {
    assert!(
        std::env::var("MANGROVE_TEST_NO_SKIP").is_err(),
        "not skipped: {why}"
    );
    eprintln!("{why}: skipped");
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
    let mut desc = buffer_desc(len);
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe {
        k.device
            .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
            .ok()?;
    }
    r
}

/// Maps tile `at` of `r` onto tile `index` of `heap`.
fn map(k: &Kit, r: &ID3D12Resource, at: u32, heap: &ID3D12Heap, index: u32) {
    let start = D3D12_TILED_RESOURCE_COORDINATE {
        X: at,
        ..Default::default()
    };
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: 1,
        ..Default::default()
    };
    // SAFETY: arrays of one on this stack; live resources.
    unsafe {
        k.queue.UpdateTileMappings(
            r,
            1,
            Some(&start),
            Some(&size),
            heap,
            1,
            None,
            Some(&index),
            Some(&1),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
}

/// Executes one list per `record` on `k`'s queue, in one call.
fn execute(k: &Kit, records: &[&dyn Fn(&ID3D12GraphicsCommandList)]) {
    let lists: Vec<Option<ID3D12CommandList>> = records
        .iter()
        .map(|record| {
            // SAFETY: plain D3D12 calls on objects that outlive them.
            unsafe {
                let allocator: ID3D12CommandAllocator = k
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                let list: ID3D12GraphicsCommandList = k
                    .device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .unwrap();
                record(&list);
                list.Close().unwrap();
                Some(list.cast().unwrap())
            }
        })
        .collect();
    // SAFETY: closed lists of ours.
    unsafe { k.queue.ExecuteCommandLists(&lists) };
}

/// Waits for everything submitted to `k`'s queue so far.
fn finish(k: &Kit) {
    let value = k.value.get() + 1;
    k.value.set(value);
    // SAFETY: plain D3D12 calls.
    unsafe {
        k.queue.Signal(&k.fence, value).unwrap();
        let began = Instant::now();
        while k.fence.GetCompletedValue() < value {
            assert!(
                began.elapsed() < Duration::from_secs(30),
                "the work is done"
            );
            std::thread::yield_now();
        }
    }
}

/// A UAV barrier on every resource: what comes after waits for all before.
fn barrier(l: &ID3D12GraphicsCommandList) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: one barrier on this stack.
    unsafe { l.ResourceBarrier(&[b]) };
}

#[test]
fn a_remap_comes_after_the_work_before_it_and_before_the_work_after_it() {
    // SAFETY: set before anything of d3d12 reads them, in this test's own
    // process (its only test).
    unsafe {
        std::env::set_var("MANGROVE_D3D12_TILES", "1");
    }
    let Some(k) = Kit::new() else { return };
    let Some((heap, _placed, cpu)) = heap(&k, 2) else {
        return skip("no CPU-visible tile heap (CreateHeap with MANGROVE_D3D12_TILES=1)");
    };
    let Some(r) = reserved(&k, TILE) else {
        return skip("no reserved buffer (mangrovemsc without tiles?)");
    };
    // Slow work: copies of 128 MiB, one after another.
    const BIG: u64 = 128 << 20;
    let (big_a, big_b) = (
        k.buffer(D3D12_HEAP_TYPE_DEFAULT, BIG),
        k.buffer(D3D12_HEAP_TYPE_DEFAULT, BIG),
    );
    let (first, second) = (
        k.buffer(D3D12_HEAP_TYPE_UPLOAD, TILE),
        k.buffer(D3D12_HEAP_TYPE_UPLOAD, TILE),
    );
    // SAFETY: the heap's CPU address, two tiles; the GPU has done nothing
    // with it yet.
    let tiles = unsafe { std::slice::from_raw_parts_mut(cpu, 2 * TILE as usize) };
    let mut stale = 0;
    let rounds = 8;
    for round in 0..rounds {
        let (old, new) = if round % 2 == 0 { (0u32, 1u32) } else { (1, 0) };
        let (a, b) = (0x10 + round as u8, 0x80 + round as u8);
        k.mapped(&first, TILE).fill(a);
        k.mapped(&second, TILE).fill(b);
        tiles.fill(0);
        map(&k, &r, 0, &heap, old);
        finish(&k);
        // Before the remap: long copies, in lists on several threads, then
        // the write of `a` through the reserved buffer.
        let long = |l: &ID3D12GraphicsCommandList| {
            for _ in 0..4 {
                // SAFETY: an open list; buffers that outlive its run.
                unsafe { l.CopyBufferRegion(&big_b, 0, &big_a, 0, BIG) };
                barrier(l);
                // SAFETY: as above.
                unsafe { l.CopyBufferRegion(&big_a, 0, &big_b, 0, BIG) };
                barrier(l);
            }
        };
        let write_a = |l: &ID3D12GraphicsCommandList| {
            barrier(l);
            // SAFETY: as above.
            unsafe { l.CopyBufferRegion(&r, 0, &first, 0, TILE) };
        };
        execute(&k, &[&long, &long, &write_a]);
        map(&k, &r, 0, &heap, new);
        let write_b = |l: &ID3D12GraphicsCommandList| {
            // SAFETY: as above.
            unsafe { l.CopyBufferRegion(&r, 0, &second, 0, TILE) };
        };
        execute(&k, &[&write_b]);
        finish(&k);
        let (o, n) = (
            &tiles[old as usize * TILE as usize..][..TILE as usize],
            &tiles[new as usize * TILE as usize..][..TILE as usize],
        );
        let old_ok = o.iter().all(|&x| x == a);
        let new_ok = n.iter().all(|&x| x == b);
        if !(old_ok && new_ok) {
            stale += 1;
            eprintln!(
                "round {round}: old tile {:#x}.. (want {a:#x}), new tile {:#x}.. (want {b:#x})",
                o[0], n[0]
            );
        }
    }
    assert_eq!(
        stale, 0,
        "rounds of {rounds} where a remap overtook or trailed"
    );
}
