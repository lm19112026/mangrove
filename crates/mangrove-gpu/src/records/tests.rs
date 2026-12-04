//! Records mode's core: places and moves, canonical slots given up and
//! reused against the submissions that may read them, the hooks in
//! `descriptor::record`, and what programs find on the GPU while the CPU
//! changes the places.

use super::*;
use std::sync::atomic::AtomicU64;

/// Fences a test moves itself: `[horizon, done]`.
fn fences(horizon: u64, done: u64) -> (Fences, Arc<[AtomicU64; 2]>) {
    let f = Arc::new([AtomicU64::new(horizon), AtomicU64::new(done)]);
    (Fences::Test(f.clone()), f)
}

/// Canonical slots in memory of ours (no GPU): `slots` of them, `places`.
fn canon_cpu(slots: u32, places: usize) -> (Canon, Arc<[AtomicU64; 2]>) {
    let (fences, f) = fences(1, 0);
    let table = Table::new(places, false, "test places").unwrap();
    (Canon::new(slots, Places::new(table), fences), f)
}

/// A view read through canonical slots: a texture view of no resource.
fn texture() -> View {
    View::Shader(0, None)
}

/// What a program finds for `key`: both places, read as rows, a match's
/// slot (as a canonical slot number); 0 for none.
fn found(c: &Canon, key: u64) -> u32 {
    for at in c.places.of(key) {
        let [first, second, slot, _] = c.places.row(at);
        if first == key as u32 && second == (key >> 32) as u32 && slot != 0 {
            return slot - RECORDS_CANON;
        }
    }
    0
}

/// Every place as the CPU's copy says: empty, or its key's words at its
/// key's slot, in a place the key hashes to.
fn check_places(c: &Canon) {
    let p = &c.places;
    for at in 0..p.held.len() {
        let slot = p.held[at].load(Acquire);
        let row = p.row(at);
        if slot == 0 {
            assert_eq!(row, [0; 4], "an empty place's row");
            continue;
        }
        let key = c.key_of_slot(slot);
        assert_ne!(key, 0, "place {at} names slot {slot}, which holds no key");
        assert_eq!(row, Places::words(key, slot, c.twinned(slot)), "place {at}");
        assert!(
            p.of(key).contains(&at),
            "key {key:#x} in place {at}, not one of its own"
        );
    }
}

#[test]
fn keys_sit_where_they_hash_and_stay_findable_while_they_move() {
    let (c, f) = canon_cpu(1024, 128);
    let view = texture();
    // 56 keys in 128 places: some wait and move.
    let keys: Vec<u64> = (0..56).map(|i| key_of(i % 28 + 1, 1 + i / 28)).collect();
    let mut published: HashMap<u64, u32> = HashMap::new();
    let mut seen: HashSet<u64> = HashSet::new();
    let (mut horizon, mut waited) = (1, 0);
    let check = |published: &HashMap<u64, u32>, seen: &mut HashSet<u64>| {
        check_places(&c);
        for (&key, &slot) in published {
            let at = found(&c, key);
            assert!(
                at == 0 || at == slot,
                "key {key:#x} found at slot {at}, not {slot}"
            );
            assert_eq!(c.places.find(&c, key), at, "the CPU finds what programs do");
            if at != 0 {
                seen.insert(key);
            }
            // Once found, found until it is given up: moves copy first.
            assert!(
                !seen.contains(&key) || at == slot,
                "key {key:#x} lost while it moved"
            );
        }
    };
    for (n, &key) in keys.iter().enumerate() {
        f[0].store(horizon, Release);
        let slot = c.slot_for(key, &view);
        assert_ne!(slot, 0);
        assert_eq!(c.slot_for(key, &view), slot, "a key keeps its slot");
        published.insert(key, slot);
        waited = waited.max(c.places.pending().0);
        check(&published, &mut seen);
        if n % 3 == 2 {
            // The submission prepared meanwhile finished.
            f[1].store(horizon, Release);
            horizon += 1;
            c.advance();
            check(&published, &mut seen);
        }
    }
    assert!(waited > 0, "some key waited for a place");
    for _ in 0..64 {
        f[0].store(horizon, Release);
        f[1].store(horizon, Release);
        horizon += 1;
        c.advance();
        check(&published, &mut seen);
        if c.places.pending() == (0, 0) {
            break;
        }
    }
    assert_eq!(
        c.places.pending(),
        (0, 0),
        "every key placed, every move done"
    );
    for (&key, &slot) in &published {
        assert_eq!(found(&c, key), slot);
    }
}

#[test]
fn a_moved_key_leaves_its_old_place_only_after_the_submissions_in_flight() {
    let (c, f) = canon_cpu(1024, 64);
    let view = texture();
    f[0].store(5, Release);
    f[1].store(4, Release);
    // Fill until a key waits: a move has started.
    let mut keys = Vec::new();
    for i in 1.. {
        let key = key_of(i, 7);
        keys.push((key, c.slot_for(key, &view)));
        if c.places.pending().0 > 0 {
            break;
        }
        assert!(i < 64, "a key waits before the places are full");
    }
    let leaving = c.places.pending().1;
    assert!(leaving > 0, "a move under way");
    // Submission 5 is in flight: nothing leaves, whatever runs.
    for _ in 0..4 {
        c.advance();
        assert_eq!(c.places.pending().1, leaving);
        check_places(&c);
        for &(key, slot) in &keys[..keys.len() - 1] {
            assert_eq!(found(&c, key), slot, "a placed key stays findable");
        }
    }
    // It finished: the moved key leaves, and the waiting key takes the place.
    f[0].store(6, Release);
    f[1].store(5, Release);
    for _ in 0..16 {
        c.advance();
        if c.places.pending() == (0, 0) {
            break;
        }
        let done = f[1].load(Acquire) + 1;
        f[0].store(done + 1, Release);
        f[1].store(done, Release);
    }
    assert_eq!(c.places.pending(), (0, 0));
    check_places(&c);
    for &(key, slot) in &keys {
        assert_eq!(found(&c, key), slot);
    }
}

#[test]
fn a_slot_is_reused_only_after_every_submission_that_may_read_it() {
    let (c, f) = canon_cpu(8, 64);
    f[0].store(10, Release);
    f[1].store(9, Release);
    let view = texture();
    let k1 = key_of(1, 1);
    let s1 = c.slot_for(k1, &view);
    let cell = AtomicU32::new(0);
    c.told(&cell, &[RECORD_TAG, 1, 1, s1]);
    assert_eq!((cell.load(Acquire), c.refs(s1)), (s1, 1));
    // Named by a title slot: kept, however old.
    for _ in 0..10 {
        c.tick();
    }
    c.reclaim(8, 2);
    assert_eq!(c.key_of_slot(s1), k1);
    // Named no more: kept while recently named.
    c.told(&cell, &[0; 4]);
    assert_eq!((cell.load(Acquire), c.refs(s1)), (0, 0));
    c.reclaim(8, 2);
    assert_eq!(c.key_of_slot(s1), k1, "named just now");
    c.tick();
    c.tick();
    c.reclaim(8, 2);
    // Given up: programs find it no more, but its view stays while
    // submission 10 (begun or prepared before) may read it.
    assert_eq!((c.key_of_slot(s1), c.slot_of(k1), found(&c, k1)), (0, 0, 0));
    c.advance();
    assert_eq!(
        c.records[s1 as usize][0].load(Acquire),
        RECORD_TAG,
        "not made null yet"
    );
    f[0].store(12, Release);
    f[1].store(10, Release);
    c.advance();
    assert_eq!(c.records[s1 as usize][0].load(Acquire), 0, "made null");
    // Submissions up to 12 may have read it null: a new key takes another.
    let s2 = c.slot_for(key_of(2, 1), &view);
    assert_ne!(s2, s1);
    f[1].store(11, Release);
    c.advance();
    assert_ne!(c.slot_for(key_of(3, 1), &view), s1);
    f[1].store(12, Release);
    c.advance();
    assert_eq!(c.slot_for(key_of(4, 1), &view), s1, "free once 12 finished");
    assert_eq!(found(&c, key_of(4, 1)), s1);
    check_places(&c);
}

/// Records v2's short-lived slots (raw and structured buffer views, here a
/// view `records_canonical_always` refuses): given up a few steps after the
/// last title slot let go of them, kept while one names them or a draw
/// named them lately; a texture's slot is left to the audits.
#[test]
fn a_short_lived_slot_is_given_up_soon_after_no_title_slot_names_it() {
    let (c, _f) = canon_cpu(64, 64);
    let buffer = View::Constant(0x1000, 64);
    let (short_key, long_key) = (key_of(7, 1 << 30), key_of(9, 3));
    let short = c.slot_for(short_key, &buffer);
    let long = c.slot_for(long_key, &texture());
    assert!(short != 0 && long != 0);
    assert!(c.hold(short, short_key), "a title slot names it");
    for _ in 0..2 * SHORT_REST {
        c.tick();
        c.reclaim_short();
    }
    assert_eq!(
        c.key_of_slot(short),
        short_key,
        "kept while a title slot names it"
    );
    c.release(short);
    for _ in 0..SHORT_REST - 1 {
        c.tick();
        c.reclaim_short();
    }
    assert_eq!(c.key_of_slot(short), short_key, "rests");
    // A draw names it meanwhile: it rests again from there.
    c.named[short as usize].store(c.now(), Relaxed);
    c.tick();
    c.reclaim_short();
    assert_eq!(c.key_of_slot(short), short_key, "named by a draw since");
    for _ in 0..SHORT_REST {
        c.tick();
        c.reclaim_short();
    }
    assert_eq!(c.key_of_slot(short), 0, "given up");
    assert_eq!(c.slot_of(short_key), 0);
    assert_eq!(
        c.key_of_slot(long),
        long_key,
        "a texture's slot is the audits' to give up"
    );
}

#[test]
fn a_forgotten_view_frees_its_slot_only_once_no_title_slot_names_it() {
    let (c, f) = canon_cpu(4, 64);
    let view = texture();
    let key = key_of(5, 2);
    let slot = c.slot_for(key, &view);
    let cell = AtomicU32::new(0);
    c.told(&cell, &[RECORD_TAG, 5, 2, slot]);
    f[0].store(3, Release);
    c.forgotten(key);
    assert_eq!((c.key_of_slot(slot), found(&c, key)), (0, 0));
    for done in 3..8 {
        f[0].store(done + 2, Release);
        f[1].store(done, Release);
        c.advance();
    }
    // Still named: not free (every other slot taken, then none left).
    let others: Vec<u32> = (0..3)
        .map(|i| c.slot_for(key_of(10 + i, 1), &view))
        .collect();
    assert!(!others.contains(&slot));
    assert_eq!(c.slot_for(key_of(20, 1), &view), 0, "every slot held");
    // The title slot names something else: free after the fences.
    c.told(&cell, &[0; 4]);
    f[0].store(12, Release);
    f[1].store(9, Release);
    c.advance();
    f[1].store(12, Release);
    c.advance();
    assert_eq!(c.slot_for(key_of(21, 1), &view), slot);
}

#[test]
fn a_title_slot_holds_the_slot_it_names_and_lets_go_of_the_last() {
    let (c, _f) = canon_cpu(16, 64);
    let view = texture();
    let (a, b) = (key_of(1, 1), key_of(2, 1));
    let (sa, sb) = (c.slot_for(a, &view), c.slot_for(b, &view));
    let cells = [AtomicU32::new(0), AtomicU32::new(0)];
    c.told(&cells[0], &[RECORD_TAG, 1, 1, sa]);
    c.told(&cells[1], &[RECORD_TAG, 1, 1, 0]);
    assert_eq!(
        (c.refs(sa), c.refs(sb)),
        (2, 0),
        "a hint of 0: found by key"
    );
    c.told(&cells[0], &[RECORD_TAG, 2, 1, sa]);
    assert_eq!(
        (c.refs(sa), c.refs(sb)),
        (1, 1),
        "a stale hint: found by key"
    );
    c.told(&cells[0], &[RECORD_TAG, 2, 1, sb]);
    assert_eq!((c.refs(sa), c.refs(sb)), (1, 1), "the same again");
    // Foreign bytes and a record of no view of ours name nothing.
    c.told(&cells[1], &[0x1234, 1, 1, sa]);
    c.told(&cells[0], &[RECORD_TAG, 99, 0, 0]);
    assert_eq!((c.refs(sa), c.refs(sb)), (0, 0));
    assert_eq!(cells.each_ref().map(|c| c.load(Acquire)), [0, 0]);
}

#[test]
fn rounds_follow_the_title_slots_and_audits_give_up_what_none_names() {
    let (c, f) = canon_cpu(64, 256);
    let view = texture();
    // A title heap of four slots, in memory of ours.
    let mut heap = vec![[0u32; 8]; 4];
    let start = heap.as_mut_ptr() as u64;
    let at = start as usize;
    // SAFETY: title slot `n` of `heap`.
    let write = |n: usize, words: [u32; 4]| unsafe {
        (start as *mut [u32; 4]).add(2 * n).write_volatile(words)
    };
    let told = |runs: &[(u32, u32)], audit: bool| {
        round_in(
            &c,
            &[Told {
                at,
                start,
                count: 4,
                runs,
            }],
            audit,
        )
    };
    let (ka, kb) = (key_of(1, 1), key_of(2, 1));
    let (sa, sb) = (c.slot_for(ka, &view), c.slot_for(kb, &view));
    write(0, [RECORD_TAG, 1, 1, sa]);
    write(2, [RECORD_TAG, 2, 1, 0]);
    told(&[(0, 1), (2, 1)], false);
    assert_eq!((c.refs(sa), c.refs(sb)), (1, 1));
    // The title copies slot 0 over slot 2, as bytes: b is named by none.
    write(2, [RECORD_TAG, 1, 1, sa]);
    told(&[(2, 1)], false);
    assert_eq!((c.refs(sa), c.refs(sb)), (2, 0));
    // Audits: what no title slot names is given up after two audits of
    // every heap; what one names stays.
    f[0].store(5, Release);
    f[1].store(4, Release);
    for _ in 0..8 {
        told(&[], true);
    }
    assert_eq!(c.key_of_slot(sb), 0, "b given up");
    assert_eq!(c.key_of_slot(sa), ka, "a kept");
    assert_eq!(found(&c, ka), sa);
    // Writes no round heard of are found by the audit.
    write(0, [0; 4]);
    write(2, [0; 4]);
    told(&[], true);
    assert_eq!(c.refs(sa), 0);
    title_heap_gone(&c, at);
    drop(heap);
}

#[test]
fn records_stay_twelve_bytes_with_records_off() {
    let null = std::ptr::null();
    let mut slot = [0xAAAA_AAAAu32; 8];
    let at = slot.as_mut_ptr() as u64;
    with_on(false, || {
        crate::descriptor::create_srv(null, null, std::ptr::null(), at)
    });
    // SAFETY: our slot, written through `at`.
    let words = unsafe { std::ptr::read_volatile(at as *const [u32; 4]) };
    assert_eq!(words[0], RECORD_TAG);
    assert_eq!(words[3], 0xAAAA_AAAA, "word 3 untouched");
}

#[test]
fn a_record_names_its_canonical_slot_and_its_entry_has_a_row() {
    if crate::host::host().is_none() {
        crate::skipped_gpu_test("no host GPU for the records' tables");
        return;
    }
    let null = std::ptr::null();
    let mut slots = [0u32; 16];
    let base = slots.as_mut_ptr() as u64;
    let (texture_at, constant_at) = (base, base + 32);
    // SAFETY: our slots, written through `base`.
    let read = |at: u64| unsafe { std::ptr::read_volatile(at as *const [u32; 4]) };
    // A texture view: its canonical slot in the hint, published.
    with_on(true, || {
        crate::descriptor::create_srv(null, null, std::ptr::null(), texture_at)
    });
    let c = canon().unwrap();
    let [tag, first, second, hint] = read(texture_at);
    assert_eq!(tag, RECORD_TAG);
    let slot = hint & HINT_SLOT;
    assert_ne!(slot, 0, "a canonical slot");
    assert_eq!(hint & HINT_BUFFER, 0);
    assert_eq!(c.key_of_slot(slot), key_of(first, second));
    assert_eq!(found(c, key_of(first, second)), slot);
    // A constant buffer view no record names whole (16 KiB and more, not in
    // 256-byte units): a table entry, read by its row.
    let address = 0x12_3456_7890u64;
    let desc = [address as u32, (address >> 32) as u32, 16385, 0];
    with_on(true, || {
        crate::descriptor::create_cbv(null, desc.as_ptr().cast(), constant_at)
    });
    let [tag, i, generation, hint] = read(constant_at);
    assert_eq!(
        (tag, hint),
        (RECORD_TAG, HINT_BUFFER),
        "a buffer, by address"
    );
    assert_eq!(generation >> 30, 0, "a table entry");
    let row = rows().unwrap().row(i as usize);
    assert_eq!(
        row,
        [
            address as u32,
            (address >> 32) as u32 | 4 << RECORD_ROW_STRIDE_SHIFT,
            16385,
            generation
        ]
    );
}

/// The places lookup, as programs in records mode make it (the records ABI).
const LOOKUP: &str = r#"
uint2 places_of(uint first, uint second) {
    uint x = (first * 0x9E3779B1u) ^ (second * 0x85EBCA77u);
    x = (x ^ (x >> 15)) * 0x2C1B3C6Du;
    uint y = ((first ^ (first >> 16)) * 0x7FEB352Du) + (second * 0x846CA68Bu);
    y = (y ^ (y >> 15)) * 0xC2B2AE3Du;
    return uint2(x >> 10, y >> 10);
}
uint2 look_up(ByteAddressBuffer places, uint mask, uint first, uint second) {
    uint2 p = places_of(first, second) & mask;
    uint4 a = places.Load4(p.x * 16);
    uint4 b = places.Load4(p.y * 16);
    uint2 found = uint2(0, 0);
    if (a.x == first && a.y == second && a.z != 0) found = a.zw;
    if (b.x == first && b.y == second && b.z != 0) found = b.zw;
    return found;
}
"#;

#[test]
fn programs_never_find_a_wrong_slot_while_the_places_change() {
    use crate::backend::{HostCommands, HostCompute, HostGpu, HostMemory};
    use crate::compute::{Param, pipeline};
    let _lock = crate::memory::tests::gpu_test_lock();
    let Some(host) = crate::host::host() else {
        crate::skipped_gpu_test("no host GPU");
        return;
    };
    // Where records mode does not run, neither does the race it rests on:
    // Windows' software D3D12 tears a place a program loads.
    if let Some(why) = unable() {
        crate::skipped_gpu_test(why);
        return;
    }
    const PLACES: usize = 1024;
    const KEYS: u32 = 640;
    const THREADS: u32 = 64 * 256;
    const ROUNDS: u32 = 2048;
    const SUBMISSIONS: u64 = 12;
    let source = format!(
        r#"{LOOKUP}
cbuffer C : register(b0) {{ uint key_count; uint rounds; uint mask; uint unused; }};
ByteAddressBuffer places : register(t0);
ByteAddressBuffer keys : register(t1);
RWByteAddressBuffer results : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint hits = 0, misses = 0, wrong = 0, bad = 0xFFFFFFFFu;
    for (uint r = 0; r < rounds; r++) {{
        uint k = (id.x * 7u + r * 13u) % key_count;
        uint4 key = keys.Load4(k * 16);
        uint2 slot = look_up(places, mask, key.x, key.y);
        if (slot.x == 0) misses++;
        else if (slot.x == key.z && slot.y == key.w) hits++;
        else {{ wrong++; bad = k; }}
    }}
    results.Store4(id.x * 16, uint4(hits, misses, wrong, bad));
}}
"#
    );
    let Ok((root, pso)) = pipeline(
        &source,
        windows::core::s!("records_places_race"),
        0,
        &[
            Param::Constants {
                register: 0,
                count: 4,
            },
            Param::Srv {
                register: 0,
                space: 0,
            },
            Param::Srv {
                register: 1,
                space: 0,
            },
            Param::Uav { register: 0 },
        ],
    ) else {
        crate::skipped_gpu_test("the race's program does not compile here");
        return;
    };
    let (fences, f) = fences(1, 0);
    let table = Table::new(PLACES, true, "race places").unwrap();
    let c = Canon::new(4096, Places::new(table), fences);
    let view = texture();
    // Keys that share their first or their second word with others: a torn
    // place would name another's slot.
    let keys: Vec<(u64, u32)> = (0..KEYS)
        .map(|i| {
            let key = key_of(i % 320 + 1, 1 + i / 320);
            (key, c.slot_for(key, &view))
        })
        .collect();
    let (key_buffer, key_data) = host.upload_buffer(u64::from(KEYS) * 16).unwrap();
    for (n, &(key, slot)) in keys.iter().enumerate() {
        // SAFETY: row `n` of our mapped buffer.
        unsafe {
            key_data
                .cast::<[u32; 4]>()
                .add(n)
                .write(Places::words(key, slot, false))
        };
    }
    let (out, out_data) = host.shared_buffer(u64::from(THREADS) * 16).unwrap();
    // SAFETY: live buffers.
    let (places_gpu, keys_gpu, out_gpu) = unsafe {
        (
            c.places.view().unwrap().0.GetGPUVirtualAddress(),
            key_buffer.GetGPUVirtualAddress(),
            out.GetGPUVirtualAddress(),
        )
    };
    let (mut hits, mut misses, mut ops) = (0u64, 0u64, 0u64);
    for k in 1..=SUBMISSIONS {
        f[0].store(k, Release);
        f[1].store(k - 1, Release);
        let list = host.new_list().unwrap();
        list.set_compute_root_signature(&root);
        list.set_pipeline_state(&pso);
        list.set_compute_constants(0, &[KEYS, ROUNDS, (PLACES - 1) as u32, 0], 0);
        list.set_compute_srv(1, places_gpu);
        list.set_compute_srv(2, keys_gpu);
        list.set_compute_uav(3, out_gpu);
        list.dispatch(THREADS / 64, 1, 1);
        HostCommands::close(&list);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            // The CPU changes the places while the submission runs: keys
            // given up and published again, moves started and finished.
            let changer = s.spawn(|| {
                let (mut seed, mut n) = ((k as u32).wrapping_mul(0x9E37_79B9) | 1, 0u64);
                while !stop.load(Acquire) {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let (key, slot) = keys[(seed % KEYS) as usize];
                    if c.places.find(&c, key) == slot {
                        c.places.remove(key, slot);
                    } else {
                        c.places.insert(&c, key, slot);
                    }
                    if n % 16 == 0 {
                        c.places.advance(&c);
                    }
                    n += 1;
                }
                n
            });
            host.execute(&[&list]);
            stop.store(true, Release);
            ops += changer.join().unwrap();
        });
        f[1].store(k, Release);
        // SAFETY: the mapped results, the GPU done with them.
        let results =
            unsafe { std::slice::from_raw_parts(out_data.cast::<[u32; 4]>(), THREADS as usize) };
        for &[h, m, wrong, bad] in results {
            assert_eq!(
                wrong,
                0,
                "submission {k}: a wrong slot for key {bad} ({:#x})",
                keys[bad as usize % KEYS as usize].0
            );
            hits += u64::from(h);
            misses += u64::from(m);
        }
        check_places(&c);
    }
    eprintln!("records race: {hits} found, {misses} missed (counted), {ops} changes of the places");
    assert!(hits > 0 && ops > 0);
}

#[test]
fn a_record_in_a_title_heap_finds_its_canonical_slot_on_the_gpu() {
    use crate::backend::{HostCommands, HostGpu, HostMemory};
    use crate::compute::{Param, pipeline, srv};
    use mangrove_shader::emit::RECORDS_BASE;
    let _lock = crate::memory::tests::gpu_test_lock();
    let Some(host) = crate::host::host() else {
        crate::skipped_gpu_test("no host GPU");
        return;
    };
    if let Some(why) = unable() {
        crate::skipped_gpu_test(why);
        return;
    }
    let source = format!(
        r#"{LOOKUP}
cbuffer C : register(b0) {{ uint locator; uint mask; uint unused0; uint unused1; }};
ByteAddressBuffer records : register(t0);
ByteAddressBuffer rows : register(t1);
ByteAddressBuffer places : register(t2);
RWByteAddressBuffer result : register(u0);
[numthreads(1, 1, 1)]
void main() {{
    uint4 record = records.Load4(locator);
    uint2 slot = record.x == 0x45495676u ? look_up(places, mask, record.y, record.z) : uint2(0, 0);
    result.Store4(0, uint4(record.x, slot.x, slot.y, rows.Load(0)));
}}
"#
    );
    let Ok((root, pso)) = pipeline(
        &source,
        windows::core::s!("records_heap_lookup"),
        0,
        &[
            Param::Constants {
                register: 0,
                count: 4,
            },
            Param::Table(&[srv(0, 3)]),
            Param::Uav { register: 0 },
        ],
    ) else {
        crate::skipped_gpu_test("the lookup's program does not compile here");
        return;
    };
    with_on(true, || {
        let (this, start) = crate::descriptor::test_view_heap(64);
        let null = std::ptr::null();
        crate::descriptor::create_srv(null, null, std::ptr::null(), start + 3 * 32);
        // SAFETY: slot 3 of the heap.
        let [tag, first, second, hint] = unsafe { ((start + 3 * 32) as *const [u32; 4]).read() };
        let key = key_of(first, second);
        let c = canon().unwrap();
        let slot = hint & HINT_SLOT;
        assert_eq!(tag, RECORD_TAG);
        assert_ne!(slot, 0, "a canonical slot in the hint");
        assert_eq!(c.key_of_slot(slot), key);
        let h = crate::descriptor::heap(this).host().expect("a host heap");
        let region = h.records_region_made().expect("canonical slots in it");
        round(
            &[Told {
                at: this as usize,
                start,
                count: 64,
                runs: &[(3, 1)],
            }],
            false,
        );
        assert_eq!(region.synced_key(slot), key, "the round made the slot");
        let (out, out_data) = host.shared_buffer(16).unwrap();
        // SAFETY: a live buffer.
        let out_gpu = unsafe { out.GetGPUVirtualAddress() };
        let read = |locator: u32| -> [u32; 4] {
            let list = host.new_list().unwrap();
            // SAFETY: an open list; our heap, signature, pipeline and buffer.
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(h.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetComputeRoot32BitConstants(
                    0,
                    2,
                    [locator, RECORD_PLACES - 1].as_ptr().cast(),
                    0,
                );
                list.list
                    .SetComputeRootDescriptorTable(1, h.gpu(RECORDS_BASE));
                list.list.SetComputeRootUnorderedAccessView(2, out_gpu);
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(1, 1, 1);
            }
            HostCommands::close(&list);
            host.execute(&[&list]);
            // SAFETY: the mapped output, the GPU done with it.
            unsafe { out_data.cast::<[u32; 4]>().read_volatile() }
        };
        let [tag, at, twin, _] = read(3 * 32);
        assert_eq!(
            tag, RECORD_TAG,
            "the records view reads the title heap in place"
        );
        assert_eq!((at, twin), (RECORDS_CANON + slot, RECORDS_CANON + slot));
        // The title writes a constant buffer view there: no canonical slot.
        let desc = [0x1000u32, 0, 256, 0];
        crate::descriptor::create_cbv(null, desc.as_ptr().cast(), start + 3 * 32);
        let [tag, at, _, _] = read(3 * 32);
        assert_eq!((tag, at), (RECORD_TAG, 0));
        // Zeros, and a slot past the heap, read as none.
        assert_eq!(read(5 * 32)[..2], [0, 0]);
        assert_eq!(read(64 * 32)[..2], [0, 0]);
        crate::descriptor::test_release_heap(this);
    });
}
