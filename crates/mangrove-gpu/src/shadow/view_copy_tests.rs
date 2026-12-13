//! [`for_view`]'s per-thread cache of views' copies
//! (`MANGROVE_VIEW_COPY_CACHE`).

use super::*;

/// What [`for_view`] remembers per thread is what it finds without: the
/// buffer's copy for a view on its elements, the view's own copy off them
/// while that lives, and a new one once it is gone.
#[test]
fn a_views_copy_found_again_is_the_one_found_before_while_it_lives() {
    if host().is_none() {
        return; // no host GPU here
    }
    let src = crate::resource::test_buffer(1 << 16);
    let (bytes, _) = crate::resource::buffer_bytes(src).unwrap();
    let start = bytes as u64;
    let (len, element) = (4 * 456, 456);
    let (on, own) = for_view(start + 456, len, element).expect("the buffer's copy");
    assert!(!own);
    for _ in 0..3 {
        let (again, own) = for_view(start + 456, len, element).unwrap();
        assert!(!own && Arc::ptr_eq(&on, &again), "the buffer's copy again");
    }
    let (off, own) = for_view(start + 100, len, element).expect("a copy of its own");
    assert!(own && !Arc::ptr_eq(&on, &off));
    for _ in 0..3 {
        let (again, own) = for_view(start + 100, len, element).unwrap();
        assert!(
            own && Arc::ptr_eq(&off, &again),
            "its own copy again while it lives"
        );
    }
    // Another title buffer (the lookups' epoch moves on): found again, the same.
    let other = crate::resource::test_buffer(1 << 16);
    let (again, _) = for_view(start + 100, len, element).unwrap();
    assert!(Arc::ptr_eq(&off, &again));
    drop(again);
    let gone = Arc::downgrade(&off);
    drop(off);
    // No slot or list holds it: a new one, never the one let go.
    let (new, own) = for_view(start + 100, len, element).unwrap();
    assert!(own && gone.upgrade().is_none_or(|g| Arc::ptr_eq(&g, &new)));
    assert_eq!(new.range(), (start + 100, len));
    drop((on, new));
    crate::object::release_ref(other);
    crate::object::release_ref(src);
}

/// What finding views' copies costs when several threads translate lists
/// at once, as `descriptor::host::view_copy` asks for every buffer view a
/// draw's tables read: `VIEW_BENCH_THREADS` threads (8, the translation
/// pool) each find the copies of `VIEW_BENCH_VIEWS` structured views (64),
/// half on their buffer's elements and half off them (copies of their own),
/// `VIEW_BENCH_ROUNDS` times (2000). `MANGROVE_VIEW_COPY_CACHE=0` for the
/// lookups without the per-thread cache.
///
/// `cargo test --release -p mangrove-gpu --lib view_copies_bench -- --ignored --nocapture`
#[test]
#[ignore = "a benchmark: run alone, in release"]
fn view_copies_bench() {
    if host().is_none() {
        return; // no host GPU here
    }
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (threads, views, rounds) = (
        env("VIEW_BENCH_THREADS", 8),
        env("VIEW_BENCH_VIEWS", 64),
        env("VIEW_BENCH_ROUNDS", 2000),
    );
    let element = 456;
    let src = crate::resource::test_buffer(views * 4 * element + element);
    let (bytes, _) = crate::resource::buffer_bytes(src).unwrap();
    let start = bytes as u64;
    let at = |k: u64| start + k * 4 * element + if k.is_multiple_of(2) { 0 } else { 100 };
    // Held as slots made from them hold them.
    let held: Vec<_> = (0..views)
        .map(|k| for_view(at(k), 2 * element, element).unwrap())
        .collect();
    let barrier = std::sync::Barrier::new(threads as usize);
    let began = Instant::now();
    let per_thread: Vec<std::time::Duration> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    let started = Instant::now();
                    for _ in 0..rounds {
                        for k in 0..views {
                            let (copy, _) = for_view(at(k), 2 * element, element).unwrap();
                            std::hint::black_box(&copy);
                        }
                    }
                    started.elapsed()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let wall = began.elapsed();
    let calls = rounds * views;
    let mean = per_thread.iter().sum::<std::time::Duration>() / threads as u32;
    let (hits, asks) = take_view_copy_cache();
    println!(
        "views' copies: {threads} threads x {calls} finds ({views} views, half off their elements): {:.0} ns a find on a thread, {:.1} ms wall; cache (MANGROVE_VIEW_COPY_CACHE) {}: {hits} hits of {asks}",
        mean.as_nanos() as f64 / calls as f64,
        wall.as_secs_f64() * 1e3,
        if view_copy_cache_on() { "on" } else { "off" },
    );
    drop(held);
    crate::object::release_ref(src);
}
