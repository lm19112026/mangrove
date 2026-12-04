use super::*;
use crate::backend::{BufferState, HostCommands, HostGpu, HostMemory};
use std::time::Duration;

#[test]
fn exact_view_arena_releases_only_cold_empty_chunks() {
    const LEN: usize = 17 << 20;
    const MASK: u32 = 0x55aa_0ff0;
    const SEED: u32 = 0x38a2_f71d;
    const NEIGHBOR: u32 = 0x91b8_bdf9;
    const CHILD: &str = "MANGROVE_TEST_EXACT_VIEW_ARENA_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // The arena and retired-resource queue are process-global.
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "shadow::arena_tests::exact_view_arena_releases_only_cold_empty_chunks",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .expect("run the exact-view arena regression in a child");
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{stdout}{stderr}"
        );
        print!("{stdout}{stderr}");
        return;
    }
    let Some(host) = host() else {
        assert!(
            std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_none(),
            "exact-view residency requires a D3D12 host"
        );
        eprintln!("skipped exact-view readback: no D3D12 host");
        return;
    };
    let p = crate::watch::tests::pool(LEN / PAGE + 1);
    register(p, p as u64, (LEN + PAGE) as u64);
    let exact_view = |offset| {
        let (copy, own) = for_view((p + offset) as u64, LEN as u64, 16)
            .expect("a misaligned structured buffer view");
        assert!(own && !copy.aliased, "the view uses an exact shadow");
        copy
    };
    let first = exact_view(4);
    let active = exact_view(8);
    let last = exact_view(12);
    let deferred = Arc::downgrade(&active);
    let chunks = [&first, &active, &last].map(|copy| copy.slice.expect("arena slice").chunk);
    assert!(chunks[0] != chunks[1] && chunks[0] != chunks[2] && chunks[1] != chunks[2]);

    let widths = || {
        let arena = arena();
        chunks.map(|chunk| {
            arena.chunks.get(&chunk).map_or(0, |c| {
                // SAFETY: the arena holds a live resource.
                unsafe { c.buffer.GetDesc() }.Width
            })
        })
    };
    let allocated = widths();
    assert!(allocated.iter().all(|&bytes| bytes >= LEN as u64));

    let (upload, upload_data) = host.upload_buffer(4).expect("GPU upload resource");
    let (output, data) = host.readback_buffer(8).expect("GPU readback resource");
    let address = p + 8;
    let seed = |value| {
        // SAFETY: two aligned words of the test's live title allocation.
        unsafe { (address as *mut [u32; 2]).write_volatile([value, NEIGHBOR]) };
    };
    let record = |copy: &Arc<Shadow>| {
        let list = host.new_list().expect("record a D3D12 command list");
        copy.refresh(&list, address as u64, 8);
        copy.gpu_writes(&list, address as u64, 8, false);
        let offset = copy.offset(address as u64);
        list.buffer_barrier(&copy.buffer, BufferState::Common, BufferState::CopyDest);
        list.copy_buffer(&copy.buffer, offset, &upload, 0, 4);
        list.buffer_barrier(&copy.buffer, BufferState::CopyDest, BufferState::CopySource);
        list.copy_buffer(&output, 0, &copy.buffer, offset, 8);
        list.close();
        list
    };
    let execute = |list: &crate::host::HostList, value| {
        // SAFETY: this is our mapped upload and no GPU work is pending.
        unsafe { upload_data.cast::<u32>().write_volatile(value ^ MASK) };
        crate::host::with_bury_lag(16, || host.execute_sync(&[list], &[]));
        // SAFETY: the submission completed and the readback is still mapped.
        let gpu = unsafe { data.cast::<[u32; 2]>().read_volatile() };
        // SAFETY: the submission completed and the title allocation is live.
        let title = unsafe { (address as *const [u32; 2]).read_volatile() };
        assert_eq!(
            gpu,
            [value ^ MASK, NEIGHBOR],
            "the GPU executes the write and reads the original adjacent title word"
        );
        assert_eq!(
            title,
            [value ^ MASK, NEIGHBOR],
            "only the changed word goes back"
        );
    };

    seed(SEED);
    let list = record(&active);
    drop((first, active, last));
    let now = Instant::now();
    trim_pools_at(now);
    assert_eq!(widths(), allocated, "young free chunks stay warm");
    let old = now + crate::recent::WINDOW + Duration::from_secs(1);
    trim_pools_at(old);
    trim_pools_at(old);
    crate::host::wait_for_releases();
    let after = widths();

    // The list still owns the middle slice. Its original GPU address and
    // contents remain valid after removing the two other chunks.
    execute(&list, SEED);
    drop(list);
    assert!(
        deferred.upgrade().is_some(),
        "the completed submission retires the slice"
    );
    trim_pools_at(old);
    assert_eq!(
        widths()[1],
        allocated[1],
        "the retired slice still holds its chunk"
    );
    crate::host::release_retired();
    crate::host::wait_for_releases();
    assert!(
        deferred.upgrade().is_none(),
        "the retired slice was dropped"
    );

    trim_pools_at(Instant::now() + crate::recent::WINDOW + Duration::from_secs(1));
    crate::host::wait_for_releases();
    let all_dropped = widths();
    seed(!SEED);
    let rebuilt = exact_view(8);
    let list = record(&rebuilt);
    execute(&list, !SEED);
    drop((list, rebuilt));
    crate::host::release_retired();
    crate::host::wait_for_releases();
    unregister(p, p as u64);
    crate::watch::tests::free(p);

    eprintln!(
        "exact-view allocation widths: before={allocated:?} after={after:?} after_list_release={all_dropped:?}; both GPU and title outputs checked"
    );
    assert_eq!(after, [0, allocated[1], 0], "only the free chunks leave");
    assert_eq!(
        all_dropped, [0; 3],
        "the recorded chunk leaves after retirement"
    );
}
