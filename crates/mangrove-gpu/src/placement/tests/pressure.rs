use super::*;
use crate::backend::{HostGpu, HostMemory};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

/// The heap size these tests count in: the default, since none of them (nor
/// the child process they start) sets `MANGROVE_TEXTURE_HEAP_MB`. A constant,
/// not [`heap_bytes`], because a match range below needs one.
const HEAP: u64 = HEAP_DEFAULT;

#[test]
fn ram_pressure_releases_idle_placed_heaps_before_texture_eviction() {
    const CHILD: &str = "MANGROVE_TEST_TEXTURE_PRESSURE_CHILD";
    let Some(deficit) = std::env::var_os(CHILD) else {
        // The native heap pool, device, and pressure are process globals.
        for deficit in [0, 1, HEAP, 2 * HEAP + 1] {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "placement::tests::pressure::ram_pressure_releases_idle_placed_heaps_before_texture_eviction",
                    "--nocapture",
                ])
                .env(CHILD, deficit.to_string())
                .output()
                .expect("run the placed texture pressure regression in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "{stdout}{stderr}"
            );
            print!("{stdout}{stderr}");
        }
        return;
    };
    let deficit = deficit.into_string().unwrap().parse::<u64>().unwrap();
    let Some(host) = crate::host::host() else {
        assert!(
            std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_none(),
            "placed heap acceptance requires a D3D12 device"
        );
        eprintln!("skipped placed heap readback: no D3D12 host");
        return;
    };

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 1,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    assert!(fits(&host.device, &desc));
    let mut seeded = Heaps::default();
    let mut held = None;
    for index in 0..3 {
        // Use a whole arena range for each tiny texture so the fixture has
        // three native heaps without creating hundreds of suballocations.
        let (heap, placement) = seeded.allocate(&host.device, HEAP, ALIGN).expect("heap");
        let mut tex = None::<ID3D12Resource>;
        // SAFETY: a D3D12 heap and unused range owned by this fixture.
        unsafe {
            host.device.CreatePlacedResource(
                &heap,
                placement.offset(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex,
            )
        }
        .expect("placed texture");
        let tex = tex.unwrap();
        if index == 2 {
            held = Some(tex.clone());
        }
        seeded.pending.push((tex, placement));
    }
    let held = held.expect("referenced texture");
    *HEAPS.lock().unwrap_or_else(|e| e.into_inner()) = Some(seeded);
    assert_eq!(
        free_bytes(),
        2 * HEAP,
        "two empty heaps and one pending texture"
    );

    let inspect = || {
        let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = heaps.as_ref().unwrap();
        let bytes = heaps
            .heaps
            .iter()
            .map(|entry| {
                // SAFETY: a live native heap.
                unsafe { entry.heap.GetDesc() }.SizeInBytes
            })
            .sum::<u64>();
        (bytes, heaps.pending.len())
    };
    let before = inspect();
    assert_eq!(before, (3 * HEAP, 1));
    crate::resource::evict_with_ram_pressure_for_test(deficit);
    let after = inspect();

    let (input, in_ptr) = host.upload_buffer(256).expect("GPU upload");
    let (output, out_ptr) = host.readback_buffer(256).expect("GPU readback");
    let expected = 0x1357_2468u32;
    // SAFETY: mapped read/write upload space owned by this test.
    unsafe { in_ptr.cast::<u32>().write_volatile(expected) };
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: desc.Format,
            Width: 1,
            Height: 1,
            Depth: 1,
            RowPitch: 256,
        },
    };
    let buffer = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer not released by the location.
        pResource: unsafe { std::mem::transmute_copy(resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    };
    let image = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer not released by the location.
        pResource: unsafe { std::mem::transmute_copy(&held) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let list = host.new_list().expect("placed texture readback list");
    // SAFETY: an open list and live texture, upload and readback resources.
    unsafe {
        list.list.ResourceBarrier(&[crate::host::transition(
            &held,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.list
            .CopyTextureRegion(&image, 0, 0, 0, &buffer(&input), None);
        list.list.ResourceBarrier(&[crate::host::transition(
            &held,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.list
            .CopyTextureRegion(&buffer(&output), 0, 0, 0, &image, None);
    }
    list.close();
    host.execute(&[&list]);
    // SAFETY: the list completed and the readback is still mapped.
    assert_eq!(unsafe { out_ptr.cast::<u32>().read_volatile() }, expected);
    eprintln!(
        "placed heaps deficit={deficit} before={before:?} after={after:?} held GPU word={expected:#010x}"
    );
    let expected_heaps = match deficit {
        0 => 3,
        1..=HEAP => 2,
        _ => 1,
    };
    assert_eq!(
        after,
        (expected_heaps * HEAP, 1),
        "only the required empty heaps leave"
    );
}
