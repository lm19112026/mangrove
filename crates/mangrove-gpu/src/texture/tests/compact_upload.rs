use super::*;
use crate::backend::{HostGpu, HostMemory, HostTextures};
use std::collections::BTreeMap;

const PAGE: usize = crate::watch::PAGE;
const START: u8 = 0x23;

#[test]
fn partial_2d_uploads_only_reserve_the_rows_the_gpu_copies() {
    let Some(host) = device_for_test("partial_2d_uploads_only_reserve_the_rows_the_gpu_copies")
    else {
        return;
    };
    check_uploads(
        host,
        4096,
        1024,
        28, // RGBA8
        (16_384, 1024),
        [(21, 1, 0x57), (106, 1, 0x81), (255, 1, 0x36)],
    );
}

#[test]
fn packed_bc7_upload_preserves_the_partial_last_block_row() {
    let Some(host) = device_for_test("packed_bc7_upload_preserves_the_partial_last_block_row")
    else {
        return;
    };
    check_uploads(
        host,
        1024,
        521,
        98, // BC7: 256 blocks per row, 131 block rows
        (4096, 131),
        [(2, 1, 0x18), (5, 1, 0x54), (7, 2, 0x7c)],
    );
}

fn device_for_test(name: &str) -> Option<&'static crate::host::Host> {
    const CHILD: &str = "MANGROVE_TEST_COMPACT_UPLOAD_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Isolate the submission's texture staging pool and trackers.
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("texture::tests::compact_upload::{name}"),
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("MANGROVE_FAULT_TRACKING", "1")
            .env("MANGROVE_DIRTY_ROWS", "1")
            .output()
            .expect("run the compact upload regression in a child");
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{stdout}{stderr}"
        );
        print!("{stdout}{stderr}");
        return None;
    }
    let host = host();
    if host.is_none() {
        assert!(
            std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_none(),
            "D3D12 is required for compact upload readback"
        );
        eprintln!("skipped compact upload readback: no D3D12 host");
    }
    host
}

fn check_uploads(
    host: &crate::host::Host,
    width: u32,
    height: u32,
    format: u32,
    (row_bytes, rows): (usize, usize),
    edits: [(usize, usize, u8); 3],
) {
    let size = row_bytes * rows;
    let address = crate::watch::tests::pool(size.div_ceil(PAGE));
    // SAFETY: these are the bytes of the fixture's writable allocation.
    unsafe { (address as *mut u8).write_bytes(START, size) };
    let (object, staging) =
        linear_staging(address, width, height, 1, format).expect("linear texture staging");
    let texture = crate::resource::host_copy(object).expect("host texture");
    assert!(
        staging.tracked.is_some(),
        "tracked title allocation required"
    );
    assert_eq!(staging.size, size as u64);
    assert_eq!(staging.rows[0] as usize, rows);
    assert_eq!(staging.footprints[0].Footprint.RowPitch as usize, row_bytes);

    let record = |list: &HostList, upload: &Upload| {
        if let Some((resource, before, after)) = record_upload(list, &texture, &staging, upload) {
            list.texture_barrier(&resource, before, after);
        }
    };
    let initial = host.new_list().expect("initial upload list");
    let (read, upload) = staging.refresh_now(Staging::detile);
    assert_eq!(read, size);
    record(&initial, &upload.expect("initial whole image upload"));
    initial.close();
    host.execute(&[&initial]);
    drop(initial);
    recycle();

    let updates = host.new_list().expect("partial upload list");
    let mut requests = Vec::new();
    let mut expected_requests = Vec::new();
    let mut buffer_widths = BTreeMap::new();
    for (index, pages, byte) in edits {
        let first = index * PAGE;
        let last = ((index + pages) * PAGE).min(size);
        let edited_bytes = last - first;
        // SAFETY: this band is inside the writable allocation.
        unsafe { ((address + first) as *mut u8).write_bytes(byte, edited_bytes) };
        let (read, upload) = staging.refresh_now(|staging, tiled, subs| {
            staging.detile_into(tiled, subs, &mut |size| {
                requests.push(size);
                staging_space(size)
            })
        });
        assert_eq!(read, edited_bytes, "only the changed title bytes are read");
        let upload = upload.expect("dirty row band uploads");
        let band = (first / row_bytes) as u32..(last / row_bytes) as u32;
        assert_eq!(upload.2, [(0, Some(band))]);
        expected_requests.push(edited_bytes as u64);
        // SAFETY: a live staging buffer held by this upload.
        let width = unsafe { upload.0.GetDesc() }.Width;
        buffer_widths.insert(upload.0.as_raw() as usize, width);
        record(&updates, &upload);
    }

    let (output, data) = host.readback_buffer(size as u64).expect("texture readback");
    if let Some(barrier) = updates.move_texture(&texture, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32)
    {
        // SAFETY: an open list and a retained texture.
        unsafe { updates.list.ResourceBarrier(&[barrier]) };
    }
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(&output) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: staging.footprints[0],
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(&texture.texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    // SAFETY: the readback footprint covers the 2D image and both resources stay live.
    unsafe { updates.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    updates.close();
    host.execute(&[&updates]);
    // SAFETY: the submitted GPU work has completed and the readback is still mapped.
    let got = unsafe { std::slice::from_raw_parts(data, size) };
    for (page, bytes) in got.chunks(PAGE).enumerate() {
        let expected = edits
            .iter()
            .find(|&&(first, pages, _)| (first..first + pages).contains(&page))
            .map_or(START, |edit| edit.2);
        assert!(
            bytes.iter().all(|&value| value == expected),
            "GPU page {page} differs"
        );
    }
    drop(updates);
    release_staging(object, staging);
    crate::object::release_ref(object);
    crate::watch::tests::free(address);

    let backing: u64 = buffer_widths.values().sum();
    eprintln!(
        "dirty 2D format={format}: requests={requests:?} backing_bytes={backing} GPU readback_bytes={size}"
    );
    assert_eq!(requests, expected_requests);
    assert_eq!(backing, CHUNK);
}
