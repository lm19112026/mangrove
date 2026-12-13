use super::*;

#[test]
fn changing_only_mip_padding_keeps_the_comparison_valid() {
    use crate::backend::{HostGpu, HostTextures};

    const CHILD: &str = "MANGROVE_TEST_MIP_PADDING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Keep other tests from recycling the staging pool before submission.
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "texture::tests::mip_padding::changing_only_mip_padding_keeps_the_comparison_valid",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("MANGROVE_TEXTURE_ONCE_PER_FRAME", "0")
            .output()
            .expect("run the mip padding regression in a child");
        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            run.status.success() && stdout.contains("1 passed"),
            "{stdout}{stderr}"
        );
        print!("{stdout}{stderr}");
        return;
    }
    let Some(host) = host() else {
        assert!(
            std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_none(),
            "D3D12 required"
        );
        eprintln!("skipped mip padding readback: no D3D12 host");
        return;
    };
    const GAP: usize = 65_536;
    const MIP0: usize = 66_048;
    let mut memory = vec![0x21u8; 512 * 1024];
    memory[..GAP].fill(0x72);
    let address = memory.as_mut_ptr();
    let words: [u32; 14] = [
        3,
        0,
        0,
        0,
        256,
        0,
        257,
        (2 << 16) | 1,
        28,
        1,
        0,
        0x100,
        0,
        0,
    ];
    let iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let mut object = std::ptr::null();
    assert_eq!(
        crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut object,
        ),
        0,
    );
    let texture = crate::resource::host_copy(object).expect("host texture");
    let st = staging(object, &texture.texture).expect("texture staging");
    assert!(st.tracked.is_none());
    assert_eq!(st.spans, [(MIP0, 329_216), (0, GAP)]);

    let list = host.new_list().expect("open D3D12 list");
    let record = |upload: &Upload| {
        if let Some((resource, before, after)) = record_upload(&list, &texture, &st, upload) {
            list.texture_barrier(&resource, before, after);
        }
    };
    let refresh = || st.refresh_now(Staging::detile).1;
    record(&refresh().expect("initial upload"));
    // SAFETY: the allocation stays live and writable through the refresh.
    unsafe { address.add(GAP).write(0x2c) };
    assert!(refresh().is_none(), "padding change has no texels");
    let redundant = refresh();
    // SAFETY: the first mip zero texel is inside the same allocation.
    unsafe { address.add(MIP0).write(0x87) };
    let (_, failed) = st.refresh_now(|_, _, subs| {
        assert_eq!(subs, [(0, None)]);
        None
    });
    assert!(failed.is_none());
    record(&refresh().expect("unchanged refresh retries the failed detile"));
    if let Some(barrier) = list.move_texture(&texture, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32) {
        // SAFETY: the list stays open and the texture is retained.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
    let (readback, data) = host.readback_buffer(st.size).expect("mip readback");
    for (sub, &footprint) in st.footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed resource pointer, retained through submission.
            pResource: unsafe { std::mem::transmute_copy(&readback) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed resource pointer, retained through submission.
            pResource: unsafe { std::mem::transmute_copy(&texture.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: sub as u32,
            },
        };
        // SAFETY: the lists and resources stay live through execution.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    list.close();
    host.execute(&[&list]);
    for (mip, f) in st.footprints.iter().enumerate() {
        for y in 0..f.Footprint.Height as usize {
            let at = f.Offset as usize + y * f.Footprint.RowPitch as usize;
            // SAFETY: completed readback contains every row of the footprint.
            let row =
                unsafe { std::slice::from_raw_parts(data.add(at), f.Footprint.Width as usize * 4) };
            for (x, &got) in row.iter().enumerate() {
                let expected = match (mip, y, x) {
                    (0, 0, 0) => 0x87,
                    (0, _, _) => 0x21,
                    _ => 0x72,
                };
                assert_eq!(got, expected, "mip {mip} row {y} byte {x}");
            }
        }
    }
    drop(list);
    release_staging(object, st);
    crate::object::release_ref(object);
    let copies = redundant.as_ref().map_or(0, |upload| upload.2.len());
    eprintln!("D3D12 readback verified both mips, redundant subresources={copies}");
    assert_eq!(copies, 0, "unchanged refresh after a padding write");
}
