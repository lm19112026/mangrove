//! Tests of what a list withholds from title memory when a program using it missed memory.

use crate::backend::HostGpu;

/// A list in which a program using title memory missed memory: what
/// that program wrote is withheld from title memory and leaves the
/// copies at once; what an ordinary program wrote in the same list goes
/// back and stays in its copy (run light13: the imposter transforms in
/// the BVH builder's list); an ordinary range overlapping a withheld one
/// is withheld with it, since its copy-back would take the other's bytes
/// along.
#[test]
fn only_programs_using_title_memory_are_withheld() {
    use crate::watch::PAGE;
    let Some(host) = super::host() else {
        return; // no host GPU here
    };
    let pools = [crate::watch::tests::pool(1), crate::watch::tests::pool(1)];
    for &p in &pools {
        // SAFETY: our pool, not guarded yet.
        unsafe { ((p + 16) as *mut u8).write_volatile(0x11) };
        crate::shadow::register(p, p as u64, PAGE as u64);
    }
    let copies: Vec<_> = pools
        .iter()
        .map(|&p| crate::shadow::find(p as u64, PAGE as u64).unwrap())
        .collect();
    let list = host.new_list().unwrap();
    // (copy, start, bytes, the writer uses title memory, byte written at +0 and +16)
    let writes = [
        (0, 0, 32, false, 0x22),
        (1, 16, 16, true, 0x33),
        (1, 0, 32, false, 0x44),
    ];
    for &(k, at, len, memory, value) in &writes {
        let _writer = list.writer_uses_memory(memory);
        let (copy, address) = (copies[k].clone(), (pools[k] + at) as u64);
        copy.refresh(&list, address, len);
        copy.gpu_writes(&list, address, len, false);
        // The shader's write, after the step that keeps the range's bytes.
        list.defer_host(move || copy.write_host(address, &[value]));
    }
    list.defer_missed(|| true);
    list.close();
    host.execute(&[&list]);
    // SAFETY: bytes of our pools.
    let title = |k: usize, at: usize| unsafe { ((pools[k] + at) as *const u8).read_volatile() };
    let copy = |k: usize, at: usize| {
        copies[k].update(pools[k], PAGE);
        copies[k].read_host((pools[k] + at) as u64, 1)[0] & 0xff
    };
    assert_eq!(
        (title(0, 0), copy(0, 0)),
        (0x22, 0x22),
        "an ordinary program's write goes back and stays"
    );
    assert_eq!(
        (title(1, 16), copy(1, 16)),
        (0x11, 0x11),
        "withheld, then dropped from the copy"
    );
    assert_eq!(
        (title(1, 0), copy(1, 0)),
        (0, 0),
        "overlapping a withheld range: withheld with it"
    );
    for (&p, copy) in pools.iter().zip(copies) {
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }
}

/// `Batch` deduplicates repeat `Step::Heap` and `Step::Memory` walks across
/// lists in a submission while nothing changed, and re-runs them after
/// `title_written`, a non-aliased `Step::Copy` (`title_copied`), or a
/// hull/shadow generation change.
#[test]
fn batch_deduplicates_heap_and_memory_steps_until_title_write_or_copy() {
    let Some(host) = super::host() else {
        return;
    };
    let p_src = crate::watch::tests::pool(1);
    let p_dst = crate::watch::tests::pool(1);
    let page = crate::watch::PAGE;

    // Unit check on Batch::need_heap / need_memory / title_written / title_copied / Drop pool.
    let viewed = std::sync::Arc::new(crate::bindless::Viewed::default());
    let mut batch = super::Batch::default();
    assert!(batch.need_heap(&viewed));
    assert!(
        !batch.need_heap(&viewed),
        "repeat heap in same batch skipped"
    );
    assert!(batch.need_memory(0x1000));
    assert!(!batch.need_memory(0x1000), "repeat memory heap skipped");
    batch.title_written();
    assert!(batch.need_heap(&viewed), "re-checked after title_written");
    assert!(batch.need_memory(0x1000), "re-checked after title_written");
    assert!(!batch.need_heap(&viewed));
    assert!(!batch.need_memory(0x1000));
    // Non-aliased title_copied must also clear heaps_seen and memories_seen.
    assert!(!crate::watch::aliased(p_dst, 64));
    batch.title_copied(p_dst, 64);
    assert!(
        batch.need_heap(&viewed),
        "re-checked after non-aliased title_copied"
    );
    assert!(
        batch.need_memory(0x1000),
        "re-checked after non-aliased title_copied"
    );
    // Recycled batch buffers must start with empty seen lists.
    drop(batch);
    let mut recycled = super::Batch::take();
    assert!(recycled.need_heap(&viewed));
    assert!(recycled.need_memory(0x1000));
    drop(recycled);

    // End-to-end check: list 0 has Step::Heap then non-aliased Step::Copy into p_dst;
    // list 1 has Step::Heap and must re-check the heap and pick up the post-Copy bytes.
    let null = std::ptr::null();
    let heap_desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0];
    let mut heap = null;
    let iid = crate::object::guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    assert_eq!(
        crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
        0
    );
    let title_heap = crate::descriptor::heap(heap);
    let buf_desc: [u32; 14] = [1, 0, 0, 0, page as u32, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
    let res_iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let mut buf_obj = null;
    assert_eq!(
        crate::resource::create_at_address(
            null,
            p_dst as u64,
            buf_desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &res_iid,
            &mut buf_obj
        ),
        0
    );
    let srv: [u32; 10] = [39, 1, 0x1688, 0, 0, 0, 16, 0, 1, 0];
    crate::descriptor::create_srv(null, buf_obj, &srv, title_heap.start);
    let heap_host = title_heap.host().expect("host view heap");
    let _ = heap_host.mirror(0, title_heap.start, false);
    let dst_copy = crate::shadow::find(p_dst as u64, page as u64).expect("host copy of p_dst");

    // SAFETY: our pool allocations.
    unsafe {
        (p_src as *mut u32).write_volatile(0xCAFE_BABE);
        (p_dst as *mut u32).write_volatile(0x1111_2222);
    }
    let l0 = host.new_list().unwrap();
    let l1 = host.new_list().unwrap();
    l0.defer_heap(&heap_host.viewed);
    l0.defer_copy(p_dst as *mut u8, p_src as *const u8, 16);
    l1.defer_heap(&heap_host.viewed);
    l0.close();
    l1.close();
    host.execute(&[&l0, &l1]);
    assert_eq!(
        dst_copy.read_host(p_dst as u64, 1)[0],
        0xCAFE_BABE,
        "second list's Step::Heap refreshes bytes written by first list's non-aliased Step::Copy"
    );

    drop(dst_copy);
    crate::object::release_ref(buf_obj);
    crate::object::release_ref(heap);
    crate::watch::tests::free(p_src);
    crate::watch::tests::free(p_dst);
}
