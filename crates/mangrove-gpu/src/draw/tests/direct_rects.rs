//! Direct title memory (`MANGROVE_DIRECT_MEMORY=1`): rectangles expanded on
//! the CPU from vertices a title copy on the GPU wrote earlier in the list
//! would read them at submission, before that copy ran; the draw asks to be
//! recorded into the title list's next segment, which is prepared as one
//! holding a CPU title copy, once the segment before it ran.
use super::*;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

#[test]
fn rectangles_from_vertices_a_gpu_copy_wrote_ask_for_the_next_segment() {
    let Some(host) = crate::host::host() else {
        return;
    };
    crate::direct::TEST_DIRECT.with(|c| c.set(Some(true)));
    if !crate::direct::enabled() {
        crate::direct::TEST_DIRECT.with(|c| c.set(None));
        eprintln!("no direct title memory on this host (Rosetta and reserved buffers): skipped");
        return;
    }
    let len = 2 * crate::watch::PAGE;
    // SAFETY: a fresh read-write allocation of ours.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    assert!(crate::direct::back(at, len), "backed by GPU heaps");
    let (vertices, source) = (at + 0x100, at + crate::watch::PAGE);
    let mut state = State::default();
    state.topology = RECTANGLES;
    state.vertex[1] = VertexView {
        address: vertices as u64,
        size: 6 * 16,
        stride: 16,
    };
    let list = host.new_list().unwrap();
    assert!(
        !state.rects_after_gpu_copy(&list, 6, 0),
        "nothing copied on the GPU yet"
    );
    assert!(
        list.gpu_title_copy(vertices + 3 * 16, source, 16, false),
        "into direct memory: on the GPU"
    );
    assert!(
        state.rects_after_gpu_copy(&list, 6, 0),
        "the second rectangle's first vertex"
    );
    assert!(
        !state.rects_after_gpu_copy(&list, 3, 0),
        "the first rectangle only"
    );
    state.topology = 4;
    assert!(
        !state.rects_after_gpu_copy(&list, 6, 0),
        "triangles: drawn as they are"
    );
    state.topology = RECTANGLES;
    // Asked once, taken once.
    state.draw(&list, 6, 1, 0, 0);
    assert!(list.take_rects_cut());
    assert!(!list.take_rects_cut());
    // The segment it goes to orders as one with a CPU title copy.
    let next = host.new_list().unwrap();
    assert!(!next.copy_ordering().0);
    next.order_as_title_copy();
    assert!(next.copy_ordering().0);
    assert!(
        !state.rects_after_gpu_copy(&next, 6, 0),
        "nothing copied on the GPU in it"
    );
    list.close();
    next.close();
    drop((list, next));
    crate::direct::released(at, 0);
    // SAFETY: ours.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    crate::direct::TEST_DIRECT.with(|c| c.set(None));
}
