//! A real pagefile section remapped between two host GPU copies.
use super::*;
use std::sync::{Mutex, mpsc};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, UnmapViewOfFile,
    UnmapViewOfFile2, VirtualAlloc2, VirtualFree,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const PAGE: usize = crate::watch::PAGE;
const GPU_WRITE: u32 = 0xab12_6e59;
const NEW_PAGE: u32 = 0xd731_43c8;
const TIMEOUT: Duration = Duration::from_secs(10);

struct Views {
    section: usize,
    source: usize,
    destination: usize,
}

fn map_page(section: HANDLE, destination: usize, offset: usize) -> bool {
    // SAFETY: the section covers the requested page, and the destination is
    // a free placeholder owned by this test.
    let view = unsafe {
        MapViewOfFile3(
            section,
            GetCurrentProcess(),
            destination as *const _,
            offset as u64,
            PAGE,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    view.Value as usize == destination
}

fn forget_view(destination: usize) -> bool {
    let _unmapping = crate::watch::title_memory_unmapping(destination, PAGE);
    // SAFETY: destination is a view of this test's section.
    (unsafe {
        UnmapViewOfFile2(
            GetCurrentProcess(),
            MEMORY_MAPPED_VIEW_ADDRESS {
                Value: destination as *mut _,
            },
            MEM_PRESERVE_PLACEHOLDER,
        )
    }) != 0
}

impl Views {
    fn new() -> Self {
        // SAFETY: an anonymous two-page section and a free placeholder.
        let (section, source, destination) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null(), "create test pagefile section");
            let source = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize;
            let destination = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            (section, source, destination)
        };
        assert_ne!(source, 0, "map test source");
        assert_ne!(destination, 0, "reserve test destination");
        assert!(map_page(section, destination, 0), "map old page");
        crate::watch::title_memory_aliased(destination, &[source]);
        // SAFETY: both pages are mapped and no GPU work has been queued.
        unsafe { ((source + PAGE) as *mut u32).write(NEW_PAGE) };
        Self {
            section: section as usize,
            source,
            destination,
        }
    }
}

impl Drop for Views {
    fn drop(&mut self) {
        let _ = forget_view(self.destination);
        let _unmapping = crate::watch::title_memory_unmapping(self.source, 2 * PAGE);
        // SAFETY: this test owns the placeholder, source view and section.
        unsafe {
            VirtualFree(self.destination as *mut _, 0, MEM_RELEASE);
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.source as *mut _,
            });
            CloseHandle(self.section as HANDLE);
        }
    }
}

struct Mapping {
    views: Arc<Views>,
    entered: mpsc::Sender<(u64, u32)>,
    resume: mpsc::Receiver<()>,
}

static MAPPING: Mutex<Option<Mapping>> = Mutex::new(None);

pub(super) fn remap(to: u64, from: u64, len: u64, fence: This) -> Option<bool> {
    let mapping = {
        let mut pending = MAPPING.lock().unwrap();
        let matching = pending
            .as_ref()
            .is_some_and(|mapping| mapping.views.destination == to as usize);
        matching.then(|| pending.take().unwrap())
    }?;
    let (to, from) = (to as usize, from as usize);
    if from != mapping.views.source + PAGE || len != PAGE as u64 {
        return Some(false);
    }
    // SAFETY: the old view is mapped and the earlier GPU write should have landed.
    let old = unsafe { (to as *const u32).read_volatile() };
    if mapping
        .entered
        .send((crate::fence::value(fence), old))
        .is_err()
        || mapping.resume.recv_timeout(TIMEOUT).is_err()
        || !forget_view(to)
        || !map_page(mapping.views.section as HANDLE, to, PAGE)
    {
        return Some(false);
    }
    crate::watch::title_memory_remapped(to, PAGE);
    crate::watch::title_memory_aliased(to, &[from]);
    Some(true)
}

fn map_between_copies(host: &Host, queued: bool, async_submit: bool) -> (u64, u32, u64, u32) {
    let views = Arc::new(Views::new());
    let address = views.destination as u64;
    let shadow = crate::shadow::find(address, PAGE as u64).expect("mapped title shadow");
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("readback");
    let (q, fence) = make_queue_and_fence();
    let (gate_queue, gate) = make_queue_and_fence();
    let (write_alloc, write) = make_title_list();
    let (read_alloc, read) = make_title_list();

    let (src, src_ptr) = host.upload_buffer(64).expect("upload");
    // SAFETY: the upload buffer is mapped and not in use.
    unsafe { src_ptr.cast::<u32>().write(GPU_WRITE) };
    let writer = crate::list::host_list(write).expect("write list");
    writer.copy_buffer(&shadow.buffer, shadow.offset(address), &src, 0, 4);
    writer.keep(&src);
    shadow.gpu_writes(writer, address, 4, false);
    close_title_list(write);
    queue_execute(q, &[write]);
    queue_signal(q, fence, 1);

    if queued {
        assert_eq!(crate::queue::wait_for_test(q, gate, 1), S_OK);
    } else {
        crate::queue::drain_submit(crate::queue::Why::Sync);
        assert_eq!(crate::fence::value(fence), 1);
    }

    let (entered, wait_entered) = mpsc::channel();
    let (resume, wait_resume) = mpsc::channel();
    MAPPING_FENCE.store(fence as usize, Ordering::Release);
    *MAPPING.lock().unwrap() = Some(Mapping {
        views: views.clone(),
        entered,
        resume: wait_resume,
    });

    let schedule = {
        let queue = q as usize;
        let source = views.source as u64;
        move || crate::queue::map_pages_for_test(queue as This, address, 0, 1, 1, source)
    };
    let (prior, old, during) = std::thread::scope(|scope| {
        let mapping_thread = if queued {
            assert_eq!(schedule(), S_OK);
            crate::fence::set(gate, 1);
            scope.spawn(|| crate::queue::pump_held(crate::queue::Why::Fence))
        } else {
            scope.spawn(move || assert_eq!(schedule(), S_OK))
        };
        let (prior, old) = wait_entered
            .recv_timeout(TIMEOUT)
            .expect("mapper did not start");
        let signalling_thread = if async_submit {
            queue_signal(q, fence, 2);
            None
        } else {
            // Flight-1 without the worker pumps from Signal and waits for
            // the mapper's drain lock. Observe whether it enqueued or set
            // the fence before trying to take that lock.
            let (queue, signal) = (q as usize, fence as usize);
            let thread = scope.spawn(move || queue_signal(queue as This, signal as This, 2));
            let start = Instant::now();
            while crate::fence::value(fence) == 1 && !crate::queue::pending_operation_for_test(q) {
                assert!(start.elapsed() < TIMEOUT, "Signal did not reach the queue");
                std::thread::sleep(Duration::from_millis(1));
            }
            Some(thread)
        };
        let during = crate::fence::value(fence);
        resume.send(()).expect("resume mapper");
        mapping_thread.join().unwrap();
        if let Some(thread) = signalling_thread {
            thread.join().unwrap();
        }
        (prior, old, during)
    });

    let reader = crate::list::host_list(read).expect("read list");
    shadow.refresh(reader, address, 64);
    reader.copy_buffer(&out, 0, &shadow.buffer, shadow.offset(address), 4);
    reader.keep(&out);
    close_title_list(read);
    queue_execute(q, &[read]);
    queue_signal(q, fence, 3);
    assert!(
        wait_fence(fence, 3, TIMEOUT),
        "readback fence did not complete"
    );
    crate::queue::drain_submit(crate::queue::Why::Sync);
    // SAFETY: the GPU copy has completed and the output is mapped.
    let pixel = unsafe { out_ptr.cast::<u32>().read_volatile() };
    for object in [
        read,
        read_alloc,
        write,
        write_alloc,
        fence,
        gate,
        gate_queue,
        q,
    ] {
        crate::object::release_ref(object);
    }
    (prior, old, during, pixel)
}

#[test]
fn mapping_completes_before_its_queue_can_signal() {
    const CHILD: &str = "MANGROVE_TEST_MAPPING_MODE";
    let Some(mode) = std::env::var_os(CHILD) else {
        // Isolate process-global queue modes and the runtime mapper from other tests.
        for (mode, coalesce) in [("async", "0"), ("async-flight", "1"), ("flight", "1")] {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    concat!(
                        module_path!(),
                        "::mapping_completes_before_its_queue_can_signal"
                    )
                    .strip_prefix("mangrove_gpu::")
                    .unwrap(),
                    "--nocapture",
                ])
                .env(CHILD, mode)
                .env("MANGROVE_COALESCE_PIECES", coalesce)
                .output()
                .expect("run mapping test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "mapping child mode={mode}: {stdout}{stderr}"
            );
            print!("{stdout}{stderr}");
        }
        return;
    };
    let Some(host) = host() else {
        assert!(
            std::env::var_os("MANGROVE_REQUIRE_GPU_TESTS").is_none(),
            "D3D12 device required for ordered page-mapping readback"
        );
        eprintln!("skipped: no D3D12 device for ordered page-mapping readback");
        return;
    };
    let async_submit = mode != "flight";
    let _mode = ModeGuard::new(mode != "async", async_submit);
    crate::resource::use_page_mapper(recording_mapper);

    let expected = (1, GPU_WRITE, 1, NEW_PAGE);
    let results = [false, true].map(|queued| {
        let result = map_between_copies(host, queued, async_submit);
        eprintln!(
            "{mode:?}/{queued}: prior fence {}, old word {:#010x}, fence during map {}, GPU readback {:#010x}",
            result.0, result.1, result.2, result.3
        );
        result
    });
    assert_eq!(results, [expected; 2], "idle and queued mappings");
}
