//! A title queue's `Wait` for a fence that another queue signals behind a
//! flight in the air (`MANGROVE_LATE_FENCE=1`): met by the queued signal, the
//! waiting queue's work goes to the host queue behind that flight and reads
//! what the flight wrote; a wait no queued signal meets still holds the
//! work until the fence reaches its value, as without the switch.
use super::*;

/// What the signalling queue's work writes, and its reader reads back.
const WRITTEN: u32 = 0x1a7e_f3c5;

/// Two title queues and their fences, and the buffers between them: `mid`,
/// which the signalling queue's flight writes, and `out`, into which the
/// waiting queue's list copies it.
struct Queues {
    qa: This,
    fa: This,
    qb: This,
    fb: This,
    mid: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    out: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    out_ptr: *mut u8,
}

impl Queues {
    fn new(host: &Host) -> Self {
        let (qa, fa) = make_queue_and_fence();
        let (qb, fb) = make_queue_and_fence();
        let mid = host.default_buffer(64).expect("a buffer the GPU writes");
        let (out, out_ptr) = host.mapped_buffer(64, true).expect("a readback buffer");
        Self {
            qa,
            fa,
            qb,
            fb,
            mid,
            out,
            out_ptr,
        }
    }

    /// The signalling queue's work, held in the air (the landing thread is
    /// paused), and its Signal of `fa` to 1 queued behind it: whether it is.
    fn write_in_the_air(&self, host: &Host) -> bool {
        let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe { src_ptr.cast::<u32>().write_volatile(WRITTEN) };
        let seg = Arc::new(host.new_list().expect("host list"));
        seg.copy_buffer(&self.mid, 0, &src, 0, 4);
        seg.keep(&src);
        seg.keep(&self.mid);
        seg.close();
        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        host.execute_flight1(vec![seg], vec![]);
        // The queue holds nothing: its Signal goes behind the flight.
        queue_signal(self.qa, self.fa, 1);
        flights_in_air(host) == 1
            && crate::fence::value(self.fa) == 0
            && host.queued_signal(self.fa as usize) == Some(1)
    }

    /// The waiting queue: a Wait for `value` of `fa`, then a title list
    /// that copies `mid` into `out`, then its Signal of `fb` to 1.
    fn wait_and_read(&self, value: u64) {
        assert_eq!(crate::queue::wait_for_test(self.qb, self.fa, value), S_OK);
        let (_alloc, list) = make_title_list();
        let host_list = crate::list::host_list(list).expect("host list");
        host_list.copy_buffer(&self.out, 0, &self.mid, 0, 4);
        host_list.keep(&self.mid);
        host_list.keep(&self.out);
        close_title_list(list);
        queue_execute(self.qb, &[list]);
        queue_signal(self.qb, self.fb, 1);
    }

    /// Whether the waiting queue still holds its work back.
    fn held(&self) -> bool {
        crate::queue::pending_operation_for_test(self.qb)
    }

    /// Lets the flights land, waits for the waiting queue's fence and checks
    /// that its list ran after the signalling queue's work and read it.
    fn read_after_the_write(&self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        assert!(
            wait_fence(self.fb, 1, Duration::from_secs(5)),
            "the waiting queue's work did not run"
        );
        assert!(
            crate::fence::value(self.fa) >= 1,
            "the waiting queue completed before its fence"
        );
        // SAFETY: the reader's flight has landed.
        let read = unsafe { self.out_ptr.cast::<u32>().read_volatile() };
        assert_eq!(
            read, WRITTEN,
            "the waiting queue read before the signalling queue's write"
        );
    }
}

/// With the switch, a Wait met by a signal queued behind a flight in the
/// air lets its queue's work go to the host GPU at once, behind that flight
/// (prepared behind it, two in flight), before the flight has landed and
/// moved the fence. The host queue is held on the GPU behind a gate until
/// both are in it, so the reader reads `mid` only if the host queue runs
/// it after the writer.
#[test]
fn a_wait_met_by_a_queued_signal_goes_behind_it_and_reads_the_write() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ahead(true, false, true);
    with_late_fence(true, || until_taken(|| behind_once(host)));
}

fn behind_once(host: &Host) -> bool {
    // The frame's eviction pass is done: it would land the flight first.
    crate::resource::evict_unused();
    let q = Queues::new(host);
    let mut gate = Gate::hold(host);
    let in_air = q.write_in_the_air(host);
    q.wait_and_read(1);
    let behind = !q.held()
        && flights_in_air(host) == 2
        && crate::fence::value(q.fa) == 0
        && crate::fence::value(q.fb) == 0;
    gate.open();
    q.read_after_the_write();
    in_air && behind
}

/// A Wait the queued signals do not meet still holds its queue's work until
/// the fence reaches its value: with the switch, a Wait for more than the
/// signal queued behind the flight; without it, or with a second host queue
/// (`MANGROVE_ASYNC_COMPUTE=1`), a Wait the queued signal would meet. The
/// work runs once the fence is there, and reads the write.
#[test]
fn a_wait_whose_signal_is_not_queued_still_waits() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ahead(true, false, true);

    // With the switch: the flight's signal sets 1, the queue waits for 2.
    with_late_fence(true, || {
        let q = Queues::new(host);
        assert!(
            q.write_in_the_air(host),
            "the writer's flight landed at once"
        );
        q.wait_and_read(2);
        assert!(
            q.held(),
            "a wait for more than the queued signal let its work go"
        );
        assert_eq!(flights_in_air(host), 1);
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        assert!(
            wait_fence(q.fa, 1, Duration::from_secs(5)),
            "the writer's flight did not land"
        );
        assert!(q.held(), "a wait for 2 let its work go at 1");
        assert_eq!(crate::fence::value(q.fb), 0);
        // Nothing in the air: the Signal sets the fence and lets it go.
        queue_signal(q.qa, q.fa, 2);
        q.read_after_the_write();
    });

    // Without the switch, and with it under a second host queue: the
    // queued signal meets the wait, which holds until the flight landed.
    for (late, second_queue) in [(false, false), (true, true)] {
        with_late_fence(late, || {
            crate::host::with_async_compute(second_queue, || {
                let q = Queues::new(host);
                assert!(
                    q.write_in_the_air(host),
                    "the writer's flight landed at once"
                );
                q.wait_and_read(1);
                assert!(
                    q.held(),
                    "the work went ahead of the landing (late fence {late}, second host queue {second_queue})"
                );
                assert_eq!(flights_in_air(host), 1);
                q.read_after_the_write();
            });
        });
    }
}
