//! The per-submission dumps of a listed frame, held until the queue's pump
//! has finished (#585). Plain std, so its tests run everywhere.
//!
//! `capture::dump_submission` is called from `Host::execute`, which the
//! queue's pump (`crate::queue`) runs while it holds the lock of the work
//! its queues hold (`HELD`) and while the thread is marked as holding the
//! submission lock (`HOLDS_SUBMISSIONS`, still set around `execute`'s tail).
//! A dump submits host lists of its own (`capture::dump_one`), so dumping
//! there meant a submission inside the one it followed, with the queue's
//! lock held: the frame with the dumps froze and every thread waited. The
//! request is recorded here instead, and `capture::dump_pending` runs it
//! once the pump has let go of its lock.

/// A submission waiting to be dumped: the frame and submission it is named
/// for, and the textures it rendered to or wrote with the pipeline that did.
pub(crate) type Request = (u64, u64, Vec<(usize, String)>);

static PENDING: std::sync::Mutex<Vec<Request>> = std::sync::Mutex::new(Vec::new());

/// Records a submission to dump, after the ones recorded before it: a
/// frame's dumps are written pass by pass, in the order its work ran.
pub(crate) fn add(frame: u64, sub: u64, targets: &[(usize, String)]) {
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((frame, sub, targets.to_vec()));
}

/// Takes what [`add`] recorded, oldest first: the caller dumps it once
/// nothing of the submission it follows is held any more.
pub(crate) fn take() -> Vec<Request> {
    std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(test)]
mod tests {
    /// One list, so one test: the others would take what this one records.
    #[test]
    fn requests_wait_in_order_and_are_taken_once() {
        super::add(7, 1, &[(0x10, "a".to_owned())]);
        super::add(7, 2, &[(0x20, "b".to_owned()), (0x21, "c".to_owned())]);
        assert_eq!(
            super::take(),
            [
                (7, 1, vec![(0x10, "a".to_owned())]),
                (7, 2, vec![(0x20, "b".to_owned()), (0x21, "c".to_owned())]),
            ],
            "a frame's dumps, in the order its submissions were recorded"
        );
        assert!(super::take().is_empty(), "each recorded once");
        super::add(8, 3, &[(0x30, "d".to_owned())]);
        assert_eq!(super::take().len(), 1, "and again after the list was taken");
    }
}
