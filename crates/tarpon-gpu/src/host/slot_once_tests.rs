//! Tests of `slot_once`: a slot is asked once until the title writes or copies.

use super::{Batch, SlotOnce, TEST_SLOT_ONCE};

fn with_mode(mode: SlotOnce, test: impl FnOnce()) {
    TEST_SLOT_ONCE.with(|m| m.set(Some(mode)));
    test();
    TEST_SLOT_ONCE.with(|m| m.set(None));
}

#[test]
fn a_slot_is_asked_once_until_the_title_writes_or_copies() {
    with_mode(SlotOnce::On, || {
        let mut batch = Batch::default();
        let (a, b) = ((0x1000, 7), (0x1000, 8));
        assert!(batch.need_slot_at(a));
        assert!(batch.need_slot_at(b), "another slot of the heap");
        assert!(!batch.need_slot_at(a), "asked again in the submission");
        assert!(
            batch.need_slot_at((0x2000, 7)),
            "the same index of another heap"
        );
        batch.title_written();
        assert!(
            batch.need_slot_at(a),
            "a title write may change what it finds"
        );
        assert!(!batch.need_slot_at(a));
        // A copy into title memory no copy holds still makes every slot due.
        let mut bytes = vec![0u8; 2 * crate::watch::PAGE];
        batch.title_copied(bytes.as_mut_ptr() as usize, 64);
        assert!(
            batch.need_slot_at(a),
            "a title copy may change what it finds"
        );
    });
}

#[test]
fn probe_and_off_ask_every_time() {
    for mode in [SlotOnce::Probe, SlotOnce::Off] {
        with_mode(mode, || {
            let mut batch = Batch::default();
            assert!(batch.need_slot_at((0x1000, 1)));
            assert!(batch.need_slot_at((0x1000, 1)), "{mode:?} asks again");
        });
    }
}
