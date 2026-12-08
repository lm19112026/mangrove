//! The title's threads on the fast cores (`MANGROVE_TITLE_PRIORITY=n`, D5
//! step 3): a title thread below the floor runs at it, the first time it
//! enters our code.
//!
//! Wine maps a Windows priority to a Mach precedence and a latency/
//! throughput tier (`title-sync.md` §4): under load a NORMAL thread runs at
//! the Performance cores' speed, a HIGHEST one keeps the fastest cores'
//! speed. The pthread QoS classes are not the lever, and Wine cannot set
//! them from the PE side. The title's busiest workers — the recording
//! threads, ~300 ms a frame in our command lists — run at NORMAL, the
//! title's lowest priority after Bink's; title-main and the presenting
//! thread are TIME_CRITICAL and the job threads HIGHEST already.
//!
//! A thread is raised the first time it enters one of our vtable calls
//! ([`crate::title_split::enter`], [`crate::title_split::presented`] and the
//! queue's `execute`). Threads of ours (named `mangrove`/`dstorage`) are
//! left as we set them (D3 step 6 places them), threads at or above the
//! floor stay as the title set them, and background-mode threads are left
//! alone. At most as many threads are raised as the Mac has cores of its
//! fastest level ([`crate::darwin::Layout::top`]): the rest keep the title's
//! priority, so the busy threads that need performance cores stay at most
//! that many (the B-run lesson: 13 raised threads ran 130 ms instead of
//! 111). The raise counts since the start: the threads raised in a frame's
//! first moments are the ones the frame waits for; a thread the title
//! creates later finds the budget spent and keeps its priority.
//!
//! The title's own `SetThreadPriority` calls are not bound here: a thread
//! the title re-sets below the floor mid-run stays there (the metal-safe
//! lineage's `waits.rs` binding raises those too).
//!
//! `MANGROVE_TITLE_PRIORITY=n` (-2..=15, off by default): `2` (HIGHEST) is
//! the measured fix (`title-sync.md` §4: the recording threads keep
//! Super-core speed under load). The frame line counts the threads raised
//! per frame ([`line`]).
#![allow(dead_code)]

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// `GetThreadPriority` of a thread in background mode: a mode, not a level.
const BACKGROUND: i32 = 0x7fff_ffff;

/// The test override of the floor ([`floor`]): `UNSET` reads the
/// environment, `OFF` switches off, any other value is the floor itself.
#[cfg(test)]
static TEST_FLOOR: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(UNSET);
#[cfg(test)]
const UNSET: i32 = i32::MIN;
#[cfg(test)]
const OFF: i32 = i32::MIN + 1;

/// `MANGROVE_TITLE_PRIORITY` (-2..=15): the least priority the title's
/// threads run at; `None` without the switch.
fn floor() -> Option<i32> {
    #[cfg(test)]
    match TEST_FLOOR.load(std::sync::atomic::Ordering::Acquire) {
        UNSET => {}
        OFF => return None,
        floor => return (-2..=15).contains(&floor).then_some(floor),
    }
    static FLOOR: OnceLock<Option<i32>> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("MANGROVE_TITLE_PRIORITY")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|p| (-2..=15).contains(p))
    })
}

/// How many threads are raised at most: the Mac's cores of its fastest
/// level, else no limit.
fn budget() -> usize {
    crate::darwin::layout().map_or(usize::MAX, |layout| layout.top() as usize)
}

/// The threads raised so far: their id, the priority before and after.
static RAISED: Mutex<Vec<(u32, i32, i32)>> = Mutex::new(Vec::new());

/// The threads raised since the start, and this frame.
static TOTAL: AtomicU64 = AtomicU64::new(0);
static THIS_FRAME: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Whether this thread entered our code already (raised or not).
    static SEEN: Cell<bool> = const { Cell::new(false) };
    /// Whether this thread presented already.
    static PRESENT_SEEN: Cell<bool> = const { Cell::new(false) };
}

/// A title thread enters one of our vtable calls: the first time, it is
/// raised to [`floor`] when it is below it and the budget of raised threads
/// is not spent. Threads of ours are left as we set them.
#[inline]
pub(crate) fn seen() {
    // Named by its start address where `MANGROVE_THREAD_NAMES=1`.
    crate::thread_census::seen();
    let floor = floor();
    let qos = crate::thread_qos::enabled();
    if floor.is_none() && !qos {
        return;
    }
    SEEN.with(|seen| {
        if seen.get() {
            return;
        }
        seen.set(true);
        let name = std::thread::current().name().map(str::to_owned);
        let role = if name.as_deref() == Some("title-main") {
            Role::Main
        } else {
            Role::Other
        };
        let start = crate::thread_census::current_start();
        // `MANGROVE_THREAD_QOS` names this thread or its role: its class.
        if qos && qos_class(role, start) {
            return;
        }
        if let Some(floor) = floor
            && let Some(target) = roles().target(floor, role, start)
        {
            raise(target);
        }
    });
}

/// Sets the class `MANGROVE_THREAD_QOS` names for a thread of `role` that
/// started at `start`, as the Windows priority Wine maps it to. True where
/// the value names the thread or its role (`keep` too): the floor does not
/// then apply to it.
fn qos_class(role: Role, start: u64) -> bool {
    let Some(class) = crate::thread_qos::spec().target(role, start) else {
        return false;
    };
    if crate::title_split::ours(std::thread::current().name()) {
        return true;
    }
    if let Some(class) = class {
        set_priority(class.priority(), class.name(), role, start);
    }
    true
}

/// The calling thread to `priority` whatever the floor and the budget say,
/// noted as raised (so that [`restore`] can undo it), and logged once.
fn set_priority(priority: i32, class: &str, role: Role, start: u64) {
    #[cfg(not(windows))]
    let _ = (priority, class, role, start);
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority,
        };
        // SAFETY: the calling thread's own priority and id; the handle is
        // the calling thread's pseudo-handle.
        unsafe {
            let handle = GetCurrentThread();
            let now = GetThreadPriority(handle);
            // Background mode is a mode, not a level: left as it is.
            if now == BACKGROUND || now == priority {
                return;
            }
            if SetThreadPriority(handle, priority) != 0 {
                let mut raised = RAISED.lock().unwrap_or_else(|e| e.into_inner());
                // The first priority of this thread is the one to go back to.
                if !raised.iter().any(|&(t, _, _)| t == GetCurrentThreadId()) {
                    raised.push((GetCurrentThreadId(), now, priority));
                }
                TOTAL.fetch_add(1, Relaxed);
                THIS_FRAME.fetch_add(1, Relaxed);
                tracing::info!(
                    "MANGROVE_THREAD_QOS: title thread {} ({role:?}, start {start:#x}) set to {class} (priority {now} -> {priority})",
                    crate::thread_census::current_name()
                );
            }
        }
    }
}

/// The title thread presents (`title_split::presented`): the first time, the
/// presenting role's setting applies to it (`MANGROVE_TITLE_PRIORITY_ROLES`).
/// A thread raised as another role goes back to its priority where the
/// presenting role keeps it.
#[inline]
pub(crate) fn presenting() {
    let floor = floor();
    let qos = crate::thread_qos::enabled();
    if floor.is_none() && !qos {
        return;
    }
    PRESENT_SEEN.with(|seen| {
        if seen.get() {
            return;
        }
        seen.set(true);
        let start = crate::thread_census::current_start();
        // The presenting role's class, if `MANGROVE_THREAD_QOS` names it
        // (or this thread): over what it got as another role.
        if qos
            && crate::thread_qos::spec()
                .target(Role::Present, start)
                .is_some()
        {
            restore();
            qos_class(Role::Present, start);
            return;
        }
        let Some(floor) = floor else {
            return;
        };
        let spec = roles();
        match spec.target(floor, Role::Present, start) {
            Some(target) => raise(target),
            None => restore(),
        }
    });
}

/// What a title thread is, for the promotion
/// (`MANGROVE_TITLE_PRIORITY_ROLES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// `title-main`, the title's first thread.
    Main,
    /// The thread that calls Present.
    Present,
    /// Every other title thread that enters our code (the recording
    /// threads, the job threads).
    Other,
}

/// What `MANGROVE_TITLE_PRIORITY_ROLES` says: per role, and per thread by
/// its start address, either `keep` (None: the title's priority stays) or a
/// priority. A role or thread not named gets the floor.
///
/// The value is a list: `main=keep,present=keep,other=2,@7ff61234=keep`.
/// The first promotion of a title's main thread to the fastest class
/// slowed or stalled the world loading on another project's M5 Pro
/// (`native-host-platform.md`): promote one role, or one thread, at a time
/// and measure after each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Roles {
    roles: Vec<(Role, Option<i32>)>,
    threads: Vec<(u64, Option<i32>)>,
}

impl Roles {
    /// The list's entries; an entry that does not parse is skipped.
    pub(crate) fn parse(text: &str) -> Roles {
        let mut r = Roles::default();
        for entry in text.split(',') {
            let Some((key, value)) = entry.split_once('=') else {
                continue;
            };
            let value = match value.trim() {
                "keep" => None,
                v => match v.parse::<i32>() {
                    Ok(p) if (-2..=15).contains(&p) => Some(p),
                    _ => continue,
                },
            };
            match key.trim() {
                "main" => r.roles.push((Role::Main, value)),
                "present" => r.roles.push((Role::Present, value)),
                "other" => r.roles.push((Role::Other, value)),
                k => {
                    if let Some(hex) = k.strip_prefix('@')
                        && let Ok(start) = u64::from_str_radix(hex.trim_start_matches("0x"), 16)
                    {
                        r.threads.push((start, value));
                    }
                }
            }
        }
        r
    }

    /// The priority a thread of `role` that started at `start` is raised
    /// to: its own entry, else its role's, else `floor`; None keeps it.
    pub(crate) fn target(&self, floor: i32, role: Role, start: u64) -> Option<i32> {
        if let Some(&(_, v)) = self.threads.iter().find(|(s, _)| *s == start && start != 0) {
            return v;
        }
        match self.roles.iter().find(|(r, _)| *r == role) {
            Some(&(_, v)) => v,
            None => Some(floor),
        }
    }
}

/// The roles' settings (`MANGROVE_TITLE_PRIORITY_ROLES`), read once.
fn roles() -> &'static Roles {
    #[cfg(test)]
    if let Some(r) = TEST_ROLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        // Leaked: a test's own settings live for the process.
        return Box::leak(Box::new(r.clone()));
    }
    static ROLES: OnceLock<Roles> = OnceLock::new();
    ROLES.get_or_init(|| {
        std::env::var("MANGROVE_TITLE_PRIORITY_ROLES")
            .map(|v| Roles::parse(&v))
            .unwrap_or_default()
    })
}

#[cfg(test)]
static TEST_ROLES: Mutex<Option<Roles>> = Mutex::new(None);

/// This thread, raised as another role, goes back to the priority it had.
fn restore() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, SetThreadPriority,
        };
        let mut raised = RAISED.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the calling thread's own priority and id.
        unsafe {
            let me = GetCurrentThreadId();
            if let Some(i) = raised.iter().position(|&(t, _, _)| t == me) {
                let (_, before, _) = raised.remove(i);
                SetThreadPriority(GetCurrentThread(), before);
            }
        }
    }
}

/// Whether a thread at `now` is raised to `floor`: below it, not in
/// background mode, and with the budget of raised threads not spent.
fn raises(now: i32, floor: i32, raised: usize, budget: usize) -> bool {
    now < floor && now != BACKGROUND && raised < budget
}

fn raise(floor: i32) {
    if crate::title_split::ours(std::thread::current().name()) {
        return;
    }
    #[cfg(not(windows))]
    let _ = floor;
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority,
        };
        // SAFETY: the calling thread's own priority and id; the handle is
        // the calling thread's pseudo-handle.
        unsafe {
            let handle = GetCurrentThread();
            let now = GetThreadPriority(handle);
            let mut raised = RAISED.lock().unwrap_or_else(|e| e.into_inner());
            if !raises(now, floor, raised.len(), budget()) {
                return;
            }
            if SetThreadPriority(handle, floor) != 0 {
                raised.push((GetCurrentThreadId(), now, floor));
                TOTAL.fetch_add(1, Relaxed);
                THIS_FRAME.fetch_add(1, Relaxed);
            }
        }
    }
}

/// The frame line: the title threads raised to the floor this frame and
/// since the start; none without the switch.
pub(crate) fn line(frames: f64) -> Option<String> {
    let floor = floor()?;
    let per = THIS_FRAME.swap(0, Relaxed) as f64 / frames.max(f64::MIN_POSITIVE);
    let total = TOTAL.load(Relaxed);
    let budget = match crate::darwin::layout() {
        Some(layout) => format!("{} threads, the Mac's fastest cores", layout.top()),
        None => "no limit (no layout known)".to_owned(),
    };
    Some(format!(
        "title threads raised to priority {floor} per frame {per:.1}: {total} \
         since the start, at most {budget}; threads at or above the floor stay \
         as the title set them"
    ))
}

#[cfg(all(test, windows))]
pub(crate) fn with_floor<R>(floor: i32, f: impl FnOnce() -> R) -> R {
    struct Restore(i32);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_FLOOR.store(self.0, std::sync::atomic::Ordering::Release);
        }
    }
    let prev = TEST_FLOOR.swap(floor, std::sync::atomic::Ordering::AcqRel);
    let _restore = Restore(prev);
    f()
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    /// A floor that is off (`with_floor` takes any value outside -2..=15).
    const OFF_FLOOR: i32 = 99;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_NORMAL,
    };

    /// The tests share the floor guard, the raise notes and the threads'
    /// priorities; one at a time.
    fn locked() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// This thread at `priority`, not seen yet; the notes and the frame
    /// counter cleared.
    fn reset_thread(priority: i32) {
        // SAFETY: the calling thread's own priority.
        unsafe {
            assert_ne!(SetThreadPriority(GetCurrentThread(), priority), 0);
        }
        SEEN.with(|seen| seen.set(false));
        RAISED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        TOTAL.store(0, Relaxed);
        THIS_FRAME.store(0, Relaxed);
    }

    fn this_priority() -> i32 {
        // SAFETY: the calling thread's own priority.
        unsafe { GetThreadPriority(GetCurrentThread()) }
    }

    #[test]
    fn a_title_thread_below_the_floor_is_raised_the_first_time_it_enters() {
        let _lock = locked();
        with_floor(2, || {
            let _t = std::thread::Builder::new()
                .spawn(|| {
                    reset_thread(THREAD_PRIORITY_NORMAL);
                    seen();
                    assert_eq!(
                        this_priority(),
                        2,
                        "the first entry into our code raises the thread to the floor"
                    );
                    // The second entry finds the thread at the floor: nothing.
                    SEEN.with(|seen| seen.set(false));
                    seen();
                    assert_eq!(this_priority(), 2);
                })
                .expect("a thread");
            _t.join().expect("the thread");
        });
        let notes = RAISED.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(
            notes.len(),
            1,
            "one raise noted, the second entry finds the thread at the floor: {notes:?}"
        );
        assert!(
            notes.iter().all(|&(_, from, to)| from == 0 && to == 2),
            "NORMAL to the floor: {notes:?}"
        );
    }

    #[test]
    fn a_thread_at_or_above_the_floor_is_left_alone() {
        let _lock = locked();
        reset_thread(2);
        with_floor(2, || {
            seen();
            assert_eq!(this_priority(), 2, "HIGHEST is at the floor already");
        });
        reset_thread(15);
        with_floor(2, || {
            seen();
            assert_eq!(
                this_priority(),
                15,
                "TIME_CRITICAL stays as the title set it"
            );
        });
        assert!(
            RAISED.lock().unwrap_or_else(|e| e.into_inner()).is_empty(),
            "nothing noted for a thread at or above the floor"
        );
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn the_decision_leaves_background_mode_threads_alone() {
        // This Wine never reports the background mode through
        // GetThreadPriority (SetThreadPriority refuses it), so the mode's
        // keep-aside is the decision's own.
        assert!(
            raises(THREAD_PRIORITY_NORMAL, 2, 0, 6),
            "below the floor, room left"
        );
        assert!(!raises(BACKGROUND, 2, 0, 6), "a mode, not a level");
        assert!(!raises(2, 2, 0, 6), "at the floor already");
        assert!(!raises(15, 2, 0, 6), "above the floor");
        assert!(
            !raises(THREAD_PRIORITY_NORMAL, 2, 6, 6),
            "the budget is spent"
        );
    }

    #[test]
    fn the_budget_of_fastest_cores_caps_the_raised_threads() {
        let _lock = locked();
        let Some(layout) = crate::darwin::layout() else {
            // No layout known: the budget is unlimited, the thread is raised.
            reset_thread(THREAD_PRIORITY_NORMAL);
            with_floor(2, seen);
            assert_eq!(this_priority(), 2);
            reset_thread(THREAD_PRIORITY_NORMAL);
            return;
        };
        let cap = layout.top() as usize;
        assert!(cap > 0, "the Mac's cores of its fastest level");
        reset_thread(THREAD_PRIORITY_NORMAL);
        // The budget spent: this thread keeps the title's priority.
        RAISED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend((0..cap).map(|i| (i as u32, 0, 2)));
        with_floor(2, seen);
        assert_eq!(
            this_priority(),
            THREAD_PRIORITY_NORMAL,
            "the budget is spent"
        );
        // Room again: it is raised.
        reset_thread(THREAD_PRIORITY_NORMAL);
        with_floor(2, seen);
        assert_eq!(
            this_priority(),
            2,
            "with the budget free the thread is raised"
        );
    }

    #[test]
    fn a_thread_of_ours_is_left_as_we_set_it() {
        let _lock = locked();
        with_floor(2, || {
            let _t = std::thread::Builder::new()
                .name("mangrove-title-priority-test".to_owned())
                .spawn(|| {
                    reset_thread(THREAD_PRIORITY_NORMAL);
                    seen();
                    assert_eq!(
                        this_priority(),
                        THREAD_PRIORITY_NORMAL,
                        "our threads wait for D3 step 6, not for this"
                    );
                })
                .expect("a thread");
            _t.join().expect("the thread");
        });
        assert!(
            RAISED.lock().unwrap_or_else(|e| e.into_inner()).is_empty(),
            "our threads are not noted"
        );
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn the_frame_line_counts_the_raised_threads() {
        let _lock = locked();
        assert!(line(1.0).is_none(), "no line without the switch");
        reset_thread(THREAD_PRIORITY_NORMAL);
        with_floor(2, || {
            seen();
            let report = line(1.0).expect("a line with the switch on");
            assert!(
                report.contains("title threads raised to priority 2 per frame 1.0"),
                "{report}"
            );
            assert!(report.contains("1 since the start"), "{report}");
            assert!(
                line(1.0).unwrap().contains("per frame 0.0"),
                "swap per frame"
            );
        });
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn roles_and_single_threads_are_set_one_at_a_time() {
        let r =
            Roles::parse("main=keep,present=keep,other=5,@7ff61234=keep,@0xabc=9,bad,x=1,main2=3");
        // The roles' own entries.
        assert_eq!(r.target(2, Role::Main, 0x1), None);
        assert_eq!(r.target(2, Role::Present, 0x1), None);
        assert_eq!(r.target(2, Role::Other, 0x1), Some(5));
        // A thread's own entry beats its role's.
        assert_eq!(r.target(2, Role::Other, 0x7ff6_1234), None);
        assert_eq!(r.target(2, Role::Main, 0xabc), Some(9));
        // No entry for a role: the floor; no start known: no thread match.
        let only_main = Roles::parse("main=keep");
        assert_eq!(only_main.target(2, Role::Other, 0), Some(2));
        assert_eq!(Roles::parse("@0=9").target(2, Role::Other, 0), Some(2));
        // Out of range or unreadable values are skipped.
        assert_eq!(Roles::parse("other=99").target(2, Role::Other, 1), Some(2));
        assert_eq!(Roles::default().target(2, Role::Main, 1), Some(2));
    }

    #[test]
    fn a_role_kept_leaves_the_thread_as_the_title_set_it() {
        let _lock = locked();
        *TEST_ROLES.lock().unwrap() = Some(Roles::parse("other=keep"));
        reset_thread(THREAD_PRIORITY_NORMAL);
        with_floor(2, seen);
        assert_eq!(this_priority(), THREAD_PRIORITY_NORMAL, "the role is kept");
        *TEST_ROLES.lock().unwrap() = Some(Roles::parse("other=1"));
        reset_thread(THREAD_PRIORITY_NORMAL);
        with_floor(2, seen);
        assert_eq!(this_priority(), 1, "the role's own priority");
        *TEST_ROLES.lock().unwrap() = None;
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    fn with_qos<R>(text: &str, f: impl FnOnce() -> R) -> R {
        *crate::thread_qos::TEST_SPEC.lock().unwrap() =
            Some(crate::thread_qos::Spec::parse(text).0);
        let r = f();
        *crate::thread_qos::TEST_SPEC.lock().unwrap() = None;
        r
    }

    #[test]
    fn a_thread_qos_class_sets_the_priority_of_its_role_without_a_floor() {
        let _lock = locked();
        // No floor at all: the class alone acts.
        with_floor(OFF_FLOOR, || {
            with_qos("other=user-initiated", || {
                reset_thread(THREAD_PRIORITY_NORMAL);
                seen();
                assert_eq!(this_priority(), 2, "user-initiated is HIGHEST");
            });
            with_qos("other=utility", || {
                reset_thread(THREAD_PRIORITY_NORMAL);
                seen();
                assert_eq!(this_priority(), -1, "lowered too");
            });
            with_qos("other=keep", || {
                reset_thread(THREAD_PRIORITY_NORMAL);
                seen();
                assert_eq!(this_priority(), THREAD_PRIORITY_NORMAL, "kept");
            });
            with_qos("main=user-interactive", || {
                reset_thread(THREAD_PRIORITY_NORMAL);
                seen();
                assert_eq!(this_priority(), THREAD_PRIORITY_NORMAL, "another role");
            });
        });
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn a_thread_qos_class_beats_the_floor_and_the_budget_and_presenting_overrides_it() {
        let _lock = locked();
        with_floor(2, || {
            with_qos("other=default,present=user-interactive", || {
                reset_thread(1);
                seen();
                assert_eq!(this_priority(), 0, "the class, not the floor");
                PRESENT_SEEN.with(|p| p.set(false));
                presenting();
                assert_eq!(this_priority(), 15, "the presenting role's own class");
            });
        });
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn a_thread_of_ours_keeps_its_priority_under_a_thread_qos_class() {
        let _lock = locked();
        with_qos("other=background", || {
            let t = std::thread::Builder::new()
                .name("mangrove-qos-test".to_owned())
                .spawn(|| {
                    reset_thread(THREAD_PRIORITY_NORMAL);
                    seen();
                    assert_eq!(this_priority(), THREAD_PRIORITY_NORMAL);
                })
                .unwrap();
            t.join().unwrap();
        });
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn the_presenting_thread_goes_back_where_its_role_keeps_it() {
        let _lock = locked();
        *TEST_ROLES.lock().unwrap() = Some(Roles::parse("present=keep"));
        reset_thread(THREAD_PRIORITY_NORMAL);
        PRESENT_SEEN.with(|p| p.set(false));
        with_floor(2, || {
            seen();
            assert_eq!(this_priority(), 2, "raised as another role first");
            presenting();
        });
        assert_eq!(this_priority(), THREAD_PRIORITY_NORMAL, "put back");
        *TEST_ROLES.lock().unwrap() = None;
        reset_thread(THREAD_PRIORITY_NORMAL);
    }
}
