//! Fences: a 64-bit value and the events waiting for it, moved by the
//! title's Signals and its queues' (once the work before them has run).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers),
    /// and since when.
    waiters: Mutex<Vec<(u64, usize, std::time::Instant)>>,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
    });
    let hr = object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out);
    if hr == S_OK && !out.is_null() {
        // SAFETY: `hand_out` wrote the new fence on success.
        let made = unsafe { *out };
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.get_or_insert_with(Default::default)
            .insert((&raw const self::fence(made).value) as usize, made as usize);
    }
    hr
}

/// The title's fences alive, by the address of their value (what
/// [`gpu_address`] hands out and the title's fence waits poll): the hang
/// watchdog names the fence a title thread waits on ([`describe_word`]).
static LIVE: Mutex<Option<std::collections::HashMap<usize, usize>>> = Mutex::new(None);

/// For the hang watchdog: the title fence whose value is at `word` (a
/// title thread's patched fence wait polls it) and what may move it: its
/// value now (against `target`, the value the title waits for, if known), the events waiting on it, the highest value a signal queued
/// behind the flights in the air sets, and what the queues hold that names
/// it. A word that is no live fence says so. Takes no lock another thread
/// holds for long (the queues' and the events' are only tried).
pub fn describe_word(word: u64, target: Option<u64>) -> String {
    // The fence is read with the table held: a release frees it only after
    // taking it out ([`release`]).
    let (this, value, events) = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&this) = live.as_ref().and_then(|l| l.get(&(word as usize))) else {
            // A word of title memory (a value the GPU writes, a label):
            // its value, for what a list or a copy-back should have written.
            #[cfg(windows)]
            let now = {
                let mut v = [0u8; 8];
                if crate::host::read_into(word as *const u8, &mut v) {
                    format!("now {:#x}", u64::from_le_bytes(v))
                } else {
                    "unreadable".to_string()
                }
            };
            #[cfg(not(windows))]
            let now = String::new();
            return format!("the word {word:#x} is no live title fence (title memory, {now})");
        };
        let f = fence(this as This);
        let events = match f.waiters.try_lock() {
            Ok(w) => format!("{} events wait on it", w.len()),
            Err(_) => "its events' lock is held".to_string(),
        };
        (this, f.value.load(Ordering::Acquire), events)
    };
    #[cfg(windows)]
    let queued = match crate::host::host().and_then(|h| h.queued_signal(this)) {
        Some(v) => format!("a signal queued behind the flights in the air sets {v}"),
        None => "no signal queued behind the flights in the air".to_string(),
    };
    #[cfg(not(windows))]
    let queued = String::new();
    #[cfg(windows)]
    let held = crate::queue::held_mentions(this);
    #[cfg(not(windows))]
    let held = String::new();
    let wanted = match target {
        Some(t) if value.wrapping_sub(t) & (1 << 55) == 0 => format!(" (wanted {t}, reached)"),
        Some(t) => format!(" (wanted {t}, not reached)"),
        None => String::new(),
    };
    format!("fence {this:#x}: value {value}{wanted}, {events}; {queued}; {held}")
}

/// `TARPON_WAIT_SITES` is set: the events handed to `SetEventOnCompletion`
/// are remembered, so the wait-site log can tell a wait for the GPU from a
/// wait on the title's own events (tarpon-hle's `wait_sites`).
fn wait_sites_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_WAIT_SITES").is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "off"))
    })
}

static FENCE_EVENTS: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// Whether `event` (a handle as an integer) was given to a fence's
/// `SetEventOnCompletion` since the start, with `TARPON_WAIT_SITES` set.
/// A handle the title closed and reused stays listed.
pub fn is_fence_event(event: usize) -> bool {
    FENCE_EVENTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|events| events.contains(&event))
}

fn note_event(event: usize) {
    if !wait_sites_on() || event == 0 {
        return;
    }
    let mut events = FENCE_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    let events = events.get_or_insert_with(Default::default);
    if events.len() < 4096 {
        events.insert(event);
    }
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    let word = (&raw const fence(this).value) as usize;
    // Held across the release: [`describe_word`] never reads a fence freed
    // under it.
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let left = object::release_boxed::<Fence>(this);
    if left == 0
        && let Some(live) = live.as_mut()
    {
        live.remove(&word);
    }
    left
}
extern "system" fn completed(this: This) -> u64 {
    // A title polling for a value: held work that may run now does first.
    crate::queue::pump_held_if_free(crate::queue::Why::Fence);
    fence(this).value.load(Ordering::Acquire)
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    crate::queue::pump_held_if_free(crate::queue::Why::Fence);
    let fence = fence(this);
    note_event(event as usize);
    if wait_probe_enabled() && !event.is_null() {
        note_wait(this, value, fence.value.load(Ordering::Acquire));
    }
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    waiters.push((value, event as usize, std::time::Instant::now()));
    S_OK
}
/// The title's Signal from the CPU: what queues hold behind a Wait for it
/// may run now (`crate::hold`).
extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let hr = set(this, value);
    // `TARPON_HEAPSYNC_COVER=1`: what it lets go is released now.
    #[cfg(windows)]
    crate::queue::note_released_after_signal();
    crate::queue::pump_held(crate::queue::Why::Fence);
    hr
}

/// Moves a fence to `value` and wakes the events waiting for it (a queue's
/// Signal, when the work before it has run).
pub(crate) fn set(this: This, value: u64) -> HRESULT {
    set_by(this, value, crate::title_waits::Who::Other)
}

/// [`set`], naming the writer for `TARPON_TITLE_WAITS=1`.
pub(crate) fn set_by(this: This, value: u64, who: crate::title_waits::Who) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
    if crate::title_waits::on() {
        crate::title_waits::note_write((&raw const fence.value) as usize, value, who);
    }
    // Patched fence waits sleeping for a write (`TARPON_MWAITX_WAKE=1`).
    moved();
    waiters.retain(|&(wanted, event, since)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
            WAITED.0.fetch_add(1, Ordering::Relaxed);
            WAITED
                .1
                .fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        !reached
    });
    S_OK
}

/// Told after every write of a title fence's value and after every landing:
/// tarpon-hle sets it to wake the title's patched fence waits
/// (`TARPON_MWAITX_WAKE=1`, tarpon-loader's `amd`).
static ON_MOVED: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what [`moved`] calls.
pub fn on_moved(f: fn()) {
    let _ = ON_MOVED.set(f);
}

/// A value the title may poll was written.
pub(crate) fn moved() {
    if let Some(f) = ON_MOVED.get() {
        f();
    }
}

/// `TARPON_TITLE_WAIT_PROBE=1` (off by default; D3 "the title one frame
/// ahead"): what the title's CPU fence waits ask for, counted per frame by
/// where the awaited value comes from ([`take_wait_probe`]).
fn wait_probe_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_TITLE_WAIT_PROBE"))
}

/// Waits for a value not reached yet, since the last frame line: all; those
/// a signal queued behind a flight in the air sets (the title waits for the
/// GPU's work of a frame already handed over); those no queued signal sets
/// (it waits for something not yet submitted, or for a title Signal); and
/// the summed distance in values to the fence's current value.
#[allow(dead_code)]
static WAIT_PROBE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[allow(unused_variables)]
fn note_wait(this: This, wanted: u64, current: u64) {
    #[cfg(windows)]
    if wanted > current {
        let queued = crate::host::host()
            .and_then(|h| h.queued_signal(this as usize))
            .is_some_and(|v| v >= wanted);
        WAIT_PROBE[0].fetch_add(1, Ordering::Relaxed);
        WAIT_PROBE[if queued { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        WAIT_PROBE[3].fetch_add(wanted - current, Ordering::Relaxed);
    }
}

/// The probe's counts since the last call and its frame line, `None` when
/// off.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn take_wait_probe(frames: f64) -> Option<String> {
    if !wait_probe_enabled() {
        return None;
    }
    let n = WAIT_PROBE.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let per = |i: usize| n[i] as f64 / frames.max(f64::MIN_POSITIVE);
    Some(format!(
        "title fence waits (events for a value not reached) per frame {:.2}: for a signal queued behind a flight in \
         the air {:.2} (the title waits for the GPU's work already handed over); for a value no queued signal sets \
         {:.2} (work not yet submitted, or a title Signal); mean distance to the fence's value {:.1}",
        per(0),
        per(1),
        per(2),
        n[3] as f64 / n[0].max(1) as f64,
    ))
}

/// Events the title waited on for a fence value, and their summed waits in
/// microseconds (the held-work frame line: work held back shows here as the
/// title's own waits).
static WAITED: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// Events set since the last call and how long they waited, summed.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn take_waited() -> (u64, std::time::Duration) {
    let n = WAITED.0.swap(0, Ordering::Relaxed);
    (
        n,
        std::time::Duration::from_micros(WAITED.1.swap(0, Ordering::Relaxed)),
    )
}

/// A fence's value.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}

/// Keeps a fence alive while a queue holds a Signal of it, until
/// [`let_go`].
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn keep(this: This) {
    object::add_ref(this);
}
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn let_go(this: This) {
    release(this);
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // Grand Theft Auto VI reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // A new wait after a rewind uses the current fence value.
        assert_eq!(signal(f, 2), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 2);
        assert_eq!(wait(f, 4, event), S_OK);
        // SAFETY: the event is still live.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(signal(f, 4), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }
}
