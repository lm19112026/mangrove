//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::lock;
use super::xasync::{E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

#[path = "gameinput_bridge.rs"]
mod bridge;
#[path = "gameinput_filter.rs"]
mod filter;
#[path = "gameinput_kbm.rs"]
mod kbm_input;
#[cfg(windows)]
#[path = "gameinput_mouse.rs"]
mod mouse_input;
#[path = "gameinput_overlay.rs"]
mod overlay_input;

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
const POLL: Duration = Duration::from_millis(8);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// QWERTY sticks: W/A/S/D left, I/J/K/L right; triggers Z and C; shoulders Q and E.
/// AZERTY (`TARPON_KEYBOARD_LAYOUT=azerty`): Z/Q/S/D left, I/J/K/L right; triggers W and C; shoulders A and E.
const FALLBACK_BUTTONS_QWERTY: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

const FALLBACK_BUTTONS_AZERTY: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'A', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

fn is_azerty_layout() -> bool {
    static AZERTY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AZERTY.get_or_init(|| {
        std::env::var("TARPON_KEYBOARD_LAYOUT")
            .map(|v| v.trim().eq_ignore_ascii_case("azerty"))
            .unwrap_or(false)
    })
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PadState {
    pub(crate) buttons: u32,
    pub(crate) left_trigger: f32,
    pub(crate) right_trigger: f32,
    pub(crate) left_x: f32,
    pub(crate) left_y: f32,
    pub(crate) right_x: f32,
    pub(crate) right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct KeyState {
    pub(crate) scan_code: u32,
    pub(crate) code_point: u32,
    pub(crate) virtual_key: u8,
    pub(crate) dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// What the host says for keyboard and mouse play (`TARPON_KBM`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct KbmHost {
    /// The game window is the active window.
    pub(crate) focused: bool,
    /// Mouse buttons held (left 1, right 2, middle 4, x1 8, x2 16).
    pub(crate) buttons: u8,
    /// Wheel notches since the last poll, up positive.
    pub(crate) wheel: i32,
    /// Mouse counts for the stick form since the last poll.
    pub(crate) dx: i32,
    pub(crate) dy: i32,
    /// The cursor is over the window's picture.
    pub(crate) cursor_inside: bool,
}

/// Host input, or a fake in tests.
pub(crate) trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Scripted diagnostic keys (`TARPON_KEYS`), independent of focus.
    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        Vec::new()
    }
    /// Mouse, focus and window for keyboard and mouse play; asked only
    /// while it is on. `None`: the host has none.
    fn kbm(&mut self) -> Option<KbmHost> {
        None
    }
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// How [`Self::rumble`] reaches the host, for a rumble sent without
    /// this source's lock (asked once, when the hub is made): a wrapper forwards
    /// its inner source's answer, or [`Rumbler::Drop`] when it drops
    /// rumbles itself.
    fn rumbler(&self) -> Rumbler {
        Rumbler::Locked
    }
}

/// How a pad rumble reaches the host ([`Source::rumbler`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Rumbler {
    /// Through [`Source::rumble`], under the source's lock.
    Locked,
    /// Not at all (the source drops rumbles).
    Drop,
    /// Through this host call, which needs no state of the source.
    #[cfg_attr(not(windows), allow(dead_code))]
    Host(HostRumble),
}

/// XInput's `wButtons` bits and the title's buttons they are.
#[cfg_attr(not(windows), allow(dead_code))]
const XINPUT_BUTTONS: [(u16, u32); 14] = [
    (0x0010, MENU),           // START
    (0x0020, VIEW),           // BACK
    (0x1000, A),              // A
    (0x2000, B),              // B
    (0x4000, X),              // X
    (0x8000, Y),              // Y
    (0x0001, UP),             // DPAD_UP
    (0x0002, DOWN),           // DPAD_DOWN
    (0x0004, LEFT),           // DPAD_LEFT
    (0x0008, RIGHT),          // DPAD_RIGHT
    (0x0100, LEFT_SHOULDER),  // LEFT_SHOULDER
    (0x0200, RIGHT_SHOULDER), // RIGHT_SHOULDER
    (0x0040, LEFT_STICK),     // LEFT_THUMB
    (0x0080, RIGHT_STICK),    // RIGHT_THUMB
];

/// A pad in XInput's terms (buttons, triggers 0-255, sticks left x, left
/// y, right x, right y with up positive) as the title's pad state. Raw
/// values, no dead zone: titles apply their own.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn xinput_pad(buttons: u16, left: u8, right: u8, sticks: [i16; 4]) -> PadState {
    let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
    PadState {
        buttons: XINPUT_BUTTONS
            .iter()
            .filter(|(host, _)| buttons & host != 0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: f32::from(left) / 255.0,
        right_trigger: f32::from(right) / 255.0,
        left_x: stick(sticks[0]),
        left_y: stick(sticks[1]),
        right_x: stick(sticks[2]),
        right_y: stick(sticks[3]),
    }
}

/// The cursor of keyboard and mouse play: grabbed (`true`) or freed. On the
/// host it clips the pointer to the window; elsewhere there is none.
/// Whether the cursor is as asked afterwards.
fn kbm_cursor(grab: bool) -> bool {
    #[cfg(windows)]
    {
        mouse_input::set_capture(grab);
        mouse_input::captured() == grab
    }
    #[cfg(not(windows))]
    !grab
}

/// Frees the cursor if keyboard and mouse play grabbed it (quit, a closing
/// window). Costs nothing when it never did.
pub(crate) fn release_cursor() {
    #[cfg(windows)]
    if tarpon_core::kbm::enabled() {
        mouse_input::release_all();
    }
}

/// Whether keyboard and mouse play holds the cursor (the window hides it).
pub(crate) fn cursor_grabbed() -> bool {
    #[cfg(windows)]
    {
        tarpon_core::kbm::enabled() && mouse_input::captured()
    }
    #[cfg(not(windows))]
    false
}

fn fallback(keys: &[KeyState]) -> PadState {
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    let azerty = is_azerty_layout();
    let table = if azerty {
        &FALLBACK_BUTTONS_AZERTY
    } else {
        &FALLBACK_BUTTONS_QWERTY
    };
    let (up, left, lt) = if azerty {
        (b'Z', b'Q', b'W')
    } else {
        (b'W', b'A', b'Z')
    };
    PadState {
        buttons: table
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: on(lt),
        right_trigger: on(b'C'),
        left_x: on(b'D') - on(left),
        left_y: on(up) - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Combines `extra` (from `TARPON_KEYS`) onto `base` (a physical host pad).
#[cfg(any(test, feature = "diagnostics"))]
fn merge_pad(base: PadState, extra: PadState) -> PadState {
    PadState {
        buttons: base.buttons | extra.buttons,
        left_trigger: base.left_trigger.max(extra.left_trigger),
        right_trigger: base.right_trigger.max(extra.right_trigger),
        left_x: (base.left_x + extra.left_x).clamp(-1.0, 1.0),
        left_y: (base.left_y + extra.left_y).clamp(-1.0, 1.0),
        right_x: (base.right_x + extra.right_x).clamp(-1.0, 1.0),
        right_y: (base.right_y + extra.right_y).clamp(-1.0, 1.0),
    }
}

/// Applies `scripted` keys to the first connected host pad, so `TARPON_KEYS`
/// works even when an XInput or virtual controller disables `FALLBACK`.
#[cfg(any(test, feature = "diagnostics"))]
fn merge_scripted(pads: &mut [Option<PadState>; PADS], scripted: &[KeyState]) {
    if scripted.is_empty() {
        return;
    }
    let extra = fallback(scripted);
    if let Some(pad) = pads.iter_mut().flatten().next() {
        *pad = merge_pad(*pad, extra);
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..6].copy_from_slice(b"tarpon");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index < PADS { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    /// Host slots that have reported non-rest input on their current connection.
    seen_input: [bool; PADS],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// Opt-in input latch and stick deadzone filters.
    filter: filter::InputFilter,
    /// Keyboard and mouse play; `None` (always, with `TARPON_KBM` off).
    kbm: Option<kbm_input::Kbm>,
    /// A grab or free of the cursor the last poll asked for, taken by the
    /// poll thread after it let go of the state.
    kbm_cursor: Option<bool>,
}

/// When the input poll in progress began, in [`START`] milliseconds (0:
/// none in progress); the input watch reads it.
static POLL_STARTED: AtomicU64 = AtomicU64::new(0);

/// The input watch's look at the poll: a poll that began `started` and is
/// still in the host at `now` (milliseconds) is warned once 3 s in, then
/// at every doubling; the title is not held by it (its readings stay, its
/// rumbles go on), but the pads read nothing new. In the boat-start freeze
/// of 13 Dec Wine's xinput waited for good on its HID read. Returns the
/// stuck time last warned (0 when the poll is not stuck).
fn poll_stuck(started: u64, now: u64, warned: u64) -> u64 {
    if started == 0 || now < started {
        if warned != 0 {
            tracing::warn!(warned_ms = warned, "the input poll is back from the host");
        }
        return 0;
    }
    let stuck = now - started;
    if stuck >= 3000 && stuck >= warned.saturating_mul(2) {
        tracing::warn!(
            stuck_ms = stuck,
            "the input poll is stuck in the host (XInput); the pads read nothing new"
        );
        return stuck;
    }
    warned
}

/// A poll stuck for this long frees the cursor (keyboard and mouse play).
const CURSOR_FREE_AFTER_MS: u64 = 3000;

fn poll_stuck_frees_cursor(started: u64, now: u64) -> bool {
    started != 0 && now >= started && now - started >= CURSOR_FREE_AFTER_MS
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// How the source's rumbles reach the host, asked once when the hub is
    /// made: a title thread's rumble never takes `source`, which the poll
    /// thread holds across host calls that can block for good (Wine's
    /// xinput waiting on its HID read; the boat-start freeze of 13 Dec).
    rumbler: Rumbler,
    state: Mutex<State>,
    /// Keyboard and mouse play is on: the poll asks the source for it.
    kbm_on: std::sync::atomic::AtomicBool,
    /// The controls file's watcher; only the poll thread takes it.
    kbm_file: Mutex<Option<kbm_input::KbmFile>>,
    /// A device callback returned.
    returned: Condvar,
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    #[cfg(test)]
    if let Some(t) = TEST_CLOCK.with(std::cell::Cell::get) {
        return t;
    }
    START.elapsed().as_micros() as u64
}

#[cfg(test)]
thread_local! {
    /// A test's own clock (µs), set with `at`; unset, the real one. Per
    /// thread, so tests that run side by side do not see each other's.
    static TEST_CLOCK: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            rumbler: source.rumbler(),
            source: Mutex::new(source),
            state: Mutex::new(State {
                slots: Default::default(),
                seen_input: [false; PADS],
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
                filter: filter::InputFilter::default(),
                kbm: None,
                kbm_cursor: None,
            }),
            returned: Condvar::new(),
            kbm_on: std::sync::atomic::AtomicBool::new(false),
            kbm_file: Mutex::new(None),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        // The overlay wrapper, outermost, hides every input from the title
        // while the in-game menu is open (`overlay_input`). The MP wrapper
        // ticks the multiplayer client once per world frame and serves slot
        // 0's pad from it (T10); without TARPON_MP it passes the source
        // through unchanged.
        let hub = Hub::new(overlay_input::wrap(super::mp::wrap(
            super::gameinput_script::wrap(source),
        )));
        hub.state().filter = filter::InputFilter::from_env();
        if let Some((kbm, file)) = kbm_input::Kbm::from_env() {
            hub.state().kbm = Some(kbm);
            *lock(&hub.kbm_file) = Some(file);
            hub.kbm_on.store(true, Ordering::Release);
        }
        hub.poll();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                let started = START.elapsed().as_millis() as u64;
                POLL_STARTED.store(started, Ordering::Release);
                hub.poll();
                POLL_STARTED.store(0, Ordering::Release);
            }
        });
        let _ = std::thread::Builder::new()
            .name("tarpon input watch".into())
            .spawn(|| {
                let mut warned = 0;
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let now = START.elapsed().as_millis() as u64;
                    let started = POLL_STARTED.load(Ordering::Acquire);
                    warned = poll_stuck(started, now, warned);
                    // A poll stuck in the host leaves the cursor clipped with
                    // nobody to free it: free it ourselves (idempotent).
                    if poll_stuck_frees_cursor(started, now) {
                        release_cursor();
                    }
                }
            });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let kbm_on = self.kbm_on.load(Ordering::Acquire);
        // The controls file is read here, with no lock held: a title thread
        // waits for the state lock to read the pad.
        let fresh = if kbm_on {
            lock(&self.kbm_file).as_mut().and_then(|f| f.check())
        } else {
            None
        };
        let (pads, keys, scripted, host) = {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            #[cfg(any(test, feature = "diagnostics"))]
            let scripted = source.scripted_keys();
            #[cfg(not(any(test, feature = "diagnostics")))]
            let scripted: [KeyState; 0] = [];
            let keys = source.keys();
            // Asked only while keyboard and mouse play is on.
            let host = if kbm_on { source.kbm() } else { None };
            (pads, keys, scripted, host)
        };
        let (events, cursor, report) = {
            let mut state = self.state();
            let events = state.poll(&self.devices, pads, keys, &scripted, host, fresh);
            let report = state.kbm.as_mut().and_then(|k| k.take_report());
            (events, state.kbm_cursor.take(), report)
        };
        // Logged here, after the state lock was let go.
        if let Some(report) = report {
            report.log();
        }
        if let Some(grab) = cursor
            && !kbm_cursor(grab)
            && grab
            && let Some(kbm) = self.state().kbm.as_mut()
        {
            // The window was not ours to clip: the next click tries again.
            kbm.grab_failed();
        }
        // The cursor was freed behind the engine's back (a stuck poll's
        // watch, the title): the engine must know, or the next click would
        // not grab again.
        #[cfg(windows)]
        if cursor.is_none()
            && kbm_on
            && !cursor_grabbed()
            && let Some(kbm) = self.state().kbm.as_mut()
        {
            kbm.grab_failed();
        }
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        scripted: &[KeyState],
        host: Option<KbmHost>,
        fresh: Option<tarpon_core::kbm::bindings::Settings>,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        // A wireless receiver answers for a switched-off pad with an all-zero
        // report; ignore a slot until its current connection reports input.
        let mut pads: [Option<PadState>; PADS] = std::array::from_fn(|slot| {
            let Some(pad) = pads[slot] else {
                self.seen_input[slot] = false;
                return None;
            };
            if pad != PadState::default() {
                self.seen_input[slot] = true;
            }
            self.seen_input[slot].then_some(pad)
        });
        self.filter.apply_deadzone(&mut pads);
        #[cfg(any(test, feature = "diagnostics"))]
        merge_scripted(&mut pads, scripted);
        #[cfg(not(any(test, feature = "diagnostics")))]
        let _ = (&mut pads, scripted);
        // Keyboard and mouse play: the virtual pad joins the first connected
        // pad, or is the stand-in pad's reading below.
        let mut kbm_pad = None;
        if let Some(kbm) = self.kbm.as_mut() {
            let host = host.unwrap_or_default();
            if let Some(settings) = &fresh {
                kbm.set_settings(settings);
            }
            let (pad, cursor) = kbm.poll(now, &keys, host, tarpon_core::overlay::menu_open());
            if !kbm.active() {
                // Focus lost, F10, Command: no unread press or trigger peak
                // survives into the title's next reading.
                self.filter.reset_kbm(now);
            }
            if cursor.is_some() {
                self.kbm_cursor = cursor;
            }
            let pad = self.filter.latch_kbm(pad, now);
            if let Some(first) = pads.iter_mut().flatten().next() {
                *first = kbm_input::to_pad(tarpon_core::kbm::pad::merge(
                    kbm_input::from_pad(*first),
                    kbm_input::from_pad(pad),
                ));
            } else {
                kbm_pad = Some(pad);
            }
        }
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            let pad = self.filter.latch(slot, pad, now);
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then(|| {
            // Keyboard and mouse play replaces the stand-in pad's key table.
            if self.kbm.is_some() {
                return kbm_pad.unwrap_or_default();
            }
            let base = fallback(&keys);
            #[cfg(any(test, feature = "diagnostics"))]
            if !scripted.is_empty() {
                return merge_pad(base, fallback(scripted));
            }
            base
        });
        let fallback = self.filter.latch(FALLBACK, fallback, now);
        self.update(
            devices,
            FALLBACK,
            fallback.map(Value::Pad),
            now,
            &mut events,
        );
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// The title was handed a reading of device `index`.
    fn handed(&mut self, index: usize, now: u64) {
        self.filter.handed(index, now);
        if index != KEYBOARD
            && let Some(kbm) = self.kbm.as_mut()
        {
            kbm.handed();
            self.filter.handed_kbm(now);
        }
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    let host = Box::new(host::Host::default());
    let Some(path) = bridge::configured() else {
        return host;
    };
    match bridge::Bridge::open(&path, host) {
        Ok(b) => {
            tracing::info!(
                path,
                "pads read from the pad bridge (TARPON_PAD_BRIDGE), not XInput"
            );
            Box::new(b)
        }
        Err(e) => {
            tracing::warn!(
                path,
                "pad bridge not opened ({e}); pads read through XInput"
            );
            Box::new(host::Host::default())
        }
    }
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
        fn rumbler(&self) -> Rumbler {
            Rumbler::Drop
        }
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let mut state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    let handed = found.and_then(|r| hub.index(r.device));
    let hr = hand(out, found);
    if hr == S_OK
        && let Some(index) = handed
    {
        state.handed(index, now());
    }
    hr
}

/// The reading after (`forward`) or before `reference`: on `device`, or with
/// none given on any device, in time order (ties by device, then sequence).
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    if state.slots[index]
        .history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    // On one device this order is its sequence order.
    let at = (reference.timestamp, index, reference.sequence);
    let devices = if device.is_null() {
        0..DEVICES
    } else {
        index..index + 1
    };
    let candidates = devices
        .flat_map(|i| {
            let history = &state.slots[i].history;
            history
                .iter()
                .map(move |r| ((r.timestamp, i, r.sequence), r))
        })
        .filter(|(_, r)| r.kind() & kind != 0);
    let found = if forward {
        candidates
            .filter(|(key, _)| *key > at)
            .min_by_key(|(key, _)| *key)
    } else {
        candidates
            .filter(|(key, _)| *key < at)
            .max_by_key(|(key, _)| *key)
    };
    hand(out, found.map(|(_, r)| r))
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let mut state = hub.state();
    let history = &state.slots[index].history;
    let reads_latest = history.back().is_some_and(|r| r.timestamp <= time);
    let hr = hand(out, history.iter().rev().find(|r| r.timestamp <= time));
    // Reading an older snapshot does not acknowledge the pending latch.
    if hr == S_OK && reads_latest {
        state.handed(index, now());
    }
    hr
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; Grand Theft Auto VI registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; Grand Theft Auto VI sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.index >= PADS {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    let (low, high) = (speed(low), speed(high));
    if !rumble_to_host() {
        return;
    }
    let asked = std::time::Instant::now();
    send_rumble(device.hub(), device.index, low, high);
    note_rumble(asked.elapsed());
}

/// A title thread's rumble: the host call goes to the rumble thread
/// ([`Rumbles`]) and this returns at once. It never takes the source's lock,
/// which the input poll holds across host reads: in the boat-start freeze
/// of 13 Dec the poll waited for good inside `XInputGetState` (Wine's
/// xinput waiting on its HID read), and the title thread rumbling waited
/// for the lock, holding a lock of the title's own. Only a source without
/// a host call of its own ([`Rumbler::Locked`]: the tests' fakes) is
/// rumbled under the lock.
fn send_rumble(hub: &Hub, slot: usize, low: u16, high: u16) {
    match hub.rumbler {
        Rumbler::Drop => {}
        Rumbler::Host(call) => match rumbles() {
            Some(r) => r.post(slot, low, high, call),
            None => {
                call(slot, low, high);
            }
        },
        Rumbler::Locked => lock(&hub.source).rumble(slot, low, high),
    }
}

/// `TARPON_RUMBLE_HOST=0` (a diagnostic, off by default): the title's pad
/// rumbles are dropped before the host call; the title is told nothing.
fn rumble_to_host() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("TARPON_RUMBLE_HOST").is_none_or(|v| v != "0");
        if !on {
            tracing::info!("pad rumbles are not sent to the host (TARPON_RUMBLE_HOST=0)");
        }
        on
    })
}

/// A host call for a pad's motors: slot, low, high. `false` when the host
/// did not take it (XInput: no pad in the slot), so the next rumble of that
/// slot is sent even when it asks for the same speeds.
pub(crate) type HostRumble = fn(usize, u16, u16) -> bool;

/// A rumble for the host: the motors' speeds (low, high) and the host call.
pub(crate) type Rumble = (u16, u16, HostRumble);

/// What the rumble thread knows of each slot.
struct Slots {
    /// Waiting to be sent, newest only.
    pending: [Option<Rumble>; PADS],
    /// Last handed to the host and taken by it.
    sent: [Option<Rumble>; PADS],
    /// When the last rumble of the slot was handed to the host.
    sent_at: [Option<Instant>; PADS],
    /// The thread is inside host calls.
    busy: bool,
    /// The process is ending: send what waits without the rate limit.
    flush: bool,
}

/// What the rumble thread does next ([`Rumbles::next`]).
#[derive(Debug, PartialEq)]
enum Next {
    /// Hand these to the host, in this order.
    Send(Vec<(usize, Rumble)>),
    /// Nothing to send before this long (`None`: until a rumble is posted).
    Wait(Option<Duration>),
}

/// How the rumble thread treats what it sends ([`rumble_rules`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RumbleRules {
    /// A rumble asking a slot for the speeds it already has is not sent.
    pub(crate) dedupe: bool,
    /// At most one host call per slot this often; a later rumble waits and
    /// replaces what waits (the newest is always sent).
    pub(crate) gap: Option<Duration>,
}

/// The rumbles waiting for the host, newest per pad slot: a later rumble of
/// a slot replaces one not yet sent (each sets the motors' speeds, so the
/// pad ends at the newest either way), and slots keep no order between
/// them. A thread sends them ([`Rumbles::serve`]).
pub(crate) struct Rumbles {
    slots: Mutex<Slots>,
    posted: Condvar,
    /// Raised each time the thread is done with what it took.
    idle: Condvar,
}

impl Rumbles {
    pub(crate) const fn new() -> Rumbles {
        Rumbles {
            slots: Mutex::new(Slots {
                pending: [None; PADS],
                sent: [None; PADS],
                sent_at: [None; PADS],
                busy: false,
                flush: false,
            }),
            posted: Condvar::new(),
            idle: Condvar::new(),
        }
    }

    /// Queues slot `slot`'s speeds for `call`, replacing one not yet sent.
    pub(crate) fn post(&self, slot: usize, low: u16, high: u16, call: HostRumble) {
        if slot >= PADS {
            return;
        }
        lock(&self.slots).pending[slot] = Some((low, high, call));
        self.posted.notify_one();
    }

    /// What to send now, under `rules`: a waiting rumble equal to the one
    /// the slot has is dropped (`dedupe`); one within `gap` of the slot's
    /// last host call waits. What is returned counts as sent.
    fn next(slots: &mut Slots, now: Instant, rules: RumbleRules) -> Next {
        let mut send = Vec::new();
        let mut wait: Option<Duration> = None;
        for slot in 0..PADS {
            let Some(rumble @ (low, high, _)) = slots.pending[slot] else {
                continue;
            };
            if rules.dedupe && slots.sent[slot].is_some_and(|(l, h, _)| (l, h) == (low, high)) {
                slots.pending[slot] = None;
                continue;
            }
            if let (Some(gap), Some(at), false) = (rules.gap, slots.sent_at[slot], slots.flush) {
                let due = at + gap;
                if now < due {
                    let left = due - now;
                    wait = Some(wait.map_or(left, |w| w.min(left)));
                    continue;
                }
            }
            slots.pending[slot] = None;
            slots.sent[slot] = Some(rumble);
            slots.sent_at[slot] = Some(now);
            send.push((slot, rumble));
        }
        if send.is_empty() {
            Next::Wait(wait)
        } else {
            Next::Send(send)
        }
    }

    /// Sends what [`Self::next`] gives, without holding anything during the
    /// host calls. A slot whose host call fails forgets what it has.
    fn serve(&self, rules: RumbleRules) {
        let mut slots = lock(&self.slots);
        loop {
            match Self::next(&mut slots, Instant::now(), rules) {
                Next::Send(send) => {
                    slots.busy = true;
                    drop(slots);
                    let failed: Vec<usize> = send
                        .into_iter()
                        .filter(|&(slot, (low, high, call))| !call(slot, low, high))
                        .map(|(slot, _)| slot)
                        .collect();
                    slots = lock(&self.slots);
                    for slot in failed {
                        slots.sent[slot] = None;
                    }
                    slots.busy = false;
                    self.idle.notify_all();
                }
                Next::Wait(wait) => {
                    self.idle.notify_all();
                    slots = match wait {
                        Some(w) => {
                            self.posted
                                .wait_timeout(slots, w)
                                .unwrap_or_else(PoisonError::into_inner)
                                .0
                        }
                        None => self
                            .posted
                            .wait(slots)
                            .unwrap_or_else(PoisonError::into_inner),
                    };
                }
            }
        }
    }

    /// The process is ending: every slot whose motors run (or are about
    /// to) gets speeds 0, past the rate limit, and this waits up to `limit`
    /// for the host to take them. Over Bluetooth an Xbox pad keeps a
    /// rumble running for minutes on its own (SDL asks it for 2.55 s, 235
    /// times over, and stops it with a later report), so a process that
    /// ends with its motors on leaves the pad shaking. How many slots were
    /// stopped, and whether the host took every stop in time.
    pub(crate) fn stop_all(&self, limit: Duration) -> (usize, bool) {
        let mut slots = lock(&self.slots);
        let mut stopped = 0;
        for slot in 0..PADS {
            let latest = slots.pending[slot].or(slots.sent[slot]);
            if let Some((low, high, call)) = latest
                && (low, high) != (0, 0)
            {
                slots.pending[slot] = Some((0, 0, call));
                stopped += 1;
            }
        }
        if stopped == 0 {
            return (0, true);
        }
        slots.flush = true;
        self.posted.notify_one();
        let until = Instant::now() + limit;
        while slots.busy || slots.pending.iter().any(Option::is_some) {
            let now = Instant::now();
            if now >= until {
                return (stopped, false);
            }
            slots = self
                .idle
                .wait_timeout(slots, until - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        (stopped, true)
    }
}

static RUMBLES: Rumbles = Rumbles::new();
static RUMBLES_STARTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// The process's rumbles for the host; the first use starts their thread
/// (`None` if it could not start: the caller then sends at once).
fn rumbles() -> Option<&'static Rumbles> {
    RUMBLES_STARTED
        .get_or_init(|| {
            let rules = rumble_rules();
            std::thread::Builder::new()
                .name("tarpon pad rumble".into())
                .spawn(move || RUMBLES.serve(rules))
                .is_ok()
        })
        .then_some(&RUMBLES)
}

/// `TARPON_RUMBLE_TIDY=0` turns off what is on by default: a rumble that
/// asks a slot for the speeds it has is not sent (Wine's XInput drops it
/// anyway, after taking the controller's lock its HID read can hold), and
/// the motors are stopped when the process ends ([`stop_rumbles`]).
/// `TARPON_RUMBLE_HZ=<n>` (off by default) sends at most n host calls a
/// second per slot; a change waits up to 1/n s, the newest always goes.
fn rumble_tidy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_RUMBLE_TIDY").is_none_or(|v| v != "0"))
}

fn rumble_rules() -> RumbleRules {
    let hz = std::env::var("TARPON_RUMBLE_HZ")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|hz| hz.is_finite() && *hz > 0.0);
    let rules = RumbleRules {
        dedupe: rumble_tidy(),
        gap: hz.map(|hz| Duration::from_secs_f64(1.0 / hz)),
    };
    tracing::info!(
        dedupe = rules.dedupe,
        gap_ms = rules.gap.map(|g| g.as_secs_f64() * 1e3),
        "pad rumble thread"
    );
    rules
}

/// The process is ending (the title exits, or the quit file): stops the
/// motors of every pad that rumbles, waiting at most 250 ms for the host
/// (a host stuck in its pad lock must not hold the exit). Nothing if no
/// rumble was sent through the rumble thread, or with
/// `TARPON_RUMBLE_TIDY=0`.
pub fn stop_rumbles() {
    if RUMBLES_STARTED.get() != Some(&true) || !rumble_tidy() {
        return;
    }
    let (stopped, taken) = RUMBLES.stop_all(Duration::from_millis(250));
    if stopped != 0 {
        if taken {
            tracing::info!(pads = stopped, "process exit: pad motors stopped");
        } else {
            tracing::warn!(
                pads = stopped,
                "process exit: the host did not take the pad motors' stop within 250 ms"
            );
        }
    }
}

/// Rumbles that held the input source's lock (every pad read waits on it)
/// for more than 50 ms: the host's `XInputSetState` writes to the pad
/// (Wine's HID stack, SDL, Bluetooth), which can block. Warned at the 1st,
/// 2nd, 4th, ... one, with its time, so a play session that freezes when
/// the pad starts to rumble (a boat's engine) says so.
fn note_rumble(took: std::time::Duration) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static RUMBLES: AtomicU64 = AtomicU64::new(0);
    static SLOW: AtomicU64 = AtomicU64::new(0);
    let n = RUMBLES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 {
        tracing::info!(
            ms = took.as_secs_f64() * 1e3,
            "first pad rumble sent to the host"
        );
    }
    if took > std::time::Duration::from_millis(50) {
        let slow = SLOW.fetch_add(1, Ordering::Relaxed) + 1;
        if slow.is_power_of_two() {
            tracing::warn!(
                ms = took.as_secs_f64() * 1e3,
                slow,
                rumbles = n,
                "a pad rumble held the input source (and every pad read) this long"
            );
        }
    }
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}

/// `GetRawReport`: no raw reports; the out pointer is cleared so a title
/// never reads a stale one.
extern "system" fn raw_report(_: *const c_void, out: *mut *mut c_void) -> bool {
    if !out.is_null() {
        // SAFETY: the title passes room for a pointer or null.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    false
}

/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    raw_report as *const (),        // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// How long each scripted press is held by default.
#[cfg(any(test, windows))]
const PRESS: Duration = Duration::from_millis(200);

/// How often `TARPON_KEYS_FILE` is looked at, at most.
#[cfg(any(test, windows))]
const FILE_POLL: Duration = Duration::from_millis(100);

/// One scripted key: held from `from` until `to`; with `every`, pressed
/// again each `every` (each press lasts `hold`).
#[cfg(any(test, windows))]
#[derive(Debug, PartialEq)]
struct Scripted {
    from: Duration,
    to: Duration,
    every: Option<Duration>,
    /// How long each repeated press is held (`+<hold>`; [`PRESS`] by default).
    hold: Duration,
    vk: u8,
}

/// The virtual key a script names: a letter, a digit, or `Enter`, `Esc`,
/// `Tab`, `Back`, `Up`, `Down`, `Left`, `Right`.
#[cfg(any(test, windows))]
fn key_named(name: &str) -> Option<u8> {
    Some(match name.trim() {
        "Enter" => 0x0D,
        "Esc" => 0x1B,
        "Tab" => 0x09,
        "Back" => 0x08,
        "Up" => 0x26,
        "Down" => 0x28,
        "Left" => 0x25,
        "Right" => 0x27,
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
            k.as_bytes()[0].to_ascii_uppercase()
        }
        _ => return None,
    })
}

/// One complete number at the start of `s`, and the rest of `s`: digits with
/// an optional decimal point and an optional exponent (`[eE][+-]?` plus
/// digits), so scientific notation (`1e-3`, `1E+3`) is one number and its
/// `-`/`+` is part of the number, not a range or hold separator. The number
/// must run up to one of `delims` or to the end of `s` — trailing characters
/// (`5x`, `1e`, `2extra`) invalidate the entry instead of leaving a shorter
/// number — and must convert to a finite, non-negative [`Duration`] (`1e309`
/// overflows; `NaN`, `inf`, `-1` never scan as a number at all).
#[cfg(any(test, windows))]
fn take_time<'a>(s: &'a str, delims: &str) -> Option<(Duration, &'a str)> {
    let s = s.trim_start();
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && b[i] == b'+' {
        i += 1;
    }
    let mut digits = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let exponent = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > exponent {
            i = j; // an exponent with digits belongs to the number
        }
    }
    if digits == 0 {
        return None;
    }
    let rest = s[i..].trim_start();
    if !rest.is_empty() && !delims.as_bytes().contains(&rest.as_bytes()[0]) {
        return None;
    }
    let secs = s[..i].parse::<f64>().ok()?;
    if !secs.is_finite() || secs < 0.0 {
        return None;
    }
    Some((Duration::try_from_secs_f64(secs).ok()?, rest))
}

/// The entries of a `TARPON_KEYS` list; one that does not parse is left
/// out. An entry is `<span>[/<every>[+<hold>]]`, then `:`, then a key name:
/// `<span>` is `<from>-<to>` (bounds; empty parts default to the start, 0,
/// or no end), and `/<every>[+<hold>]` presses the key again each `<every>`
/// seconds, each press `<hold>` long (0.2 s by default). A plain
/// `<seconds>:<key>` is one 0.2 s press at that time.
#[cfg(any(test, windows))]
fn parse_script(list: &str) -> Vec<Scripted> {
    list.split(',')
        .filter_map(|entry| {
            let (at, key) = entry.split_once(':')?;
            let vk = key_named(key)?;
            // `<from>-<to>/<every>[+<hold>]`: the `/<every>` part is optional,
            // and `+<hold>` (shorter than `<every>`) lengthens each press,
            // e.g. for prompts that skip only while the key is held.
            let (span, every, hold) = match at.split_once('/') {
                Some((span, rest)) => {
                    let (every, rest) = take_time(rest, "+")?;
                    let hold = match rest.strip_prefix('+') {
                        Some(hold) => take_time(hold, "")?.0,
                        None => PRESS,
                    };
                    if hold.is_zero() || every <= hold {
                        return None;
                    }
                    (span, Some(every), hold)
                }
                None => (at, None, PRESS),
            };
            let (from, rest) = if span.trim().is_empty() {
                every?;
                (Duration::ZERO, span)
            } else {
                take_time(span, "-")?
            };
            let to = match rest.trim_start().strip_prefix('-') {
                Some(to) => take_time(to, "")?.0,
                None => match every {
                    // `<seconds>:<key>`: one press, held the default time.
                    None => from.checked_add(PRESS)?,
                    // A repeat with no end bound runs for as long as input does.
                    Some(_) => Duration::MAX,
                },
            };
            Some(Scripted {
                from,
                to,
                every,
                hold,
                vk,
            })
        })
        .collect()
}

/// The keys of `script` held `now` after input started.
#[cfg(any(test, windows))]
fn held_at(script: &[Scripted], now: Duration) -> Vec<u8> {
    script
        .iter()
        .filter(|k| {
            if !(k.from..k.to).contains(&now) {
                return false;
            }
            match k.every {
                // Held for the whole span, or pressed again each period.
                None => true,
                Some(every) => (now - k.from).as_nanos() % every.as_nanos() < k.hold.as_nanos(),
            }
        })
        .map(|k| k.vk)
        .collect()
}

/// The whole file, read with plain reads and nothing else. `std::fs::read`
/// and `File::read_to_end` first ask for the file's size, and Wine answers
/// `GetFileInformationByHandle` with a volume query that waits on the mount
/// manager (`IOCTL_MOUNTMGR_QUERY_UNIX_DRIVE`). On macOS that query was seen
/// to hang for good mid-run, and with it the input poll, which reads this
/// file: no key from the file or the host was taken again.
#[cfg(any(test, windows))]
fn read_plain(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(bytes),
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// The complete `\n`-terminated lines in `bytes`, and how many bytes they
/// span. A trailing line without `\n` is left alone: its writer may still
/// be writing it, so it is consumed only once the `\n` arrives.
#[cfg(any(test, windows))]
fn complete_lines(bytes: &[u8]) -> (u64, Vec<&[u8]>) {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut used = 0_u64;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            lines.push(&bytes[start..i]);
            used = i as u64 + 1;
            start = i + 1;
        }
    }
    (used, lines)
}

/// `TARPON_KEYS_FILE` state: how far into the file we have consumed, the
/// keys of complete lines waiting to be pressed, and the press in progress.
#[cfg(any(test, windows))]
#[derive(Default)]
struct FileKeys {
    /// Bytes consumed, just past the last complete line's `\n`.
    offset: u64,
    /// The consumed bytes themselves: exactly the file's first `offset`
    /// bytes as last read, so a rewrite in place can be spotted by comparing
    /// against them (the file is tiny key-name lines, so keeping them costs
    /// nothing).
    consumed: Vec<u8>,
    /// Keys of complete lines, in file order, not yet pressed.
    pending: VecDeque<u8>,
    /// When the file was last looked at, since input started.
    looked: Duration,
    /// The press in progress: when it started, which key.
    held: Option<(Duration, u8)>,
}

#[cfg(any(test, windows))]
impl FileKeys {
    /// Looks at the file when due (`now` since input started), queuing the
    /// keys of the complete lines written since the last look. Only whole
    /// `\n`-terminated lines are consumed, so a line a concurrent writer is
    /// still appending to is pressed once it is complete, never dropped as
    /// a partial name. The consumed offset is reused only while the file's
    /// first `offset` bytes are still exactly what was consumed: a rewrite
    /// in place (even to the same or a longer length) starts parsing over
    /// from byte 0, so no press is dropped or read from mid-line. A UTF-8
    /// BOM at byte 0 is skipped, not matched as part of the first key name.
    fn poll(&mut self, path: &std::path::Path, now: Duration) {
        if now.saturating_sub(self.looked) < FILE_POLL {
            return;
        }
        self.looked = now;
        let Ok(bytes) = read_plain(path) else {
            return;
        };
        let offset = self.offset as usize;
        if bytes.len() < offset || bytes[..offset] != self.consumed[..] {
            // The file was truncated or rewritten in place; start over.
            self.offset = 0;
            self.consumed.clear();
        }
        let mut start = self.offset as usize;
        if start == 0 && bytes.starts_with(b"\xEF\xBB\xBF") {
            start = 3; // a UTF-8 BOM is not part of the first key's name
        }
        let rest = &bytes[start..];
        let (used, lines) = complete_lines(rest);
        self.consumed
            .extend_from_slice(&bytes[self.offset as usize..start + used as usize]);
        self.offset = start as u64 + used;
        for line in lines {
            let name = String::from_utf8_lossy(line);
            tracing::info!(key = %name, "a key was asked for (TARPON_KEYS_FILE)");
            if let Some(vk) = key_named(name.trim()) {
                self.pending.push_back(vk);
            }
        }
    }

    /// The key to hold at `now`: each queued key is pressed for [`PRESS`],
    /// then released for two more so the title sees separate presses.
    fn take_held(&mut self, now: Duration) -> Option<u8> {
        if let Some((since, vk)) = self.held {
            let age = now.saturating_sub(since);
            if age < PRESS {
                return Some(vk);
            }
            // A gap between two presses, so the title sees each one.
            if age < PRESS * 3 {
                return None;
            }
            self.held = None;
        }
        let vk = self.pending.pop_front()?;
        self.held = Some((now, vk));
        Some(vk)
    }
}

#[cfg(test)]
mod script_tests {
    use super::*;

    fn s(t: f64) -> Duration {
        Duration::from_secs_f64(t)
    }

    fn append(path: &std::path::Path, bytes: &[u8]) {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new().append(true).open(path).unwrap();
        file.write_all(bytes).unwrap();
    }

    #[test]
    fn key_names() {
        assert_eq!(key_named("Enter"), Some(0x0D));
        assert_eq!(key_named(" Esc "), Some(0x1B));
        assert_eq!(key_named(" esc "), None); // names are case-sensitive
        assert_eq!(key_named("x"), Some(b'X'));
        assert_eq!(key_named("7"), Some(b'7'));
        assert_eq!(key_named("Ent"), None);
        assert_eq!(key_named(""), None);
        assert_eq!(key_named("Enter2"), None);
    }

    #[test]
    fn scientific_notation_is_one_number() {
        // `1e-3`/`1E-3` must not split into a `1e`-to-`3` range (which would
        // fail to parse and drop the key), and `1e+2` is 100, not `1e` + `2`.
        let script = parse_script("1e-3:Enter,1E-3:Esc,1e+2:Tab,2.5e-1-3:X");
        assert_eq!(script.len(), 4);
        assert_eq!(
            script[0],
            Scripted {
                from: s(0.001),
                to: s(0.201),
                every: None,
                hold: PRESS,
                vk: 0x0D
            }
        );
        assert_eq!(script[1].from, s(0.001));
        assert_eq!(script[2].from, s(100.0));
        assert_eq!(script[3].from, s(0.25));
        assert_eq!(script[3].to, s(3.0));
        assert_eq!(held_at(&script, s(0.0015)), [0x0D, 0x1B]);
        assert_eq!(held_at(&script, s(0.0005)), Vec::<u8>::new());
        assert_eq!(held_at(&script, s(0.3)), [b'X']);
        assert_eq!(held_at(&script, s(100.05)), [0x09]);
    }

    #[test]
    fn plain_presses_hold_200ms() {
        let script = parse_script("5:Enter,bad,1/x:Up");
        assert_eq!(script.len(), 1);
        assert_eq!(held_at(&script, s(4.9)), Vec::<u8>::new());
        assert_eq!(held_at(&script, s(5.0)), [0x0D]);
        assert_eq!(held_at(&script, s(5.1)), [0x0D]);
        assert_eq!(held_at(&script, s(5.2)), Vec::<u8>::new());
    }

    #[test]
    fn ranges_hold_the_whole_span() {
        let script = parse_script("2-10:Down,1e-3-2:Enter");
        assert_eq!(script.len(), 2);
        assert_eq!(held_at(&script, s(1.9)), [0x0D]);
        assert_eq!(held_at(&script, s(1.999)), [0x0D]);
        assert_eq!(held_at(&script, s(2.0)), [0x28]);
        assert_eq!(held_at(&script, s(9.999)), [0x28]);
        assert_eq!(held_at(&script, s(10.0)), Vec::<u8>::new());
    }

    #[test]
    fn repeats_press_each_period() {
        let script = parse_script("2-10/1:Down");
        assert_eq!(script.len(), 1);
        // Pressed at 2.0, 3.0, ... for 0.2 s each.
        assert_eq!(held_at(&script, s(1.95)), Vec::<u8>::new());
        assert_eq!(held_at(&script, s(2.1)), [0x28]);
        assert_eq!(held_at(&script, s(2.5)), Vec::<u8>::new());
        assert_eq!(held_at(&script, s(3.0)), [0x28]);
        assert_eq!(held_at(&script, s(9.05)), [0x28]);
        assert_eq!(held_at(&script, s(10.05)), Vec::<u8>::new());
    }

    #[test]
    fn unbounded_repeat_from_start_or_a_bound() {
        let script = parse_script("/0.5:Up,7.3/1:W");
        assert_eq!(script.len(), 2);
        // `/<every>:<key>` repeats from the start, with no end bound.
        assert_eq!(held_at(&script, s(0.1)), [0x26]);
        assert_eq!(held_at(&script, s(0.3)), Vec::<u8>::new());
        assert_eq!(held_at(&script, s(100.6)), [0x26]);
        // A lone start with a period repeats from there, unbounded.
        assert_eq!(held_at(&script, s(7.35)), [b'W']);
        assert_eq!(held_at(&script, s(7.6)), [0x26]);
        assert_eq!(held_at(&script, s(1000.35)), [b'W']);
    }

    #[test]
    fn held_repeats_and_refused_periods() {
        // A hold as long as the period (or zero) would merge the presses
        // into one, so those entries are refused.
        let script = parse_script("2-20/3+2.5:Enter,2-20/1+1:A,2-20/1+0:A,2-20/0:B");
        assert_eq!(script.len(), 1);
        assert_eq!(held_at(&script, s(2.0)), [0x0D]);
        assert_eq!(held_at(&script, s(4.4)), [0x0D]);
        assert_eq!(held_at(&script, s(4.5)), Vec::<u8>::new());
        assert_eq!(held_at(&script, s(4.6)), Vec::<u8>::new());
        assert_eq!(held_at(&script, s(5.1)), [0x0D]);
    }

    #[test]
    fn mixed_entries() {
        let script = parse_script("5:Enter, 2-10/1:Down,3-4:A,bad,7/0.1:Up,1/x:Up");
        assert_eq!(script.len(), 3);
        assert_eq!(held_at(&script, s(5.1)), [0x0D, 0x28]);
        assert_eq!(held_at(&script, s(5.3)), Vec::<u8>::new());
        assert_eq!(held_at(&script, s(3.5)), [b'A']);
        assert_eq!(held_at(&script, s(3.05)), [0x28, b'A']);
    }

    #[test]
    fn complete_lines_only_consumes_terminated_lines() {
        assert_eq!(complete_lines(b""), (0, Vec::<&[u8]>::new()));
        assert_eq!(complete_lines(b"Ent"), (0, Vec::<&[u8]>::new()));
        assert_eq!(complete_lines(b"Enter\nEs"), (6, vec![&b"Enter"[..]]));
        assert_eq!(
            complete_lines(b"Enter\nEsc\n"),
            (10, vec![&b"Enter"[..], &b"Esc"[..]])
        );
        assert_eq!(
            complete_lines(b"\n\nA\n"),
            (4, vec![&b""[..], &b""[..], &b"A"[..]])
        );
    }

    #[test]
    fn keys_file_waits_for_the_whole_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys");
        std::fs::write(&path, b"Ent").unwrap();
        let mut keys = FileKeys::default();
        // A partial line is not consumed...
        keys.poll(&path, s(0.2));
        assert_eq!(keys.offset, 0);
        assert_eq!(keys.take_held(s(0.2)), None);
        // ...so when the writer finishes it in chunks, the key is pressed
        // once the line is complete, not dropped as a partial name.
        append(&path, b"er\n");
        keys.poll(&path, s(0.4));
        assert_eq!(keys.offset, 6);
        assert_eq!(keys.take_held(s(0.4)), Some(0x0D));
        assert_eq!(keys.take_held(s(0.45)), Some(0x0D)); // held 0.2 s
        assert_eq!(keys.take_held(s(0.61)), None); // gap before the next press
        // The consumed line is not pressed again.
        keys.poll(&path, s(0.6));
        assert_eq!(keys.take_held(s(1.2)), None);
        // Further complete lines queue in order; a trailing partial line
        // waits for its newline.
        append(&path, b"Esc\nUp\nEs");
        keys.poll(&path, s(0.8));
        assert_eq!(keys.offset, 13);
        assert_eq!(keys.take_held(s(1.3)), Some(0x1B));
        assert_eq!(keys.take_held(s(1.4)), Some(0x1B));
        assert_eq!(keys.take_held(s(1.6)), None);
        assert_eq!(keys.take_held(s(2.0)), Some(0x26));
        keys.poll(&path, s(2.4));
        assert_eq!(keys.offset, 13);
        append(&path, b"c\n");
        keys.poll(&path, s(2.8));
        assert_eq!(keys.offset, 17);
        assert_eq!(keys.take_held(s(3.0)), Some(0x1B));
    }

    #[test]
    fn keys_file_restarts_on_a_shorter_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys");
        std::fs::write(&path, b"Enter\nEsc\n").unwrap();
        let mut keys = FileKeys::default();
        keys.poll(&path, s(0.2));
        assert_eq!(keys.offset, 10);
        // The file is replaced by a shorter one: start over.
        std::fs::write(&path, b"Tab\n").unwrap();
        keys.poll(&path, s(0.4));
        assert_eq!(keys.offset, 4);
        assert_eq!(
            keys.pending.iter().copied().collect::<Vec<_>>(),
            vec![0x0D, 0x1B, 0x09]
        );
    }

    #[test]
    fn keys_file_survives_an_in_place_rewrite() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys");
        std::fs::write(&path, b"Enter\n").unwrap();
        let mut keys = FileKeys::default();
        keys.poll(&path, s(0.2));
        assert_eq!(keys.offset, 6);
        // Rewritten in place to different content of the same length: the
        // consumed prefix no longer matches, so parsing starts over and
        // the new key is not dropped.
        std::fs::write(&path, b"Right\n").unwrap();
        keys.poll(&path, s(0.4));
        assert_eq!(keys.offset, 6);
        assert_eq!(keys.take_held(s(0.4)), Some(0x0D));
        assert_eq!(keys.take_held(s(0.5)), Some(0x0D));
        assert_eq!(keys.take_held(s(0.7)), None);
        assert_eq!(keys.take_held(s(1.0)), Some(0x27)); // Right
        // Rewritten in place to longer content: same, both keys come
        // through cleanly.
        std::fs::write(&path, b"Down\nEsc\n").unwrap();
        keys.poll(&path, s(1.2));
        assert_eq!(keys.offset, 9);
        assert_eq!(keys.take_held(s(1.2)), None);
        assert_eq!(keys.take_held(s(1.6)), Some(0x28)); // Down
        assert_eq!(keys.take_held(s(1.7)), Some(0x28));
        assert_eq!(keys.take_held(s(2.0)), None);
        assert_eq!(keys.take_held(s(2.2)), Some(0x1B)); // Esc
    }

    #[test]
    fn keys_file_reads_past_one_chunk() {
        // `read_plain` reads in 4 KiB chunks: a longer file is read whole.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys.txt");
        let bytes: Vec<u8> = (0..10_000u32).map(|i| b'a' + (i % 26) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(read_plain(&path).unwrap(), bytes);
        assert!(read_plain(&dir.path().join("missing.txt")).is_err());
    }

    #[test]
    fn keys_file_skips_a_utf8_bom() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys");
        std::fs::write(&path, "\u{feff}Enter\r\nTab\r\n").unwrap();
        let mut keys = FileKeys::default();
        keys.poll(&path, s(0.2));
        assert_eq!(keys.offset, 15); // BOM (3) + "Enter\r\n" + "Tab\r\n"
        assert_eq!(keys.take_held(s(0.2)), Some(0x0D));
        assert_eq!(keys.take_held(s(0.3)), Some(0x0D));
        assert_eq!(keys.take_held(s(0.5)), None);
        assert_eq!(keys.take_held(s(0.8)), Some(0x09)); // Tab
        // A rewrite back to offset 0 with a BOM is skipped again.
        std::fs::write(&path, "\u{feff}Esc\n").unwrap();
        keys.poll(&path, s(1.0));
        assert_eq!(keys.offset, 7);
        assert_eq!(keys.take_held(s(1.0)), None);
        assert_eq!(keys.take_held(s(1.4)), Some(0x1B)); // Esc
    }

    #[test]
    fn invalid_times_schedule_nothing() {
        // No falling back to a shorter number, and no unconsumed trailing
        // characters: each of these entries is refused whole.
        for bad in [
            ":Enter",         // missing timestamp with no repeat
            " :Enter",        // whitespace-only timestamp with no repeat
            "+:Enter",        // bare leading plus
            "1e309:Enter",    // overflows Duration
            "5garbage:Enter", // trailing characters
            "1e:Enter",       // exponent without digits
            "NaN:Enter",
            "inf:Enter",
            "-1:Enter", // negative
            "1-2extra:Enter",
            "/1+0.2extra:Enter",
        ] {
            assert!(parse_script(bad).is_empty(), "{bad} parsed");
        }
        // Leading `+` and scientific notation still parse cleanly.
        let script = parse_script("1e-3:Enter,/1e+3+0.5:X,2.5e-1-3:A,+5:Enter");
        assert_eq!(script.len(), 4);
        assert_eq!(script[0].from, s(0.001));
        assert_eq!(script[0].to, s(0.201));
        assert_eq!(script[1].every, Some(s(1000.0)));
        assert_eq!(script[1].hold, s(0.5));
        assert_eq!(script[2].from, s(0.25));
        assert_eq!(script[2].to, s(3.0));
        assert_eq!(script[3].from, s(5.0));
        assert_eq!(script[3].to, s(5.2));
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    // The shared table's bits are XInput's own.
    const _: () = {
        let xinput = [
            XINPUT_GAMEPAD_START,
            XINPUT_GAMEPAD_BACK,
            XINPUT_GAMEPAD_A,
            XINPUT_GAMEPAD_B,
            XINPUT_GAMEPAD_X,
            XINPUT_GAMEPAD_Y,
            XINPUT_GAMEPAD_DPAD_UP,
            XINPUT_GAMEPAD_DPAD_DOWN,
            XINPUT_GAMEPAD_DPAD_LEFT,
            XINPUT_GAMEPAD_DPAD_RIGHT,
            XINPUT_GAMEPAD_LEFT_SHOULDER,
            XINPUT_GAMEPAD_RIGHT_SHOULDER,
            XINPUT_GAMEPAD_LEFT_THUMB,
            XINPUT_GAMEPAD_RIGHT_THUMB,
        ];
        let mut i = 0;
        while i < xinput.len() {
            assert!(xinput[i] == XINPUT_BUTTONS[i].0);
            i += 1;
        }
    };

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        xinput_pad(
            pad.wButtons,
            pad.bLeftTrigger,
            pad.bRightTrigger,
            [pad.sThumbLX, pad.sThumbLY, pad.sThumbRX, pad.sThumbRY],
        )
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
    }

    /// Sets slot `slot`'s motor speeds through XInput; it needs no state.
    /// `false` when XInput did not take them (no pad in the slot).
    fn xinput_rumble(slot: usize, low: u16, high: u16) -> bool {
        let speeds = XINPUT_VIBRATION {
            wLeftMotorSpeed: low,
            wRightMotorSpeed: high,
        };
        // SAFETY: a valid vibration; an empty slot just fails.
        unsafe { XInputSetState(slot as u32, &speeds) == 0 }
    }

    fn key_state(vk: u8) -> KeyState {
        KeyState {
            // SAFETY: plain query.
            scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
            virtual_key: vk,
            // shortcut: no characters (code point 0); Grand Theft
            // Auto VI reads scan codes and virtual keys only.
            ..Default::default()
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            Some(convert(&state.Gamepad))
        }

        fn keys(&mut self) -> Vec<KeyState> {
            let mut down = scripted();
            if focused() {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                let held: Vec<u8> = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                down.extend(held);
            }
            down.into_iter().map(key_state).collect()
        }

        fn kbm(&mut self) -> Option<KbmHost> {
            use tarpon_core::kbm::{mouse::clock_us, mouse::mouse};
            mouse_input::start();
            let focused = focused();
            let live = focused && !tarpon_core::overlay::menu_open();
            let grabbed = mouse_input::captured();
            if grabbed && live {
                mouse_input::maintain();
            }
            let now = clock_us();
            let (dx, dy) = if grabbed && live {
                static LAST: AtomicU64 = AtomicU64::new(0);
                mouse().take(&LAST, now)
            } else {
                if !grabbed || !live {
                    mouse().discard();
                }
                (0, 0)
            };
            let wheel = mouse().take_wheel();
            if focused {
                // A button released outside the window is not held.
                mouse_input::resync_buttons();
            }
            Some(KbmHost {
                focused,
                buttons: if focused { mouse().buttons() } else { 0 },
                wheel: if live { wheel } else { 0 },
                dx,
                dy,
                cursor_inside: focused && mouse_input::cursor_inside(),
            })
        }

        #[cfg(any(test, feature = "diagnostics"))]
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            #[cfg(feature = "diagnostics")]
            {
                scripted().into_iter().map(key_state).collect()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                Vec::new()
            }
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            xinput_rumble(slot, low, high);
        }

        fn rumbler(&self) -> Rumbler {
            Rumbler::Host(xinput_rumble)
        }
    }

    /// Debugging aid: `TARPON_KEYS=<seconds>:<key>,...` holds each key for
    /// 0.2 s that long after input starts, with or without focus. Times are
    /// seconds, scientific notation included (`1e-3:Enter`); `<from>-<to>:<key>`
    /// holds the key that whole time, and `/<every>[+<hold>]:<key>` (bounds
    /// in front, e.g. `<from>-<to>/<every>[+<hold>]:<key>`) presses it again
    /// every `<every>` seconds, each press `<hold>` long (0.2 s by default),
    /// e.g. `2-120/1:Enter` to get through menus a second after they are
    /// ready, not up to a period late, or `2-200/3+2.5:Enter` to hold long
    /// enough to skip a hold-to-skip cutscene. A key is a letter, a digit, or
    /// `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`, `Left`, `Right` (the
    /// stand-in pad's table maps them to buttons).
    ///
    /// `TARPON_KEYS_FILE=<path>`: one key name per line (as above), each
    /// pressed for 0.2 s once its line is complete (newline-terminated), in
    /// order, so a script watching the log can press a key exactly when a
    /// screen is ready (`Add-Content <path> Enter`); a line still being
    /// written is left for the next look.
    ///
    /// In every build, so that unattended runs can get past the title's
    /// prompts; unset, it holds nothing.
    fn scripted() -> Vec<u8> {
        static SCRIPT: LazyLock<(Instant, Vec<Scripted>)> = LazyLock::new(|| {
            let list = std::env::var("TARPON_KEYS").unwrap_or_default();
            (Instant::now(), parse_script(&list))
        });
        static FILE: LazyLock<Option<std::ffi::OsString>> =
            LazyLock::new(|| std::env::var_os("TARPON_KEYS_FILE"));
        static KEYS_FILE: LazyLock<Mutex<FileKeys>> =
            LazyLock::new(|| Mutex::new(FileKeys::default()));
        let (start, keys) = &*SCRIPT;
        let now = start.elapsed();
        let mut down = held_at(keys, now);
        if let Some(file) = FILE.as_ref() {
            let mut asked = lock(&KEYS_FILE);
            asked.poll(std::path::Path::new(file), now);
            if let Some(vk) = asked.take_held(now)
                && !down.contains(&vk)
            {
                down.push(vk);
            }
        }
        down
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use tarpon_loader::Provenance;
    use tarpon_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        scripted: Vec<KeyState>,
        rumble: Vec<(usize, u16, u16)>,
        kbm: Option<KbmHost>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().scripted.clone()
        }
        fn kbm(&mut self) -> Option<KbmHost> {
            self.0.lock().unwrap().kbm
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))));
        hub.poll();
        (hub, host)
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn a_gamepad_reading_survives_255_changes_and_expires_on_the_next() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[1] = Some(PadState {
            left_x: -1.0,
            ..Default::default()
        });
        hub.poll();
        let first = current(hub, GAMEPAD_KIND, 1).unwrap();

        // One device changes between frames while the title keeps its last reading.
        for i in 0..255 {
            let x = if i % 2 == 0 { 1.0 } else { -1.0 };
            host.lock().unwrap().pads[1].as_mut().unwrap().left_x = x;
            hub.poll();
        }
        let second = walk(hub, 0x28, first).unwrap();
        assert_eq!(stamp(second).1, stamp(first).1 + 1);
        assert_eq!(pad(second).left_x, 1.0);

        host.lock().unwrap().pads[1].as_mut().unwrap().left_x = -1.0;
        hub.poll();
        assert_eq!(walk(hub, 0x28, first), Err(REFERENCE_TOO_OLD));
        let third = walk(hub, 0x28, second).unwrap();
        assert_eq!(stamp(third).1, stamp(second).1 + 1);
        assert_eq!(pad(third).left_x, -1.0);
        for r in [first, second, third] {
            release(r);
        }
    }

    #[test]
    fn with_no_device_readings_are_walked_across_devices_in_time_order() {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let any = |hub: &Hub, offset, from, kind| {
            let mut out = std::ptr::null();
            let walk = slot::<Walk, _>(&hub.object, offset);
            result(
                walk(&hub.object, from, kind, std::ptr::null(), &mut out),
                out,
            )
        };
        let both = GAMEPAD_KIND | KEYBOARD_KIND;
        let tick = || std::thread::sleep(Duration::from_millis(2));
        let (hub, host) = fake();
        // The first poll: the stand-in pad and the keyboard, at one time.
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let no_keys = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        let pad_a = current(hub, GAMEPAD_KIND, 1).unwrap();
        tick();
        host.lock().unwrap().keys = vec![key(b'W')];
        hub.poll();
        let w = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let pad_b = current(hub, GAMEPAD_KIND, 1).unwrap();

        let order = [stand_in, no_keys, pad_a, w, pad_b];
        for pair in order.windows(2) {
            assert_eq!(any(hub, 0x28, pair[0], both), Ok(pair[1]));
            assert_eq!(any(hub, 0x30, pair[1], both), Ok(pair[0]));
        }
        assert_eq!(any(hub, 0x30, stand_in, both), Err(READING_NOT_FOUND));
        assert_eq!(any(hub, 0x28, pad_b, both), Err(READING_NOT_FOUND));
        // Only gamepads: the keyboard's readings are skipped.
        assert_eq!(any(hub, 0x28, stand_in, GAMEPAD_KIND), Ok(pad_a));
        assert_eq!(any(hub, 0x28, pad_a, GAMEPAD_KIND), Ok(pad_b));
        assert_eq!(any(hub, 0x30, pad_a, GAMEPAD_KIND), Ok(stand_in));
        // Naming the device keeps the walk on it.
        assert_eq!(walk(hub, 0x30, pad_a), Err(READING_NOT_FOUND));
        for r in order {
            release(r);
        }
    }

    fn forward_key() -> KeyState {
        key(if is_azerty_layout() { b'Z' } else { b'W' })
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![forward_key(), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    /// A key with the scan code of its physical place (US names).
    fn scan(scan_code: u32, virtual_key: u8) -> KeyState {
        KeyState {
            scan_code,
            virtual_key,
            ..Default::default()
        }
    }

    fn kbm_hub(host_kbm: KbmHost) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let (hub, host) = fake();
        host.lock().unwrap().kbm = Some(host_kbm);
        hub.state().kbm = Some(kbm_input::Kbm::new(tarpon_core::kbm::Mode::Pad));
        hub.kbm_on.store(true, Ordering::Release);
        (hub, host)
    }

    fn focused() -> KbmHost {
        KbmHost {
            focused: true,
            ..Default::default()
        }
    }

    fn stand_in(hub: &Hub) -> PadState {
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let p = pad(r);
        release(r);
        p
    }

    #[test]
    fn with_the_switch_off_the_stand_in_pad_is_todays_over_a_key_sequence() {
        // No engine, and the source is never asked about keyboard and mouse.
        struct NoKbm(Arc<Mutex<FakeHost>>);
        impl Source for NoKbm {
            fn pad(&mut self, slot: usize) -> Option<PadState> {
                self.0.lock().unwrap().pads[slot]
            }
            fn keys(&mut self) -> Vec<KeyState> {
                self.0.lock().unwrap().keys.clone()
            }
            fn kbm(&mut self) -> Option<KbmHost> {
                panic!("asked for keyboard and mouse play while it is off");
            }
            fn rumble(&mut self, _: usize, _: u16, _: u16) {}
        }
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(NoKbm(Arc::clone(&host))));
        assert!(hub.state().kbm.is_none());
        let sequence: [&[u8]; 6] = [
            &[b'W'],
            &[b'W', b'D', 0x0D],
            &[b'Z', b'L', b'I'],
            &[],
            &[0x1B, 0x09, b'C'],
            &[b'Q', b'E', b'F', b'H', 0x26],
        ];
        for keys in sequence {
            let states: Vec<KeyState> = keys.iter().map(|k| key(*k)).collect();
            host.lock().unwrap().keys = states.clone();
            hub.poll();
            assert_eq!(stand_in(hub), fallback(&states), "{keys:?}");
        }
    }

    /// Sets this thread's clock for the hub (µs).
    fn at(us: u64) {
        TEST_CLOCK.with(|c| c.set(Some(us)));
    }

    #[test]
    fn a_german_y_cap_and_a_us_z_make_the_same_pad() {
        // Menu layout through F6 (three presses), where the Z place is LT.
        // A fixed clock: the pad's reading is an average over time, so two
        // runs only agree when they poll at the same times.
        fn run(vk: u8) -> PadState {
            let (hub, host) = kbm_hub(focused());
            let mut t = 1_000_000;
            at(t);
            hub.poll();
            for _ in 0..3 {
                t += 20_000;
                at(t);
                host.lock().unwrap().keys = vec![scan(0x40, 0x75)];
                hub.poll();
                t += 20_000;
                at(t);
                host.lock().unwrap().keys = vec![];
                hub.poll();
            }
            stand_in(hub);
            t += 20_000;
            at(t);
            host.lock().unwrap().keys = vec![scan(0x2C, vk)];
            hub.poll();
            stand_in(hub)
        }
        let (german, us) = (run(b'Y'), run(b'Z'));
        assert_eq!(german, us);
        assert_eq!(german.left_trigger, 1.0);
    }

    #[test]
    fn keys_join_a_connected_pad_without_overriding_it() {
        let (hub, host) = kbm_hub(focused());
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            right_x: 0.9,
            right_y: -0.3,
            ..Default::default()
        });
        // The first poll with the window live lets the engine start: what is
        // held at that moment stays dead until let go (a key held while the
        // window got focus is not a press), so the keys come after it.
        at(1_000_000);
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 0).unwrap();
        release(r);
        // A read since the last poll, and more than the latch's hold ago.
        at(1_020_000);
        host.lock().unwrap().keys = vec![scan(0x11, b'W'), scan(0x39, b' ')];
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 0).unwrap();
        let p = pad(r);
        release(r);
        assert_eq!((p.right_x, p.right_y), (0.9, -0.3));
        assert_eq!(p.left_y, 1.0, "W on foot is forward");
        assert_eq!(p.buttons & B, B, "the pad's own button stays");
        assert_ne!(p.buttons & X, 0, "space jumps");
        // No pad appears for the keys and none goes away.
        assert!(current(hub, GAMEPAD_KIND, FALLBACK).is_err());
    }

    #[test]
    fn keys_make_the_stand_in_pad_and_the_window_losing_focus_makes_it_neutral() {
        let (hub, host) = kbm_hub(focused());
        at(1_000_000);
        hub.poll();
        stand_in(hub);
        at(1_020_000);
        host.lock().unwrap().keys = vec![scan(0x11, b'W')];
        hub.poll();
        assert_eq!(stand_in(hub).left_y, 1.0);
        at(1_040_000);
        host.lock().unwrap().kbm = Some(KbmHost::default());
        hub.poll();
        assert_eq!(stand_in(hub), PadState::default());
    }

    #[test]
    fn an_unread_press_does_not_outlive_the_window_losing_focus() {
        // Space is pressed and let go between two reads of the title; then
        // the window loses focus. The title's next read must be neutral, not
        // the press the latch still held for it.
        let (hub, host) = kbm_hub(focused());
        host.lock().unwrap().keys = vec![scan(0x39, b' ')];
        hub.poll();
        host.lock().unwrap().keys = vec![];
        hub.poll();
        host.lock().unwrap().kbm = Some(KbmHost::default());
        hub.poll();
        assert_eq!(stand_in(hub), PadState::default());
    }

    /// Every key name must be reachable the way the host's key poll finds
    /// keys: it asks the system about each virtual key (0x08..=0xFE except
    /// the generic Shift, Ctrl and Alt), takes the scan code the host's own
    /// table gives it, and the hub turns that into a key. A name no virtual
    /// key leads to is a key the player could never press. (Wine's Mac driver
    /// marks no arrow as extended, and answers the other way round,
    /// scan to virtual key, wrongly for the left Alt: only this direction
    /// is the one the poll takes.)
    #[cfg(windows)]
    #[test]
    fn every_key_name_survives_the_hosts_key_tables() {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VK_TO_VSC_EX, MapVirtualKeyW};
        let mut reached = std::collections::BTreeSet::new();
        for vk in (0x08..=0xFE_u32).filter(|vk| !(0x10..=0x12).contains(vk)) {
            // SAFETY: a plain table lookup.
            let scan = unsafe { MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX) };
            if let Some(key) = tarpon_core::kbm::keys::Key::from_host(scan, vk as u8) {
                reached.insert(key);
            }
        }
        // The six modifiers by their own virtual keys: the host's tables may
        // answer the scan code of the left one for the right one (Wine's Mac
        // driver ignores the 0xE0 prefix there), the virtual key decides.
        for (vk, name) in [
            (0xA0u32, "ShiftLeft"),
            (0xA1, "ShiftRight"),
            (0xA2, "ControlLeft"),
            (0xA3, "ControlRight"),
            (0xA4, "AltLeft"),
            (0xA5, "AltRight"),
        ] {
            // SAFETY: a plain table lookup.
            let scan = unsafe { MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX) };
            assert_eq!(
                tarpon_core::kbm::keys::Key::from_host(scan, vk as u8),
                tarpon_core::kbm::keys::Key::parse(name),
                "{name}: vk {vk:#x} scan {scan:#x}"
            );
        }
        let bad: Vec<&str> = tarpon_core::kbm::keys::Key::keyboard_names()
            .filter(|(_, key)| !reached.contains(key))
            .map(|(name, _)| name)
            .collect();
        assert!(bad.is_empty(), "no virtual key leads to: {bad:?}");
    }

    #[test]
    fn a_stuck_poll_frees_the_cursor_after_three_seconds_only() {
        assert!(!poll_stuck_frees_cursor(0, 9000));
        assert!(!poll_stuck_frees_cursor(1000, 3999));
        assert!(poll_stuck_frees_cursor(1000, 4000));
        assert!(!poll_stuck_frees_cursor(5000, 4000));
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(
                &hub.object,
                std::ptr::null(),
                GAMEPAD_KIND,
                1,
                0,
                context,
                Some(slow),
                &mut token
            ),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(
            !unregister(&hub.object, token, 5000),
            "times out while it runs"
        );
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    const NO_RULES: RumbleRules = RumbleRules {
        dedupe: false,
        gap: None,
    };

    fn speeds(next: Next) -> Vec<(usize, u16, u16)> {
        match next {
            Next::Send(send) => send.into_iter().map(|(s, (l, h, _))| (s, l, h)).collect(),
            Next::Wait(_) => Vec::new(),
        }
    }

    /// A slot's newer rumble replaces one not
    /// yet sent, slots stay apart, and a slot past the pads is ignored.
    #[test]
    fn queued_rumbles_keep_the_newest_per_slot() {
        fn host(_: usize, _: u16, _: u16) -> bool {
            true
        }
        let r = Rumbles::new();
        r.post(0, 1, 2, host);
        r.post(0, 3, 4, host);
        r.post(2, 5, 6, host);
        r.post(PADS, 7, 8, host);
        let now = Instant::now();
        let mut slots = r.slots.lock().unwrap();
        let next = Rumbles::next(&mut slots, now, NO_RULES);
        assert_eq!(speeds(next), vec![(0, 3, 4), (2, 5, 6)]);
        // Taken means sent: nothing is left to send.
        assert_eq!(Rumbles::next(&mut slots, now, NO_RULES), Next::Wait(None));
        drop(slots);
        r.post(1, 9, 9, host);
        let next = Rumbles::next(&mut r.slots.lock().unwrap(), now, NO_RULES);
        assert_eq!(speeds(next), vec![(1, 9, 9)]);
    }

    /// Dedupe: a rumble asking a slot for the speeds it has is not sent
    /// (Wine's XInput drops it too), unless the host did not take the last
    /// one (no pad in the slot then): that slot forgets what it had.
    #[test]
    fn a_rumble_the_slot_already_has_is_not_sent() {
        fn host(_: usize, _: u16, _: u16) -> bool {
            true
        }
        let rules = RumbleRules {
            dedupe: true,
            gap: None,
        };
        let r = Rumbles::new();
        let now = Instant::now();
        r.post(0, 5, 6, host);
        assert_eq!(
            speeds(Rumbles::next(&mut r.slots.lock().unwrap(), now, rules)),
            vec![(0, 5, 6)]
        );
        r.post(0, 5, 6, host);
        assert_eq!(
            Rumbles::next(&mut r.slots.lock().unwrap(), now, rules),
            Next::Wait(None)
        );
        // A change back and forth before the thread looks: the slot has
        // what was asked last, nothing is sent.
        r.post(0, 7, 7, host);
        r.post(0, 5, 6, host);
        assert_eq!(
            Rumbles::next(&mut r.slots.lock().unwrap(), now, rules),
            Next::Wait(None)
        );
        r.post(0, 0, 0, host);
        assert_eq!(
            speeds(Rumbles::next(&mut r.slots.lock().unwrap(), now, rules)),
            vec![(0, 0, 0)]
        );
        // The host failed it: the same speeds go again.
        r.slots.lock().unwrap().sent[0] = None;
        r.post(0, 0, 0, host);
        assert_eq!(
            speeds(Rumbles::next(&mut r.slots.lock().unwrap(), now, rules)),
            vec![(0, 0, 0)]
        );
    }

    /// The rate limit: within the gap a change waits (the newest replaces
    /// it) and goes once the gap has passed; other slots are not held.
    #[test]
    fn the_rate_limit_delays_and_keeps_the_newest() {
        fn host(_: usize, _: u16, _: u16) -> bool {
            true
        }
        let gap = Duration::from_millis(100);
        let rules = RumbleRules {
            dedupe: true,
            gap: Some(gap),
        };
        let r = Rumbles::new();
        let t0 = Instant::now();
        r.post(0, 1, 1, host);
        assert_eq!(
            speeds(Rumbles::next(&mut r.slots.lock().unwrap(), t0, rules)),
            vec![(0, 1, 1)]
        );
        r.post(0, 2, 2, host);
        r.post(0, 3, 3, host);
        r.post(1, 4, 4, host);
        let t1 = t0 + Duration::from_millis(30);
        assert_eq!(
            speeds(Rumbles::next(&mut r.slots.lock().unwrap(), t1, rules)),
            vec![(1, 4, 4)]
        );
        assert_eq!(
            Rumbles::next(&mut r.slots.lock().unwrap(), t1, rules),
            Next::Wait(Some(Duration::from_millis(70)))
        );
        let t2 = t0 + gap;
        assert_eq!(
            speeds(Rumbles::next(&mut r.slots.lock().unwrap(), t2, rules)),
            vec![(0, 3, 3)]
        );
    }

    /// The process ends: running motors get speeds 0 past the rate limit,
    /// stopped ones nothing, and the stop waits for the host.
    #[test]
    fn the_exit_stops_running_motors() {
        static SENT: Mutex<Vec<(usize, u16, u16)>> = Mutex::new(Vec::new());
        fn host(slot: usize, low: u16, high: u16) -> bool {
            SENT.lock().unwrap().push((slot, low, high));
            true
        }
        static R: Rumbles = Rumbles::new();
        let rules = RumbleRules {
            dedupe: true,
            gap: Some(Duration::from_secs(3600)),
        };
        std::thread::spawn(move || R.serve(rules));
        R.post(0, 9, 9, host);
        R.post(1, 0, 0, host);
        R.post(2, 1, 1, host);
        let until = Instant::now() + Duration::from_secs(5);
        while SENT.lock().unwrap().len() < 3 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        // Slot 2 asked for a rumble the hour-long gap after its first one
        // still holds back (a slot that never sent has no gap to wait).
        R.post(2, 4, 4, host);
        R.post(2, 5, 5, host);
        let (stopped, taken) = R.stop_all(Duration::from_secs(5));
        assert_eq!((stopped, taken), (2, true));
        let mut sent = SENT.lock().unwrap().clone();
        sent.sort();
        assert_eq!(
            sent,
            vec![(0, 0, 0), (0, 9, 9), (1, 0, 0), (2, 0, 0), (2, 1, 1)]
        );
    }

    /// A rumble whose host call blocks holds no lock a pad read needs: the
    /// thread sends it while the queue takes newer ones.
    #[test]
    fn a_blocked_host_rumble_does_not_hold_the_queue() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static RELEASE: AtomicBool = AtomicBool::new(false);
        static SENT: Mutex<Vec<(usize, u16, u16)>> = Mutex::new(Vec::new());
        fn blocking(slot: usize, low: u16, high: u16) -> bool {
            while !RELEASE.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            SENT.lock().unwrap().push((slot, low, high));
            true
        }
        static R: Rumbles = Rumbles::new();
        std::thread::spawn(|| R.serve(NO_RULES));
        R.post(0, 1, 1, blocking);
        // Once the thread has taken it, it is in the blocked call; posting
        // returns at once.
        while R.slots.lock().unwrap().pending[0].is_some() {
            std::thread::sleep(Duration::from_millis(1));
        }
        let asked = Instant::now();
        R.post(0, 2, 2, blocking);
        R.post(0, 3, 3, blocking);
        assert!(asked.elapsed() < Duration::from_millis(100));
        RELEASE.store(true, Ordering::Release);
        let until = Instant::now() + Duration::from_secs(5);
        while SENT.lock().unwrap().len() < 2 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        // The first, then only the newest of the two posted meanwhile.
        assert_eq!(*SENT.lock().unwrap(), vec![(0, 1, 1), (0, 3, 3)]);
    }

    #[test]
    fn a_stuck_poll_is_warned_at_3_s_then_at_doublings() {
        assert_eq!(poll_stuck(0, 5000, 0), 0);
        assert_eq!(poll_stuck(1000, 3000, 0), 0);
        assert_eq!(poll_stuck(1000, 4000, 0), 3000);
        assert_eq!(poll_stuck(1000, 5000, 3000), 3000);
        assert_eq!(poll_stuck(1000, 7000, 3000), 6000);
        // Back: the next stuck poll starts again.
        assert_eq!(poll_stuck(0, 8000, 6000), 0);
    }

    /// The boat-start freeze of 13 Dec: the input poll held the source's
    /// lock inside a host read that never returned, and a title thread's
    /// rumble waited for that lock. A source with a host call of its own
    /// is rumbled without the lock: the rumble returns while the lock is
    /// held, and reaches the host through the rumble thread.
    #[test]
    fn a_rumble_does_not_wait_for_a_poll_stuck_in_the_host() {
        static SENT: Mutex<Vec<(usize, u16, u16)>> = Mutex::new(Vec::new());
        fn host_call(slot: usize, low: u16, high: u16) -> bool {
            SENT.lock().unwrap().push((slot, low, high));
            true
        }
        struct Stuck;
        impl Source for Stuck {
            fn pad(&mut self, _: usize) -> Option<PadState> {
                None
            }
            fn keys(&mut self) -> Vec<KeyState> {
                Vec::new()
            }
            fn rumble(&mut self, _: usize, _: u16, _: u16) {
                panic!("a host rumble went through the locked source");
            }
            fn rumbler(&self) -> Rumbler {
                Rumbler::Host(host_call)
            }
        }
        let hub = Hub::new(Box::new(Stuck));
        // The poll, stuck in a host read, holds the source's lock.
        let held = lock(&hub.source);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            send_rumble(hub, 1, 7, 9);
            done_tx.send(()).unwrap();
        });
        assert!(
            done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "the rumble waited for the source's lock"
        );
        let until = Instant::now() + Duration::from_secs(5);
        while SENT.lock().unwrap().is_empty() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(held);
        assert_eq!(*SENT.lock().unwrap(), vec![(1, 7, 9)]);
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }

    #[test]
    fn scripted_keys_merge_into_connected_host_pad() {
        let (hub, host) = fake();
        let physical = PadState {
            buttons: B,
            left_x: -0.5,
            ..Default::default()
        };
        {
            let mut h = host.lock().unwrap();
            h.pads[1] = Some(physical);
            h.scripted = vec![key(0x0D), forward_key(), key(b'C')];
        }
        hub.poll();

        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: B | A,
                left_x: -0.5,
                left_y: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);

        host.lock().unwrap().scripted.clear();
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(r), physical);
        release(r);
    }

    #[test]
    fn switched_off_receiver_does_not_hide_the_keyboard_stand_in() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        // A receiver answering with an all-zero state while its pad is off
        // stays disconnected and leaves the keyboard stand-in active.
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));

        host.lock().unwrap().keys = vec![key(0x0D), forward_key()];
        hub.poll();
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(stand_in),
            PadState {
                buttons: A,
                left_y: 1.0,
                ..Default::default()
            }
        );
        release(stand_in);

        // Scripted diagnostic keys drive the stand-in without latching the
        // idle receiver slot as an active physical controller.
        {
            let mut h = host.lock().unwrap();
            h.keys.clear();
            h.scripted = vec![key(b'X')];
        }
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        let scripted_r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(scripted_r).buttons, X);
        release(scripted_r);

        host.lock().unwrap().scripted.clear();
        hub.poll();
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);

        // Turning the pad on and pressing a button connects slot 0, drops the
        // stand-in, and preserves that first press as the current reading.
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(0, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );
        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
        let first = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(first).buttons, B);
        release(first);

        // Releasing the button back to rest keeps slot 0 connected.
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        let idle = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(idle), PadState::default());
        release(idle);

        // Unplugging clears `seen_input` so a later neutral receiver on the
        // same slot does not take the stand-in away again.
        host.lock().unwrap().pads[0] = None;
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));

        {
            let mut h = host.lock().unwrap();
            h.pads[0] = Some(PadState::default());
            h.keys = vec![key(0x0D)];
        }
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        let back = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(back).buttons, A);
        release(back);
    }

    #[test]
    fn input_latch_delivers_tap_once_preserves_held_and_clears_release() {
        let (hub, host) = fake();
        let set_pad = |buttons| {
            host.lock().unwrap().pads[1] = Some(PadState {
                buttons,
                left_x: 0.1,
                ..Default::default()
            });
        };
        let read_pad = |device| {
            let r = current(hub, GAMEPAD_KIND, device).unwrap();
            let buttons = pad(r).buttons;
            release(r);
            buttons
        };
        let tap_pad = || {
            set_pad(A);
            hub.poll();
            set_pad(0);
            hub.poll();
        };

        set_pad(0);
        hub.poll();
        // Default (off): a tap that ends before the title polls is missed.
        tap_pad();
        assert_eq!(read_pad(1), 0);

        // Enabled: a tap between two polls is delivered once, then cleared.
        hub.state().filter = filter::for_tests(Some(0), 0.0);
        hub.poll();
        assert_eq!(read_pad(1), 0);
        tap_pad();
        assert_eq!(read_pad(1), A, "tap observed on next reading");
        hub.poll();
        assert_eq!(read_pad(1), 0, "cleared once read and released");
        hub.poll();
        assert_eq!(read_pad(1), 0);

        // Held button stays down across readings and clears after release.
        set_pad(B);
        for _ in 0..3 {
            hub.poll();
            assert_eq!(read_pad(1), B);
        }
        set_pad(0);
        hub.poll();
        assert_eq!(read_pad(1), 0);

        // Disconnect physical pad so fallback keyboard pad is active, then tap Enter (A).
        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(read_pad(FALLBACK), 0);
        host.lock().unwrap().keys = vec![key(0x0D)];
        hub.poll();
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(read_pad(FALLBACK), A, "fallback pad tap latched");
        hub.poll();
        assert_eq!(read_pad(FALLBACK), 0, "fallback pad tap cleared");
    }

    #[test]
    fn historical_temporal_reading_keeps_an_unread_tap_latched() {
        let (hub, _) = fake();
        hub.state().filter = filter::for_tests(Some(0), 0.0);
        let index = 1;
        let sample = |timestamp, buttons| {
            let mut state = hub.state();
            let host = PadState {
                buttons,
                ..Default::default()
            };
            let latched = state.filter.latch(index, Some(host), timestamp);
            state.update(
                &hub.devices,
                index,
                latched.map(Value::Pad),
                timestamp,
                &mut Vec::new(),
            );
        };
        let read_at = |timestamp| {
            type Temporal = extern "system" fn(This, u64, *const Device, Out) -> HRESULT;
            let mut out = std::ptr::null();
            let hr = slot::<Temporal, _>(&hub.object, 0x38)(
                &hub.object,
                timestamp,
                &hub.devices[index],
                &mut out,
            );
            let reading = result(hr, out).unwrap();
            let buttons = pad(reading).buttons;
            release(reading);
            buttons
        };

        sample(10, 0);
        sample(20, A);
        sample(30, 0);
        assert_eq!(read_at(10), 0);

        sample(40, 0);
        assert_eq!(
            read_at(40),
            A,
            "the historical read did not observe the tap"
        );

        sample(50, 0);
        assert_eq!(read_at(50), 0, "reading the latest state consumed the tap");
    }

    #[test]
    fn stick_deadzone_filters_host_pad_through_hub_poll() {
        let (hub, host) = fake();
        hub.state().filter = filter::for_tests(None, 0.25);
        host.lock().unwrap().pads[0] = Some(PadState {
            left_x: 0.15,
            left_y: -0.15,
            right_x: 0.0,
            right_y: 0.625,
            ..Default::default()
        });
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 0).unwrap();
        let state = pad(r);
        release(r);
        assert_eq!((state.left_x, state.left_y), (0.0, 0.0));
        assert!(state.right_x == 0.0 && (state.right_y - 0.5).abs() < 1e-6);
    }
}

/// Sizes and offsets as the GDK 2610 headers lay them out (a C++ probe
/// compiled against them).
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_gdk() {
        assert_layout!(PadState, 28, {
            buttons: 0, left_trigger: 4, right_trigger: 8, left_x: 12, left_y: 16, right_x: 20,
            right_y: 24,
        });
        assert_layout!(KeyState, 12, { scan_code: 0, code_point: 4, virtual_key: 8, dead_key: 9 });
        assert_layout!(DeviceInfo, 320, {
            size: 0, vendor: 4, product: 6, revision: 8, interface: 10, collection: 11, usage: 12,
            versions: 16, id: 32, root_id: 64, family: 96, capabilities: 100, supported_input: 104,
            rumble_motors: 108, rest: 112,
        });
    }
}

#[cfg(test)]
mod raw {
    use super::*;

    /// No raw reports: false, and the title's pointer is cleared.
    #[test]
    fn raw_reports_are_absent_and_cleared() {
        let mut report = 0x1234 as *mut c_void;
        assert!(!raw_report(std::ptr::null(), &mut report));
        assert!(report.is_null());
        assert!(!raw_report(std::ptr::null(), std::ptr::null_mut()));
    }
}
