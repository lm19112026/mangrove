//! `MANGROVE_TITLE_PATCHES`: a word that moves whenever one of our fences
//! reaches a new value, and wakes those who wait on it, for the poll a title
//! patch of kind `sleep-to-event` makes (`mangrove-loader`'s `title_patches`,
//! `mangrove-hle`'s `title_poll`). Off, a fence reaching a value costs one
//! relaxed load more.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

static EPOCH: AtomicU32 = AtomicU32::new(0);
static STATE: AtomicU8 = AtomicU8::new(0);

fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|v| !matches!(v.trim(), "" | "0"))
}

fn on() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = parse(std::env::var("MANGROVE_TITLE_PATCHES").ok().as_deref());
            STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

type WakeAll = unsafe extern "system" fn(*const u32);

fn wake_all() -> Option<WakeAll> {
    use windows::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_core::s;
    static WAKE: OnceLock<Option<WakeAll>> = OnceLock::new();
    *WAKE.get_or_init(|| {
        // SAFETY: ntdll's export by name, with this signature.
        unsafe {
            let ntdll = GetModuleHandleA(s!("ntdll.dll")).ok()?;
            let f = GetProcAddress(ntdll, s!("RtlWakeAddressAll"))?;
            Some(std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                WakeAll,
            >(f))
        }
    })
}

/// A fence reached a new value.
#[inline]
pub(crate) fn moved() {
    if !on() {
        return;
    }
    EPOCH.fetch_add(1, Ordering::SeqCst);
    if let Some(wake) = wake_all() {
        // SAFETY: our own word.
        unsafe { wake(EPOCH.as_ptr()) };
    }
}

/// The word [`moved`] bumps (null while `MANGROVE_TITLE_PATCHES` is off).
#[unsafe(no_mangle)]
pub extern "system" fn MangroveFenceEpoch() -> *const u32 {
    if on() {
        EPOCH.as_ptr()
    } else {
        std::ptr::null()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_a_file_name_or_nothing() {
        assert!(!parse(None));
        assert!(!parse(Some("")));
        assert!(!parse(Some("0")));
        assert!(parse(Some("Z:\\p\\a.toml")));
    }

    #[test]
    fn the_word_moves_by_one_and_is_the_exported_one() {
        // The state is process-wide: force it on for the check.
        STATE.store(2, Ordering::Relaxed);
        let before = EPOCH.load(Ordering::SeqCst);
        moved();
        assert_eq!(EPOCH.load(Ordering::SeqCst), before + 1);
        assert_eq!(MangroveFenceEpoch(), EPOCH.as_ptr().cast_const());
        STATE.store(1, Ordering::Relaxed);
        moved();
        assert_eq!(EPOCH.load(Ordering::SeqCst), before + 1, "off: no move");
        assert!(MangroveFenceEpoch().is_null());
        STATE.store(0, Ordering::Relaxed);
    }
}
