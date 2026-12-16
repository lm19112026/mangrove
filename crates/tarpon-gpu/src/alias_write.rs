//! The copy-back through a second view of the same physical pages
//! (`TARPON_COPY_BACK_ALIAS=1`).
//!
//! Title memory is, for the most part, views of the runtime's physical-page
//! sections (`tarpon_hle`'s xmem). The runtime holds one more, always
//! read-write view of every section (its whole-section view, which
//! DirectStorage writes through) that no guard ever protects. What the
//! shaders wrote goes back into title memory through that view:
//!
//! - the title's own view stays guarded (read-only): no opening, no
//!   re-guarding, no protection call, no wait on the guards' locks;
//! - the page's bytes are the same physical bytes, so the title reads what
//!   was written exactly as before;
//! - our write is no write of the title's: the page's changed bit in the
//!   copy being written back is untouched (the `MarkedKept` rule skips pages
//!   the title wrote, and must not mistake ours for one), and the other
//!   trackers holding the pages (and the addresses showing them elsewhere)
//!   are marked changed with their guards left on
//!   ([`crate::watch::written_aside`]).
//!
//! The runtime's hook says whether it can write a range this way (every page
//! of it shown by a view or its soft page table); a range it cannot is
//! written as before, with the pages opened.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// What the runtime gives.
pub struct AliasHooks {
    /// Writes `len` bytes from `src` to title memory at `at` through the
    /// pages' own read-write view. All or nothing: false (nothing written)
    /// if a page of the range is not one a view or the soft table shows.
    pub write: fn(usize, *const u8, usize) -> bool,
}

static HOOKS: OnceLock<AliasHooks> = OnceLock::new();

/// Installs the runtime's hook.
pub fn use_alias_writes(hooks: AliasHooks) {
    let _ = HOOKS.set(hooks);
}

/// `TARPON_COPY_BACK_ALIAS=1`: the copy-back writes through the second view
/// where the runtime has one. Off by default.
pub(crate) fn enabled() -> bool {
    mode() != 0
}

/// 0 off, 1 on, 2 `TARPON_COPY_BACK_ALIAS=check`: on, and each span written
/// is read back through the title's own view and compared.
fn mode() -> u8 {
    static SW: crate::ab::Switch = crate::ab::Switch::new("TARPON_COPY_BACK_ALIAS");
    match base_mode() {
        // Toggled by `TARPON_AB`: a landing's copy-back is self-contained (written-aside
        // pages stay guarded, opened pages are guarded again inside the same call), so a
        // flip between landings leaves nothing behind; a call reads the mode once.
        1 if SW.on() => 1,
        1 => 0,
        m => m,
    }
}

/// The environment's mode (the check mode stays env-only), or on when `TARPON_AB` lists the
/// switch.
fn base_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    static SW: crate::ab::Switch = crate::ab::Switch::new("TARPON_COPY_BACK_ALIAS");
    *MODE.get_or_init(|| {
        let v = std::env::var("TARPON_COPY_BACK_ALIAS").ok();
        let m = match v.as_deref() {
            Some("check") => 2,
            _ if SW.requested() => 1,
            _ => 0,
        };
        if m != 0 && !crate::watch::fault_tracking() {
            return 0;
        }
        if m != 0 {
            tracing::info!(
                mode = m,
                "what shaders wrote goes back into title memory through a second, read-write view of its pages, no opening and no re-guarding (TARPON_COPY_BACK_ALIAS)"
            );
        }
        m
    })
}

/// Writes `[at, at + len)` from `src` through the second view: whether it
/// did (nothing written if not).
pub(crate) fn write(at: usize, src: *const u8, len: usize) -> bool {
    let done = HOOKS.get().is_some_and(|h| (h.write)(at, src, len));
    if done && mode() == 2 {
        check(at, src, len);
    }
    done
}

static CHECKED: AtomicU64 = AtomicU64::new(0);
static MISMATCHES: AtomicU64 = AtomicU64::new(0);

/// Reads `[at, at + len)` through the title's own view and compares it with
/// what was written. A title thread writing the same bytes in between shows
/// as a difference too (rare; the first few are logged with their address).
fn check(at: usize, src: *const u8, len: usize) {
    let mut title = vec![0u8; len];
    if !crate::host::read_into(at as *const u8, &mut title) {
        return;
    }
    CHECKED.fetch_add(1, Ordering::Relaxed);
    // SAFETY: the caller's `len` bytes at `src`.
    let wrote = unsafe { std::slice::from_raw_parts(src, len) };
    if let Some(i) = title.iter().zip(wrote).position(|(a, b)| a != b) {
        let n = MISMATCHES.fetch_add(1, Ordering::Relaxed);
        if n < 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                len,
                first = format_args!("{:#x}", at + i),
                "TARPON_COPY_BACK_ALIAS=check: the title's view reads other bytes than the second view wrote"
            );
        }
    }
}

/// Spans checked and spans that differed since the last call; `None` unless
/// the check mode is on.
pub(crate) fn take_check() -> Option<(u64, u64)> {
    (mode() == 2).then(|| {
        (
            CHECKED.swap(0, Ordering::Relaxed),
            MISMATCHES.swap(0, Ordering::Relaxed),
        )
    })
}
