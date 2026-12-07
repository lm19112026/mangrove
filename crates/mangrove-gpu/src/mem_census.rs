//! GPU memory census (`MANGROVE_MEM_CENSUS=1`, off by default; print only).
//!
//! The diagnostics lines name host textures, host buffer copies and the
//! aliased title regions; at a run's low point they leave ~3 GB of what
//! D3DMetal itself reports in use unnamed. This module adds, at each frame
//! report:
//! - the bytes every creation site has made since the start, by kind and
//!   call site (the buffer makers take the caller's location), top first,
//!   with the bytes made since the last report;
//! - the live sizes of registries no line reports: the views' arena, the
//!   view bitmaps, the widened copies, the exact copies.
//!
//! Creations are not followed to their release (D3D12 objects give no
//! safe hook): "made" is an upper bound of what a site holds. Three
//! counts close part of that gap:
//! - what waits to be freed: the retire queue (objects kept for
//!   `bury_lag` submissions) and the release thread's backlog (sent to it,
//!   not yet dropped), in objects and in bytes of those of a known type,
//!   with each one's peak since the last report;
//! - what two sites' objects hold while they live ([`Live`]): the clamp
//!   argument chunks and the lists' indirect-argument buffers, the two
//!   sites whose made bytes grow without levelling off. A token counts the
//!   object our code keeps, not the clones of its buffer kept until a list
//!   is reset or a submission retires.

#![cfg_attr(not(windows), allow(dead_code))]
use std::collections::HashMap;
use std::panic::Location;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the census runs (`MANGROVE_MEM_CENSUS=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_MEM_CENSUS");
        if on {
            tracing::info!("counting GPU memory made by creation site (MANGROVE_MEM_CENSUS=1)");
        }
        on
    })
}

/// A creation site: (kind, file, line).
type Site = (&'static str, &'static str, u32);
/// Resources made, bytes made, bytes made since the last report.
type Counts = (u64, u64, u64);
/// Every site's counts.
type Made = HashMap<Site, Counts>;
static MADE: Mutex<Option<Made>> = Mutex::new(None);

/// A resource of `bytes` was made, of `kind`, at the caller.
#[track_caller]
pub(crate) fn made(kind: &'static str, bytes: u64) {
    if !on() {
        return;
    }
    let at = Location::caller();
    let mut map = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let e = map
        .get_or_insert_with(Default::default)
        .entry((kind, at.file(), at.line()))
        .or_default();
    e.0 += 1;
    e.1 += bytes;
    e.2 += bytes;
}

/// A resource described by `desc` was made, of `kind`, at the caller: its
/// size is what the device allocates for it.
#[cfg(windows)]
#[track_caller]
pub(crate) fn made_desc(
    kind: &'static str,
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) {
    if !on() {
        return;
    }
    // SAFETY: a plain query on a valid description.
    let info = unsafe { device.GetResourceAllocationInfo(0, std::slice::from_ref(desc)) };
    made(kind, info.SizeInBytes);
}

/// A queue of objects waiting to be freed.
#[derive(Clone, Copy)]
pub(crate) enum Queue {
    /// Kept for `bury_lag` submissions (`crate::host::retire_any`).
    Retired = 0,
    /// Sent to the release thread, not yet dropped there
    /// (`crate::host::release_later`).
    Release = 1,
}

/// What an object counts in a queue: (objects, of them those of a type the
/// census does not know). No bytes: sized by their descriptions, retired
/// objects summed to ~1.3 million MB against 7.3 GB of video memory (mc2-count,
/// 2 Dec), so a byte figure here would be wrong.
pub(crate) type Size = (u64, u64);

static WAIT_OBJECTS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static WAIT_UNKNOWN: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// `size` entered `queue`.
pub(crate) fn waiting(queue: Queue, size: Size) {
    let q = queue as usize;
    WAIT_OBJECTS[q].fetch_add(size.0, Relaxed);
    WAIT_UNKNOWN[q].fetch_add(size.1, Relaxed);
}

/// `size` left `queue`.
pub(crate) fn left(queue: Queue, size: Size) {
    let q = queue as usize;
    WAIT_OBJECTS[q].fetch_sub(size.0, Relaxed);
    WAIT_UNKNOWN[q].fetch_sub(size.1, Relaxed);
}

/// A queue now: (objects, of them those of an unknown type).
fn queue_now(queue: Queue) -> Size {
    let q = queue as usize;
    (WAIT_OBJECTS[q].load(Relaxed), WAIT_UNKNOWN[q].load(Relaxed))
}

/// A site whose live objects [`Live`] tokens count.
#[derive(Clone, Copy)]
pub(crate) enum LiveSite {
    /// The clamp argument arenas' chunks (`ArgumentArena::alloc`).
    ArgumentChunks = 0,
    /// A host list's indirect-argument buffer (`HostList::arguments`).
    IndirectArguments = 1,
}

const LIVE_NAMES: [&str; 2] = ["argument chunks", "indirect arguments"];
static LIVE_OBJECTS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static LIVE_BYTES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Counts `bytes` as held by a site for as long as the token lives (kept
/// beside the object); counts nothing while the census is off.
pub(crate) struct Live {
    site: Option<LiveSite>,
    bytes: u64,
}

impl Live {
    pub(crate) fn new(site: LiveSite, bytes: u64) -> Self {
        if on() {
            Self::counted(site, bytes)
        } else {
            Self {
                site: None,
                bytes: 0,
            }
        }
    }

    fn counted(site: LiveSite, bytes: u64) -> Self {
        LIVE_OBJECTS[site as usize].fetch_add(1, Relaxed);
        LIVE_BYTES[site as usize].fetch_add(bytes, Relaxed);
        Self {
            site: Some(site),
            bytes,
        }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        if let Some(site) = self.site {
            LIVE_OBJECTS[site as usize].fetch_sub(1, Relaxed);
            LIVE_BYTES[site as usize].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// The frame report's lines.
pub(crate) fn log() {
    if !on() {
        return;
    }
    let mut rows: Vec<(Site, Counts)> = {
        let mut map = MADE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else { return };
        let rows = map.iter().map(|(k, v)| (*k, *v)).collect();
        for v in map.values_mut() {
            v.2 = 0;
        }
        rows
    };
    rows.sort_by_key(|(_, v)| std::cmp::Reverse(v.1));
    let mb = |b: u64| b as f64 / 1e6;
    let mut by_kind: HashMap<&str, (u64, u64)> = HashMap::new();
    for ((kind, _, _), (n, bytes, _)) in &rows {
        let e = by_kind.entry(kind).or_default();
        e.0 += n;
        e.1 += bytes;
    }
    let mut kinds: Vec<_> = by_kind.into_iter().collect();
    kinds.sort_by_key(|(_, v)| std::cmp::Reverse(v.1));
    let total: u64 = kinds.iter().map(|(_, v)| v.1).sum();
    tracing::info!(
        "GPU memory made since the start by kind (MANGROVE_MEM_CENSUS=1; an upper bound of what is held): {:.0} MB in all; {}",
        mb(total),
        kinds
            .iter()
            .map(|(k, (n, b))| format!("{k} {n} ({:.0} MB)", mb(*b)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    tracing::info!(
        "GPU memory made by site, top 12 (made in all / since the last report): {}",
        rows.iter()
            .take(12)
            .map(|((kind, file, line), (n, b, recent))| {
                format!(
                    "{kind} {}:{line} {n} ({:.0} MB / {:.0} MB)",
                    file.rsplit('/').next().unwrap_or(file),
                    mb(*b),
                    mb(*recent)
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    );
    #[cfg(windows)]
    {
        let live = crate::shadow::census_live();
        tracing::info!(
            "GPU memory held by registries no other line reports (MANGROVE_MEM_CENSUS=1): {}",
            live.iter()
                .map(|(k, n, b)| format!("{k} {n} ({:.0} MB)", mb(*b)))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let (rn, ru) = queue_now(Queue::Retired);
    let (bn, bu) = queue_now(Queue::Release);
    tracing::info!(
        "GPU memory waiting to be freed (MANGROVE_MEM_CENSUS=1): retire queue {rn} objects ({ru} of a type the census does not know), release thread backlog {bn} ({bu} of such a type); held by live objects: {}",
        (0..2)
            .map(|i| format!(
                "{} {} ({:.0} MB)",
                LIVE_NAMES[i],
                LIVE_OBJECTS[i].load(Relaxed),
                mb(LIVE_BYTES[i].load(Relaxed))
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_tokens_count_while_they_live() {
        let site = LiveSite::IndirectArguments as usize;
        let (n, b) = (
            LIVE_OBJECTS[site].load(Relaxed),
            LIVE_BYTES[site].load(Relaxed),
        );
        let token = Live::counted(LiveSite::IndirectArguments, 4096);
        assert_eq!(LIVE_OBJECTS[site].load(Relaxed), n + 1);
        assert_eq!(LIVE_BYTES[site].load(Relaxed), b + 4096);
        drop(token);
        assert_eq!(
            (
                LIVE_OBJECTS[site].load(Relaxed),
                LIVE_BYTES[site].load(Relaxed)
            ),
            (n, b)
        );
        drop(Live {
            site: None,
            bytes: 0,
        });
        assert_eq!(
            (
                LIVE_OBJECTS[site].load(Relaxed),
                LIVE_BYTES[site].load(Relaxed)
            ),
            (n, b)
        );
    }

    #[test]
    fn queues_count_what_waits() {
        // The release queue: the host's tests may use the retire queue.
        let before = queue_now(Queue::Release);
        waiting(Queue::Release, (2, 1));
        waiting(Queue::Release, (1, 0));
        left(Queue::Release, (2, 1));
        assert_eq!(queue_now(Queue::Release), (before.0 + 1, before.1));
        left(Queue::Release, (1, 0));
        assert_eq!(queue_now(Queue::Release), before);
    }
}
