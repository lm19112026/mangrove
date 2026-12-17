//! The pad bridge: `TARPON_PAD_BRIDGE=<file>` (off by default).
//!
//! A native macOS helper (`tools/macos/padbridge`, started by
//! `tools/macos/tarpon.sh`) reads the pads through Apple's GameController
//! framework and writes their state into a small file it keeps mapped; the
//! pads are read from that file instead of XInput. Wine's XInput reads the
//! pad through its HID stack (xinput → hidclass → winebus → SDL), whose read
//! stopped being served for good in play sessions of 13 Dec (`XInputGetState`
//! never returned); a read of this file never waits on anything but the file.
//!
//! The file ([`SIZE`] bytes, little-endian):
//!
//! | offset | field |
//! |---|---|
//! | 0 | magic `MPB1` |
//! | 4 | version (1) |
//! | 8 | sequence: odd while the helper writes |
//! | 16 | helper heartbeat, Unix time in ms |
//! | 24 | 4 slots of [`SLOT_SIZE`] bytes |
//! | 104 | FNV-1a 64 of bytes 8..104 |
//!
//! A slot: flags (bit 0: a pad is there) u32, buttons u16 (XInput's
//! `wButtons` bits), left and right trigger u8 (0-255), sticks left x, left
//! y, right x, right y i16 (XInput's ranges, up positive), a change counter
//! u32. The values are XInput's, so they become the title's pad state
//! through the same conversion as XInput's ([`super::xinput_pad`]).
//!
//! A read that catches the helper writing (odd sequence, or a hash that does
//! not match) is read again; after [`TRIES`] such reads the last good state
//! stays. A heartbeat older than [`STALE_MS`] means the helper is gone: no
//! pad is there (a pad must never stay held at its last state).

// The game reads the bridge on Windows (Wine); the host build has only the tests.
#![cfg_attr(not(windows), allow(dead_code))]

use super::{KeyState, PADS, PadState, Rumbler, Source};

pub(crate) const MAGIC: u32 = u32::from_le_bytes(*b"MPB1");
pub(crate) const VERSION: u32 = 1;
pub(crate) const SIZE: usize = 128;
pub(crate) const SLOTS_AT: usize = 24;
pub(crate) const SLOT_SIZE: usize = 20;
pub(crate) const HASH_AT: usize = SLOTS_AT + PADS * SLOT_SIZE;
/// The helper's heartbeat is at most this old (it beats every 100 ms).
pub(crate) const STALE_MS: u64 = 1000;
/// Reads of a block caught mid-write before the last good state is kept.
const TRIES: usize = 3;
/// How long a read serves the four slots' polls of one input poll.
const FRESH: std::time::Duration = std::time::Duration::from_millis(1);

const _: () = assert!(HASH_AT + 8 <= SIZE);

/// One pad as the helper wrote it, in XInput's terms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RawPad {
    pub(crate) buttons: u16,
    pub(crate) left_trigger: u8,
    pub(crate) right_trigger: u8,
    pub(crate) left_x: i16,
    pub(crate) left_y: i16,
    pub(crate) right_x: i16,
    pub(crate) right_y: i16,
}

/// The whole file, checked.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Snapshot {
    pub(crate) beat_ms: u64,
    pub(crate) pads: [Option<RawPad>; PADS],
}

pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn i16_at(b: &[u8], at: usize) -> i16 {
    i16::from_le_bytes([b[at], b[at + 1]])
}
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap_or_default())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap_or_default())
}

/// Why a block is not used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Bad {
    /// Not the bridge's file, or another version of it.
    Format,
    /// Caught while the helper wrote it.
    Torn,
}

/// Checks and decodes one block as read from the file.
pub(crate) fn parse(b: &[u8; SIZE]) -> Result<Snapshot, Bad> {
    if u32_at(b, 0) != MAGIC || u32_at(b, 4) != VERSION {
        return Err(Bad::Format);
    }
    if !u64_at(b, 8).is_multiple_of(2) || fnv1a(&b[8..HASH_AT]) != u64_at(b, HASH_AT) {
        return Err(Bad::Torn);
    }
    let mut pads = [None; PADS];
    for (slot, pad) in pads.iter_mut().enumerate() {
        let s = SLOTS_AT + slot * SLOT_SIZE;
        if u32_at(b, s) & 1 == 0 {
            continue;
        }
        *pad = Some(RawPad {
            buttons: u16_at(b, s + 4),
            left_trigger: b[s + 6],
            right_trigger: b[s + 7],
            left_x: i16_at(b, s + 8),
            left_y: i16_at(b, s + 10),
            right_x: i16_at(b, s + 12),
            right_y: i16_at(b, s + 14),
        });
    }
    Ok(Snapshot {
        beat_ms: u64_at(b, 16),
        pads,
    })
}

/// Encodes a block as the helper writes it (tests; the helper is C).
#[cfg(test)]
pub(crate) fn encode(seq: u64, snap: &Snapshot) -> [u8; SIZE] {
    let mut b = [0u8; SIZE];
    b[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    b[4..8].copy_from_slice(&VERSION.to_le_bytes());
    b[8..16].copy_from_slice(&seq.to_le_bytes());
    b[16..24].copy_from_slice(&snap.beat_ms.to_le_bytes());
    for (slot, pad) in snap.pads.iter().enumerate() {
        let s = SLOTS_AT + slot * SLOT_SIZE;
        if let Some(p) = pad {
            b[s..s + 4].copy_from_slice(&1u32.to_le_bytes());
            b[s + 4..s + 6].copy_from_slice(&p.buttons.to_le_bytes());
            b[s + 6] = p.left_trigger;
            b[s + 7] = p.right_trigger;
            b[s + 8..s + 10].copy_from_slice(&p.left_x.to_le_bytes());
            b[s + 10..s + 12].copy_from_slice(&p.left_y.to_le_bytes());
            b[s + 12..s + 14].copy_from_slice(&p.right_x.to_le_bytes());
            b[s + 14..s + 16].copy_from_slice(&p.right_y.to_le_bytes());
        }
    }
    let hash = fnv1a(&b[8..HASH_AT]);
    b[HASH_AT..HASH_AT + 8].copy_from_slice(&hash.to_le_bytes());
    b
}

/// The pad of `slot` at `now_ms` (Unix ms): none when the helper's
/// heartbeat is stale.
pub(crate) fn pad_at(snap: &Snapshot, slot: usize, now_ms: u64) -> Option<PadState> {
    if now_ms.saturating_sub(snap.beat_ms) > STALE_MS {
        return None;
    }
    snap.pads.get(slot).copied().flatten().map(|p| {
        super::xinput_pad(
            p.buttons,
            p.left_trigger,
            p.right_trigger,
            [p.left_x, p.left_y, p.right_x, p.right_y],
        )
    })
}

/// `TARPON_PAD_BRIDGE`: the file as a path this process opens (a Mac
/// path starting with `/` is on Wine's `Z:`).
pub(crate) fn configured() -> Option<String> {
    let v = std::env::var("TARPON_PAD_BRIDGE").ok()?;
    let v = v.trim();
    if v.is_empty() || v == "0" {
        return None;
    }
    Some(host_path(v))
}

pub(crate) fn host_path(v: &str) -> String {
    if cfg!(windows) && v.starts_with('/') {
        format!("Z:{}", v.replace('/', "\\"))
    } else {
        v.to_string()
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Pads from the bridge's file; keys and rumble from the host source.
pub(crate) struct Bridge {
    file: std::fs::File,
    inner: Box<dyn Source>,
    last: Snapshot,
    read_at: Option<std::time::Instant>,
    /// Warned once each: bad format, stale heartbeat.
    warned_format: bool,
    warned_stale: bool,
}

impl Bridge {
    pub(crate) fn open(path: &str, inner: Box<dyn Source>) -> std::io::Result<Bridge> {
        let file = std::fs::OpenOptions::new().read(true).open(path)?;
        Ok(Bridge {
            file,
            inner,
            last: Snapshot::default(),
            read_at: None,
            warned_format: false,
            warned_stale: false,
        })
    }

    fn read_block(&self, b: &mut [u8; SIZE]) -> std::io::Result<usize> {
        #[cfg(windows)]
        {
            std::os::windows::fs::FileExt::seek_read(&self.file, b, 0)
        }
        #[cfg(not(windows))]
        {
            std::os::unix::fs::FileExt::read_at(&self.file, b, 0)
        }
    }

    fn refresh(&mut self) {
        let now = std::time::Instant::now();
        if self
            .read_at
            .is_some_and(|at| now.duration_since(at) < FRESH)
        {
            return;
        }
        self.read_at = Some(now);
        let mut b = [0u8; SIZE];
        for _ in 0..TRIES {
            match self.read_block(&mut b) {
                Ok(SIZE) => {}
                _ => continue,
            }
            match parse(&b) {
                Ok(snap) => {
                    self.last = snap;
                    return;
                }
                Err(Bad::Torn) => {}
                Err(Bad::Format) => {
                    if !self.warned_format {
                        self.warned_format = true;
                        tracing::warn!("pad bridge: the file is not the helper's (no pads)");
                    }
                    self.last = Snapshot::default();
                    return;
                }
            }
        }
    }
}

impl Source for Bridge {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        self.refresh();
        let now = now_ms();
        let stale = now.saturating_sub(self.last.beat_ms) > STALE_MS;
        if stale != self.warned_stale {
            self.warned_stale = stale;
            if stale {
                tracing::warn!(
                    "pad bridge: the helper's heartbeat stopped; no pads until it is back"
                );
            } else {
                tracing::info!("pad bridge: the helper's heartbeat is there");
            }
        }
        pad_at(&self.last, slot, now)
    }
    fn keys(&mut self) -> Vec<KeyState> {
        self.inner.keys()
    }
    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        self.inner.scripted_keys()
    }
    fn kbm(&mut self) -> Option<super::KbmHost> {
        self.inner.kbm()
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        self.inner.rumble(slot, low, high);
    }
    fn rumbler(&self) -> Rumbler {
        self.inner.rumbler()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(beat_ms: u64) -> Snapshot {
        let mut s = Snapshot {
            beat_ms,
            ..Default::default()
        };
        s.pads[1] = Some(RawPad {
            buttons: 0x1000 | 0x0010 | 0x0001, // A, START, DPAD_UP
            left_trigger: 255,
            right_trigger: 0,
            left_x: -32768,
            left_y: 32767,
            right_x: 0,
            right_y: -16384,
        });
        s
    }

    #[test]
    fn a_block_round_trips_and_a_torn_one_is_refused() {
        let s = snap(1234);
        let b = encode(6, &s);
        assert_eq!(parse(&b), Ok(s));
        // Written while being read: odd sequence.
        assert_eq!(parse(&encode(7, &s)), Err(Bad::Torn));
        // Half old, half new: the hash does not match.
        let mut torn = b;
        torn[SLOTS_AT + SLOT_SIZE + 8] ^= 0x55;
        assert_eq!(parse(&torn), Err(Bad::Torn));
        let mut other = b;
        other[0] = b'X';
        assert_eq!(parse(&other), Err(Bad::Format));
    }

    #[test]
    fn a_pad_converts_as_xinput_does_and_a_stale_helper_has_none() {
        let s = snap(10_000);
        let p = pad_at(&s, 1, 10_500).expect("pad 1");
        assert_eq!(
            p.buttons,
            super::super::A | super::super::MENU | super::super::UP
        );
        assert_eq!(p.left_trigger, 1.0);
        assert_eq!(p.right_trigger, 0.0);
        assert_eq!(p.left_x, -1.0);
        assert_eq!(p.left_y, 1.0);
        assert_eq!(p.right_x, 0.0);
        assert_eq!(p.right_y, -16384.0 / 32767.0);
        assert_eq!(pad_at(&s, 0, 10_500), None);
        assert_eq!(pad_at(&s, 1, 10_000 + STALE_MS + 1), None);
    }

    #[test]
    fn the_bridge_reads_the_file() {
        struct Keys;
        impl Source for Keys {
            fn pad(&mut self, _: usize) -> Option<PadState> {
                panic!("the bridge asked the host for a pad");
            }
            fn keys(&mut self) -> Vec<KeyState> {
                vec![KeyState::default()]
            }
            fn rumble(&mut self, _: usize, _: u16, _: u16) {}
        }
        let dir =
            std::env::temp_dir().join(format!("tarpon-padbridge-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("pads.bin");
        std::fs::write(&path, encode(2, &snap(now_ms()))).unwrap();
        let mut bridge = Bridge::open(path.to_str().unwrap(), Box::new(Keys)).unwrap();
        assert!(bridge.pad(1).is_some());
        assert!(bridge.pad(0).is_none());
        assert_eq!(bridge.keys().len(), 1);
        // The helper ends: it clears the slots.
        std::fs::write(
            &path,
            encode(
                4,
                &Snapshot {
                    beat_ms: now_ms(),
                    ..Default::default()
                },
            ),
        )
        .unwrap();
        std::thread::sleep(FRESH * 2);
        assert!(bridge.pad(1).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
