//! D5 step 2: the title's statically linked C routines (copy, fill, compare,
//! string length), found by byte signature, counted, checked against a
//! native version and, above a size, replaced by it.
//!
//! `MANGROVE_CRT_NATIVE=off|count|check|on` (default `off`):
//!
//! - `count`: the routines found are wrapped; every call is counted (calls,
//!   bytes) and one in [`SAMPLE`] is timed, so the report line says how much
//!   of the title's CPU time sits in them (the share the step's decision
//!   needs, no guess); the original runs.
//! - `check`: as `count`, and every call also runs the native version on a
//!   scratch buffer first and compares its result and its bytes with the
//!   original's; a mismatch is counted and told (the first ones), and the
//!   original's result stands.
//! - `on`: a call of at least `MANGROVE_CRT_THRESHOLD` bytes (256) runs the
//!   native version, a smaller one the original. Routines without a size
//!   (string length) run the native version at once.
//!
//! **Where the signatures come from.** No bytes of the title are stored in
//! the repository (`docs/asset-policy.md`): the table is read from the file
//! `MANGROVE_CRT_SIGS` names, one routine a line:
//!
//! ```text
//! <name> <kind> <prologue> <hex bytes, ?? for any byte> ...
//! ```
//!
//! `kind` is `copy` (rcx destination, rdx source, r8 length, returns the
//! destination: memcpy and memmove alike, the native one moves), `set` (rcx
//! destination, dl the byte, r8 length, returns the destination), `cmp`
//! (rcx, rdx, r8 length, returns the difference's sign as the original
//! does: compared by sign), `len` (rcx, returns the length of a byte string)
//! or `wlen` (of a wide string). `prologue` is the number of bytes at the
//! routine's start that are whole instructions (at least 12) and
//! position independent (no rip-relative operand): they are copied to a
//! trampoline that runs them and jumps on, which is how the original stays
//! callable. The file is written from a probe run (the finder lists matches
//! with `MANGROVE_CRT_NATIVE=count` and the file's lines); where a signature
//! matches twice or not at all, the routine is left alone and told.
//!
//! The wrapper keeps the C calling convention: only the registers the
//! convention gives to a callee are changed. A routine of the title that
//! takes its arguments another way (a hand-written assembly entry) is not
//! to be listed.

#[cfg(any(windows, test))]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One call in this many is timed.
pub const SAMPLE: u64 = 64;

/// The switch.
pub const SWITCH: &str = "MANGROVE_CRT_NATIVE";
/// The signature file.
pub const SIGS: &str = "MANGROVE_CRT_SIGS";
/// The least length the native version takes (`on`).
pub const THRESHOLD: &str = "MANGROVE_CRT_THRESHOLD";

/// What the switch asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Count,
    Check,
    On,
}

/// The switch's value; anything else is off.
pub fn mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("count") => Mode::Count,
        Some("check") => Mode::Check,
        Some("on") | Some("1") => Mode::On,
        _ => Mode::Off,
    }
}

/// The least length the native version takes: the value, else 256.
pub fn threshold(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(256)
        .max(1)
}

/// What a routine does ([`Sig::kind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Copy,
    Set,
    Cmp,
    Len,
    WLen,
}

/// A routine's signature: bytes with wildcards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sig {
    pub name: String,
    pub kind: Kind,
    /// Bytes at the start that are whole, position independent instructions.
    pub prologue: usize,
    pub bytes: Vec<Option<u8>>,
}

impl Sig {
    /// Whether `code` starts with the signature.
    pub fn matches(&self, code: &[u8]) -> bool {
        code.len() >= self.bytes.len()
            && self
                .bytes
                .iter()
                .zip(code)
                .all(|(want, got)| want.is_none_or(|w| w == *got))
    }
}

/// The signatures of a file's text; lines starting with `#` and empty lines
/// are skipped. Err names the first bad line.
pub fn parse(text: &str) -> Result<Vec<Sig>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let bad = |why: &str| format!("line {}: {why}", n + 1);
        let mut f = line.split_whitespace();
        let name = f.next().ok_or_else(|| bad("no name"))?.to_owned();
        let kind = match f.next().ok_or_else(|| bad("no kind"))? {
            "copy" => Kind::Copy,
            "set" => Kind::Set,
            "cmp" => Kind::Cmp,
            "len" => Kind::Len,
            "wlen" => Kind::WLen,
            other => return Err(bad(&format!("unknown kind {other}"))),
        };
        let prologue: usize = f
            .next()
            .and_then(|p| p.parse().ok())
            .ok_or_else(|| bad("no prologue length"))?;
        let mut bytes = Vec::new();
        for b in f {
            bytes.push(if b == "??" {
                None
            } else {
                Some(u8::from_str_radix(b, 16).map_err(|_| bad(&format!("bad byte {b}")))?)
            });
        }
        if prologue < 12 || bytes.len() < prologue {
            return Err(bad(
                "the prologue is under 12 bytes or longer than the signature",
            ));
        }
        out.push(Sig {
            name,
            kind,
            prologue,
            bytes,
        });
    }
    Ok(out)
}

/// Where in `code` the signature matches (offsets).
pub fn scan(sig: &Sig, code: &[u8]) -> Vec<usize> {
    let Some(first) = sig.bytes.iter().position(|b| b.is_some()) else {
        return Vec::new();
    };
    let lead = sig.bytes[first].expect("checked");
    let mut at = Vec::new();
    if code.len() < sig.bytes.len() {
        return at;
    }
    for i in 0..=code.len() - sig.bytes.len() {
        if code[i + first] == lead && sig.matches(&code[i..]) {
            at.push(i);
        }
    }
    at
}

// --- The native versions ---------------------------------------------------

/// Copies `n` bytes, overlap allowed.
///
/// # Safety
/// `dst` and `src` are valid for `n` bytes.
pub unsafe fn native_copy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: by the caller.
    unsafe { std::ptr::copy(src, dst, n) };
    dst
}

/// Fills `n` bytes with `byte`.
///
/// # Safety
/// `dst` is valid for `n` bytes.
pub unsafe fn native_set(dst: *mut u8, byte: u8, n: usize) -> *mut u8 {
    // SAFETY: by the caller.
    unsafe { std::ptr::write_bytes(dst, byte, n) };
    dst
}

/// The sign of the first difference (-1, 0, 1).
///
/// # Safety
/// `a` and `b` are valid for `n` bytes.
pub unsafe fn native_cmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY: by the caller.
    let (a, b) = unsafe {
        (
            std::slice::from_raw_parts(a, n),
            std::slice::from_raw_parts(b, n),
        )
    };
    match a.cmp(b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// The length of a zero-terminated byte string.
///
/// # Safety
/// `s` is zero-terminated.
pub unsafe fn native_len(s: *const u8) -> usize {
    let mut n = 0;
    // SAFETY: by the caller.
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

/// The length of a zero-terminated wide string, in units.
///
/// # Safety
/// `s` is zero-terminated.
pub unsafe fn native_wlen(s: *const u16) -> usize {
    let mut n = 0;
    // SAFETY: by the caller.
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

// --- Counters ---------------------------------------------------------------

/// What one routine did since the last report.
#[cfg(any(windows, test))]
#[derive(Default)]
struct Counts {
    calls: AtomicU64,
    bytes: AtomicU64,
    /// Time of the timed calls, nanoseconds, scaled by [`SAMPLE`] at the report.
    sampled_ns: AtomicU64,
    native: AtomicU64,
    mismatches: AtomicU64,
}

/// The report line for `names` and their counts over `frames` frames:
/// calls, megabytes and CPU milliseconds a frame (the timed calls scaled up).
#[cfg(any(windows, test))]
fn describe(names: &[(&str, &Counts)], frames: f64, unit: &str) -> String {
    let frames = frames.max(f64::MIN_POSITIVE);
    let mut parts = Vec::new();
    let mut total_ms = 0.0;
    for (name, c) in names {
        let calls = c.calls.swap(0, Relaxed);
        let bytes = c.bytes.swap(0, Relaxed);
        let ns = c.sampled_ns.swap(0, Relaxed);
        let native = c.native.swap(0, Relaxed);
        let wrong = c.mismatches.swap(0, Relaxed);
        let ms = ns as f64 * SAMPLE as f64 / 1e6 / frames;
        total_ms += ms;
        parts.push(format!(
            "{name} {:.0} calls {:.2} MB {ms:.2} ms{}{}",
            calls as f64 / frames,
            bytes as f64 / 1e6 / frames,
            if native > 0 {
                format!(" ({:.0} native)", native as f64 / frames)
            } else {
                String::new()
            },
            if wrong > 0 {
                format!(" {wrong} MISMATCHES")
            } else {
                String::new()
            }
        ));
    }
    format!(
        "title C routines per {unit}: {total_ms:.2} ms of title CPU in them (timed calls scaled); {}",
        parts.join("; ")
    )
}

#[cfg(windows)]
mod os {
    use super::*;
    use std::sync::OnceLock;
    use std::time::Instant;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// Routines wrapped at most.
    const SLOTS: usize = 16;

    struct Slot {
        name: String,
        kind: Kind,
        /// The trampoline: the original's prologue, then a jump into it.
        orig: usize,
        counts: Counts,
    }

    static SLOT_TABLE: OnceLock<Vec<Slot>> = OnceLock::new();
    static CONFIG: OnceLock<(Mode, usize)> = OnceLock::new();
    static FIRST_WRONG: AtomicU64 = AtomicU64::new(0);

    fn slot(i: usize) -> &'static Slot {
        &SLOT_TABLE.get().expect("installed before any call")[i]
    }

    fn timed<R>(s: &Slot, bytes: usize, f: impl FnOnce() -> R) -> R {
        let n = s.counts.calls.fetch_add(1, Relaxed);
        s.counts.bytes.fetch_add(bytes as u64, Relaxed);
        if !n.is_multiple_of(SAMPLE) {
            return f();
        }
        let at = Instant::now();
        let r = f();
        s.counts
            .sampled_ns
            .fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
        r
    }

    fn wrong(s: &Slot, what: &str) {
        s.counts.mismatches.fetch_add(1, Relaxed);
        if FIRST_WRONG.fetch_add(1, Relaxed) < 8 {
            eprintln!(
                "mangrove-loader: title routine {} differs from its native version ({what})",
                s.name
            );
        }
    }

    type Copy = unsafe extern "win64" fn(*mut u8, *const u8, usize) -> *mut u8;
    type Set = unsafe extern "win64" fn(*mut u8, usize, usize) -> *mut u8;
    type Cmp = unsafe extern "win64" fn(*const u8, *const u8, usize) -> i32;
    type Len = unsafe extern "win64" fn(*const u8) -> usize;

    unsafe extern "win64" fn copy<const I: usize>(
        dst: *mut u8,
        src: *const u8,
        n: usize,
    ) -> *mut u8 {
        let s = slot(I);
        let (mode, threshold) = *CONFIG.get().expect("set at install");
        // SAFETY: the title's call, its arguments valid as for the original;
        // the trampoline is the original.
        unsafe {
            let orig: Copy = std::mem::transmute(s.orig);
            timed(s, n, || match mode {
                Mode::On if n >= threshold => {
                    s.counts.native.fetch_add(1, Relaxed);
                    native_copy(dst, src, n)
                }
                Mode::Check => {
                    let mut scratch = vec![0u8; n];
                    native_copy(scratch.as_mut_ptr(), src, n);
                    let r = orig(dst, src, n);
                    if r != dst || std::slice::from_raw_parts(dst, n) != scratch.as_slice() {
                        wrong(s, "copy");
                    }
                    r
                }
                _ => orig(dst, src, n),
            })
        }
    }

    unsafe extern "win64" fn set<const I: usize>(dst: *mut u8, byte: usize, n: usize) -> *mut u8 {
        let s = slot(I);
        let (mode, threshold) = *CONFIG.get().expect("set at install");
        // SAFETY: as [`copy`].
        unsafe {
            let orig: Set = std::mem::transmute(s.orig);
            timed(s, n, || match mode {
                Mode::On if n >= threshold => {
                    s.counts.native.fetch_add(1, Relaxed);
                    native_set(dst, byte as u8, n)
                }
                Mode::Check => {
                    let mut scratch = vec![0u8; n];
                    native_set(scratch.as_mut_ptr(), byte as u8, n);
                    let r = orig(dst, byte, n);
                    if r != dst || std::slice::from_raw_parts(dst, n) != scratch.as_slice() {
                        wrong(s, "set");
                    }
                    r
                }
                _ => orig(dst, byte, n),
            })
        }
    }

    unsafe extern "win64" fn cmp<const I: usize>(a: *const u8, b: *const u8, n: usize) -> i32 {
        let s = slot(I);
        let (mode, threshold) = *CONFIG.get().expect("set at install");
        // SAFETY: as [`copy`].
        unsafe {
            let orig: Cmp = std::mem::transmute(s.orig);
            timed(s, n, || match mode {
                Mode::On if n >= threshold => {
                    s.counts.native.fetch_add(1, Relaxed);
                    native_cmp(a, b, n)
                }
                Mode::Check => {
                    let r = orig(a, b, n);
                    if r.signum() != native_cmp(a, b, n) {
                        wrong(s, "compare");
                    }
                    r
                }
                _ => orig(a, b, n),
            })
        }
    }

    unsafe extern "win64" fn len<const I: usize>(p: *const u8) -> usize {
        let s = slot(I);
        let (mode, _) = *CONFIG.get().expect("set at install");
        // SAFETY: as [`copy`].
        unsafe {
            let orig: Len = std::mem::transmute(s.orig);
            let wide = s.kind == Kind::WLen;
            let native = |p: *const u8| {
                if wide {
                    native_wlen(p.cast())
                } else {
                    native_len(p)
                }
            };
            timed(s, 0, || match mode {
                Mode::On => {
                    s.counts.native.fetch_add(1, Relaxed);
                    native(p)
                }
                Mode::Check => {
                    let r = orig(p);
                    if r != native(p) {
                        wrong(s, "length");
                    }
                    r
                }
                _ => orig(p),
            })
        }
    }

    /// The wrapper of slot `I` for `kind`.
    fn wrapper<const I: usize>(kind: Kind) -> usize {
        match kind {
            Kind::Copy => copy::<I> as *const () as usize,
            Kind::Set => set::<I> as *const () as usize,
            Kind::Cmp => cmp::<I> as *const () as usize,
            Kind::Len | Kind::WLen => len::<I> as *const () as usize,
        }
    }

    macro_rules! wrappers {
        ($($i:literal)*) => {
            fn wrapper_for(i: usize, kind: Kind) -> usize {
                match i { $($i => wrapper::<$i>(kind),)* _ => 0 }
            }
        };
    }
    wrappers!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);

    /// `mov rax, target; jmp rax`, 12 bytes: for the entry, where rax is free.
    fn jump(target: usize) -> [u8; 12] {
        let mut j = [0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0];
        j[2..10].copy_from_slice(&(target as u64).to_le_bytes());
        j
    }

    /// Wraps the routine at `at` (its first `prologue` bytes whole
    /// instructions): the trampoline's address, or None.
    ///
    /// # Safety
    /// `at` is the start of a routine of the mapped title, `prologue` bytes
    /// of it whole and position-independent instructions, and no title
    /// thread runs it yet.
    unsafe fn hook(at: usize, prologue: usize, wrapper: usize) -> Option<usize> {
        // SAFETY: by the caller; the trampoline is our own page.
        unsafe {
            let tramp = VirtualAlloc(
                std::ptr::null(),
                64,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            if tramp.is_null() {
                return None;
            }
            std::ptr::copy_nonoverlapping(at as *const u8, tramp, prologue);
            // `jmp [rip+0]` and the address: no register is touched (the
            // original's own code may already hold its result in one).
            let mut back = [0u8; 14];
            back[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
            back[6..].copy_from_slice(&((at + prologue) as u64).to_le_bytes());
            std::ptr::copy_nonoverlapping(back.as_ptr(), tramp.add(prologue), back.len());
            let mut old = 0;
            if VirtualProtect(at as *const _, 12, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return None;
            }
            let j = jump(wrapper);
            std::ptr::copy_nonoverlapping(j.as_ptr(), at as *mut u8, 12);
            VirtualProtect(at as *const _, 12, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, 12);
            FlushInstructionCache(GetCurrentProcess(), tramp as *const _, 64);
            Some(tramp as usize)
        }
    }

    /// Finds and wraps the routines of `sigs` in the code of the image at
    /// `base` (`size` bytes); returns the lines to tell (one per signature).
    ///
    /// # Safety
    /// The image is mapped and its code readable, and no title thread runs
    /// yet.
    pub unsafe fn install(
        base: u64,
        size: usize,
        sigs: &[Sig],
        mode: Mode,
        threshold: usize,
    ) -> Vec<String> {
        let mut told = Vec::new();
        // SAFETY: the mapped image.
        let code = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
        let mut slots = Vec::new();
        for sig in sigs {
            let found = scan(sig, code);
            if found.len() != 1 {
                told.push(format!("{}: {} matches, left alone", sig.name, found.len()));
                continue;
            }
            if slots.len() >= SLOTS {
                told.push(format!("{}: no slot left", sig.name));
                continue;
            }
            let at = base as usize + found[0];
            let i = slots.len();
            let w = wrapper_for(i, sig.kind);
            // SAFETY: by the caller; the signature's file vouches for the
            // prologue.
            match unsafe { hook(at, sig.prologue, w) } {
                Some(orig) => {
                    told.push(format!("{}: at +{:#x}", sig.name, found[0]));
                    slots.push(Slot {
                        name: sig.name.clone(),
                        kind: sig.kind,
                        orig,
                        counts: Counts::default(),
                    });
                }
                None => told.push(format!("{}: could not be wrapped", sig.name)),
            }
        }
        let _ = CONFIG.set((mode, threshold));
        // The wrappers read the table: it is set before the first title
        // thread runs. A second install is refused.
        let _ = SLOT_TABLE.set(slots);
        told
    }

    /// The report line since the last one.
    pub fn line(frames: f64, unit: &str) -> Option<String> {
        let table = SLOT_TABLE.get()?;
        if table.is_empty() {
            return None;
        }
        let names: Vec<(&str, &Counts)> =
            table.iter().map(|s| (s.name.as_str(), &s.counts)).collect();
        Some(describe(&names, frames, unit))
    }
}

/// Wraps the routines the signature file names in the title at `base`
/// (`size` bytes), as the switch asks. The lines to tell; empty where the
/// switch is off or there is no file.
///
/// # Safety
/// The image is mapped and its code readable, and no title thread runs yet.
#[cfg(windows)]
pub unsafe fn install(base: u64, size: usize) -> Vec<String> {
    let m = mode(std::env::var(SWITCH).ok().as_deref());
    if m == Mode::Off {
        return Vec::new();
    }
    let Some(path) = std::env::var_os(SIGS) else {
        return vec![format!("no {SIGS}: nothing to find")];
    };
    let sigs = match std::fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|t| parse(&t))
    {
        Ok(s) => s,
        Err(why) => return vec![format!("the signature file: {why}")],
    };
    let t = threshold(std::env::var(THRESHOLD).ok().as_deref());
    // SAFETY: by the caller.
    unsafe { os::install(base, size, &sigs, m, t) }
}

/// The report line since the last one.
#[cfg(windows)]
/// `frames` is how many `unit`s (frames, seconds) the counts cover.
pub fn line(frames: f64, unit: &str) -> Option<String> {
    os::line(frames, unit)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "# a comment\n\
        memcpy copy 12 48 89 ?? 4c 8b c0 48 8b c1 48 89 ?? 24 48 83 f8\n\
        strlen len 12 48 8b c1 80 39 00 74 ?? 48 ff c0 80 38 00 75\n";

    #[test]
    fn the_file_parses_into_signatures() {
        let s = parse(FILE).expect("parsed");
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].name, "memcpy");
        assert_eq!(s[0].kind, Kind::Copy);
        assert_eq!(s[0].bytes[2], None);
        assert_eq!(s[0].bytes[0], Some(0x48));
        assert_eq!(s[1].kind, Kind::Len);
    }

    #[test]
    fn a_bad_line_is_named() {
        assert!(parse("x copy 12 zz").unwrap_err().contains("line 1"));
        assert!(parse("x nope 12 00").unwrap_err().contains("unknown kind"));
        assert!(
            parse("x copy 4 00 00 00 00")
                .unwrap_err()
                .contains("under 12")
        );
    }

    #[test]
    fn the_scan_finds_a_signature_with_wildcards_once() {
        let s = parse(FILE).unwrap();
        let mut code = vec![0x90u8; 64];
        let at = 20;
        let sig: Vec<u8> = s[0].bytes.iter().map(|b| b.unwrap_or(0x11)).collect();
        code[at..at + sig.len()].copy_from_slice(&sig);
        assert_eq!(scan(&s[0], &code), vec![at]);
        assert!(scan(&s[1], &code).is_empty());
        // Twice: both found.
        code.extend_from_slice(&code.clone());
        assert_eq!(scan(&s[0], &code), vec![at, at + 64]);
    }

    #[test]
    fn a_signature_does_not_match_past_the_code() {
        let s = parse(FILE).unwrap();
        assert!(scan(&s[0], &[0x48, 0x89]).is_empty());
    }

    #[test]
    fn the_switch_and_the_threshold_read_their_values() {
        assert_eq!(mode(None), Mode::Off);
        assert_eq!(mode(Some("count")), Mode::Count);
        assert_eq!(mode(Some("check")), Mode::Check);
        assert_eq!(mode(Some("on")), Mode::On);
        assert_eq!(mode(Some("nonsense")), Mode::Off);
        assert_eq!(threshold(None), 256);
        assert_eq!(threshold(Some("1024")), 1024);
        assert_eq!(threshold(Some("0")), 1);
    }

    /// A simple reference for the native versions.
    #[test]
    fn the_native_versions_agree_with_plain_loops() {
        let mut seed = 0x9e37_79b9u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for n in [0usize, 1, 2, 15, 16, 17, 255, 256, 257, 4096] {
            let src: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut dst = vec![0u8; n];
            // SAFETY: both buffers hold n bytes.
            unsafe {
                assert_eq!(
                    native_copy(dst.as_mut_ptr(), src.as_ptr(), n),
                    dst.as_mut_ptr()
                );
            }
            assert_eq!(dst, src);
            // SAFETY: as above.
            unsafe { native_set(dst.as_mut_ptr(), 0xa5, n) };
            assert!(dst.iter().all(|&b| b == 0xa5));
            let mut other = src.clone();
            if n > 0 {
                other[n / 2] ^= 1;
            }
            // SAFETY: both hold n bytes.
            let c = unsafe { native_cmp(src.as_ptr(), other.as_ptr(), n) };
            let want = src.cmp(&other) as i32;
            assert_eq!(c, want, "n {n}");
        }
        // Overlapping copy moves as memmove does.
        let mut v: Vec<u8> = (0..32).collect();
        // SAFETY: both ranges lie inside the vector.
        unsafe { native_copy(v.as_mut_ptr().add(4), v.as_ptr(), 20) };
        assert_eq!(&v[4..24], &(0..20).collect::<Vec<u8>>()[..]);
        // SAFETY: zero-terminated.
        unsafe {
            assert_eq!(native_len(c"hello".as_ptr().cast()), 5);
            let w = [b'a' as u16, b'b' as u16, 0];
            assert_eq!(native_wlen(w.as_ptr()), 2);
        }
    }

    #[test]
    fn the_report_scales_the_timed_calls_and_names_mismatches() {
        let c = Counts::default();
        c.calls.store(6400, Relaxed);
        c.bytes.store(64_000_000, Relaxed);
        // 100 timed calls of 10 us: 1 ms, scaled by 64: 64 ms over 2 frames.
        c.sampled_ns.store(1_000_000, Relaxed);
        c.native.store(10, Relaxed);
        c.mismatches.store(2, Relaxed);
        let line = describe(&[("memcpy", &c)], 2.0, "frame");
        assert!(line.contains("32.00 ms of title CPU"), "{line}");
        assert!(
            line.contains("memcpy 3200 calls 32.00 MB 32.00 ms (5 native) 2 MISMATCHES"),
            "{line}"
        );
        // Taken: the next report starts from zero.
        assert!(describe(&[("memcpy", &c)], 1.0, "frame").contains("0.00 ms"));
    }

    /// The trampoline and the wrapper's routing, on a routine of our own:
    /// a copy loop in machine code (`rep movsb` form), wrapped in `check`
    /// mode, results and bytes compare equal.
    #[cfg(windows)]
    #[test]
    fn a_wrapped_routine_runs_its_original_and_checks_it() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        // mov rax, rcx; mov rdi.. : cld-free simple routine:
        //   push rsi; push rdi; mov rax, rcx; mov rdi, rcx; mov rsi, rdx;
        //   mov rcx, r8; rep movsb; pop rdi; pop rsi; ret
        let code: [u8; 24] = [
            0x56, 0x57, 0x48, 0x89, 0xc8, 0x48, 0x89, 0xcf, 0x48, 0x89, 0xd6, 0x4c, 0x89, 0xc1,
            0xf3, 0xa4, 0x5f, 0x5e, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        // SAFETY: a page of our own for the routine.
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as *mut u8;
        assert!(!page.is_null());
        // SAFETY: inside the page.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len()) };
        let hex: Vec<String> = code.iter().take(18).map(|b| format!("{b:02x}")).collect();
        let sigs = parse(&format!("mycopy copy 14 {}", hex.join(" "))).unwrap();
        // SAFETY: our own routine, run by no other thread.
        let told = unsafe { os::install(page as u64, 4096, &sigs, Mode::Check, 256) };
        assert!(told[0].contains("at +0x0"), "{told:?}");
        type F = unsafe extern "win64" fn(*mut u8, *const u8, usize) -> *mut u8;
        // SAFETY: the page's routine, now the wrapper.
        let f: F = unsafe { std::mem::transmute(page) };
        let src: Vec<u8> = (0..300).map(|i| i as u8).collect();
        let mut dst = vec![0u8; 300];
        // SAFETY: both buffers hold 300 bytes.
        let r = unsafe { f(dst.as_mut_ptr(), src.as_ptr(), 300) };
        assert_eq!(r, dst.as_mut_ptr());
        assert_eq!(dst, src);
        let line = os::line(1.0, "frame").expect("a line");
        assert!(line.contains("mycopy 1 calls"), "{line}");
        assert!(!line.contains("MISMATCH"), "{line}");
    }
}
