//! A way out of one title lookup that can loop forever on a Mac.
//!
//! Grand Theft Auto VI 1.0.2.1 (b99f876b...) has a hash-table lookup at
//! RVA 0x50eb750 whose probe loop only ends when it finds its key. On the
//! Mac the key is sometimes absent: the calling thread then probes forever
//! at full speed, the title's other threads wait for it, and the game
//! freezes. halfwave50 found the loop in two sampled stalls on their fork.
//!
//! The table is SwissTable-like: groups of 16 control bytes (0x80 empty,
//! else the hash's low 7 bits) and 16 slots of {u32 key, u32 value}, probed
//! one group after another from the hash's group. The capture of session
//! 2239 (`MANGROVE_HANG_SPIN`) named the cause: the frame's fill had
//! entered an object under its handle's generation 4; the object's pool
//! slot was then released and reused (generation 5) before a view job
//! looked it up with the new handle, which the table cannot hold. The
//! binoculars bring objects in and out fast enough to do it reliably.
//!
//! `MANGROVE_GUARD_LOOKUP` replaces the loop's last two instructions
//! (`inc eax; jmp <loop head>`, reached once a group held no match) with a
//! jump to a small trampoline. Two modes:
//! - `1` (the stopgap): counts the passes in the upper half of r10 (the
//!   loop reads only r10d, which the function loaded with a 32-bit move)
//!   and after [`LIMIT`] passes counts a give-up and leaves through the
//!   function's own epilogue, as its "nothing to do" path does.
//! - `empty`: leaves at the first group that has an empty slot, the way
//!   SwissTable lookups end, and the way the title's own find-or-insert at
//!   +0x554f7e0 decides a key is absent before inserting it there
//!   (`vpsignb` then `vpmovmskb`: only a control byte of exactly 0x80
//!   counts). A key the fill entered therefore sits in a group before that
//!   one or in it, so nothing present is ever missed; an absent key costs
//!   one more group read instead of a freeze or 4M passes. Before leaving
//!   it reads the table's groups pointer again: if the table moved (grew)
//!   while it probed the old array, the probe starts again from the key
//!   on the new one rather than calling the key absent. The pass count of
//!   `1` stays as a backstop for memory that is not a table at all.
//!
//! Only offsets and short byte patterns of the build are stored here
//! (docs/asset-policy.md).

#![cfg_attr(not(windows), allow(dead_code))]

/// `inc eax; jmp <loop head>`, the end of the probe loop.
const SITE: u32 = 0x050e_b9d1;
const SITE_BYTES: [u8; 7] = [0xff, 0xc0, 0xe9, 0x37, 0xfe, 0xff, 0xff];
/// `and eax, r10d`, the loop head.
const LOOP_HEAD: u32 = 0x050e_b80f;
const LOOP_HEAD_BYTES: [u8; 3] = [0x44, 0x21, 0xd0];
/// `add rsp, 0x28; pop rbx; ...; ret`.
const EPILOGUE: u32 = 0x050e_b910;
const EPILOGUE_BYTES: [u8; 5] = [0x48, 0x83, 0xc4, 0x28, 0x5b];
/// `mov eax, ecx; mov r10d, [rip + ...]`: where the function, with the key
/// in ecx, hashes it and loads the table's capacity and groups. A probe
/// started here again is a fresh lookup of the same key.
const RESTART: u32 = 0x050e_b7af;
const RESTART_BYTES: [u8; 5] = [0x89, 0xc8, 0x44, 0x8b, 0x15];
/// `mov rdx, [rip + 0x3684455]`: the function's load of the groups
/// pointer; its operand is [`GROUPS`].
const GROUPS_LOAD: u32 = 0x050e_b7f4;
const GROUPS_LOAD_BYTES: [u8; 7] = [0x48, 0x8b, 0x15, 0x55, 0x44, 0x68, 0x03];
/// The table's groups pointer (capacity in groups at -8, keys at -4).
const GROUPS: u32 = 0x0876_fc50;
/// Passes before giving up: more groups than a table of the title's memory
/// could hold (4 million groups of 144 bytes are 576 MB).
const LIMIT: u32 = 1 << 22;

/// Our counters (u32) in the trampoline's data page, by offset: lookups
/// that left at an empty slot (`empty`), that gave up after [`LIMIT`]
/// passes (both modes), and probes started again on a moved table
/// (`empty`).
const LEFT_AT_EMPTY: u64 = 0;
const GAVE_UP: u64 = 4;
const STARTED_AGAIN: u64 = 8;

/// What `MANGROVE_GUARD_LOOKUP` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `1`: give up after [`LIMIT`] passes.
    Passes,
    /// `empty`: leave at the first group with an empty slot.
    Empty,
}

impl Mode {
    /// The mode a value of `MANGROVE_GUARD_LOOKUP` names; anything but `1`
    /// and `empty` is off.
    pub fn parse(value: Option<&str>) -> Option<Self> {
        match value {
            Some("1") => Some(Self::Passes),
            Some("empty") => Some(Self::Empty),
            _ => None,
        }
    }

    /// The mode the environment asks for.
    pub fn asked() -> Option<Self> {
        Self::parse(std::env::var("MANGROVE_GUARD_LOOKUP").ok().as_deref())
    }

    /// What the patched lookup does when its key is absent, for the
    /// start's summary.
    pub fn what(self) -> &'static str {
        match self {
            Self::Passes => "the lookup at +0x50eb750 gives up when its key is absent",
            Self::Empty => {
                "the lookup at +0x50eb750 leaves at the first empty slot when its key is absent (MANGROVE_GUARD_LOOKUP=empty)"
            }
        }
    }
}

/// Where the counters live once [`patch`] has run (0 before).
static COUNTERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The mode [`patch`] applied: 1 [`Mode::Passes`], 2 [`Mode::Empty`].
static PATCHED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The addresses a trampoline jumps to or reads.
#[derive(Clone, Copy, Debug)]
struct Targets {
    loop_head: u64,
    epilogue: u64,
    restart: u64,
    /// The table's groups pointer.
    groups: u64,
    /// Our counters ([`LEFT_AT_EMPTY`], [`GAVE_UP`], [`STARTED_AGAIN`]).
    counters: u64,
}

impl Targets {
    /// The targets in the image mapped at `base`.
    fn image(base: u64, counters: u64) -> Self {
        Self {
            loop_head: base + u64::from(LOOP_HEAD),
            epilogue: base + u64::from(EPILOGUE),
            restart: base + u64::from(RESTART),
            groups: base + u64::from(GROUPS),
            counters,
        }
    }
}

/// Appends the rel32 from the end of the 4 bytes appended to `target`, for
/// code placed at `at`; `None` out of reach.
fn rel32(code: &mut Vec<u8>, at: u64, target: u64) -> Option<()> {
    let next = at.checked_add(code.len() as u64 + 4)?;
    let delta = i32::try_from((target as i64).checked_sub(next as i64)?).ok()?;
    code.extend(delta.to_le_bytes());
    Some(())
}

/// Sets the rel8 of a forward jump whose displacement byte is at `from` to
/// land at the end of `code`.
fn land_here(code: &mut [u8], from: usize) -> Option<()> {
    code[from] = u8::try_from(code.len().checked_sub(from + 1)?)
        .ok()
        .filter(|d| *d < 0x80)?;
    Some(())
}

/// `rol r10, 32; inc r10; cmp r10d, LIMIT; rol r10, 32`: one more pass
/// counted in r10's upper half, with ZF set when it reached [`LIMIT`].
fn count_pass(c: &mut Vec<u8>) {
    c.extend([0x49, 0xc1, 0xc2, 0x20, 0x49, 0xff, 0xc2, 0x41, 0x81, 0xfa]);
    c.extend(LIMIT.to_le_bytes());
    c.extend([0x49, 0xc1, 0xc2, 0x20]); // rol keeps ZF
}

/// `MANGROVE_GUARD_LOOKUP=1`'s trampoline, placed at `at`.
fn passes_trampoline(t: &Targets, at: u64) -> Option<Vec<u8>> {
    let mut c = vec![0xff, 0xc0]; // inc eax (the instruction we replaced)
    count_pass(&mut c);
    c.extend([0x0f, 0x85]); // jne <loop head>
    rel32(&mut c, at, t.loop_head)?;
    c.extend([0xf0, 0xff, 0x05]); // lock inc dword [rip + gave up]
    rel32(&mut c, at, t.counters + GAVE_UP)?;
    c.push(0xe9); // jmp <epilogue>
    rel32(&mut c, at, t.epilogue)?;
    Some(c)
}

/// `MANGROVE_GUARD_LOOKUP=empty`'s trampoline, placed at `at`. On entry eax
/// is the group just probed (masked, so rax is too) and rdx the groups;
/// rbx, r11 and xmm1 are the loop's scratch, rewritten at its head.
fn empty_trampoline(t: &Targets, at: u64) -> Option<Vec<u8>> {
    let mut c = vec![
        0x48, 0x8d, 0x1c, 0xc0, // lea rbx, [rax + 8*rax]
        0x48, 0xc1, 0xe3, 0x04, // shl rbx, 4: the group's offset
        0xc5, 0xfa, 0x6f, 0x0c, 0x1a, // vmovdqu xmm1, [rdx + rbx]: its control bytes
        0xc4, 0xe2, 0x71, 0x08, 0xc9, // vpsignb xmm1, xmm1, xmm1: a sign only where 0x80
        0xc5, 0x79, 0xd7, 0xd9, // vpmovmskb r11d, xmm1
        0x45, 0x85, 0xdb, // test r11d, r11d
        0x75, 0, // jne <empty>
    ];
    let to_empty = c.len() - 1;
    count_pass(&mut c);
    c.extend([0x74, 0]); // je <give up>
    let to_give_up = c.len() - 1;
    c.extend([0xff, 0xc0]); // inc eax (the instruction we replaced)
    c.push(0xe9); // jmp <loop head>
    rel32(&mut c, at, t.loop_head)?;
    // give up:
    land_here(&mut c, to_give_up)?;
    c.extend([0xf0, 0xff, 0x05]); // lock inc dword [rip + gave up]
    rel32(&mut c, at, t.counters + GAVE_UP)?;
    c.push(0xe9); // jmp <epilogue>
    rel32(&mut c, at, t.epilogue)?;
    // empty: the key is absent, unless the table moved under the probe.
    land_here(&mut c, to_empty)?;
    c.extend([0x49, 0xbb]); // mov r11, <the groups pointer's address>
    c.extend(t.groups.to_le_bytes());
    c.extend([0x49, 0x3b, 0x13]); // cmp rdx, [r11]
    c.extend([0x75, 0]); // jne <moved>
    let to_moved = c.len() - 1;
    c.extend([0xf0, 0xff, 0x05]); // lock inc dword [rip + left at an empty]
    rel32(&mut c, at, t.counters + LEFT_AT_EMPTY)?;
    c.push(0xe9); // jmp <epilogue>
    rel32(&mut c, at, t.epilogue)?;
    // moved:
    land_here(&mut c, to_moved)?;
    c.extend([0xf0, 0xff, 0x05]); // lock inc dword [rip + started again]
    rel32(&mut c, at, t.counters + STARTED_AGAIN)?;
    c.push(0xe9); // jmp <restart>
    rel32(&mut c, at, t.restart)?;
    Some(c)
}

/// The trampoline of `mode` for `t`, placed at `at`; `None` if a target is
/// out of rel32 reach.
fn trampoline(mode: Mode, t: &Targets, at: u64) -> Option<Vec<u8>> {
    match mode {
        Mode::Passes => passes_trampoline(t, at),
        Mode::Empty => empty_trampoline(t, at),
    }
}

/// `jmp <trampoline>` and two nops over the seven bytes at the site.
fn jump(site: u64, at: u64) -> Option<[u8; 7]> {
    let delta = i32::try_from((at as i64).checked_sub(site as i64 + 5)?).ok()?;
    let d = delta.to_le_bytes();
    Some([0xe9, d[0], d[1], d[2], d[3], 0x90, 0x90])
}

/// Patches the lookup of the image mapped at `base` for `mode` if it is the
/// build this was written for. Before any title thread runs. Says what it
/// did.
#[cfg(windows)]
pub fn patch(base: u64, mode: Mode) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
        VirtualAlloc, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: the image is mapped and these RVAs are inside its code.
    let holds = |rva: u32, bytes: &[u8]| unsafe {
        std::slice::from_raw_parts((base + u64::from(rva)) as *const u8, bytes.len()) == bytes
    };
    let known = holds(SITE, &SITE_BYTES)
        && holds(LOOP_HEAD, &LOOP_HEAD_BYTES)
        && holds(EPILOGUE, &EPILOGUE_BYTES)
        && (mode == Mode::Passes
            || (holds(RESTART, &RESTART_BYTES) && holds(GROUPS_LOAD, &GROUPS_LOAD_BYTES)));
    if !known {
        return Err("not the build it was written for (bytes differ)");
    }
    // One page of code and one of data within reach of a rel32 jump.
    const PAGE: usize = 0x1000;
    let mut pool = std::ptr::null_mut();
    for step in 1..2048u64 {
        let Some(want) = base.checked_sub(step << 20) else {
            break;
        };
        // SAFETY: a plain reservation at a hint; failure returns null.
        pool = unsafe {
            VirtualAlloc(
                want as *const _,
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if !pool.is_null() {
            break;
        }
    }
    if pool.is_null() {
        return Err("no memory near the image for the trampoline");
    }
    let code_at = pool as u64;
    let counters = code_at + PAGE as u64;
    let site = base + u64::from(SITE);
    let targets = Targets::image(base, counters);
    let (Some(code), Some(jump)) = (trampoline(mode, &targets, code_at), jump(site, code_at))
    else {
        return Err("the trampoline is out of reach");
    };
    let mut old = 0;
    // SAFETY: our pages hold the code; the site is the title's code, made
    // writable for the write, before any title thread runs.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), code_at as *mut u8, code.len());
        VirtualProtect(pool, PAGE, PAGE_EXECUTE_READ, &mut old);
        if VirtualProtect(
            site as *const _,
            jump.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            return Err("the title's code could not be made writable");
        }
        std::ptr::copy_nonoverlapping(jump.as_ptr(), site as *mut u8, jump.len());
        VirtualProtect(site as *const _, jump.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0);
    }
    COUNTERS.store(counters as usize, std::sync::atomic::Ordering::Relaxed);
    PATCHED.store(
        if mode == Mode::Passes { 1 } else { 2 },
        std::sync::atomic::Ordering::Relaxed,
    );
    Ok(())
}

/// Starts a thread that logs when the patched lookup has left early (once
/// a second at most per kind, with the total so far).
#[cfg(windows)]
pub fn watch() {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    let at = COUNTERS.load(Relaxed);
    if at == 0 {
        return;
    }
    let empty = PATCHED.load(Relaxed) == 2;
    let _ = std::thread::Builder::new().name("mangrove lookup guard".into()).spawn(move || {
        let mut seen = [0u32; 3];
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            for (k, offset) in [LEFT_AT_EMPTY, GAVE_UP, STARTED_AGAIN].into_iter().enumerate() {
                // SAFETY: our own page, alive for the process's lifetime.
                let total = unsafe { &*((at + offset as usize) as *const AtomicU32) }.load(Relaxed);
                if total == seen[k] {
                    continue;
                }
                let new = total.wrapping_sub(seen[k]);
                seen[k] = total;
                match (offset, empty) {
                    (LEFT_AT_EMPTY, _) => tracing::warn!(
                        total,
                        new,
                        "the title's lookup at +0x50eb750 left at an empty slot: its key is not in the table, so the item is skipped as its \"nothing to do\" path does (MANGROVE_GUARD_LOOKUP=empty)"
                    ),
                    (STARTED_AGAIN, _) => tracing::warn!(
                        total,
                        new,
                        "the title's lookup at +0x50eb750 started again: its table moved while it probed (MANGROVE_GUARD_LOOKUP=empty)"
                    ),
                    (_, false) => tracing::warn!(
                        total,
                        new,
                        "the title's lookup at +0x50eb750 gave up: its key is not in the table (MANGROVE_GUARD_LOOKUP)"
                    ),
                    (_, true) => tracing::warn!(
                        total,
                        new,
                        "the title's lookup at +0x50eb750 gave up after 4M passes without an empty slot: what it probed is not the table (MANGROVE_GUARD_LOOKUP=empty)"
                    ),
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rel32 ending at `end` of `code` placed at `at`, as a target.
    fn target(code: &[u8], at: u64, end: usize) -> u64 {
        let delta = i32::from_le_bytes(code[end - 4..end].try_into().unwrap());
        (at + end as u64).wrapping_add(delta as i64 as u64)
    }

    fn targets() -> (u64, u64, Targets) {
        let (base, at) = (0x6fff_ed55_0000u64, 0x6fff_ed45_0000u64);
        (base, at, Targets::image(base, at + 0x1000))
    }

    #[test]
    fn the_modes_are_one_and_empty() {
        assert_eq!(Mode::parse(Some("1")), Some(Mode::Passes));
        assert_eq!(Mode::parse(Some("empty")), Some(Mode::Empty));
        for off in [None, Some(""), Some("0"), Some("EMPTY"), Some("2")] {
            assert_eq!(Mode::parse(off), None, "{off:?}");
        }
    }

    #[test]
    fn the_trampoline_jumps_back_into_the_image() {
        let (base, at, t) = targets();
        let code = passes_trampoline(&t, at).unwrap();
        assert_eq!(code.len(), 38);
        assert_eq!(
            &code[..2],
            &SITE_BYTES[..2],
            "the replaced inc eax comes first"
        );
        assert_eq!(target(&code, at, 26), base + u64::from(LOOP_HEAD));
        assert_eq!(target(&code, at, 33), t.counters + GAVE_UP);
        assert_eq!(target(&code, at, 38), base + u64::from(EPILOGUE));
        assert_eq!(u32::from_le_bytes(code[12..16].try_into().unwrap()), LIMIT);
    }

    #[test]
    fn the_empty_trampoline_leaves_restarts_or_goes_on() {
        let (base, at, t) = targets();
        let c = empty_trampoline(&t, at).unwrap();
        assert_eq!(c.len(), 105);
        // The empty test reads the group eax names and keeps only 0x80.
        assert_eq!(&c[..8], &[0x48, 0x8d, 0x1c, 0xc0, 0x48, 0xc1, 0xe3, 0x04]);
        assert_eq!(
            &c[13..18],
            &[0xc4, 0xe2, 0x71, 0x08, 0xc9],
            "vpsignb, as the title's insert"
        );
        // jne <empty> skips the pass count, going on and giving up.
        assert_eq!((c[25], 27 + c[26] as usize), (0x75, 66));
        assert_eq!(u32::from_le_bytes(c[37..41].try_into().unwrap()), LIMIT);
        // je <give up> skips going on: inc eax; jmp <loop head>.
        assert_eq!((c[45], 47 + c[46] as usize), (0x74, 54));
        assert_eq!(&c[47..50], &[0xff, 0xc0, 0xe9]);
        assert_eq!(target(&c, at, 54), base + u64::from(LOOP_HEAD));
        assert_eq!(target(&c, at, 61), t.counters + GAVE_UP);
        assert_eq!(target(&c, at, 66), base + u64::from(EPILOGUE));
        // empty: the groups pointer read again; the same table leaves.
        assert_eq!(&c[66..68], &[0x49, 0xbb]);
        assert_eq!(
            u64::from_le_bytes(c[68..76].try_into().unwrap()),
            base + u64::from(GROUPS)
        );
        assert_eq!(&c[76..79], &[0x49, 0x3b, 0x13], "cmp rdx, [r11]");
        assert_eq!((c[79], 81 + c[80] as usize), (0x75, 93));
        assert_eq!(target(&c, at, 88), t.counters + LEFT_AT_EMPTY);
        assert_eq!(target(&c, at, 93), base + u64::from(EPILOGUE));
        // A moved table: counted, then the probe starts again.
        assert_eq!(target(&c, at, 100), t.counters + STARTED_AGAIN);
        assert_eq!(target(&c, at, 105), base + u64::from(RESTART));
    }

    #[test]
    fn the_site_jump_lands_on_the_trampoline_and_fills_seven_bytes() {
        let (site, at) = (0x6fff_f263_b9d1u64, 0x6fff_ed45_0000u64);
        let j = jump(site, at).unwrap();
        let delta = i32::from_le_bytes(j[1..5].try_into().unwrap());
        assert_eq!((site + 5).wrapping_add(delta as i64 as u64), at);
        assert_eq!(&j[5..], &[0x90, 0x90]);
        assert!(
            jump(site, site + (1 << 40)).is_none(),
            "out of reach is refused"
        );
    }

    /// The replaced jump's own target is the loop head we return to.
    #[test]
    fn the_replaced_jump_went_to_the_loop_head() {
        let delta = i32::from_le_bytes(SITE_BYTES[3..7].try_into().unwrap());
        assert_eq!((i64::from(SITE) + 7 + i64::from(delta)) as u32, LOOP_HEAD);
    }

    /// The function's own load of the groups pointer names [`GROUPS`], so
    /// the byte check pins the address the trampoline reads.
    #[test]
    fn the_groups_load_names_the_groups_pointer() {
        let delta = i32::from_le_bytes(GROUPS_LOAD_BYTES[3..7].try_into().unwrap());
        assert_eq!(
            (i64::from(GROUPS_LOAD) + 7 + i64::from(delta)) as u32,
            GROUPS
        );
        const {
            assert!(
                RESTART < GROUPS_LOAD && GROUPS_LOAD < LOOP_HEAD,
                "the restart loads the table again"
            )
        };
    }

    /// murmur3's finalizer, the table's hash.
    fn fmix32(mut h: u32) -> u32 {
        h ^= h >> 16;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
        h = h.wrapping_mul(0xc2b2_ae35);
        h ^ (h >> 16)
    }

    /// A pooled object's handle, the table's key.
    fn key(pool: u32, slot: u32, generation: u32) -> u32 {
        ((pool & 0x1f) << 17) | (slot & 0x1_ffff) | (generation << 22)
    }

    /// The model the run tests build tables with matches the capture of
    /// session 2239: the object of pool 4, slot 5426 was entered under
    /// generation 4 (found in group 59 of 128) and looked up under 5
    /// (control byte 0x6f, first group 124).
    #[test]
    fn the_model_matches_the_capture() {
        let (now, filled) = (key(4, 5426, 5), key(4, 5426, 4));
        assert_eq!((now, filled), (0x0148_1532, 0x0108_1532));
        assert_eq!((fmix32(now) & 0x7f, (fmix32(now) >> 7) & 127), (0x6f, 124));
        assert_eq!((fmix32(filled) >> 7) & 127, 59);
        // The generation word 0xa02b1 the capture read gives generation 5.
        assert_eq!((0xa02b1u32 << 5) & 0xffc0_0000, 5 << 22);
    }

    /// The patched loop run on x86-64 Windows (or Wine): a stand-in for the
    /// title's probe, patched as [`patch`] patches the title's, over tables
    /// laid out and filled as the title's.
    #[cfg(all(windows, target_arch = "x86_64"))]
    mod run {
        use super::super::*;
        use super::{fmix32, key};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };

        /// Our stand-in for the title's probe from its restart point to its
        /// epilogue: the same registers, hash, loop and site as at
        /// +0x50eb7af..+0x50eb9d8, but the table's header in r13 (capacity
        /// at +0, groups at +8) instead of rip-relative loads, and when r12
        /// is not 0, a first probe of the groups r12 with the capacity r15d
        /// (a probe that loaded the table before it moved). A hit returns
        /// the slot's value in eax and 1 in r9d, the epilogue 0 in r9d.
        #[rustfmt::skip]
        const PROBE: [u8; 0xa1] = [
            0x53, // 00 push rbx
            0x41, 0x56, // 01 push r14
            0x89, 0xc8, // 03 mov eax, ecx (restart)
            0xc1, 0xe8, 0x10, // 05 shr eax, 16
            0x31, 0xc8, // 08 xor eax, ecx
            0x69, 0xc0, 0x6b, 0xca, 0xeb, 0x85, // 0a imul eax, eax, 0x85ebca6b
            0x89, 0xc2, // 10 mov edx, eax
            0xc1, 0xea, 0x0d, // 12 shr edx, 13
            0x31, 0xc2, // 15 xor edx, eax
            0x69, 0xd2, 0x35, 0xae, 0xb2, 0xc2, // 17 imul edx, edx, 0xc2b2ae35
            0x89, 0xd0, // 1d mov eax, edx
            0xc1, 0xe8, 0x10, // 1f shr eax, 16
            0x31, 0xd0, // 22 xor eax, edx
            0x4d, 0x85, 0xe4, // 24 test r12, r12
            0x75, 0x0a, // 27 jne 33
            0x45, 0x8b, 0x55, 0x00, // 29 mov r10d, [r13]
            0x49, 0x8b, 0x55, 0x08, // 2d mov rdx, [r13 + 8]
            0xeb, 0x09, // 31 jmp 3c
            0x45, 0x89, 0xfa, // 33 mov r10d, r15d
            0x4c, 0x89, 0xe2, // 36 mov rdx, r12
            0x45, 0x31, 0xe4, // 39 xor r12d, r12d
            0x41, 0xff, 0xca, // 3c dec r10d
            0x41, 0x89, 0xc3, // 3f mov r11d, eax
            0xc1, 0xe8, 0x07, // 42 shr eax, 7
            0x41, 0x80, 0xe3, 0x7f, // 45 and r11b, 0x7f
            0xc4, 0xc1, 0x79, 0x6e, 0xc3, // 49 vmovd xmm0, r11d
            0xc4, 0xe2, 0x79, 0x78, 0xc0, // 4e vpbroadcastb xmm0, xmm0
            0x44, 0x21, 0xd0, // 53 and eax, r10d (the loop head)
            0x48, 0x8d, 0x1c, 0xc0, // 56 lea rbx, [rax + 8*rax]
            0x48, 0xc1, 0xe3, 0x04, // 5a shl rbx, 4
            0xc5, 0xf9, 0x74, 0x0c, 0x1a, // 5e vpcmpeqb xmm1, xmm0, [rdx + rbx]
            0xc5, 0x79, 0xd7, 0xd9, // 63 vpmovmskb r11d, xmm1
            0x45, 0x85, 0xdb, // 67 test r11d, r11d
            0x74, 0x27, // 6a je 93
            0x48, 0x01, 0xd3, // 6c add rbx, rdx
            0x45, 0x0f, 0xb7, 0xf3, // 6f movzx r14d, r11w
            0xf3, 0x45, 0x0f, 0xbc, 0xde, // 73 tzcnt r11d, r14d
            0x42, 0x39, 0x4c, 0xdb, 0x10, // 78 cmp [rbx + 8*r11 + 0x10], ecx
            0x75, 0x0d, // 7d jne 8c
            0x42, 0x8b, 0x44, 0xdb, 0x14, // 7f mov eax, [rbx + 8*r11 + 0x14]
            0x41, 0xb9, 0x01, 0x00, 0x00, 0x00, // 84 mov r9d, 1
            0xeb, 0x11, // 8a jmp 9d
            0xc4, 0xc2, 0x08, 0xf3, 0xce, // 8c blsr r14d, r14d
            0x75, 0xe0, // 91 jne 73
            0xff, 0xc0, // 93 inc eax (the site)
            0xe9, 0xb9, 0xff, 0xff, 0xff, // 95 jmp 53
            0x45, 0x31, 0xc9, // 9a xor r9d, r9d (the epilogue)
            0x41, 0x5e, // 9d pop r14
            0x5b, // 9f pop rbx
            0xc3, // a0 ret
        ];
        const P_RESTART: u64 = 0x03;
        const P_LOOP_HEAD: u64 = 0x53;
        const P_SITE: u64 = 0x93;
        const P_EPILOGUE: u64 = 0x9a;

        /// A group as the title lays it out: 144 bytes.
        #[repr(C, align(16))]
        #[derive(Clone, Copy)]
        struct Group {
            control: [u8; 16],
            slots: [[u32; 2]; 16],
        }

        const EMPTY: Group = Group {
            control: [0x80; 16],
            slots: [[0; 2]; 16],
        };

        /// The table's header as the stand-in reads it.
        #[repr(C)]
        struct Header {
            capacity: u32,
            _keys: u32,
            groups: *mut Group,
        }

        /// The title's find-or-insert (+0x554f7e0) without growth: in each
        /// group along the key's probe, a slot with the key gets the value;
        /// else the group's first empty slot takes both.
        fn insert(groups: &mut [Group], key: u32, value: u32) {
            let h = fmix32(key);
            let (h2, mask) = ((h & 0x7f) as u8, groups.len() - 1);
            let mut g = (h >> 7) as usize & mask;
            loop {
                let group = &mut groups[g];
                if let Some(i) =
                    (0..16).find(|&i| group.control[i] == h2 && group.slots[i][0] == key)
                {
                    group.slots[i][1] = value;
                    return;
                }
                if let Some(i) = group.control.iter().position(|&c| c == 0x80) {
                    group.control[i] = h2;
                    group.slots[i] = [key, value];
                    return;
                }
                g = (g + 1) & mask;
            }
        }

        /// The group a key's probe starts at, in a table of `capacity`.
        fn home(key: u32, capacity: usize) -> usize {
            (fmix32(key) >> 7) as usize & (capacity - 1)
        }

        /// The stand-in patched for `mode` on one page of ours: the probe
        /// at 0, the trampoline at 0x800, the counters at 0xf00.
        struct Probe {
            code: u64,
            header: Box<Header>,
        }

        impl Probe {
            fn new(mode: Mode, groups: &mut [Group]) -> Self {
                // SAFETY: a new page of ours, never freed.
                let page = unsafe {
                    VirtualAlloc(
                        std::ptr::null(),
                        0x1000,
                        MEM_RESERVE | MEM_COMMIT,
                        PAGE_EXECUTE_READWRITE,
                    )
                }
                .cast::<u8>();
                assert!(!page.is_null());
                let mut header = Box::new(Header {
                    capacity: groups.len() as u32,
                    _keys: 0,
                    groups: groups.as_mut_ptr(),
                });
                let code = page as u64;
                let t = Targets {
                    loop_head: code + P_LOOP_HEAD,
                    epilogue: code + P_EPILOGUE,
                    restart: code + P_RESTART,
                    groups: &raw mut header.groups as u64,
                    counters: code + 0xf00,
                };
                let tramp = trampoline(mode, &t, code + 0x800).unwrap();
                let jump = jump(code + P_SITE, code + 0x800).unwrap();
                assert_eq!(&PROBE[P_SITE as usize..][..3], &SITE_BYTES[..3]);
                // SAFETY: inside the page.
                unsafe {
                    std::ptr::copy_nonoverlapping(PROBE.as_ptr(), page, PROBE.len());
                    std::ptr::copy_nonoverlapping(
                        jump.as_ptr(),
                        page.add(P_SITE as usize),
                        jump.len(),
                    );
                    std::ptr::copy_nonoverlapping(tramp.as_ptr(), page.add(0x800), tramp.len());
                }
                Self { code, header }
            }

            /// Looks `key` up: its value on a hit, `None` through the
            /// epilogue. `stale` is a table the probe loaded before the
            /// header moved to the current one.
            fn lookup(&self, key: u32, stale: Option<&mut [Group]>) -> Option<u32> {
                let (stale, stale_capacity) =
                    stale.map_or((0, 0), |g| (g.as_mut_ptr() as u64, g.len() as u64));
                let (value, found): (u64, u64);
                // SAFETY: the stand-in and its trampoline read the header
                // and groups and write only the counters in their page.
                unsafe {
                    std::arch::asm!(
                        "call {code}",
                        code = in(reg) self.code,
                        in("rcx") u64::from(key),
                        in("r13") &raw const *self.header,
                        inout("r12") stale => _,
                        in("r15") stale_capacity,
                        out("rax") value,
                        out("r9") found,
                        out("rdx") _,
                        out("r10") _,
                        out("r11") _,
                        out("xmm0") _,
                        out("xmm1") _,
                    );
                }
                (found == 1).then_some(value as u32)
            }

            /// The counters: left at an empty slot, gave up, started again.
            fn counts(&self) -> [u32; 3] {
                // SAFETY: the counters in our page.
                [LEFT_AT_EMPTY, GAVE_UP, STARTED_AGAIN].map(|k| unsafe {
                    std::ptr::read_volatile((self.code + 0xf00 + k) as *const u32)
                })
            }
        }

        /// The capture's table: 128 groups and 672 keys, among them the
        /// object of pool 4, slot 5426 entered under generation 4. The
        /// others are objects of pools 1-12 and their frame indices.
        fn captured() -> (Vec<Group>, Vec<(u32, u32)>) {
            let mut groups = vec![EMPTY; 128];
            let mut keys = vec![(key(4, 5426, 4), 0)];
            for n in 1..672u32 {
                keys.push((key(1 + n % 12, n * 37 % 0x1_ffff, n % 1024), n));
            }
            for &(k, v) in &keys {
                insert(&mut groups, k, v);
            }
            (groups, keys)
        }

        /// The race the capture of session 2239 found: the slot was reused
        /// (generation 5) between the fill (generation 4) and the lookup.
        /// The stock loop never ends; `=1` leaves after 4M passes; `empty`
        /// at the first group with an empty slot. Every key the fill
        /// entered is still found with its value.
        #[test]
        fn the_generation_race_leaves_at_the_first_empty_slot() {
            let (mut groups, keys) = captured();
            let probe = Probe::new(Mode::Empty, &mut groups);
            for &(k, v) in &keys {
                assert_eq!(probe.lookup(k, None), Some(v), "key {k:#x}");
            }
            assert_eq!(probe.counts(), [0, 0, 0]);
            assert_eq!(probe.lookup(key(4, 5426, 5), None), None);
            assert_eq!(probe.counts(), [1, 0, 0], "left at an empty slot");

            let passes = Probe::new(Mode::Passes, &mut groups);
            assert_eq!(passes.lookup(key(4, 5426, 4), None), Some(0));
            assert_eq!(passes.lookup(key(4, 5426, 5), None), None);
            assert_eq!(passes.counts(), [0, 1, 0], "gave up after 4M passes");
        }

        /// A key whose probe crosses full groups, full of keys with its
        /// control byte too, is found; an absent one with the same home
        /// leaves only at the group after them.
        #[test]
        fn keys_past_full_groups_are_found() {
            let mut groups = vec![EMPTY; 128];
            let mut same = (0u32..).filter(|&k| fmix32(k) & 0x3fff == fmix32(7) & 0x3fff);
            let keys: Vec<u32> = same.by_ref().take(40).collect();
            for (v, &k) in keys.iter().enumerate() {
                insert(&mut groups, k, v as u32 + 100);
            }
            let first = home(keys[0], 128);
            assert!(
                groups[first].control.iter().all(|&c| c != 0x80),
                "the home group is full"
            );
            assert!(
                groups[(first + 1) & 127].control.iter().all(|&c| c != 0x80),
                "and the next"
            );
            let probe = Probe::new(Mode::Empty, &mut groups);
            for (v, &k) in keys.iter().enumerate() {
                assert_eq!(probe.lookup(k, None), Some(v as u32 + 100), "key {k:#x}");
            }
            let absent = same.next().unwrap();
            assert_eq!(probe.lookup(absent, None), None);
            assert_eq!(probe.counts(), [1, 0, 0]);
        }

        /// Only 0x80 is empty, as in the title's insert: other control
        /// bytes with the top bit set (0x81-0xff) do not end the probe.
        #[test]
        fn only_0x80_is_an_empty_slot() {
            let mut groups = vec![EMPTY; 4];
            let k = key(12, 77, 3);
            let at = home(k, 4);
            groups[at].control = [
                0xfe, 0xff, 0x81, 0xc0, 0xfe, 0xff, 0x81, 0xc0, 0xfe, 0xff, 0x81, 0xc0, 0xfe, 0xff,
                0x81, 0xc0,
            ];
            insert(&mut groups, k, 42);
            assert_ne!(
                home(k, 4),
                (0..4)
                    .find(|&g| groups[g].slots.iter().any(|s| s[0] == k))
                    .unwrap()
            );
            let probe = Probe::new(Mode::Empty, &mut groups);
            assert_eq!(probe.lookup(k, None), Some(42));
            assert_eq!(probe.counts(), [0, 0, 0]);
        }

        /// The table grew while a probe walked the old groups, which the
        /// move left empty: the probe starts again on the new table and
        /// finds the key there; an absent key then leaves there.
        #[test]
        fn a_probe_of_a_moved_table_starts_again() {
            let (mut groups, keys) = captured();
            let mut old = vec![EMPTY; 64];
            let probe = Probe::new(Mode::Empty, &mut groups);
            let (k, v) = keys[300];
            assert_eq!(probe.lookup(k, Some(&mut old)), Some(v));
            assert_eq!(probe.counts(), [0, 0, 1], "started again, found");
            assert_eq!(probe.lookup(key(4, 5426, 5), Some(&mut old)), None);
            assert_eq!(
                probe.counts(),
                [1, 0, 2],
                "started again, then left at an empty slot"
            );
        }

        /// A cleared table (every control byte 0x80) leaves at once.
        #[test]
        fn a_cleared_table_leaves_at_once() {
            let mut groups = vec![EMPTY; 128];
            let probe = Probe::new(Mode::Empty, &mut groups);
            assert_eq!(probe.lookup(key(4, 5426, 5), None), None);
            assert_eq!(probe.counts(), [1, 0, 0]);
        }

        /// Memory with no empty slot anywhere (freed or not yet a table)
        /// still ends: the pass count gives up as `=1` does.
        #[test]
        fn groups_without_an_empty_slot_still_end() {
            let mut groups = vec![
                Group {
                    control: [0x01; 16],
                    slots: [[0; 2]; 16]
                };
                4
            ];
            let probe = Probe::new(Mode::Empty, &mut groups);
            assert_eq!(probe.lookup(key(4, 5426, 5), None), None);
            assert_eq!(probe.counts(), [0, 1, 0]);
        }
    }
}
