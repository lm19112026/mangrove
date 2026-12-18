//! The title's pool for its render targets, made larger when it renders
//! more pixels than the console does (`TARPON_TARGET_POOL_MB`).
//!
//! Grand Theft Auto VI 1.0.2.1 (b99f876b...) sets up nine fixed-size pools
//! at start (+0x1e1cf60), their sizes copied per console from a table in
//! its read-only data (+0x1e1ced0; Series S at +0x6186250, Series X at
//! +0x61862a0, a total and nine sizes each). The third one (2,199 MiB on
//! Series X, 1,277 MiB on Series S) is committed with one `XMemVirtualAlloc`
//! and handed to an allocator (+0x71c2808) that the textures the title
//! creates itself are placed in: render targets, depth, the upscaler's
//! inputs. The sizes are the console's and do not follow the render size:
//! Series X ships rendering 2560x1440 for a 3840x2160 output. Rendering
//! 3840x2160 (`TARPON_UPSCALER=7` on Series X, whose FidelityFX renders at
//! the output size, or `TARPON_RENDER_SCALE=1.0`) makes every render-size
//! target 2.25 times as large, the pool runs out while the targets are
//! made, and the title stops at its allocators' out-of-memory breakpoint
//! (+0x2219650; in one run 33,423,360 bytes were asked, a 3840x2176 target
//! of four bytes a pixel).
//!
//! Here the pool's size in that table grows with the pixels rendered,
//! before the title reads it. The allocator keeps offsets and sizes in 32
//! bits (its allocate, +0x1410ca6d0, returns `0xffffffff` for none), so a
//! pool stays below 4 GiB ([`LARGEST`]). The memory is the title's own
//! `XMemVirtualAlloc`, which Tarpon does not budget; untouched pages cost
//! no memory on the host.
//!
//! **The targets' shared pages.** Behind that stop is a second one
//! (+0x2473e88). The render targets of a frame that are not alive at
//! the same time share physical pages: the title lays them out by their
//! lifetimes (+0x2473e20) over a set of 64 KiB pages it allocates once
//! (`XMemAllocatePhysicalPages`, +0x5eb2780, the count from +0x1d488a0:
//! 0x2c60 pages, 710 MiB, on Series X; 0x1290, 297 MiB, on Series S), and
//! traps when the layout needs more than there are: 1,294 MiB for
//! 3840x2160 on Series X. The page numbers go into an array in the title's
//! data (+0x75eaee0) with room for 0x4000 of them (1,024 MiB; the next
//! variable follows). So the count grows with the pixels rendered like the
//! pool, and past 0x4000 pages the four places that name the array
//! (+0x2473fa1, +0x2474079, +0x24740ec, +0x5eb278d) are pointed at an array
//! of ours near the image. The count is shifted to bytes in 32 bits, so
//! 0xffff pages is the most (`TARPON_TARGET_PAGES_MB`).
//!
//! Only offsets, the sizes and the short byte patterns compared are stored
//! here (docs/asset-policy.md).

use crate::resolution::Site;

const MIB: u64 = 1 << 20;

/// The largest size a pool is given: the title's allocator counts in 32
/// bits and keeps `0xffffffff` for "none".
pub const LARGEST: u64 = 4095 * MIB;

/// What the title's render targets were measured to need at 3840x2160 on
/// Series X (run mt399, 11 Dec): pool 2 in use, and the shared pages needed
/// at once (run mt382). Both grow about with the pixels rendered; they are
/// what [`supersample_fit`] scales to judge a render size above the output's.
pub const MEASURED_4K: (u64, u64) = (2537 * MIB, 1293 * MIB);

/// The pixels the measurements in [`MEASURED_4K`] were made at.
const MEASURED_PIXELS: u64 = 3840 * 2160;

/// What a render above the output needs of the title's two limits, against
/// what they can give (the pool at most [`LARGEST`], the pages at most
/// [`MOST_PAGES`] of 64 KiB): `(pool bytes, pool fits, page bytes, pages fit)`.
/// An estimate by the pixels; a run that stops at the title's
/// out-of-memory breakpoint (+0x2219650) or page stop (+0x2473e88) says
/// what was missing.
pub fn supersample_fit(render: (u32, u32)) -> (u64, bool, u64, bool) {
    let now = u128::from(render.0) * u128::from(render.1);
    let scaled = |measured: u64| {
        u64::try_from((u128::from(measured) * now).div_ceil(u128::from(MEASURED_PIXELS)))
            .unwrap_or(u64::MAX)
    };
    let (pool, pages) = (scaled(MEASURED_4K.0), scaled(MEASURED_4K.1));
    (
        pool,
        pool <= LARGEST,
        pages,
        pages <= u64::from(MOST_PAGES) * PAGE,
    )
}

/// A console's pool: where its size is, the size, and the render size the
/// console ships with (what the size was made for).
pub struct Pool {
    pub site: Site,
    pub size: u64,
    pub renders: (u32, u32),
}

/// Series X: 2,199 MiB, rendering 2560x1440 (its own upscaler at 2/3 of
/// 3840x2160).
pub const SERIES_X: Pool = Pool {
    site: Site {
        at: 0x61862b8,
        what: "render targets' pool size (Series X)",
        bytes: &0x8970_0000u64.to_le_bytes(),
    },
    size: 0x8970_0000,
    renders: (2560, 1440),
};

/// Series S: 1,277 MiB, rendering 1280x720 (FidelityFX at 2/3 of
/// 1920x1080).
pub const SERIES_S: Pool = Pool {
    site: Site {
        at: 0x6186268,
        what: "render targets' pool size (Series S)",
        bytes: &0x4fd0_0000u64.to_le_bytes(),
    },
    size: 0x4fd0_0000,
    renders: (1280, 720),
};

/// What `TARPON_TARGET_POOL_MB` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asked {
    /// Unset: the pool grows with the pixels rendered ([`grown`]).
    Auto,
    /// `0`: the console's size, whatever is rendered.
    Console,
    /// This many bytes.
    Size(u64),
}

/// `TARPON_TARGET_POOL_MB=<MiB>`: 1 to 4095, or `0` for the console's
/// size. `Err` says what is wrong with another value.
pub fn asked(value: Option<&str>) -> Result<Asked, &'static str> {
    let Some(value) = value else {
        return Ok(Asked::Auto);
    };
    match value.trim().parse::<u64>() {
        Ok(0) => Ok(Asked::Console),
        Ok(mb) if mb * MIB <= UNITS_LARGEST => Ok(Asked::Size(mb * MIB)),
        _ => Err(
            "expected MiB, 1 to 32768 (above 4095 the pool's allocator is moved to 16-byte units), or 0 for the console's size",
        ),
    }
}

/// The size `pool` needs for rendering `render`: the console's size times
/// the pixels rendered over the pixels the console renders, to the next
/// MiB, at most [`LARGEST`]. `None` when that is not more than the console
/// renders: the pool stays as it is.
// shortcut: all of the pool is taken to grow with the render size; the part
// that follows the output size or neither is not known (count it in a run,
// the out-of-memory report names what is in use), so this asks for more
// than is needed, which costs address space only.
pub fn grown(pool: &Pool, render: (u32, u32)) -> Option<u64> {
    let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
    let (now, console) = (pixels(render), pixels(pool.renders));
    if now <= console {
        return None;
    }
    let size = (u128::from(pool.size) * u128::from(now)).div_ceil(u128::from(console));
    let size = u64::try_from(size).unwrap_or(u64::MAX).min(LARGEST);
    Some(size.next_multiple_of(MIB).min(LARGEST))
}

/// The size to write for `asked` when the title renders `render`, if any.
pub fn wanted(pool: &Pool, asked: Asked, render: (u32, u32)) -> Option<u64> {
    match asked {
        Asked::Auto => grown(pool, render),
        Asked::Console => None,
        Asked::Size(size) => (size != pool.size).then_some(size),
    }
}

/// Applies `TARPON_TARGET_POOL_MB`, or the growth the render size asks
/// for, to the pool of the console the title is told it runs on; a line in
/// the log and on standard output when the size changes or could not.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, series_s: bool, render: (u32, u32)) {
    use crate::resolution::Patched;
    let spec = std::env::var("TARPON_TARGET_POOL_MB").ok();
    let asked = asked(spec.as_deref()).unwrap_or_else(|why| {
        eprintln!(
            "Tarpon: TARPON_TARGET_POOL_MB={}: {why}",
            spec.as_deref().unwrap_or_default()
        );
        Asked::Auto
    });
    if render.0 * render.1 > 3840 * 2160 {
        let (pool, pool_fits, pages, pages_fit) = supersample_fit(render);
        if !pool_fits || !pages_fit {
            tracing::warn!(render = ?render, pool_mb = pool / MIB, pages_mb = pages / MIB, "target pool: this render size is estimated not to fit the title's limits (4095 MiB pool, 4095 MiB pages)");
            println!(
                "target pool    WARNING: {}x{} needs about {} MiB of pool (at most {}) and {} MiB of shared pages (at most {}): the title will probably stop at its out-of-memory breakpoint; render fewer pixels (TARPON_SUPERSAMPLE)",
                render.0,
                render.1,
                pool / MIB,
                LARGEST / MIB,
                pages / MIB,
                u64::from(MOST_PAGES) * PAGE / MIB
            );
        }
    }
    // SAFETY: the caller's promise.
    unsafe { apply_pages(base, size, series_s, render) };
    let pool = if series_s { &SERIES_S } else { &SERIES_X };
    let Some(mut bytes) = wanted(pool, asked, render) else {
        return;
    };
    // Above 4095 MiB the title's pool allocator (32-bit offsets) is moved to units of 16 bytes first.
    if bytes > LARGEST {
        // SAFETY: the caller's promise.
        match unsafe { apply_units(base, size) } {
            Patched::Done => {}
            other => {
                tracing::warn!(done = ?other, "target pool: the 16-byte units of the pool's allocator could not be set up (another build?): the pool stays at 4095 MiB");
                eprintln!("Tarpon: target pool: more than 4095 MiB asked but the allocator could not be moved to 16-byte units ({other:?}): 4095 MiB");
                bytes = LARGEST;
            }
        }
    }
    // SAFETY: the caller's promise.
    let done = unsafe { crate::resolution::write(base, size, &pool.site, &bytes.to_le_bytes()) };
    let (mb, console_mb) = (bytes / MIB, pool.size / MIB);
    let (w, h) = render;
    let (cw, ch) = pool.renders;
    let why = match asked {
        Asked::Size(_) => "TARPON_TARGET_POOL_MB".to_owned(),
        _ => format!(
            "rendering {w}x{h}, the console {cw}x{ch}; TARPON_TARGET_POOL_MB=<MiB> sets it, 0 leaves it"
        ),
    };
    match done {
        Patched::Done => {
            tracing::info!(mb, console_mb, render = ?render, "target pool: the title's render target pool is made larger")
        }
        _ => {
            tracing::warn!(mb, console_mb, done = ?done, "target pool: not changed (another build?)")
        }
    }
    println!(
        "target pool    {mb} MiB for the console's {console_mb} ({why}) at title+{:#x}: {done:?}",
        pool.site.at
    );
}


// ---------------------------------------------------------------------------------------------
// The pool's allocator in units of 16 bytes (`TARPON_TARGET_POOL_MB` above 4095).
//
// The class of the nine pools (vtable +0x61883a0) keeps a sub-allocator at this+0x38 (a list of 20-byte nodes,
// 32-bit offsets and sizes; alloc +0x10ca6d0, free +0x53ea050, init +0x554f680, the top-down alloc +0x221a750,
// the size of an allocation +0x50924c0, the largest free block +0x4ee29a0) whose code serves other classes too.
// Nothing of it is changed. The pool class's own wrappers are made to hand it sizes and alignments in units of
// 16 bytes and to turn its offsets back into bytes, by pointing the six call sites that call it at stubs (in
// memory of ours near the image) and the two vtable slots that return its used and free counters (this+0x58 and
// +0x60, the sub-allocator's own, now in units) at stubs that shift them back. Pointers, `this+0x20` (the base)
// and `this+0x30` (the size) stay bytes. Offsets are then good to 64 GiB.
//
// All accesses to a pool object found in the image go through those wrappers or its vtable: the one pool of ours
// is a static object (+0x71c2808) that only its set-up function names; the other direct calls of the
// getters sit in a compare-the-slot-then-call-it thunk, which takes our stub from the vtable.

/// The most a pool can be given with the units (the sub-allocator's sizes are 32 bits of 16 bytes: 64 GiB).
pub const UNITS_LARGEST: u64 = 32768 * MIB;

static UNITS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the pool allocator was moved to units (the counters it keeps are then in 16-byte units).
pub fn units_active() -> bool {
    UNITS_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// What a call site's stub does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stub {
    /// Size (rdx) rounded up and alignment (r8) in units, the offset back in bytes (`0xffffffff` stays).
    Alloc,
    /// Offset (rdx) in units, then on to the original.
    ShiftRdx,
    /// Offset (r8) in units; the size it returns back in bytes.
    Size,
    /// The size it returns back in bytes.
    Largest,
}

/// A `call rel32` in the pool class's code that is redirected: the site (a [`Site`] with its five bytes), the
/// function it calls and what the stub does.
pub struct CallSite {
    pub site: Site,
    pub target: usize,
    pub stub: Stub,
}

pub const CALL_SITES: [CallSite; 6] = [
    CallSite {
        site: Site {
            at: 0x221a65d,
            what: "pool allocate: sub-allocator alloc",
            bytes: &[0xe8, 0x6e, 0x00, 0xeb, 0xfe],
        },
        target: 0x10ca6d0,
        stub: Stub::Alloc,
    },
    CallSite {
        site: Site {
            at: 0x221a713,
            what: "pool allocate from the top: sub-allocator top alloc",
            bytes: &[0xe8, 0x38, 0x00, 0x00, 0x00],
        },
        target: 0x221a750,
        stub: Stub::Alloc,
    },
    CallSite {
        site: Site {
            at: 0x53ea02f,
            what: "pool free: sub-allocator free",
            bytes: &[0xe8, 0x1c, 0x00, 0x00, 0x00],
        },
        target: 0x53ea050,
        stub: Stub::ShiftRdx,
    },
    CallSite {
        site: Site {
            at: 0x5b1a81f,
            what: "pool constructor: sub-allocator init",
            bytes: &[0xe8, 0x5c, 0x4e, 0xa3, 0xff],
        },
        target: 0x554f680,
        stub: Stub::ShiftRdx,
    },
    CallSite {
        site: Site {
            at: 0x50924a0,
            what: "pool allocation size: sub-allocator lookup",
            bytes: &[0xe8, 0x1b, 0x00, 0x00, 0x00],
        },
        target: 0x50924c0,
        stub: Stub::Size,
    },
    CallSite {
        site: Site {
            at: 0x4ee297f,
            what: "pool largest free block: sub-allocator query",
            bytes: &[0xe8, 0x1c, 0x00, 0x00, 0x00],
        },
        target: 0x4ee29a0,
        stub: Stub::Largest,
    },
];

/// The pool class's vtable, and the two slots (12: bytes in use, 14: bytes free) whose original functions are
/// shared with other classes and so cannot be changed: their entries point at stubs instead.
pub const POOL_VTABLE: usize = POOL_ALLOCATOR_TABLE;
pub const VTABLE_SLOTS: [(usize, usize); 2] = [(12, 0x50e4f70), (14, 0x78aff0)];

/// A `call rel32` from `at` (the address of its first byte) to `to`; `None` when out of reach.
pub fn rel_call(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let mut c = [0xe8, 0, 0, 0, 0];
    c[1..].copy_from_slice(&rel.to_le_bytes());
    Some(c)
}

/// The target of a `call rel32` at image offset `at` with these bytes.
pub fn call_target(at: usize, bytes: &[u8]) -> Option<usize> {
    if bytes.len() != 5 || bytes[0] != 0xe8 {
        return None;
    }
    let rel = i32::from_le_bytes(bytes[1..].try_into().ok()?);
    usize::try_from(at as i64 + 5 + i64::from(rel)).ok()
}

/// The machine code of a stub that calls or jumps to the original at `orig` (an absolute address).
pub fn stub_code(stub: Stub, orig: u64) -> Vec<u8> {
    let imm = orig.to_le_bytes();
    let mut c: Vec<u8> = Vec::new();
    let call_orig = |c: &mut Vec<u8>| {
        c.extend([0x48, 0x83, 0xec, 0x28]); // sub rsp, 0x28
        c.extend([0x48, 0xb8]); // mov rax, imm64
        c.extend(imm);
        c.extend([0xff, 0xd0]); // call rax
    };
    let ret = |c: &mut Vec<u8>| {
        c.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]); // add rsp, 0x28 ; ret
    };
    match stub {
        Stub::Alloc => {
            c.extend([0x48, 0x83, 0xc2, 0x0f]); // add rdx, 15
            c.extend([0x48, 0xc1, 0xea, 0x04]); // shr rdx, 4
            c.extend([0x49, 0xc1, 0xe8, 0x04]); // shr r8, 4
            c.extend([0xb8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1 (no flags)
            c.extend([0x4c, 0x0f, 0x44, 0xc0]); // cmovz r8, rax: an alignment under a unit is one unit
            call_orig(&mut c);
            c.extend([0xb9, 0xff, 0xff, 0xff, 0xff]); // mov ecx, 0xffffffff
            c.extend([0x48, 0x39, 0xc8]); // cmp rax, rcx
            c.extend([0x74, 0x04]); // je +4: none stays none
            c.extend([0x48, 0xc1, 0xe0, 0x04]); // shl rax, 4
            ret(&mut c);
        }
        Stub::ShiftRdx => {
            c.extend([0x48, 0xc1, 0xea, 0x04]); // shr rdx, 4
            c.extend([0x48, 0xb8]); // mov rax, imm64
            c.extend(imm);
            c.extend([0xff, 0xe0]); // jmp rax
        }
        Stub::Size => {
            c.extend([0x49, 0xc1, 0xe8, 0x04]); // shr r8, 4
            call_orig(&mut c);
            c.extend([0x89, 0xc0]); // mov eax, eax
            c.extend([0x48, 0xc1, 0xe0, 0x04]); // shl rax, 4
            ret(&mut c);
        }
        Stub::Largest => {
            call_orig(&mut c);
            c.extend([0x48, 0xc1, 0xe0, 0x04]); // shl rax, 4
            ret(&mut c);
        }
    }
    c
}

/// The stub for vtable slot 12 (bytes in use) when `free` is false, 14 (bytes free) when true.
pub fn counter_stub(free: bool) -> Vec<u8> {
    let mut c = Vec::new();
    if free {
        c.extend([0x48, 0x8b, 0x41, 0x60]); // mov rax, [rcx+0x60]
        c.extend([0x48, 0x2b, 0x41, 0x58]); // sub rax, [rcx+0x58]
    } else {
        c.extend([0x48, 0x8b, 0x41, 0x58]); // mov rax, [rcx+0x58]
    }
    c.extend([0x48, 0xc1, 0xe0, 0x04]); // shl rax, 4
    c.push(0xc3); // ret
    c
}

/// Memory we can execute, near the image at `base` (a `call rel32` reaches 2 GiB), below it as the loader's other
/// pools are.
#[cfg(windows)]
fn code_near(base: usize, len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    let len = len.next_multiple_of(PAGE as usize);
    (1..1900usize).find_map(|step| {
        let want = base.checked_sub(len.next_multiple_of(1 << 20) + (step << 20))?;
        // SAFETY: a plain allocation at a hint; failure returns null.
        let at = unsafe {
            VirtualAlloc(
                want as *const _,
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            )
        };
        (!at.is_null()).then_some(at as usize)
    })
}

/// Moves the pool class's allocator to units of 16 bytes ([`CALL_SITES`], [`VTABLE_SLOTS`]): every site is
/// checked first, and nothing is changed unless all of them are as expected.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply_units(base: usize, size: usize) -> crate::resolution::Patched {
    use crate::resolution::Patched;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if units_active() {
        return Patched::Done;
    }
    // The call sites' bytes, the vtable entries: compared before anything is written.
    for c in &CALL_SITES {
        // SAFETY: the caller's promise.
        let found = unsafe { crate::resolution::matches(base, size, &c.site) };
        if found != Patched::Done {
            return found;
        }
        if call_target(c.site.at, c.site.bytes) != Some(c.target) {
            return Patched::Failed("a call site does not call what it should");
        }
    }
    let table = base + POOL_VTABLE;
    for &(slot, old) in &VTABLE_SLOTS {
        let at = table + 8 * slot;
        if at + 8 > base + size {
            return Patched::Failed("the vtable is outside the image");
        }
        // SAFETY: inside the mapped image (checked).
        let value = unsafe { (at as *const u64).read_unaligned() } as usize;
        // (the image keeps its preferred base in the file; a relocated one holds the base it was put at)
        if value != base + old && value != 0x1_4000_0000 + old {
            return Patched::Differs;
        }
    }
    // The stubs, one after the other in memory of ours.
    let mut code: Vec<u8> = Vec::new();
    let mut at_stub: Vec<usize> = Vec::new();
    let Some(mem) = code_near(base, 0x1000) else {
        return Patched::Failed("no memory near the image for the stubs");
    };
    for c in &CALL_SITES {
        while !code.len().is_multiple_of(16) {
            code.push(0xcc);
        }
        at_stub.push(mem + code.len());
        code.extend(stub_code(c.stub, (base + c.target) as u64));
    }
    let mut counters: Vec<usize> = Vec::new();
    for (k, _) in VTABLE_SLOTS.iter().enumerate() {
        while !code.len().is_multiple_of(16) {
            code.push(0xcc);
        }
        counters.push(mem + code.len());
        code.extend(counter_stub(k == 1));
    }
    if code.len() > 0x1000 {
        return Patched::Failed("the stubs do not fit");
    }
    let mut calls: Vec<[u8; 5]> = Vec::new();
    for (c, stub) in CALL_SITES.iter().zip(&at_stub) {
        let Some(call) = rel_call(base + c.site.at, *stub) else {
            return Patched::Failed("a stub is out of reach of its call site");
        };
        calls.push(call);
    }
    // SAFETY: our own page, just made, `code.len()` at most its size.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), mem as *mut u8, code.len());
        FlushInstructionCache(GetCurrentProcess(), mem as *const _, code.len());
    }
    let parts: Vec<(&Site, &[u8])> = CALL_SITES
        .iter()
        .zip(&calls)
        .map(|(c, call)| (&c.site, call.as_slice()))
        .collect();
    // SAFETY: the caller's promise.
    let done = unsafe { crate::resolution::write_together(base, size, &parts) };
    if done != Patched::Done {
        return done;
    }
    // The vtable (read-only data): the two counters.
    for (&(slot, _), stub) in VTABLE_SLOTS.iter().zip(&counters) {
        let at = table + 8 * slot;
        let mut old = 0;
        // SAFETY: inside the image (checked), made writable for the write and put back; nothing runs it yet.
        unsafe {
            if VirtualProtect(at as *const _, 8, PAGE_READWRITE, &mut old) == 0 {
                return Patched::Failed("Windows would not make the vtable writable");
            }
            (at as *mut u64).write_unaligned(*stub as u64);
            let mut was = 0;
            VirtualProtect(at as *const _, 8, old, &mut was);
        }
    }
    UNITS_ON.store(true, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        stubs = at_stub.len() + counters.len(),
        code = format_args!("{mem:#x}"),
        "target pool: the pool allocator counts in 16-byte units (offsets good to 64 GiB)"
    );
    Patched::Done
}

/// 64 KiB, the size of one of the title's physical pages.
const PAGE: u64 = 1 << 16;

/// +0x1d488a0 from +0x1d488ac: the count of the targets' shared pages,
/// 0x1290 on Series S and 0x2c60 on Series X, and its shift to bytes for the
/// allocation.
pub const PAGES: Site = Site {
    at: 0x1d488ac,
    what: "render targets' shared pages",
    bytes: &[
        0xb8, 0x90, 0x12, 0x00, 0x00, // mov eax, 1290h (Series S)
        0xbe, 0x60, 0x2c, 0x00, 0x00, // mov esi, 2C60h (Series X)
        0x48, 0x0f, 0x45, 0xf0, // cmovne rsi, rax
        0x89, 0xf1, 0xc1, 0xe1, 0x10, // mov ecx, esi ; shl ecx, 16
    ],
};

/// The consoles' counts in [`PAGES`]: (Series X, Series S).
pub const CONSOLE_PAGES: (u32, u32) = (0x2c60, 0x1290);

/// The most pages: their bytes are counted in 32 bits.
pub const MOST_PAGES: u32 = 0xffff;

/// The title's array of the pages' numbers and the room it has.
pub const PAGE_ARRAY: usize = 0x75eaee0;
pub const PAGE_ARRAY_ROOM: u32 = 0x4000;

/// The places that name [`PAGE_ARRAY`]: `lea r11, [array]` three times in
/// the layout (+0x2473e20) and `lea r8, [array]` where the pages are
/// allocated.
pub const PAGE_ARRAY_SITES: [Site; 4] = [
    Site {
        at: 0x2473fa1,
        what: "render targets' page array (layout)",
        bytes: &[0x4c, 0x8d, 0x1d, 0x38, 0x6f, 0x17, 0x05],
    },
    Site {
        at: 0x2474079,
        what: "render targets' page array (layout, after a mapping)",
        bytes: &[0x4c, 0x8d, 0x1d, 0x60, 0x6e, 0x17, 0x05],
    },
    Site {
        at: 0x24740ec,
        what: "render targets' page array (layout, next target)",
        bytes: &[0x4c, 0x8d, 0x1d, 0xed, 0x6d, 0x17, 0x05],
    },
    Site {
        at: 0x5eb278d,
        what: "render targets' page array (allocation)",
        bytes: &[0x4c, 0x8d, 0x05, 0x4c, 0x87, 0x73, 0x01],
    },
];

/// `TARPON_TARGET_PAGES_MB=<MiB>`: 1 to 4095, or `0` for the console's
/// count; as [`asked`], in pages of 64 KiB.
pub fn asked_pages(value: Option<&str>) -> Result<Asked, &'static str> {
    const WHY: &str = "expected MiB, 1 to 4095 (the title counts their bytes in 32 bits), or 0 for the console's";
    match asked(value).map_err(|_| WHY)? {
        Asked::Size(bytes) if bytes > LARGEST => Err(WHY),
        other => Ok(other),
    }
}

/// The pages for rendering `render` where the console has `console` pages
/// for rendering `renders`: in proportion to the pixels, at most
/// [`MOST_PAGES`]; `None` when that is not more than the console renders.
/// A 3840x2160 render on Series X needed 1.82 times the console's pages
/// for 2.25 times the pixels.
pub fn grown_pages(console: u32, renders: (u32, u32), render: (u32, u32)) -> Option<u32> {
    let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
    let (now, was) = (pixels(render), pixels(renders));
    if now <= was {
        return None;
    }
    let pages = (u64::from(console) * now).div_ceil(was);
    Some(pages.min(u64::from(MOST_PAGES)) as u32)
}

/// The count to write for `asked`, if any ([`wanted`], for the pages).
pub fn wanted_pages(
    console: u32,
    renders: (u32, u32),
    asked: Asked,
    render: (u32, u32),
) -> Option<u32> {
    match asked {
        Asked::Auto => grown_pages(console, renders, render),
        Asked::Console => None,
        Asked::Size(bytes) => {
            let pages = bytes.div_ceil(PAGE).min(u64::from(MOST_PAGES)) as u32;
            (pages != console).then_some(pages)
        }
    }
}

/// What goes at [`PAGES`] for `pages` on the console told: its count
/// replaced, the other's and the rest as they are.
pub fn pages_code(series_s: bool, pages: u32) -> Vec<u8> {
    let mut c = PAGES.bytes.to_vec();
    let at = if series_s { 1 } else { 6 };
    c[at..at + 4].copy_from_slice(&pages.to_le_bytes());
    c
}

/// What goes at `site` (one of [`PAGE_ARRAY_SITES`], in the image at
/// `base`) to name the array at `array` instead: the same `lea` with its
/// displacement, or `None` when `array` is out of its reach.
pub fn array_code(site: &Site, base: usize, array: usize) -> Option<Vec<u8>> {
    let next = (base + site.at + site.bytes.len()) as i64;
    let rel = i32::try_from(array as i64 - next).ok()?;
    let mut c = site.bytes[..3].to_vec();
    c.extend(rel.to_le_bytes());
    Some(c)
}

/// Memory of ours for `pages` page numbers within reach of the image at
/// `base` (below it, as the loader's other pools are), zeroed; `None` if
/// there is none.
#[cfg(windows)]
fn array_near(base: usize, pages: u32) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    let len = (pages as usize * 8).next_multiple_of(PAGE as usize);
    (1..1900usize).find_map(|step| {
        let want = base.checked_sub(len.next_multiple_of(1 << 20) + (step << 20))?;
        // SAFETY: a plain allocation at a hint; failure returns null.
        let at = unsafe {
            VirtualAlloc(
                want as *const _,
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        (!at.is_null()).then_some(at as usize)
    })
}

/// Applies `TARPON_TARGET_PAGES_MB`, or the growth the render size asks
/// for, to the targets' shared pages; a line when the count changes or
/// could not.
///
/// # Safety
/// As [`apply_asked`].
#[cfg(windows)]
unsafe fn apply_pages(base: usize, size: usize, series_s: bool, render: (u32, u32)) {
    use crate::resolution::Patched;
    let spec = std::env::var("TARPON_TARGET_PAGES_MB").ok();
    let asked = asked_pages(spec.as_deref()).unwrap_or_else(|why| {
        eprintln!(
            "Tarpon: TARPON_TARGET_PAGES_MB={}: {why}",
            spec.as_deref().unwrap_or_default()
        );
        Asked::Auto
    });
    let (console, renders) = if series_s {
        (CONSOLE_PAGES.1, SERIES_S.renders)
    } else {
        (CONSOLE_PAGES.0, SERIES_X.renders)
    };
    let Some(mut pages) = wanted_pages(console, renders, asked, render) else {
        return;
    };
    // More than the title's array holds: an array of ours, named in the
    // array's place; without one, as many as the title's holds.
    let mut moved = Vec::new();
    let mut array = None;
    if pages > PAGE_ARRAY_ROOM {
        array = array_near(base, pages).filter(|&at| {
            moved = PAGE_ARRAY_SITES
                .iter()
                .filter_map(|s| array_code(s, base, at))
                .collect();
            moved.len() == PAGE_ARRAY_SITES.len()
        });
        if array.is_none() {
            moved.clear();
            pages = PAGE_ARRAY_ROOM;
        }
    }
    let count = pages_code(series_s, pages);
    let mut parts: Vec<(&Site, &[u8])> = vec![(&PAGES, count.as_slice())];
    parts.extend(
        PAGE_ARRAY_SITES
            .iter()
            .zip(&moved)
            .map(|(s, c)| (s, c.as_slice())),
    );
    // SAFETY: the caller's promise.
    let done = unsafe { crate::resolution::write_together(base, size, &parts) };
    let (mb, console_mb) = (
        u64::from(pages) * PAGE / MIB,
        u64::from(console) * PAGE / MIB,
    );
    let place = match array {
        Some(at) => format!("their numbers in an array of ours at {at:#x}"),
        None if pages == PAGE_ARRAY_ROOM => "as many as the title's array holds".to_owned(),
        None => "in the title's array".to_owned(),
    };
    match done {
        Patched::Done => {
            tracing::info!(pages, mb, console_mb, array = ?array, "target pool: the title's render targets share more pages")
        }
        _ => {
            tracing::warn!(pages, done = ?done, "target pool: shared pages not changed (another build?)")
        }
    }
    println!(
        "target pages   {mb} MiB for the console's {console_mb} ({pages} pages of 64 KiB, {place}; TARPON_TARGET_PAGES_MB=<MiB> sets it, 0 leaves it) at title+{:#x}: {done:?}",
        PAGES.at
    );
}

/// The layout's stop: the targets alive at once need more bytes (`rax`)
/// than the shared pages have (`rcx`), `cmp rax, rcx ; jbe +1 ; int3`.
pub const OUT_OF_PAGES: usize = 0x2473e88;
pub const OUT_OF_PAGES_BYTES: [u8; 6] = [0x48, 0x39, 0xc8, 0x76, 0x01, 0xcc];

/// What to say about a breakpoint at [`OUT_OF_PAGES`].
pub fn out_of_pages_note(needed: u64, there: u64) -> String {
    format!(
        "  the title's render targets need {} MiB of shared pages at once, {} MiB are there: render fewer pixels (TARPON_RENDER_SCALE, TARPON_OUTPUT, TARPON_UPSCALER) or give them more (TARPON_TARGET_PAGES_MB=<MiB>)",
        needed.div_ceil(MIB),
        there / MIB
    )
}

/// The title's allocators' out-of-memory stop: +0x2219620 takes a lock,
/// calls the allocator's method at +0x30 and traps at [`OUT_OF_MEMORY`],
/// with the allocator in `rbx`, the bytes asked in `rdi` and their
/// alignment in `rsi`.
pub const OUT_OF_MEMORY: usize = 0x2219650;

/// The bytes that end at [`OUT_OF_MEMORY`]'s `int3`: `call [rax+30h] ; int3`.
pub const OUT_OF_MEMORY_BYTES: [u8; 4] = [0xff, 0x50, 0x30, 0xcc];

/// The virtual table of the pools' allocator class ([`SERIES_X`]'s is one):
/// bytes in use at +0x58 of the allocator, the pool's size at +0x60.
pub const POOL_ALLOCATOR_TABLE: usize = 0x61883a0;

/// The render targets' pool's allocator.
pub const TARGET_ALLOCATOR: usize = 0x71c2808;

/// What to say about a breakpoint at [`OUT_OF_MEMORY`]: the allocator (its
/// image offset), what was asked of it, and for a pool what it holds
/// (bytes in use, size).
pub fn out_of_memory_note(
    allocator: usize,
    asked: u64,
    alignment: u64,
    pool: Option<(u64, u64)>,
) -> String {
    let mut note = format!(
        "  the title's allocator at +{allocator:#x} is out of memory: {asked} bytes asked (aligned {alignment:#x})"
    );
    if let Some((used, size)) = pool {
        note.push_str(&format!(
            ", {} of its {} MiB in use",
            used / MIB,
            size / MIB
        ));
    }
    if allocator == TARGET_ALLOCATOR {
        note.push_str(
            "; this is the render targets' pool: render fewer pixels (TARPON_RENDER_SCALE, TARPON_OUTPUT, TARPON_UPSCALER) or give it more (TARPON_TARGET_POOL_MB=<MiB>; above 4095 the allocator is moved to 16-byte units)",
        );
    }
    note
}

/// [`out_of_memory_note`] for a breakpoint at `at` in the title image at
/// `base..end`, with the trapping thread's `rbx`, `rdi` and `rsi`; `None`
/// if it is not that stop.
///
/// # Safety
/// `base..end` is a mapped title image.
pub unsafe fn describe_stop(
    at: usize,
    base: usize,
    end: usize,
    rbx: u64,
    rdi: u64,
    rsi: u64,
) -> Option<String> {
    if at + 1 > end || at < base + 8 {
        return None;
    }
    if at != base + OUT_OF_MEMORY {
        return None;
    }
    // SAFETY: the image's code, mapped (the caller's promise).
    let code = unsafe { std::slice::from_raw_parts((at - 3) as *const u8, 4) };
    if code != OUT_OF_MEMORY_BYTES {
        return None;
    }
    let allocator = rbx as usize;
    // The title's allocators are objects in its image; one elsewhere is
    // named by its address and not read.
    let inside = allocator >= base && allocator.is_multiple_of(8) && allocator + 0x68 <= end;
    let pool = inside
        // SAFETY: inside the mapped image (checked), aligned.
        .then(|| unsafe {
            let fields = allocator as *const u64;
            (fields.read() as usize == base + POOL_ALLOCATOR_TABLE).then(|| {
                // (in 16-byte units once the allocator was moved to them)
                let scale = if units_active() { 16 } else { 1 };
                (
                    fields.add(0x58 / 8).read() * scale,
                    fields.add(0x60 / 8).read() * scale,
                )
            })
        })
        .flatten();
    let named = if inside { allocator - base } else { allocator };
    Some(out_of_memory_note(named, rdi, rsi, pool))
}

/// [`out_of_pages_note`] for a breakpoint at `at` in the title image at
/// `base..end`, with the trapping thread's `rax` and `rcx`; `None` if it is
/// not that stop.
///
/// # Safety
/// `base..end` is a mapped title image.
pub unsafe fn describe_pages_stop(
    at: usize,
    base: usize,
    end: usize,
    rax: u64,
    rcx: u64,
) -> Option<String> {
    if at != base + OUT_OF_PAGES || at + 1 > end {
        return None;
    }
    // SAFETY: the image's code, mapped (the caller's promise).
    let code = unsafe { std::slice::from_raw_parts((at - 5) as *const u8, 6) };
    (code == OUT_OF_PAGES_BYTES).then(|| out_of_pages_note(rax, rcx))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the supersampling switch can ask for: 1.2 and 1.25 fit the
    /// title's 4 GiB pool by the 4K measurement, 1.5 and 2.0 do not (their
    /// shared pages: 1.5 fits, 2.0 does not).
    #[test]
    fn supersampling_is_judged_by_the_measured_4k_use() {
        let fit = |w, h| supersample_fit((w, h));
        let (pool, ok, _, pages_ok) = fit(3840, 2160);
        assert_eq!((pool / MIB, ok, pages_ok), (2537, true, true));
        let (pool, ok, _, pages_ok) = fit(4608, 2592);
        assert!(ok && pages_ok, "1.2: {} MiB", pool / MIB);
        let (pool, ok, _, _) = fit(4800, 2700);
        assert!(ok, "1.25: {} MiB", pool / MIB);
        let (_, ok, pages, pages_ok) = fit(5760, 3240);
        assert!(!ok, "1.5 does not fit the pool");
        assert!(pages_ok, "1.5 fits the pages: {} MiB", pages / MIB);
        let (_, ok, _, pages_ok) = fit(7680, 4320);
        assert!(!ok && !pages_ok);
    }

    /// Above the console's render the pool and the pages are at their
    /// ceilings from 1.2 on, and the pages stay below them to 1.5.
    #[test]
    fn the_pools_follow_the_supersampled_render() {
        let render = (4608, 2592);
        assert_eq!(grown(&SERIES_X, render), Some(LARGEST));
        let pages = grown_pages(CONSOLE_PAGES.0, SERIES_X.renders, render).unwrap();
        assert!(pages > PAGE_ARRAY_ROOM && pages < MOST_PAGES, "{pages}");
        let pages = grown_pages(CONSOLE_PAGES.0, SERIES_X.renders, (5760, 3240)).unwrap();
        assert!(pages < MOST_PAGES, "{pages}");
        let pages = grown_pages(CONSOLE_PAGES.0, SERIES_X.renders, (7680, 4320)).unwrap();
        assert_eq!(pages, MOST_PAGES);
    }

    /// The counts compared are the consoles', and the one told is the one
    /// replaced.
    #[test]
    fn the_page_count_of_the_console_told_is_replaced() {
        let b = PAGES.bytes;
        assert_eq!(
            u32::from_le_bytes(b[6..10].try_into().unwrap()),
            CONSOLE_PAGES.0
        );
        assert_eq!(
            u32::from_le_bytes(b[1..5].try_into().unwrap()),
            CONSOLE_PAGES.1
        );
        assert_eq!(u64::from(CONSOLE_PAGES.0) * PAGE / MIB, 710);
        assert_eq!(u64::from(CONSOLE_PAGES.1) * PAGE / MIB, 297);
        let x = pages_code(false, 0x63d8);
        assert_eq!(x.len(), b.len());
        assert_eq!(x[6..10], 0x63d8u32.to_le_bytes());
        assert_eq!((&x[..6], &x[10..]), (&b[..6], &b[10..]));
        let s = pages_code(true, 0x4000);
        assert_eq!(s[1..5], 0x4000u32.to_le_bytes());
        assert_eq!(&s[5..], &b[5..]);
        // The bytes of the most pages still fit the title's 32 bits.
        assert!(u64::from(MOST_PAGES) * PAGE <= u64::from(u32::MAX));
    }

    /// 3840x2160 on Series X needed 1,294 MiB (0x50d40000) where 710
    /// are; the growth gives 1,597, more than the title's array holds.
    #[test]
    fn the_pages_grow_with_the_pixels_rendered() {
        let (console, renders) = (CONSOLE_PAGES.0, SERIES_X.renders);
        assert_eq!(grown_pages(console, renders, (2560, 1440)), None);
        assert_eq!(grown_pages(console, renders, (1280, 720)), None);
        let native = grown_pages(console, renders, (3840, 2160)).unwrap();
        assert_eq!(native, 25560);
        assert!(u64::from(native) * PAGE >= 0x50d4_0000);
        assert!(native > PAGE_ARRAY_ROOM);
        // 3456x1944 (0.9) is past the title's array too; 3072x1728 (0.8) is not.
        assert!(grown_pages(console, renders, (3456, 1944)).unwrap() > PAGE_ARRAY_ROOM);
        assert!(grown_pages(console, renders, (3072, 1728)).unwrap() < PAGE_ARRAY_ROOM);
        assert_eq!(
            grown_pages(CONSOLE_PAGES.1, SERIES_S.renders, (3840, 2160)),
            Some(42768)
        );
        assert_eq!(
            grown_pages(console, renders, (7680, 4320)),
            Some(MOST_PAGES)
        );
        assert_eq!(
            wanted_pages(console, renders, Asked::Console, (3840, 2160)),
            None
        );
        assert_eq!(
            wanted_pages(console, renders, Asked::Size(1024 * MIB), (1280, 720)),
            Some(0x4000)
        );
        assert_eq!(
            wanted_pages(console, renders, Asked::Size(710 * MIB), (3840, 2160)),
            None
        );
        assert!(asked_pages(Some("5000")).is_err());
    }

    /// Each place that names the title's array does, and names ours after.
    #[test]
    fn the_places_name_the_array() {
        let base = 0x6fff_ed12_0000usize;
        for site in &PAGE_ARRAY_SITES {
            let b = site.bytes;
            assert_eq!(b.len(), 7);
            let rel = i32::from_le_bytes(b[3..].try_into().unwrap());
            assert_eq!(
                (site.at + 7) as i64 + i64::from(rel),
                PAGE_ARRAY as i64,
                "{}",
                site.what
            );
            let ours = base - (64 << 20);
            let c = array_code(site, base, ours).unwrap();
            assert_eq!(c[..3], b[..3]);
            let rel = i32::from_le_bytes(c[3..].try_into().unwrap());
            assert_eq!((base + site.at + 7) as i64 + i64::from(rel), ours as i64);
            assert_eq!(
                array_code(site, base, base - (3 << 30)),
                None,
                "out of reach"
            );
        }
        // The title's array ends where its next variable begins.
        assert_eq!(PAGE_ARRAY + PAGE_ARRAY_ROOM as usize * 8, 0x760aee0);
    }

    #[test]
    fn the_layouts_stop_is_named_with_what_it_needs() {
        let note = out_of_pages_note(0x50d4_0000, 0x2c60_0000);
        assert!(
            note.contains("need 1294 MiB of shared pages at once, 710 MiB are there"),
            "{note}"
        );
        let mut image = vec![0u8; OUT_OF_PAGES + 16];
        let base = image.as_mut_ptr() as usize;
        let at = base + OUT_OF_PAGES;
        image[OUT_OF_PAGES - 5..=OUT_OF_PAGES].copy_from_slice(&OUT_OF_PAGES_BYTES);
        // SAFETY: `image` is the memory named.
        unsafe {
            assert!(
                describe_pages_stop(at, base, base + image.len(), 0x50d4_0000, 0x2c60_0000)
                    .is_some()
            );
            assert_eq!(
                describe_pages_stop(at + 1, base, base + image.len(), 1, 1),
                None
            );
        }
    }

    #[test]
    fn the_switch_takes_mebibytes_below_four_gib() {
        assert_eq!(asked(None), Ok(Asked::Auto));
        assert_eq!(asked(Some("0")), Ok(Asked::Console));
        assert_eq!(asked(Some(" 3072 ")), Ok(Asked::Size(3072 * MIB)));
        assert_eq!(asked(Some("4095")), Ok(Asked::Size(LARGEST)));
        // Above 4095 the units are needed (`CALL_SITES`); up to 32 GiB are taken.
        assert_eq!(asked(Some("8192")), Ok(Asked::Size(8192 * MIB)));
        assert_eq!(asked(Some("32768")), Ok(Asked::Size(UNITS_LARGEST)));
        assert!(asked(Some("32769")).is_err());
        assert!(asked(Some("-1")).is_err());
        assert!(asked(Some("4g")).is_err());
    }

    /// The table's values are the consoles' and fit the allocator's 32 bits,
    /// as does the largest size given.
    #[test]
    fn the_sizes_compared_are_the_consoles() {
        for pool in [&SERIES_X, &SERIES_S] {
            assert_eq!(
                u64::from_le_bytes(pool.site.bytes.try_into().unwrap()),
                pool.size
            );
            assert!(pool.size < LARGEST);
        }
        assert_eq!(SERIES_X.size / MIB, 2199);
        assert_eq!(SERIES_S.size / MIB, 1277);
        assert!(LARGEST < u64::from(u32::MAX));
        // Series S's row is 0x50 bytes before Series X's, the pool the
        // fourth of each row's ten values.
        assert_eq!(SERIES_X.site.at - SERIES_S.site.at, 0x50);
    }

    /// What the console renders, or less, leaves the pool alone: 1280x720
    /// and 2560x1440 for a 3840x2160 output.
    #[test]
    fn the_pool_stays_for_what_the_console_renders() {
        assert_eq!(grown(&SERIES_X, (2560, 1440)), None);
        assert_eq!(grown(&SERIES_X, (1280, 720)), None);
        assert_eq!(grown(&SERIES_S, (1280, 720)), None);
        assert_eq!(wanted(&SERIES_X, Asked::Auto, (2560, 1440)), None);
    }

    /// More pixels grow it in proportion, to whole MiB, below 4 GiB:
    /// 3840x2160 on Series X would take 4,948 MiB and gets 4,095.
    #[test]
    fn the_pool_grows_with_the_pixels_rendered() {
        // 3072x1728 (scale 0.8): 1.44 times the pixels.
        assert_eq!(grown(&SERIES_X, (3072, 1728)), Some(3167 * MIB));
        assert_eq!(grown(&SERIES_X, (3840, 2160)), Some(LARGEST));
        // Series S at the Series X render size: 4 times, capped too.
        assert_eq!(grown(&SERIES_S, (1920, 1080)), Some(2874 * MIB));
        assert_eq!(grown(&SERIES_S, (2560, 1440)), Some(LARGEST));
        for size in [
            grown(&SERIES_X, (3072, 1728)),
            grown(&SERIES_X, (2562, 1440)),
        ] {
            let size = size.unwrap();
            assert!(size > SERIES_X.size && size.is_multiple_of(MIB));
        }
    }

    #[test]
    fn the_switch_overrides_the_growth() {
        let native = (3840, 2160);
        assert_eq!(wanted(&SERIES_X, Asked::Console, native), None);
        assert_eq!(
            wanted(&SERIES_X, Asked::Size(3000 * MIB), native),
            Some(3000 * MIB)
        );
        assert_eq!(
            wanted(&SERIES_X, Asked::Size(3000 * MIB), (1280, 720)),
            Some(3000 * MIB)
        );
        assert_eq!(wanted(&SERIES_X, Asked::Size(SERIES_X.size), native), None);
    }

    /// The stop a 3840x2160 render met, as the report names it.
    #[test]
    fn the_stop_is_named_with_what_was_asked() {
        let note = out_of_memory_note(
            TARGET_ALLOCATOR,
            0x1fe_0000,
            0x1_0000,
            Some((2190 * MIB, 2199 * MIB)),
        );
        assert!(
            note.contains("+0x71c2808 is out of memory: 33423360 bytes asked (aligned 0x10000)")
        );
        assert!(note.contains("2190 of its 2199 MiB in use"));
        assert!(note.contains("TARPON_TARGET_POOL_MB"));
        let other = out_of_memory_note(0x71c1560, 64, 16, None);
        assert!(!other.contains("in use") && !other.contains("TARPON_TARGET_POOL_MB"));
    }

    /// The stop is recognised by its place and bytes in an image, and the
    /// pool's use is read from the allocator only when it is of that class.
    #[test]
    fn the_stop_is_read_from_an_image() {
        let words = (TARGET_ALLOCATOR + 0x68).div_ceil(8);
        let mut image = vec![0u64; words];
        let base = image.as_mut_ptr() as usize;
        let end = base + words * 8;
        let at = base + OUT_OF_MEMORY;
        // SAFETY: inside `image`.
        unsafe {
            std::ptr::copy_nonoverlapping(OUT_OF_MEMORY_BYTES.as_ptr(), (at - 3) as *mut u8, 4);
        }
        let allocator = (base + TARGET_ALLOCATOR) as u64;
        // Not a pool allocator: named, nothing read from it.
        // SAFETY: `base..end` is `image`.
        let note = unsafe { describe_stop(at, base, end, allocator, 100, 16) }.unwrap();
        assert!(note.contains("+0x71c2808") && !note.contains("in use"));
        image[TARGET_ALLOCATOR / 8] = (base + POOL_ALLOCATOR_TABLE) as u64;
        image[(TARGET_ALLOCATOR + 0x58) / 8] = 2000 * MIB;
        image[(TARGET_ALLOCATOR + 0x60) / 8] = 2199 * MIB;
        // SAFETY: as above.
        let note = unsafe { describe_stop(at, base, end, allocator, 100, 16) }.unwrap();
        assert!(note.contains("2000 of its 2199 MiB in use"));
        // Another breakpoint, an allocator outside the image, other bytes.
        // SAFETY: as above.
        unsafe {
            assert_eq!(describe_stop(at + 1, base, end, allocator, 100, 16), None);
            let outside = describe_stop(at, base, end, 0x1000, 100, 16).unwrap();
            assert!(outside.contains("+0x1000 is out of memory") && !outside.contains("in use"));
            ((at - 3) as *mut u8).write(0x90);
            assert_eq!(describe_stop(at, base, end, allocator, 100, 16), None);
        }
    }
    /// Every redirected call site is a `call rel32` to the sub-allocator function the plan names, and the five
    /// bytes compared are exactly those the call encodes.
    #[test]
    fn the_call_sites_call_the_sub_allocator() {
        for c in &CALL_SITES {
            assert_eq!(c.site.bytes.len(), 5, "{}", c.site.what);
            assert_eq!(
                call_target(c.site.at, c.site.bytes),
                Some(c.target),
                "{}",
                c.site.what
            );
        }
        // The six sites are distinct, and the two allocation sites share one stub kind.
        let mut at: Vec<usize> = CALL_SITES.iter().map(|c| c.site.at).collect();
        at.sort_unstable();
        at.dedup();
        assert_eq!(at.len(), 6);
        assert_eq!(CALL_SITES[0].stub, Stub::Alloc);
        assert_eq!(CALL_SITES[1].stub, Stub::Alloc);
        assert_eq!(CALL_SITES[2].stub, Stub::ShiftRdx);
        assert_eq!(CALL_SITES[3].stub, Stub::ShiftRdx);
        assert_eq!((VTABLE_SLOTS[0].0, VTABLE_SLOTS[1].0), (12, 14));
    }

    /// A call to a stub, and back from it, is the rel32 the site needs; out of 2 GiB is refused.
    #[test]
    fn a_call_reaches_its_stub_within_two_gib() {
        let call = rel_call(0x1000_0000, 0x0fff_0000).unwrap();
        assert_eq!(call_target(0x1000_0000, &call), Some(0x0fff_0000));
        assert!(rel_call(0x7fff_0000_0000, 0x1000).is_none());
    }

    /// The stubs: sizes and alignments to units (the size rounded up, an alignment under a unit being one),
    /// offsets back to bytes (none stays none), counters shifted back; the original address is in the code.
    #[test]
    fn the_stubs_convert_to_units_and_back() {
        let orig = 0x1122_3344_5566_7788u64;
        let find = |c: &[u8], what: &[u8]| c.windows(what.len()).position(|w| w == what);
        let alloc = stub_code(Stub::Alloc, orig);
        // add rdx,15 ; shr rdx,4 ; shr r8,4 ; mov eax,1 ; cmovz r8,rax
        assert_eq!(
            &alloc[..21],
            &[
                0x48, 0x83, 0xc2, 0x0f, 0x48, 0xc1, 0xea, 0x04, 0x49, 0xc1, 0xe8, 0x04, 0xb8, 0x01,
                0, 0, 0, 0x4c, 0x0f, 0x44, 0xc0
            ]
        );
        let at = find(&alloc, &[0x48, 0xb8]).unwrap();
        assert_eq!(alloc[at + 2..at + 10], orig.to_le_bytes());
        assert_eq!(&alloc[at + 10..at + 12], &[0xff, 0xd0], "call rax");
        // after the call: none (0xffffffff) is compared, else shl rax,4; the frame is put back; ret
        assert_eq!(
            &alloc[at + 12..],
            &[
                0xb9, 0xff, 0xff, 0xff, 0xff, 0x48, 0x39, 0xc8, 0x74, 0x04, 0x48, 0xc1, 0xe0, 0x04,
                0x48, 0x83, 0xc4, 0x28, 0xc3
            ]
        );
        // the frame opened before the call keeps the stack aligned and gives the callee its shadow space
        assert_eq!(&alloc[21..25], &[0x48, 0x83, 0xec, 0x28]);
        let free = stub_code(Stub::ShiftRdx, orig);
        assert_eq!(&free[..4], &[0x48, 0xc1, 0xea, 0x04]);
        assert_eq!(&free[free.len() - 2..], &[0xff, 0xe0], "a jump, the caller's return stays");
        let size = stub_code(Stub::Size, orig);
        assert_eq!(&size[..4], &[0x49, 0xc1, 0xe8, 0x04]);
        assert!(find(&size, &[0x89, 0xc0, 0x48, 0xc1, 0xe0, 0x04]).is_some());
        let largest = stub_code(Stub::Largest, orig);
        assert!(find(&largest, &[0x48, 0xc1, 0xe0, 0x04, 0x48, 0x83, 0xc4, 0x28, 0xc3]).is_some());
        let used = counter_stub(false);
        assert_eq!(used, [0x48, 0x8b, 0x41, 0x58, 0x48, 0xc1, 0xe0, 0x04, 0xc3]);
        let free = counter_stub(true);
        assert_eq!(
            free,
            [0x48, 0x8b, 0x41, 0x60, 0x48, 0x2b, 0x41, 0x58, 0x48, 0xc1, 0xe0, 0x04, 0xc3]
        );
    }

    /// The out-of-memory note reads the counters as units when the allocator was moved to them.
    #[test]
    fn units_scale_the_pool_counters_in_the_note() {
        assert_eq!(UNITS_LARGEST / 16, 2u64 << 30, "32 GiB in 16-byte units is 2^31, inside 32 bits");
        assert!(UNITS_LARGEST / 16 < u64::from(u32::MAX));
    }
}

