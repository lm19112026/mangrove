//! The title's own code that writes descriptor records into its
//! shader-visible view heap marks the slots it wrote
//! (`MANGROVE_DESCRIPTOR_STORES=1`, off by default; a port of "renderer port
//! 2" after lobomfz's xmem fork 37bb30f96,
//! `crates/mangrove-loader/src/descriptor_sites.rs`).
//!
//! Grand Theft Auto VI 1.0.2.1 fills each draw's and each dispatch's
//! descriptor tables in its placed view heap from two functions (graphics
//! and compute), three loops each, one 32-byte record at a time: `and r,
//! 7FE0h` (the slot's offset in the table), `vmovups ymm0, [record]`,
//! `vmovups [table + r], ymm0`. Its frame allocator also copies whole
//! tables: 128 bytes with four `vmovups`, other sizes with the title's own
//! `memcpy` (two calls). Every one of those writes faulted on a guarded heap
//! page before (`mangrove_gpu::watch`: ~110-190 faults a frame on the title
//! threads, 4.8-8.7 ms in the handler).
//!
//! Each such store becomes a jump to code of ours that does the store, then
//! marks every slot of the 32 or 128 bytes written in the map
//! `mangrove_gpu::port_descriptors` keeps (its `Marks`: the heap's first
//! byte, its length, the map of slots, the map of chunks of 128 slots),
//! when they lie in that heap, and jumps back; the two `memcpy` calls call
//! a function of `mangrove_gpu`'s instead, which copies with the title's own
//! `memcpy` and marks. The flags are clobbered: at every store site the next
//! instructions are a `movzx` and a `cmp`, and after the 128-byte copy an
//! `xor` follows (checked as part of the site's bytes). Every register is
//! put back.
//!
//! Each site's bytes are compared before anything is written; a site whose
//! bytes differ is left alone and reported, with the bytes found there
//! (another build of the title).
//!
//! The 256-bit stores among them are split into 128-bit halves first by
//! `crate::wide` (Rosetta cannot resume one that faults in its second
//! page): a store there is a jump to its trampoline. Such a store is
//! recognised exactly (`wide::split_tail`: the trampoline is the one made
//! from the expected bytes) and chained onto: the trampoline's jump back
//! goes to our code, which marks without storing again, then jumps back.
//!
//! Only offsets and short byte patterns of the build are stored here
//! (docs/asset-policy.md).

// The code is made and placed only on Windows (and its tests anywhere).
#![cfg_attr(not(windows), allow(dead_code))]

/// A store of the title's to hook: the window's offset in the image, the
/// store's offset in the window and its length, and the window's bytes.
#[derive(Clone, Copy)]
pub struct Site {
    pub window: u32,
    pub store: usize,
    pub len: usize,
    pub bytes: &'static [u8],
}

/// The six record stores of the table fillers (image offsets).
pub const SITES: [Site; 6] = [
    // Graphics tables, loop 1: [rcx+rsi]
    Site {
        window: 0x04d9_f04f,
        store: 10,
        len: 5,
        bytes: &[
            0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04,
            0x31, 0x0f, 0xb6, 0x47, 0x0b, 0x39, 0xc5,
        ],
    },
    // Loop 2: [rcx+rsi]
    Site {
        window: 0x04d9_f10d,
        store: 10,
        len: 5,
        bytes: &[
            0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04,
            0x31, 0x0f, 0xb6, 0x47, 0x0f, 0x41, 0x39, 0xc5,
        ],
    },
    // Loop 3: [r9+rsi]
    Site {
        window: 0x04d9_f19c,
        store: 12,
        len: 6,
        bytes: &[
            0x41, 0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc4, 0xc1, 0x7c, 0x10, 0x02, 0xc4, 0xc1,
            0x7c, 0x11, 0x04, 0x31, 0x44, 0x0f, 0xb6, 0x4f, 0x0d, 0x44, 0x39, 0xc8,
        ],
    },
    // Compute tables, loop 1: [r9+r8]
    Site {
        window: 0x04ee_c95d,
        store: 11,
        len: 6,
        bytes: &[
            0x41, 0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c,
            0x11, 0x04, 0x01, 0x0f, 0xb6, 0x42, 0x0b, 0x39, 0xc5,
        ],
    },
    // Loop 2: [rdi+r8]
    Site {
        window: 0x04ee_ca08,
        store: 10,
        len: 6,
        bytes: &[
            0x81, 0xe7, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x06, 0xc4, 0xa1, 0x7c, 0x11,
            0x04, 0x07, 0x0f, 0xb6, 0x72, 0x0d, 0x39, 0xf0,
        ],
    },
    // Loop 3: [r10+r8]
    Site {
        window: 0x04ee_ca82,
        store: 11,
        len: 6,
        bytes: &[
            0x41, 0x81, 0xe2, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c,
            0x11, 0x04, 0x02, 0x0f, 0xb6, 0x42, 0x0f, 0x41, 0x39, 0xc6,
        ],
    },
];

/// The title's own `memcpy` (image offset).
pub const TITLE_MEMCPY: u32 = 0x05f4_0560;

/// A `call memcpy` of the frame allocator's table copiers: the window's
/// offset, the `call rel32`'s offset in it, the window's bytes (the call's
/// own five included: its target must be [`TITLE_MEMCPY`]).
#[derive(Clone, Copy)]
pub struct CallSite {
    pub window: u32,
    pub call: usize,
    pub bytes: &'static [u8],
}

pub const COPY_CALLS: [CallSite; 2] = [
    // Tables of other sizes than 128 bytes: mov rcx, rbx ; mov rdx, r12 ;
    // mov r8, r14 ; call memcpy
    CallSite {
        window: 0x04d9_f37d,
        call: 9,
        bytes: &[
            0x48, 0x89, 0xd9, 0x4c, 0x89, 0xe2, 0x4d, 0x89, 0xf0, 0xe8, 0xd5, 0x11, 0x1a, 0x01,
        ],
    },
    // The second copier: mov rcx, rax ; mov rdx, r15 ; mov r8, rbx ;
    // mov r14, rax ; call memcpy
    CallSite {
        window: 0x04d9_f540,
        call: 12,
        bytes: &[
            0x48, 0x89, 0xc1, 0x4c, 0x89, 0xfa, 0x49, 0x89, 0xd8, 0x49, 0x89, 0xc6, 0xe8, 0x0f,
            0x10, 0x1a, 0x01,
        ],
    },
];

/// The 128-byte table copy: four stores of `ymm3..ymm0` to `[rbx+60h..rbx]`,
/// then `mov rcx, r15 ; mov rdx, rsi ; mov r8, rbx ; xor r9d, r9d`. Its last
/// two stores (9 bytes) become the jump; the `mov rcx, r15` after them is
/// left alone, since the `memcpy` path for other sizes jumps back to it.
pub const COPY_128: Site = Site {
    window: 0x04d9_f25f,
    store: 10,
    len: 9,
    bytes: &[
        0xc5, 0xfc, 0x11, 0x5b, 0x60, 0xc5, 0xfc, 0x11, 0x53, 0x40, 0xc5, 0xfc, 0x11, 0x4b, 0x20,
        0xc5, 0xfc, 0x11, 0x03, 0x4c, 0x89, 0xf9, 0x48, 0x89, 0xf2, 0x49, 0x89, 0xd8, 0x45, 0x31,
        0xc9,
    ],
};

/// Bytes of the marks the code reads (`mangrove_gpu::port_descriptors`'s
/// `Marks`): heap start, heap length in bytes (0: none), the map of slots,
/// the map of chunks, whether the hooked writers count their runs (not 0:
/// `=count`), then [`RUNS`] counters of runs, one a hooked writer.
pub const MARKS_LEN: usize = 40 + 8 * RUNS;

/// Counters of runs in the marks: the six record stores, then the 128-byte
/// copy (and one spare).
pub const RUNS: usize = 8;

/// Bytes of a slot (a view heap's descriptor increment).
pub const SLOT: usize = 32;

/// Slots a byte of the map of chunks stands for.
pub const CHUNK: usize = 128;

/// `lea rax, [base+index]` for a `vmovups [base+index], ymm0` (VEX, ModRM
/// 04h with a SIB byte, no displacement, not the stack pointer): `None` for
/// any other form.
fn lea_of(store: &[u8]) -> Option<[u8; 4]> {
    let (x, b, op_at) = match *store.first()? {
        0xc5 => (false, false, 2),
        0xc4 => {
            let p = *store.get(1)?;
            if p & 0x1f != 1 {
                return None;
            }
            (p & 0x40 == 0, p & 0x20 == 0, 3)
        }
        _ => return None,
    };
    let (op, modrm, sib) = (
        *store.get(op_at)?,
        *store.get(op_at + 1)?,
        *store.get(op_at + 2)?,
    );
    if op != 0x11 || modrm != 0x04 || store.len() != op_at + 3 {
        return None;
    }
    // No base (base 101 with mode 0), the stack pointer as base, or no index.
    if sib & 7 == 5 || (sib & 7 == 4 && !b) || (sib >> 3 & 7 == 4 && !x) {
        return None;
    }
    Some([0x48 | u8::from(x) << 1 | u8::from(b), 0x8d, 0x04, sib])
}

/// Code that marks every slot of the heap the bytes `[rax, rax + n)` touch
/// (`n` 1..=128), for a pushed `rax`, and counts a run in counter `k` of the
/// marks when they ask for counting (`k` [`RUNS`]: no count): it keeps every
/// other register and pops `rax`. The flags are not kept.
fn marks_code(marks: usize, n: u8, k: usize) -> Option<Vec<u8>> {
    if n == 0 || n > 128 || k > RUNS {
        return None;
    }
    let mut c = vec![0x51, 0x52, 0x41, 0x50, 0x41, 0x51]; // push rcx ; push rdx ; push r8 ; push r9
    c.extend([0x48, 0xba]); // mov rdx, marks
    c.extend((marks as u64).to_le_bytes());
    if k < RUNS {
        c.extend([0x48, 0x83, 0x7a, 0x20, 0x00]); // cmp qword [rdx+32], 0: counting?
        c.extend([0x74, 0x0e]); // je past the count
        c.extend([0x48, 0xb9]); // mov rcx, the counter
        c.extend(((marks + 40 + 8 * k) as u64).to_le_bytes());
        c.extend([0xf0, 0x48, 0xff, 0x01]); // lock inc qword [rcx]
    }
    c.extend([0x48, 0x2b, 0x02]); // sub rax, [rdx]: the offset in the heap
    c.extend([0x48, 0x3b, 0x42, 0x08]); // cmp rax, [rdx+8]
    c.extend([0x73, 0x00]); // jae .past: not in the heap (or none)
    let past_from = c.len();
    c.extend([0x4c, 0x8b, 0x42, 0x08]); // mov r8, [rdx+8]
    c.extend([0x49, 0xff, 0xc8]); // dec r8: the heap's last byte
    c.extend([0x48, 0x8d, 0x48, n - 1]); // lea rcx, [rax+n-1]
    c.extend([0x4c, 0x39, 0xc1]); // cmp rcx, r8
    c.extend([0x49, 0x0f, 0x47, 0xc8]); // cmova rcx, r8
    c.extend([0x48, 0xc1, 0xe8, 0x05]); // shr rax, 5: the first slot
    c.extend([0x48, 0xc1, 0xe9, 0x05]); // shr rcx, 5: the last slot
    c.extend([0x4c, 0x8b, 0x42, 0x10]); // mov r8, [rdx+16]: the map of slots
    c.extend([0x49, 0x89, 0xc1]); // mov r9, rax
    let lp = c.len();
    c.extend([0x43, 0xc6, 0x04, 0x08, 0x01]); // .loop: mov byte [r8+r9], 1
    c.extend([0x49, 0xff, 0xc1]); // inc r9
    c.extend([0x49, 0x39, 0xc9]); // cmp r9, rcx
    c.extend([0x76, 0x00]); // jbe .loop
    let back = c.len();
    c[back - 1] = u8::try_from(256 - (back - lp)).ok()?;
    c.extend([0x4c, 0x8b, 0x42, 0x18]); // mov r8, [rdx+24]: the map of chunks
    c.extend([0x48, 0xc1, 0xe8, 0x07]); // shr rax, 7
    c.extend([0x48, 0xc1, 0xe9, 0x07]); // shr rcx, 7
    c.extend([0x41, 0xc6, 0x04, 0x00, 0x01]); // mov byte [r8+rax], 1
    c.extend([0x41, 0xc6, 0x04, 0x08, 0x01]); // mov byte [r8+rcx], 1
    c[past_from - 1] = u8::try_from(c.len() - past_from).ok()?;
    // .past:
    c.extend([0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58]); // pop r9 ; pop r8 ; pop rdx ; pop rcx ; pop rax
    Some(c)
}

/// The code placed at `to` for the store `store` at `at`: the store, its
/// slots marked, back to `at + store.len()`.
fn stub(store: &[u8], at: usize, to: usize, marks: usize, k: usize) -> Option<Vec<u8>> {
    let lea = lea_of(store)?;
    let mut out = store.to_vec();
    out.push(0x50); // push rax
    out.extend(lea); // lea rax, [base+index]
    out.extend(marks_code(marks, SLOT as u8, k)?);
    out.extend(crate::masked::jump(
        (to + out.len()) as u64,
        5,
        (at + store.len()) as u64,
    )?);
    Some(out)
}

/// The code placed at `to` for [`COPY_128`]'s last two stores at `at`: the
/// stores, the slots of `[rbx, rbx + 128)` marked, back to `at + len`.
fn copy_128_stub(at: usize, to: usize, marks: usize, len: usize) -> Option<Vec<u8>> {
    let mut out = vec![0xc5, 0xfc, 0x11, 0x4b, 0x20]; // vmovups [rbx+20h], ymm1
    out.extend([0xc5, 0xfc, 0x11, 0x03]); // vmovups [rbx], ymm0
    out.extend([0x50, 0x48, 0x89, 0xd8]); // push rax ; mov rax, rbx
    out.extend(marks_code(marks, 128, COPY_RUNS)?);
    out.extend(crate::masked::jump(
        (to + out.len()) as u64,
        5,
        (at + len) as u64,
    )?);
    Some(out)
}

/// The code placed at `to` for the store `store` at `at` that
/// `crate::wide`'s trampoline has done already: its slots marked, back to
/// `at + store.len()`.
fn marks_stub(store: &[u8], at: usize, to: usize, marks: usize, k: usize) -> Option<Vec<u8>> {
    let lea = lea_of(store)?;
    let mut out = vec![0x50]; // push rax
    out.extend(lea); // lea rax, [base+index]
    out.extend(marks_code(marks, SLOT as u8, k)?);
    out.extend(crate::masked::jump(
        (to + out.len()) as u64,
        5,
        (at + store.len()) as u64,
    )?);
    Some(out)
}

/// [`copy_128_stub`] after `crate::wide`'s trampoline did the two stores:
/// the slots of `[rbx, rbx + 128)` marked, back to `at + len`.
fn copy_128_marks_stub(at: usize, to: usize, marks: usize, len: usize) -> Option<Vec<u8>> {
    let mut out = vec![0x50, 0x48, 0x89, 0xd8]; // push rax ; mov rax, rbx
    out.extend(marks_code(marks, 128, COPY_RUNS)?);
    out.extend(crate::masked::jump(
        (to + out.len()) as u64,
        5,
        (at + len) as u64,
    )?);
    Some(out)
}

/// The 128-byte copy's counter of runs in the marks.
const COPY_RUNS: usize = 6;

/// `mov rax, hook ; jmp rax`: what a hooked `call memcpy` calls.
fn call_stub(hook: usize) -> Vec<u8> {
    let mut out = vec![0x48, 0xb8];
    out.extend((hook as u64).to_le_bytes());
    out.extend([0xff, 0xe0]);
    out
}

/// A writer of the title's own data that also writes into the frame
/// allocator's memory, which is the view heap (a guard on the heap's slots
/// caught these on slots whose records changed with no mark: per-draw
/// entries and matrix rows over freed tables). The window's bytes, the run at `at`
/// (`len` bytes: whole instructions, none relative to RIP, no branch) that
/// becomes a jump; in the code: the run's first `mark_after` bytes, then the
/// `n` bytes from the address `lea` puts in rax marked (and the `n2` from
/// `lea2`'s, if any), the flags kept if `flags`, then the rest of the run,
/// then back.
#[derive(Clone, Copy)]
pub struct DataSite {
    pub window: u32,
    pub bytes: &'static [u8],
    pub at: usize,
    pub len: usize,
    pub mark_after: usize,
    pub lea: &'static [u8],
    pub n: u8,
    pub lea2: &'static [u8],
    pub n2: u8,
    pub flags: bool,
}

pub const DATA_SITES: [DataSite; 6] = [
    // A 24-byte entry, five dword stores [rcx+8*r8 .. +20); the last one
    // (`mov [rcx+8*r8+16], r10d`) becomes the jump. A `dec` follows.
    DataSite {
        window: 0x0325_bd6c,
        bytes: &[
            0x42, 0x89, 0x1c, 0xc1, 0x46, 0x89, 0x54, 0xc1, 0x04, 0x42, 0xc7, 0x44, 0xc1, 0x08,
            0x00, 0x00, 0x00, 0x00, 0x41, 0x89, 0xf2, 0x44, 0x89, 0xdb, 0x44, 0x8b, 0x88, 0xa8,
            0x08, 0x00, 0x00, 0x41, 0xc1, 0xe2, 0x14, 0x81, 0xe3, 0xff, 0xff, 0x0f, 0x00, 0x41,
            0x81, 0xe2, 0x00, 0x00, 0xf0, 0x3f, 0x41, 0x09, 0xda, 0x46, 0x89, 0x4c, 0xc1, 0x0c,
            0x46, 0x89, 0x54, 0xc1, 0x10,
        ],
        at: 56,
        len: 5,
        mark_after: 5,
        lea: &[0x4a, 0x8d, 0x04, 0xc1], // lea rax, [rcx+8*r8]
        n: 20,
        lea2: &[],
        n2: 0,
        flags: true,
    },
    // A 24-byte entry, six dword stores [r9 .. +24); the last two become the
    // jump, `add r9, 24` (which sets the flags) after them.
    DataSite {
        window: 0x0325_bef7,
        bytes: &[
            0x41, 0x89, 0x09, 0x45, 0x89, 0x61, 0x04, 0x45, 0x89, 0x79, 0x08, 0x45, 0x89, 0x51,
            0x0c, 0x45, 0x89, 0x41, 0x10, 0x41, 0x89, 0x41, 0x14, 0x49, 0x83, 0xc1, 0x18,
        ],
        at: 15,
        len: 8,
        mark_after: 8,
        lea: &[0x49, 0x8d, 0x01], // lea rax, [r9]
        n: 24,
        lea2: &[],
        n2: 0,
        flags: false,
    },
    // Three matrix rows, `vmovaps [rsi..+48)`; the last becomes the jump.
    DataSite {
        window: 0x0325_bbf9,
        bytes: &[
            0xc5, 0xf8, 0x29, 0x06, 0xc5, 0xf8, 0x29, 0x66, 0x10, 0xc5, 0xf8, 0x29, 0x4e, 0x20,
        ],
        at: 9,
        len: 5,
        mark_after: 5,
        lea: &[0x48, 0x8d, 0x06], // lea rax, [rsi]
        n: 48,
        lea2: &[],
        n2: 0,
        flags: true,
    },
    // A struct's fields [r15+340..+356) (vmovlps, vextractps, vmovss) and its
    // count at [r15+548]; the count's store becomes the jump (`test ecx,
    // ecx` after it sets the flags).
    DataSite {
        window: 0x0039_9eb0,
        bytes: &[
            0xc4, 0xc1, 0x78, 0x13, 0x97, 0x54, 0x01, 0x00, 0x00, 0xc4, 0xc3, 0x79, 0x17, 0x97,
            0x5c, 0x01, 0x00, 0x00, 0x02, 0xc4, 0xc1, 0x7a, 0x11, 0x87, 0x60, 0x01, 0x00, 0x00,
            0x8b, 0x88, 0xf0, 0x00, 0x00, 0x00, 0x41, 0x89, 0x8f, 0x24, 0x02, 0x00, 0x00,
        ],
        at: 34,
        len: 7,
        mark_after: 7,
        lea: &[0x49, 0x8d, 0x87, 0x54, 0x01, 0x00, 0x00], // lea rax, [r15+340]
        n: 16,
        lea2: &[0x49, 0x8d, 0x87, 0x24, 0x02, 0x00, 0x00], // lea rax, [r15+548]
        n2: 4,
        flags: false,
    },
    // That struct's 16-byte entries after it, one a loop's turn (a plane,
    // its distance negated): `vmovups [r15], xmm3` becomes the jump (`add
    // r15, 16` after it).
    DataSite {
        window: 0x0039_9f2a,
        bytes: &[
            0xc4, 0xe3, 0x59, 0x0c, 0xdb, 0x08, 0xc5, 0xe0, 0x57, 0xd8, 0xc4, 0xc1, 0x78, 0x11,
            0x1f, 0x49, 0x83, 0xc7, 0x10,
        ],
        at: 10,
        len: 5,
        mark_after: 5,
        lea: &[0x49, 0x8d, 0x07], // lea rax, [r15]
        n: 16,
        lea2: &[],
        n2: 0,
        flags: false,
    },
    // The same struct emptied: its count 0, then its fields zeros; the
    // fields' store becomes the jump.
    DataSite {
        window: 0x0039_9f47,
        bytes: &[
            0x41, 0xc7, 0x87, 0x24, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc4, 0xc1, 0x78,
            0x11, 0x87, 0x54, 0x01, 0x00, 0x00,
        ],
        at: 11,
        len: 9,
        mark_after: 9,
        lea: &[0x49, 0x8d, 0x87, 0x54, 0x01, 0x00, 0x00], // lea rax, [r15+340]
        n: 16,
        lea2: &[0x49, 0x8d, 0x87, 0x24, 0x02, 0x00, 0x00], // lea rax, [r15+548]
        n2: 4,
        flags: false,
    },
];

/// The data writers' counter of runs in the marks.
const DATA_RUNS: usize = 7;

/// The code placed at `to` for `site`'s run at `at`.
fn data_stub(site: &DataSite, at: usize, to: usize, marks: usize) -> Option<Vec<u8>> {
    let run = &site.bytes[site.at..site.at + site.len];
    let mut out = run[..site.mark_after].to_vec();
    if site.flags {
        out.push(0x9c); // pushfq
    }
    out.push(0x50); // push rax
    out.extend(site.lea);
    out.extend(marks_code(marks, site.n, DATA_RUNS)?);
    if site.n2 > 0 {
        out.push(0x50); // push rax
        out.extend(site.lea2);
        out.extend(marks_code(marks, site.n2, RUNS)?);
    }
    if site.flags {
        out.push(0x9d); // popfq
    }
    out.extend(&run[site.mark_after..]);
    out.extend(crate::masked::jump(
        (to + out.len()) as u64,
        5,
        (at + site.len) as u64,
    )?);
    Some(out)
}

/// Hooks the title's data writers `sites` (as [`apply`] its record writers):
/// what became of each, also in the log.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_data(
    base: usize,
    size: usize,
    marks: usize,
    sites: &[DataSite],
) -> Vec<Hooked> {
    let mut room = Room::near(base);
    let mut out = Vec::new();
    for site in sites {
        let done = (|| {
            if site.at + site.len > site.bytes.len() || site.len < 5 || site.mark_after > site.len {
                return Hooked::Failed("not a run of the expected form");
            }
            // SAFETY: by the caller.
            let window = match unsafe { window_now(base, size, site.window, site.bytes, &[]) } {
                Ok((at, _)) => at,
                Err(done) => return done,
            };
            let at = window + site.at;
            let Some(room) = room.as_mut() else {
                return Hooked::Failed("no room for code near the title's");
            };
            let Some(to) = room.next(256) else {
                return Hooked::Failed("no room for code near the title's");
            };
            let (Some(body), Some(jump)) = (
                data_stub(site, at, to, marks),
                crate::masked::jump(at as u64, site.len, to as u64),
            ) else {
                return Hooked::Failed("out of reach");
            };
            if room.put(&body) != Some(to) {
                return Hooked::Failed("no room for code near the title's");
            }
            // SAFETY: the title's code, which nothing runs yet.
            if !unsafe { write_code(at, &jump, site.len) } {
                return Hooked::Failed("Windows would not make it writable");
            }
            Hooked::Done
        })();
        say(
            site.window as usize + site.at,
            done,
            "a writer of the title's data into the heap's memory",
        );
        out.push(done);
    }
    if let Some(room) = &room {
        room.seal();
    }
    out
}

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hooked {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    /// Outside the image, out of reach, no room, or Windows refused.
    Failed(&'static str),
}

/// Bytes of the code memory near the image the stubs go to.
#[cfg(windows)]
const ROOM: usize = 0x1_0000;

/// Code memory of ours within reach of the image at `base`: the first free
/// 64 KiB below the image at a megabyte step (else above it, past 512 MiB of image). Writable
/// until [`Room::seal`].
#[cfg(windows)]
struct Room {
    at: usize,
    used: usize,
}

#[cfg(windows)]
impl Room {
    fn near(base: usize) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // Below the image first, then above it (an image low in memory has
        // no room below), each within rel32 reach of the image's code.
        let below = (1..2048usize).filter_map(|step| base.checked_sub(step << 20));
        let above = (512..2048usize).filter_map(|step| base.checked_add(step << 20));
        for want in below.chain(above) {
            // SAFETY: a plain reservation at a hint; failure returns null.
            let at = unsafe {
                VirtualAlloc(
                    want as *const _,
                    ROOM,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if !at.is_null() {
                return Some(Self {
                    at: at as usize,
                    used: 0,
                });
            }
        }
        None
    }

    /// Where `len` bytes would go next.
    fn next(&self, len: usize) -> Option<usize> {
        (self.used + len <= ROOM).then_some(self.at + self.used)
    }

    /// Puts `code` at [`Room::next`].
    fn put(&mut self, code: &[u8]) -> Option<usize> {
        let to = self.next(code.len())?;
        // SAFETY: our own writable memory, which nothing runs yet.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), to as *mut u8, code.len()) };
        self.used += code.len().next_multiple_of(16);
        Some(to)
    }

    /// Made executable and read-only, once all its code is in.
    fn seal(&self) {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut old = 0;
        // SAFETY: our own allocation.
        unsafe {
            VirtualProtect(self.at as *const _, ROOM, PAGE_EXECUTE_READ, &mut old);
            FlushInstructionCache(GetCurrentProcess(), self.at as *const _, ROOM);
        }
    }
}

/// Writes `bytes` over `len` bytes of the title's code at `at` (the rest
/// `nop`s).
///
/// # Safety
/// `at..at + len` is the title's code, which nothing runs yet.
#[cfg(windows)]
unsafe fn write_code(at: usize, bytes: &[u8], len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0;
    // SAFETY: by the caller; the page is made writable and put back.
    unsafe {
        if VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::write_bytes(at as *mut u8, 0x90, len);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as *const _, len, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
    }
    true
}

/// How a part of a window is now: as it was, or split by `crate::wide`
/// (the address of its trampoline's jump back).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Now {
    Plain,
    Split(u64),
}

/// The window of `bytes` at image offset `window` of the image of `size`
/// bytes at `base`, if it lies inside it and holds `bytes`, where each of
/// `parts` (offset in the window, the lengths of its 256-bit stores) may
/// instead have been split by `crate::wide`: its address and how each part
/// is now. Differing bytes are said in the log.
///
/// # Safety
/// The image of `size` bytes is mapped at `base`.
#[cfg(windows)]
unsafe fn window_now(
    base: usize,
    size: usize,
    window: u32,
    bytes: &[u8],
    parts: &[(usize, &[usize])],
) -> Result<(usize, Vec<Now>), Hooked> {
    let offset = window as usize;
    if offset.checked_add(bytes.len()).is_none_or(|end| end > size) {
        return Err(Hooked::Failed("outside the image"));
    }
    let at = base + offset;
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts(at as *const u8, bytes.len()) };
    let mut now = Vec::with_capacity(parts.len());
    let mut same = there == bytes;
    if !same {
        same = true;
        let mut from = 0;
        for &(off, stores) in parts {
            let end = off + stores.iter().sum::<usize>();
            same &= there.get(from..off) == bytes.get(from..off) && end <= bytes.len();
            if !same {
                break;
            }
            let original = &bytes[off..end];
            if &there[off..end] == original {
                now.push(Now::Plain);
            } else {
                // SAFETY: inside the mapped image.
                match unsafe {
                    crate::wide::split_tail(base as u64, window + off as u32, original, stores)
                } {
                    Some(tail) => now.push(Now::Split(tail)),
                    None => {
                        same = false;
                        break;
                    }
                }
            }
            from = end;
        }
        same &= there[from..] == bytes[from..];
    } else {
        now.resize(parts.len(), Now::Plain);
    }
    if !same {
        let hex = |b: &[u8]| {
            b.iter()
                .map(|x| format!("{x:02x}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        // SAFETY: inside the mapped image (24 bytes or to its end).
        let found = unsafe { std::slice::from_raw_parts(at as *const u8, 24.min(size - offset)) };
        tracing::warn!(
            window = format_args!("{offset:#x}"),
            found = %hex(found),
            expected = %hex(bytes),
            "descriptor stores: the bytes found at a site"
        );
        return Err(Hooked::Differs);
    }
    Ok((at, now))
}

/// Hooks the record stores `sites` and the 128-byte copy `copy_128` of the
/// image of `size` bytes at `base`, and points the `memcpy` calls `calls`
/// (to the title's `memcpy` at image offset `memcpy`) at `hook`; the code
/// marks slots in the cells at `marks` ([`MARKS_LEN`] bytes). What became of
/// each (the stores, then the calls, then the copy), also in the log.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; `marks` stays
/// valid for as long as the image runs; `hook` is a function with
/// `memcpy`'s arguments (Windows x64), alive as long as the image runs.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the image, the cells, the hook and the sites
pub unsafe fn apply(
    base: usize,
    size: usize,
    marks: usize,
    hook: usize,
    sites: &[Site],
    calls: &[CallSite],
    copy_128: &Site,
    memcpy: u32,
) -> Vec<Hooked> {
    let mut room = Room::near(base);
    let mut out = Vec::new();
    for (k, site) in sites.iter().enumerate() {
        // SAFETY: by the caller.
        let done = unsafe { hook_store(base, size, marks, site, k.min(COPY_RUNS - 1), &mut room) };
        say(
            site.window as usize + site.store,
            done,
            "a descriptor record store",
        );
        out.push(done);
    }
    for site in calls {
        // SAFETY: by the caller.
        let done = unsafe { hook_call(base, size, hook, site, memcpy, &mut room) };
        say(
            site.window as usize + site.call,
            done,
            "a memcpy of descriptor tables",
        );
        out.push(done);
    }
    // SAFETY: by the caller.
    let done = unsafe { hook_copy_128(base, size, marks, copy_128, &mut room) };
    say(
        copy_128.window as usize + copy_128.store,
        done,
        "the 128-byte copy of a descriptor table",
    );
    out.push(done);
    if let Some(room) = &room {
        room.seal();
    }
    out
}

/// One record store of [`apply`].
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
unsafe fn hook_store(
    base: usize,
    size: usize,
    marks: usize,
    site: &Site,
    k: usize,
    room: &mut Option<Room>,
) -> Hooked {
    if site.store + site.len > site.bytes.len() || site.len < 5 {
        return Hooked::Failed("not a store of the expected form");
    }
    // SAFETY: by the caller.
    let (window, now) = match unsafe {
        window_now(
            base,
            size,
            site.window,
            site.bytes,
            &[(site.store, &[site.len])],
        )
    } {
        Ok(found) => found,
        Err(done) => return done,
    };
    let at = window + site.store;
    let Some(room) = room.as_mut() else {
        return Hooked::Failed("no room for code near the title's");
    };
    let store = &site.bytes[site.store..site.store + site.len];
    // The code is made for where it goes, then put there.
    let Some(to) = room.next(256) else {
        return Hooked::Failed("no room for code near the title's");
    };
    // Split by `crate::wide`: its trampoline stores, then comes here.
    if let Now::Split(tail) = now[0] {
        tracing::info!(
            site = format_args!("{:#x}", site.window as usize + site.store),
            trampoline_end = format_args!("{tail:#x}"),
            "descriptor stores: the store is split into halves (MANGROVE_PATCH_WIDE); its slots marked after its trampoline"
        );
    }
    let (body, from, len) = match now[0] {
        Now::Plain => (stub(store, at, to, marks, k), at, site.len),
        Now::Split(tail) => (marks_stub(store, at, to, marks, k), tail as usize, 5),
    };
    let (Some(body), Some(jump)) = (body, crate::masked::jump(from as u64, len, to as u64)) else {
        return Hooked::Failed("not a store of the expected form, or out of reach");
    };
    if room.put(&body) != Some(to) {
        return Hooked::Failed("no room for code near the title's");
    }
    // SAFETY: the title's store, or the jump back of its trampoline, which
    // nothing runs yet.
    if !unsafe { write_code(from, &jump, len) } {
        return Hooked::Failed("Windows would not make it writable");
    }
    Hooked::Done
}

/// One `memcpy` call of [`apply`].
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
unsafe fn hook_call(
    base: usize,
    size: usize,
    hook: usize,
    site: &CallSite,
    memcpy: u32,
    room: &mut Option<Room>,
) -> Hooked {
    let Some(rel) = site.bytes.get(site.call + 1..site.call + 5) else {
        return Hooked::Failed("not a call");
    };
    if site.bytes[site.call] != 0xe8 {
        return Hooked::Failed("not a call");
    }
    // SAFETY: by the caller.
    let window = match unsafe { window_now(base, size, site.window, site.bytes, &[]) } {
        Ok((at, _)) => at,
        Err(done) => return done,
    };
    let at = window + site.call;
    let rel = i32::from_le_bytes([rel[0], rel[1], rel[2], rel[3]]);
    if (at as i64 + 5 + i64::from(rel)) as usize != base + memcpy as usize {
        return Hooked::Differs;
    }
    let Some(room) = room.as_mut() else {
        return Hooked::Failed("no room for code near the title's");
    };
    let Some(to) = room.put(&call_stub(hook)) else {
        return Hooked::Failed("no room for code near the title's");
    };
    let Some(mut call) = crate::masked::jump(at as u64, 5, to as u64) else {
        return Hooked::Failed("out of reach");
    };
    call[0] = 0xe8;
    // SAFETY: the title's call, which nothing runs yet.
    if !unsafe { write_code(at, &call, 5) } {
        return Hooked::Failed("Windows would not make it writable");
    }
    Hooked::Done
}

/// [`COPY_128`] (or a test's window of it) for [`apply`].
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
unsafe fn hook_copy_128(
    base: usize,
    size: usize,
    marks: usize,
    site: &Site,
    room: &mut Option<Room>,
) -> Hooked {
    // Its four stores, the last two one site of `crate::wide`'s.
    let parts: [(usize, &[usize]); 3] = [(0, &[5]), (5, &[5]), (site.store, &[5, 4])];
    // SAFETY: by the caller.
    let (window, now) = match unsafe { window_now(base, size, site.window, site.bytes, &parts) } {
        Ok(found) => found,
        Err(done) => return done,
    };
    let at = window + site.store;
    let Some(room) = room.as_mut() else {
        return Hooked::Failed("no room for code near the title's");
    };
    let Some(to) = room.next(256) else {
        return Hooked::Failed("no room for code near the title's");
    };
    if let Now::Split(tail) = now[2] {
        tracing::info!(
            site = format_args!("{:#x}", site.window as usize + site.store),
            trampoline_end = format_args!("{tail:#x}"),
            "descriptor stores: the copy's stores are split into halves (MANGROVE_PATCH_WIDE); its slots marked after their trampoline"
        );
    }
    let (body, from, len) = match now[2] {
        Now::Plain => (copy_128_stub(at, to, marks, site.len), at, site.len),
        Now::Split(tail) => (
            copy_128_marks_stub(at, to, marks, site.len),
            tail as usize,
            5,
        ),
    };
    let (Some(body), Some(jump)) = (body, crate::masked::jump(from as u64, len, to as u64)) else {
        return Hooked::Failed("out of reach");
    };
    if room.put(&body) != Some(to) {
        return Hooked::Failed("no room for code near the title's");
    }
    // SAFETY: the title's stores, or the jump back of their trampoline,
    // which nothing runs yet.
    if !unsafe { write_code(from, &jump, len) } {
        return Hooked::Failed("Windows would not make it writable");
    }
    Hooked::Done
}

#[cfg(windows)]
fn say(offset: usize, done: Hooked, what: &str) {
    let offset = format!("{offset:#x}");
    match done {
        Hooked::Done => {
            tracing::info!(site = %offset, what, "descriptor stores: the title's code there marks the slots it writes")
        }
        Hooked::Differs => tracing::warn!(
            site = %offset,
            what,
            "descriptor stores: not patched, the title's bytes there are not the ones expected (another build?)"
        ),
        Hooked::Failed(why) => {
            tracing::warn!(site = %offset, what, why, "descriptor stores: not patched")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sites_lea_their_stores_address() {
        let leas: Vec<[u8; 4]> = SITES
            .iter()
            .map(|s| lea_of(&s.bytes[s.store..s.store + s.len]).unwrap())
            .collect();
        assert_eq!(leas[0], [0x48, 0x8d, 0x04, 0x31]); // lea rax, [rcx+rsi]
        assert_eq!(leas[1], [0x48, 0x8d, 0x04, 0x31]);
        assert_eq!(leas[2], [0x49, 0x8d, 0x04, 0x31]); // [r9+rsi]
        assert_eq!(leas[3], [0x4b, 0x8d, 0x04, 0x01]); // [r9+r8]
        assert_eq!(leas[4], [0x4a, 0x8d, 0x04, 0x07]); // [rdi+r8]
        assert_eq!(leas[5], [0x4b, 0x8d, 0x04, 0x02]); // [r10+r8]
        // Each window: the `and` with 7FE0h, the record's load, the store,
        // then a movzx and the cmp that sets the flags.
        for s in &SITES {
            let rex = usize::from(s.bytes[0] == 0x41);
            assert_eq!(s.bytes[rex], 0x81);
            assert_eq!(&s.bytes[rex + 2..rex + 6], &[0xe0, 0x7f, 0x00, 0x00]);
            let after = &s.bytes[s.store + s.len..];
            let movzx = usize::from(after[0] != 0x0f);
            assert_eq!(&after[movzx..movzx + 2], &[0x0f, 0xb6]);
            assert_eq!(after[after.len() - 2], 0x39, "cmp");
        }
        // A store with a displacement, of the stack, a load: not taken.
        assert!(lea_of(&[0xc5, 0xfc, 0x11, 0x44, 0x31, 0x08]).is_none());
        assert!(lea_of(&[0xc5, 0xfc, 0x11, 0x04, 0x24]).is_none());
        assert!(lea_of(&[0xc5, 0xfc, 0x10, 0x04, 0x31]).is_none());
    }

    #[test]
    fn the_calls_and_the_copy_are_of_the_expected_form() {
        for c in &COPY_CALLS {
            assert_eq!(c.bytes.len(), c.call + 5, "the call ends the window");
            assert_eq!(c.bytes[c.call], 0xe8);
            let rel = i32::from_le_bytes(c.bytes[c.call + 1..c.call + 5].try_into().unwrap());
            let target = i64::from(c.window) + c.call as i64 + 5 + i64::from(rel);
            assert_eq!(
                target,
                i64::from(TITLE_MEMCPY),
                "a call of the title's memcpy"
            );
        }
        // Four `vmovups [rbx+..], ymm`, the last two replaced; an `xor` sets
        // the flags after the movs that follow.
        let b = COPY_128.bytes;
        assert_eq!(&b[10..15], &[0xc5, 0xfc, 0x11, 0x4b, 0x20]);
        assert_eq!(&b[15..19], &[0xc5, 0xfc, 0x11, 0x03]);
        assert_eq!(COPY_128.store + COPY_128.len, 19);
        assert_eq!(&b[b.len() - 3..], &[0x45, 0x31, 0xc9]);
    }

    #[test]
    fn the_marks_code_jumps_land_inside_it() {
        let c = marks_code(0x1234_5678, 32, 0).unwrap();
        // The count is skipped whole.
        assert_eq!(&c[21..23], &[0x74, 0x0e]);
        assert_eq!(&c[23 + 0x0e - 4..23 + 0x0e], &[0xf0, 0x48, 0xff, 0x01]);
        // jae .past lands on the pops.
        let jae = c.iter().position(|&b| b == 0x73).unwrap();
        let past = jae + 2 + c[jae + 1] as usize;
        assert_eq!(&c[past..], &[0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58]);
        // jbe .loop lands on the slot's mark.
        let jbe = c.iter().rposition(|&b| b == 0x76).unwrap();
        let lp = (jbe as isize + 2 + c[jbe + 1] as i8 as isize) as usize;
        assert_eq!(&c[lp..lp + 5], &[0x43, 0xc6, 0x04, 0x08, 0x01]);
        // Uncounted (`k` RUNS): the same without the count.
        let u = marks_code(0x1234_5678, 32, RUNS).unwrap();
        assert_eq!([&c[..16], &c[16 + 21..]].concat(), u);
        assert!(
            marks_code(0, 0, 0).is_none()
                && marks_code(0, 129, 0).is_none()
                && marks_code(0, 1, RUNS + 1).is_none()
        );
    }

    /// The marks `mangrove-gpu` keeps, for a test.
    #[cfg(windows)]
    #[repr(C)]
    struct Marks {
        start: u64,
        len: u64,
        slots: *mut u8,
        chunks: *mut u8,
        counting: u64,
        runs: [u64; RUNS],
    }

    #[cfg(windows)]
    const _: () = assert!(size_of::<Marks>() == MARKS_LEN);

    /// Counter `k` of `marks` as the code left it.
    #[cfg(windows)]
    fn runs(marks: &Marks, k: usize) -> u64 {
        // SAFETY: a counter of ours the code writes through a pointer.
        unsafe { std::ptr::read_volatile(&raw const marks.runs[k]) }
    }

    #[cfg(windows)]
    fn alloc(len: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        // SAFETY: fresh memory of our own, freed with the process.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);
        at
    }

    /// [`alloc`] high in the address space, with room below it for the
    /// trampolines of `crate::wide` (a test image patched as a real start
    /// patches it).
    #[cfg(windows)]
    fn alloc_high(len: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS,
            VirtualAlloc, VirtualFree,
        };
        for k in 1..4096usize {
            let want = 0x10_0000_0000usize + (k << 28);
            // SAFETY: fresh memory of our own at a hint, freed with the process
            // (or here, when the trampolines would find no room below it).
            unsafe {
                let at = VirtualAlloc(
                    want as *const _,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                );
                if at.is_null() {
                    continue;
                }
                // `crate::wide` puts its pool 64 MiB and more below the image.
                let below = VirtualAlloc(
                    (want - (96 << 20)) as *const _,
                    16 << 20,
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                );
                if below.is_null() {
                    VirtualFree(at, 0, MEM_RELEASE);
                    continue;
                }
                VirtualFree(below, 0, MEM_RELEASE);
                return at as usize;
            }
        }
        panic!("no memory high in the address space");
    }

    /// `mov to, from` (64 bits).
    #[cfg(windows)]
    fn mov(to: u8, from: u8) -> [u8; 3] {
        [
            0x48 | (from >> 3) << 2 | (to >> 3),
            0x89,
            0xc0 | (from & 7) << 3 | (to & 7),
        ]
    }

    #[cfg(windows)]
    #[test]
    fn a_hooked_store_stores_and_marks_its_slots() {
        hooked_stores(false);
    }

    /// As a real start patches: the stores split by `crate::wide` first,
    /// the hooks chained onto its trampolines.
    #[cfg(windows)]
    #[test]
    fn a_split_store_hooked_stores_and_marks_its_slots() {
        hooked_stores(true);
    }

    /// Each store site's window in code of a test's, twice, one copy hooked
    /// (split by `crate::wide` first if `wide`), both run: the record is
    /// stored as before, the registers the window leaves are the same, and
    /// the slot and its chunk are marked when the table is in the heap, also
    /// a table off the slots' alignment (two slots), not when it is outside
    /// the heap.
    #[cfg(windows)]
    fn hooked_stores(wide: bool) {
        for site in &SITES {
            let store = &site.bytes[site.store..site.store + site.len];
            let lea = lea_of(store).unwrap();
            let base = lea[3] & 7 | (lea[0] & 1) << 3;
            let index = lea[3] >> 3 & 7 | (lea[0] & 2) << 2;
            let load_at = site.store
                - if site.bytes[site.store - 5] == 0xc4 {
                    5
                } else {
                    4
                };
            let load = &site.bytes[load_at..site.store];
            let load_reg = if load[0] == 0xc4 {
                load[4] & 7 | 8
            } else {
                load[3] & 7
            };
            // fn(offset: rcx, table: rdx, record: r8, scratch: r9) -> rax:
            // the store's address as the window leaves its registers.
            let mut code: Vec<u8> = vec![0x56, 0x57, 0x53]; // push rsi ; push rdi ; push rbx
            code.extend(mov(11, 1)); // r11 = offset
            code.extend(mov(3, 2)); // rbx = table
            code.extend(mov(6, 8)); // rsi = record
            for scratch in [7, 10, 2] {
                code.extend(mov(scratch, 9)); // rdi, r10, rdx: what the movzx reads
            }
            // The window's `and` masks the offset's register; the table is in
            // the other. (The record first: rsi may be one of them.)
            let rex = usize::from(site.bytes[0] == 0x41);
            let offset = site.bytes[rex + 1] & 7 | if rex == 1 { 8 } else { 0 };
            assert!(offset == base || offset == index);
            let table = if offset == base { index } else { base };
            code.extend(mov(load_reg, 6));
            code.extend(mov(table, 3));
            code.extend(mov(offset, 11));
            let at = code.len();
            code.extend(site.bytes);
            code.extend(lea); // lea rax, [base+index]
            code.extend([0x5b, 0x5f, 0x5e]); // pop rbx ; pop rdi ; pop rsi
            code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
            type F = unsafe extern "system" fn(u64, *mut u8, *const u8, *mut u8) -> u64;
            let place = if wide {
                alloc_high(0x10000)
            } else {
                alloc(0x10000)
            };
            let (plain, hooked) = (place + 0x100 - at, place + 0x1100 - at);
            // SAFETY: fresh memory for code and data, one copy changed before it runs.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), plain as *mut u8, code.len());
                std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());
                if wide {
                    let list = format!("{:x} {} s{}\n", 0x1100 + site.store, site.len, site.len);
                    assert_eq!(
                        crate::wide::patch_for_test(place as u64, &list),
                        (1, 0),
                        "site {:#x} at {place:#x}",
                        site.window
                    );
                    assert_eq!(*((place + 0x1100 + site.store) as *const u8), 0xe9, "split");
                }
                let heap = alloc(0x10000) as *mut u8;
                let scratch = [0u8; 64];
                let (mut slots, mut chunks) =
                    (vec![0u8; 0x8000 / 32], vec![0u8; 0x8000 / 32 / 128]);
                let marks = Box::new(Marks {
                    start: heap as u64 + 0x2000,
                    len: 0x8000,
                    slots: slots.as_mut_ptr(),
                    chunks: chunks.as_mut_ptr(),
                    counting: 1,
                    runs: [0; RUNS],
                });
                let mine = [Site {
                    window: 0x1100,
                    ..*site
                }];
                let done = apply(
                    place,
                    0x10000,
                    &raw const *marks as usize,
                    0,
                    &mine,
                    &[],
                    &COPY_128,
                    0,
                );
                assert_eq!(done[0], Hooked::Done);
                assert!(
                    matches!(done[1], Hooked::Failed(_)),
                    "no 128-byte copy in the test's image"
                );
                assert_eq!(*((place + 0x1100 + site.store) as *const u8), 0xe9);
                let (plain, hooked) = (
                    std::mem::transmute::<usize, F>(plain),
                    std::mem::transmute::<usize, F>(hooked),
                );
                let record: [u8; 32] = std::array::from_fn(|k| k as u8 ^ 0x5a);
                // In the heap: slot 0x40 + 3 of its start.
                let table = heap.add(0x2000 + 0x40 * 32);
                let first = plain(
                    0x60 | 0x8000_0000,
                    table.add(0x4000),
                    record.as_ptr(),
                    scratch.as_ptr().cast_mut(),
                );
                let second = hooked(
                    0x60 | 0x8000_0000,
                    table,
                    record.as_ptr(),
                    scratch.as_ptr().cast_mut(),
                );
                assert_eq!(
                    first.wrapping_sub(0x4000),
                    second,
                    "the registers the window leaves"
                );
                assert_eq!(std::slice::from_raw_parts(table.add(0x60), 32), &record);
                assert_eq!(std::slice::from_raw_parts(table.add(0x4060), 32), &record);
                let slot = 0x40 + 3;
                assert_eq!(slots[slot], 1);
                assert_eq!(slots.iter().filter(|&&b| b != 0).count(), 1);
                assert_eq!(chunks[slot / 128], 1);
                // A table off the alignment: both slots it writes.
                slots.fill(0);
                chunks.fill(0);
                hooked(
                    0x60,
                    table.add(0x10),
                    record.as_ptr(),
                    scratch.as_ptr().cast_mut(),
                );
                assert_eq!(&slots[slot - 1..slot + 3], &[0, 1, 1, 0]);
                // Before the heap, and past it: stored, not marked.
                slots.fill(0);
                chunks.fill(0);
                for outside in [heap.add(0x1000), heap.add(0x2000 + 0x8000)] {
                    hooked(0x20, outside, record.as_ptr(), scratch.as_ptr().cast_mut());
                    assert_eq!(std::slice::from_raw_parts(outside.add(0x20), 32), &record);
                }
                assert!(slots.iter().chain(&chunks).all(|&b| b == 0));
                // The heap's last slot: marked, nothing past the map.
                hooked(
                    0x7fe0,
                    heap.add(0x2000),
                    record.as_ptr(),
                    scratch.as_ptr().cast_mut(),
                );
                assert_eq!(slots[slots.len() - 1], 1);
                assert_eq!(chunks[chunks.len() - 1], 1);
                assert_eq!(runs(&marks, 0), 5, "each run counted, in the heap or not");
                assert!((1..RUNS).all(|k| runs(&marks, k) == 0));
                drop(marks);
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn the_128_byte_copy_stores_and_marks_its_slots() {
        copy_128(false);
    }

    /// As a real start patches: its stores split by `crate::wide` first.
    #[cfg(windows)]
    #[test]
    fn the_split_128_byte_copy_stores_and_marks_its_slots() {
        copy_128(true);
    }

    /// The 128-byte copy's window in code of a test's, twice, one copy
    /// hooked (split by `crate::wide` first if `wide`): the four records are
    /// stored as before, `rcx` is what the window leaves, and the slots and
    /// chunks of the 128 bytes are marked when the table is in the heap (cut
    /// at its end), nothing otherwise.
    #[cfg(windows)]
    fn copy_128(wide: bool) {
        // fn(table: rcx, records: rdx, r15: r8) -> rcx as the window leaves it.
        let mut code: Vec<u8> = vec![0x41, 0x57, 0x53]; // push r15 ; push rbx
        code.extend([0x48, 0x89, 0xcb]); // mov rbx, rcx
        code.extend([0x4d, 0x89, 0xc7]); // mov r15, r8
        code.extend([0xc5, 0xfc, 0x10, 0x02]); // vmovups ymm0, [rdx]
        code.extend([0xc5, 0xfc, 0x10, 0x4a, 0x20]); // vmovups ymm1, [rdx+20h]
        code.extend([0xc5, 0xfc, 0x10, 0x52, 0x40]); // vmovups ymm2, [rdx+40h]
        code.extend([0xc5, 0xfc, 0x10, 0x5a, 0x60]); // vmovups ymm3, [rdx+60h]
        let at = code.len();
        // (Its last three: mov rdx, rsi ; mov r8, rbx ; xor r9d, r9d.)
        code.extend(COPY_128.bytes);
        code.extend([0x48, 0x89, 0xc8]); // mov rax, rcx
        code.extend([0x5b, 0x41, 0x5f]); // pop rbx ; pop r15
        code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
        type F = unsafe extern "system" fn(*mut u8, *const u8, u64) -> u64;
        let place = if wide {
            alloc_high(0x10000)
        } else {
            alloc(0x10000)
        };
        let (plain, hooked) = (place + 0x100 - at, place + 0x1100 - at);
        // SAFETY: fresh memory for code and data, one copy changed before it runs.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), plain as *mut u8, code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());
            if wide {
                // As the list of the title has them: two stores, then the last two as one site.
                let list = "1100 5 s5\n1105 5 s5\n110a 9 s5 s4\n";
                assert_eq!(crate::wide::patch_for_test(place as u64, list), (3, 0));
            }
            let heap = alloc(0x10000) as *mut u8;
            let (mut slots, mut chunks) = (vec![0u8; 0x8000 / 32], vec![0u8; 0x8000 / 32 / 128]);
            let marks = Box::new(Marks {
                start: heap as u64 + 0x2000,
                len: 0x8000,
                slots: slots.as_mut_ptr(),
                chunks: chunks.as_mut_ptr(),
                counting: 1,
                runs: [0; RUNS],
            });
            let copy = Site {
                window: 0x1100,
                ..COPY_128
            };
            let done = apply(
                place,
                0x10000,
                &raw const *marks as usize,
                0,
                &[],
                &[],
                &copy,
                0,
            );
            assert_eq!(done, [Hooked::Done]);
            assert_eq!(*((place + 0x1100 + COPY_128.store) as *const u8), 0xe9);
            // The `mov rcx, r15` another path jumps to is left as it was.
            let after = COPY_128.store + COPY_128.len;
            assert_eq!(&COPY_128.bytes[after..after + 3], &[0x4c, 0x89, 0xf9]);
            assert_eq!(
                std::slice::from_raw_parts(
                    (place + 0x1100 + after) as *const u8,
                    COPY_128.bytes.len() - after
                ),
                &COPY_128.bytes[after..]
            );
            let (plain, hooked) = (
                std::mem::transmute::<usize, F>(plain),
                std::mem::transmute::<usize, F>(hooked),
            );
            let records: [u8; 128] = std::array::from_fn(|k| (k as u8).wrapping_mul(7) ^ 0x3c);
            // Slots 126..130 of the heap: over the end of chunk 0.
            let table = heap.add(0x2000 + 126 * 32);
            assert_eq!(plain(table.add(0x4000), records.as_ptr(), 0x5a5a), 0x5a5a);
            assert_eq!(
                hooked(table, records.as_ptr(), 0x5a5a),
                0x5a5a,
                "rcx as the window leaves it"
            );
            assert_eq!(std::slice::from_raw_parts(table, 128), &records);
            assert_eq!(std::slice::from_raw_parts(table.add(0x4000), 128), &records);
            assert_eq!(&slots[125..131], &[0, 1, 1, 1, 1, 0]);
            assert_eq!(slots.iter().filter(|&&b| b != 0).count(), 4);
            assert_eq!(&chunks[..2], &[1, 1]);
            // Off the alignment: the five slots it touches.
            slots.fill(0);
            chunks.fill(0);
            hooked(table.add(8), records.as_ptr(), 1);
            assert_eq!(&slots[125..132], &[0, 1, 1, 1, 1, 1, 0]);
            // Over the heap's end: its slots in the heap.
            slots.fill(0);
            chunks.fill(0);
            hooked(heap.add(0x2000 + 0x8000 - 64), records.as_ptr(), 1);
            assert_eq!(&slots[slots.len() - 3..], &[0, 1, 1]);
            // Before the heap: stored, not marked.
            slots.fill(0);
            chunks.fill(0);
            let outside = heap.add(0x1000);
            hooked(outside, records.as_ptr(), 1);
            assert_eq!(std::slice::from_raw_parts(outside, 128), &records);
            assert!(slots.iter().chain(&chunks).all(|&b| b == 0));
            assert_eq!(runs(&marks, COPY_RUNS), 4, "each run counted");
            drop(marks);
        }
    }

    /// Each data writer's window in code of a test's, twice, one copy
    /// hooked: what it writes is written as before, the registers and (where
    /// kept) the flags it leaves are the same, and the slots of the bytes it
    /// wrote are marked when they lie in the heap.
    #[cfg(windows)]
    #[test]
    fn a_hooked_data_writer_writes_and_marks() {
        for (k, site) in DATA_SITES.iter().enumerate() {
            // fn(base: rcx, regs: rdx -> [u64; 16] in, out) runs the window
            // with rcx/r8/r9/rsi/rax/ebx/r10/r11/esi/r12/r15 set from `regs`
            // and stores rflags and r9 back.
            let mut code: Vec<u8> = vec![
                0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
            ]; // push rbx..r15
            code.extend([0x52]); // push rdx (the regs)
            // Loads: rax=[rdx], rbx=[rdx+8], rsi=[rdx+16], r8=[rdx+24], r9=[rdx+32], r10=[rdx+40], r11=[rdx+48], r12=[rdx+56], r15=[rdx+64], rcx=[rdx+72]
            code.extend([0x48, 0x8b, 0x02]); // mov rax, [rdx]
            code.extend([0x48, 0x8b, 0x5a, 0x08]); // mov rbx, [rdx+8]
            code.extend([0x48, 0x8b, 0x72, 0x10]); // mov rsi, [rdx+16]
            code.extend([0x4c, 0x8b, 0x42, 0x18]); // mov r8, [rdx+24]
            code.extend([0x4c, 0x8b, 0x4a, 0x20]); // mov r9, [rdx+32]
            code.extend([0x4c, 0x8b, 0x52, 0x28]); // mov r10, [rdx+40]
            code.extend([0x4c, 0x8b, 0x5a, 0x30]); // mov r11, [rdx+48]
            code.extend([0x4c, 0x8b, 0x62, 0x38]); // mov r12, [rdx+56]
            code.extend([0x4c, 0x8b, 0x7a, 0x40]); // mov r15, [rdx+64]
            code.extend([0x48, 0x8b, 0x4a, 0x48]); // mov rcx, [rdx+72]
            code.extend([
                0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xd8, 0x57, 0xe4, 0xc5, 0xf0, 0x57, 0xc9,
            ]); // xmm0, xmm4, xmm1 = 0
            code.extend([0xc5, 0xe8, 0x57, 0xd2, 0xc5, 0xe0, 0x57, 0xdb]); // xmm2, xmm3 = 0
            code.extend([0x48, 0x39, 0xc0]); // cmp rax, rax (ZF set)
            let at = code.len();
            code.extend(site.bytes);
            code.extend([0x5a]); // pop rdx
            code.extend([0x9c, 0x8f, 0x42, 0x50]); // pushfq ; pop qword [rdx+80]
            code.extend([0x4c, 0x89, 0x4a, 0x20]); // mov [rdx+32], r9
            code.extend([
                0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5f, 0x5e, 0x5d, 0x5b,
            ]); // pops
            code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
            let place = alloc(0x10000);
            let (plain, hooked) = (place + 0x100 - at, place + 0x1100 - at);
            type F = unsafe extern "system" fn(usize, *mut u64);
            // SAFETY: fresh memory for code and data, one copy changed before it runs.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), plain as *mut u8, code.len());
                std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());
                let heap = alloc(0x10000) as *mut u8;
                // The struct writers' heap filled, so what they write (zeros
                // from the zeroed registers) shows.
                if k >= 3 {
                    std::ptr::write_bytes(heap, 0xc3, 0x10000);
                }
                let (mut slots, mut chunks) =
                    (vec![0u8; 0x8000 / 32], vec![0u8; 0x8000 / 32 / 128]);
                let marks = Box::new(Marks {
                    start: heap as u64 + 0x2000,
                    len: 0x8000,
                    slots: slots.as_mut_ptr(),
                    chunks: chunks.as_mut_ptr(),
                    counting: 1,
                    runs: [0; RUNS],
                });
                assert!(
                    data_stub(site, 0x1000, 0x2000, 0x3000).is_some_and(|c| c.len() <= 256),
                    "site {k}: its code fits"
                );
                let mine = [DataSite {
                    window: 0x1100,
                    ..*site
                }];
                let done = apply_data(place, 0x10000, &raw const *marks as usize, &mine);
                assert_eq!(done, [Hooked::Done], "site {k}");
                let (plain, hooked) = (
                    std::mem::transmute::<usize, F>(plain),
                    std::mem::transmute::<usize, F>(hooked),
                );
                // Where it writes: slot 40 of the heap (its base registers
                // set so), off the slot so it touches the next too (16 for
                // the aligned stores of the matrix rows).
                let off = if k == 2 { 16 } else { 4 };
                let target = heap as usize + 0x2000 + 40 * 32 + off;
                // The registers (rax, rbx, rsi, r8, r9, r10, r11, r12, r15,
                // rcx, flags) with the base register at `dst`, and what the
                // site writes from it.
                let regs = |dst: usize| -> [u64; 11] {
                    // rax where a site reads at [rax+...] (and decrements there);
                    // the struct writers' count read there not 0.
                    let scratch = Box::leak(Box::new([if k >= 3 { 0x5a } else { 0 }; 0x1000]))
                        .as_mut_ptr() as u64;
                    let d = dst as u64;
                    match k {
                        0 => [scratch, 0x1111, 0, 0, 0, 0x2222, 0x3333, 0, 0, d, 0],
                        1 => [
                            0x4444, 0x5555, 0, 0x6666, d, 0x7777, 0, 0x8888, 0x9999, 0xaaaa, 0,
                        ],
                        2 => [0, 0, d, 0, 0, 0, 0, 0, 0, 0, 0],
                        _ => [scratch, 0, 0, 0, 0, 0, 0, 0, d, 0, 0],
                    }
                };
                let ranges: &[(usize, usize)] = match k {
                    0 => &[(0, 20)],
                    1 => &[(0, 24)],
                    2 => &[(0, 48)],
                    3 | 5 => &[(340, 16), (548, 4)],
                    _ => &[(0, 16)],
                };
                let other = heap as usize + 0x200;
                let (mut a, mut b) = (regs(other), regs(target));
                plain(other, a.as_mut_ptr());
                hooked(target, b.as_mut_ptr());
                for &(o, n) in ranges {
                    let written = std::slice::from_raw_parts((target + o) as *const u8, n);
                    assert_eq!(
                        std::slice::from_raw_parts((other + o) as *const u8, n),
                        written,
                        "site {k}: the same bytes written"
                    );
                    if k >= 3 {
                        assert!(
                            written.iter().all(|&b| b != 0xc3),
                            "site {k}: written at {o}"
                        );
                    }
                }
                // (Site 1's flags are its `add r9, 24`'s, of the addresses.)
                if site.flags {
                    assert_eq!(
                        a[10] & 0x8d5,
                        b[10] & 0x8d5,
                        "site {k}: the flags it leaves"
                    );
                }
                if k == 1 {
                    // Its base register, moved on past the entry.
                    assert_eq!(
                        a[4].wrapping_sub(other as u64),
                        b[4].wrapping_sub(target as u64),
                        "site {k}: r9"
                    );
                } else {
                    assert_eq!(a[4], b[4], "site {k}: r9");
                }
                let start = heap as usize + 0x2000;
                let mut expected = std::collections::BTreeSet::new();
                for &(o, n) in ranges {
                    expected.extend((target + o - start) / 32..=(target + o + n - 1 - start) / 32);
                }
                let marked: std::collections::BTreeSet<usize> = slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| **s != 0)
                    .map(|(i, _)| i)
                    .collect();
                assert_eq!(
                    marked, expected,
                    "site {k}: the slots it wrote marked, only those"
                );
                assert_eq!(runs(&marks, DATA_RUNS), 1);
                drop(marks);
            }
        }
    }

    static COPIED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    extern "system" fn copy_hook(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
        COPIED.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
        // SAFETY: the test's buffers.
        unsafe { std::ptr::copy_nonoverlapping(from, to, n) };
        to
    }

    /// A `call memcpy` of a test's image calls the hook with the call's own
    /// arguments, and its result comes back; a call of another function is
    /// left alone.
    #[cfg(windows)]
    #[test]
    fn a_hooked_call_calls_the_hook() {
        let place = alloc(0x10000);
        // The "memcpy" at 0x800: ret (never reached once hooked).
        // A window like the first call's at 0x1000: mov rcx, rbx ; mov rdx,
        // r12 ; mov r8, r14 ; call 0x800 ; then (a function around it)
        // rcx = dst, rdx = src, r8 = n come in as rbx, r12, r14.
        let mut code: Vec<u8> = vec![0x53, 0x41, 0x54, 0x41, 0x56]; // push rbx ; push r12 ; push r14
        code.extend([0x48, 0x83, 0xec, 0x20]); // sub rsp, 32 (shadow space; aligned with the 3 pushes)
        code.extend([0x48, 0x89, 0xcb, 0x49, 0x89, 0xd4, 0x4d, 0x89, 0xc6]); // mov rbx, rcx ; mov r12, rdx ; mov r14, r8
        let window = 0x1000 + code.len();
        let call_at = window + 9;
        let rel = (0x800i64 - (call_at as i64 + 5)) as i32;
        let mut bytes = vec![0x48, 0x89, 0xd9, 0x4c, 0x89, 0xe2, 0x4d, 0x89, 0xf0, 0xe8];
        bytes.extend(rel.to_le_bytes());
        code.extend(&bytes);
        code.extend([0x48, 0x83, 0xc4, 0x20]); // add rsp, 32
        code.extend([0x41, 0x5e, 0x41, 0x5c, 0x5b, 0xc3]); // pop r14 ; pop r12 ; pop rbx ; ret
        let bytes: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let calls = [CallSite {
            window: window as u32,
            call: 9,
            bytes,
        }];
        // SAFETY: fresh memory of ours, changed before it runs.
        unsafe {
            *((place + 0x800) as *mut u8) = 0xc3;
            std::ptr::copy_nonoverlapping(code.as_ptr(), (place + 0x1000) as *mut u8, code.len());
            let hook =
                copy_hook as extern "system" fn(*mut u8, *const u8, usize) -> *mut u8 as usize;
            let wrong = apply(place, 0x10000, 0, hook, &[], &calls, &COPY_128, 0x900);
            assert_eq!(wrong[0], Hooked::Differs, "a call of another function");
            let done = apply(place, 0x10000, 0, hook, &[], &calls, &COPY_128, 0x800);
            assert_eq!(done[0], Hooked::Done);
            type F = unsafe extern "system" fn(*mut u8, *const u8, usize) -> *mut u8;
            let f: F = std::mem::transmute(place + 0x1000);
            let (from, mut to) = ([7u8; 40], [0u8; 40]);
            let before = COPIED.load(std::sync::atomic::Ordering::SeqCst);
            assert_eq!(f(to.as_mut_ptr(), from.as_ptr(), 40), to.as_mut_ptr());
            assert_eq!(to, from);
            assert_eq!(
                COPIED.load(std::sync::atomic::Ordering::SeqCst) - before,
                40
            );
        }
    }

    /// A site whose bytes differ is left as it was and reported; one past the
    /// image's end is refused.
    #[cfg(windows)]
    #[test]
    fn other_bytes_are_left_alone() {
        let place = alloc(0x10000) as *mut u8;
        let mut bytes = SITES[0].bytes.to_vec();
        bytes[3] = 0x7e; // and ecx, 7EE0h
        // SAFETY: fresh memory of our own.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), place.add(0x100), bytes.len());
            let mine = [
                Site {
                    window: 0x100,
                    ..SITES[0]
                },
                Site {
                    window: 0xfff0,
                    ..SITES[0]
                },
            ];
            let done = apply(
                place as usize,
                0x10000,
                0,
                0,
                &mine,
                &COPY_CALLS,
                &COPY_128,
                TITLE_MEMCPY,
            );
            assert_eq!(done[0], Hooked::Differs);
            assert!(matches!(done[1], Hooked::Failed(_)), "outside the image");
            assert!(matches!(done[2], Hooked::Failed(_)) && matches!(done[3], Hooked::Failed(_)));
            assert!(matches!(done[4], Hooked::Failed(_)));
            assert_eq!(
                std::slice::from_raw_parts(place.add(0x100), bytes.len()),
                &bytes[..]
            );
        }
    }
}
