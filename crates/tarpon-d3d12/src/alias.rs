//! Writable aliases of title memory for the GPU. A Metal buffer made over
//! memory with no copy (`newBufferWithBytesNoCopy`) maps the pages for the
//! GPU with the protection they have when it is made: pages read-only then
//! (Tarpon's guards on title memory it tracks, Wine's write watch on the
//! title's pools) take no GPU writes. An M5 drops such writes; an M1 Max
//! faults (`kIOGPUCommandBufferCallbackErrorPageFault`, measured with a
//! native test: a texture-buffer write into a no-copy buffer over pages
//! made read-only before the wrap faulted, after the wrap it did not), and
//! after two faults macOS ignores the process's GPU work. Grand Theft Auto
//! VI's world faulted so ~90 s into every start on Tarpon's own D3D12.
//!
//! So a range of title memory is wrapped through an alias: `mach_vm_remap`
//! (`copy = FALSE`) maps the same pages at a new address, which is made
//! read and write and handed to Metal. The title's address keeps its
//! protection (guards still see the title's stores); the alias and the
//! title's address share every page both ways, those never touched yet
//! too, across guards opened and set again (measured natively), and
//! freeing the alias leaves the title's mapping as it was. The alias goes
//! after the buffer over it (`residency::release_alias`).
//!
//! The Mach calls are MIG messages through `mach_msg2_trap`, as Tarpon's
//! own zero-copy aliasing on D3DMetal makes them (`tarpon_gpu::alias`):
//! this is x86-64 code under Rosetta, with no Mach library to call.
//!
//! From ZebeastSantaCruz83142069's fork (8531164411d9), where it is on by
//! default; here `TARPON_D3D12_WRITABLE_ALIAS=1` turns it on, and title
//! memory is wrapped itself, as before, without.

use std::sync::OnceLock;

/// Whether title memory is wrapped through a writable alias
/// (`TARPON_D3D12_WRITABLE_ALIAS=1`, off by default).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_WRITABLE_ALIAS").is_ok_and(|v| v == "1"))
}

/// A read-and-write alias of `[cpu, cpu + len)`: its address, or why there
/// is none (the Mach call that failed and its result).
pub(crate) fn writable(cpu: usize, len: usize) -> Result<usize, String> {
    let at = mach::remap_anywhere(cpu as u64, len as u64)?;
    if let Err(why) = mach::protect(at, len as u64, mach::VM_PROT_READ | mach::VM_PROT_WRITE) {
        let _ = mach::deallocate(at, len as u64);
        return Err(why);
    }
    Ok(at as usize)
}

/// Frees an alias made by [`writable`] (once nothing reaches it).
pub(crate) fn free(at: usize, len: usize) {
    if let Err(why) = mach::deallocate(at as u64, len as u64) {
        eprintln!("tarpon-d3d12: a writable alias was not freed ({why})");
    }
}

#[cfg(target_arch = "x86_64")]
mod mach {
    use core::arch::asm;
    use std::sync::{Mutex, OnceLock};

    const MACH: u64 = 0x0100_0000;
    const TRAP_REPLY_PORT: u64 = 26;
    const TRAP_TASK_SELF: u64 = 28;
    /// `mach_msg2_trap` (8 arguments); `mach_msg_trap` is fatal on newer
    /// macOS for kernel-object calls.
    const TRAP_MSG2: u64 = 47;
    /// `MACH_SEND_MSG | MACH_RCV_MSG | MACH64_SEND_KOBJECT_CALL`.
    const SEND_RECEIVE_KOBJECT: u64 = 3 | 0x0000_0002_0000_0000;
    /// `MACH_MSGH_BITS(COPY_SEND, MAKE_SEND_ONCE)`.
    const BITS: u32 = 19 | (21 << 8);
    const COMPLEX: u32 = 0x8000_0000;
    const NDR: [u8; 8] = [0, 0, 0, 0, 1, 0, 0, 0];

    pub const VM_PROT_READ: i32 = 1;
    pub const VM_PROT_WRITE: i32 = 2;
    const VM_FLAGS_ANYWHERE: i32 = 1;
    const VM_INHERIT_NONE: u32 = 2;

    /// One MIG call at a time: they share one reply port.
    static CALL: Mutex<()> = Mutex::new(());

    unsafe fn trap8(n: u64, a: [u64; 6], a7: u64, a8: u64) -> u64 {
        let ret: u64;
        // SAFETY: the x86-64 XNU Mach trap ABI under Rosetta 2; the 7th and
        // 8th arguments sit at `[rsp + 8]` and `[rsp + 16]`.
        unsafe {
            asm!(
                "sub rsp, 32",
                "mov qword ptr [rsp], 0",
                "mov qword ptr [rsp + 8], {a7}",
                "mov qword ptr [rsp + 16], {a8}",
                "syscall",
                "add rsp, 32",
                inlateout("rax") MACH | n => ret,
                in("rdi") a[0],
                in("rsi") a[1],
                in("rdx") a[2],
                in("r10") a[3],
                in("r8") a[4],
                in("r9") a[5],
                a7 = in(reg) a7,
                a8 = in(reg) a8,
                lateout("rcx") _,
                lateout("r11") _,
            );
        }
        ret
    }

    fn task_self() -> u32 {
        // SAFETY: an argument-less Mach trap.
        unsafe { trap8(TRAP_TASK_SELF, [0; 6], 0, 0) as u32 }
    }

    fn reply_port() -> u32 {
        static PORT: OnceLock<u32> = OnceLock::new();
        // SAFETY: an argument-less Mach trap.
        *PORT.get_or_init(|| unsafe { trap8(TRAP_REPLY_PORT, [0; 6], 0, 0) as u32 })
    }

    #[repr(C, packed(4))]
    #[derive(Default, Clone, Copy)]
    struct Header {
        bits: u32,
        size: u32,
        remote: u32,
        local: u32,
        voucher: u32,
        id: i32,
    }

    /// Sends the request `req` (`id`, `descriptors` port descriptors) to
    /// this task and reads the reply into `reply`, whose return code follows
    /// the header and NDR. The kernel's result: the trap's, then the call's.
    fn call<Req: Copy, Rep: Copy>(
        req: Req,
        id: i32,
        descriptors: u32,
        reply: &mut Rep,
    ) -> Result<(), String> {
        let _one = CALL.lock().unwrap_or_else(|e| e.into_inner());
        // `TARPON_PROTECT_PROBE=2`: counts our Mach VM call in progress.
        #[cfg(windows)]
        let _probe = tarpon_metal::protprobe::mach_call();
        let task = task_self();
        let port = reply_port();
        // Room for the request, the reply and the trailer.
        let mut msg = [0u8; 512];
        assert!(size_of::<Req>() <= msg.len() && size_of::<Rep>() + 128 <= msg.len());
        // SAFETY: plain data of known size into a larger buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const req).cast::<u8>(),
                msg.as_mut_ptr(),
                size_of::<Req>(),
            )
        };
        let bits = BITS | if descriptors > 0 { COMPLEX } else { 0 };
        let head = Header {
            bits,
            size: size_of::<Req>() as u32,
            remote: task,
            local: port,
            voucher: 0,
            id,
        };
        // SAFETY: the header starts the message.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const head).cast::<u8>(),
                msg.as_mut_ptr(),
                size_of::<Header>(),
            )
        };
        let pack = |lo: u32, hi: u32| (u64::from(hi) << 32) | u64::from(lo);
        let args = [
            msg.as_mut_ptr() as u64,
            SEND_RECEIVE_KOBJECT,
            pack(bits, size_of::<Req>() as u32),
            pack(task, port),
            pack(0, id as u32),
            pack(descriptors, port),
        ];
        // SAFETY: `msg` holds the request and room for the reply.
        let r = unsafe { trap8(TRAP_MSG2, args, pack(msg.len() as u32, 0), 0) } as u32;
        if r != 0 {
            return Err(format!("mach_msg2 {r:#x} for MIG {id}"));
        }
        // SAFETY: the kernel wrote the reply into `msg`.
        *reply = unsafe { std::ptr::read_unaligned(msg.as_ptr().cast()) };
        // The return code follows the header (24 bytes) and NDR (8).
        // SAFETY: inside `msg`.
        let kr = unsafe { std::ptr::read_unaligned(msg.as_ptr().add(32).cast::<i32>()) };
        if kr != 0 {
            return Err(format!("MIG {id} returned {kr}"));
        }
        Ok(())
    }

    /// `mach_vm_remap` (4813): `[src, src + size)` mapped again anywhere,
    /// sharing its pages (`copy = FALSE`); the new address.
    pub fn remap_anywhere(src: u64, size: u64) -> Result<u64, String> {
        #[repr(C, packed(4))]
        #[derive(Clone, Copy)]
        struct Req {
            head: Header,
            descriptors: u32,
            src_task: u32,
            pad: u32,
            disposition: u32,
            ndr: [u8; 8],
            target: u64,
            size: u64,
            mask: u64,
            flags: i32,
            src: u64,
            copy: u32,
            inheritance: u32,
        }
        #[repr(C, packed(4))]
        #[derive(Clone, Copy)]
        #[allow(dead_code)]
        struct Rep {
            head: Header,
            ndr: [u8; 8],
            ret: i32,
            target: u64,
            cur: i32,
            max: i32,
        }
        let req = Req {
            head: Header::default(),
            descriptors: 1,
            src_task: task_self(),
            pad: 0,
            // MACH_MSG_TYPE_COPY_SEND, a port descriptor.
            disposition: 19 << 16,
            ndr: NDR,
            target: 0,
            size,
            mask: 0,
            flags: VM_FLAGS_ANYWHERE,
            src,
            copy: 0,
            inheritance: VM_INHERIT_NONE,
        };
        let mut rep = Rep {
            head: Header::default(),
            ndr: [0; 8],
            ret: 0,
            target: 0,
            cur: 0,
            max: 0,
        };
        call(req, 4813, 1, &mut rep)?;
        let (target, max) = (rep.target, rep.max);
        if target == 0 {
            return Err("mach_vm_remap gave no address".into());
        }
        if max & VM_PROT_WRITE == 0 {
            let _ = deallocate(target, size);
            return Err(format!(
                "mach_vm_remap: the pages may never be written (max protection {max})"
            ));
        }
        Ok(target)
    }

    /// `mach_vm_protect` (4802) of `[at, at + size)` to `protection`.
    pub fn protect(at: u64, size: u64, protection: i32) -> Result<(), String> {
        #[repr(C, packed(4))]
        #[derive(Clone, Copy)]
        struct Req {
            head: Header,
            ndr: [u8; 8],
            at: u64,
            size: u64,
            set_maximum: i32,
            protection: i32,
        }
        #[repr(C, packed(4))]
        #[derive(Clone, Copy)]
        #[allow(dead_code)]
        struct Rep {
            head: Header,
            ndr: [u8; 8],
            ret: i32,
        }
        let req = Req {
            head: Header::default(),
            ndr: NDR,
            at,
            size,
            set_maximum: 0,
            protection,
        };
        let mut rep = Rep {
            head: Header::default(),
            ndr: [0; 8],
            ret: 0,
        };
        call(req, 4802, 0, &mut rep)
    }

    /// `mach_vm_deallocate` (4801) of `[at, at + size)`.
    pub fn deallocate(at: u64, size: u64) -> Result<(), String> {
        #[repr(C, packed(4))]
        #[derive(Clone, Copy)]
        struct Req {
            head: Header,
            ndr: [u8; 8],
            at: u64,
            size: u64,
        }
        #[repr(C, packed(4))]
        #[derive(Clone, Copy)]
        #[allow(dead_code)]
        struct Rep {
            head: Header,
            ndr: [u8; 8],
            ret: i32,
        }
        let req = Req {
            head: Header::default(),
            ndr: NDR,
            at,
            size,
        };
        let mut rep = Rep {
            head: Header::default(),
            ndr: [0; 8],
            ret: 0,
        };
        call(req, 4801, 0, &mut rep)
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod mach {
    pub const VM_PROT_READ: i32 = 1;
    pub const VM_PROT_WRITE: i32 = 2;
    pub fn remap_anywhere(_: u64, _: u64) -> Result<u64, String> {
        Err("no Mach calls on this architecture".into())
    }
    pub fn protect(_: u64, _: u64, _: i32) -> Result<(), String> {
        Err("no Mach calls on this architecture".into())
    }
    pub fn deallocate(_: u64, _: u64) -> Result<(), String> {
        Err("no Mach calls on this architecture".into())
    }
}
