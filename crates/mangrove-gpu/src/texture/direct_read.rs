//! Copies tracked texture spans to owned scratch memory under Wine.
//! A fault on the source returns to the mapped-read path.

use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_GUARD_PAGE, EXCEPTION_IN_PAGE_ERROR,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};

std::arch::global_asm!(
    r#"
    .text
    .globl mangrove_texture_direct_read
    .def mangrove_texture_direct_read; .scl 2; .type 32; .endef
    .p2align 4
# Win64 leaf function. RCX is the destination, RDX the source, R8 the size.
# The fault handler can redirect a source read to the failure return because
# the function leaves the stack pointer and nonvolatile registers alone.
mangrove_texture_direct_read:
    cmpq $64, %r8
    jb .Ltail
.Lcopy:
    movdqu 0(%rdx), %xmm0
    movdqu 16(%rdx), %xmm1
    movdqu 32(%rdx), %xmm2
    movdqu 48(%rdx), %xmm3
    movdqu %xmm0, 0(%rcx)
    movdqu %xmm1, 16(%rcx)
    movdqu %xmm2, 32(%rcx)
    movdqu %xmm3, 48(%rcx)
    addq $64, %rdx
    addq $64, %rcx
    subq $64, %r8
    cmpq $64, %r8
    jae .Lcopy
.Ltail:
    testq %r8, %r8
    jz .Ldone
.Lbyte:
    movb (%rdx), %r9b
    movb %r9b, (%rcx)
    incq %rdx
    incq %rcx
    decq %r8
    jnz .Lbyte
.Ldone:
    movl $1, %eax
    retq
    .globl mangrove_texture_direct_read_failed
mangrove_texture_direct_read_failed:
    xorl %eax, %eax
    retq
"#,
    options(att_syntax)
);

unsafe extern "system" {
    fn mangrove_texture_direct_read(dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    // Recovery address in the same leaf function, entered only by the handler.
    fn mangrove_texture_direct_read_failed();
}

fn installed() -> bool {
    static INSTALLED: OnceLock<bool> = OnceLock::new();
    *INSTALLED.get_or_init(|| {
        // SAFETY: the handler only recovers reads that fault in this leaf function.
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(on_read_fault)) };
        !handler.is_null()
    })
}

unsafe extern "system" fn on_read_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: Windows passes live exception and context records.
    let record = unsafe { &*(*info).ExceptionRecord };
    let at = record.ExceptionAddress as usize;
    let start = mangrove_texture_direct_read as *const () as usize;
    let failed = mangrove_texture_direct_read_failed as *const () as usize;
    if !(start..failed).contains(&at)
        || !matches!(
            record.ExceptionCode,
            EXCEPTION_ACCESS_VIOLATION | EXCEPTION_IN_PAGE_ERROR | EXCEPTION_GUARD_PAGE
        )
        || record.NumberParameters < 2
        || record.ExceptionInformation[0] != 0
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the faulting leaf function still has its entry stack pointer.
    unsafe { (*(*info).ContextRecord).Rip = failed as u64 };
    EXCEPTION_CONTINUE_EXECUTION
}

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if !crate::switch::on("MANGROVE_TEXTURE_DIRECT_READ") || !crate::under_wine() {
            return false;
        }
        if !installed() {
            tracing::warn!(
                "could not install texture read recovery (MANGROVE_TEXTURE_DIRECT_READ)"
            );
            return false;
        }
        tracing::info!("tracked textures use guarded direct reads (MANGROVE_TEXTURE_DIRECT_READ)");
        true
    })
}

const MIN_BYTES: usize = 64 << 10;

pub(super) fn copy(dst: &mut [u8], src: *const u8) {
    let use_direct = dst.len() >= MIN_BYTES && enabled();
    #[cfg(feature = "diagnostics")]
    let use_direct = use_direct && crate::copystat::mode() == 0;
    copy_with_fallback(dst, src, use_direct);
}

/// `dst.len()` bytes from `src` read in place, a fault on the source caught
/// (false then, `dst` partly written): records mode's reads of the title's
/// view records (`crate::host::read_into_direct`). False where the handler
/// could not be installed.
pub(crate) fn read_in_place(dst: &mut [u8], src: *const u8) -> bool {
    installed() && guarded_copy(dst, src)
}

fn copy_with_fallback(dst: &mut [u8], src: *const u8, use_direct: bool) {
    if !use_direct || !try_copy(dst, src) {
        // On a fault the mapped read replaces the whole destination, including
        // any bytes written before the fault.
        crate::host::copy_tracked_texture(dst, src);
    }
}

fn try_copy(dst: &mut [u8], src: *const u8) -> bool {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let copied = guarded_copy(dst, src);
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::TextureDirectReads, 1);
        if !copied {
            add(C::TextureDirectFailures, 1);
        }
        add(C::TextureDirectUs, started.elapsed().as_micros() as u64);
    }
    copied
}

fn guarded_copy(dst: &mut [u8], src: *const u8) -> bool {
    // SAFETY: scratch and title memory are disjoint. The installed handler
    // recovers source read faults, and the function writes only within dst.
    unsafe { mangrove_texture_direct_read(dst.as_mut_ptr(), src, dst.len()) != 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualProtect,
    };

    #[test]
    fn direct_texture_read_copies_unaligned_data_and_recovers_source_faults() {
        const PAGE: usize = crate::watch::PAGE;
        const SIZE: usize = MIN_BYTES + PAGE;
        assert!(installed());
        // SAFETY: allocate fresh memory for this test.
        let source = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!source.is_null());
        // SAFETY: the entire allocation is writable.
        unsafe {
            source.write_bytes(0x35, MIN_BYTES);
            source.add(MIN_BYTES).write_bytes(0x78, PAGE);
        }
        let mut dst = vec![0xee; SIZE];
        assert!(guarded_copy(&mut dst[1..SIZE - 3], source.wrapping_add(1)));
        assert_eq!((dst[0], dst[SIZE - 3]), (0xee, 0xee));
        assert!(dst[1..MIN_BYTES].iter().all(|&byte| byte == 0x35));
        assert!(dst[MIN_BYTES..SIZE - 3].iter().all(|&byte| byte == 0x78));

        for protection in [PAGE_READWRITE | PAGE_GUARD, PAGE_NOACCESS] {
            let mut previous = 0;
            // SAFETY: protect the last page of our allocation.
            let protected = unsafe {
                VirtualProtect(
                    source.add(MIN_BYTES).cast(),
                    PAGE,
                    protection,
                    &mut previous,
                )
            };
            assert_ne!(protected, 0);
            assert!(!guarded_copy(&mut dst, source));
            assert!(guarded_copy(&mut dst[..MIN_BYTES], source));
        }
        dst.fill(0xee);
        let fallbacks = crate::host::copy_mapped_fallbacks();
        copy_with_fallback(&mut dst, source, true);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fallbacks + 1);
        assert!(dst[..MIN_BYTES].iter().all(|&byte| byte == 0x35));
        assert!(dst[MIN_BYTES..].iter().all(|&byte| byte == 0));
        // SAFETY: release the allocation from VirtualAlloc.
        assert_ne!(unsafe { VirtualFree(source.cast(), 0, MEM_RELEASE) }, 0);
    }
}
