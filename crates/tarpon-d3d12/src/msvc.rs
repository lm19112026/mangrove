//! MSVC's convention for a COM method that returns a structure: the caller
//! passes a buffer after `this` and, after the call, reads the structure
//! through the pointer the method returns in RAX (`mov rax, [rax]`), not
//! through its own buffer. `windows` implements such methods (a descriptor
//! heap's `GetCPUDescriptorHandleForHeapStart`, a resource's `GetDesc` ...)
//! as functions that fill the buffer and return nothing, which our own
//! callers (`windows` too) read right, and which an MSVC-built caller reads
//! as whatever RAX held: AMD's FidelityFX upscaler for D3D12 took the first
//! word of a descriptor heap's memory (0) for its start and wrote its views
//! at 0x18 and 0x28. Each object handed out gets a copy of its method table
//! where those methods return the buffer as MSVC's do (`fit`).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{GUID, Interface};

/// A method with the buffer after `this` and at most four arguments after
/// it (the rest are read from where the caller would pass them and not
/// used).
type Raw = unsafe extern "system" fn(*mut c_void, *mut c_void, usize, usize, usize, usize);

/// One method made to return its buffer: the original, set before the
/// shim is installed, and the shim.
struct Returning {
    original: OnceLock<usize>,
    shim: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        usize,
        usize,
        usize,
        usize,
    ) -> *mut c_void,
}

macro_rules! returning {
    ($($name:ident),* $(,)?) => {$(
        #[allow(non_snake_case)]
        mod $name {
            use super::*;
            pub(super) static IT: Returning = Returning { original: OnceLock::new(), shim };
            unsafe extern "system" fn shim(
                this: *mut c_void,
                out: *mut c_void,
                a: usize,
                b: usize,
                c: usize,
                d: usize,
            ) -> *mut c_void {
                let original = *IT.original.get().expect("set before the shim is installed");
                // SAFETY: the method the table had in this slot, with the
                // caller's arguments as they came.
                unsafe {
                    let f: Raw = std::mem::transmute::<usize, Raw>(original);
                    f(this, out, a, b, c, d);
                }
                out
            }
        }
    )*};
}

returning!(
    heap_desc,
    heap_cpu,
    heap_gpu,
    resource_desc,
    queue_desc,
    memheap_desc,
    device_allocation,
    device_heap_properties,
    device_luid,
);

/// A method table copied once per interface, its struct-returning slots
/// replaced: the original table's address and the copy's.
struct Table {
    made: OnceLock<(usize, usize)>,
}

static HEAP: Table = Table {
    made: OnceLock::new(),
};
static RESOURCE: Table = Table {
    made: OnceLock::new(),
};
static QUEUE: Table = Table {
    made: OnceLock::new(),
};
static MEMHEAP: Table = Table {
    made: OnceLock::new(),
};
static DEVICE: Table = Table {
    made: OnceLock::new(),
};

macro_rules! slot {
    ($vtbl:ty, $($field:tt)+) => {
        std::mem::offset_of!($vtbl, $($field)+) / size_of::<usize>()
    };
}

/// Puts the copy of `object`'s method table (`len` slots) with `slots`
/// returning their buffers in place of its table, the copy made from the
/// first object's table. An object whose table is neither (not one of
/// ours) is left alone.
///
/// # Safety
/// `object` is a live interface pointer whose table has `len` slots.
unsafe fn install(
    object: *mut c_void,
    table: &Table,
    len: usize,
    slots: &[(usize, &'static Returning)],
) {
    if object.is_null() {
        return;
    }
    // SAFETY: an interface pointer points at its table's address.
    let at = unsafe { &*object.cast::<AtomicPtr<usize>>() };
    let current = at.load(Ordering::Acquire) as usize;
    let &(original, copy) = table.made.get_or_init(|| {
        // SAFETY: the table has `len` slots, read once and kept.
        let mut entries: Vec<usize> =
            unsafe { std::slice::from_raw_parts(current as *const usize, len) }.to_vec();
        for &(i, r) in slots {
            let _ = r.original.set(entries[i]);
            entries[i] = r.shim as usize;
        }
        (
            current,
            Box::leak(entries.into_boxed_slice()).as_ptr() as usize,
        )
    });
    if current == original {
        at.store(copy as *mut usize, Ordering::Release);
    }
}

/// Gives `object`, handed out as the interface `iid`, the method table
/// whose struct-returning methods return their buffer as MSVC's do.
pub(crate) fn fit(object: *mut c_void, iid: &GUID) {
    let words = |bytes: usize| bytes / size_of::<usize>();
    // SAFETY: each arm's object is of the type its interface names (our
    // objects implement one interface each, whose table the pointer
    // points to), with that table's slots.
    unsafe {
        if *iid == ID3D12DescriptorHeap::IID {
            install(
                object,
                &HEAP,
                words(size_of::<ID3D12DescriptorHeap_Vtbl>()),
                &[
                    (slot!(ID3D12DescriptorHeap_Vtbl, GetDesc), &heap_desc::IT),
                    (
                        slot!(
                            ID3D12DescriptorHeap_Vtbl,
                            GetCPUDescriptorHandleForHeapStart
                        ),
                        &heap_cpu::IT,
                    ),
                    (
                        slot!(
                            ID3D12DescriptorHeap_Vtbl,
                            GetGPUDescriptorHandleForHeapStart
                        ),
                        &heap_gpu::IT,
                    ),
                ],
            );
        } else if *iid == ID3D12Resource::IID {
            install(
                object,
                &RESOURCE,
                words(size_of::<ID3D12Resource_Vtbl>()),
                &[(slot!(ID3D12Resource_Vtbl, GetDesc), &resource_desc::IT)],
            );
        } else if *iid == ID3D12CommandQueue::IID {
            install(
                object,
                &QUEUE,
                words(size_of::<ID3D12CommandQueue_Vtbl>()),
                &[(slot!(ID3D12CommandQueue_Vtbl, GetDesc), &queue_desc::IT)],
            );
        } else if *iid == ID3D12Heap::IID {
            install(
                object,
                &MEMHEAP,
                words(size_of::<ID3D12Heap_Vtbl>()),
                &[(slot!(ID3D12Heap_Vtbl, GetDesc), &memheap_desc::IT)],
            );
        } else if [
            ID3D12Device::IID,
            ID3D12Device1::IID,
            ID3D12Device2::IID,
            ID3D12Device3::IID,
        ]
        .contains(iid)
        {
            // The device implements `ID3D12Device3`: its table has that
            // many slots whichever of them it is handed out as.
            install(
                object,
                &DEVICE,
                words(size_of::<ID3D12Device3_Vtbl>()),
                &[
                    (
                        slot!(
                            ID3D12Device3_Vtbl,
                            base__.base__.base__.GetResourceAllocationInfo
                        ),
                        &device_allocation::IT,
                    ),
                    (
                        slot!(
                            ID3D12Device3_Vtbl,
                            base__.base__.base__.GetCustomHeapProperties
                        ),
                        &device_heap_properties::IT,
                    ),
                    (
                        slot!(ID3D12Device3_Vtbl, base__.base__.base__.GetAdapterLuid),
                        &device_luid::IT,
                    ),
                ],
            );
        }
    }
}
