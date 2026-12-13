//! Private data of objects (`ID3D12Object::SetPrivateData`,
//! `SetPrivateDataInterface`, `GetPrivateData`), kept beside them by the
//! address of the object's own state and let go when it is dropped: an
//! interface set as private data is released then, which is how a caller
//! learns that an object has ended (Mangrove's frame recorder does).

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND};
use windows_core::{GUID, IUnknown, Interface};

enum Data {
    Bytes(Vec<u8>),
    Interface(IUnknown),
}

// SAFETY: D3D12 objects are free-threaded, and so is what callers hand
// them as private data (D3D12 holds such interfaces across threads too).
unsafe impl Send for Data {}

type Store = HashMap<usize, Vec<(GUID, Data)>>;
static STORE: Mutex<Option<Store>> = Mutex::new(None);

fn put(owner: usize, guid: GUID, data: Option<Data>) {
    let old = {
        let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
        let entries = store
            .get_or_insert_with(HashMap::new)
            .entry(owner)
            .or_default();
        let old = entries
            .iter()
            .position(|(g, _)| *g == guid)
            .map(|i| entries.swap_remove(i).1);
        if let Some(d) = data {
            entries.push((guid, d));
        }
        old
    };
    // Released with the lock let go: its release may call back into us.
    drop(old);
}

/// `SetPrivateData`: `size` bytes at `data`, or none (null or 0) to remove.
///
/// # Safety
/// `guid` is valid; `data` points to `size` bytes or is null.
pub(crate) unsafe fn set(
    owner: usize,
    guid: *const GUID,
    size: u32,
    data: *const core::ffi::c_void,
) -> windows_core::Result<()> {
    // SAFETY: by the caller.
    let guid = unsafe { guid.as_ref() }
        .copied()
        .ok_or(windows_core::Error::from(E_INVALIDARG))?;
    let bytes = (!data.is_null() && size > 0).then(|| {
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) }.to_vec()
    });
    put(owner, guid, bytes.map(Data::Bytes));
    Ok(())
}

/// `SetPrivateDataInterface`: holds a reference to `unknown` (none removes).
///
/// # Safety
/// `guid` is valid.
pub(crate) unsafe fn set_interface(
    owner: usize,
    guid: *const GUID,
    unknown: Option<&IUnknown>,
) -> windows_core::Result<()> {
    // SAFETY: by the caller.
    let guid = unsafe { guid.as_ref() }
        .copied()
        .ok_or(windows_core::Error::from(E_INVALIDARG))?;
    put(owner, guid, unknown.cloned().map(Data::Interface));
    Ok(())
}

/// `GetPrivateData`: the size alone where `data` is null, else the bytes
/// (an interface as its pointer, with a reference for the caller).
///
/// # Safety
/// `guid` and `size` are valid; `data` has room for `*size` bytes or is
/// null.
pub(crate) unsafe fn get(
    owner: usize,
    guid: *const GUID,
    size: *mut u32,
    data: *mut core::ffi::c_void,
) -> windows_core::Result<()> {
    // SAFETY: by the caller.
    let (Some(guid), Some(size)) = (unsafe { guid.as_ref() }.copied(), unsafe { size.as_mut() })
    else {
        return Err(E_INVALIDARG.into());
    };
    let store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((_, found)) = store
        .as_ref()
        .and_then(|s| s.get(&owner))
        .and_then(|entries| entries.iter().find(|(g, _)| *g == guid))
    else {
        *size = 0;
        return Err(DXGI_ERROR_NOT_FOUND.into());
    };
    let need = match found {
        Data::Bytes(b) => b.len() as u32,
        Data::Interface(_) => size_of::<*mut core::ffi::c_void>() as u32,
    };
    if data.is_null() {
        *size = need;
        return Ok(());
    }
    if *size < need {
        *size = need;
        return Err(DXGI_ERROR_MORE_DATA.into());
    }
    *size = need;
    // SAFETY: by the caller, room for `need` bytes.
    unsafe {
        match found {
            Data::Bytes(b) => std::ptr::copy_nonoverlapping(b.as_ptr(), data.cast::<u8>(), b.len()),
            Data::Interface(i) => data
                .cast::<*mut core::ffi::c_void>()
                .write(i.clone().into_raw()),
        }
    }
    Ok(())
}

/// Lets go of everything `owner` holds (it is dropped).
pub(crate) fn drop_all(owner: usize) {
    let gone = STORE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|s| s.remove(&owner));
    drop(gone);
}

/// `ID3D12Object`'s private data methods for an object type of ours,
/// keyed by the address of its state (whose `Drop` calls [`drop_all`]).
macro_rules! private_data {
    () => {
        fn GetPrivateData(
            &self,
            guid: *const windows_core::GUID,
            pdatasize: *mut u32,
            pdata: *mut core::ffi::c_void,
        ) -> windows_core::Result<()> {
            // SAFETY: the caller's arguments, as D3D12 takes them.
            unsafe {
                crate::private::get(std::ptr::from_ref(&**self) as usize, guid, pdatasize, pdata)
            }
        }
        fn SetPrivateData(
            &self,
            guid: *const windows_core::GUID,
            datasize: u32,
            pdata: *const core::ffi::c_void,
        ) -> windows_core::Result<()> {
            // SAFETY: as above.
            unsafe {
                crate::private::set(std::ptr::from_ref(&**self) as usize, guid, datasize, pdata)
            }
        }
        fn SetPrivateDataInterface(
            &self,
            guid: *const windows_core::GUID,
            pdata: windows_core::Ref<windows_core::IUnknown>,
        ) -> windows_core::Result<()> {
            // SAFETY: as above.
            unsafe {
                crate::private::set_interface(
                    std::ptr::from_ref(&**self) as usize,
                    guid,
                    pdata.as_ref(),
                )
            }
        }
    };
}
pub(crate) use private_data;
