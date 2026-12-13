//! `ExecuteIndirect`: command signatures of one dispatch, draw, indexed
//! draw or mesh dispatch (what Mangrove makes). Each record becomes a Metal
//! draw or dispatch that reads its counts from it on the GPU
//! (`exec::indirect_on_gpu`); with a count buffer, a kernel of ours first
//! copies the records that run together and zeroes the rest. For a
//! geometry pipeline's draws, or more counted records than
//! `MANGROVE_D3D12_COUNTED_MAX`, the records and the count are read on the
//! CPU when the list replays, after the GPU has done everything before
//! (the submission drains), and become ordinary dispatches and draws.

use super::*;

/// What a signature's one command is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    Dispatch,
    Draw,
    DrawIndexed,
    DispatchMesh,
}

#[implement(ID3D12CommandSignature)]
pub struct Signature {
    pub(crate) device: ID3D12Device2,
    pub(crate) op: Op,
    pub(crate) stride: u32,
}

/// A signature for `desc`, or `None` for one this does not run (root
/// arguments or views before the command), which is reported.
pub(crate) fn signature(
    desc: &D3D12_COMMAND_SIGNATURE_DESC,
    device: ID3D12Device2,
) -> Option<Signature> {
    // SAFETY: the caller's array of this many arguments.
    let args = unsafe { slice(desc.pArgumentDescs, desc.NumArgumentDescs) };
    let [only] = args else {
        stub("command signatures of more than one argument");
        return None;
    };
    let op = match only.Type {
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH => Op::Dispatch,
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW => Op::Draw,
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED => Op::DrawIndexed,
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH => Op::DispatchMesh,
        _ => {
            stub("command signatures whose argument is not a dispatch or draw");
            return None;
        }
    };
    Some(Signature {
        device,
        op,
        stride: desc.ByteStride,
    })
}

/// The commands `signature` runs from `args` at `offset`: at most `max`,
/// or the count at `count_offset` of `count` if it is smaller. Each record
/// as its words.
pub(crate) fn records(
    signature: &Signature,
    max: u32,
    args: &ID3D12Resource,
    offset: u64,
    count: Option<&ID3D12Resource>,
    count_offset: u64,
) -> Vec<[u32; 5]> {
    let words = match signature.op {
        Op::Dispatch | Op::DispatchMesh => 3,
        Op::Draw => 4,
        Op::DrawIndexed => 5,
    };
    let read = |r: Option<&Resource>, at: u64, n: usize| -> Option<Vec<u32>> {
        let r = r?;
        if r.cpu.is_null() || at + 4 * n as u64 > r.desc.Width {
            return None;
        }
        // SAFETY: inside the buffer's shared memory, which no GPU work
        // writes now (the queue waited for what came before).
        Some(
            (0..n)
                .map(|i| unsafe {
                    r.cpu
                        .add(at as usize + 4 * i)
                        .cast::<u32>()
                        .read_unaligned()
                })
                .collect(),
        )
    };
    let mut n = max;
    if let Some(c) = count {
        n = n.min(read(resource::of(Some(c)), count_offset, 1).map_or(0, |v| v[0]));
    }
    let args = resource::of(Some(args));
    (0..u64::from(n))
        .map_while(|i| {
            let v = read(args, offset + i * u64::from(signature.stride), words)?;
            let mut out = [0u32; 5];
            out[..words].copy_from_slice(&v);
            Some(out)
        })
        .collect()
}

impl ID3D12CommandSignature_Impl for Signature_Impl {}

impl ID3D12Pageable_Impl for Signature_Impl {}

impl ID3D12DeviceChild_Impl for Signature_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Object_Impl for Signature_Impl {
    fn GetPrivateData(
        &self,
        _guid: *const windows_core::GUID,
        _pdatasize: *mut u32,
        _pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::GetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        _guid: *const windows_core::GUID,
        _datasize: u32,
        _pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateDataInterface(
        &self,
        _guid: *const windows_core::GUID,
        _pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateDataInterface");
        Err(E_NOTIMPL.into())
    }
    fn SetName(&self, _name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}
