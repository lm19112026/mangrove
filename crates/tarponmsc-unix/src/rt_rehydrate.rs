//! Rehydration: the title hands the driver a serialized acceleration structure and expects the
//! deserialized tree (the format `rt_gpubuild` writes) at the destination. The plan is computed on the
//! CPU from the serialized bytes; the GPU only copies and patches. Everything format specific lives in
//! [`SerialFormat`] so the facts from the real dumps (`rtdump2`) drop in without touching the callers.

use crate::rt::RtError;

/// What the serialized form looks like. Unknown until the real trees are read; `UNKNOWN` refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SerialFormat {
    /// Bytes of the serialized header that are not part of the tree.
    pub header_bytes: u32,
    /// Byte offset (in the destination) of the tree's root pointer word.
    pub root_word: u32,
    /// Node pointers are relative to the tree start (no fix-up needed), else absolute and rebased.
    pub relative_pointers: bool,
    /// Whether the format is known (set by the code that confirmed it on dumps).
    pub known: bool,
}

impl SerialFormat {
    pub const UNKNOWN: SerialFormat = SerialFormat {
        header_bytes: 0,
        root_word: 0,
        relative_pointers: true,
        known: false,
    };
}

/// One 32-bit word the GPU patches after the copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Patch {
    pub offset: u64,
    pub value: u32,
}

/// The work of one rehydration: copy `len` bytes from `source_skip` of the source to the destination,
/// then write the patches (offsets relative to the destination).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub source_skip: u64,
    pub len: u64,
    pub patches: Vec<Patch>,
}

/// Plans the rehydration of `serialized` into `dest_size` bytes. Refuses when the format is unknown,
/// the tree does not fit, or a pointer would need a rebase this plan cannot express.
pub fn plan(format: SerialFormat, serialized: &[u8], dest_size: u64) -> Result<Plan, RtError> {
    if !format.known {
        return Err(RtError::Unsupported(
            "serialized format not confirmed".into(),
        ));
    }
    let skip = u64::from(format.header_bytes);
    let len = (serialized.len() as u64)
        .checked_sub(skip)
        .ok_or_else(|| RtError::Unsupported("serialized source shorter than its header".into()))?;
    if len > dest_size {
        return Err(RtError::Unsupported(format!(
            "tree of {len} bytes does not fit the destination of {dest_size}"
        )));
    }
    if !format.relative_pointers {
        return Err(RtError::Unsupported(
            "absolute node pointers need a fix-up pass".into(),
        ));
    }
    Ok(Plan {
        source_skip: skip,
        len,
        patches: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const KNOWN: SerialFormat = SerialFormat {
        header_bytes: 16,
        root_word: 0,
        relative_pointers: true,
        known: true,
    };

    #[test]
    fn unknown_format_refuses() {
        assert!(plan(SerialFormat::UNKNOWN, &[0; 64], 64).is_err());
    }

    #[test]
    fn plain_copy_after_the_header() {
        let p = plan(KNOWN, &[0; 80], 64).unwrap();
        assert_eq!((p.source_skip, p.len, p.patches.len()), (16, 64, 0));
    }

    #[test]
    fn refuses_what_does_not_fit_or_is_short() {
        assert!(plan(KNOWN, &[0; 80], 63).is_err());
        assert!(plan(KNOWN, &[0; 8], 64).is_err());
    }
}
