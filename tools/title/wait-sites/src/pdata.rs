//! A PE image's functions from its exception table (`.pdata`), and the
//! direct calls to them found in its code.

use std::collections::{HashMap, HashSet};

use mangrove_pe::ImageInfo;
use mangrove_pe::layout::{self, dir};

const UNW_FLAG_CHAININFO: u8 = 0x4;
/// `IMAGE_SCN_CNT_CODE` and `IMAGE_SCN_MEM_EXECUTE`: either marks code.
const CODE_FLAGS: u32 = 0x20 | 0x2000_0000;
/// A chain longer than this is garbage.
const MAX_CHAIN: usize = 16;

/// One function as the table lists it: `[begin, end)` and the head of its
/// chain (the function it is a cold or split part of), itself if none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Function {
    pub begin: u32,
    pub end: u32,
    pub primary: u32,
}

/// The image and its function table.
pub struct Image<'a> {
    data: &'a [u8],
    info: ImageInfo,
    /// `[begin, end, unwind]`, sorted by `begin`.
    table: Vec<[u32; 3]>,
}

impl<'a> Image<'a> {
    pub fn parse(data: &'a [u8]) -> anyhow::Result<Image<'a>> {
        let info = ImageInfo::parse(data)?;
        let mut table = Vec::new();
        let dd = layout::data_directory_offset(data, dir::EXCEPTION)
            .ok_or_else(|| anyhow::anyhow!("the image has no data directories"))?;
        let (rva, size) = (
            layout::read_u32(data, dd).unwrap_or(0),
            layout::read_u32(data, dd + 4).unwrap_or(0),
        );
        if rva != 0 {
            let at = info
                .rva_to_file_offset(rva)
                .ok_or_else(|| anyhow::anyhow!("the exception table is not in the file"))?
                as usize;
            let bytes = data
                .get(at..at + size as usize)
                .ok_or_else(|| anyhow::anyhow!("the exception table is cut off"))?;
            for entry in bytes.as_chunks::<12>().0 {
                let u = |i: usize| u32::from_le_bytes(entry[i..i + 4].try_into().unwrap());
                if u(0) != 0 {
                    table.push([u(0), u(4), u(8)]);
                }
            }
        }
        table.sort_unstable();
        Ok(Image { data, info, table })
    }

    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    pub fn functions(&self) -> usize {
        self.table.len()
    }

    /// The entry holding `rva`, as an index.
    fn entry(&self, rva: u32) -> Option<usize> {
        let i = self.table.partition_point(|e| e[0] <= rva).checked_sub(1)?;
        (rva < self.table[i][1]).then_some(i)
    }

    /// The unwind info's chained entry (the function this one is a part of).
    fn chained(&self, unwind: u32) -> Option<[u32; 3]> {
        // The unwind info's rva can hold the chain's target itself on old
        // linkers (low bit set); not handled, not seen in 64-bit images.
        let at = self.info.rva_to_file_offset(unwind)? as usize;
        let head = self.data.get(at..at + 4)?;
        if head[0] >> 3 & UNW_FLAG_CHAININFO == 0 {
            return None;
        }
        let codes = usize::from(head[2]);
        let chain = at + 4 + codes.div_ceil(2) * 4;
        let e = self.data.get(chain..chain + 12)?;
        let u = |i: usize| u32::from_le_bytes(e[i..i + 4].try_into().unwrap());
        Some([u(0), u(4), u(8)])
    }

    /// The function containing `rva`, with the head of its chain.
    pub fn function_at(&self, rva: u32) -> Option<Function> {
        let e = self.table[self.entry(rva)?];
        let mut primary = e;
        for _ in 0..MAX_CHAIN {
            match self.chained(primary[2]) {
                Some(parent) => primary = parent,
                None => break,
            }
        }
        Some(Function {
            begin: e[0],
            end: e[1],
            primary: primary[0],
        })
    }

    /// For each of `targets` (function starts), the places in the code that
    /// call it directly (`call rel32`, E8) or jump to it (`jmp rel32`, E9),
    /// as (call site's rva, is a jump). Instruction boundaries are not
    /// known, so a byte that is part of another instruction can be taken for
    /// a call: the site's function is printed beside it to judge.
    pub fn direct_calls(&self, targets: &HashSet<u32>) -> HashMap<u32, Vec<(u32, bool)>> {
        let mut out: HashMap<u32, Vec<(u32, bool)>> = HashMap::new();
        for s in &self.info.sections {
            if s.characteristics & CODE_FLAGS == 0 {
                continue;
            }
            let len = s.virtual_size.min(s.file_size) as usize;
            let Some(code) = self
                .data
                .get(s.file_offset as usize..s.file_offset as usize + len)
            else {
                continue;
            };
            for (i, w) in code.windows(5).enumerate() {
                if w[0] != 0xe8 && w[0] != 0xe9 {
                    continue;
                }
                let rel = i32::from_le_bytes(w[1..5].try_into().unwrap());
                let next = i64::from(s.rva) + i as i64 + 5;
                let target = next + i64::from(rel);
                if let Ok(t) = u32::try_from(target)
                    && targets.contains(&t)
                {
                    out.entry(t)
                        .or_default()
                        .push((s.rva + i as u32, w[0] == 0xe9));
                }
            }
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mangrove_pe::builder::{CODE, DATA, PeBuilder};

    /// An image whose code is three functions and a cold part of the first:
    ///
    /// - `0x1000..0x1010` f1: calls f2 (at 0x1000), jumps to f3 (at 0x1005);
    /// - `0x1010..0x1020` f2: calls f3 (at 0x1010);
    /// - `0x1020..0x1030` f3: ret;
    /// - `0x1100..0x1110` the cold part of f1 (chained), calls f2 (at 0x1100).
    pub fn image() -> Vec<u8> {
        let mut text = vec![0xccu8; 0x200];
        let rel = |from: u32, to: u32| ((to as i64 - (from as i64 + 5)) as i32).to_le_bytes();
        let mut put_call = |at: u32, op: u8, to: u32| {
            let o = (at - 0x1000) as usize;
            text[o] = op;
            text[o + 1..o + 5].copy_from_slice(&rel(at, to));
        };
        put_call(0x1000, 0xe8, 0x1010);
        put_call(0x1005, 0xe9, 0x1020);
        put_call(0x1010, 0xe8, 0x1020);
        put_call(0x1100, 0xe8, 0x1010);
        text[0x20] = 0xc3;
        // Unwind infos at 0x3000: a plain one (no codes) at +0, a chained
        // one (no codes, chain to f1's entry) at +0x10.
        let mut unwind = vec![0u8; 0x40];
        unwind[0] = 1;
        unwind[0x10] = 1 | (UNW_FLAG_CHAININFO << 3);
        unwind[0x14..0x18].copy_from_slice(&0x1000u32.to_le_bytes());
        unwind[0x18..0x1c].copy_from_slice(&0x1010u32.to_le_bytes());
        unwind[0x1c..0x20].copy_from_slice(&0x3000u32.to_le_bytes());
        let mut pdata = Vec::new();
        for (b, e, u) in [
            (0x1000u32, 0x1010u32, 0x3000u32),
            (0x1010, 0x1020, 0x3000),
            (0x1020, 0x1030, 0x3000),
            (0x1100, 0x1110, 0x3010),
        ] {
            for v in [b, e, u] {
                pdata.extend_from_slice(&v.to_le_bytes());
            }
        }
        PeBuilder::new()
            .section(".text", 0x1000, &text, CODE)
            .section(".pdata", 0x2000, &pdata, DATA)
            .section(".rdata", 0x3000, &unwind, DATA)
            .directory(dir::EXCEPTION, 0x2000, pdata.len() as u32)
            .build()
    }

    #[test]
    fn a_rva_is_placed_in_its_function_and_a_cold_part_in_its_chain() {
        let bytes = image();
        let img = Image::parse(&bytes).unwrap();
        assert_eq!(img.functions(), 4);
        let f = |rva| img.function_at(rva);
        assert_eq!(
            f(0x1012),
            Some(Function {
                begin: 0x1010,
                end: 0x1020,
                primary: 0x1010
            })
        );
        assert_eq!(f(0x1000).unwrap().begin, 0x1000);
        assert_eq!(f(0x101f).unwrap().begin, 0x1010);
        // The cold part belongs to f1.
        assert_eq!(
            f(0x1104),
            Some(Function {
                begin: 0x1100,
                end: 0x1110,
                primary: 0x1000
            })
        );
        // Between functions and before the first: none.
        assert_eq!(f(0x1050), None);
        assert_eq!(f(0x0fff), None);
        assert_eq!(f(0x1030), None);
    }

    #[test]
    fn direct_calls_and_jumps_to_a_function_are_found() {
        let bytes = image();
        let img = Image::parse(&bytes).unwrap();
        let calls = img.direct_calls(&HashSet::from([0x1010, 0x1020]));
        let mut f2 = calls[&0x1010].clone();
        f2.sort_unstable();
        assert_eq!(f2, vec![(0x1000, false), (0x1100, false)]);
        let mut f3 = calls[&0x1020].clone();
        f3.sort_unstable();
        assert_eq!(f3, vec![(0x1005, true), (0x1010, false)]);
        assert!(!calls.contains_key(&0x1000));
    }

    #[test]
    fn an_image_without_a_table_has_no_functions() {
        let bytes = PeBuilder::new()
            .section(".text", 0x1000, &[0xc3], CODE)
            .build();
        let img = Image::parse(&bytes).unwrap();
        assert_eq!(img.functions(), 0);
        assert_eq!(img.function_at(0x1000), None);
    }
}
