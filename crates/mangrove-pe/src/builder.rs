//! Synthetic PE32+ images for tests: sections with given bytes at given
//! RVAs, optional data directories, nothing else. No title data is needed to
//! test code that reads or patches an image.

use crate::MACHINE_AMD64;
use crate::layout;

/// Section characteristics: code, executable, readable.
pub const CODE: u32 = 0x6000_0020;
/// Section characteristics: initialised data, readable.
pub const DATA: u32 = 0x4000_0040;

const FILE_ALIGN: usize = 0x200;
const SECTION_ALIGN: u32 = 0x1000;

#[derive(Clone, Debug)]
struct Section {
    name: String,
    rva: u32,
    data: Vec<u8>,
    characteristics: u32,
}

/// Builds an image; see the module.
#[derive(Clone, Debug)]
pub struct PeBuilder {
    image_base: u64,
    entry_rva: u32,
    sections: Vec<Section>,
    directories: [(u32, u32); 16],
}

impl Default for PeBuilder {
    fn default() -> Self {
        PeBuilder {
            image_base: 0x1_4000_0000,
            entry_rva: 0,
            sections: Vec::new(),
            directories: [(0, 0); 16],
        }
    }
}

impl PeBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// A section of `name` (at most 8 bytes) at `rva` (a multiple of 0x1000)
    /// holding `data`; at most six sections fit the headers.
    pub fn section(mut self, name: &str, rva: u32, data: &[u8], characteristics: u32) -> Self {
        assert!(name.len() <= 8 && rva.is_multiple_of(SECTION_ALIGN));
        assert!(self.sections.len() < 6);
        self.sections.push(Section {
            name: name.to_owned(),
            rva,
            data: data.to_vec(),
            characteristics,
        });
        self
    }

    /// Data directory `index` (see `layout::dir`).
    pub fn directory(mut self, index: usize, rva: u32, size: u32) -> Self {
        self.directories[index] = (rva, size);
        self
    }

    pub fn entry(mut self, rva: u32) -> Self {
        self.entry_rva = rva;
        self
    }

    /// The file's bytes.
    pub fn build(&self) -> Vec<u8> {
        let mut d = vec![0u8; FILE_ALIGN];
        d[..2].copy_from_slice(b"MZ");
        d[layout::DOS_E_LFANEW..layout::DOS_E_LFANEW + 4].copy_from_slice(&0x40u32.to_le_bytes());
        d[0x40..0x44].copy_from_slice(b"PE\0\0");
        d[0x44..0x46].copy_from_slice(&MACHINE_AMD64.to_le_bytes());
        d[0x46..0x48].copy_from_slice(&(self.sections.len() as u16).to_le_bytes());
        d[0x54..0x56].copy_from_slice(&240u16.to_le_bytes());
        // Executable image, large address aware.
        d[0x56..0x58].copy_from_slice(&0x0022u16.to_le_bytes());
        let opt = 0x58;
        d[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes());
        d[opt + 16..opt + 20].copy_from_slice(&self.entry_rva.to_le_bytes());
        d[opt + 24..opt + 32].copy_from_slice(&self.image_base.to_le_bytes());
        d[opt + 32..opt + 36].copy_from_slice(&SECTION_ALIGN.to_le_bytes());
        d[opt + 36..opt + 40].copy_from_slice(&(FILE_ALIGN as u32).to_le_bytes());
        let end = self
            .sections
            .iter()
            .map(|s| s.rva + s.data.len().max(1) as u32)
            .max()
            .unwrap_or(SECTION_ALIGN);
        let size_of_image = end.div_ceil(SECTION_ALIGN) * SECTION_ALIGN;
        d[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        d[opt + 60..opt + 64].copy_from_slice(&(FILE_ALIGN as u32).to_le_bytes());
        let count = opt + layout::OPT_NUMBER_OF_RVA_AND_SIZES;
        d[count..count + 4].copy_from_slice(&16u32.to_le_bytes());
        for (i, (rva, size)) in self.directories.iter().enumerate() {
            let at = opt + layout::OPT_DATA_DIRECTORY + i * layout::DATA_DIRECTORY_SIZE;
            d[at..at + 4].copy_from_slice(&rva.to_le_bytes());
            d[at + 4..at + 8].copy_from_slice(&size.to_le_bytes());
        }
        for (i, s) in self.sections.iter().enumerate() {
            let h = opt + 240 + i * 40;
            let raw = s.data.len().div_ceil(FILE_ALIGN) * FILE_ALIGN;
            let at = d.len();
            d[h..h + s.name.len()].copy_from_slice(s.name.as_bytes());
            d[h + 8..h + 12].copy_from_slice(&(s.data.len() as u32).to_le_bytes());
            d[h + 12..h + 16].copy_from_slice(&s.rva.to_le_bytes());
            d[h + 16..h + 20].copy_from_slice(&(raw as u32).to_le_bytes());
            d[h + 20..h + 24].copy_from_slice(&(at as u32).to_le_bytes());
            d[h + 36..h + 40].copy_from_slice(&s.characteristics.to_le_bytes());
            d.extend_from_slice(&s.data);
            d.resize(at + raw, 0);
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageInfo;

    #[test]
    fn a_built_image_parses_and_maps_its_sections() {
        let bytes = PeBuilder::new()
            .section(".text", 0x1000, &[0x90, 0xc3], CODE)
            .section(".pdata", 0x2000, &[1, 2, 3, 4], DATA)
            .directory(layout::dir::EXCEPTION, 0x2000, 4)
            .entry(0x1000)
            .build();
        let info = ImageInfo::parse(&bytes).unwrap();
        assert_eq!(info.sections.len(), 2);
        assert_eq!(info.entry_rva, 0x1000);
        assert!(info.has_exception_table);
        assert_eq!(info.size_of_image, 0x3000);
        let at = info.rva_to_file_offset(0x1001).unwrap() as usize;
        assert_eq!(bytes[at], 0xc3);
        assert_eq!(info.rva_to_file_offset(0x1002), None, "past the data");
    }
}
