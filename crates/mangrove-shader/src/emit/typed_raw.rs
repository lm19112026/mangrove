//! Typed buffer views read and written as raw views
//! (`MANGROVE_TYPED_AS_RAW=1`, off by default): the host makes a title's
//! typed buffer view (`Buffer<T>`, `RWBuffer<T>`) as a raw view of the same
//! bytes and says in the view-stride table how they are laid out, and the
//! translated shader converts the elements itself (`lower::typed_raw`).
//! A host whose typed views need a texture buffer cannot make one of every
//! buffer (Metal makes none of a sparse buffer); a raw view it can.
//!
//! The view-stride word of such a view (`t`[`super::VIEW_STRIDES`]):
//!
//! | bits | |
//! |---|---|
//! | 0-13 | the element's size in bytes ([`VIEW_RAW_STRIDE_BITS`]) |
//! | 14-17 | phase: bytes from the raw view's start to element 0 |
//! | 18-19 | tail: bytes of the raw view's last dword past the view's end |
//! | 20-23 | layout ([`layout`]) |
//! | 24-26 | numeric ([`numeric`]) |
//! | 29 | [`VIEW_TYPED_RAW`] |
//! | 30, 31 | [`super::VIEW_SIGNED`], [`super::VIEW_INTEGER`], as without the switch |
//!
//! There is no element count: element `i` lies in the view iff `i <`
//! [`TYPED_RAW_ELEMENTS`] and `phase + (i + 1) * size <= length - tail`,
//! `length` the raw view's own (`bufferGetDimensions`).

/// The view-stride word's bit for a typed view the host made raw.
pub const VIEW_TYPED_RAW: u32 = 1 << 29;
/// The stride in a view-stride word with the switch on (any buffer view).
pub const VIEW_RAW_STRIDE_BITS: u32 = 0x3FFF;
/// Where the phase lies in the word (4 bits).
pub const VIEW_RAW_PHASE_SHIFT: u32 = 14;
/// Where the tail lies in the word (2 bits).
pub const VIEW_RAW_TAIL_SHIFT: u32 = 18;
/// Where the layout lies in the word (4 bits).
pub const VIEW_RAW_LAYOUT_SHIFT: u32 = 20;
/// Where the numeric kind lies in the word (3 bits).
pub const VIEW_RAW_NUMERIC_SHIFT: u32 = 24;
/// Elements a typed buffer view has at most (D3D12's limit, 2^27): an
/// index from there on is out of bounds whatever the view's length.
pub const TYPED_RAW_ELEMENTS: u32 = 1 << 27;

/// How an element's channels lie in its bytes, lowest bits first.
pub mod layout {
    /// 8-bit channels: `X8 + (channels - 1)`.
    pub const X8: u32 = 0;
    /// 16-bit channels: `X16 + (channels - 1)`.
    pub const X16: u32 = 4;
    /// 32-bit channels: `X32 + (channels - 1)`.
    pub const X32: u32 = 8;
    /// R10G10B10A2: 10, 10, 10 and 2 bits.
    pub const R10G10B10A2: u32 = 12;
    /// R11G11B10: 11, 11 and 10 bits.
    pub const R11G11B10: u32 = 13;
    /// B8G8R8A8: blue in the lowest byte.
    pub const B8G8R8A8: u32 = 14;
}

/// How a channel's bits are a number.
pub mod numeric {
    pub const UINT: u32 = 0;
    pub const SINT: u32 = 1;
    pub const UNORM: u32 = 2;
    pub const SNORM: u32 = 3;
    pub const FLOAT: u32 = 4;
}

/// Whether typed buffer views are read and written as raw views
/// (`MANGROVE_TYPED_AS_RAW=1`, off by default). The translation differs, so
/// the shader cache keys on it (`mangrove-gpu`'s does), and the host must
/// make the views to match ([`typed_raw_view`]).
pub fn typed_as_raw() -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_TYPED_AS_RAW.with(|c| c.get()) {
        return enabled;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_TYPED_AS_RAW").is_some_and(|v| v == "1"))
}

#[cfg(test)]
std::thread_local! {
    static TEST_TYPED_AS_RAW: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with [`typed_as_raw`] as `enabled` on this thread.
#[cfg(test)]
pub(crate) fn with_typed_as_raw<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_TYPED_AS_RAW.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(TEST_TYPED_AS_RAW.with(|c| c.replace(Some(enabled))));
    f()
}

/// A typed buffer format as the translated shader converts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypedRawFormat {
    /// Bytes an element.
    pub element: u32,
    /// [`layout`].
    pub layout: u32,
    /// [`numeric`].
    pub numeric: u32,
}

impl TypedRawFormat {
    /// Each channel's width in bits, lowest bits first, in the order the
    /// bytes hold them (blue first for B8G8R8A8).
    pub fn widths(&self) -> &'static [u32] {
        match self.layout {
            layout::R10G10B10A2 => &[10, 10, 10, 2],
            layout::R11G11B10 => &[11, 11, 10],
            layout::B8G8R8A8 => &[8, 8, 8, 8],
            l => {
                const W: [[u32; 4]; 3] = [[8; 4], [16; 4], [32; 4]];
                &W[(l >> 2) as usize][..=(l & 3) as usize]
            }
        }
    }

    /// The bytes an element's fields must start on a multiple of in the
    /// raw view: a field is read from the dword that holds it whole.
    pub fn alignment(&self) -> u64 {
        match self.element {
            1 => 1,
            2 => 2,
            _ => 4,
        }
    }
}

/// The DXGI format `dxgi` (its number) as a typed buffer format the
/// translated shader converts; `None` for any other (sRGB, depth, block
/// and video formats, A8, the 5/6-bit ones).
pub fn typed_raw_format(dxgi: u32) -> Option<TypedRawFormat> {
    use layout::*;
    use numeric::*;
    let (layout, numeric) = match dxgi {
        2 => (X32 + 3, FLOAT),
        3 => (X32 + 3, UINT),
        4 => (X32 + 3, SINT),
        6 => (X32 + 2, FLOAT),
        7 => (X32 + 2, UINT),
        8 => (X32 + 2, SINT),
        10 => (X16 + 3, FLOAT),
        11 => (X16 + 3, UNORM),
        12 => (X16 + 3, UINT),
        13 => (X16 + 3, SNORM),
        14 => (X16 + 3, SINT),
        16 => (X32 + 1, FLOAT),
        17 => (X32 + 1, UINT),
        18 => (X32 + 1, SINT),
        24 => (R10G10B10A2, UNORM),
        25 => (R10G10B10A2, UINT),
        26 => (R11G11B10, FLOAT),
        28 => (X8 + 3, UNORM),
        30 => (X8 + 3, UINT),
        31 => (X8 + 3, SNORM),
        32 => (X8 + 3, SINT),
        34 => (X16 + 1, FLOAT),
        35 => (X16 + 1, UNORM),
        36 => (X16 + 1, UINT),
        37 => (X16 + 1, SNORM),
        38 => (X16 + 1, SINT),
        41 => (X32, FLOAT),
        42 => (X32, UINT),
        43 => (X32, SINT),
        49 => (X8 + 1, UNORM),
        50 => (X8 + 1, UINT),
        51 => (X8 + 1, SNORM),
        52 => (X8 + 1, SINT),
        54 => (X16, FLOAT),
        56 => (X16, UNORM),
        57 => (X16, UINT),
        58 => (X16, SNORM),
        59 => (X16, SINT),
        61 => (X8, UNORM),
        62 => (X8, UINT),
        63 => (X8, SNORM),
        64 => (X8, SINT),
        87 => (B8G8R8A8, UNORM),
        _ => return None,
    };
    let element = match layout {
        R10G10B10A2 | R11G11B10 | B8G8R8A8 => 4,
        l => ((l & 3) + 1) << (l >> 2),
    };
    Some(TypedRawFormat {
        element,
        layout,
        numeric,
    })
}

/// A typed buffer view as the host makes it raw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypedRawView {
    /// Where the raw view starts: the view's start rounded down to `align`.
    pub start: u64,
    /// Its bytes: up to the view's end rounded up to a dword.
    pub len: u64,
    /// The view-stride word's bits beside the stride and the integer bits:
    /// [`VIEW_TYPED_RAW`], phase, tail, layout and numeric.
    pub bits: u32,
}

/// The raw view that serves a typed buffer view of `count` elements in the
/// DXGI format `dxgi` whose first element is at byte `start` (an address,
/// or an offset in a buffer: where the raw view may start must be a
/// multiple of `align` there, 4 or 16), and the word's bits. `None` for a
/// format the shader does not convert ([`typed_raw_format`]), an element
/// off its alignment, or a view of more than 4 GiB.
pub fn typed_raw_view(dxgi: u32, start: u64, count: u32, align: u64) -> Option<TypedRawView> {
    debug_assert!(matches!(align, 4 | 16), "raw views start on 4 or 16 bytes");
    let f = typed_raw_format(dxgi)?;
    if !start.is_multiple_of(f.alignment()) {
        return None;
    }
    let first = start & !(align - 1);
    let end = start.checked_add(u64::from(count) * u64::from(f.element))?;
    let raw_end = end.checked_add(3)? & !3;
    let (phase, tail) = ((start - first) as u32, (raw_end - end) as u32);
    let len = raw_end - first;
    if len > u64::from(u32::MAX - 3) {
        return None;
    }
    Some(TypedRawView {
        start: first,
        len,
        bits: VIEW_TYPED_RAW
            | phase << VIEW_RAW_PHASE_SHIFT
            | tail << VIEW_RAW_TAIL_SHIFT
            | f.layout << VIEW_RAW_LAYOUT_SHIFT
            | f.numeric << VIEW_RAW_NUMERIC_SHIFT,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_have_their_sizes_and_channels() {
        // (DXGI number, bytes, channels' bits)
        let cases: [(u32, u32, &[u32]); 12] = [
            (2, 16, &[32; 4]),
            (7, 12, &[32; 3]),
            (12, 8, &[16; 4]),
            (17, 8, &[32; 2]),
            (24, 4, &[10, 10, 10, 2]),
            (26, 4, &[11, 11, 10]),
            (28, 4, &[8; 4]),
            (36, 4, &[16; 2]),
            (42, 4, &[32]),
            (50, 2, &[8; 2]),
            (57, 2, &[16]),
            (62, 1, &[8]),
        ];
        for (dxgi, bytes, widths) in cases {
            let f = typed_raw_format(dxgi).unwrap_or_else(|| panic!("format {dxgi}"));
            assert_eq!((f.element, f.widths()), (bytes, widths), "format {dxgi}");
            assert_eq!(f.widths().iter().sum::<u32>(), 8 * bytes, "format {dxgi}");
        }
        for dxgi in [0, 1, 5, 9, 29, 39, 40, 45, 55, 65, 85, 91, 200] {
            assert_eq!(typed_raw_format(dxgi), None, "format {dxgi}");
        }
    }

    #[test]
    fn a_raw_view_covers_the_typed_view_from_a_boundary_to_a_whole_dword() {
        let field = |v: &TypedRawView, shift: u32, bits: u32| v.bits >> shift & ((1 << bits) - 1);
        // R16_UINT, 5 elements from byte 0x1006: dwords 0x1004..0x1010.
        let v = typed_raw_view(57, 0x1006, 5, 4).expect("R16_UINT");
        assert_eq!((v.start, v.len), (0x1004, 12));
        assert_eq!(field(&v, VIEW_RAW_PHASE_SHIFT, 4), 2);
        assert_eq!(field(&v, VIEW_RAW_TAIL_SHIFT, 2), 0);
        assert_eq!(field(&v, VIEW_RAW_LAYOUT_SHIFT, 4), layout::X16);
        assert_eq!(field(&v, VIEW_RAW_NUMERIC_SHIFT, 3), numeric::UINT);
        assert_ne!(v.bits & VIEW_TYPED_RAW, 0);
        assert_eq!(
            v.bits & (VIEW_RAW_STRIDE_BITS | 3 << 30),
            0,
            "the stride and integer bits are the host's"
        );
        // The same where raw views start on 16 bytes.
        let v = typed_raw_view(57, 0x1006, 5, 16).expect("R16_UINT");
        assert_eq!((v.start, v.len), (0x1000, 16));
        assert_eq!(field(&v, VIEW_RAW_PHASE_SHIFT, 4), 6);
        // R8_UNORM, 3 elements from byte 5: one byte of tail.
        let v = typed_raw_view(61, 5, 3, 4).expect("R8_UNORM");
        assert_eq!((v.start, v.len), (4, 4));
        assert_eq!(field(&v, VIEW_RAW_PHASE_SHIFT, 4), 1);
        assert_eq!(field(&v, VIEW_RAW_TAIL_SHIFT, 2), 0);
        let v = typed_raw_view(61, 4, 3, 4).expect("R8_UNORM");
        assert_eq!(field(&v, VIEW_RAW_TAIL_SHIFT, 2), 1);
        // R32G32B32_FLOAT, 2 elements: 24 bytes, no phase on a dword.
        let v = typed_raw_view(6, 0x20, 2, 4).expect("R32G32B32_FLOAT");
        assert_eq!((v.start, v.len), (0x20, 24));
        // Off its alignment, or no format the shader converts.
        assert_eq!(typed_raw_view(57, 0x1001, 5, 4), None);
        assert_eq!(typed_raw_view(42, 0x1002, 5, 4), None);
        assert_eq!(typed_raw_view(29, 0x1000, 5, 4), None);
        // An empty view is an empty raw view.
        let v = typed_raw_view(42, 0x1000, 0, 4).expect("R32_UINT");
        assert_eq!(v.len, 0);
    }

    #[test]
    fn the_switch_is_off_unless_asked() {
        assert!(with_typed_as_raw(true, typed_as_raw));
        assert!(!with_typed_as_raw(false, typed_as_raw));
    }
}
