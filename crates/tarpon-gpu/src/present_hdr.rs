//! HDR presentation: `TARPON_PRESENT_HDR=off|auto|pq` (off by default).
//!
//! **Off** (as before): the title is told its display is SDR
//! (`XDisplayTryEnableHdrMode` answers Disabled, 0 to 100 nits). It
//! tone-maps for 100 nits and presents an 8-bit BT.709 picture, which is
//! shown on a layer tagged sRGB.
//!
//! **`pq`**: the title is told HDR is on, with the display's luminance
//! (`TARPON_PRESENT_HDR_NITS=<peak>,<full frame>[,<min>]`; by default the
//! MacBook Pro's Liquid Retina XDR: 1600 nits peak, 1000 nits full frame,
//! 0 black). It then renders HDR10, as on a console with an HDR TV: a
//! 10-bit plane in BT.2020 primaries with the PQ (SMPTE ST 2084) curve, with
//! an SDR copy for game DVR beside it. The HDR plane is shown as it is: the
//! swap chain takes the plane's colour space (`SetColorSpace1`), so the layer
//! is RGB10A2, tagged ITU-R BT.2100 PQ, with extended dynamic range on, and
//! macOS maps the absolute luminance onto the display. Nothing of ours
//! changes its tones or its gamut.
//!
//! **`auto`**: `pq` when the main display has EDR headroom
//! (`maximumPotentialExtendedDynamicRangeColorComponentValue` above 1),
//! else off. `edr` is taken as `pq` (a PQ layer always has EDR on).

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, Ordering};

/// How the title's picture reaches the display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The title renders SDR (8-bit, BT.709), shown tagged sRGB.
    Off,
    /// The title renders HDR10, shown on a PQ layer with EDR.
    Pq,
}

/// What `TARPON_PRESENT_HDR` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    Off,
    Auto,
    Pq,
}

/// `DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709`: sRGB-like SDR.
pub const SPACE_SDR: i32 = 0;
/// `DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709`: scRGB, linear.
pub const SPACE_SCRGB: i32 = 1;
/// `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`: HDR10.
pub const SPACE_HDR10: i32 = 12;
/// No colour space was read for the shown plane.
pub const SPACE_UNKNOWN: i32 = -1;

/// `DXGI_FORMAT_R10G10B10A2_UNORM`.
const FORMAT_RGB10A2: i32 = 24;
/// `DXGI_FORMAT_R16G16B16A16_FLOAT`.
const FORMAT_RGBA16F: i32 = 10;

/// The MacBook Pro XDR's luminance in nits: black, peak, full frame.
pub const XDR_NITS: [f32; 3] = [0.0, 1600.0, 1000.0];

fn parse(value: Option<&str>) -> Option<Request> {
    Some(match value.map(str::trim) {
        None | Some("" | "0" | "off") => Request::Off,
        Some("auto") => Request::Auto,
        Some("pq" | "edr" | "1" | "on") => Request::Pq,
        Some(_) => return None,
    })
}

/// `auto` against the display's potential EDR headroom (`None`: unknown).
fn resolve(request: Request, potential_edr: impl FnOnce() -> Option<f32>) -> Mode {
    match request {
        Request::Off => Mode::Off,
        Request::Pq => Mode::Pq,
        Request::Auto => {
            if potential_edr().is_some_and(|v| v > 1.0) {
                Mode::Pq
            } else {
                Mode::Off
            }
        }
    }
}

/// The main display's colorimetry and EDR range, where winemetal is there.
#[cfg(windows)]
fn display() -> Option<tarpon_metal::present::DisplayDescription> {
    static DISPLAY: OnceLock<Option<tarpon_metal::present::DisplayDescription>> = OnceLock::new();
    *DISPLAY.get_or_init(|| tarpon_metal::present::Present::get().map(|p| p.primary_display()))
}

/// The presentation mode, read once.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("TARPON_PRESENT_HDR").ok();
        let request = parse(raw.as_deref()).unwrap_or_else(|| {
            tracing::warn!(
                value = raw.as_deref().unwrap_or_default(),
                "TARPON_PRESENT_HDR: expected off, auto or pq; presenting SDR"
            );
            Request::Off
        });
        // Off, winemetal is not asked (nothing changes from before).
        #[cfg(windows)]
        let shown = (request != Request::Off).then(display).flatten();
        #[cfg(not(windows))]
        let shown: Option<()> = None;
        #[cfg(windows)]
        let mode = resolve(request, || shown.map(|d| d.maximum_potential_edr));
        #[cfg(not(windows))]
        let mode = resolve(request, || None);
        if request != Request::Off {
            let [min, peak, full] = nits();
            tracing::info!(
                ?request,
                ?mode,
                display = ?shown,
                min,
                peak,
                full,
                "HDR presentation (TARPON_PRESENT_HDR): the title is told this luminance and its \
                 HDR10 plane is shown on a PQ layer with EDR"
            );
        }
        mode
    })
}

fn parse_nits(value: &str) -> Option<[f32; 3]> {
    let parts: Vec<f32> = value
        .split(',')
        .map(|p| p.trim().parse::<f32>().ok())
        .collect::<Option<_>>()?;
    let (peak, full, min) = match *parts.as_slice() {
        [peak, full] => (peak, full, 0.0),
        [peak, full, min] => (peak, full, min),
        _ => return None,
    };
    let ok = [peak, full, min].iter().all(|v| v.is_finite() && *v >= 0.0)
        && peak > 0.0
        && full > 0.0
        && full <= peak
        && min < full;
    ok.then_some([min, peak, full])
}

/// What the title is told of the display, in nits: black, peak, full frame
/// (`XDisplayHdrModeInfo`).
pub fn nits() -> [f32; 3] {
    static NITS: OnceLock<[f32; 3]> = OnceLock::new();
    *NITS.get_or_init(|| match std::env::var("TARPON_PRESENT_HDR_NITS") {
        Err(_) => XDR_NITS,
        Ok(v) => parse_nits(&v).unwrap_or_else(|| {
            tracing::warn!(
                value = v,
                "TARPON_PRESENT_HDR_NITS: expected <peak>,<full frame>[,<min>]; using the XDR's 1600,1000,0"
            );
            XDR_NITS
        }),
    })
}

/// The colour space of the plane being shown, as the title passed it.
static SHOWN_SPACE: AtomicI32 = AtomicI32::new(SPACE_UNKNOWN);

/// Notes the colour space of the plane PresentX shows next.
pub(crate) fn set_shown_space(space: i32) {
    SHOWN_SPACE.store(space, Ordering::Relaxed);
}

/// The colour space of the plane being shown ([`SPACE_UNKNOWN`] if none).
pub(crate) fn shown_space() -> i32 {
    SHOWN_SPACE.load(Ordering::Relaxed)
}

/// A plane's `ColorSpace` word as a colour space the layer can show the
/// picture in, else [`SPACE_UNKNOWN`].
pub(crate) fn plane_space(word: u64) -> i32 {
    match word as u32 {
        s @ (0 | 1 | 12) if word >> 32 == 0 => s as i32,
        _ => SPACE_UNKNOWN,
    }
}

/// Diagnostics, `TARPON_PRESENT_HDR_LAYER=sdr` (default `pq`): the title
/// still renders HDR10 (it is told HDR is on) but the layer is left SDR, with
/// no EDR, so what the display path adds to the GPU time can be told from what
/// the title's HDR output costs. The picture is wrong (PQ codes shown as sRGB).
pub fn layer_keeps_edr() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        layer_keeps_edr_for(std::env::var("TARPON_PRESENT_HDR_LAYER").ok().as_deref())
    })
}

fn layer_keeps_edr_for(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("sdr" | "off" | "0"))
}

/// The colour space the swap chain is set to for a picture of swap `format`
/// whose plane is in `plane_space`: the plane's own where the format can
/// carry it (HDR10 in 10 or 16 bits, scRGB in 16), else SDR. A 10-bit plane
/// whose colour space could not be read is taken as HDR10: the title was
/// told HDR is on, and HDR10 is what a console shows a 10-bit plane in then.
pub(crate) fn layer_space(format: i32, plane_space: i32) -> i32 {
    match plane_space {
        SPACE_HDR10 if format == FORMAT_RGB10A2 || format == FORMAT_RGBA16F => SPACE_HDR10,
        SPACE_UNKNOWN if format == FORMAT_RGB10A2 => SPACE_HDR10,
        SPACE_SCRGB if format == FORMAT_RGBA16F => SPACE_SCRGB,
        _ => SPACE_SDR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_asked_for() {
        assert_eq!(parse(None), Some(Request::Off));
        assert_eq!(parse(Some("")), Some(Request::Off));
        assert_eq!(parse(Some("0")), Some(Request::Off));
        assert_eq!(parse(Some("off")), Some(Request::Off));
        assert_eq!(parse(Some("auto")), Some(Request::Auto));
        assert_eq!(parse(Some("pq")), Some(Request::Pq));
        assert_eq!(parse(Some("edr")), Some(Request::Pq));
        assert_eq!(parse(Some(" 1 ")), Some(Request::Pq));
        assert_eq!(parse(Some("hdr12")), None);
    }

    #[test]
    fn auto_takes_pq_only_with_edr_headroom() {
        assert_eq!(resolve(Request::Auto, || Some(16.0)), Mode::Pq);
        assert_eq!(resolve(Request::Auto, || Some(1.0)), Mode::Off);
        assert_eq!(resolve(Request::Auto, || None), Mode::Off);
        assert_eq!(resolve(Request::Pq, || None), Mode::Pq);
        assert_eq!(resolve(Request::Off, || Some(16.0)), Mode::Off);
    }

    #[test]
    fn the_layer_keeps_edr_unless_diagnostics_say_sdr() {
        assert!(layer_keeps_edr_for(None));
        assert!(layer_keeps_edr_for(Some("pq")));
        assert!(!layer_keeps_edr_for(Some("sdr")));
        assert!(!layer_keeps_edr_for(Some(" off ")));
    }

    #[test]
    fn nits_are_peak_full_frame_and_black() {
        assert_eq!(parse_nits("1600,1000"), Some([0.0, 1600.0, 1000.0]));
        assert_eq!(parse_nits("1000, 600, 0.05"), Some([0.05, 1000.0, 600.0]));
        assert_eq!(parse_nits("600,1000"), None, "full frame above peak");
        assert_eq!(parse_nits("1600"), None);
        assert_eq!(parse_nits("0,0"), None);
        assert_eq!(parse_nits("nan,1000"), None);
        assert_eq!(parse_nits("1600,1000,1000"), None, "black at full frame");
    }

    #[test]
    fn plane_words_name_only_spaces_a_layer_shows() {
        assert_eq!(plane_space(0), SPACE_SDR);
        assert_eq!(plane_space(1), SPACE_SCRGB);
        assert_eq!(plane_space(12), SPACE_HDR10);
        assert_eq!(plane_space(12 | (5 << 32)), SPACE_UNKNOWN, "other bits set");
        assert_eq!(plane_space(13), SPACE_UNKNOWN);
        assert_eq!(plane_space(u64::MAX), SPACE_UNKNOWN);
    }

    #[test]
    fn the_layer_takes_the_planes_space_where_the_format_carries_it() {
        // HDR10 in 10 bits (the console's HDR plane) and in 16.
        assert_eq!(layer_space(FORMAT_RGB10A2, SPACE_HDR10), SPACE_HDR10);
        assert_eq!(layer_space(FORMAT_RGBA16F, SPACE_HDR10), SPACE_HDR10);
        // PQ code values in 8 bits would band: shown as SDR (the title
        // only does this if it was not told HDR is on).
        assert_eq!(layer_space(28, SPACE_HDR10), SPACE_SDR);
        assert_eq!(layer_space(FORMAT_RGBA16F, SPACE_SCRGB), SPACE_SCRGB);
        assert_eq!(layer_space(FORMAT_RGB10A2, SPACE_SCRGB), SPACE_SDR);
        assert_eq!(layer_space(28, SPACE_SDR), SPACE_SDR);
        // Unread colour space: 10 bits are HDR10 once HDR is on.
        assert_eq!(layer_space(FORMAT_RGB10A2, SPACE_UNKNOWN), SPACE_HDR10);
        assert_eq!(layer_space(FORMAT_RGBA16F, SPACE_UNKNOWN), SPACE_SDR);
        assert_eq!(layer_space(28, SPACE_UNKNOWN), SPACE_SDR);
    }

    #[cfg(windows)]
    #[test]
    fn the_constants_are_dxgis() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        assert_eq!(SPACE_SDR, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709.0);
        assert_eq!(SPACE_SCRGB, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709.0);
        assert_eq!(SPACE_HDR10, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020.0);
        assert_eq!(FORMAT_RGB10A2, DXGI_FORMAT_R10G10B10A2_UNORM.0);
        assert_eq!(FORMAT_RGBA16F, DXGI_FORMAT_R16G16B16A16_FLOAT.0);
    }
}
