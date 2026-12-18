//! `TARPON_SETTINGS_DUMP=1` (off by default): writes the title's live
//! settings struct, and the globals its apply function sets from it, to the
//! log once the title has applied its settings, so that what each field of
//! the struct holds can be matched to `settings.xml` and to what reads it.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//! the settings (`graphics`, `advancedGraphics`, `video` of `settings.xml`,
//! about 0x218 bytes) live inside the title's settings owner at +0xc98. The
//! owner's method +0x1d70c40 calls the apply function +0x22434a0 with the
//! settings in `rcx` and a flag in `dl` from +0x1d71397 (`call rel32`, the one
//! caller). The apply function reads the fields and hands them to setters and
//! to globals (the frame interval at +0x6849844 from +0x210, a vector block
//! at +0x7453e20 from +0xd8..+0x110, ...).
//!
//! Here the call at +0x1d71397 goes to a function of ours that calls the
//! apply function as before and then, for the first [`DUMPS`] calls, logs the
//! struct words (with the key a word is expected to hold, from static
//! analysis; a guess until this dump confirms it) and the globals. Nothing else changes. If the call is not
//! what the build has, nothing is patched and it is said.

#![cfg_attr(not(windows), allow(dead_code))]

/// The switch.
pub const SWITCH: &str = "TARPON_SETTINGS_DUMP";

/// `TARPON_SETTINGS_SET=<offset>=<value>[?<expect>],...` (off by default):
/// words written into the live settings struct just before the apply
/// function runs, so that it carries them on to its globals like values from
/// `settings.xml`. `offset` is a byte offset into the struct (0x..., the
/// dump's), `value` a decimal or 0x integer or a float with an `f` suffix
/// (`1.5f`); with `?expect` the word is only written when it holds `expect`
/// now (same notations): a word that is not what the build has is left
/// alone and said so. Example: `0xd4=2.0f?1.0f,0x110=10?5`.
pub const SET_SWITCH: &str = "TARPON_SETTINGS_SET";

/// How a poke treats the word that is there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Writes its value (when `expect` allows).
    Set,
    /// Writes only when the word is lower than the value (`float`: as a
    /// float, else as a signed integer): a higher setting is left as it is.
    Up,
    /// Writes only when the word is higher than the value.
    Down,
}

/// One word (or, with `width` 1, one byte) to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Poke {
    pub offset: usize,
    pub value: u32,
    pub expect: Option<u32>,
    pub width: u8,
    pub mode: Mode,
    pub float: bool,
}

impl Poke {
    pub fn set(offset: usize, value: u32, expect: Option<u32>) -> Poke {
        Poke { offset, value, expect, width: 4, mode: Mode::Set, float: false }
    }
}

fn number(t: &str) -> Option<u32> {
    let t = t.trim();
    if let Some(f) = t.strip_suffix('f') {
        let v: f32 = f.parse().ok()?;
        return v.is_finite().then(|| v.to_bits());
    }
    if let Some(h) = t.strip_prefix("0x") {
        return u32::from_str_radix(h, 16).ok();
    }
    t.parse::<i64>().ok().and_then(|v| {
        u32::try_from(v).ok().or_else(|| i32::try_from(v).ok().map(|x| x as u32))
    })
}

/// The pokes the switch's value asks for; an entry that does not parse, or
/// lies outside the struct or off a 4-byte boundary, is an error naming it.
pub fn parse_pokes(spec: &str) -> Result<Vec<Poke>, String> {
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (off, rest) = part.split_once('=').ok_or_else(|| format!("{part}: no ="))?;
        let (val, expect) = match rest.split_once('?') {
            Some((v, e)) => (v, Some(number(e).ok_or_else(|| format!("{part}: bad expect"))?)),
            None => (rest, None),
        };
        let offset = number(off).ok_or_else(|| format!("{part}: bad offset"))? as usize;
        if !offset.is_multiple_of(4) || offset + 4 > STRUCT_BYTES {
            return Err(format!("{part}: offset must be a multiple of 4 below {STRUCT_BYTES:#x}"));
        }
        let value = number(val).ok_or_else(|| format!("{part}: bad value"))?;
        out.push(Poke::set(offset, value, expect));
    }
    Ok(out)
}

/// What a poke does to a word that holds `now` (a byte for width 1): the
/// new word, or why not.
pub fn apply_poke(p: &Poke, now: u32) -> Result<u32, String> {
    if let Some(e) = p.expect
        && e != now
    {
        return Err(format!(
            "+{:#x} holds {now:#x}, not the expected {e:#x}: left alone",
            p.offset
        ));
    }
    let lt = |a: u32, b: u32| {
        if p.float {
            f32::from_bits(a) < f32::from_bits(b)
        } else {
            (a as i32) < (b as i32)
        }
    };
    match p.mode {
        Mode::Set => Ok(p.value),
        Mode::Up if lt(now, p.value) => Ok(p.value),
        Mode::Down if lt(p.value, now) => Ok(p.value),
        _ => Err(format!(
            "+{:#x} holds {now:#x}, already as good as {:#x}: left alone",
            p.offset, p.value
        )),
    }
}

/// The call to the apply function: `call +0x22434a0` at +0x1d71397.
pub const SITE: u32 = 0x01d7_1397;
/// The apply function.
pub const APPLY: u32 = 0x0224_34a0;
/// How many calls are logged (the first is the title's start-up, later ones
/// are changes).
pub const DUMPS: usize = 3;
/// Bytes of the struct logged (apply reads up to +0x214).
pub const STRUCT_BYTES: usize = 0x240;

/// What `call rel32` at [`SITE`] is on this build.
pub fn expected_call() -> [u8; 5] {
    let rel = (i64::from(APPLY) - (i64::from(SITE) + 5)) as i32;
    let r = rel.to_le_bytes();
    [0xe8, r[0], r[1], r[2], r[3]]
}

/// Whether the switch asks for the dump.
pub fn wanted(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "true" | "on"))
}

/// Offsets of the struct and the field each holds: the settings block's
/// layout minus 0x450, confirmed by the dump of 14 Dec (see [`crate::quality`]
/// for the quality fields, which are named there).
pub const FIELDS: &[(u32, &str)] = &[
    (0x20, "hdr"),
    (0x24, "hdrIntensity"),
    (0x28, "hdrPeakBrightnessUIDefaultNits"),
    (0x2c, "hdrPeakBrightnessGameDefaultNits"),
    (0x34, "hdrPeakBrightness"),
    (0x38, "hdrBlackLevels"),
    (0x3c, "hdrFilmicMode"),
    (0x40, "gamma"),
    (0x48, "anisotropicFiltering"),
    (0x4c, "desired_fps"),
    (0x54, "graphicsQualityPreset"),
    (0x7c, "taa"),
    (0xa0, "async_compute_enabled"),
    (0xac, "damage_models_enabled"),
    (0xb4, "decoration_texture_shift"),
    (0xc0, "fsrSharpen"),
    (0xd4, "lodScale (object_detail_distance)"),
    (0xd8, "texLodScale_Global"),
    (0xdc, "texLodScale_Mat_High"),
    (0xe0, "texLodScale_Mat_Med"),
    (0xe4, "texLodScale_Mat_Low"),
    (0xe8, "texLodScale_Buildings"),
    (0xec, "texLodScale_Objects"),
    (0xf0, "texLodScale_HD"),
    (0xf4, "texLodScale_OrphanHD"),
    (0xf8, "texLodScale_LOD"),
    (0xfc, "texLodScale_SLOD1"),
    (0x100, "texLodScale_SLOD2"),
    (0x104, "texLodScale_SLOD3"),
    (0x108, "texLodScale_SLOD4"),
    (0x11c, "motionBlur"),
    (0x120, "motionBlurLimit"),
    (0x124, "motionBlurScale"),
    (0x144, "scalingMode"),
    (0x164, "sharpenIntensity"),
    (0x184, "vehicleLodBias"),
    (0x1d0, "manualMipBias"),
    (0x1fc, "refresh numerator"),
    (0x200, "refresh denominator"),
    (0x204, "resolutionFullscreen.width"),
    (0x208, "resolutionFullscreen.height"),
    (0x210, "frame-rate limit (apply: 1/x)"),
    (0x214, "vSync"),
];

fn field_name(at: usize) -> Option<&'static str> {
    FIELDS
        .iter()
        .find(|(o, _)| *o as usize == at)
        .map(|(_, n)| *n)
        .or_else(|| crate::quality::FIELDS.iter().find(|f| f.offset == at).map(|f| f.name))
}

/// The globals the apply function stores to: image offset, length, what it is
/// stored from (a field of the struct).
pub const GLOBALS: &[(u32, usize, &str)] = &[
    (0x0a94_3960, 4, "from the screen size division"),
    (0x098f_84ac, 4, "from +0x210 (1/limit as an integer)"),
    (0x0684_9844, 4, "from +0x210 (1/limit, the timers' least step)"),
    (0x0a94_390c, 4, "+0x20c byte | 2"),
    (0x0a15_e200, 4, "from +0xd4"),
    (0x099f_6fc0, 1, "from +0xac"),
    (0x0a49_ec7c, 4, "from +0xb0"),
    (0x0684_9848, 4, "from +0x110"),
    (0x0684_984c, 4, "from +0x10c"),
    (0x0745_3e20, 32, "vector block from +0xd8..+0xf7"),
    (0x0745_3e40, 16, "vector block from +0xec..+0x10b"),
    (0x0745_3e50, 4, "vector block, lane 2 of +0x100"),
    (0x08fc_fa2c, 4, "from +0x44"),
    (0x0690_bfc8, 4, "from +0x70 (init only)"),
];

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// One struct word as the log shows it: hex, integer and float readings.
fn show_word(w: u32) -> String {
    let f = f32::from_bits(w);
    if f.is_finite() && w != 0 && w.abs_diff(0) > 0xffff {
        format!("{w:#010x} = {} (as int) = {f} (as float)", w as i32)
    } else {
        format!("{w:#010x} = {}", w as i32)
    }
}

/// The lines for the struct bytes: every non-zero word with its offset, and
/// the key expected there when there is one.
pub fn struct_lines(bytes: &[u8]) -> Vec<String> {
    let mut lines = Vec::new();
    let mut at = 0;
    while at + 4 <= bytes.len() {
        let w = word(bytes, at).unwrap_or(0);
        let key = field_name(at);
        if w != 0 || key.is_some() {
            lines.push(format!(
                "+{at:#05x}  {}{}",
                show_word(w),
                key.map_or(String::new(), |k| format!("   [{k}]"))
            ));
        }
        at += 4;
    }
    lines
}

/// The lines for one global's bytes.
pub fn global_line(rva: u32, what: &str, bytes: &[u8]) -> String {
    let hex: Vec<String> = bytes.chunks(4).map(|c| {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        let v = u32::from_le_bytes(w);
        format!("{v:#x}/{}", f32::from_bits(v))
    }).collect();
    format!("global +{rva:#x} ({what}): {}", hex.join(" "))
}

#[cfg(windows)]
mod live {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    static BASE: AtomicU64 = AtomicU64::new(0);
    static POKES: std::sync::OnceLock<Vec<Poke>> = std::sync::OnceLock::new();
    static QUALITY: std::sync::OnceLock<Vec<Poke>> = std::sync::OnceLock::new();
    static DUMP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static CALLS: AtomicUsize = AtomicUsize::new(0);

    /// What the title's call becomes: the apply function, then the log.
    unsafe extern "win64" fn hook(settings: *mut u8, flag: u32) {
        let base = BASE.load(Ordering::Relaxed);
        // SAFETY: the apply function of this build (the call site was
        // checked), with the arguments the title gave.
        let apply: unsafe extern "win64" fn(*mut u8, u32) =
            unsafe { std::mem::transmute((base + u64::from(APPLY)) as usize) };
        let n = CALLS.fetch_add(1, Ordering::Relaxed);
        let quality = QUALITY.get().map_or(&[][..], |v| &v[..]);
        // SAFETY: the settings sit inside the owner, larger than the struct.
        let all = unsafe { std::slice::from_raw_parts(settings, STRUCT_BYTES) };
        let quality = if quality.is_empty() || crate::quality::looks_right(all) {
            quality
        } else {
            tracing::warn!("settings set: the struct is not what TARPON_QUALITY's table is typed for (frame cap, output size): nothing raised (call {n})");
            &[][..]
        };
        for p in POKES.get().map_or(&[][..], |v| &v[..]).iter().chain(quality) {
            // SAFETY: inside the settings struct (parse_pokes checked the offset).
            let at = unsafe { settings.add(p.offset) };
            let now = if p.width == 1 {
                // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
                u32::from(unsafe { at.read() })
            } else {
                // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
                unsafe { at.cast::<u32>().read_unaligned() }
            };
            match apply_poke(p, now) {
                Ok(v) => {
                    if p.width == 1 {
                        // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
                        unsafe { at.write(v as u8) };
                    } else {
                        // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
                        unsafe { at.cast::<u32>().write_unaligned(v) };
                    }
                    tracing::info!("settings set: +{:#x} {now:#x} -> {v:#x} (call {n})", p.offset);
                }
                Err(why) => tracing::warn!("settings set: {why} (call {n})"),
            }
        }
        // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
        unsafe { apply(settings, flag) };
        if !DUMP.load(Ordering::Relaxed) || n >= DUMPS {
            return;
        }
        // SAFETY: the settings sit inside the owner, which is larger than
        // +0xc98 + STRUCT_BYTES.
        let bytes = unsafe { std::slice::from_raw_parts(settings, STRUCT_BYTES) };
        tracing::info!(call = n, flag, settings = ?settings, "settings dump: the title's live settings after its apply function");
        for line in struct_lines(bytes) {
            tracing::info!("settings dump: {line}");
        }
        for &(rva, len, what) in GLOBALS {
            // SAFETY: globals of the mapped image, written by the apply function.
            let g = unsafe { std::slice::from_raw_parts((base + u64::from(rva)) as *const u8, len) };
            tracing::info!("settings dump: {}", global_line(rva, what, g));
        }
    }

    /// Puts the hook in place on the image mapped at `base`: the log line.
    pub fn install(base: u64, size_of_image: u32, dump: bool, pokes: Vec<Poke>, quality: Vec<Poke>) -> String {
        BASE.store(base, Ordering::Relaxed);
        DUMP.store(dump, Ordering::Relaxed);
        let n = pokes.len() + quality.len();
        let _ = POKES.set(pokes);
        let _ = QUALITY.set(quality);
        match crate::title_patches::hook_call_live(
            base,
            size_of_image,
            SITE,
            &expected_call(),
            hook as *const () as usize,
        ) {
            Ok(callee) if callee == APPLY => format!(
                "on: the call at +{SITE:#x} to the apply function +{APPLY:#x}: dump {dump}, {n} words set"
            ),
            Ok(callee) => format!("hooked, but the callee is +{callee:#x}"),
            Err(why) => format!("not applied: {why}"),
        }
    }
}

#[cfg(windows)]
pub use live::install;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_call_is_the_one_the_build_has() {
        // e8 + (0x22434a0 - 0x1d7139c) = 0x4d2104
        assert_eq!(expected_call(), [0xe8, 0x04, 0x21, 0x4d, 0x00]);
    }

    #[test]
    fn only_set_words_and_named_fields_are_listed() {
        let mut b = vec![0u8; STRUCT_BYTES];
        b[0x4c..0x50].copy_from_slice(&30u32.to_le_bytes());
        b[0x110..0x114].copy_from_slice(&1.0f32.to_le_bytes());
        b[0x1d8..0x1dc].copy_from_slice(&7u32.to_le_bytes());
        let lines = struct_lines(&b);
        assert!(lines.iter().any(|l| l.contains("+0x04c") && l.contains("[desired_fps]") && l.contains("= 30")));
        assert!(lines.iter().any(|l| l.contains("+0x110") && l.contains("1 (as float)")));
        assert!(lines.iter().any(|l| l.starts_with("+0x1d8") && !l.contains('[')));
        // a named field that is zero is still listed
        assert!(lines.iter().any(|l| l.contains("[hdr]")));
        // an unnamed zero word is not
        assert!(!lines.iter().any(|l| l.starts_with("+0x1dc")));
    }

    #[test]
    fn pokes_are_read_checked_and_guarded() {
        let p = parse_pokes("0xd4=2.0f?1.0f, 0x110=10").unwrap();
        assert_eq!(p[0], Poke::set(0xd4, 2.0f32.to_bits(), Some(1.0f32.to_bits())));
        assert_eq!(p[1], Poke::set(0x110, 10, None));
        assert_eq!(apply_poke(&p[0], 1.0f32.to_bits()), Ok(2.0f32.to_bits()));
        assert!(apply_poke(&p[0], 5).is_err());
        assert_eq!(apply_poke(&p[1], 5), Ok(10));
        assert!(parse_pokes("0xd5=1").is_err());
        assert!(parse_pokes("0x240=1").is_err());
        assert!(parse_pokes("0x10").is_err());
        assert!(parse_pokes("0x10=x").is_err());
        assert_eq!(parse_pokes("").unwrap(), vec![]);
    }

    #[test]
    fn up_and_down_pokes_never_make_a_setting_worse() {
        let up = Poke { mode: Mode::Up, ..Poke::set(0x50, 3, None) };
        assert_eq!(apply_poke(&up, 2), Ok(3));
        assert!(apply_poke(&up, 3).is_err() && apply_poke(&up, 4).is_err());
        let down = Poke { mode: Mode::Down, float: true, ..Poke::set(0x10c, 0.5f32.to_bits(), None) };
        assert_eq!(apply_poke(&down, 1.0f32.to_bits()), Ok(0.5f32.to_bits()));
        assert!(apply_poke(&down, 0.25f32.to_bits()).is_err());
        let upf = Poke { mode: Mode::Up, float: true, ..Poke::set(0xc8, 2.0f32.to_bits(), None) };
        assert_eq!(apply_poke(&upf, 1.0f32.to_bits()), Ok(2.0f32.to_bits()));
        assert!(apply_poke(&upf, 4.0f32.to_bits()).is_err());
    }

    #[test]
    fn the_switch_reads_1_true_on() {
        assert!(wanted(Some("1")) && wanted(Some(" on ")));
        assert!(!wanted(None) && !wanted(Some("0")));
    }

    #[test]
    fn a_global_line_shows_words_as_hex_and_float() {
        let l = global_line(0x6849844, "x", &(1.0f32 / 30.0).to_le_bytes());
        assert!(l.contains("+0x6849844") && l.contains("0.033333"), "{l}");
    }
}
