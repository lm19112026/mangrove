//! What the native HUD says about the current picture, apart from its
//! frame times: the render and output sizes, the upscaler, the present
//! canvas, HDR and EDR, the ray tracing state, the lighting switches, memory
//! and the build.
//!
//! Three parts, all cheap:
//!
//! * **Facts** other crates note as they learn them (relaxed atomics, a
//!   store or two at a time: [`note_asked_resolution`], [`note_present`],
//!   [`note_rt`]). Nothing is computed on the frame's thread.
//! * A [`Snapshot`] the host assembles a few times a second from those and
//!   from its own state, and [`lines`], the pure formatting of one into
//!   [`Line`]s: a short label, a value and a traffic-light [`Tone`].
//! * [`encode`] / [`decode`], the text the lines travel in to the Mac side
//!   (the panel's native HUD call), so the panel needs no figure of its own.
//!
//! Everything here is plain data and strings, tested without a window or a GPU.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The most bytes the encoded lines may take (the Mac side's buffer).
pub const INFO_BYTES: usize = 1536;

/// A colour by meaning; the panel maps each to a system colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Primary,
    Secondary,
    Green,
    Yellow,
    Red,
}

impl Tone {
    fn letter(self) -> char {
        match self {
            Tone::Primary => 'p',
            Tone::Secondary => 's',
            Tone::Green => 'g',
            Tone::Yellow => 'y',
            Tone::Red => 'r',
        }
    }

    fn from_letter(c: &str) -> Tone {
        match c {
            "g" => Tone::Green,
            "y" => Tone::Yellow,
            "r" => Tone::Red,
            "s" => Tone::Secondary,
            _ => Tone::Primary,
        }
    }
}

/// One line of the panel.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Which row of the panel: [`ROWS`] names them.
    pub id: &'static str,
    pub label: String,
    pub value: String,
    pub tone: Tone,
}

/// The rows, in the panel's order, and whether the minimal view shows them.
pub const ROWS: [(&str, bool); 10] = [
    ("pic", true),
    ("pres", false),
    ("hdr", true),
    ("edr", false),
    ("rt", false),
    ("rtas", false),
    ("rays", false),
    ("light", false),
    ("mem", false),
    ("build", false),
];

// ---- facts noted by other crates -------------------------------------

fn pack(w: u32, h: u32) -> u64 {
    u64::from(w) << 32 | u64::from(h)
}

fn unpack(v: u64) -> Option<(u32, u32)> {
    (v != 0).then_some(((v >> 32) as u32, v as u32))
}

static ASKED_OUTPUT: AtomicU64 = AtomicU64::new(0);
static ASKED_RENDER: AtomicU64 = AtomicU64::new(0);
/// The upscaler the title was asked to pick (0 its own choice, 6, 7) and the
/// scales asked, in thousandths (0 not asked).
static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(0);
static ASKED_OWN_SCALE: AtomicU32 = AtomicU32::new(0);
static ASKED_FFX_SCALE: AtomicU32 = AtomicU32::new(0);

/// The loader patched the title's sizes (or left them): the output and the
/// render size it works out, the picker's kind and the two scales asked.
pub fn note_asked_resolution(
    output: (u32, u32),
    render: (u32, u32),
    upscaler: Option<u32>,
    own_scale: Option<f32>,
    ffx_scale: Option<f32>,
) {
    let milli = |s: Option<f32>| s.map_or(0, |s| (s * 1000.0).round() as u32);
    ASKED_OUTPUT.store(pack(output.0, output.1), Ordering::Relaxed);
    ASKED_RENDER.store(pack(render.0, render.1), Ordering::Relaxed);
    ASKED_UPSCALER.store(upscaler.unwrap_or(0), Ordering::Relaxed);
    ASKED_OWN_SCALE.store(milli(own_scale), Ordering::Relaxed);
    ASKED_FFX_SCALE.store(milli(ffx_scale), Ordering::Relaxed);
}

/// What the loader noted.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Asked {
    pub output: Option<(u32, u32)>,
    pub render: Option<(u32, u32)>,
    pub upscaler: u32,
    pub own_scale: Option<f32>,
    pub ffx_scale: Option<f32>,
}

pub fn asked() -> Asked {
    let scale = |a: &AtomicU32| {
        let m = a.load(Ordering::Relaxed);
        (m != 0).then(|| m as f32 / 1000.0)
    };
    Asked {
        output: unpack(ASKED_OUTPUT.load(Ordering::Relaxed)),
        render: unpack(ASKED_RENDER.load(Ordering::Relaxed)),
        upscaler: ASKED_UPSCALER.load(Ordering::Relaxed),
        own_scale: scale(&ASKED_OWN_SCALE),
        ffx_scale: scale(&ASKED_FFX_SCALE),
    }
}

static PRESENT_PICTURE: AtomicU64 = AtomicU64::new(0);
static PRESENT_CANVAS: AtomicU64 = AtomicU64::new(0);
static PRESENT_CLIENT: AtomicU64 = AtomicU64::new(0);

/// The host presented: the title's picture, the canvas it is shown on and
/// the window's client size (0x0 when unknown). Three relaxed stores.
pub fn note_present(picture: (u32, u32), canvas: (u32, u32), client: (u32, u32)) {
    PRESENT_PICTURE.store(pack(picture.0, picture.1), Ordering::Relaxed);
    PRESENT_CANVAS.store(pack(canvas.0, canvas.1), Ordering::Relaxed);
    PRESENT_CLIENT.store(pack(client.0, client.1), Ordering::Relaxed);
}

/// `(picture, canvas, client)` as last noted.
pub fn present() -> [Option<(u32, u32)>; 3] {
    [&PRESENT_PICTURE, &PRESENT_CANVAS, &PRESENT_CLIENT].map(|a| unpack(a.load(Ordering::Relaxed)))
}

/// What the Metal acceleration-structure builds have done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtTally {
    pub asked: u64,
    pub built: u64,
    pub refits: u64,
    pub triangles: u64,
    pub failed: u64,
    /// Turned off for the rest of the run (it failed).
    pub off: bool,
}

static RT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The Metal builds' counts changed.
pub fn note_rt(t: RtTally) {
    let v = [
        t.asked,
        t.built,
        t.refits,
        t.triangles,
        t.failed,
        u64::from(t.off),
    ];
    for (a, v) in RT.iter().zip(v) {
        a.store(v, Ordering::Relaxed);
    }
}

static AS_GPU: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The ray-tracing acceleration structure work's GPU time, as the unix side last published it, in microseconds per
/// second: the command buffers' merged wall time, the sum of their lengths, and the command buffers per second x 100.
pub fn note_as_gpu(v: [u64; 3]) {
    for (a, v) in AS_GPU.iter().zip(v) {
        a.store(v, Ordering::Relaxed);
    }
}

pub fn as_gpu() -> [u64; 3] {
    [0, 1, 2].map(|i| AS_GPU[i].load(Ordering::Relaxed))
}

pub fn rt_tally() -> RtTally {
    let v = |i: usize| RT[i].load(Ordering::Relaxed);
    RtTally {
        asked: v(0),
        built: v(1),
        refits: v(2),
        triangles: v(3),
        failed: v(4),
        off: v(5) != 0,
    }
}

// ---- the snapshot and its text ---------------------------------------

/// How the picture reaches the display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hdr {
    Off,
    Pq,
}

/// The GPU guard's level and whether it tripped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guard {
    Off,
    Watch,
    Full,
}

/// What the host knows, once assembled.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// The title's render size and the size it is upscaled to (from the
    /// upscaler's dispatch when it ran, else what the loader worked out).
    pub render: Option<(u32, u32)>,
    pub output: Option<(u32, u32)>,
    /// `MetalFX temporal`, `FidelityFX (host DLL)`, the title's own ...
    pub upscaler: Option<String>,
    pub picture: Option<(u32, u32)>,
    pub canvas: Option<(u32, u32)>,
    pub client: Option<(u32, u32)>,
    /// `TARPON_PRESENT_SCALE`.
    pub present_scale: u32,
    pub hdr: Hdr,
    /// The swap chain's colour space (DXGI number), -1 unknown.
    pub space: i32,
    /// Black, peak and full-frame nits the title is told.
    pub nits: [f32; 3],
    /// The main screen's EDR headroom now and potential (`None`: unknown).
    pub edr: Option<(f32, f32)>,
    pub builder_asked: bool,
    pub builder_runs: bool,
    pub metal_rt: bool,
    pub rt: RtTally,
    /// The ray-tracing acceleration structure work's GPU time (see [`note_as_gpu`]): merged wall, sum, command buffers x 100.
    pub as_gpu: [u64; 3],
    /// `TARPON_RAY_SKIP`'s parts (bit 0 resolve, 1 activate, 2 shadow).
    pub ray_skip: u8,
    /// `TARPON_RT_QUERY`: ray passes are lowered onto Metal ray queries.
    pub rt_query: bool,
    /// `TARPON_RT_EXACT_BVH`: the exact BVH is written at the title's destinations.
    pub exact_bvh: bool,
    /// Lowered ray-pass dispatches run so far, ray-pass dispatches left out so far, programs lowered.
    pub rays_ran: u64,
    pub rays_left: u64,
    pub lowered: u64,
    pub guard: Guard,
    /// The guard dropped ray tracing after a stuck command buffer.
    pub tripped: bool,
    /// `TARPON_AMBIENT`'s value (empty: off).
    pub ambient: String,
    pub float_rules: u32,
    /// The GPU's memory in use and its budget, then the shared memory in use.
    pub memory: Option<[u64; 3]>,
    pub commit: String,
    pub wine: String,
}

impl Default for Snapshot {
    fn default() -> Self {
        Snapshot {
            render: None,
            output: None,
            upscaler: None,
            picture: None,
            canvas: None,
            client: None,
            present_scale: 1,
            hdr: Hdr::Off,
            space: -1,
            nits: [0.0; 3],
            edr: None,
            builder_asked: false,
            builder_runs: false,
            metal_rt: false,
            rt: RtTally::default(),
            as_gpu: [0; 3],
            ray_skip: 0,
            rt_query: false,
            exact_bvh: false,
            rays_ran: 0,
            rays_left: 0,
            lowered: 0,
            guard: Guard::Watch,
            tripped: false,
            ambient: String::new(),
            float_rules: 0,
            memory: None,
            commit: String::new(),
            wine: String::new(),
        }
    }
}

fn size(s: (u32, u32)) -> String {
    format!("{}x{}", s.0, s.1)
}

fn big(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{}k", n / 1000)
    } else {
        n.to_string()
    }
}

fn gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1u64 << 30) as f64)
}

/// The colour space's name.
pub fn space_name(space: i32) -> &'static str {
    match space {
        0 => "sRGB",
        1 => "scRGB linear",
        12 => "HDR10 PQ, Rec.2020",
        _ => "not set yet",
    }
}

/// The ray skip's parts, by name.
pub fn skip_parts(mask: u8) -> String {
    let names: Vec<&str> = [(1u8, "resolve"), (2, "activate"), (4, "shadow")]
        .into_iter()
        .filter(|(b, _)| mask & b != 0)
        .map(|(_, n)| n)
        .collect();
    names.join("+")
}

/// The float rules dropped, by name (`TARPON_SHADER_FLOATRULES`' bits).
pub fn float_rule_parts(mask: u32) -> String {
    let names: Vec<&str> = [
        (1u32, "legacy mul"),
        (2, "denormal flush"),
        (4, "zero order"),
    ]
    .into_iter()
    .filter(|(b, _)| mask & b != 0)
    .map(|(_, n)| n)
    .collect();
    names.join("+")
}

fn line(id: &'static str, label: &str, value: String, tone: Tone) -> Line {
    Line {
        id,
        label: label.to_owned(),
        value,
        tone,
    }
}

/// The picture row: render size, output size, scale and upscaler.
fn picture(s: &Snapshot) -> Line {
    let up = s.upscaler.as_deref().unwrap_or("no upscaler");
    let shown = s.output.or(s.picture);
    let value = match (s.render, shown) {
        (Some(r), Some(o)) if r != o => {
            let pct = 100.0 * f64::from(r.0) / f64::from(o.0.max(1));
            let ratio = f64::from(o.0) / f64::from(r.0.max(1));
            format!(
                "{} \u{2192} {}  {up}  {pct:.0}% ({ratio:.2}x)",
                size(r),
                size(o)
            )
        }
        (Some(r), _) => format!("{} native  {up}", size(r)),
        (None, Some(o)) => format!("{} (render size not known yet)  {up}", size(o)),
        (None, None) => format!("not known yet  {up}"),
    };
    let tone = match (s.render, shown) {
        (Some(r), Some(o)) if r != o => Tone::Primary,
        _ => Tone::Secondary,
    };
    line("pic", "Picture", value, tone)
}

/// The present row: the canvas, the title's picture and the window.
fn present_row(s: &Snapshot) -> Line {
    let mut parts = Vec::new();
    if let Some(c) = s.canvas {
        parts.push(format!("canvas {}", size(c)));
    }
    if let Some(p) = s.picture {
        parts.push(format!("picture {}", size(p)));
    }
    if let Some(c) = s.client {
        parts.push(format!("window {}", size(c)));
    }
    parts.push(format!("scale x{}", s.present_scale));
    let value = if parts.len() == 1 {
        format!("not presented yet, {}", parts[0])
    } else {
        parts.join("  ")
    };
    line("pres", "Present", value, Tone::Primary)
}

fn hdr_row(s: &Snapshot) -> Line {
    match s.hdr {
        Hdr::Off => line("hdr", "HDR", "off (SDR, sRGB)".to_owned(), Tone::Secondary),
        Hdr::Pq => {
            let [min, peak, full] = s.nits;
            line(
                "hdr",
                "HDR",
                format!(
                    "HDR10 PQ  peak {peak:.0} / full {full:.0} / black {min:.2} nits  {}",
                    space_name(s.space)
                ),
                Tone::Green,
            )
        }
    }
}

fn edr_row(s: &Snapshot) -> Line {
    let Some((now, potential)) = s.edr else {
        return line("edr", "EDR", "screen not read".to_owned(), Tone::Secondary);
    };
    if potential <= 1.0 {
        let (text, tone) = if s.hdr == Hdr::Pq {
            ("this screen has NO EDR: HDR will look clipped", Tone::Red)
        } else {
            ("this screen has no EDR", Tone::Secondary)
        };
        return line(
            "edr",
            "EDR",
            format!("main screen {now:.2}x now / {potential:.2}x potential  {text}"),
            tone,
        );
    }
    let tone = match s.hdr {
        Hdr::Pq if now >= 1.5 => Tone::Green,
        Hdr::Pq => Tone::Yellow,
        Hdr::Off => Tone::Secondary,
    };
    line(
        "edr",
        "EDR",
        format!("main screen {now:.2}x now / {potential:.2}x potential headroom"),
        tone,
    )
}

fn rt_row(s: &Snapshot) -> Line {
    let builder = if s.tripped {
        "title builder dropped by the guard"
    } else if s.builder_runs {
        "title builder on"
    } else if s.builder_asked {
        "title builder waiting"
    } else if s.metal_rt {
        // The title's own builder is never the one that runs here: Metal builds the structure.
        "Metal builds the structures (title builder not used)"
    } else {
        "title builder held back"
    };
    let metal = if !s.metal_rt {
        "Metal RT off".to_owned()
    } else if s.rt.off {
        format!("Metal RT stopped after {} builds", s.rt.built)
    } else {
        format!(
            "Metal builds {}/{} asked, {} refits, {} tris, exact BVH {}{}",
            s.rt.built,
            s.rt.asked,
            s.rt.refits,
            big(s.rt.triangles),
            if s.exact_bvh { "on" } else { "off" },
            if s.rt.failed > 0 {
                format!(", {} FAILED", s.rt.failed)
            } else {
                String::new()
            }
        )
    };
    let tone = if s.tripped || s.rt.failed > 0 || s.rt.off {
        Tone::Red
    } else if s.builder_runs || (s.metal_rt && s.rt.built > 0) {
        Tone::Green
    } else {
        Tone::Secondary
    };
    line("rt", "RT", format!("{builder}; {metal}"), tone)
}

/// The acceleration structure work's GPU time per second (milliseconds of the last few seconds), when the unix side
/// published one: `wall` is the command buffers' merged start to end, `busy` the sum of their lengths.
fn as_row(s: &Snapshot) -> Line {
    if !s.metal_rt || s.rt.off || s.as_gpu[0] == 0 {
        let why = if s.metal_rt { "not measured yet" } else { "Metal RT off" };
        return line("rtas", "RT AS GPU", why.to_owned(), Tone::Secondary);
    }
    let ms = |us: u64| us as f64 / 1000.0;
    line(
        "rtas",
        "RT AS GPU",
        format!(
            "{:.1} ms/s wall, {:.1} ms/s busy, {:.1} command buffers/s",
            ms(s.as_gpu[0]),
            ms(s.as_gpu[1]),
            s.as_gpu[2] as f64 / 100.0
        ),
        Tone::Secondary,
    )
}

fn rays_row(s: &Snapshot) -> Line {
    let rays = if s.builder_runs && !s.tripped {
        "ray passes on".to_owned()
    } else if s.rt_query && s.metal_rt && !s.tripped {
        // Lowered programs run on the Metal structure; what is left out is the rest (not lowered, or no structure yet).
        let left = if s.rays_left == 0 {
            "none left out".to_owned()
        } else if s.ray_skip != 0 {
            format!(
                "{} left out ({} skipped)",
                big(s.rays_left),
                skip_parts(s.ray_skip)
            )
        } else {
            format!("{} left out", big(s.rays_left))
        };
        format!(
            "ray queries on: {} programs lowered, {} dispatches run, {left}",
            s.lowered,
            big(s.rays_ran)
        )
    } else if s.ray_skip != 0 {
        format!("ray passes skipped ({})", skip_parts(s.ray_skip))
    } else {
        "ray passes on (nothing skipped)".to_owned()
    };
    let guard = match (s.guard, s.tripped) {
        (Guard::Off, _) => "guard off",
        (_, true) => "guard TRIPPED",
        (Guard::Watch, false) => "guard watch",
        (Guard::Full, false) => "guard full",
    };
    let fallback = if s.tripped {
        "fallback: no rays"
    } else if s.rt.off {
        "fallback: Metal RT off"
    } else {
        "no fallback"
    };
    let tone = if s.tripped || s.rt.off {
        Tone::Red
    } else {
        Tone::Primary
    };
    line("rays", "Rays", format!("{rays}; {guard}; {fallback}"), tone)
}

fn light_row(s: &Snapshot) -> Line {
    let ambient = if s.ambient.is_empty() {
        "off".to_owned()
    } else {
        s.ambient.clone()
    };
    let rules = if s.float_rules == 0 {
        "console float rules kept".to_owned()
    } else {
        // A bit mask, not a level: name the rules dropped.
        format!("float rules dropped: {}", float_rule_parts(s.float_rules))
    };
    line(
        "light",
        "Light",
        format!("ambient {ambient}; {rules}"),
        Tone::Primary,
    )
}

fn mem_row(s: &Snapshot) -> Line {
    let Some([used, budget, shared]) = s.memory else {
        return line("mem", "Memory", "not read".to_owned(), Tone::Secondary);
    };
    let share = if budget > 0 {
        100.0 * used as f64 / budget as f64
    } else {
        0.0
    };
    let tone = if share >= 90.0 {
        Tone::Red
    } else if share >= 75.0 {
        Tone::Yellow
    } else {
        Tone::Primary
    };
    line(
        "mem",
        "VRAM",
        format!(
            "{} / {} GB  shared {} GB",
            gib(used),
            gib(budget),
            gib(shared)
        ),
        tone,
    )
}

fn build_row(s: &Snapshot) -> Line {
    let commit = if s.commit.is_empty() {
        "unknown"
    } else {
        &s.commit
    };
    let wine = if s.wine.is_empty() {
        "unknown"
    } else {
        &s.wine
    };
    line(
        "build",
        "Build",
        format!("{commit}  wine {wine}"),
        Tone::Secondary,
    )
}

/// The panel's rows for `s`, in [`ROWS`]' order.
pub fn lines(s: &Snapshot) -> Vec<Line> {
    vec![
        picture(s),
        present_row(s),
        hdr_row(s),
        edr_row(s),
        rt_row(s),
        as_row(s),
        rays_row(s),
        light_row(s),
        mem_row(s),
        build_row(s),
    ]
}

/// The lines as the text the Mac side reads: one line each, the row id, the
/// tone's letter, the label and the value, separated by tabs. Cut at a whole
/// line to fit [`INFO_BYTES`].
pub fn encode(lines: &[Line]) -> Vec<u8> {
    let mut out = String::new();
    for l in lines {
        let clean = |t: &str| t.replace(['\t', '\n'], " ");
        let row = format!(
            "{}\t{}\t{}\t{}\n",
            l.id,
            l.tone.letter(),
            clean(&l.label),
            clean(&l.value)
        );
        if out.len() + row.len() > INFO_BYTES {
            break;
        }
        out.push_str(&row);
    }
    out.into_bytes()
}

/// The lines in `bytes` (what [`encode`] wrote, NUL padded); a line that
/// does not parse is skipped, so a newer sender never breaks an older panel.
pub fn decode(bytes: &[u8]) -> Vec<(String, Tone, String, String)> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end])
        .lines()
        .filter_map(|l| {
            let mut f = l.splitn(4, '\t');
            let (id, tone, label, value) = (f.next()?, f.next()?, f.next()?, f.next()?);
            Some((
                id.to_owned(),
                Tone::from_letter(tone),
                label.to_owned(),
                value.to_owned(),
            ))
        })
        .collect()
}

/// What F9 does with the panel: full, then minimal, then off, then full
/// again. `(on, full)` before and after.
pub fn cycle_view(on: bool, full: bool) -> (bool, bool) {
    match (on, full) {
        (false, _) => (true, true),
        (true, true) => (true, false),
        (true, false) => (false, false),
    }
}

/// `git rev-parse --short` at build time, when the build script found one.
pub const fn commit_or_unknown(commit: Option<&'static str>) -> &'static str {
    match commit {
        Some(c) => c,
        None => "",
    }
}

/// A Wine name from the loader's path (`.../wine-tiles-rt/bin/wine` gives
/// `wine-tiles-rt`), and `version` when the loader knows it.
pub fn wine_name(loader: &str, version: &str) -> String {
    let mut parts = loader.rsplit('/');
    let _ = parts.next();
    let _ = parts.next();
    let dir = parts.next().unwrap_or("");
    match (dir.is_empty(), version.is_empty()) {
        (true, true) => String::new(),
        (true, false) => version.to_owned(),
        (false, true) => dir.to_owned(),
        (false, false) => format!("{dir} ({version})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_as_gpu_row_appears_only_with_figures() {
        let mut s = snap();
        let all = lines(&s);
        let r = get(&all, "rtas");
        assert_eq!(r.label, "RT AS GPU");
        assert_eq!(r.value, "70.0 ms/s wall, 64.0 ms/s busy, 63.0 command buffers/s");
        s.as_gpu = [0; 3];
        let all = lines(&s);
        assert_eq!(get(&all, "rtas").value, "not measured yet");
    }

    fn snap() -> Snapshot {
        Snapshot {
            render: Some((2560, 1440)),
            output: Some((3840, 2160)),
            upscaler: Some("MetalFX temporal".into()),
            picture: Some((3840, 2160)),
            canvas: Some((3440, 1876)),
            client: Some((1720, 938)),
            present_scale: 2,
            hdr: Hdr::Pq,
            space: 12,
            nits: [0.0, 1600.0, 1000.0],
            edr: Some((4.0, 8.0)),
            builder_asked: false,
            builder_runs: false,
            metal_rt: true,
            rt: RtTally {
                asked: 120,
                built: 118,
                refits: 9,
                triangles: 1_234_567,
                failed: 0,
                off: false,
            },
            as_gpu: [70_000, 64_000, 6300],
            ray_skip: 6,
            rt_query: false,
            exact_bvh: false,
            rays_ran: 0,
            rays_left: 0,
            lowered: 0,
            guard: Guard::Watch,
            tripped: false,
            ambient: "estimate".into(),
            float_rules: 7,
            memory: Some([8 << 30, 40 << 30, 12 << 30]),
            commit: "a1b2c3d".into(),
            wine: "wine-tiles-rt".into(),
        }
    }

    fn get<'a>(l: &'a [Line], id: &str) -> &'a Line {
        l.iter().find(|l| l.id == id).unwrap()
    }

    #[test]
    fn the_rows_come_in_the_tables_order() {
        let l = lines(&snap());
        let ids: Vec<&str> = l.iter().map(|l| l.id).collect();
        let table: Vec<&str> = ROWS.iter().map(|r| r.0).collect();
        assert_eq!(ids, table);
        // The minimal view keeps the picture and the HDR row.
        let min: Vec<&str> = ROWS.iter().filter(|r| r.1).map(|r| r.0).collect();
        assert_eq!(min, ["pic", "hdr"]);
    }

    #[test]
    fn the_picture_names_both_sizes_the_scale_and_the_upscaler() {
        let l = lines(&snap());
        assert_eq!(
            get(&l, "pic").value,
            "2560x1440 \u{2192} 3840x2160  MetalFX temporal  67% (1.50x)"
        );
        let mut s = snap();
        s.render = Some((3840, 2160));
        s.upscaler = None;
        assert_eq!(
            get(&lines(&s), "pic").value,
            "3840x2160 native  no upscaler"
        );
        s.render = None;
        assert!(
            get(&lines(&s), "pic")
                .value
                .contains("render size not known")
        );
        s.output = None;
        s.picture = None;
        assert!(get(&lines(&s), "pic").value.starts_with("not known yet"));
    }

    #[test]
    fn the_present_row_gives_canvas_picture_window_and_scale() {
        let l = lines(&snap());
        assert_eq!(
            get(&l, "pres").value,
            "canvas 3440x1876  picture 3840x2160  window 1720x938  scale x2"
        );
        let mut s = snap();
        (s.canvas, s.picture, s.client) = (None, None, None);
        assert_eq!(get(&lines(&s), "pres").value, "not presented yet, scale x2");
    }

    #[test]
    fn hdr_shows_the_mode_the_nits_and_the_space() {
        let l = lines(&snap());
        assert_eq!(
            get(&l, "hdr").value,
            "HDR10 PQ  peak 1600 / full 1000 / black 0.00 nits  HDR10 PQ, Rec.2020"
        );
        assert_eq!(get(&l, "hdr").tone, Tone::Green);
        let mut s = snap();
        s.hdr = Hdr::Off;
        assert_eq!(get(&lines(&s), "hdr").value, "off (SDR, sRGB)");
    }

    #[test]
    fn edr_warns_when_hdr_is_on_and_the_screen_has_none() {
        let mut s = snap();
        assert_eq!(get(&lines(&s), "edr").tone, Tone::Green);
        s.edr = Some((1.0, 1.0));
        let l = lines(&s);
        assert_eq!(get(&l, "edr").tone, Tone::Red);
        assert!(get(&l, "edr").value.contains("NO EDR"));
        s.hdr = Hdr::Off;
        assert_eq!(get(&lines(&s), "edr").tone, Tone::Secondary);
        s.edr = None;
        assert_eq!(get(&lines(&s), "edr").value, "screen not read");
        // Headroom not yet raised with HDR on is a yellow light.
        s.hdr = Hdr::Pq;
        s.edr = Some((1.0, 8.0));
        assert_eq!(get(&lines(&s), "edr").tone, Tone::Yellow);
    }

    #[test]
    fn ray_tracing_says_held_back_skipped_and_the_guard_state() {
        let l = lines(&snap());
        assert_eq!(
            get(&l, "rt").value,
            "Metal builds the structures (title builder not used); Metal builds 118/120 asked, 9 refits, 1.2M tris, exact BVH off"
        );
        assert_eq!(
            get(&l, "rays").value,
            "ray passes skipped (activate+shadow); guard watch; no fallback"
        );
        // Without Metal RT the title's builder is simply held back.
        let mut s = snap();
        s.metal_rt = false;
        assert!(
            get(&lines(&s), "rt")
                .value
                .starts_with("title builder held back; Metal RT off")
        );
        let mut s = snap();
        s.builder_asked = true;
        s.builder_runs = true;
        let l = lines(&s);
        assert!(get(&l, "rt").value.starts_with("title builder on;"));
        assert!(get(&l, "rays").value.starts_with("ray passes on;"));
        s.tripped = true;
        s.guard = Guard::Full;
        let l = lines(&s);
        assert_eq!(get(&l, "rays").tone, Tone::Red);
        assert!(
            get(&l, "rays")
                .value
                .contains("guard TRIPPED; fallback: no rays")
        );
        assert!(get(&l, "rt").value.starts_with("title builder dropped"));
    }

    #[test]
    fn lowered_ray_passes_and_exact_bvh_are_told() {
        let mut s = snap();
        s.rt_query = true;
        s.exact_bvh = true;
        s.ray_skip = 0;
        s.lowered = 37;
        s.rays_ran = 123_456;
        let l = lines(&s);
        assert!(get(&l, "rt").value.ends_with("exact BVH on"));
        assert_eq!(
            get(&l, "rays").value,
            "ray queries on: 37 programs lowered, 123k dispatches run, none left out; guard watch; no fallback"
        );
        s.rays_left = 40;
        s.ray_skip = 6;
        assert!(
            get(&lines(&s), "rays")
                .value
                .contains("40 left out (activate+shadow skipped)")
        );
        s.tripped = true;
        assert!(
            get(&lines(&s), "rays")
                .value
                .starts_with("ray passes skipped")
        );
    }

    #[test]
    fn metal_rt_off_failed_and_stopped_are_told_apart() {
        let mut s = snap();
        s.metal_rt = false;
        assert!(get(&lines(&s), "rt").value.ends_with("Metal RT off"));
        s.metal_rt = true;
        s.rt.failed = 2;
        let l = lines(&s);
        assert!(get(&l, "rt").value.ends_with("2 FAILED"));
        assert_eq!(get(&l, "rt").tone, Tone::Red);
        s.rt.off = true;
        assert!(
            get(&lines(&s), "rt")
                .value
                .contains("stopped after 118 builds")
        );
        assert!(
            get(&lines(&s), "rays")
                .value
                .contains("fallback: Metal RT off")
        );
    }

    #[test]
    fn lighting_and_memory_and_build_read_plainly() {
        let l = lines(&snap());
        assert_eq!(
            get(&l, "light").value,
            "ambient estimate; float rules dropped: legacy mul+denormal flush+zero order"
        );
        assert_eq!(get(&l, "mem").value, "8.0 / 40.0 GB  shared 12.0 GB");
        assert_eq!(get(&l, "build").value, "a1b2c3d  wine wine-tiles-rt");
        let mut s = snap();
        s.ambient.clear();
        s.float_rules = 0;
        s.memory = Some([38 << 30, 40 << 30, 0]);
        s.commit.clear();
        let l = lines(&s);
        assert_eq!(
            get(&l, "light").value,
            "ambient off; console float rules kept"
        );
        assert_eq!(get(&l, "mem").tone, Tone::Red);
        assert!(get(&l, "build").value.starts_with("unknown"));
        s.memory = None;
        assert_eq!(get(&lines(&s), "mem").value, "not read");
    }

    #[test]
    fn lines_survive_the_trip_and_never_overflow() {
        let l = lines(&snap());
        let bytes = encode(&l);
        assert!(bytes.len() <= INFO_BYTES);
        let back = decode(&bytes);
        assert_eq!(back.len(), l.len());
        for (b, l) in back.iter().zip(&l) {
            assert_eq!(
                (b.0.as_str(), b.1, b.2.as_str(), b.3.as_str()),
                (l.id, l.tone, l.label.as_str(), l.value.as_str())
            );
        }
        // Padding after the text and a broken line do not matter.
        let mut padded = bytes;
        padded.extend_from_slice(b"junk\n");
        padded.resize(INFO_BYTES, 0);
        assert_eq!(decode(&padded).len(), l.len());
        // A flood is cut at a whole line.
        let flood: Vec<Line> = (0..200)
            .map(|_| line("pic", "a\tb", "x".repeat(60) + "\n", Tone::Red))
            .collect();
        let cut = encode(&flood);
        assert!(cut.len() <= INFO_BYTES && cut.ends_with(b"\n"));
        assert!(decode(&cut).iter().all(|l| l.3.len() == 61));
    }

    #[test]
    fn f9_cycles_full_minimal_off() {
        assert_eq!(cycle_view(false, true), (true, true));
        assert_eq!(cycle_view(true, true), (true, false));
        assert_eq!(cycle_view(true, false), (false, false));
        let mut v = (true, true);
        for _ in 0..3 {
            v = cycle_view(v.0, v.1);
        }
        assert_eq!(v, (true, true));
    }

    #[test]
    fn names_for_the_build_line() {
        assert_eq!(
            wine_name("/a/b/wine-tiles-rt/bin/wine", "10.0"),
            "wine-tiles-rt (10.0)"
        );
        assert_eq!(wine_name("wine", ""), "");
        assert_eq!(wine_name("wine", "10.0"), "10.0");
        assert_eq!(skip_parts(0), "");
        assert_eq!(skip_parts(7), "resolve+activate+shadow");
        assert_eq!(commit_or_unknown(Some("abc")), "abc");
    }

    #[test]
    fn the_noted_facts_read_back() {
        note_asked_resolution((3840, 2160), (2560, 1440), Some(7), None, Some(2.0 / 3.0));
        let a = asked();
        assert_eq!(a.render, Some((2560, 1440)));
        assert_eq!(a.upscaler, 7);
        assert_eq!(a.own_scale, None);
        assert!((a.ffx_scale.unwrap() - 0.667).abs() < 1e-3);
        note_present((3840, 2160), (3440, 1876), (1720, 938));
        assert_eq!(present()[1], Some((3440, 1876)));
        let t = RtTally {
            asked: 5,
            built: 4,
            refits: 1,
            triangles: 99,
            failed: 0,
            off: true,
        };
        note_rt(t);
        assert_eq!(rt_tally(), t);
    }
}
