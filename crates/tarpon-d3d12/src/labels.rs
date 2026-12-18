//! Names for Metal's encoders and command buffers (`TARPON_ENCODER_LABELS=1`,
//! off by default), so an Instruments Metal System Trace or an Xcode GPU
//! capture shows what each encoder ran instead of "Compute Command 0".
//!
//! The names are those the profile keeps (`TARPON_D3D12_PROFILE`): "cs
//! <hash>" for a compute shader, "<targets> first ps <hash>" for a pass,
//! "copy ..." for copies; plus the title's PIX event (`BeginEvent`,
//! `SetMarker`) open at the time, which is recorded in the command list as
//! [`crate::Cmd::Event`] only with the switch on. With the switch off nothing
//! is recorded, built or sent: each site asks [`on`] first.

use std::sync::{Arc, OnceLock};

/// Whether encoders and command buffers get the names above
/// (`TARPON_ENCODER_LABELS=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_ENCODER_LABELS").is_ok_and(|v| v == "1") || crate::submit::enctime()
    })
}

/// A title's PIX event as the command list records it.
#[derive(Debug, Clone)]
pub enum Event {
    /// `BeginEvent`: opens an event of this name.
    Begin(Arc<str>),
    /// `EndEvent`.
    End,
    /// `SetMarker`: a name for the next work only.
    Marker(Arc<str>),
}

/// The most events kept open (an unbalanced title cannot grow it).
const MAX_OPEN: usize = 64;
/// The most work names an encoder's label lists before it counts the rest.
const LISTED: usize = 3;
/// The longest label.
const MAX_LABEL: usize = 240;

/// The names of the open encoder and command buffer, and the title's open
/// events.
#[derive(Default)]
pub(crate) struct Names {
    events: Vec<Arc<str>>,
    marker: Option<Arc<str>>,
    encoder: Group,
    buffer: Group,
}

/// What one encoder (or command buffer) has run.
#[derive(Default)]
struct Group {
    kind: &'static str,
    serial: u64,
    names: Vec<String>,
    extra: u32,
    event: Option<Arc<str>>,
}

impl Group {
    fn begin(&mut self, kind: &'static str, serial: u64) {
        self.kind = kind;
        self.serial = serial;
        self.names.clear();
        self.extra = 0;
        self.event = None;
    }

    /// Adds `name` (a repeat of the last one adds nothing); whether the label
    /// changed.
    fn add(&mut self, name: &str, event: Option<&Arc<str>>) -> bool {
        let new_event = event != self.event.as_ref();
        if new_event {
            self.event = event.cloned();
        }
        if self.names.last().is_some_and(|n| n == name) {
            return new_event;
        }
        if self.names.len() < LISTED {
            self.names.push(name.to_owned());
        } else {
            self.extra += 1;
        }
        true
    }

    fn label(&self) -> String {
        compose(
            self.kind,
            self.serial,
            self.event.as_deref(),
            &self.names,
            self.extra,
        )
    }
}

impl Names {
    /// The event a piece of work is named under: a marker (used once) or the
    /// innermost open event.
    fn current(&mut self) -> Option<Arc<str>> {
        self.marker.take().or_else(|| self.events.last().cloned())
    }

    /// Notes the title's event.
    pub(crate) fn event(&mut self, event: &Event) {
        match event {
            Event::Begin(name) => {
                if self.events.len() < MAX_OPEN {
                    self.events.push(name.clone());
                }
            }
            Event::End => {
                self.events.pop();
            }
            Event::Marker(name) => self.marker = Some(name.clone()),
        }
    }

    /// What the open encoder ran, for the per-encoder GPU time
    /// (`TARPON_D3D12_ENCTIME=1`): "kind [event] names (+n)", no serial, so
    /// the same work in every frame adds up under one line.
    pub(crate) fn encoder_what(&self) -> String {
        let g = &self.encoder;
        let mut s = g.kind.to_owned();
        if let Some(e) = g.event.as_deref() {
            s += &format!(" [{e}]");
        }
        if !g.names.is_empty() {
            s += ": ";
            s += &g.names.join(", ");
        }
        if g.extra > 0 {
            s += &format!(" (+{})", g.extra);
        }
        s
    }

    /// A new command buffer `serial`.
    pub(crate) fn begin_buffer(&mut self, serial: u64) {
        self.buffer.begin("command buffer", serial);
    }

    /// A new encoder of `kind`, number `serial`.
    pub(crate) fn begin_encoder(&mut self, kind: &'static str, serial: u64) {
        self.encoder.begin(kind, serial);
    }

    /// `name` ran in the open encoder (and so in its command buffer): the
    /// encoder's label if it changed, then the command buffer's.
    pub(crate) fn work(&mut self, name: &str) -> (Option<String>, Option<String>) {
        let event = self.current();
        let encoder = self
            .encoder
            .add(name, event.as_ref())
            .then(|| self.encoder.label());
        let buffer = self
            .buffer
            .add(name, event.as_ref())
            .then(|| self.buffer.label());
        (encoder, buffer)
    }
}

/// "kind serial [event] name, name (+n)", cut at [`MAX_LABEL`] bytes.
pub(crate) fn compose(
    kind: &str,
    serial: u64,
    event: Option<&str>,
    names: &[String],
    extra: u32,
) -> String {
    let mut s = format!("{kind} {serial}");
    if let Some(e) = event {
        s += &format!(" [{e}]");
    }
    if !names.is_empty() {
        s += ": ";
        s += &names.join(", ");
    }
    if extra > 0 {
        s += &format!(" (+{extra})");
    }
    if s.len() > MAX_LABEL {
        let mut cut = MAX_LABEL;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
    }
    s
}

/// The name in a PIX event's data: `metadata` 0 is a UTF-16 string, 1 an
/// ANSI one, 2 PIX's encoded blob (a header word, perhaps a color word, a
/// string-info word, then the text), whose text is looked for after the
/// header words. `None` without a name.
pub(crate) fn decode_event(metadata: u32, data: &[u8]) -> Option<String> {
    let text = match metadata {
        0 => utf16(data),
        1 => ansi(data),
        2 => blob(data),
        _ => None,
    }?;
    let text = text.trim().to_owned();
    (!text.is_empty()).then_some(text)
}

fn printable(b: u8) -> bool {
    (0x20..0x7f).contains(&b)
}

fn ansi(data: &[u8]) -> Option<String> {
    let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    let s = &data[..end];
    (!s.is_empty() && s.iter().all(|&b| printable(b))).then(|| String::from_utf8_lossy(s).into())
}

fn utf16(data: &[u8]) -> Option<String> {
    let units: Vec<u16> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .take_while(|&u| u != 0)
        .collect();
    (!units.is_empty()).then(|| String::from_utf16_lossy(&units))
}

fn blob(data: &[u8]) -> Option<String> {
    // The header word, then a color word and the string-info word (or only
    // the string-info word): the text starts at the second or third word.
    for start in [16, 24, 8] {
        let Some(rest) = data.get(start..) else {
            continue;
        };
        if rest.len() >= 2
            && printable(rest[0])
            && rest[1] == 0
            && let Some(s) = utf16(rest)
        {
            return Some(s);
        }
        let run = rest.iter().take_while(|&&b| printable(b)).count();
        if run >= 3 {
            return ansi(rest);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide(s: &str) -> Vec<u8> {
        s.encode_utf16()
            .chain([0])
            .flat_map(u16::to_le_bytes)
            .collect()
    }

    #[test]
    fn plain_events_decode() {
        assert_eq!(
            decode_event(0, &wide("Shadows")).as_deref(),
            Some("Shadows")
        );
        assert_eq!(decode_event(1, b"Water\0junk").as_deref(), Some("Water"));
        assert_eq!(decode_event(1, b"\0"), None);
        assert_eq!(decode_event(7, b"x"), None);
    }

    #[test]
    fn a_blob_gives_its_text_after_the_header_words() {
        // Header, color, string info, then ANSI text.
        let mut b = Vec::new();
        b.extend_from_slice(&0x0123_4567_89ab_cdefu64.to_le_bytes());
        b.extend_from_slice(&0xff00_ff00u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(b"GBuffer\0");
        assert_eq!(decode_event(2, &b).as_deref(), Some("GBuffer"));
        // Header, string info, then UTF-16 text (no color).
        let mut b = Vec::new();
        b.extend_from_slice(&5u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&wide("Sky"));
        assert_eq!(decode_event(2, &b).as_deref(), Some("Sky"));
        assert_eq!(decode_event(2, &[0; 8]), None);
    }

    #[test]
    fn a_label_names_the_event_and_the_work() {
        let names = vec!["cs ab12".to_string(), "cs cd34".to_string()];
        assert_eq!(
            compose("compute", 7, None, &names, 0),
            "compute 7: cs ab12, cs cd34"
        );
        assert_eq!(
            compose("compute", 7, Some("Lighting"), &names, 4),
            "compute 7 [Lighting]: cs ab12, cs cd34 (+4)"
        );
        assert!(compose("pass", 1, None, &["x".repeat(1000)], 0).len() <= MAX_LABEL);
    }

    #[test]
    fn the_encoder_what_has_no_serial_so_frames_add_up() {
        let mut a = Names::default();
        a.begin_encoder("compute", 2);
        a.event(&Event::Begin("Lighting".into()));
        a.work("cs a");
        a.work("cs b");
        let mut b = Names::default();
        b.begin_encoder("compute", 99);
        b.event(&Event::Begin("Lighting".into()));
        b.work("cs a");
        b.work("cs b");
        assert_eq!(a.encoder_what(), "compute [Lighting]: cs a, cs b");
        assert_eq!(a.encoder_what(), b.encoder_what());
        a.begin_encoder("", 0);
        assert_eq!(a.encoder_what(), "");
    }

    #[test]
    fn work_is_listed_up_to_three_then_counted_and_repeats_are_free() {
        let mut n = Names::default();
        n.begin_buffer(1);
        n.begin_encoder("compute", 2);
        assert_eq!(n.work("cs a").0.as_deref(), Some("compute 2: cs a"));
        assert_eq!(n.work("cs a").0, None, "a repeat changes nothing");
        n.work("cs b");
        n.work("cs c");
        assert_eq!(
            n.work("cs d").0.as_deref(),
            Some("compute 2: cs a, cs b, cs c (+1)")
        );
        n.begin_encoder("pass", 3);
        assert_eq!(n.work("cs a").0.as_deref(), Some("pass 3: cs a"));
    }

    #[test]
    fn events_nest_and_a_marker_is_used_once() {
        let mut n = Names::default();
        n.begin_encoder("compute", 1);
        n.event(&Event::Begin("Frame".into()));
        n.event(&Event::Begin("Shadows".into()));
        assert_eq!(
            n.work("cs a").0.as_deref(),
            Some("compute 1 [Shadows]: cs a")
        );
        n.event(&Event::End);
        assert_eq!(
            n.work("cs b").0.as_deref(),
            Some("compute 1 [Frame]: cs a, cs b")
        );
        n.event(&Event::Marker("Here".into()));
        assert!(n.work("cs c").0.unwrap().contains("[Here]"));
        assert!(n.work("cs c").0.unwrap().contains("[Frame]"));
    }
}
