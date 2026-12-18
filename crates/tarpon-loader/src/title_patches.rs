//! `TARPON_TITLE_PATCHES=<file>[;check]` (off by default): small changes to
//! the title's code in memory, from a file the user keeps outside the
//! repository (it is about one build of one title; nothing of it belongs
//! here). `;check` verifies every entry and says what it would write, and
//! writes nothing.
//!
//! The file is TOML, one `[[patch]]` table per change:
//!
//! ```toml
//! [[patch]]
//! name = "free text for the log"
//! function = 0x1234        # RVA of the function; must start one in .pdata
//! offset = 0x56            # bytes into the function (default 0)
//! expect = "ff 15 aa bb cc dd"   # the bytes there; any other is refused
//! action = "skip-wait"
//! ```
//!
//! Actions:
//!
//! - `skip-wait`: the `expect` bytes (a call to a wait, with what is
//!   needed around it) are replaced by `xor eax, eax` (or `mov eax, result`
//!   with `result = n`, which needs 5 bytes) and NOPs: for a wait whose
//!   condition is already met, the result left in `eax` being what the wait
//!   would have returned (0, `WAIT_OBJECT_0`, by default). The window must
//!   be at least 2 bytes.
//! - `sleep-to-event`: the `expect` bytes are a call to `Sleep` (`ff 15
//!   <rel32>` through the import table, or `e8 <rel32>`): it becomes a call
//!   to a function of ours that returns when a fence of ours moved (as the
//!   title's poll wants to see) or when the `Sleep`'s time is up, whichever
//!   is first. The loop around it tests its condition again as before.
//! - `immediate`: a constant in the `expect` bytes is changed: `imm_offset`
//!   (bytes into the window), `imm_width` (1, 2, 4 or 8) and `value`.
//! - `bytes`: `replace` (hex, as long as `expect`) is written.
//!
//! Every entry is checked before anything is written: the bytes must be the
//! expected ones, the function must start at an entry of the image's
//! exception table, the window must lie inside the function, and no two
//! windows may overlap. A refused entry is logged and left alone; the others
//! apply. They are applied after the image is mapped and before the title's
//! entry runs.

use serde::Deserialize;

/// The switch.
pub const SWITCH: &str = "TARPON_TITLE_PATCHES";

/// What the switch says: the file and whether it is a check only.
pub fn wanted(value: Option<&str>) -> Option<(String, bool)> {
    let value = value?.trim();
    let (path, check) = match value.rsplit_once(';') {
        Some((path, "check")) => (path, true),
        _ => (value, false),
    };
    (!path.is_empty() && path != "0").then(|| (path.to_owned(), check))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    #[serde(default)]
    patch: Vec<Raw>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    #[serde(default)]
    name: String,
    function: u32,
    #[serde(default)]
    offset: u32,
    expect: String,
    action: String,
    result: Option<u32>,
    imm_offset: Option<usize>,
    imm_width: Option<usize>,
    value: Option<u64>,
    replace: Option<String>,
}

/// What one entry does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    SkipWait { result: u32 },
    SleepToEvent,
    Immediate { at: usize, width: usize, value: u64 },
    Bytes(Vec<u8>),
}

/// One entry of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub function: u32,
    pub offset: u32,
    pub expect: Vec<u8>,
    pub action: Action,
}

impl Entry {
    fn label(&self) -> String {
        let name = if self.name.is_empty() {
            "(unnamed)"
        } else {
            &self.name
        };
        format!("{name} at +{:#x}", self.function + self.offset)
    }
}

/// Bytes from hex words: `"48 89 5c"`, `"48895c"` or `"0x48, 0x89"`.
fn hex(text: &str) -> Result<Vec<u8>, String> {
    let digits: String = text
        .split(|c: char| c.is_whitespace() || c == ',')
        .map(|w| w.trim_start_matches("0x"))
        .collect();
    if !digits.len().is_multiple_of(2) || !digits.is_ascii() {
        return Err(format!("not whole hex bytes: {text:?}"));
    }
    (0..digits.len() / 2)
        .map(|i| {
            u8::from_str_radix(&digits[2 * i..2 * i + 2], 16)
                .map_err(|_| format!("not hex: {text:?}"))
        })
        .collect()
}

fn show(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The entries of a file's text; the first entry that does not read is the
/// error (the file is the user's own, so a mistake is told, not skipped).
pub fn parse(text: &str) -> Result<Vec<Entry>, String> {
    let file: File = toml::from_str(text).map_err(|e| e.to_string())?;
    file.patch
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let fail = |why: &str| format!("patch #{} ({}): {why}", i + 1, r.name);
            let expect = hex(&r.expect).map_err(|e| fail(&e))?;
            if expect.is_empty() {
                return Err(fail("expect is empty"));
            }
            let action = match r.action.as_str() {
                "skip-wait" => Action::SkipWait {
                    result: r.result.unwrap_or(0),
                },
                "sleep-to-event" => Action::SleepToEvent,
                "immediate" => {
                    let (Some(at), Some(width), Some(value)) = (r.imm_offset, r.imm_width, r.value)
                    else {
                        return Err(fail("immediate needs imm_offset, imm_width and value"));
                    };
                    Action::Immediate { at, width, value }
                }
                "bytes" => {
                    let replace = hex(r
                        .replace
                        .as_deref()
                        .ok_or_else(|| fail("bytes needs replace"))?)
                    .map_err(|e| fail(&e))?;
                    Action::Bytes(replace)
                }
                other => return Err(fail(&format!("unknown action {other:?}"))),
            };
            Ok(Entry {
                name: r.name,
                function: r.function,
                offset: r.offset,
                expect,
                action,
            })
        })
        .collect()
}

/// The bytes an action writes over `expect`, where it needs nothing from
/// the process (`sleep-to-event` is [`call_to`]).
pub fn replacement(entry: &Entry) -> Result<Vec<u8>, String> {
    let len = entry.expect.len();
    match &entry.action {
        Action::SkipWait { result } => {
            let mut out = if *result == 0 {
                if len < 2 {
                    return Err("skip-wait needs a window of at least 2 bytes".into());
                }
                vec![0x31, 0xc0]
            } else {
                if len < 5 {
                    return Err("skip-wait with a result needs a window of at least 5 bytes".into());
                }
                let mut v = vec![0xb8];
                v.extend_from_slice(&result.to_le_bytes());
                v
            };
            out.resize(len, 0x90);
            Ok(out)
        }
        Action::Immediate { at, width, value } => {
            if !matches!(width, 1 | 2 | 4 | 8) {
                return Err(format!("imm_width {width} is not 1, 2, 4 or 8"));
            }
            if at + width > len {
                return Err("the immediate lies outside the expected bytes".into());
            }
            if *width < 8 && *value >> (8 * width) != 0 {
                return Err(format!("value {value:#x} does not fit {width} byte(s)"));
            }
            let mut out = entry.expect.clone();
            out[*at..*at + width].copy_from_slice(&value.to_le_bytes()[..*width]);
            Ok(out)
        }
        Action::Bytes(replace) => {
            if replace.len() != len {
                return Err(format!(
                    "replace is {} bytes, expect {len}: they must match",
                    replace.len()
                ));
            }
            Ok(replace.clone())
        }
        Action::SleepToEvent => Err("sleep-to-event needs the process".into()),
    }
}

/// A call to `stub` (an offset from the image base, possibly negative) from
/// a window at `site` (an RVA) of `len` bytes: `e8 rel32`, NOPs after.
pub fn call_to(site: u32, stub: i64, len: usize) -> Result<Vec<u8>, String> {
    if len < 5 {
        return Err("a call needs a window of at least 5 bytes".into());
    }
    let rel = stub - (i64::from(site) + 5);
    let rel = i32::try_from(rel).map_err(|_| "the stub is more than 2 GiB away".to_owned())?;
    let mut out = vec![0xe8];
    out.extend_from_slice(&rel.to_le_bytes());
    out.resize(len, 0x90);
    Ok(out)
}

/// Whether `expect` is a call to a function through the import table
/// (`ff 15`) or directly (`e8`), exactly: nothing else is a `Sleep` call.
fn is_call(expect: &[u8]) -> bool {
    matches!(expect, [0xff, 0x15, _, _, _, _] | [0xe8, _, _, _, _])
}

/// The mapped image as the patches see it.
pub trait Target {
    /// `SizeOfImage`.
    fn size(&self) -> u32;
    fn read(&self, rva: u32, len: usize) -> Option<Vec<u8>>;
    fn write(&mut self, rva: u32, bytes: &[u8]) -> Result<(), String>;
    /// Gives code that jumps to `target` an address within reach of a
    /// 32-bit call from the image: its offset from the image base.
    fn stub(&mut self, target: usize) -> Result<i64, String>;

    /// The starts and ends of the functions in the exception table (read
    /// from the headers the image carries); `None` where it has none.
    fn functions(&self) -> Option<Vec<(u32, u32)>> {
        use tarpon_pe::layout::{self, dir};
        let headers = self.read(0, 0x400.min(self.size() as usize))?;
        let dd = layout::data_directory_offset(&headers, dir::EXCEPTION)?;
        let (rva, size) = (
            layout::read_u32(&headers, dd)?,
            layout::read_u32(&headers, dd + 4)?,
        );
        if rva == 0 || size == 0 {
            return None;
        }
        let table = self.read(rva, size as usize)?;
        let mut out: Vec<(u32, u32)> = table
            .as_chunks::<12>()
            .0
            .iter()
            .map(|e| {
                let u = |i: usize| u32::from_le_bytes(e[i..i + 4].try_into().unwrap());
                (u(0), u(4))
            })
            .filter(|f| f.0 != 0)
            .collect();
        out.sort_unstable();
        Some(out)
    }
}

/// What happened to one entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// The log line.
    pub line: String,
    /// Written (or, in a check, would be).
    pub ok: bool,
}

/// Applies `entries` to the image (writes nothing when `check`).
/// `poll` is the address of our function a `sleep-to-event` calls.
pub fn apply(entries: &[Entry], image: &mut dyn Target, check: bool, poll: usize) -> Vec<Report> {
    let functions = image.functions();
    let mut windows: Vec<(u32, u32, String)> = Vec::new();
    let mut stub: Option<Result<i64, String>> = None;
    let mut reports = Vec::new();
    for entry in entries {
        let label = entry.label();
        let refuse = |why: String| Report {
            line: format!("refused {label}: {why}"),
            ok: false,
        };
        let site = entry.function.wrapping_add(entry.offset);
        let len = entry.expect.len() as u32;
        let planned = (|| -> Result<Vec<u8>, String> {
            if let Some(functions) = &functions {
                let Some(&(_, end)) = functions.iter().find(|f| f.0 == entry.function) else {
                    return Err(format!(
                        "function +{:#x} does not start an entry of the exception table",
                        entry.function
                    ));
                };
                if site.checked_add(len).is_none_or(|e| e > end) {
                    return Err(format!(
                        "the window leaves the function (it ends at +{end:#x})"
                    ));
                }
            }
            if let Some((a, b, other)) = windows
                .iter()
                .find(|(a, b, _)| site < *b && *a < site + len)
            {
                return Err(format!("overlaps {other} (+{a:#x}..+{b:#x})"));
            }
            let found = image
                .read(site, entry.expect.len())
                .ok_or_else(|| "the window is outside the image".to_owned())?;
            if found != entry.expect {
                return Err(format!(
                    "expected bytes differ (found {}, expected {}): another build?",
                    show(&found),
                    show(&entry.expect)
                ));
            }
            if entry.action == Action::SleepToEvent {
                if !is_call(&entry.expect) {
                    return Err("sleep-to-event expects a call (ff 15 rel32 or e8 rel32)".into());
                }
                let stub = stub
                    .get_or_insert_with(|| image.stub(poll))
                    .clone()
                    .map_err(|e| format!("no stub for the poll: {e}"))?;
                return call_to(site, stub, entry.expect.len());
            }
            replacement(entry)
        })();
        match planned {
            Err(why) => reports.push(refuse(why)),
            Ok(bytes) => {
                windows.push((site, site + len, label.clone()));
                if check {
                    reports.push(Report {
                        line: format!(
                            "check ok {label}: {} -> {} (not written)",
                            show(&entry.expect),
                            show(&bytes)
                        ),
                        ok: true,
                    });
                } else if let Err(why) = image.write(site, &bytes) {
                    reports.push(refuse(format!("not written: {why}")));
                } else {
                    reports.push(Report {
                        line: format!(
                            "applied {label}: {} -> {}",
                            show(&entry.expect),
                            show(&bytes)
                        ),
                        ok: true,
                    });
                }
            }
        }
    }
    reports
}

/// The patches of the file the switch names, applied to the image mapped at
/// `base` (or only checked): the log lines.
#[cfg(windows)]
pub fn apply_live(
    base: u64,
    size_of_image: u32,
    path: &str,
    check: bool,
    poll: usize,
) -> Vec<String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => return vec![format!("not read ({e})")],
    };
    let entries = match parse(&text) {
        Ok(e) => e,
        Err(e) => return vec![format!("not applied: {e}")],
    };
    let mut live = live::Live {
        base,
        size: size_of_image,
        stub: None,
    };
    let mut lines = vec![format!(
        "{} entries from the file, {}",
        entries.len(),
        if check { "checking only" } else { "applying" }
    )];
    lines.extend(
        apply(&entries, &mut live, check, poll)
            .into_iter()
            .map(|r| r.line),
    );
    lines
}

#[cfg(windows)]
mod live {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::Target;

    pub(super) struct Live {
        pub base: u64,
        pub size: u32,
        pub stub: Option<u64>,
    }

    impl Target for Live {
        fn size(&self) -> u32 {
            self.size
        }

        fn read(&self, rva: u32, len: usize) -> Option<Vec<u8>> {
            let end = u64::from(rva).checked_add(len as u64)?;
            if end > u64::from(self.size) {
                return None;
            }
            // SAFETY: inside the mapped image.
            Some(
                unsafe {
                    std::slice::from_raw_parts((self.base + u64::from(rva)) as *const u8, len)
                }
                .to_vec(),
            )
        }

        fn write(&mut self, rva: u32, bytes: &[u8]) -> Result<(), String> {
            let at = (self.base + u64::from(rva)) as *mut u8;
            let mut old = 0;
            // SAFETY: the title's code inside the mapped image, writable for
            // the moment of the write; nothing of the title has run.
            unsafe {
                if VirtualProtect(at.cast(), bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                    return Err("the page could not be made writable".into());
                }
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len());
                VirtualProtect(at.cast(), bytes.len(), old, &mut old);
                FlushInstructionCache(GetCurrentProcess(), at.cast(), bytes.len());
            }
            Ok(())
        }

        fn stub(&mut self, target: usize) -> Result<i64, String> {
            if let Some(at) = self.stub {
                return Ok(at as i64 - self.base as i64);
            }
            // `jmp [rip+0]` and the address, in a page within 2 GiB of the
            // image (past its end, else before its start).
            let mut code = vec![0xff, 0x25, 0, 0, 0, 0];
            code.extend_from_slice(&(target as u64).to_le_bytes());
            let end = (self.base + u64::from(self.size)).next_multiple_of(0x1_0000);
            let candidates = (0..4096u64)
                .map(|k| end + k * 0x1_0000)
                .chain((1..4096u64).map(|k| self.base.saturating_sub(k * 0x1_0000)));
            for hint in candidates {
                if hint == 0 || hint.abs_diff(self.base) > 0x7000_0000 {
                    continue;
                }
                // SAFETY: a fresh page at a hinted address; it is ours.
                let page = unsafe {
                    VirtualAlloc(
                        hint as *const _,
                        0x1000,
                        MEM_RESERVE | MEM_COMMIT,
                        PAGE_EXECUTE_READWRITE,
                    )
                };
                if page as u64 != hint {
                    continue;
                }
                // SAFETY: the page is ours and large enough.
                unsafe {
                    std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast::<u8>(), code.len());
                    let mut old = 0;
                    VirtualProtect(page, 0x1000, PAGE_EXECUTE_READ, &mut old);
                    FlushInstructionCache(GetCurrentProcess(), page, code.len());
                }
                self.stub = Some(hint);
                return Ok(hint as i64 - self.base as i64);
            }
            Err("no page within reach of the image".into())
        }
    }
}

/// Redirects the direct call (`e8 rel32`) at `site` from where it goes to
/// `target`, a function of ours (reached through a stub within 2 GiB of the
/// image): `expect` is the call as the title has it, any other bytes are
/// refused. Returns the original callee's RVA, to be called by the hook.
pub fn hook_call(
    image: &mut dyn Target,
    site: u32,
    expect: &[u8],
    target: usize,
) -> Result<u32, String> {
    let [0xe8, a, b, c, d] = *expect else {
        return Err("a hook expects a direct call (e8 rel32)".into());
    };
    let found = image
        .read(site, 5)
        .ok_or_else(|| "the site is outside the image".to_owned())?;
    if found != expect {
        return Err(format!(
            "expected bytes differ (found {}, expected {}): another build?",
            show(&found),
            show(expect)
        ));
    }
    let callee = (i64::from(site) + 5 + i64::from(i32::from_le_bytes([a, b, c, d]))) as u32;
    let stub = image.stub(target)?;
    let bytes = call_to(site, stub, 5)?;
    image.write(site, &bytes)?;
    Ok(callee)
}

/// [`hook_call`] on the image mapped at `base`.
#[cfg(windows)]
pub fn hook_call_live(
    base: u64,
    size_of_image: u32,
    site: u32,
    expect: &[u8],
    target: usize,
) -> Result<u32, String> {
    let mut live = live::Live {
        base,
        size: size_of_image,
        stub: None,
    };
    hook_call(&mut live, site, expect, target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarpon_pe::builder::{CODE, DATA, PeBuilder};
    use tarpon_pe::layout::dir;

    /// The image as one flat buffer, rva by rva, with room for a stub after
    /// its end.
    struct Flat {
        mem: Vec<u8>,
        stubbed: Option<usize>,
        writes: Vec<u32>,
    }

    impl Flat {
        fn new(bytes: &[u8]) -> Flat {
            let info = tarpon_pe::ImageInfo::parse(bytes).unwrap();
            let mut mem = vec![0u8; info.size_of_image as usize + 0x1000];
            mem[..0x200].copy_from_slice(&bytes[..0x200]);
            for s in &info.sections {
                let len = s.virtual_size as usize;
                let at = s.file_offset as usize;
                mem[s.rva as usize..s.rva as usize + len].copy_from_slice(&bytes[at..at + len]);
            }
            Flat {
                mem,
                stubbed: None,
                writes: Vec::new(),
            }
        }
    }

    impl Target for Flat {
        fn size(&self) -> u32 {
            self.mem.len() as u32 - 0x1000
        }
        fn read(&self, rva: u32, len: usize) -> Option<Vec<u8>> {
            let end = rva as usize + len;
            (end <= self.size() as usize).then(|| self.mem[rva as usize..end].to_vec())
        }
        fn write(&mut self, rva: u32, bytes: &[u8]) -> Result<(), String> {
            self.writes.push(rva);
            self.mem[rva as usize..rva as usize + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }
        fn stub(&mut self, target: usize) -> Result<i64, String> {
            self.stubbed = Some(target);
            Ok(i64::from(self.size()))
        }
    }

    /// Code at 0x1000: f1 `0x1000..0x1040`, f2 `0x1040..0x1060`.
    /// f1 holds `call [rip+..]` (ff 15) at +0x10, a `mov ecx, 2` frames
    /// constant at +0x20 and a `call rel32` at +0x30.
    fn image() -> Flat {
        let mut text = vec![0xccu8; 0x100];
        text[0x10..0x16].copy_from_slice(&[0xff, 0x15, 0x11, 0x22, 0x33, 0x44]);
        text[0x20..0x25].copy_from_slice(&[0xb9, 0x02, 0x00, 0x00, 0x00]);
        text[0x30..0x35].copy_from_slice(&[0xe8, 0x01, 0x02, 0x03, 0x04]);
        let mut pdata = Vec::new();
        for (b, e) in [(0x1000u32, 0x1040u32), (0x1040, 0x1060)] {
            for v in [b, e, 0x3000] {
                pdata.extend_from_slice(&v.to_le_bytes());
            }
        }
        let bytes = PeBuilder::new()
            .section(".text", 0x1000, &text, CODE)
            .section(".pdata", 0x2000, &pdata, DATA)
            .directory(dir::EXCEPTION, 0x2000, pdata.len() as u32)
            .build();
        Flat::new(&bytes)
    }

    fn entries(text: &str) -> Vec<Entry> {
        parse(text).unwrap()
    }

    #[test]
    fn the_switch_names_a_file_and_maybe_a_check() {
        assert_eq!(wanted(None), None);
        assert_eq!(wanted(Some("")), None);
        assert_eq!(wanted(Some("0")), None);
        assert_eq!(
            wanted(Some("Z:\\p\\a.toml")),
            Some(("Z:\\p\\a.toml".into(), false))
        );
        assert_eq!(
            wanted(Some("/p/a.toml;check")),
            Some(("/p/a.toml".into(), true))
        );
        assert_eq!(wanted(Some(";check")), None);
    }

    #[test]
    fn a_file_reads_into_entries_and_a_mistake_is_told() {
        let e = entries(
            r#"
            [[patch]]
            name = "a"
            function = 0x1000
            offset = 0x10
            expect = "ff 15 11 22 33 44"
            action = "skip-wait"
            [[patch]]
            function = 4096
            expect = "0x48,0x89"
            action = "bytes"
            replace = "9090"
            "#,
        );
        assert_eq!(e.len(), 2);
        assert_eq!(e[0].action, Action::SkipWait { result: 0 });
        assert_eq!(e[1].expect, vec![0x48, 0x89]);
        for bad in [
            "[[patch]]\nfunction = 1\nexpect = \"zz\"\naction = \"bytes\"\nreplace = \"90\"",
            "[[patch]]\nfunction = 1\nexpect = \"90\"\naction = \"explode\"",
            "[[patch]]\nfunction = 1\nexpect = \"90\"\naction = \"immediate\"",
            "[[patch]]\nfunction = 1\nexpect = \"\"\naction = \"bytes\"\nreplace = \"\"",
            "[[patch]]\nfunction = 1\nexpect = \"90\"\naction = \"bytes\"\nreplace = \"90\"\nsurprise = 1",
            "not toml [",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_three_actions_write_what_they_say() {
        let mut img = image();
        let e = entries(
            r#"
            [[patch]]
            name = "skip"
            function = 0x1000
            offset = 0x10
            expect = "ff 15 11 22 33 44"
            action = "skip-wait"
            [[patch]]
            name = "frames"
            function = 0x1000
            offset = 0x20
            expect = "b9 02 00 00 00"
            action = "immediate"
            imm_offset = 1
            imm_width = 4
            value = 3
            [[patch]]
            name = "poll"
            function = 0x1000
            offset = 0x30
            expect = "e8 01 02 03 04"
            action = "sleep-to-event"
            "#,
        );
        let reports = apply(&e, &mut img, false, 0xdead_0000);
        assert!(reports.iter().all(|r| r.ok), "{reports:?}");
        assert_eq!(
            img.mem[0x1010..0x1016],
            [0x31, 0xc0, 0x90, 0x90, 0x90, 0x90]
        );
        assert_eq!(img.mem[0x1020..0x1025], [0xb9, 0x03, 0x00, 0x00, 0x00]);
        // The stub sits at the image's end (0x3000): rel32 = 0x3000 - 0x1035.
        let rel = (0x3000i32 - 0x1035).to_le_bytes();
        assert_eq!(img.mem[0x1030], 0xe8);
        assert_eq!(img.mem[0x1031..0x1035], rel);
        assert_eq!(img.stubbed, Some(0xdead_0000));
        assert!(
            reports[0]
                .line
                .starts_with("applied skip at +0x1010: ff 15"),
            "{}",
            reports[0].line
        );
    }

    #[test]
    fn wrong_bytes_refuse_and_leave_the_rest() {
        let mut img = image();
        let e = entries(
            r#"
            [[patch]]
            name = "other build"
            function = 0x1000
            offset = 0x10
            expect = "ff 15 00 00 00 00"
            action = "skip-wait"
            [[patch]]
            name = "fine"
            function = 0x1000
            offset = 0x20
            expect = "b9 02 00 00 00"
            action = "bytes"
            replace = "b9 05 00 00 00"
            "#,
        );
        let reports = apply(&e, &mut img, false, 0);
        assert!(!reports[0].ok);
        assert!(
            reports[0].line.contains("refused other build at +0x1010: expected bytes differ (found ff 15 11 22 33 44, expected ff 15 00 00 00 00)"),
            "{}",
            reports[0].line
        );
        assert!(reports[1].ok);
        assert_eq!(img.mem[0x1010], 0xff, "not written");
        assert_eq!(img.mem[0x1021], 5);
    }

    #[test]
    fn check_writes_nothing_and_says_what_it_would() {
        let mut img = image();
        let before = img.mem.clone();
        let e = entries(
            "[[patch]]\nname = \"c\"\nfunction = 0x1000\noffset = 0x10\nexpect = \"ff 15 11 22 33 44\"\naction = \"skip-wait\"\nresult = 258\n",
        );
        let reports = apply(&e, &mut img, true, 0);
        assert!(reports[0].ok);
        assert_eq!(
            reports[0].line,
            "check ok c at +0x1010: ff 15 11 22 33 44 -> b8 02 01 00 00 90 (not written)"
        );
        assert_eq!(img.mem, before);
        assert!(img.writes.is_empty());
    }

    #[test]
    fn a_function_that_starts_nothing_or_a_window_that_leaves_it_is_refused() {
        let mut img = image();
        let e = entries(
            r#"
            [[patch]]
            name = "inside a function"
            function = 0x1010
            expect = "ff 15 11 22 33 44"
            action = "skip-wait"
            [[patch]]
            name = "leaves"
            function = 0x1000
            offset = 0x3c
            expect = "cc cc cc cc cc"
            action = "bytes"
            replace = "9090909090"
            "#,
        );
        let reports = apply(&e, &mut img, false, 0);
        assert!(
            reports[0]
                .line
                .contains("does not start an entry of the exception table"),
            "{}",
            reports[0].line
        );
        assert!(
            reports[1]
                .line
                .contains("leaves the function (it ends at +0x1040)"),
            "{}",
            reports[1].line
        );
    }

    #[test]
    fn overlapping_windows_and_bad_actions_are_refused() {
        let mut img = image();
        let e = entries(
            r#"
            [[patch]]
            name = "first"
            function = 0x1000
            offset = 0x10
            expect = "ff 15 11 22 33 44"
            action = "skip-wait"
            [[patch]]
            name = "second"
            function = 0x1000
            offset = 0x12
            expect = "11 22"
            action = "bytes"
            replace = "9090"
            [[patch]]
            name = "not a call"
            function = 0x1000
            offset = 0x20
            expect = "b9 02 00 00 00"
            action = "sleep-to-event"
            [[patch]]
            name = "too wide"
            function = 0x1000
            offset = 0x20
            expect = "b9 02 00 00 00"
            action = "immediate"
            imm_offset = 3
            imm_width = 4
            value = 1
            "#,
        );
        let r = apply(&e, &mut img, false, 0);
        assert!(r[0].ok);
        assert!(
            r[1].line.contains("overlaps first at +0x1010"),
            "{}",
            r[1].line
        );
        assert!(r[2].line.contains("expects a call"), "{}", r[2].line);
        assert!(
            r[3].line.contains("outside the expected bytes"),
            "{}",
            r[3].line
        );
    }

    /// The live target on a mapping that stands in for the image: patches
    /// land in it, and the stub of a poll is reachable by a 32-bit call.
    #[cfg(windows)]
    #[test]
    fn a_mapped_image_is_patched_through_a_file() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let flat = image();
        let size = flat.size();
        // SAFETY: a fresh region of ours.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                size as usize,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            )
        } as u64;
        assert_ne!(base, 0);
        // SAFETY: the region is `size` bytes and ours.
        unsafe { std::ptr::copy_nonoverlapping(flat.mem.as_ptr(), base as *mut u8, size as usize) };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("patches.toml");
        std::fs::write(
            &path,
            "[[patch]]\nname = \"p\"\nfunction = 0x1000\noffset = 0x30\nexpect = \"e8 01 02 03 04\"\naction = \"sleep-to-event\"\n\
             [[patch]]\nname = \"w\"\nfunction = 0x1000\noffset = 0x10\nexpect = \"ff 15 11 22 33 44\"\naction = \"skip-wait\"\n",
        )
        .unwrap();
        let path = path.to_str().unwrap();
        // A check changes nothing.
        let lines = apply_live(base, size, path, true, 0x1234_5678);
        assert!(
            lines.iter().any(|l| l.starts_with("check ok w at +0x1010")),
            "{lines:?}"
        );
        // SAFETY: inside the region.
        assert_eq!(unsafe { *((base + 0x1010) as *const u8) }, 0xff);
        let lines = apply_live(base, size, path, false, 0x1234_5678);
        assert!(
            lines.iter().any(|l| l.starts_with("applied p at +0x1030")),
            "{lines:?}"
        );
        // SAFETY: inside the region.
        let (call, xor) = unsafe {
            (
                std::slice::from_raw_parts((base + 0x1030) as *const u8, 5).to_vec(),
                std::slice::from_raw_parts((base + 0x1010) as *const u8, 2).to_vec(),
            )
        };
        assert_eq!(xor, vec![0x31, 0xc0]);
        assert_eq!(call[0], 0xe8);
        // The call lands on a page whose code jumps through our address.
        let target = (base + 0x1035).wrapping_add_signed(i64::from(i32::from_le_bytes(
            call[1..5].try_into().unwrap(),
        )));
        // SAFETY: the stub page was just made by the patch.
        let stub = unsafe { std::slice::from_raw_parts(target as *const u8, 14) };
        assert_eq!(stub[..6], [0xff, 0x25, 0, 0, 0, 0]);
        assert_eq!(
            u64::from_le_bytes(stub[6..14].try_into().unwrap()),
            0x1234_5678
        );
        // A file that is not there is told.
        assert!(apply_live(base, size, "no-such-file.toml", true, 0)[0].starts_with("not read"));
    }

    #[test]
    fn replacements_by_hand() {
        let e = |expect: &[u8], action| Entry {
            name: String::new(),
            function: 0,
            offset: 0,
            expect: expect.to_vec(),
            action,
        };
        assert_eq!(
            replacement(&e(&[1, 2, 3], Action::SkipWait { result: 0 })).unwrap(),
            vec![0x31, 0xc0, 0x90]
        );
        assert!(replacement(&e(&[1], Action::SkipWait { result: 0 })).is_err());
        assert!(replacement(&e(&[1, 2, 3], Action::SkipWait { result: 7 })).is_err());
        assert!(
            replacement(&e(
                &[0; 4],
                Action::Immediate {
                    at: 0,
                    width: 1,
                    value: 256
                }
            ))
            .is_err()
        );
        assert!(replacement(&e(&[0; 4], Action::Bytes(vec![1]))).is_err());
        // A stub below the image is a negative offset.
        assert_eq!(
            call_to(0x1000, -0x1000, 6).unwrap(),
            vec![0xe8, 0xfb, 0xdf, 0xff, 0xff, 0x90]
        );
        assert!(call_to(0x1000, 1 << 40, 5).is_err());
        assert!(call_to(0x1000, 0, 4).is_err());
    }

    #[test]
    fn a_hook_redirects_a_direct_call_and_gives_back_the_callee() {
        let mut flat = Flat {
            mem: vec![0u8; 0x3000],
            stubbed: None,
            writes: Vec::new(),
        };
        // call +0x1500 from +0x1000
        let rel = (0x1500i64 - (0x1000 + 5)) as i32;
        let mut call = vec![0xe8];
        call.extend(rel.to_le_bytes());
        flat.mem[0x1000..0x1005].copy_from_slice(&call);
        let callee = hook_call(&mut flat, 0x1000, &call, 0x1234_5678).unwrap();
        assert_eq!(callee, 0x1500);
        assert_eq!(flat.mem[0x1000], 0xe8);
        assert_ne!(&flat.mem[0x1000..0x1005], &call[..], "call now goes to the stub");
        // wrong bytes are refused and nothing is written
        let mut other = call.clone();
        other[1] ^= 1;
        let before = flat.mem.clone();
        assert!(hook_call(&mut flat, 0x1000, &other, 1).is_err());
        assert_eq!(flat.mem, before);
        // not a direct call
        assert!(hook_call(&mut flat, 0x1000, &[0xff, 0x15, 0, 0, 0], 1).is_err());
    }
}
