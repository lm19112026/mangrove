//! A DXIL shader's entry point name, for the converter, which needs it.
//! Our own translations name theirs `main`; other people's shaders
//! (AMD's FidelityFX upscaler names its compute shaders' `CS`) carry theirs
//! in the container's pipeline state validation part (`PSV0`, version 3 and
//! later: `EntryFunctionName`, an offset into its string table).

use std::ffi::CString;

/// The names to try for `dxil`'s entry point, in order: the one its `PSV0`
/// part names (if any), then `main`, then the other names its string table
/// holds, then `CS`; each once.
pub(crate) fn candidates(dxil: &[u8]) -> Vec<CString> {
    let mut names: Vec<String> = Vec::new();
    let mut push = |n: &str| {
        if !n.is_empty() && !names.iter().any(|m| m == n) {
            names.push(n.to_owned());
        }
    };
    let psv = psv0(dxil);
    if let Some((entry, _)) = &psv
        && let Some(e) = entry
    {
        push(e);
    }
    push("main");
    if let Some((_, strings)) = &psv {
        for s in strings {
            push(s);
        }
    }
    push("CS");
    names
        .into_iter()
        .filter_map(|n| CString::new(n).ok())
        .collect()
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// The `PSV0` part's entry point name (version 3 and later) and the
/// strings of its string table.
fn psv0(dxil: &[u8]) -> Option<(Option<String>, Vec<String>)> {
    if dxil.get(0..4)? != b"DXBC" {
        return None;
    }
    let parts = u32_at(dxil, 28)? as usize;
    let part = (0..parts.min(64)).find_map(|i| {
        let at = u32_at(dxil, 32 + 4 * i)? as usize;
        (dxil.get(at..at + 4)? == b"PSV0").then_some(at)
    })?;
    let size = u32_at(dxil, part + 4)? as usize;
    let p = dxil.get(part + 8..part + 8 + size)?;
    // The runtime info, its size first (24 bytes in version 0, 36 in 1,
    // 48 in 2, 52 in 3, which adds the entry point's string offset).
    let info = u32_at(p, 0)? as usize;
    let mut at = 4 + info;
    let resources = u32_at(p, at)? as usize;
    at += 4;
    if resources > 0 {
        let each = u32_at(p, at)? as usize;
        at += 4 + resources.checked_mul(each)?;
    }
    if info < 36 {
        return Some((None, Vec::new()));
    }
    let table = u32_at(p, at)? as usize;
    at += 4;
    let strings = p.get(at..at.checked_add(table)?)?;
    let at_offset = |o: usize| {
        let s = strings.get(o..)?;
        let end = s.iter().position(|&c| c == 0)?;
        std::str::from_utf8(&s[..end]).ok().map(str::to_owned)
    };
    let entry = (info >= 52)
        .then(|| u32_at(p, 4 + 48))
        .flatten()
        .and_then(|o| at_offset(o as usize));
    let all = strings
        .split(|&c| c == 0)
        .filter(|s| !s.is_empty())
        .filter_map(|s| std::str::from_utf8(s).ok().map(str::to_owned))
        .collect();
    Some((entry, all))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A container with a `PSV0` part of version 3 naming `CS`, its string
    /// table also holding a semantic.
    fn container(entry_offset: u32) -> Vec<u8> {
        let mut psv = Vec::new();
        psv.extend(52u32.to_le_bytes());
        let mut info = vec![0u8; 52];
        info[48..52].copy_from_slice(&entry_offset.to_le_bytes());
        psv.extend(info);
        psv.extend(0u32.to_le_bytes()); // no resources
        let table = b"SV_Target\0CS\0\0\0\0";
        psv.extend((table.len() as u32).to_le_bytes());
        psv.extend(table);
        let mut c = Vec::new();
        c.extend(b"DXBC");
        c.extend([0u8; 16]);
        c.extend(1u32.to_le_bytes());
        let header = 32 + 4;
        c.extend(((header + 8 + psv.len()) as u32).to_le_bytes());
        c.extend(1u32.to_le_bytes());
        c.extend((header as u32).to_le_bytes());
        c.extend(b"PSV0");
        c.extend((psv.len() as u32).to_le_bytes());
        c.extend(psv);
        c
    }

    #[test]
    fn the_entry_point_comes_from_psv0_then_main() {
        let names: Vec<String> = candidates(&container(10))
            .into_iter()
            .map(|c| c.into_string().unwrap())
            .collect();
        assert_eq!(names, ["CS", "main", "SV_Target"]);
        // No container: main, then CS.
        let names: Vec<String> = candidates(b"not a container")
            .into_iter()
            .map(|c| c.into_string().unwrap())
            .collect();
        assert_eq!(names, ["main", "CS"]);
    }
}
