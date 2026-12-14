//! addrlib's `gfx10SwizzlePattern.h` read as text, for the `gen_xor_tables` and `xor_reference`
//! examples: what their Python originals in BareMetalVI (`tools/swizzle/`, cc4ca217 by
//! LakshanSivakumar, GPL-3.0) did with regular expressions, by hand, so that the repository keeps
//! to Rust (and to the asset policy's file types).

fn word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// `[...]` at the start of `text`: what follows it.
fn brackets(text: &str) -> Option<&str> {
    let rest = text.strip_prefix('[')?;
    Some(&rest[rest.find(']')? + 1..])
}

/// The initializer of the array `name` (`name[...] = {` or `name[...][...] = {`, `name` a whole
/// word) up to the first line that starts with `};`: the text between, as
/// `\bname\[[^\]]*\](?:\[[^\]]*\])?\s*=\s*\{(.*?)\n\};` matches it.
pub fn body<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let mut from = 0;
    while let Some(i) = text[from..].find(name) {
        let at = from + i;
        from = at + name.len();
        if at > 0 && word(text.as_bytes()[at - 1]) {
            continue;
        }
        let Some(rest) = brackets(&text[from..]) else {
            continue;
        };
        let rest = brackets(rest).unwrap_or(rest).trim_start();
        let Some(rest) = rest.strip_prefix('=').map(str::trim_start) else {
            continue;
        };
        let Some(rest) = rest.strip_prefix('{') else {
            continue;
        };
        if let Some(end) = rest.find("\n};") {
            return Some(&rest[..end]);
        }
    }
    None
}

/// Leading decimal digits of `text`, and what follows them.
fn number(text: &str) -> Option<(u32, &str)> {
    let digits = text.len() - text.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if digits == 0 {
        return None;
    }
    Some((text[..digits].parse().ok()?, &text[digits..]))
}

/// A pattern-info row, `{ a, b, c, d, e, }` at the start of a line: its five numbers
/// (`\s*\{\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*\}`).
fn patinfo_row(line: &str) -> Option<[u32; 5]> {
    let mut rest = line.trim_start().strip_prefix('{')?;
    let mut row = [0; 5];
    for value in &mut row {
        let (n, after) = number(rest.trim_start())?;
        *value = n;
        rest = after.strip_prefix(',')?;
    }
    rest.trim_start().starts_with('}').then_some(row)
}

/// The rows of the pattern-info table `name` (`GFX10_SW_..._RBPLUS_PATINFO`).
pub fn patinfo(text: &str, name: &str) -> Vec<[u32; 5]> {
    let body = body(text, name).unwrap_or_else(|| panic!("missing {name}"));
    body.lines().filter_map(patinfo_row).collect()
}

/// A nibble row, `{cells}, // n` (`\s*\{(.*?)\},?\s*//\s*(\d+)`): its cells' text and `n`.
fn nibble_row(line: &str) -> Option<(&str, u32)> {
    let rest = line.trim_start().strip_prefix('{')?;
    rest.match_indices('}').find_map(|(i, _)| {
        let after = &rest[i + 1..];
        let after = after.strip_prefix(',').unwrap_or(after).trim_start();
        let (n, _) = number(after.strip_prefix("//")?.trim_start())?;
        Some((&rest[..i], n))
    })
}

/// The rows of the nibble table `GFX10_SW_PATTERN_<name>`: each its cells, trimmed, as the header
/// writes them (`0`, `X3`, `Z0^Y2^X3`), checked to be `width` and numbered in order.
pub fn nibbles(text: &str, name: &str, width: usize) -> Vec<Vec<String>> {
    let table = format!("GFX10_SW_PATTERN_{name}");
    let body = body(text, &table).unwrap_or_else(|| panic!("missing {table}"));
    let mut rows: Vec<Vec<String>> = vec![];
    for (cells, n) in body.lines().filter_map(nibble_row) {
        let cells: Vec<String> = cells
            .split(',')
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(str::to_owned)
            .collect();
        assert_eq!(cells.len(), width, "{table} row {n}");
        assert_eq!(n as usize, rows.len(), "{table} row {n}");
        rows.push(cells);
    }
    rows
}

/// The coordinate bits an address bit's equation XORs (`X3^Y4`), by axis X, Y, Z, each a mask of
/// bits; sample terms (`S0`) are left out: one sample.
#[allow(dead_code)] // `gen_xor_tables` only
pub fn bit(expr: &str) -> [u16; 3] {
    let mut mask = [0u16; 3];
    let expr = expr.trim();
    if expr != "0" {
        for term in expr.split('^').map(str::trim) {
            let (axis, n) = term.split_at(1);
            let n: u32 = n.parse().unwrap_or_else(|_| panic!("term {term}"));
            match axis {
                "X" => mask[0] |= 1 << n,
                "Y" => mask[1] |= 1 << n,
                "Z" => mask[2] |= 1 << n,
                "S" => {}
                _ => panic!("term {term}"),
            }
        }
    }
    mask
}
