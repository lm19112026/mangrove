//! Reference addresses of the XOR texture modes, computed straight from addrlib's
//! `gfx10SwizzlePattern.h` (its tables as text, the equations evaluated bit by bit with no masks
//! or lookup tables), for the golden values of `mangrove-formats`'
//! `texture::xor_tests::addresses_match_the_reference`:
//!
//! ```text
//! cargo run -p mangrove-formats --example xor_reference -- <gfx10SwizzlePattern.h> \
//!     > crates/mangrove-formats/src/texture_xor_golden.rs
//! ```
//!
//! Ported from BareMetalVI's `tools/swizzle/xor_reference.py` (cc4ca217 by LakshanSivakumar,
//! GPL-3.0). It shares no code with `gen_xor_tables` but the header's reading, and draws its
//! points with the generator Python's `random.Random(7)` draws, so its output is the same byte for
//! byte.

#[path = "swizzle/header.rs"]
mod header;

/// Swizzle number, block log2, thin table, thick table.
const MODES: [(u32, u32, &str, Option<&str>); 8] = [
    (17, 16, "64K_S_T", Some("64K_S3_T")),
    (18, 16, "64K_D_T", None),
    (21, 12, "4K_S_X", Some("4K_S3_X")),
    (22, 12, "4K_D_X", None),
    (24, 16, "64K_Z_X_1xaa", None),
    (25, 16, "64K_S_X", Some("64K_S3_X")),
    (26, 16, "64K_D_X", Some("64K_D3_X")),
    (27, 16, "64K_R_X_1xaa", None),
];

/// (packers log2, pipes log2): the row of the tables, from their comments ("8 pipes (4 PKRs)" ...).
fn table_row(packers: u32, pipes: u32) -> usize {
    match (packers, pipes) {
        (0, 0) => 0,
        (0 | 1, 1) => 1,
        (0 | 1, 2) => 2,
        (1, 3) => 3,
        (2, 2) => 4,
        (2, 3) => 5,
        (2, 4) => 6,
        (3, 3) => 7,
        (3, 4) => 8,
        (3, 5) => 9,
        (4, 4) => 10,
        (4, 5) => 11,
        (4, 6) => 12,
        (5, 5) => 13,
        (5, 6) => 14,
        _ => panic!("no row for {packers} packers, {pipes} pipes (log2)"),
    }
}

/// Python's `random.Random(seed)` (MT19937 seeded by `init_by_array`) and its `randrange(n)`.
struct PyRandom {
    mt: [u32; 624],
    index: usize,
}

impl PyRandom {
    fn new(seed: u32) -> PyRandom {
        let mut mt = [0u32; 624];
        mt[0] = 19650218;
        for i in 1..624 {
            mt[i] = 1812433253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        let key = [seed];
        let mut i = 1;
        for j in (0..624).map(|k| k % key.len()) {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        mt[0] = 0x8000_0000;
        PyRandom { mt, index: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                let mag = if y & 1 != 0 { 0x9908_b0df } else { 0 };
                self.mt[k] = self.mt[(k + 397) % 624] ^ (y >> 1) ^ mag;
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `randrange(n)`, `n` > 0: `getrandbits(n.bit_length())` until below `n`.
    fn randrange(&mut self, n: u32) -> u32 {
        let k = 32 - n.leading_zeros();
        loop {
            let r = self.next_u32() >> (32 - k);
            if r < n {
                return r;
            }
        }
    }
}

struct Header {
    text: String,
    nibbles: Vec<Vec<Vec<String>>>,
}

impl Header {
    fn equations(
        &self,
        table: &str,
        (packers, pipes): (u32, u32),
        element_log2: u32,
        block_log2: u32,
    ) -> Vec<String> {
        let info = header::patinfo(&self.text, &format!("GFX10_SW_{table}_RBPLUS_PATINFO"));
        let r = info[table_row(packers, pipes) * 5 + element_log2 as usize];
        let mut eq: Vec<String> = vec![];
        for (k, &i) in r[1..].iter().enumerate() {
            eq.extend(self.nibbles[k][i as usize].iter().cloned());
        }
        eq.truncate(block_log2 as usize);
        eq
    }
}

/// The block offset: bit `i` is the parity of the terms of equation `i` (`S` terms are 0: one
/// sample).
fn evaluate(eq: &[String], x: u32, y: u32, z: u32) -> u64 {
    let mut off = 0u64;
    for (i, e) in eq.iter().enumerate() {
        let mut v = 0;
        if e != "0" {
            for t in e.split('^') {
                let (c, n) = t.split_at(1);
                let n: u32 = n.parse().expect("a term");
                let coord = match c {
                    "X" => x,
                    "Y" => y,
                    "Z" => z,
                    _ => continue,
                };
                v ^= (coord >> n) & 1;
            }
        }
        off |= u64::from(v) << i;
    }
    off
}

fn block_dims(block_log2: u32, element_log2: u32, thick: bool) -> [u32; 3] {
    if thick {
        let amp = (block_log2 - 10) / 3;
        let rest = (block_log2 - 10) % 3;
        let base = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]][element_log2 as usize];
        return [
            base[0] << amp,
            base[1] << (amp + rest / 2),
            base[2] << (amp + u32::from(rest != 0)),
        ];
    }
    let el = block_log2 - element_log2;
    let w = el.div_ceil(2);
    [1 << w, 1 << (el - w), 1]
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: xor_reference <gfx10SwizzlePattern.h>");
    let text = std::fs::read_to_string(&path).expect("the header");
    let nibbles = [
        ("NIBBLE01", 8),
        ("NIBBLE2", 4),
        ("NIBBLE3", 4),
        ("NIBBLE4", 4),
    ]
    .iter()
    .map(|&(name, width)| header::nibbles(&text, name, width))
    .collect();
    let h = Header { text, nibbles };
    let mut rng = PyRandom::new(7);
    println!(
        "// (swizzle, 3D, element log2, packers log2, pipes log2, x, y, z, address in a slice, slice)"
    );
    println!("type Reference = (u32, bool, u32, u32, u32, u32, u32, u32, u64, u32);");
    println!("const REFERENCE: &[Reference] = &[");
    for (mode, log2, thin, thick) in MODES {
        for three_d in [false, true] {
            if three_d && thick.is_none() && !matches!(mode, 24 | 27) {
                continue;
            }
            let is_thick = three_d && thick.is_some();
            let table = if is_thick { thick.unwrap() } else { thin };
            for element_log2 in [0, 2, 4] {
                for config in [(2, 3), (4, 5), (0, 0)] {
                    let eq = h.equations(table, config, element_log2, log2);
                    let [bw, bh, bd] = block_dims(log2, element_log2, is_thick);
                    // A mip 0 of 3 x 2 blocks, 8 slices (or depth): addresses with the block index.
                    let (width, height) = (3 * bw, 2 * bh);
                    for _ in 0..5 {
                        let x = rng.randrange(width);
                        let y = rng.randrange(height);
                        let z = rng.randrange(8);
                        let blocks = u64::from((y / bh) * 3 + x / bw);
                        let off = evaluate(&eq, x, y, z);
                        let slab = if is_thick { z / bd } else { z };
                        println!(
                            "    ({mode}, {three_d}, {element_log2}, {}, {}, {x}, {y}, {z}, {:#x}, {slab}),",
                            config.0,
                            config.1,
                            (blocks << log2) + off
                        );
                    }
                }
            }
        }
    }
    println!("];");
}
