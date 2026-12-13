//! The pure half of a title-memory page table (mangrove-gpu's `memory`
//! owns the GPU it is written to): translated shaders that read or write
//! memory at addresses they compute look each address up in a two-level
//! table — per 64 KiB page below 2^40, the heap index of a pair of raw
//! views of the host copy holding the page and the low dword of that
//! copy's title address. Block 0 is the null one: pages it owns belong
//! to no copy and read as missing. Block 1 is always the first 256 MiB
//! region's, copies there or not ([`FIRST_REGION`]).

/// Pages per level-2 block: 4096 pages of 64 KiB, 256 MiB.
pub const BLOCK: usize = 4096;
/// Level-1 entries: 2^40 bytes in 256 MiB blocks.
pub const LEVEL1: usize = 4096;
/// Level-2 blocks a table has room for besides the null one.
pub const CAPACITY: usize = 512;
/// The block of the first 256 MiB region, title addresses below 256 MiB,
/// in every table, whether copies lie there or not. A shader that reads
/// the null page (an address below 64 KiB, a null pointer's) marks its
/// first entry, which tells that read from one in a region with no block:
/// those mark block 0's bits, one per region. Without it the null page
/// was told apart only where some copy happened to lie below 256 MiB, as
/// the Windows heap's blocks did under Wine and mimalloc's do not (#1076).
pub const FIRST_REGION: usize = 1;

/// The working buffers of a page-table build, kept between builds (grown
/// as needed, never shrunk): the copies' visiting order, the level-1
/// index, and the table's dwords. Each entry's copy is built straight
/// into [`Outputs::owners`].
#[derive(Default)]
pub struct Scratch {
    order: Vec<usize>,
    level1: Vec<u32>,
    dwords: Vec<u32>,
}

/// What a build fills, borrowed from the scratch and the outputs it
/// filled: the table's dwords, the level-1 index of each block (block 0
/// the null one), the copy each entry names, and whether the copies'
/// regions did not all fit (the rest read as missing).
pub struct Built<'scratch, 'out> {
    pub dwords: &'scratch [u32],
    pub blocks: &'out [usize],
    pub owners: &'out [Option<usize>],
    pub full: bool,
}

/// The outputs a build fills, kept between builds and handed to whoever
/// reads the table: the level-1 index of each block, and the copy each
/// entry names.
#[derive(Default)]
pub struct Outputs {
    pub blocks: Vec<usize>,
    pub owners: Vec<Option<usize>>,
}

impl Scratch {
    /// Fills `out` for host copies of title memory `copies` (start,
    /// bytes), copy k's view pair at `pairs[k]`, `null` the null pair:
    /// the table's dwords, the level-1 index of each block, and the copy
    /// each entry names. Copies a page's larger owner keeps the page
    /// from; one holding part of it only takes a free page. At most
    /// [`CAPACITY`] blocks besides the null one, the first region's
    /// ([`FIRST_REGION`]) among them; past that the smallest copies read
    /// as missing (`full`).
    pub fn build<'scratch, 'out>(
        &'scratch mut self,
        copies: &[(u64, u64)],
        pairs: &[u32],
        null: u32,
        out: &'out mut Outputs,
    ) -> Built<'scratch, 'out> {
        self.order.clear();
        self.order.extend(0..copies.len());
        self.order.sort_by_key(|&k| std::cmp::Reverse(copies[k].1));
        self.level1.clear();
        self.level1.resize(LEVEL1, 0);
        out.blocks.clear();
        // Block 0 is the null block (no copy), block 1 the first region's.
        out.blocks.push(usize::MAX);
        self.level1[0] = FIRST_REGION as u32;
        out.blocks.push(0);
        // Entry `e` of the table (`blocks`-indexed): the copy it names.
        let owners = &mut out.owners;
        owners.clear();
        owners.resize(out.blocks.len() * BLOCK, None);
        // Initialize missing entries by block. Write pairs with their owners
        // so populated pages need no second pass over the owner table.
        let null_entry = [null, 0];
        let null_end = LEVEL1 + 2 * owners.len();
        if self.dwords.len() < null_end {
            self.dwords.resize(null_end, 0);
        }
        self.dwords[LEVEL1..null_end]
            .as_chunks_mut::<2>()
            .0
            .fill(null_entry);
        let mut full = false;
        for &k in &self.order {
            let (start, len) = copies[k];
            let Some(end) = start.checked_add(len) else {
                continue;
            };
            if len == 0 || end > 1 << 40 {
                continue;
            }
            let entry = [pairs[k], start as u32];
            let (first, last) = (start >> 16, (end - 1) >> 16);
            // Larger copies come first: a copy holding the whole page takes
            // it from them; one holding part of it (its first or last page,
            // where it starts or ends inside one) only takes it if free.
            let (head, tail) = (start & 0xFFFF != 0, end & 0xFFFF != 0);
            // A block's pages at a time: the pages of a copy in one block
            // are one run of entries.
            let mut page = first;
            while page <= last {
                let l1 = (page >> 12) as usize;
                let upto = last.min(page | 0xFFF);
                if self.level1[l1] == 0 {
                    if out.blocks.len() > CAPACITY {
                        full = true;
                        page = upto + 1;
                        continue;
                    }
                    self.level1[l1] = out.blocks.len() as u32;
                    out.blocks.push(l1);
                    let offset = LEVEL1 + 2 * owners.len();
                    owners.resize(owners.len() + BLOCK, None);
                    let end = offset + 2 * BLOCK;
                    if self.dwords.len() < end {
                        self.dwords.resize(end, 0);
                    }
                    self.dwords[offset..end]
                        .as_chunks_mut::<2>()
                        .0
                        .fill(null_entry);
                }
                let base = self.level1[l1] as usize * BLOCK;
                let start = base + (page & 0xFFF) as usize;
                let end = base + (upto & 0xFFF) as usize + 1;
                let run = &mut owners[start..end];
                let entries = self.dwords[LEVEL1 + 2 * start..LEVEL1 + 2 * end]
                    .as_chunks_mut::<2>()
                    .0;
                let (mut from, mut to) = (0, run.len());
                if page == first && head {
                    if run[0].is_none() {
                        run[0] = Some(k);
                        entries[0] = entry;
                    }
                    from = 1;
                }
                if upto == last && tail && to > from {
                    to -= 1;
                    if run[to].is_none() {
                        run[to] = Some(k);
                        entries[to] = entry;
                    }
                }
                run[from..to].fill(Some(k));
                entries[from..to].fill(entry);
                page = upto + 1;
            }
        }
        self.dwords[..LEVEL1].copy_from_slice(&self.level1);
        Built {
            dwords: &self.dwords[..LEVEL1 + 2 * owners.len()],
            blocks: &out.blocks,
            owners: &out.owners,
            full,
        }
    }
}

/// A fresh page table for host copies of title memory `copies` (start,
/// bytes), copy k's view pair at `pairs[k]`, `null` the null pair: the
/// allocating form of [`Scratch::build`].
pub fn table(
    copies: &[(u64, u64)],
    pairs: &[u32],
    null: u32,
) -> (Vec<u32>, Vec<usize>, Vec<Option<usize>>) {
    let mut out = Outputs::default();
    let mut scratch = Scratch::default();
    let built = scratch.build(copies, pairs, null, &mut out);
    let dwords = built.dwords.to_vec();
    (dwords, out.blocks, out.owners)
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, CAPACITY, FIRST_REGION, LEVEL1, Outputs, Scratch, table};

    /// The build as it was, page by page: dwords, blocks, owners, full.
    fn page_by_page(
        copies: &[(u64, u64)],
        pairs: &[u32],
        null: u32,
    ) -> (Vec<u32>, Vec<usize>, Vec<Option<usize>>, bool) {
        let mut order: Vec<usize> = (0..copies.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(copies[k].1));
        let mut level1 = vec![0u32; LEVEL1];
        level1[0] = FIRST_REGION as u32;
        let mut blocks = vec![usize::MAX, 0];
        let mut owner: Vec<Option<(usize, bool)>> = vec![None; 2 * BLOCK];
        let mut full = false;
        for &k in &order {
            let (start, len) = copies[k];
            let Some(end) = start.checked_add(len) else {
                continue;
            };
            if len == 0 || end > 1 << 40 {
                continue;
            }
            for page in start >> 16..=(end - 1) >> 16 {
                let l1 = (page >> 12) as usize;
                if level1[l1] == 0 {
                    if blocks.len() > CAPACITY {
                        full = true;
                        continue;
                    }
                    level1[l1] = blocks.len() as u32;
                    blocks.push(l1);
                    owner.resize(owner.len() + BLOCK, None);
                }
                let entry = level1[l1] as usize * BLOCK + (page & 0xFFF) as usize;
                let whole = page << 16 >= start && (page + 1) << 16 <= end;
                if whole || owner[entry].is_none() {
                    owner[entry] = Some((k, whole));
                }
            }
        }
        let owners: Vec<Option<usize>> = owner.iter().map(|o| o.map(|o| o.0)).collect();
        let mut dwords = level1.clone();
        for o in &owner {
            dwords.extend(match *o {
                Some((k, _)) => [pairs[k], copies[k].0 as u32],
                None => [null, 0],
            });
        }
        (dwords, blocks, owners, full)
    }

    /// A block at a time, the build names the same copy for every entry
    /// and writes the same dwords as one that walks page by page: copies
    /// that start and end inside a page, share pages, cross blocks, are
    /// empty or reach past 2^40, and more regions than fit, rebuilt into
    /// the same buffers (larger, then smaller).
    #[test]
    fn a_block_at_a_time_builds_what_page_by_page_did() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        let (mut scratch, mut out) = (Scratch::default(), Outputs::default());
        let mut overflowed = 0;
        for round in 0..40u64 {
            let (regions, count) = if round % 5 == 4 {
                (2_000, 1_500)
            } else {
                (1 + next() % 40, (next() % 300) as usize)
            };
            let mut copies: Vec<(u64, u64)> = (0..count)
                .map(|_| {
                    let start = ((next() % regions) << 28) + next() % (1 << 28);
                    let len = match next() % 6 {
                        0 => 0,
                        1 => next() % 0x1_0000,
                        2 => (next() % 64) << 16,
                        3 => next() % (600 << 20),
                        _ => next() % (4 << 20),
                    };
                    (start, len)
                })
                .collect();
            copies.push(((1 << 40) - 0x8000, 0x1_0000));
            copies.push((u64::MAX - 4, 16));
            let pairs: Vec<u32> = (0..copies.len() as u32).map(|k| 0x40_000 | k).collect();
            let null = round as u32 + 7;
            let built = scratch.build(&copies, &pairs, null, &mut out);
            let (dwords, blocks, owners, full) = page_by_page(&copies, &pairs, null);
            assert_eq!(built.blocks, blocks.as_slice(), "round {round}");
            assert_eq!(built.owners, owners.as_slice(), "round {round}");
            assert_eq!(built.full, full, "round {round}");
            assert!(
                built.dwords == dwords.as_slice(),
                "round {round}: the dwords"
            );
            overflowed += usize::from(full);
        }
        assert_eq!(overflowed, 8, "the rounds past the capacity overflow it");
    }

    /// The first 256 MiB region has its block whether copies lie there or
    /// not, so the null page has an entry of its own (#1076): with no copy
    /// below 256 MiB a read there looked up block 0, as one in any region
    /// with no block does.
    #[test]
    fn the_first_region_always_has_a_block() {
        let null = 7;
        for copies in [
            &[][..],
            &[(0x5_0000_0000, 0x2_0000), (0x6_1234_0000, 0x1_0000)][..],
            &[(0x40_0000, 0x1_0000), (0x5_0000_0000, 0x2_0000)][..],
        ] {
            let pairs: Vec<u32> = (0..copies.len() as u32).map(|k| 10 + 2 * k).collect();
            let (dwords, blocks, owners) = table(copies, &pairs, null);
            assert_eq!(
                dwords[0], FIRST_REGION as u32,
                "{copies:x?}: the first region's level-1 entry"
            );
            assert_eq!(blocks[FIRST_REGION], 0, "{copies:x?}");
            // The null page's entry names no copy: the null pair.
            let entry = FIRST_REGION * BLOCK;
            assert_eq!(owners[entry], None, "{copies:x?}");
            assert_eq!(&dwords[LEVEL1 + 2 * entry..][..2], [null, 0], "{copies:x?}");
            // Every copy is still named where it lies.
            for (k, &(start, _)) in copies.iter().enumerate() {
                let block = dwords[(start >> 28) as usize] as usize;
                let at = LEVEL1 + 2 * (block * BLOCK + (start >> 16 & 0xFFF) as usize);
                assert_eq!(dwords[at], pairs[k], "{copies:x?}: copy {k}");
            }
        }
    }
}
