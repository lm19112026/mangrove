#[cfg(any(test, all(windows, target_arch = "x86_64")))]
use blake3::{
    CHUNK_LEN, IncrementCounter, OUT_LEN,
    hazmat::{ChainingValue, Mode, merge_subtrees_non_root, merge_subtrees_root},
    platform::Platform,
};

#[cfg(any(test, all(windows, target_arch = "x86_64")))]
const SUBTREE_LEN: usize = 4 * CHUNK_LEN;
#[cfg(any(test, all(windows, target_arch = "x86_64")))]
const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];
#[cfg(any(test, all(windows, target_arch = "x86_64")))]
const CHUNK_START: u8 = 1 << 0;
#[cfg(any(test, all(windows, target_arch = "x86_64")))]
const CHUNK_END: u8 = 1 << 1;

#[inline]
pub(super) fn hash(bytes: &[u8]) -> blake3::Hash {
    #[cfg(all(windows, target_arch = "x86_64"))]
    if eligible(bytes.len())
        && let Some(platform) = rosetta_platform()
    {
        return hash_tree(bytes, platform);
    }
    blake3::hash(bytes)
}

#[cfg(any(test, all(windows, target_arch = "x86_64")))]
fn eligible(len: usize) -> bool {
    (32 * 1024..=512 * 1024).contains(&len) && len.is_power_of_two()
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn rosetta_platform() -> Option<Platform> {
    static PLATFORM: std::sync::OnceLock<Option<Platform>> = std::sync::OnceLock::new();
    *PLATFORM.get_or_init(|| {
        if !crate::switch::on_by_default("MANGROVE_TEXTURE_HASH_SSE41")
            || !crate::watch::rosetta()
            || !matches!(Platform::detect(), Platform::AVX2)
        {
            return None;
        }
        let platform = Platform::sse41()?;
        #[cfg(feature = "diagnostics")]
        if crate::switch::on("MANGROVE_TEXTURE_UPLOAD_TIMING") {
            tracing::info!("SSE4.1 hashes eligible tracked texture spans under Rosetta");
        }
        Some(platform)
    })
}

// Select the leaf compressor through BLAKE3 1.8.7's low-level platform API.
// The hazmat parent functions preserve the canonical digest and tree.
#[cfg(any(test, all(windows, target_arch = "x86_64")))]
fn hash_tree(bytes: &[u8], platform: Platform) -> blake3::Hash {
    debug_assert!(eligible(bytes.len()));
    let (left, right) = bytes.split_at(bytes.len() / 2);
    let left_cv = chaining_value(left, 0, platform);
    let right_cv = chaining_value(right, (left.len() / CHUNK_LEN) as u64, platform);
    merge_subtrees_root(&left_cv, &right_cv, Mode::Hash)
}

#[cfg(any(test, all(windows, target_arch = "x86_64")))]
fn chaining_value(bytes: &[u8], first_chunk: u64, platform: Platform) -> ChainingValue {
    if bytes.len() == SUBTREE_LEN {
        let (chunks, _) = bytes.as_chunks::<CHUNK_LEN>();
        let [a, b, c, d] = chunks else {
            unreachable!("four full chunks");
        };
        let mut output = [0; 4 * OUT_LEN];
        platform.hash_many(
            &[a, b, c, d],
            &IV,
            first_chunk,
            IncrementCounter::Yes,
            0,
            CHUNK_START,
            CHUNK_END,
            &mut output,
        );
        let (values, _) = output.as_chunks::<OUT_LEN>();
        let left = merge_subtrees_non_root(&values[0], &values[1], Mode::Hash);
        let right = merge_subtrees_non_root(&values[2], &values[3], Mode::Hash);
        return merge_subtrees_non_root(&left, &right, Mode::Hash);
    }
    let (left, right) = bytes.split_at(bytes.len() / 2);
    let left_cv = chaining_value(left, first_chunk, platform);
    let right_cv = chaining_value(
        right,
        first_chunk + (left.len() / CHUNK_LEN) as u64,
        platform,
    );
    merge_subtrees_non_root(&left_cv, &right_cv, Mode::Hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varied_bytes(len: usize) -> Vec<u8> {
        let mut state = 0x85e2_796bu32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn four_chunk_tree_matches_standard_span_digests() {
        let random = varied_bytes((512 << 10) + 1);
        let mut sparse = vec![0; random.len()];
        for i in (0..sparse.len()).step_by(1021) {
            sparse[i] = random[i];
        }
        for kib in [32, 64, 128, 256, 512] {
            let bytes = kib << 10;
            for input in [&random[..bytes], &random[1..=bytes], &sparse[1..=bytes]] {
                assert_eq!(
                    hash_tree(input, Platform::Portable),
                    blake3::hash(input),
                    "{kib} KiB"
                );
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if let Some(platform) = Platform::sse41() {
                    assert_eq!(hash_tree(input, platform), blake3::hash(input), "{kib} KiB");
                }
                assert_eq!(hash(input), blake3::hash(input), "{kib} KiB");
            }
        }
        for bytes in [0, CHUNK_LEN, (32 << 10) - 1, 96 << 10, (512 << 10) + 1] {
            assert!(!eligible(bytes));
            assert_eq!(hash(&random[..bytes]), blake3::hash(&random[..bytes]));
        }
    }
}
