#!/bin/sh
# Builds the hand kernels' Metal sources from a shader dump.
# Usage: tools/hand/build.sh [DUMP_DIR [OUT_DIR]]
#   DUMP_DIR  the title's shader dump (default: ~/Library/Caches/mangrove-bench/shader-dump-mt772)
#   OUT_DIR   where src/hand.rs reads them (default: ~/Library/Caches/mangrove-bench/hand-msl,
#             or MANGROVE_HANDMETAL_DIR)
# The sources are a transcription of the title's shaders, so they stay out of
# the repository, like the dump they come from.
set -e
here=$(cd "$(dirname "$0")" && pwd)
dump=${1:-$HOME/Library/Caches/mangrove-bench/shader-dump-mt772}
out=${2:-${MANGROVE_HANDMETAL_DIR:-$HOME/Library/Caches/mangrove-bench/hand-msl}}
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# digest entry (keep in step with HANDS in crates/mangrove-d3d12/src/hand.rs)
while read -r digest entry; do
    [ -f "$dump/$digest.metallib" ] || { echo "skip $entry: no $digest.metallib in $dump"; continue; }
    xcrun metal-objdump -d "$dump/$digest.metallib" > "$tmp/$digest.dis"
    python3 -I "$here/air2msl.py" "$tmp/$digest.dis" "$out/$entry.metal" "$entry" || echo "FAILED $entry"
done <<LIST
0c8b5a8c0c8c585e tile_0c8b
bbbdac8631066c48 tile_bbbd
9b701b272a2544dc tile_9b70
ef070121145965cd k_ef07
8779e238a75f9ce3 k_8779
634a9e3acf164079 k_634a
f591b86ec7073a41 k_f591
LIST
