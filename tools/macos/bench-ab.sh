#!/bin/sh
# A/B benchmark of two switch sets at one spot of the world, interleaved
# (A B A B ...) so drift (heat, caches, background work) hits both alike.
# Each run is a full game start through tools/macos/mangrove.sh in benchmark
# mode: MANGROVE_BENCH_WARMUP world frames are skipped, MANGROVE_BENCH_EXIT_FRAMES
# frames are measured, then the game exits and writes a JSON report. Input
# comes from MANGROVE_INPUT_REPLAY (by world frame), so every run does the
# same; MANGROVE_KEYS still steers the menus into the world. One unmeasured
# run first warms the shader caches (with a MANGROVE_PREWARM set, prewarmed).
#
#   tools/macos/bench-ab.sh --exe <game executable> \
#       --a "MANGROVE_TWIN_UAV_READS=0" --b "MANGROVE_TWIN_UAV_READS=1" \
#       [--runs 4] [--frames 300] [--warmup 450] [--replay <jsonl>] [--out <dir>] \
#       [--console series-x|series-s]
# --out needs a new or empty directory, so reports from two runs cannot mix.
#
# --console picks the console model the title sees, for both sides (the
# zerocopy set needs series-s); the title's default, series-x, without it.
#
# Then: cargo xtask bench-compare <out dir> --frames <measured frames>
set -eu
caller="$PWD"
cd "$(dirname "$0")/../.."
root="$PWD"
caller_path() {
    case "$1" in
        ''|/*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$caller" "$1" ;;
    esac
}
# The warm-up counts world frames, so a faster side leaves it sooner, while
# the world is still streaming in at fewer draws: with 120 frames the same
# switches gave medians of 340 to 478 ms on an M5 Pro, with 450 they gave
# 292 to 298 ms over the settled scene (docs/macos.md).
exe="" console="" a="" b="" runs=4 frames=300 warmup=450
replay="$root/tools/macos/bench/stand-still.json"
# The game refuses to write MANGROVE_BENCH_OUT inside the repository
# (mangrove_gpu::bench::ensure_outside_repo), so the reports go to the cache.
out="$HOME/Library/Caches/mangrove-bench/$(date +%Y%m%d-%H%M%S)"
while [ $# -gt 0 ]; do
    case "$1" in
        --exe) exe="$2"; shift 2 ;;
        --a) a="$2"; shift 2 ;;
        --b) b="$2"; shift 2 ;;
        --runs) runs="$2"; shift 2 ;;
        --frames) frames="$2"; shift 2 ;;
        --warmup) warmup="$2"; shift 2 ;;
        --replay) replay="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --console) console="$2"; shift 2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
check_count() {
    case "$2" in
        ''|*[!0-9]*) ;;
        *) [ "$2" -ge "$3" ] 2>/dev/null && return 0 ;;
    esac
    echo "$1 must be an integer of at least $3, got '$2'" >&2
    exit 2
}
# The comparator needs two runs per side, and zero measured frames never exits.
check_count --runs "$runs" 2
check_count --frames "$frames" 1
check_count --warmup "$warmup" 0
[ -n "$exe" ] || { echo "--exe <game executable> is needed" >&2; exit 2; }
case "$exe" in
    [A-Za-z]:*|\\*) ;; # Windows paths are resolved by Wine.
    *) exe="$(caller_path "$exe")" ;;
esac
replay="$(caller_path "$replay")"
out="$(caller_path "$out")"
[ -f "$replay" ] || { echo "no replay script $replay" >&2; exit 2; }
mkdir -p "$out"
out="$(cd "$out" && pwd -P)"
case "$out/" in
    "$(pwd -P)"/*)
        echo "--out $out is inside the repository, where the game refuses to write its reports; pick a folder outside it" >&2
        exit 2
        ;;
esac
# The comparator reads all matching reports, even ones outside today's run count.
for entry in "$out"/* "$out"/.[!.]* "$out"/..?*; do
    if [ -e "$entry" ] || [ -L "$entry" ]; then
        echo "--out $out must be empty; pick a new benchmark directory" >&2
        exit 2
    fi
done
# Reserve the directory even if two launchers checked it at the same time.
if ! (set -C; printf 'A: %s\nB: %s\n' "$a" "$b" > "$out/sets.txt"); then
    echo "could not reserve benchmark directory $out; pick a new directory" >&2
    exit 2
fi
[ -z "$console" ] || echo "console: $console" >> "$out/sets.txt"

# One run: $1 label, $2 switch set (space-separated NAME=value words).
run() {
    report="$out/$1.json"
    echo "== run $1 ($2)"
    # shellcheck disable=SC2086 # the set is words on purpose
    env $2 \
        MANGROVE_BENCH_OUT="$report" \
        MANGROVE_BENCH_EXIT_FRAMES="$frames" \
        MANGROVE_BENCH_WARMUP="$warmup" \
        MANGROVE_INPUT_REPLAY="$replay" \
        tools/macos/mangrove.sh run ${console:+--console "$console"} --execute "$exe" > "$out/$1.log" 2>&1 || true
    [ -f "$report" ] || echo "   no report: see $out/$1.log" >&2
}

run warm "$a"
# A warm run without a report means none of the others would write one
# either (a refused path, a run that never reached the world): stop here.
[ -f "$out/warm.json" ] || { echo "the warm-up run wrote no report; see $out/warm.log" >&2; exit 1; }
i=1
while [ "$i" -le "$runs" ]; do
    run "A$i" "$a"
    run "B$i" "$b"
    i=$((i + 1))
done
echo "reports in $out"
cargo xtask bench-compare "$out" --frames "$frames"
