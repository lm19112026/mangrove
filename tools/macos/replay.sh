#!/bin/sh
# Runs a captured frame again (docs/replay.md) on macOS: builds Mangrove for
# Windows and runs `mangrove replay` under CrossOver Wine with Apple's
# D3DMetal, in a Wine prefix of its own, never the one a title runs in.
#   tools/macos/replay.sh <capture folder> [replay arguments]
# Absolute macOS paths are handed to Wine as Z: paths, including those
# supplied to path options as --option=/path.
# WINE defaults to this checkout's Wine, then the shared cache link.
# WINEPREFIX defaults to target/wineprefix-replay. MANGROVE_DIAGNOSTICS=1 runs the
# build with the diagnostics feature (the one a recording run uses). The
# MANGROVE_* switches of the translator are passed on (for --retranslate).
# The GPU is shared: do not run this while a title runs.
set -e
case "${WINE:-}" in
    ''|/*) ;;
    *) WINE="$PWD/$WINE" ;;
esac
cd "$(dirname "$0")/../.."
ROOT="$PWD"
TARGET=x86_64-pc-windows-gnullvm
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/mangrove-macos/target/wine-cx/bin/wine"
fi
[ -x "$WINE" ] || { echo "no Wine at $WINE: run tools/macos/build-crossover-wine.sh first" >&2; exit 1; }
[ $# -ge 1 ] || { echo "usage: tools/macos/replay.sh <capture folder> [replay arguments]" >&2; exit 1; }
if [ "${MANGROVE_DIAGNOSTICS:-0}" = 1 ]; then
    cargo build --quiet --release -p mangrove --features diagnostics --target "$TARGET"
else
    cargo build --quiet --release -p mangrove --target "$TARGET"
fi
# Ask Cargo where it built the executable, just as the main launcher does.
metadata=$(cargo metadata --format-version 1 --no-deps)
target_dir=$(printf '%s\n' "$metadata" | /usr/bin/plutil -extract target_directory raw -o - -)
EXE="$target_dir/$TARGET/release/mangrove.exe"
export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix-replay}"
export WINEDEBUG="${WINEDEBUG:--all}"
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
export ROSETTA_ADVERTISE_AVX=1
wine_path() {
    printf 'Z:'
    printf '%s' "$1" | tr / '\\'
}
options=1
set -- replay "$@"
n=$#
while [ "$n" -gt 0 ]; do
    a=$1
    shift
    case "$a" in
        --) options=0 ;;
        /*) a="$(wine_path "$a")" ;;
        --dump=/*|--image=/*|--names=/*|--retranslate=/*|--shaders=/*|--shaders-b=/*)
            if [ "$options" -eq 1 ]; then
                a="${a%%=*}=$(wine_path "${a#*=}")"
            fi
            ;;
    esac
    set -- "$@" "$a"
    n=$((n - 1))
done
exec "$WINE" "$EXE" "$@"
