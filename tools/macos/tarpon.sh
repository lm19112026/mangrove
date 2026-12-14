#!/bin/sh
# Builds Tarpon for Windows and runs it on macOS under CrossOver Wine with
# Apple's D3DMetal. Arguments go to tarpon.exe, for example:
#   tools/macos/tarpon.sh config
#   tools/macos/tarpon.sh run --execute <path to the game's executable>
# WINE defaults to the Wine that tools/macos/build-crossover-wine.sh builds:
# this checkout's own (target/wine-cx), else the one behind the space-free
# link in ~/Library/Caches/tarpon-macos. Every checkout's setup points that
# link at its own target/ (a fleet task's too), so it names whichever ran
# setup last; only the build needs it.
# TARPON_DIAGNOSTICS=1 builds with the diagnostics feature (debug logs,
# black-frame reports, frame capture and the other debugging switches).
# TARPON_HOST=metal (opt-in, #221) runs Tarpon on its own D3D12 and DXGI on
# Metal (crates/tarpon-d3d12, crates/tarpon-dxgi) instead of D3DMetal's;
# the Wine needs winemetal and tarponmsc (setup.sh installs both with
# TARPON_WINEMETAL=1).
set -e
caller="$PWD"
cd "$(dirname "$0")/../.."
ROOT="$PWD"

# Pre-rename switches: MANGROVE_X is read as TARPON_X when TARPON_X is not set.
legacy_used=
for legacy in $(env | sed -n 's/^\(MANGROVE_[A-Za-z0-9_]*\)=.*/\1/p'); do
    new="TARPON_${legacy#MANGROVE_}"
    if ! printenv "$new" > /dev/null; then
        export "$new=$(printenv "$legacy")"
        legacy_used="${legacy_used:+$legacy_used }$legacy"
    fi
done
[ -z "$legacy_used" ] || echo "MANGROVE_* switches are read as TARPON_*; please rename: $legacy_used" >&2

# TARPON_SET=<name> reads the switches in tools/macos/sets/<name>.txt (one
# NAME=value a line, # comments), as a named set testers can compare runs by
# (#555). A variable already set in the environment wins over the set.
if [ -n "${TARPON_SET:-}" ]; then
    case "$TARPON_SET" in
        *[!A-Za-z0-9_-]*) echo "TARPON_SET names a file in tools/macos/sets: $TARPON_SET" >&2; exit 1 ;;
    esac
    applied=
    set_file="$ROOT/tools/macos/sets/$TARPON_SET.txt"
    [ -f "$set_file" ] || { echo "no switch set $TARPON_SET: the sets are $(ls "$ROOT/tools/macos/sets" | sed 's/\.txt$//' | tr '\n' ' ')" >&2; exit 1; }
    tab=$(printf '\t')
    cr=$(printf '\r')
    while IFS= read -r line || [ -n "$line" ]; do
        # A value ends where its text ends. The switches compare whole
        # values, so a space after "1", or the carriage return of a file
        # saved with Windows line ends, would turn a switch off, and one
        # after "0" would turn it on, while the line below still shows 1 or 0.
        while :; do
            case "$line" in
                *' '|*"$tab"|*"$cr") line=${line%?} ;;
                *) break ;;
            esac
        done
        case "$line" in
            ''|'#'*) continue ;;
            *=*) ;;
            *) echo "$set_file: not NAME=value: $line" >&2; exit 1 ;;
        esac
        name=${line%%=*}
        case "$name" in
            TARPON_*|WINE*) ;;
            *) echo "$set_file: not a TARPON_ or WINE variable: $line" >&2; exit 1 ;;
        esac
        if ! printenv "$name" > /dev/null; then
            export "$name=${line#*=}"
        fi
        applied="${applied:+$applied }$name=$(printenv "$name")"
    done < "$set_file"
    echo "switch set $TARPON_SET: $applied" >&2
fi

# Resolve a relative Wine override from the environment or the switch set.
case "${WINE:-}" in
    ''|/*) ;;
    *) WINE="$caller/$WINE" ;;
esac
TARGET=x86_64-pc-windows-gnullvm
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/tarpon-macos/target/wine-cx/bin/wine"
fi
[ -x "$WINE" ] || { echo "no Wine at $WINE: run tools/macos/build-crossover-wine.sh first" >&2; exit 1; }
# MetalFX's temporal scaler needs a valid code signature, and every Windows
# program runs as Wine's loader: unsigned, the Neural Engine refuses it and
# the scaler's command buffers time out (tools/macos/sign-wine.sh).
loader="$(dirname "$WINE")/../lib/wine/x86_64-unix/wine"
if [ -f "$loader" ] && ! codesign --verify "$loader" 2> /dev/null; then
    echo "warning: Wine's loader is not signed ($loader): MetalFX's temporal scaler will fail; run tools/macos/sign-wine.sh $(dirname "$(dirname "$WINE")")" >&2
fi
[ -d "$(dirname "$WINE")/../lib/external/D3DMetal.framework" ] || {
    echo "D3DMetal is missing: copy the redist/lib folder of Apple's evaluation environment over $(dirname "$WINE")/../lib" >&2
    exit 1
}
# The 64-thread argument clamp is compiled at build time with the DXC that
# D3DMetal ships: CrossOver's own compiler refuses it, and without it the
# one-thread form runs instead. A TARPON_HELPER_DXC already set wins.
DXC_LIB="$(dirname "$WINE")/../lib/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib"
if [ -z "${TARPON_HELPER_DXC:-}" ] && [ -f "$DXC_LIB" ]; then
    # A build product of this checkout, as its target/ holds them.
    helper="$ROOT/target/dxc-d3dmetal"
    mkdir -p "$ROOT/target"
    if [ ! -x "$helper" ] || [ tools/macos/dxc-d3dmetal.sh -nt "$helper" ]; then
        sh tools/macos/dxc-d3dmetal.sh "$helper" || helper=
    fi
    if [ -n "$helper" ]; then
        export DXC_LIB TARPON_HELPER_DXC="$helper"
    fi
fi
if [ "${TARPON_DIAGNOSTICS:-0}" = 1 ]; then
    cargo build --quiet --release -p tarpon --features diagnostics --target "$TARGET"
else
    cargo build --quiet --release -p tarpon --target "$TARGET"
fi
# D3D12 and DXGI: D3DMetal's (builtin), or with TARPON_HOST=metal ours,
# built beside tarpon.exe, where Wine finds native DLLs first.
host_dlls="d3d12,d3d12core,dxgi=b"
case "${TARPON_HOST:-}" in
    ''|d3d12) ;;
    metal)
        wine_dlls="$(dirname "$WINE")/../lib/wine/x86_64-windows"
        for dll in winemetal tarponmsc; do
            [ -f "$wine_dlls/$dll.dll" ] || {
                echo "TARPON_HOST=metal: $dll.dll is not in this Wine ($wine_dlls); run TARPON_WINEMETAL=1 ./setup.sh" >&2
                exit 1
            }
        done
        cargo build --quiet --release -p tarpon-d3d12 -p tarpon-dxgi --target "$TARGET"
        host_dlls="d3d12,dxgi=n;d3d12core=b"
        # The route's own default; the environment and a set win. Indirect
        # arguments are clamped in group passes: GTA's ~4,600 clamps a world
        # frame were each a dispatch behind a barrier in a serial encoder
        # (~22 ms of GPU and ~26 ms in ExecuteCommandLists a frame in
        # tarpon-gpu's `a_frame_of_prelude_clamps_timed`, 1.2 and 0.8 in
        # group passes).
        export TARPON_CLAMP_GROUPS="${TARPON_CLAMP_GROUPS:-1}"
        # Metal keeps the page permissions it saw when wrapping title memory.
        # Use a writable mapping of the same pages so shaders can write while
        # fault tracking still protects the title's mapping.
        export TARPON_D3D12_WRITABLE_ALIAS="${TARPON_D3D12_WRITABLE_ALIAS:-1}"
        # Dispatches keep D3D12's barriers only, in concurrent encoders (a
        # barrier after every dispatch, in serial encoders, drained the GPU
        # between GTA's ~4,300 dispatches a world frame); GPU work is not
        # labelled (TARPON_D3D12_GPU_DEBUG=1 labels it again, to name the
        # work that faults); indirect dispatches share their encoder; draws
        # and dispatches go to Metal in batches. Measured on an M3 Pro with
        # 18 GB in GTA's world: about 590 to 300 ms a frame.
        export TARPON_D3D12_DISPATCH_BARRIERS="${TARPON_D3D12_DISPATCH_BARRIERS:-d3d12}"
        export TARPON_D3D12_GPU_DEBUG="${TARPON_D3D12_GPU_DEBUG:-0}"
        export TARPON_D3D12_INDIRECT_ENCODERS="${TARPON_D3D12_INDIRECT_ENCODERS:-0}"
        export TARPON_D3D12_LEAN="${TARPON_D3D12_LEAN:-2}"
        echo "TARPON_HOST=metal: D3D12 and DXGI are Tarpon's own, on Metal (TARPON_CLAMP_GROUPS=$TARPON_CLAMP_GROUPS TARPON_D3D12_WRITABLE_ALIAS=$TARPON_D3D12_WRITABLE_ALIAS TARPON_D3D12_DISPATCH_BARRIERS=$TARPON_D3D12_DISPATCH_BARRIERS TARPON_D3D12_GPU_DEBUG=$TARPON_D3D12_GPU_DEBUG TARPON_D3D12_INDIRECT_ENCODERS=$TARPON_D3D12_INDIRECT_ENCODERS TARPON_D3D12_LEAN=$TARPON_D3D12_LEAN)" >&2
        ;;
    *) echo "TARPON_HOST is metal or d3d12 (the default), not $TARPON_HOST" >&2; exit 1 ;;
esac
# Ask Cargo where it built the executable, including any configured target directory.
metadata=$(cargo metadata --format-version 1 --no-deps)
target_dir=$(printf '%s\n' "$metadata" | /usr/bin/plutil -extract target_directory raw -o - -)
# The crates build tarpon_d3d12.dll and tarpon_dxgi.dll, so that they never
# stand in for the system's by accident; here they go beside tarpon.exe
# under the names Wine loads (D3DMetal's run with d3d12,dxgi=b and ignore them).
if [ "${TARPON_HOST:-}" = metal ]; then
    cp "$target_dir/$TARGET/release/tarpon_d3d12.dll" "$target_dir/$TARGET/release/d3d12.dll"
    cp "$target_dir/$TARGET/release/tarpon_dxgi.dll" "$target_dir/$TARGET/release/dxgi.dll"
fi
export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix-play}"
export WINEDEBUG="${WINEDEBUG:--all}"
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;$host_dlls${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
# Rosetta tells the game about AVX and AVX2, which it may check for.
export ROSETTA_ADVERTISE_AVX=1
# macOS 15's Rosetta runs AVX2 but its CPUID leaves it out, so tarpon's
# AVX2 check refuses a Mac that can run the game (M1 Max, 15.7.3).
if [ "$(sw_vers -productVersion | cut -d. -f1)" -ge 15 ]; then
    export TARPON_SKIP_CPU_CHECK="${TARPON_SKIP_CPU_CHECK:-1}"
fi
# A game left in the prefix (hung, or its window closed while it still ran)
# keeps its GPU memory; a second one on top ran a 32 GB Mac out of it and
# froze the whole display. End it first.
if [ "${1:-}" = run ]; then
    "$(dirname "$WINE")/wineserver" -k 2>/dev/null || true
    "$(dirname "$WINE")/wineserver" -w 2>/dev/null || true
    # Pads reach the game through SDL rather than raw HID: a DualSense over
    # Bluetooth sent no buttons to the game until Wine's bus was told so
    # (#829). Once per prefix; TARPON_HIDRAW=1 keeps raw HID.
    if [ "${TARPON_HIDRAW:-0}" != 1 ] && [ ! -f "$WINEPREFIX/.tarpon-no-hidraw" ] && [ -d "$WINEPREFIX" ]; then
        if "$WINE" reg add 'HKCU\Software\Wine\Bus' /v DisableHidraw /t REG_DWORD /d 1 /f >/dev/null 2>&1; then
            touch "$WINEPREFIX/.tarpon-no-hidraw"
        fi
        "$(dirname "$WINE")/wineserver" -w 2>/dev/null || true
    fi
fi
# With fault tracking on, Rosetta stops on a 256-bit store that writes across
# into a guarded page unless the loader splits it, and the loader splits the
# stores listed in <cache_dir>/wide. Without those lists the run ends in
# Rosetta's "EmulateForward" with no crash report. Make any that are missing
# before the title starts: a first run binds without --execute, so the cache
# holds the images to list (about two minutes for the executable, once).
# Skipped when the lists are named by hand (TARPON_PATCH_WIDE or
# TARPON_PATCH_WIDE_DIR), when the cache is moved (TARPON_CACHE_DIR or
# cache_dir in the config, a Windows path this script does not resolve), and
# with TARPON_WIDE_LISTS=0.
wide_lists() {
    [ "${TARPON_FAULT_TRACKING:-}" = 1 ] || return 0
    [ "${TARPON_WIDE_LISTS:-1}" != 0 ] || return 0
    [ -z "${TARPON_PATCH_WIDE:-}" ] && [ -z "${TARPON_PATCH_WIDE_DIR:-}" ] || return 0
    execute=
    for arg do
        case "$arg" in
            --) break ;;
            --execute) execute=1; break ;;
        esac
    done
    [ -n "$execute" ] || return 0
    # Wine launches from ROOT, so its default config is in this checkout.
    config="${TARPON_CONFIG:-$ROOT/tarpon.toml}"
    [ -f "$config" ] || [ -n "${TARPON_CONFIG:-}" ] || [ ! -f "$ROOT/mangrove.toml" ] || config="$ROOT/mangrove.toml"
    if [ -n "${TARPON_CACHE_DIR:-}" ] || { [ -f "$config" ] && grep -Eq '^[[:space:]]*cache_dir[[:space:]]*=' "$config"; }; then
        echo "wide-store lists: the cache is moved; make them with cargo xtask wide-stores --cache <cache_dir as a Mac path>" >&2
        return 0
    fi
    caches() { ls -d "$WINEPREFIX"/drive_c/users/*/AppData/Local/tarpon/cache "$WINEPREFIX"/drive_c/users/*/AppData/Local/mangrove/cache 2>/dev/null; }
    missing() {
        caches | while IFS= read -r cache; do
            for image in "$cache"/images/tarpon-image-*.dll; do
                [ -f "$image" ] || continue
                hash=${image##*/tarpon-image-}
                [ -f "$cache/wide/${hash%.dll}.txt" ] || { echo "$cache"; break; }
            done
        done
    }
    if [ -z "$(caches)" ] || ! ls "$(caches | head -n 1)"/images/tarpon-image-*.dll > /dev/null 2>&1; then
        echo "wide-store lists: binding the title once so the cache holds its images" >&2
        # Append the bind-only arguments and discard the original list.
        # The for loop iterates over its initial arguments, preserving each
        # path exactly, including whitespace and quotes.
        original_count=$#
        options=1
        for arg do
            if [ -n "$options" ]; then
                case "$arg" in
                    --execute) continue ;;
                    --) options= ;;
                esac
            fi
            set -- "$@" "$arg"
        done
        shift "$original_count"
        "$WINE" "$target_dir/$TARGET/release/tarpon.exe" "$@" > /dev/null 2>&1 || true
        "$(dirname "$WINE")/wineserver" -w 2>/dev/null || true
    fi
    missing | sort -u | while IFS= read -r cache; do
        echo "wide-store lists: making the missing ones in $cache (about two minutes the first time)" >&2
        cargo xtask wide-stores --cache "$cache" < /dev/null >&2 ||
            echo "wide-store lists: cargo xtask wide-stores failed; with fault tracking on, Rosetta may stop on a 256-bit store" >&2
    done
}
if [ "${1:-}" = run ]; then
    (cd "$ROOT" && wide_lists "$@")
fi
# TARPON_PAD_BRIDGE=1 (off by default) reads the pads through the native
# helper tools/macos/padbridge (Apple's GameController) instead of Wine's
# XInput: built here when missing or older than its source, started with this
# script's PID (which becomes Wine's when it execs below; the helper ends with
# it). The game reads the helper's file, a Mac path the variable then names.
if [ "${1:-}" = run ] && [ -n "${TARPON_PAD_BRIDGE:-}" ] && [ "$TARPON_PAD_BRIDGE" != 0 ]; then
    if [ "$TARPON_PAD_BRIDGE" = 1 ]; then
        TARPON_PAD_BRIDGE="$HOME/Library/Caches/tarpon-padbridge/pads.bin"
    fi
    export TARPON_PAD_BRIDGE
    helper="$ROOT/target/padbridge/padbridge"
    source_file="$ROOT/tools/macos/padbridge/padbridge.m"
    if [ ! -x "$helper" ] || [ "$source_file" -nt "$helper" ]; then
        mkdir -p "$(dirname "$helper")"
        /usr/bin/clang -O2 -fobjc-arc -arch arm64 -framework Foundation -framework GameController \
            -o "$helper" "$source_file" || { echo "pad bridge: the helper did not build" >&2; exit 1; }
    fi
    mkdir -p "$(dirname "$TARPON_PAD_BRIDGE")"
    "$helper" "$TARPON_PAD_BRIDGE" --watch-pid $$ 2>> "$(dirname "$TARPON_PAD_BRIDGE")/padbridge.log" &
    echo "pad bridge: pads read by $helper into $TARPON_PAD_BRIDGE" >&2
fi
# Keep the Mac and its display awake while Tarpon runs. Runs left alone
# stopped on the loading artwork at 0.8 fps, and a --cache pre-build paused
# for about 16 minutes, while the same builds went on with someone at the Mac
# (#554): display sleep hides the game's window, and macOS then throttles a
# hidden app (App Nap). caffeinate holds its assertions on behalf of Wine and
# lets them go when Wine exits, with Wine's exit status.
# TARPON_CAFFEINATE=0 leaves sleep to macOS.
if [ "${TARPON_CAFFEINATE:-1}" != 0 ] && [ -x /usr/bin/caffeinate ]; then
    exec /usr/bin/caffeinate -dim "$WINE" "$target_dir/$TARGET/release/tarpon.exe" "$@"
fi
exec "$WINE" "$target_dir/$TARGET/release/tarpon.exe" "$@"
