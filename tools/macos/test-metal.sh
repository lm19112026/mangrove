#!/bin/zsh
# Runs a crate's tests under Wine on Mangrove's own D3D12 and DXGI on Metal
# (crates/mangrove-d3d12, crates/mangrove-dxgi) instead of D3DMetal's
# (docs/backend.md):
#
#   tools/macos/test-metal.sh <package> [cargo test arguments...]
#
# e.g. tools/macos/test-metal.sh mangrove-dxgi --test present, or
#      tools/macos/test-metal.sh mangrove-gpu --lib -- draw::tests
#
# It builds both DLLs (mangrove_d3d12.dll and mangrove_dxgi.dll, named so that
# they never stand in for the system's by accident), puts them beside the
# test executables as d3d12.dll and dxgi.dll (Windows loads a DLL from there
# before the system's), runs the tests with WINEDLLOVERRIDES="d3d12,dxgi=n",
# and takes the DLLs away again, so the next plain run is on D3DMetal. The
# Wine needs winemetal and mangrovemsc (MANGROVE_WINEMETAL=1 ./setup.sh).
# mangrove-d3d12's own tests call the crate directly and need none of this:
# tools/macos/test-wine.sh -p mangrove-d3d12 --test <name>.
set -u
ROOT="${0:A:h:h:h}"
cd "$ROOT"
pkg=${1:?usage: test-metal.sh <package> [cargo test arguments...]}
shift
export PATH="$(brew --prefix)/opt/rustup/bin:$PATH"
target=x86_64-pc-windows-gnullvm
profile=dev
next_arg=
target_dir_arg=()
for arg in "$@"; do
    [ "$arg" != -- ] || break
    if [ -n "$next_arg" ]; then
        case "$next_arg" in
            --profile) profile="$arg" ;;
            --target-dir) target_dir_arg=("$arg") ;;
        esac
        next_arg=
        continue
    fi
    case "$arg" in
        --release) profile=release ;;
        --profile|--target-dir) next_arg="$arg" ;;
        --profile=*) profile="${arg#--profile=}" ;;
        --target-dir=*) target_dir_arg=("${arg#--target-dir=}") ;;
    esac
done
case "$next_arg" in
    --profile)
        echo "--profile needs a Cargo profile name" >&2
        exit 2
        ;;
    --target-dir) target_dir_arg=("") ;;
esac
# Use the same directory for the DLLs, test executables and Cargo metadata.
if (( ${#target_dir_arg} )); then
    if [ -z "${target_dir_arg[1]}" ]; then
        echo "--target-dir needs a directory" >&2
        exit 2
    fi
    export CARGO_TARGET_DIR="${target_dir_arg[1]}"
fi
case "$profile" in
    dev|test) profile_dir=debug ;;
    release|bench) profile_dir=release ;;
    *) profile_dir="$profile" ;;
esac
cargo build --quiet -p mangrove-d3d12 -p mangrove-dxgi --target "$target" --profile "$profile" || exit $?
# Build the test executables before putting the DLLs beside them. Keep this
# Cargo flag ahead of any `--` in the forwarded test arguments.
tools/macos/test-wine.sh -p "$pkg" --no-run "$@" || exit $?
metadata=$(cargo metadata --format-version 1 --no-deps) || exit $?
target_dir=$(printf '%s\n' "$metadata" | /usr/bin/plutil -extract target_directory raw -o - -) || exit $?
dir="$target_dir/$target/$profile_dir"
deps="$dir/deps"
lock="$deps/.mangrove-metal-test"
if ! mkdir "$lock"; then
    echo "cannot reserve $deps for Metal tests" >&2
    exit 1
fi
trap 'rmdir "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for dll in d3d12.dll dxgi.dll; do
    if [[ -e "$deps/$dll" || -L "$deps/$dll" ]]; then
        echo "refusing to replace existing $deps/$dll" >&2
        exit 1
    fi
done
# Clean up even if only one copy succeeds.
trap 'rm -f "$deps/d3d12.dll" "$deps/dxgi.dll"; rmdir "$lock"' EXIT
cp "$dir/mangrove_d3d12.dll" "$deps/d3d12.dll" || exit $?
cp "$dir/mangrove_dxgi.dll" "$deps/dxgi.dll" || exit $?
WINEDLLOVERRIDES="d3d12,dxgi=n;d3d12core=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}" tools/macos/test-wine.sh -p "$pkg" "$@"
