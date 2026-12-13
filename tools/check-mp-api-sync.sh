#!/bin/bash
# Checks that the multiplayer repository's copy of mangrove-mp-api matches the
# canonical one in this workspace (the leading doc header may differ).
# Usage: tools/check-mp-api-sync.sh [path-to-multiplayer-checkout]
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
other=${1:-$here/../mangrove-multiplayer}
a=$here/crates/mangrove-mp-api/src/lib.rs
b=$other/crates/mangrove-mp-api/src/lib.rs
[ -f "$b" ] || { echo "no multiplayer checkout at $other" >&2; exit 2; }
body() { sed -n '/^pub const API_VERSION/,$p' "$1"; }
if diff -u <(body "$a") <(body "$b"); then echo "mangrove-mp-api in sync"; else echo "mangrove-mp-api DIVERGED" >&2; exit 1; fi
