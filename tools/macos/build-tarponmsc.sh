#!/bin/zsh
# Builds tarponmsc, the Wine builtin DLL and unix library that bring Apple's
# Metal Shader Converter to Tarpon's Windows code (#221, docs/backend.md),
# and installs them into a Wine that tools/macos/build-crossover-wine.sh built:
#
#   tools/macos/build-tarponmsc.sh <wine dir>
#
# The DLL (crates/tarponmsc) is built for Windows and marked builtin with
# that Wine's winebuild; the unix library (crates/tarponmsc-unix) is built
# for x86_64-apple-darwin, since the Wine process runs under Rosetta and the
# converter it loads (inside D3DMetal.framework) is x86-64. This checkout's
# Wine prefixes are updated so they can load the new builtin DLL.
set -eu
ROOT="${0:A:h:h:h}"
WINE_DIR=${1:?usage: build-tarponmsc.sh <wine dir>}
cd "$ROOT"
export PATH="$(brew --prefix)/opt/rustup/bin:$PATH"
rustup target add x86_64-apple-darwin > /dev/null
cargo build --quiet --release -p tarponmsc --target x86_64-pc-windows-gnullvm
cargo build --quiet --release -p tarponmsc-unix --target x86_64-apple-darwin
dll=target/x86_64-pc-windows-gnullvm/release/tarponmsc.dll
so=target/x86_64-apple-darwin/release/libtarponmsc_unix.dylib
cp "$dll" "$WINE_DIR/lib/wine/x86_64-windows/tarponmsc.dll"
"$WINE_DIR/bin/winebuild" --builtin "$WINE_DIR/lib/wine/x86_64-windows/tarponmsc.dll"
cp "$so" "$WINE_DIR/lib/wine/x86_64-unix/tarponmsc.so"
for prefix in ${WINE_DIR:h}/wineprefix*(N/); do
  WINEPREFIX=$prefix WINEDEBUG=-all "$WINE_DIR/bin/wine" wineboot -u > /dev/null 2>&1 || true
done
print "tarponmsc installed"
