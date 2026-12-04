#!/bin/zsh
# Builds mangrovemsc, the Wine builtin DLL and unix library that bring Apple's
# Metal Shader Converter to Mangrove's Windows code (#221, docs/backend.md),
# and installs them into a Wine that tools/macos/build-crossover-wine.sh built:
#
#   tools/macos/build-mangrovemsc.sh <wine dir>
#
# The DLL (crates/mangrovemsc) is built for Windows and marked builtin with
# that Wine's winebuild; the unix library (crates/mangrovemsc-unix) is built
# for x86_64-apple-darwin, since the Wine process runs under Rosetta and the
# converter it loads (inside D3DMetal.framework) is x86-64. This checkout's
# Wine prefixes are updated so they can load the new builtin DLL.
set -eu
ROOT="${0:A:h:h:h}"
WINE_DIR=${1:?usage: build-mangrovemsc.sh <wine dir>}
cd "$ROOT"
export PATH="$(brew --prefix)/opt/rustup/bin:$PATH"
rustup target add x86_64-apple-darwin > /dev/null
cargo build --quiet --release -p mangrovemsc --target x86_64-pc-windows-gnullvm
cargo build --quiet --release -p mangrovemsc-unix --target x86_64-apple-darwin
dll=target/x86_64-pc-windows-gnullvm/release/mangrovemsc.dll
so=target/x86_64-apple-darwin/release/libmangrovemsc_unix.dylib
cp "$dll" "$WINE_DIR/lib/wine/x86_64-windows/mangrovemsc.dll"
"$WINE_DIR/bin/winebuild" --builtin "$WINE_DIR/lib/wine/x86_64-windows/mangrovemsc.dll"
cp "$so" "$WINE_DIR/lib/wine/x86_64-unix/mangrovemsc.so"
for prefix in ${WINE_DIR:h}/wineprefix*(N/); do
  WINEPREFIX=$prefix WINEDEBUG=-all "$WINE_DIR/bin/wine" wineboot -u > /dev/null 2>&1 || true
done
print "mangrovemsc installed"
