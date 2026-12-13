#!/bin/zsh
# Installs DXMT's winemetal, the bridge from Windows code under Wine to
# Metal, into a Wine that tools/macos/build-crossover-wine.sh built, for the
# opt-in Metal host (issue #221, docs/backend.md).
#
#   tools/macos/install-winemetal.sh <wine dir>
#
# winemetal is a Wine builtin DLL (winemetal.dll) and its unix library
# (winemetal.so). They come from DXMT's v0.80 release (3Shain/dxmt, MIT
# licence; later releases are LGPL-2.1+), checked against a pinned SHA-256,
# and only those two files are taken. Nothing else of DXMT is installed, so
# D3D11 and DXGI stay Wine's and D3DMetal's. Run again at any time: an
# installed copy of the same version is left alone.
set -eu
WINE_DIR=${1:?usage: install-winemetal.sh <wine dir>}
VERSION=v0.80
SHA256=8f260e36b5739e68f3bad613381441385c4dc7b85b78ba8de653d5a6a264529d
URL=https://github.com/3Shain/dxmt/releases/download/$VERSION/dxmt-$VERSION-builtin.tar.gz
dll_dir=$WINE_DIR/lib/wine/x86_64-windows
so_dir=$WINE_DIR/lib/wine/x86_64-unix
stamp=$WINE_DIR/.winemetal-version
[[ -d $dll_dir && -d $so_dir ]] || { print -u2 "install-winemetal: $WINE_DIR is not a Wine install"; exit 1; }
if [[ -f $stamp && "$(cat $stamp)" == $VERSION && -f $dll_dir/winemetal.dll && -f $so_dir/winemetal.so ]]; then
  print "winemetal $VERSION already installed"
  exit 0
fi
cache=$HOME/Library/Caches/mangrove-macos/dxmt
mkdir -p $cache
tgz=$cache/dxmt-$VERSION-builtin.tar.gz
if [[ ! -f $tgz ]]; then
  curl -fsSL -o $tgz.part $URL
  mv $tgz.part $tgz
fi
if [[ "$(shasum -a 256 $tgz | cut -d' ' -f1)" != $SHA256 ]]; then
  rm -f $tgz
  print -u2 "install-winemetal: the download does not match its pinned checksum; run again"
  exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf $tmp' EXIT
tar -xzf $tgz -C $tmp $VERSION/x86_64-windows/winemetal.dll $VERSION/x86_64-unix/winemetal.so
cp $tmp/$VERSION/x86_64-windows/winemetal.dll $dll_dir/
cp $tmp/$VERSION/x86_64-unix/winemetal.so $so_dir/
print $VERSION >| $stamp
# Prefixes made before this have no placeholder for the new builtin DLL, and
# Wine looks for builtins through those: update this checkout's own
# (`target/wineprefix*`), so tests and runs can load it.
for prefix in ${WINE_DIR:h}/wineprefix*(N/); do
  WINEPREFIX=$prefix WINEDEBUG=-all $WINE_DIR/bin/wine wineboot -u > /dev/null 2>&1 || true
done
print "winemetal $VERSION installed"
