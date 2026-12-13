#!/bin/zsh
# Signs Wine's loaders and server ad hoc where they are not signed:
#   tools/macos/sign-wine.sh [<wine folder>]   (default target/wine-cx)
#
# CrossOver's ntdll starts every Windows program by re-executing
# lib/wine/x86_64-unix/wine through a link named after the .exe
# (preloader_exec in dlls/ntdll/unix/loader.c). A source build of Wine
# leaves its executables unsigned, so a Wine process has no valid code
# signature: csops(CS_OPS_STATUS) has no CS_VALID after the re-exec.
# macOS services that check their caller then refuse it. The Neural Engine
# refuses MetalFX temporal's model (com.apple.appleneuralengine Code=26),
# and under load the scaler's command buffers take about 4 s each and time
# out (macbox-gdk dffcb7fbfa, checked both ways on an M5 Max, macOS 27.2).
# An ad hoc signature is enough.
#
# Signing replaces the file, so a running Wine keeps the old one and the
# next start takes the signed one; Wine makes fresh links to it. A signed
# file is left alone, so this can run on every setup and after every build.
set -e
dir=${1:-${0:A:h:h:h}/target/wine-cx}
[[ -x $dir/bin/wine ]] || { print -u2 "sign-wine.sh: no Wine at $dir"; exit 1; }
for f in bin/wine bin/wineserver lib/wine/x86_64-unix/wine; do
  file=$dir/$f
  [[ -f $file ]] || continue
  codesign --verify "$file" 2> /dev/null && continue
  print "signing $f ad hoc"
  codesign -f -s - "$file" > /dev/null || {
    print -u2 "sign-wine.sh: could not sign $file (codesign's message is above)"
    exit 1
  }
done
