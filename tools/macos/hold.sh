#!/bin/bash
# hold.sh <log> <limit s> <command...>: waits until no GTA run, replay or other
# GPU hold is going, holds GPU-BUSY for the command (killed at <limit> s),
# then frees it and ends the Wine server of our own prefix.
# (Night agent 2's, labelled for the night/desc agent; recreated 7 Dec 2026
# after the original went away with a session scratch — same skeleton as
# mangrove-notes/scratch/_restore/sim/*/hold.sh.)
LOG=$1; LIMIT=$2; shift 2
N=$HOME/Developer/mangrove-notes
LOCK=$N/GPU-BUSY
busy() { pgrep -f '^/Users/[^ ]*release/victory.exe run' >/dev/null || pgrep -f '[s]cratchpad/metal-(cycle|run).sh' >/dev/null || pgrep -f '[v]ictory.exe replay' >/dev/null || [ -e $N/STOP-METAL ] || [ -e $LOCK ] || [ -e $N/GTA-WAITING ]; }
while busy; do sleep 15; done
echo "night/desc agent (mangrove-night2) tests since $(date +%T)" > $LOCK
unlock() { grep -q 'night/desc agent' $LOCK 2>/dev/null && rm -f $LOCK; }
trap unlock EXIT INT TERM HUP
start=$(date +%s)
echo "hold $(date +%T) $*" >> "$LOG"
timeout -k 3 $LIMIT "$@" >> "$LOG" 2>&1
echo "exit=$?" >> "$LOG"
WINEPREFIX=$HOME/Developer/mangrove/target/wineprefix $HOME/Library/Caches/mangrove-macos/target/wine-cx/bin/wineserver -k 2>/dev/null
unlock
echo "released $(date +%T) after $(( $(date +%s) - start )) s" >> "$LOG"