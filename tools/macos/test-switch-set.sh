#!/bin/sh
# Verify how tarpon.sh reads a switch set, without a build or a Wine: WINE
# names a file that does not exist, so tarpon.sh stops right after it has
# applied the set and said what it applied.
set -eu
dir="$(cd "$(dirname "$0")" && pwd)"
name="test-$$"
file="$dir/sets/$name.txt"
trap 'rm -f "$file"' EXIT

# What tarpon.sh prints on stderr for the set in $file, without the Wine line.
applied() {
    TARPON_SET="$name" WINE=/nonexistent/wine "$dir/tarpon.sh" --version 2>&1 | grep -v '^no Wine at ' || true
}
fail() { echo "$1" >&2; exit 1; }

# A value ends where its text ends: a space or tab after it, or the carriage
# return of a file saved with Windows line ends, is not part of it. The
# switches compare whole values, so "1 " would read as off and "0 " as on.
printf '# a comment\n\nTARPON_TEST_A=1 \nTARPON_TEST_B=0\t\r\nTARPON_TEST_C=a b\r\n' > "$file"
got="$(applied)"
want="switch set $name: TARPON_TEST_A=1 TARPON_TEST_B=0 TARPON_TEST_C=a b"
[ "$got" = "$want" ] || fail "a switch set's values must lose trailing white space: got '$got', want '$want'"

# A variable already set in the environment still wins over its line.
got="$(TARPON_TEST_A=7 applied)"
want="switch set $name: TARPON_TEST_A=7 TARPON_TEST_B=0 TARPON_TEST_C=a b"
[ "$got" = "$want" ] || fail "the environment must win over a switch set: got '$got', want '$want'"

# A line with no = sets nothing a switch could read, so it is refused.
printf 'TARPON_TEST_A\n' > "$file"
got="$(applied)"
case "$got" in
    *"not NAME=value: TARPON_TEST_A"*) ;;
    *) fail "a switch set line with no = must be refused: got '$got'" ;;
esac
