#!/usr/bin/env bash
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
#
# The one way to run on the card.
#
# Every silicon run goes through this script. It takes the card lock, refuses a
# board a previous run wedged, bounds the run, records a result line, and records
# a wedge itself when the run is killed instead of returning. The library half is
# `Device::open_hardware`: it refuses unless SKAM_CARD_WRAPPER=1 is set, which
# only this script sets, so `TT_HARDWARE=1 cargo test` cannot skip the floor.
#
# Usage:
#   scripts/card_run.sh -- <command> [args...]
#   scripts/card_run.sh --timeout 70 -- cargo test --release --test e2e one_test -- --exact
#   scripts/card_run.sh --timeout 0  -- <a step-level run the owner supervises>
#   scripts/card_run.sh --status
#
# Exit codes: the command's own; 2 refused before running (lock, marker, session);
# 124 the command timed out.
#
# Files, all in $SKAM_CARD_DIR (default /tmp/opencode, beside card.lock):
#   card.wedged    written by the library on a stall, or by this script on
#                  timeout/signal; cleared only by `skam card-clear`
#   card.session   written by the library on open, removed on a clean close
#   card.runner    written by this script, removed when the run left neither of
#                  the two above behind
#   card.results   one line per run, appended
#   card.lock      the flock every run holds

set -uo pipefail

DIR="${SKAM_CARD_DIR:-/tmp/opencode}"
if ! mkdir -p "$DIR" 2>/dev/null || [ ! -w "$DIR" ]; then
    DIR="${TMPDIR:-/tmp}/skamandros-card"
    mkdir -p "$DIR" || { echo "card_run: no writable state dir" >&2; exit 2; }
fi
WEDGED="$DIR/card.wedged"
SESSION="$DIR/card.session"
RUNNER="$DIR/card.runner"
RESULTS="$DIR/card.results"
LOCK="$DIR/card.lock"

TIMEOUT=70
while [ $# -gt 0 ]; do
    case "$1" in
        --status)
            echo "state directory: $DIR"
            for f in "$WEDGED" "$SESSION" "$RUNNER"; do
                if [ -e "$f" ]; then echo "--- $f"; cat "$f"; else echo "--- $f (none)"; fi
            done
            [ -e "$RESULTS" ] && { echo "--- $RESULTS (last 5)"; tail -5 "$RESULTS"; }
            exit 0
            ;;
        --timeout)
            shift
            [ $# -gt 0 ] || { echo "card_run: --timeout needs seconds (0 = the owner's uncapped step run)" >&2; exit 2; }
            TIMEOUT="$1"
            ;;
        --)
            shift
            break
            ;;
        -h|--help)
            sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "card_run: unknown option $1 (put the command after --)" >&2
            exit 2
            ;;
    esac
    shift
done

if [ $# -eq 0 ]; then
    echo "card_run: no command; usage: scripts/card_run.sh -- <command> [args...]" >&2
    exit 2
fi

refuse() {
    echo "card_run: refusing to run: $*" >&2
    echo "card_run: the board belongs to the owner until it is reset and cleared with \`skam card-clear\`" >&2
    exit 2
}

# The lock: one card run at a time, across every worktree and lane.
exec 9>"$LOCK" || { echo "card_run: cannot open $LOCK" >&2; exit 2; }
if ! flock -w 600 9; then
    refuse "another card run holds $LOCK"
fi

# The floor: a wedge marker or a session file refuses before the chip is touched.
[ -e "$WEDGED" ] && refuse "$WEDGED records a wedge"$'\n'"$(cat "$WEDGED")"
[ -e "$SESSION" ] && refuse "$SESSION says a previous run did not close the device"$'\n'"$(cat "$SESSION")"
[ -e "$RUNNER" ] && refuse "$RUNNER says another card run is live (or died without cleanup)"$'\n'"$(cat "$RUNNER")"

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
printf 'pid %s\nstarted %s\ncommand %s\n' "$$" "$(now)" "$*" > "$RUNNER" || refuse "cannot write $RUNNER"

echo "card_run: $(now) running: $*" >&2
echo "card_run: state dir $DIR, timeout ${TIMEOUT}s" >&2

started=$(date +%s)
export TT_HARDWARE=1
export SKAM_CARD_WRAPPER=1
export SKAM_CARD_DIR="$DIR"
export SKAM_CARD_TEST="$*"

if [ "$TIMEOUT" = "0" ]; then
    "$@"
    rc=$?
else
    timeout "$TIMEOUT" "$@"
    rc=$?
fi
elapsed=$(( $(date +%s) - started ))
line="$(now) exit=$rc elapsed=${elapsed}s timeout=${TIMEOUT}s cmd=$*"
echo "$line" >> "$RESULTS"
echo "card_run: $line" >&2

if [ $rc -eq 124 ] || [ $rc -eq 137 ] || [ $rc -eq 143 ]; then
    # The process was killed: it could not write its own marker, so write one.
    # The library's session file, if it got that far, is left as the second
    # witness. Atomic: temp file then rename.
    tmp="$WEDGED.tmp.$$"
    {
        echo "skamandros card wedge marker"
        echo "version 1"
        echo "pid $$"
        echo "when $(date +%s)"
        echo "tile unknown"
        echo "generation unknown"
        echo "wait wrapper (timeout ${TIMEOUT}s)"
        echo "test $*"
        echo "note the run was killed (exit $rc) before it could report its own wait; the session file, if any, names the process"
    } > "$tmp" && mv -f "$tmp" "$WEDGED"
    [ -e "$SESSION" ] || printf 'pid unknown\nstarted %s\nprogram (killed under the wrapper: %s)\n' "$started" "$*" > "$SESSION"
    echo "card_run: the run was killed; $WEDGED now refuses the card until the owner resets it and runs \`skam card-clear\`" >&2
fi

# The runner record is removed only when the run left no evidence behind: a
# clean exit, or a failure whose device session closed normally. A wedge marker
# or a session file stays, and so does this file beside it.
if [ ! -e "$WEDGED" ] && [ ! -e "$SESSION" ]; then
    rm -f "$RUNNER"
fi

exit $rc
