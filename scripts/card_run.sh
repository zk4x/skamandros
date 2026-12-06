#!/usr/bin/env bash
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
#
# The one way to run on the card.
#
# Simulator first is a protocol rule, not a wrapper feature (owner order
# 2026-11-27, zyx2 AGENTS.md `4a9a8c32`): run the same binary with
# TT_METAL_SIMULATOR set and TT_HARDWARE unset, read the output, then run it here.
# The card is attempted only after a sim pass or a named sim gap; there is no sim
# mode, no recording and no sim refusal in this script.
#
# Every silicon run goes through this script. It takes the card lock, refuses a
# board a previous run wedged, bounds the run, records a result line, and records
# a wedge itself when the run is killed instead of returning. The library half is
# `Device::open_hardware`: it refuses unless SKAM_CARD_WRAPPER=1 is set, which
# only this script sets, so `TT_HARDWARE=1 cargo test` cannot skip the floor.
#
# Usage:
#   scripts/card_run.sh -- <command> [args...]
#   scripts/card_run.sh --timeout 70 -- cargo test --test e2e one_test -- --exact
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
#   card.results   one line per run (with the run log's path), plus the failure
#                  extract and, for a killed run, the log tail
#   card-<run>.log the run's complete stdout+stderr, live through `tee`; the
#                  newest 200 are kept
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
            echo "--- run logs (newest first)"
            ls -1t "$DIR"/card-*.log 2>/dev/null | head -5 || echo "(none)"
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

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# The lock: one card run at a time, across every worktree and lane.
exec 9>"$LOCK" || { echo "card_run: cannot open $LOCK" >&2; exit 2; }
if ! flock -w 600 9; then
    refuse "another card run holds $LOCK"
fi

# The floor: a wedge marker refuses before the chip is touched, and nothing here
# ever removes it — that is `skam card-clear`, after the owner resets the board.
[ -e "$WEDGED" ] && refuse "$WEDGED records a wedge"$'\n'"$(cat "$WEDGED")"

# A session whose process is gone and with no wedge marker beside it is not
# evidence of a wedge: the run returned an error (or was killed before it could
# open) and the board is healthy. Reaping it is what keeps an ordinary failed
# test from costing the next lane an owner round trip. A session whose pid is
# alive still refuses.
skam_bin() {
    if [ -n "${SKAM_BIN:-}" ] && [ -x "$SKAM_BIN" ]; then echo "$SKAM_BIN"; return; fi
    if command -v skam >/dev/null 2>&1; then command -v skam; return; fi
    for c in ./target/release/skam ./target/debug/skam "$(dirname "$0")/../target/release/skam" "$(dirname "$0")/../target/debug/skam"; do
        [ -x "$c" ] && { echo "$c"; return; }
    done
    echo ""
}

session_pid() { awk '$1=="pid" {print $2; exit}' "$1" 2>/dev/null; }
pid_alive() { case "$1" in ''|unknown|0) return 1 ;; *) kill -0 "$1" 2>/dev/null ;; esac; }

reap_one() { # file, label
    [ -e "$1" ] || return 0
    [ -e "$WEDGED" ] && return 0        # evidence: never touched
    local p; p=$(session_pid "$1")
    pid_alive "$p" && return 0          # a live owner keeps the record
    local bin; bin=$(skam_bin)
    if [ -n "$bin" ]; then
        SKAM_CARD_DIR="$DIR" "$bin" card-reap >/dev/null 2>&1 || true
    fi
    # The binary may be missing or built before this fix; the decision is small
    # enough to repeat here, and it is the same rule: dead pid, no marker, gone.
    if [ -e "$1" ] && [ ! -e "$WEDGED" ] && ! pid_alive "$p"; then
        rm -f "$1"
    fi
    if [ ! -e "$1" ]; then
        local line="stale session from exited pid ${p:-unknown}, no wedge marker: cleared"
        echo "card_run: $line ($1)" >&2
        echo "$(now) $line file=$1" >> "$RESULTS"
    fi
}

reap_one "$SESSION"
reap_one "$RUNNER"

[ -e "$SESSION" ] && refuse "$SESSION says a previous run is still holding the device"$'\n'"$(cat "$SESSION")"
[ -e "$RUNNER" ] && refuse "$RUNNER says another card run is live (or died without cleanup)"$'\n'"$(cat "$RUNNER")"

# ── the library the run will load has to be the tree's ──────────────────────
# A stale `libskamandros.so` does not announce itself: it answers with the
# behaviour of the commit it was built from, so a session diagnoses a defect the
# tree already contains the fix for. That happened (`zyx2` NOTES 2026-12-03
# (16)): six card runs, a read-back written against a phantom race, and a
# `TT_HOST_DMA=0` control that "fixed" it — the rebuild was the fix, and the
# sources had never changed. The library's build id is recorded on every run
# line for the same reason, so a result can always name the binary it came from.
lib_of_run() {
    local dir
    local IFS=:
    for dir in ${LD_LIBRARY_PATH:-}; do
        [ -n "$dir" ] && [ -f "$dir/libskamandros.so" ] && { printf '%s\n' "$dir/libskamandros.so"; return; }
    done
}
# The newest source file newer than the library, or nothing.
newer_than_lib() {
    local lib=$1 root f found
    root=$(cd "$(dirname "$0")/.." && pwd)
    found=$(find "$root/src" "$root/firmware/src" -type f -name '*.rs' -newer "$lib" 2>/dev/null | head -1)
    if [ -z "$found" ]; then
        for f in "$root/Cargo.toml" "$root/Cargo.lock" "$root/build.rs"; do
            if [ -e "$f" ] && [ "$f" -nt "$lib" ]; then found=$f; break; fi
        done
    fi
    [ -n "$found" ] && printf '%s\n' "$found"
}
LIB=$(lib_of_run)
LIB_ID=none
if [ -n "${LIB:-}" ]; then
    LIB_ID=$(sha256sum "$LIB" 2>/dev/null | cut -c1-12)
    LIB_ID="${LIB_ID:-unknown}"
    NEWER=$(newer_than_lib "$LIB")
    if [ -n "${NEWER:-}" ]; then
        if [ "${SKAM_ALLOW_STALE_LIB:-}" = "1" ]; then
            echo "card_run: WARNING $LIB (id $LIB_ID) is older than $NEWER; SKAM_ALLOW_STALE_LIB=1, the run's log records it" >&2
        else
            echo "card_run: refusing to run: the library this run would load is older than the tree" >&2
            echo "  library: $LIB (id $LIB_ID)" >&2
            echo "  newer:   $NEWER" >&2
            echo "  build it: (cd $(cd "$(dirname "$0")/.." && pwd) && cargo build) — or set SKAM_ALLOW_STALE_LIB=1 to run a stale binary on purpose" >&2
            exit 2
        fi
    fi
fi


printf 'pid %s\nstarted %s\ncommand %s\n' "$$" "$(now)" "$*" > "$RUNNER" || refuse "cannot write $RUNNER"

# One run yields the whole diagnosis: the complete stdout+stderr goes to a
# per-run log while the caller still sees it live, and the summary in
# `card.results` names that log. A failing assertion's text, its left/right
# values and the panic's file:line are then in the invocation that failed — a
# second run to rediscover them is forbidden (zyx2 AGENTS.md, ba19baaa).
RUN_ID="$(date -u +%Y%m%dT%H%M%S)-$$"
LOG="$DIR/card-$RUN_ID.log"
: > "$LOG" || refuse "cannot write the run log $LOG"

# Keep the directory bounded: the newest 200 per-run logs survive, so a long
# session cannot fill /tmp.
prune_logs() {
    local keep=200
    ls -1t "$DIR"/card-*.log 2>/dev/null | tail -n +$((keep + 1)) | while read -r f; do
        rm -f "$f"
    done
}
prune_logs

echo "card_run: $(now) running: $*" | tee -a "$LOG" >&2
echo "card_run: state dir $DIR, timeout ${TIMEOUT}s, log $LOG, library ${LIB:-none} (id $LIB_ID)" | tee -a "$LOG" >&2

started=$(date +%s)
export TT_HARDWARE=1
export SKAM_CARD_WRAPPER=1
export SKAM_CARD_DIR="$DIR"
export SKAM_CARD_TEST="$*"

# `tee` keeps the caller's live view and the file identical; `PIPESTATUS[0]` is
# the command's own status, not tee's.
if [ "$TIMEOUT" = "0" ]; then
    "$@" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
else
    timeout "$TIMEOUT" "$@" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
fi
elapsed=$(( $(date +%s) - started ))
line="$(now) exit=$rc elapsed=${elapsed}s timeout=${TIMEOUT}s log=$LOG lib=${LIB:-none}@${LIB_ID} cmd=$*"
echo "$line" >> "$RESULTS"
echo "card_run: $line" >&2

# The value in the summary file as well as in the per-run log: from the panic's
# file:line and the assertion that follows it to the end, bounded to 20 lines so
# the extract carries the left/right values without swallowing the log.
extract() {
    local log=$1 panic assert start
    panic=$(grep -nE 'panicked at' "$log" 2>/dev/null | tail -1 | cut -d: -f1)
    assert=$(grep -nE 'assertion|assert_eq!|assert!|Error:|error\[E[0-9]+\]' "$log" 2>/dev/null | tail -1 | cut -d: -f1)
    if [ -n "${panic:-}" ] && [ -n "${assert:-}" ]; then
        if [ "$panic" -lt "$assert" ]; then start=$panic; else start=$assert; fi
    else
        start="${panic:-${assert:-}}"
    fi
    if [ -n "${start:-}" ]; then
        tail -n +"$start" "$log" | head -20
    else
        tail -20 "$log"
    fi
}

if [ "$rc" -ne 0 ]; then
    {
        echo "extract (last failure lines from the run log):"
        extract "$LOG" | sed 's/^/  /'
    } >> "$RESULTS"
fi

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
        echo "log $LOG"
        echo "note the run was killed (exit $rc) before it could report its own wait; the session file, if any, names the process"
    } > "$tmp" && mv -f "$tmp" "$WEDGED"
    [ -e "$SESSION" ] || printf 'pid unknown\nstarted %s\nprogram (killed under the wrapper: %s)\n' "$started" "$*" > "$SESSION"
    {
        echo "killed-run tail (last 40 lines of $LOG):"
        tail -40 "$LOG" | sed 's/^/  /'
    } >> "$RESULTS"
    echo "card_run: the run was killed; $WEDGED now refuses the card until the owner resets it and runs \`skam card-clear\`" >&2
fi

# The runner record is removed only when the run left no evidence behind: a
# clean exit, or a failure whose device session closed normally. A wedge marker
# or a session file stays, and so does this file beside it.
if [ ! -e "$WEDGED" ] && [ ! -e "$SESSION" ]; then
    rm -f "$RUNNER"
fi

exit $rc
