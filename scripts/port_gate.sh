#!/usr/bin/env bash
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
#
# The port gate: the compiler's output layers, captured byte for byte, so a
# run before the IR port and a run after it can be diffed and the emitted
# program proven unchanged.
#
#   scripts/port_gate.sh save <dir>      run every case, write <dir>/<case>.txt
#   scripts/port_gate.sh diff <a> <b>    diff every case between two saved runs;
#                                        PASS/FAIL per case, non-zero exit on any
#                                        difference or any case missing from a run
#
# The three layers, from the switches the compiler already has (all print to
# stderr, in this fixed order per compile):
#
#   1. the virtual kernel listing        SKAM_IR=1     (src/compile.rs, the
#                                                      "--- virtual kernel ---")
#   2. the machine listing + order       SKAM_MIR=1   (src/compile.rs, the
#         ("--- machine kernel ---" and      "--- machine kernel ---")
#          "--- synchronization order ---") SKAM_ORDER=1 (src/debug.rs machine())
#      and the per-role MIR streams     SKAM_MIR=1   (src/compile.rs, the
#                                                      "=== Reader ===" ... streams)
#   3. the encoded words per role       SKAM_IR=1     (src/debug.rs programs(),
#                                                      the "--- encoded programs ---")
#
# A case file is the run's raw stderr: the compiler's own output in the order
# the compiler produces it, with the test harness's stdout (which carries the
# run's timing and so is not byte-stable) discarded. SKAM_IR additionally
# prints the placed programs at launch (src/runtime.rs, "--- placed programs ---");
# it rides along and is part of what the diff proves unchanged.
#
# The cases: every #[test] in tests/coverage.rs (derived from the file, in
# file order), plus exactly three cheap e2e programs. The three, and why:
#
#   a_copy_kernel_runs_on_the_simulator    the mover-only axis: COPY_8K is two
#       page copies DRAM->L1->DRAM, no compute core at all. The reader/writer
#       roles and the ring/argument plan, nothing else.
#   an_elementwise_kernel_runs_on_the_simulator
#       the single-tile compute axis: NEG_TILE runs the whole datapath
#       (inbound mover, unpack, math, pack, outbound mover) over one 32x32
#       tile, so every role's stream and every encoded program is exercised.
#   a_constant_loop_runs_on_the_simulator
#       the loop axis: NEG_TWO_TILES is the constant loop form, a RISC-V
#       branch in every role and a cb a loop trip paces.
#
# Each is a text program compiled through ttCompile (the text compiler) and
# run with one launch on the simulator; none needs a model file, a checkpoint
# tensor or weights, which is what makes them safe to compile without the
# model. Everything heavier (rings, grids, RMW, fanned-out launches) is
# already covered by the coverage suite's shapes.
#
# Runs on the simulator only: TT_METAL_SIMULATOR is the prebuilt
# ~/Dev/cpp/ttsim/src/_out/release_bh/libttsim.so (never rebuilt here, no
# trace machinery, no trace files), TT_HARDWARE is unset before every run and
# never set, and ZYX_DEV is pinned as the other scripts pin it. The card is
# not touched by this script in any mode.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SIM="$HOME/Dev/cpp/ttsim/src/_out/release_bh/libttsim.so"
TIMEOUT=${SKAM_GATE_TIMEOUT:-600}
ZYX_DEV=${ZYX_DEV:-tt}

# The card must not be touched: nothing below sets TT_HARDWARE, and a caller's
# stale TT_HARDWARE=1 must not leak into a case run either.
unset TT_HARDWARE

# Every #[test] fn in tests/coverage.rs, in file order. An #[ignore] between
# the attribute and the fn does not break the pairing; there are none today.
coverage_cases() {
    awk '
        /^#\[test\]/ { want = 1; next }
        want && /^fn [a-z0-9_]/ {
            name = $0
            sub(/^fn /, "", name)
            sub(/\(.*$/, "", name)
            print name
            want = 0
        }
    ' "$ROOT/tests/coverage.rs"
}

# The three e2e cases, named in the header above.
e2e_cases() {
    printf '%s\n' \
        a_copy_kernel_runs_on_the_simulator \
        an_elementwise_kernel_runs_on_the_simulator \
        a_constant_loop_runs_on_the_simulator
}

# Build both test binaries once; print the path of each executable, one per
# line, or fail with the compiler's own error lines. The Executable lines are
# what `cargo test --no-run` prints for each test target; the newest-binary
# fallback keeps the gate running if the line's format ever moves.
build() {
    local log="$1" bin
    ( cd "$ROOT" && cargo test --no-run --test coverage --test e2e ) >"$log" 2>&1 || {
        echo "port_gate: cargo test --no-run failed; the error lines:" >&2
        grep -E '^error' "$log" | head -20 >&2
        return 1
    }
    for spec in coverage e2e; do
        bin=$(sed -n "s/.*Executable tests\/$spec\.rs (\([^)]*\)).*/\1/p" "$log" | tail -1)
        if [ -z "$bin" ]; then
            # The build script may put the binary anywhere under target/debug;
            # the newest executable whose name starts with the test's own is it.
            bin=$(find "$ROOT/target/debug" -type f -perm -u+x -name "$spec-*" \
                2>/dev/null | grep -v '\.d$' | xargs -r ls -t 2>/dev/null | head -1)
        fi
        [ -n "$bin" ] && [ -x "$bin" ] || {
            echo "port_gate: no $spec test binary found after the build" >&2
            return 1
        }
        [ "${bin:0:1}" = "/" ] || bin="$ROOT/$bin"
        printf '%s\n' "$bin"
    done
}

# One case: run the test binary filtered to the test, capture the run's stderr
# (the compiler's layers) into the case file, and report one line. The test's
# own exit status is checked; a non-zero exit or an empty case file fails the
# case, because a gate that captured nothing proves nothing.
# The filter is the bare test name: an integration test binary's libtest paths
# are bare function names, so `--exact <name>` matches exactly that one test
# (`suite::<name>` matches none of them).
run_case() { # <test-name> <binary> <out-file> <log-dir>
    local name=$1 bin=$2 out=$3 logs=$4
    local rc
    env AGENT=1 "TT_METAL_SIMULATOR=$SIM" "ZYX_DEV=$ZYX_DEV" \
        SKAM_IR=1 SKAM_MIR=1 SKAM_ORDER=1 \
        timeout "$TIMEOUT" "$bin" "$name" --exact --test-threads=1 --nocapture \
        >"$logs/$name.out" 2>"$logs/$name.err"
    rc=$?
    mv "$logs/$name.err" "$out"
    local bytes
    bytes=$(wc -c <"$out")
    if [ "$rc" -ne 0 ] || [ "$bytes" -eq 0 ]; then
        printf 'FAIL %s (exit %s, %s bytes)\n' "$name" "$rc" "$bytes"
        echo "--- last 20 lines of stdout:"
        tail -20 "$logs/$name.out"
        echo "--- last 20 lines of stderr:"
        tail -20 "$out"
        return 1
    fi
    printf 'ok   %s %s bytes\n' "$name" "$bytes"
    return 0
}

save() {
    local dir=${1:?usage: port_gate.sh save <dir>}
    [ -f "$SIM" ] || { echo "port_gate: no simulator at $SIM (never rebuilt here)" >&2; exit 2; }
    mkdir -p "$dir" || { echo "port_gate: cannot create $dir" >&2; exit 2; }
    local logs
    logs=$(mktemp -d "${TMPDIR:-/tmp}/port-gate-logs.XXXXXX") || {
        echo "port_gate: cannot create a log dir" >&2; exit 2; }

    local bins
    bins=$(build "$logs/build.log") || exit 1
    local coverage_bin e2e_bin
    coverage_bin=$(printf '%s\n' "$bins" | sed -n 1p)
    e2e_bin=$(printf '%s\n' "$bins" | sed -n 2p)

    local fail=0 name
    for name in $(coverage_cases); do
        run_case "$name" "$coverage_bin" "$dir/$name.txt" "$logs" || fail=1
    done
    for name in $(e2e_cases); do
        run_case "$name" "$e2e_bin" "$dir/$name.txt" "$logs" || fail=1
    done

    rm -rf "$logs"
    if [ "$fail" -ne 0 ]; then
        echo "port_gate: save finished with failures above" >&2
        exit 1
    fi
    echo "port_gate: every case saved under $dir"
}

diff_runs() {
    local a=${1:?usage: port_gate.sh diff <a> <b>}
    local b=${2:?usage: port_gate.sh diff <a> <b>}
    [ -d "$a" ] || { echo "port_gate: $a is not a directory" >&2; exit 2; }
    [ -d "$b" ] || { echo "port_gate: $b is not a directory" >&2; exit 2; }

    # Every case either run saved: the union of the two runs' case files, so a
    # case missing from one run is a FAIL, not a silent skip.
    local names fail=0 name
    names=$( { ls "$a" 2>/dev/null; ls "$b" 2>/dev/null; } \
        | grep '\.txt$' | sed 's/\.txt$//' | sort -u )
    [ -n "$names" ] || { echo "port_gate: no case files in either run" >&2; exit 2; }
    for name in $names; do
        if [ ! -f "$a/$name.txt" ] || [ ! -f "$b/$name.txt" ]; then
            echo "FAIL $name (missing from one of the two runs)"
            fail=1
            continue
        fi
        if diff -q "$a/$name.txt" "$b/$name.txt" >/dev/null 2>&1; then
            echo "PASS $name"
        else
            echo "FAIL $name (the emitted program changed)"
            diff -u "$a/$name.txt" "$b/$name.txt" | head -40
            fail=1
        fi
    done
    if [ "$fail" -ne 0 ]; then
        echo "port_gate: the port changed the emitted program" >&2
        exit 1
    fi
    echo "port_gate: every case byte-identical"
}

case "${1:-}" in
    save) shift; save "${1:-}" ;;
    diff) shift; diff_runs "${1:-}" "${2:-}" ;;
    *) sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
