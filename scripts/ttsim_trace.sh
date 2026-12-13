#!/usr/bin/env bash
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
#
# One command per question, on the traced simulator build.
#
#   scripts/ttsim_trace.sh watch <test> <datum> [tile]
#       One datum's timeline: every write, every read, the producer page the
#       value came from, and what each pipe was executing at that clock.
#       datum: dst:<row>:<col> | src_a:<bank>:<row>:<col> |
#              src_b:<bank>:<row>:<col> | l1:<byte-address>
#
#   scripts/ttsim_trace.sh debug <test>
#       One command for a wrong value: run the test, print the anomalies the
#       simulator's own model refuses to call correct (an unpack reading a page
#       nothing wrote, a pack reading a Dst row nothing wrote), then where each
#       role spent its clocks, then the test's own verdict.
#
#   scripts/ttsim_trace.sh perf <test>
#       Where the clock went: per role and opcode, and the cycles each role
#       waited for its next instruction, worst first. No trace bits beyond the
#       instruction lines.
#
#   scripts/ttsim_trace.sh trace <test> [bits]
#       Per-opcode counts, the clock span, and every unpack's L1 read.
#
#   scripts/ttsim_trace.sh bench <test>
#       The test's own hot-run lines (ms, TFLOP/s, tok/s), no tracing.
#
#   scripts/ttsim_trace.sh build
#       Rebuild the traced ttsim from source.
#
# The simulator is built from source so the trace hooks are present:
#   TTSIM_SRC        the ttsim checkout (default ~/Dev/cpp/ttsim)
#   TTSIM_TRACE_OP   restrict instruction lines to these opcode bytes
#   TTSIM_TRACE_L1   extra L1 ranges to dump at each traced word (addr:len,...)
#   TTSIM_TRACE_AT   instruction words that dump the full tensix state
#   TTSIM_TRACE_MAX  line cap (the run continues)
#   TTSIM_TRACE_TIMEOUT  seconds before the run is killed (default 600)
#   TTSIM_TEST       the test file a mode runs (default e2e)
#
# Trace bits (TTSIM_TRACE), for the raw modes: 1 tensix lines, 2 riscv lines,
# 4 full state dump, 8 dump a src bank when it becomes valid, 16 dump the L1 an
# unpack read, 32 each Dest datum a pack reads, 64 each MVMUL's operands.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC=${TTSIM_SRC:-$HOME/Dev/cpp/ttsim}
OUT="$SRC/src/_out/release_bh"
LIB="$OUT/libttsim.so"
DIR=${SKAM_TRACE_DIR:-/tmp/opencode}

build() {
    ( cd "$SRC" && ./make.py src/_out/release_bh/libttsim.so )
    cp "$ROOT/vendor/soc_descriptor.yaml" "$OUT/"
}

# run <test> <bits> <watch> <tile> <tag>; echoes the trace path
run() {
    local test=$1 bits=$2 watch=$3 tile=$4 tag=$5
    mkdir -p "$ROOT/target/debug/deps" "$DIR"
    ( cd "$ROOT" && cargo build -q ) >/dev/null 2>&1
    local trace="$DIR/ttsim-$tag.txt"
    local out="$DIR/ttsim-$tag.out"
    local -a envs=(
        AGENT=1 "TT_METAL_SIMULATOR=$LIB" "TTSIM_TRACE=$bits" "TTSIM_TRACE_FILE=$trace"
        "TTSIM_TRACE_MAX=${TTSIM_TRACE_MAX:-2000000}"
    )
    envs+=("TTSIM_AUDIT=${TTSIM_AUDIT:-0}")
    [ -n "$watch" ] && envs+=("TTSIM_TRACE_WATCH=$watch")
    [ -n "$tile" ] && envs+=("TTSIM_TRACE_TILE=$tile")
    ( cd "$ROOT" && env "${envs[@]}" timeout "${TTSIM_TRACE_TIMEOUT:-600}" \
      cargo test --test "${TTSIM_TEST:-e2e}" "$test" -- --exact --nocapture --test-threads=1 ) > "$out" 2>&1 || {
        # A failing test still writes its trace: the trace is the point.
        if [ ! -s "$trace" ]; then
            echo "run failed before producing a trace, output in $out" >&2
            sed -n '1,40p' "$out" >&2
            return 1
        fi
    }
    echo "$trace"
}

case "${1:-}" in
    build) build ;;
    watch)
        test=${2:?usage: ttsim_trace.sh watch <test> <datum> [tile]}
        datum=${3:?datum: dst:r:c | src_a:b:r:c | src_b:b:r:c | l1:addr}
        tile=${4:-0}
        build
        trace=$(run "$test" 0 "$datum" "$tile" "watch-$test")
        python3 "$ROOT/scripts/ttsim_trace.py" watch "$trace"
        ;;
    debug)
        test=${2:?usage: ttsim_trace.sh debug <test>}
        export TTSIM_AUDIT=1
        build
        trace=$(run "$test" 1 "" "" "debug-$test")
        python3 "$ROOT/scripts/ttsim_trace.py" audit "$trace"
        echo
        python3 "$ROOT/scripts/ttsim_trace.py" perf "$trace"
        echo
        echo "test verdict:"
        grep -E "panicked|assertion|left:|right:|test result|bf8 matmul|TFLOP" "${trace%.txt}.out" | tail -6 || true
        ;;
    perf)
        test=${2:?usage: ttsim_trace.sh perf <test>}
        build
        trace=$(run "$test" 1 "" "" "perf-$test")
        python3 "$ROOT/scripts/ttsim_trace.py" perf "$trace"
        ;;
    trace)
        test=${2:?usage: ttsim_trace.sh trace <test> [bits]}
        build
        trace=$(run "$test" "${3:-17}" "" "" "trace-$test")
        python3 "$ROOT/scripts/ttsim_trace.py" summary "$trace"
        ;;
    bench)
        test=${2:?usage: ttsim_trace.sh bench <test>}
        build
        trace=$(run "$test" 0 "" "" "bench-$test")
        grep -iE "tflop|ms,|median|tok/s|passed|failed" "${trace%.txt}.out" || true
        ;;
    *) sed -n '5,32p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
