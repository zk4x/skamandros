#!/usr/bin/env bash
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
#
# Run one skamandros test on the ttsim simulator with tracing, then summarize.
#
# The simulator is built from source so the trace hooks are present:
#   scripts/ttsim_trace.sh trace <test-name> [ttsim-trace-bits]
#   scripts/ttsim_trace.sh bench <test-name>          # no trace, timing lines
#   scripts/ttsim_trace.sh build                      # just rebuild ttsim
#
# Environment:
#   TTSIM_SRC        the ttsim checkout (default ~/Dev/cpp/ttsim)
#   TTSIM_TRACE_OP   restrict the instruction lines to these opcode bytes
#   TTSIM_TRACE_L1   extra L1 ranges to dump at each traced word (addr:len,...)
#   TTSIM_TRACE_AT   instruction words that dump the full tensix state
#   TTSIM_TRACE_MAX  line cap (the run continues)
#
# The trace bits are ttsim's: 1 tensix lines, 2 riscv lines, 4 full state dump
# before each traced word, 8 dump a src bank when it becomes valid, 16 dump the
# L1 an unpack read. Default is 1|16.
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

sim_run() {
    local test=$1 bits=$2 tag=$3
    mkdir -p "$ROOT/target/debug/deps" "$DIR"
    ( cd "$ROOT" && cargo build -q )
    local trace="$DIR/ttsim-$tag.txt"
    ( cd "$ROOT" && mkdir -p "$ROOT/target/debug/deps" && \
      AGENT=1 TT_METAL_SIMULATOR="$LIB" TTSIM_TRACE="$bits" TTSIM_TRACE_FILE="$trace" \
      TTSIM_TRACE_MAX="${TTSIM_TRACE_MAX:-500000}" \
      timeout "${TTSIM_TRACE_TIMEOUT:-600}" \
      cargo test --test e2e "$test" -- --exact --nocapture --test-threads=1 ) \
      > "$DIR/ttsim-$tag.out" 2>&1 || {
        echo "run failed, output in $DIR/ttsim-$tag.out" >&2
        sed -n '1,40p' "$DIR/ttsim-$tag.out" >&2
        return 1
      }
    echo "trace: $trace"
    python3 "$ROOT/scripts/ttsim_trace.py" "$trace"
}

case "${1:-}" in
    build) build ;;
    trace)
        test=${2:?usage: ttsim_trace.sh trace <test-name> [bits]}
        build
        sim_run "$test" "${3:-17}" "trace-$test"
        ;;
    bench)
        test=${2:?usage: ttsim_trace.sh bench <test-name>}
        build
        sim_run "$test" "0" "bench-$test"
        grep -iE "tflop|ms|median|tok/s|passed|failed" "$DIR/ttsim-bench-$test.out" || true
        ;;
    *) sed -n '5,25p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
