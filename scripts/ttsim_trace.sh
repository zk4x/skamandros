#!/usr/bin/env bash
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
#
# One command per question, on the traced simulator build. Everything this
# prints is produced by the simulator or the test itself; nothing parses a trace
# afterwards.
#
#   scripts/ttsim_trace.sh debug <test>
#       The anomalies the simulator's own model refuses to call a correct run,
#       each with the config register, the page, the writer and the write before
#       it, and the clock ledger of each role. Nothing else: no datum to guess.
#
#   scripts/ttsim_trace.sh watch <test> <datum> [tile]
#       One datum's timeline: every write with its clock and, for an unpack, the
#       L1 page it read; every run of reads; and, after each line, what every
#       pipe is executing. datum: dst:<row>:<col> | src_a:<bank>:<row>:<col> |
#       src_b:<bank>:<row>:<col> | l1:<byte-address> | cfg:<reg>
#
#   scripts/ttsim_trace.sh perf <test>
#       The clock ledger only: per role, its instruction count, span, the ticks
#       it was blocked/expanding/starved, the per-tile spread, and the
#       instructions the blocks were paid for (with their push/replay/mop
#       origin), plus how many MOP expansions ran.
#
#   scripts/ttsim_trace.sh region <test> <pipe>:<inst>
#       One loop body's period: the clocks between successive retires of one
#       instruction word on one pipe (unp|math|pack, hex word), with the ledger.
#
#   scripts/ttsim_trace.sh trace <test> [bits]
#       Raw instruction lines (bits, default 1) plus the ledger.
#
#   scripts/ttsim_trace.sh join <test>
#       The traced Tensix instructions annotated with the skamandros machine
#       op that emitted each word (`; tags: #N Op`), joined from the encoded
#       listing (`SKAM_DEBUG=5`) by concrete instruction word. The join is
#       word-level: a word emitted by several ops lists every candidate on
#       that trace line, prefixed with its role-local source tag.
#
#   scripts/ttsim_trace.sh bench <test>
#       The test's own hot-run lines (ms, TFLOP/s, tok/s), no tracing.
#
#   scripts/ttsim_trace.sh diff <test> <ENV=VAL> <ENV=VAL>
#       Two launches of the same test with one control each, diffed on the
#       instruction stream: the first divergence is the answer to "does this
#       change the program".
#
#   scripts/ttsim_trace.sh verify <test>
#       The compiler's own checks and the simulator's audit on one run: the test
#       with the compile-time verifier, which runs automatically in debug builds (a cb that pushes a different number of pages per trip
#       than it is waited on is refused by name) and TTSIM_AUDIT=1 (the simulator's
#       Dst and semaphore anomalies), printing every refusal and anomaly line and
#       then the test's own result. Exits non-zero when the test fails.
#
#   scripts/ttsim_trace.sh build
#       Rebuild the traced ttsim from source.
#
# The skamandros debug listing is one numeric level: SKAM_DEBUG=1 (events) through
# SKAM_DEBUG=5 (everything: virtual kernel, machine listing, order, cbs, sems,
# contexts, Dst traces, per-role MIR and encoded programs). The encoded listing at
# level 5 prints every word with the machine-kernel op that emitted it
# (`; #N Li { .. }`), so the instruction word a trace line shows is looked up in
# the listing by that word, and the op is on the line.
#
# `debug` prints the first occurrence of each distinct audit anomaly in full,
# then a count and clock range for every anomaly at the end of the trace; a
# repeated anomaly is never printed thousands of times.
#
#   TTSIM_SRC          the ttsim checkout (default ~/Dev/cpp/ttsim)
#   TTSIM_TEST         the test file a mode runs (default e2e)
#   TTSIM_TRACE_PC     only RISC-V lines in a hex pc window (lo:hi)
#   TTSIM_TRACE_L1     extra L1 ranges to dump at each traced word (addr:len,..)
#   TTSIM_TRACE_AT     instruction words that dump the full tensix state
#   TTSIM_TRACE_MAX    line cap (the run continues)
#   TTSIM_TRACE_TIMEOUT seconds before the run is killed (default 600)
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
    cp "$ROOT/sims/blackhole/soc_descriptor.yaml" "$OUT/"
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
    [ -n "${TTSIM_PERF:-}" ] && envs+=("TTSIM_PERF=$TTSIM_PERF")
    [ -n "${TTSIM_REGION:-}" ] && envs+=("TTSIM_REGION=$TTSIM_REGION")
    [ -n "${TTSIM_AUDIT:-}" ] && envs+=("TTSIM_AUDIT=$TTSIM_AUDIT")
    [ -n "${TTSIM_TRACE_PC:-}" ] && envs+=("TTSIM_TRACE_PC=$TTSIM_TRACE_PC")
    [ -n "$watch" ] && envs+=("TTSIM_TRACE_WATCH=$watch")
    [ -n "$tile" ] && envs+=("TTSIM_TRACE_TILE=$tile")
    ( cd "$ROOT" && env "${envs[@]}" ${EXTRA_ENV:-} timeout "${TTSIM_TRACE_TIMEOUT:-600}" \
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
    diff)
        test=${2:?usage: ttsim_trace.sh diff <test> <ENV=VAL> <ENV=VAL>}
        [ $# -eq 4 ] || { echo "usage: ttsim_trace.sh diff <test> <ENV=VAL> <ENV=VAL>" >&2; exit 2; }
        build
        EXTRA_ENV=$3
        a=$(run "$test" 1 "" "" "diff-a")
        EXTRA_ENV=$4
        b=$(run "$test" 1 "" "" "diff-b")
        diff -u "$a" "$b" | head -80 || true
        ;;
    debug)
        test=${2:?usage: ttsim_trace.sh debug <test>}
        export TTSIM_AUDIT=1
        build
        trace=$(run "$test" 0 "" "" "debug-$test")
        cat "$trace"
        ;;
    watch)
        test=${2:?usage: ttsim_trace.sh watch <test> <datum> [tile]}
        datum=${3:?datum: dst:r:c | src_a:b:r:c | src_b:b:r:c | l1:addr | cfg:reg}
        tile=${4:-0}
        build
        trace=$(run "$test" 0 "$datum" "$tile" "watch-$test")
        cat "$trace"
        ;;
    perf)
        test=${2:?usage: ttsim_trace.sh perf <test>}
        export TTSIM_PERF=1
        build
        trace=$(run "$test" 0 "" "" "perf-$test")
        grep '^# ' "$trace" || true
        ;;
    region)
        test=${2:?usage: ttsim_trace.sh region <test> <pipe>:<inst>}
        export TTSIM_REGION=${3:?usage: ttsim_trace.sh region <test> <pipe>:<inst>}
        export TTSIM_PERF=1
        build
        trace=$(run "$test" 0 "" "" "region-$test")
        grep '^# ' "$trace" || true
        ;;
    trace)
        test=${2:?usage: ttsim_trace.sh trace <test> [bits]}
        build
        trace=$(run "$test" "${3:-1}" "" "" "trace-$test")
        cat "$trace"
        ;;
    join)
        test=${2:?usage: ttsim_trace.sh join <test>}
        export EXTRA_ENV="SKAM_DEBUG=5"
        build
        trace=$(run "$test" 1 "" "" "join-$test")
        out=${trace%.txt}.out
        python3 "$ROOT/scripts/join_trace.py" "$out" "$trace"
        ;;
    bench)
        test=${2:?usage: ttsim_trace.sh bench <test>}
        build
        trace=$(run "$test" 0 "" "" "bench-$test")
        grep -iE "tflop|ms,|median|tok/s|passed|failed" "${trace%.txt}.out" || true
        ;;
    verify)
        test=${2:?usage: ttsim_trace.sh verify <test>}
        export TTSIM_AUDIT=1
        EXTRA_ENV=
        trace=$(run "$test" 0 "" "" "verify-$test")
        out=${trace%.txt}.out
        grep '^A t0 ' "$trace" || true
        grep 'libskamandros:' "$out" || true
        tac "$out" | grep -m1 '^test result:' || true
        if grep -q 'test result: FAILED' "$out"; then exit 1; fi
        ;;
    *) sed -n '5,52p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
