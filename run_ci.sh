#!/usr/bin/env bash
# Download the Tenstorrent ttsim simulators and run the full test suite on the
# Blackhole simulator and on the Quasar simulator, plus the C examples in
# examples/ (built against the release library) on each sim. When a card is
# present (/dev/tenstorrent), the same suite and examples also run on it.
#
#   ./run_ci.sh                 # download (if missing), then both suites
#   ONLY=blackhole ./run_ci.sh  # one sim only (blackhole|quasar)
#   FILTER=<test-name> ./run_ci.sh   # smoke subset instead of the full suite
#   TTSIM_TAG=v1.18.0 FORCE=1 ./run_ci.sh   # pin / re-download the sims
#
# The sims land in sims/ beside this script (gitignored). Each suite runs in
# its own cargo invocation with TT_HARDWARE unset, so a suite can never touch
# the card. Exit status is nonzero when either suite fails.
set -uo pipefail

cd "$(dirname "$0")"
SIM_DIR="${SIM_DIR:-$PWD/sims}"
TAG="${TTSIM_TAG:-v1.18.0}"
BASE="https://github.com/tenstorrent/ttsim/releases/download/${TAG}"
ONLY="${ONLY:-}"
FILTER="${FILTER:-}"

# Format and lint gates first: the tree must be `cargo fmt` clean (under
# rustfmt.toml) and clippy-clean with warnings denied, before anything runs.
if ! cargo fmt --check; then
    echo "run_ci: cargo fmt --check FAILED (run cargo fmt)" >&2
    exit 1
fi
echo "fmt: clean"
if ! cargo clippy --all-targets -- -D warnings; then
    echo "run_ci: cargo clippy FAILED (warnings denied)" >&2
    exit 1
fi
echo "clippy: clean"

fetch() { # <dest> <url>
    local dest="$1" url="$2"
    if [[ -s "$dest" && "${FORCE:-0}" != "1" ]]; then
        echo "sim present: $dest"
        return 0
    fi
    mkdir -p "$(dirname "$dest")"
    echo "downloading $url"
    curl -fL --retry 3 -o "$dest.tmp" "$url" || { echo "download failed: $url" >&2; return 1; }
    mv "$dest.tmp" "$dest"
}

# The release libraries are self-contained (measured 2026-12-15: both suites'
# smoke tests pass with only the .so in the sim dir, no soc_descriptor.yaml
# beside it), so the sim dir holds exactly the two downloaded libraries.
fetch "$SIM_DIR/blackhole/libttsim_bh.so"  "$BASE/libttsim_bh.so"  || exit 1
fetch "$SIM_DIR/quasar/libttsim_qsr.so"    "$BASE/libttsim_qsr.so" || exit 1

# The C examples in examples/ are consumers, not cargo tests: build the
# release library once, compile each against its generated header, and run
# every binary on each sim below (they dlopen the library and exit nonzero
# on any mismatch).
if ! cargo build --release --lib; then
    echo "run_ci: cargo build --release --lib FAILED" >&2
    exit 1
fi
HEADER_DIR=$(dirname "$(find target/release -name skamandros.h -print -quit)")
mkdir -p target/examples-ci
for src in examples/*.c; do
    name=$(basename "$src" .c)
    if ! gcc -O1 -I"$HEADER_DIR" "$src" -o "target/examples-ci/$name" -ldl; then
        echo "run_ci: compiling example $name FAILED" >&2
        exit 1
    fi
done
echo "examples: built $(ls target/examples-ci | tr '\n' ' ')"

run_examples() { # <name> <sim-lib>
    local name="$1" lib="$2"
    echo "=== ${name} examples: TT_METAL_SIMULATOR=$lib ==="
    local status=0
    for bin in target/examples-ci/*; do
        env -u TT_HARDWARE TT_METAL_SIMULATOR="$lib" LD_LIBRARY_PATH="$PWD/target/release" timeout 300 "$bin"
        rc=$?
        if [[ $rc -ne 0 ]]; then
            echo "examples: $(basename "$bin") FAILED (exit $rc)"
            status=1
        fi
    done
    if [[ $status -eq 0 ]]; then
        echo "=== ${name} examples: PASS ==="
    else
        echo "=== ${name} examples: FAIL ==="
    fi
    return $status
}

run_suite() { # <name> <sim-lib>
    local name="$1" lib="$2"
    echo "=== ${name} sim: TT_METAL_SIMULATOR=$lib ==="
    local status=0
    if [[ -n "$FILTER" ]]; then
        env -u TT_HARDWARE TT_METAL_SIMULATOR="$lib" cargo test "$FILTER" -- --test-threads=1 || status=$?
    else
        env -u TT_HARDWARE TT_METAL_SIMULATOR="$lib" cargo test -- --test-threads=1 || status=$?
    fi
    if [[ $status -eq 0 ]]; then
        echo "=== ${name}: PASS ==="
    else
        echo "=== ${name}: FAIL (cargo exit ${status}) ==="
    fi
    return $status
}

failures=0
if [[ -z "$ONLY" || "$ONLY" == "blackhole" ]]; then
    run_suite blackhole "$SIM_DIR/blackhole/libttsim_bh.so" || failures=$((failures + 1))
    run_examples blackhole "$SIM_DIR/blackhole/libttsim_bh.so" || failures=$((failures + 1))
fi
if [[ -z "$ONLY" || "$ONLY" == "quasar" ]]; then
    run_suite quasar "$SIM_DIR/quasar/libttsim_qsr.so" || failures=$((failures + 1))
    run_examples quasar "$SIM_DIR/quasar/libttsim_qsr.so" || failures=$((failures + 1))
fi

# The card, when one is present (`/dev/tenstorrent`, the tt-kmd device dir):
# the same suite and examples against silicon, last so a card failure never
# masks the sim results. A stale wedge marker fails it fast by design.
if [[ -z "$ONLY" || "$ONLY" == "blackhole" ]] && [[ -d /dev/tenstorrent ]]; then
    echo "=== card: TT_HARDWARE=1 ==="
    card_status=0
    if [[ -n "$FILTER" ]]; then
        TT_HARDWARE=1 cargo test "$FILTER" -- --test-threads=1 || card_status=$?
    else
        TT_HARDWARE=1 cargo test -- --test-threads=1 || card_status=$?
    fi
    if [[ $card_status -eq 0 ]]; then
        echo "=== card: PASS ==="
    else
        echo "=== card: FAIL (cargo exit ${card_status}) ==="
        failures=$((failures + 1))
    fi
    echo "=== card examples: TT_HARDWARE=1 ==="
    examples_status=0
    for bin in target/examples-ci/*; do
        env TT_HARDWARE=1 LD_LIBRARY_PATH="$PWD/target/release" timeout 300 "$bin"
        rc=$?
        if [[ $rc -ne 0 ]]; then
            echo "examples: $(basename "$bin") FAILED (exit $rc)"
            examples_status=1
        fi
    done
    if [[ $examples_status -eq 0 ]]; then
        echo "=== card examples: PASS ==="
    else
        echo "=== card examples: FAIL ==="
        failures=$((failures + 1))
    fi
fi

# Source-size gate: src must stay below 30,000 code lines (`loc`, the Code
# column). It runs last so every functional check is still reported while the
# tree is over budget.
if command -v loc >/dev/null 2>&1; then
    code_lines=$(loc src 2>/dev/null | awk '$1 == "Rust" {print $NF; exit}')
    echo "loc: src Rust code lines = ${code_lines:-unknown} (gate < 30000)"
    if [[ -n "${code_lines:-}" && $code_lines -ge 30000 ]]; then
        echo "run_ci: loc gate FAILED: $code_lines >= 30000 code lines in src" >&2
        failures=$((failures + 1))
    fi
else
    echo "run_ci: loc not found; skipping source-size gate" >&2
fi

if [[ $failures -ne 0 ]]; then
    echo "run_ci: ${failures} suite(s) failed"
    exit 1
fi
echo "run_ci: all suites passed"
