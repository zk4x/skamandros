#!/usr/bin/env bash
# Download the Tenstorrent ttsim simulators and run the full test suite on the
# Blackhole simulator and on the Quasar simulator.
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

# The simulator reads soc_descriptor.yaml from beside the library; the release
# ships only the .so, so the vendored descriptors ride along (the BH grid and
# the Quasar 8x4 grid this repo measured, vendor/quasar/soc_descriptor.yaml).
fetch "$SIM_DIR/blackhole/libttsim_bh.so"  "$BASE/libttsim_bh.so"  || exit 1
fetch "$SIM_DIR/quasar/libttsim_qsr.so"    "$BASE/libttsim_qsr.so" || exit 1
cp -n vendor/soc_descriptor.yaml       "$SIM_DIR/blackhole/soc_descriptor.yaml" 2>/dev/null || true
cp -n vendor/quasar/soc_descriptor.yaml "$SIM_DIR/quasar/soc_descriptor.yaml"  2>/dev/null || true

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
fi
if [[ -z "$ONLY" || "$ONLY" == "quasar" ]]; then
    run_suite quasar "$SIM_DIR/quasar/libttsim_qsr.so" || failures=$((failures + 1))
fi

if [[ $failures -ne 0 ]]; then
    echo "run_ci: ${failures} suite(s) failed"
    exit 1
fi
echo "run_ci: all suites passed"
