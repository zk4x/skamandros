#!/usr/bin/env bash
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
#
# Resolve a traced program counter to the machine op that issued it.
#
#   scripts/pc_op.sh <listing.txt> <pc>...
#
# `<listing.txt>` is a run's output with `SKAM_DEBUG=5`: it holds the placed-program
# table (`reader 0x4c900..0x4d5b4 (813 words)`) and the encoded listing per role
# (`   867: 0x... lw t1, 0(t0)  ; #238 SemPollBelow { sem: 5, bound: 2 }`).
# A traced `pc` is looked up as `(pc - role base) / 4`, which is the word index
# the listing prints, so one line names the role, the word and the MIR op — the
# answer to "which op is this hart spinning in".
#
# This is the tool the firmware-timeout report lacked: a spinning hart is one
# `TTSIM_TRACE=2` line away from the op that blocks it, with no trace diff.
set -u

listing=${1:?usage: pc_op.sh <run-output-with-SKAM_DEBUG=5> <pc>...}
shift

[ -f "$listing" ] || { echo "pc_op: no such listing: $listing" >&2; exit 2; }
[ "$#" -gt 0 ] || { echo "pc_op: no pc given" >&2; exit 2; }

# The placed programs: `role 0xBASE..0xEND (N words)`.
declare -A base words
while read -r role page rest; do
    [ -n "$rest" ] || continue
    start=${page%%..*}
    count=${rest#*(}
    count=${count%% *}
    base[$role]=$((start))
    words[$role]=$count
done < <(grep -E '^(reader|writer|setup|unpack|math|pack|nc) 0x[0-9a-f]+\.\.0x[0-9a-f]+ \([0-9]+ words\)' "$listing")

if [ ${#base[@]} -eq 0 ]; then
    echo "pc_op: no placed-program table in $listing (run with SKAM_DEBUG=5)" >&2
    exit 2
fi

# The encoded listing, per role, by word index. Only the first block is read:
# the second `--- encoded programs ---` is the re-lowering of a module that did
# not fit, and the placed table printed after it is the one that ran.
awk '
    /^--- encoded programs ---/ { block++; }
    block != 1 { next; }
    /^[a-z]+ \([0-9]+ words/ { role = $1; next; }
    /^ {0,4}[0-9]+: 0x[0-9a-f]+ / { i = $1; sub(/:$/, "", i); print role, i, substr($0, index($0, $2)); }
' "$listing" > /tmp/opencode/.pc_op_words.$$
trap 'rm -f /tmp/opencode/.pc_op_words.$$' EXIT

for pc in "$@"; do
    addr=$((pc))
    found=0
    for role in "${!base[@]}"; do
        start=${base[$role]}
        count=${words[$role]}
        if [ "$addr" -ge "$start" ] && [ "$addr" -lt $((start + count * 4)) ]; then
            index=$(((addr - start) / 4))
            echo "pc ${pc} = $role word $index of $count"
            awk -v r="$role" -v i="$index" '$1 == r && $2 == i { found = 1; print "  " substr($0, length($1) + length($2) + 3) } END { if (!found) print "  (the listing has no line for this word)" }' /tmp/opencode/.pc_op_words.$$
            found=1
            break
        fi
    done
    [ "$found" -eq 1 ] || echo "pc ${pc} is inside no placed program (firmware or data)"
done
