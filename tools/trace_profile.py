#!/usr/bin/env python3
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
"""Per-launch sync accounting from a ttsim trace summary stream.

ttsim's trace summaries (TTSIM_TRACE=3) are cumulative snapshots: each
flush prints total instruction counts and blocked/starved cycle totals
per pipe since trace start. Perf questions ("where do the cycles go in
one launch?") need deltas between snapshots. This tool parses the
summary blocks, diffs consecutive ones, and prints one row per interval:
per-tile unpacker starved cycles, math cycles blocked on each reason,
pack cycles blocked on semaphores, and each RISC-V hart's top stall PCs.

Usage:
    TTSIM_TRACE=3 TTSIM_TRACE_FILE=/tmp/trace.txt <sim run>
    python3 tools/trace_profile.py /tmp/trace.txt [--top-harts N]

Snapshots are taken at trace flushes, which need not align with launch
boundaries; read the deltas as steady-state per-launch cost once the
first (warm-up) interval is discounted.
"""

import re
import sys
from collections import defaultdict

PIPE_RE = re.compile(
    r"#   (unp|math|pack) (\d+) instr over (\d+) clocks \(first (\d+), last (\d+)\), (\d+) tiles"
)
BLOCKED_RE = re.compile(r"#\s+blocked (\d+), expanding (\d+), starved (\d+)")
ON_RE = re.compile(r"#\s+blocked on (\w+) (\d+)")
HART_RE = re.compile(r"#   (\w+): (\d+) stalled ticks")
PC_RE = re.compile(r"#\s+pc (0x[0-9a-f]+) (0x[0-9a-f]+) (\S+(?:\s+\S+)??)\s+(\d+)")


def snapshots(path):
    snaps = []
    cur = None
    with open(path, errors="replace") as f:
        for line in f:
            m = PIPE_RE.match(line)
            if m:
                if m.group(1) == "unp":
                    if cur:
                        snaps.append(cur)
                    cur = {"pipes": {}, "harts": {}}
                cur["pipes"][m.group(1)] = {
                    "instr": int(m.group(2)),
                    "span": int(m.group(3)),
                    "first": int(m.group(4)),
                    "last": int(m.group(5)),
                    "tiles": int(m.group(6)),
                }
                continue
            if cur is None:
                continue
            m = BLOCKED_RE.match(line)
            if m and "blocked" not in list(cur["pipes"].values())[-1]:
                last = list(cur["pipes"].values())[-1]
                last["blocked"] = int(m.group(1))
                last["starved"] = int(m.group(3))
                continue
            m = ON_RE.match(line)
            if m:
                last = list(cur["pipes"].values())[-1]
                last.setdefault("on", {})[m.group(1)] = int(m.group(2))
                continue
            m = HART_RE.match(line)
            if m:
                cur["hart"] = m.group(1)
                cur["harts"].setdefault(m.group(1), {})
                continue
            m = PC_RE.match(line)
            if m and "hart" in cur:
                cur["harts"][cur["hart"]][m.group(1)] = int(m.group(4))
    if cur:
        snaps.append(cur)
    return snaps


def delta_row(prev, cur, top_harts):
    tiles = cur["pipes"]["unp"]["tiles"] if "unp" in cur["pipes"] else 1
    row = {}
    for pipe in ("unp", "math", "pack"):
        if pipe not in cur["pipes"]:
            continue
        c, p = cur["pipes"][pipe], prev["pipes"].get(pipe, {})
        span = c["last"] - p.get("last", c["first"])
        row[pipe] = {
            "instr": c["instr"] - p.get("instr", 0),
            "span": span,
            "blocked_per_tile": (c.get("blocked", 0) - p.get("blocked", 0)) / tiles,
            "starved_per_tile": (c.get("starved", 0) - p.get("starved", 0)) / tiles,
            "on": {
                k: (v - p.get("on", {}).get(k, 0)) / tiles
                for k, v in c.get("on", {}).items()
            },
        }
    harts = {}
    for hart, pcs in cur["harts"].items():
        prev_pcs = prev["harts"].get(hart, {})
        deltas = sorted(
            ((v - prev_pcs.get(pc, 0), pc) for pc, v in pcs.items() if v > prev_pcs.get(pc, 0)),
            reverse=True,
        )[:top_harts]
        if deltas:
            harts[hart] = deltas
    return row, harts


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    top = 3
    if "--top-harts" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top-harts") + 1])
    snaps = snapshots(sys.argv[1])
    if len(snaps) < 2:
        print(f"only {len(snaps)} summary snapshot(s); need >= 2 for deltas")
        return 1
    zero = {"pipes": {}, "harts": {}}
    for i in range(1, len(snaps)):
        row, harts = delta_row(zero if i == 1 else snaps[i - 1], snaps[i], top)
        print(f"--- interval {i} (delta since snapshot {i - 1}) ---")
        for pipe in ("unp", "math", "pack"):
            if pipe not in row:
                continue
            r = row[pipe]
            on = " ".join(f"{k}={v:.0f}/tile" for k, v in sorted(r["on"].items(), key=lambda kv: -kv[1]))
            print(
                f"  {pipe:5s} instr {r['instr']:7d} span {r['span']:6d}cyc "
                f"blocked {r['blocked_per_tile']:8.0f}/tile starved {r['starved_per_tile']:8.0f}/tile {on}"
            )
        for hart, pcs in harts.items():
            print(f"  {hart}: " + ", ".join(f"{pc}={ticks}" for ticks, pc in pcs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
