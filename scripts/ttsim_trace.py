#!/usr/bin/env python3
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
"""Read a ttsim trace and answer one question per mode.

Modes, chosen with the first argument:

  summary <file>   per-opcode counts, the clock span, and every unpack's L1 read
  watch   <file>   the timeline of one datum: every write, every read, and the
                   producer the read came from (TTSIM_TRACE_WATCH)
  perf    <file>   where the clock went: per role and per opcode, the cycles a
                   role spent waiting for its next instruction, worst first

The trace is ttsim's text output (TTSIM_TRACE_FILE). Nothing here parses the
program; it reads the clocks and the names the trace already prints, so it works
for any test that runs on the simulator.
"""
import re
import sys
from collections import Counter, defaultdict

TENSIX = re.compile(r"^T t(\d+) (\w+)\s+#(\d+)\s+(\S+)\s+0x([0-9a-f]+) @(\d+)(.*)$")
RV32 = re.compile(r"^R t(\d+) (\S+) r(\d+) pc=0x([0-9a-f]+) inst=0x([0-9a-f]+) @(\d+)")
SRC_L1 = re.compile(r"src_l1=0x([0-9a-f]+)\+(\d+)")
WATCH_W = re.compile(r"^W t(\d+) @(\d+) (\w+)\[(.*?)\] = 0x([0-9a-f]+) \((.*?)\) by (\S+)(?: \S+)? (?:pc=)?0x([0-9a-f]+)(.*)$")
WATCH_R = re.compile(r"^R t(\d+) @(\d+) (\w+)\[(.*?)\] = 0x([0-9a-f]+) \((\S+)\) by (\S+)")
NOW = re.compile(r"^\s+\| now: (.*)$")


def summary(path):
    ops, threads, clocks, unpacks = Counter(), Counter(), [], []
    riscv = 0
    with open(path) as f:
        for line in f:
            m = TENSIX.match(line)
            if m:
                _, thread, _, mnemonic, _, clock, rest = m.groups()
                ops[mnemonic] += 1
                threads[thread.strip()] += 1
                clocks.append(int(clock))
                s = SRC_L1.search(rest)
                if s:
                    unpacks.append((int(clock), mnemonic, int(s.group(1), 16), int(s.group(2))))
                continue
            m = RV32.match(line)
            if m:
                riscv += 1
                clocks.append(int(m.group(6)))
    print(f"trace: {path}")
    print(f"  {sum(ops.values())} tensix instructions, {riscv} riscv instructions")
    if clocks:
        print(f"  clock span: {clocks[0]}..{clocks[-1]} ({clocks[-1] - clocks[0]} clocks)")
    print("  by thread: " + ", ".join(f"{t}={n}" for t, n in threads.most_common()))
    print("  by opcode:")
    for name, n in ops.most_common():
        print(f"    {name:<14} {n}")
    if unpacks:
        print("  unpack reads (clock, op, L1 address, bytes):")
        for clock, mnemonic, addr, nbytes in unpacks:
            note = ""
            if nbytes and nbytes % 1088 == 0:
                note = f"  ({nbytes // 1088} bf8 pages)"
            elif nbytes and nbytes % 4096 == 0:
                note = f"  ({nbytes // 4096} f32 tiles)"
            print(f"    @{clock:<8} {mnemonic:<8} 0x{addr:x}+{nbytes}{note}")


def watch(path):
    """The datum's timeline, one line per write and one per run of reads."""
    events = []
    now = None
    with open(path) as f:
        for line in f:
            m = NOW.match(line)
            if m:
                now = m.group(1)
                continue
            m = WATCH_W.match(line)
            if m:
                _, clock, name, where, raw, f32, by, word, rest = m.groups()
                s = SRC_L1.search(rest)
                events.append(
                    (
                        int(clock),
                        "W",
                        f"{name}[{where}] = 0x{raw} ({f32}) by {by}"
                        + (f"  reads L1 0x{int(s.group(1), 16):x}+{s.group(2)}" if s else ""),
                    )
                )
                continue
            m = WATCH_R.match(line)
            if m:
                _, clock, name, where, raw, f32, by = m.groups()
                events.append((int(clock), "R", f"= 0x{raw} ({f32})"))
    if not events:
        print(f"trace: {path}: no watch events (was TTSIM_TRACE_WATCH set?)")
        return
    print(f"trace: {path}")
    print(f"  {events[0][2].split('[')[0]} over {events[-1][0] - events[0][0]} clocks")
    # Collapse a run of reads of one value into a count; a write always prints.
    i = 0
    while i < len(events):
        clock, kind, text = events[i]
        if kind == "W":
            print(f"  @{clock:<8} W {text}")
            i += 1
            continue
        j = i
        while j < len(events) and events[j][1] == "R":
            j += 1
        run = events[i:j]
        first, last = run[0], run[-1]
        span = "" if first[0] == last[0] else f"..{last[0]}"
        note = ""
        if "0x00000000" in text:
            note = "   <-- zero"
        print(f"  @{first[0]:<8} R {len(run)}x {text}{span}{note}")
        i = j


AUDIT = re.compile(r"^A t(\d+) @(\d+) (.+)$")


def audit(path):
    """Anomalies only: the lines ttsim's own model says cannot be a correct run."""
    found = []
    with open(path) as f:
        for line in f:
            m = AUDIT.match(line)
            if m:
                found.append((int(m.group(2)), m.group(1), m.group(3)))
    print(f"audit: {path}")
    if not found:
        print("  clean: no unpack read an unwritten page, no pack read an unwritten Dst row")
        return
    groups = Counter(text for _, _, text in found)
    for text, n in groups.most_common():
        clocks = [c for c, _, t in found if t == text]
        print(f"  {n}x @{clocks[0]}..{clocks[-1]}  {text}")
    print(f"  {len(found)} anomaly line(s)")


def perf(path):
    """Where the clock went: per role, per opcode, and the wait each op caused."""
    role_ops = defaultdict(Counter)
    role_stall = defaultdict(Counter)
    role_clock = defaultdict(list)
    last = {}
    with open(path) as f:
        for line in f:
            m = TENSIX.match(line)
            if not m:
                continue
            _, thread, _, mnemonic, _, clock, _ = m.groups()
            thread = thread.strip()
            clock = int(clock)
            role_ops[thread][mnemonic] += 1
            role_clock[thread].append(clock)
            if thread in last:
                # The next instruction's issue time is the stall this role paid;
                # charging it to the instruction that had to wait names the cause.
                gap = clock - last[thread][0] - 1
                if gap > 0:
                    role_stall[thread][mnemonic] += gap
            last[thread] = (clock, mnemonic)
    print(f"trace: {path}")
    total = 0
    for thread in ("unp", "math", "pack"):
        if thread not in role_clock:
            continue
        clocks = role_clock[thread]
        span = clocks[-1] - clocks[0]
        idle = sum(role_stall[thread].values())
        print(f"  {thread:<5} {len(clocks):>8} instr  span {span:>10} clocks  idle {idle:>10} ({100.0 * idle / max(span, 1):.1f}%)")
        for name, cycles in role_stall[thread].most_common(8):
            if cycles:
                print(f"        wait {cycles:>10}  on {name}")
    for thread in role_ops:
        print(f"  {thread} by opcode:")
        for name, n in role_ops[thread].most_common(12):
            print(f"    {name:<14} {n}")


def main(argv):
    if len(argv) != 3:
        sys.exit("usage: ttsim_trace.py summary|audit|watch|perf <trace-file>")
    mode, path = argv[1], argv[2]
    if mode == "summary":
        summary(path)
    elif mode == "audit":
        audit(path)
    elif mode == "watch":
        watch(path)
    elif mode == "perf":
        perf(path)
    else:
        sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main(sys.argv)
