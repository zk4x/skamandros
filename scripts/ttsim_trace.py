#!/usr/bin/env python3
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
"""Summarize a ttsim trace produced by TTSIM_TRACE.

The trace is text, one record per line. This prints the parts a debugging or a
performance question asks first: how many instructions of each kind ran, where
the clock went, and the exact L1 bytes every unpack read (a short read is the
signature of an address-count or fifo bug).
"""
import re
import sys
from collections import Counter

TENSIX = re.compile(r"^T t(\d+) (\w+)\s+#(\d+)\s+(\S+)\s+0x([0-9a-f]+)(?: @(\d+))?(.*)$")
RV32 = re.compile(r"^R t(\d+) (\S+) r(\d+) pc=0x([0-9a-f]+) inst=0x([0-9a-f]+)(?: @(\d+))?")
SRC_L1 = re.compile(r"src_l1=0x([0-9a-f]+)\+(\d+)")


def main(path):
    ops = Counter()
    threads = Counter()
    rows = []
    clocks = []
    unpacks = []
    riscv = 0
    with open(path) as f:
        for line in f:
            m = TENSIX.match(line)
            if m:
                tile, thread, seq, mnemonic, word, clock, rest = m.groups()
                ops[mnemonic] += 1
                threads[thread] += 1
                if clock:
                    clocks.append(int(clock))
                s = SRC_L1.search(rest)
                if s:
                    unpacks.append((int(seq), mnemonic, int(s.group(1), 16), int(s.group(2))))
                continue
            m = RV32.match(line)
            if m:
                riscv += 1
                if m.group(6):
                    clocks.append(int(m.group(6)))
    total = sum(ops.values())
    print(f"trace: {path}")
    print(f"  {total} tensix instructions, {riscv} riscv instructions")
    if clocks:
        print(f"  clock span: {clocks[0]}..{clocks[-1]} ({clocks[-1] - clocks[0]} clocks)")
    print("  by thread: " + ", ".join(f"{t}={n}" for t, n in threads.most_common()))
    print("  by opcode:")
    for name, n in ops.most_common():
        print(f"    {name:<14} {n}")
    if unpacks:
        print("  unpack reads (op, L1 address, bytes):")
        for seq, mnemonic, addr, nbytes in unpacks:
            note = ""
            if nbytes and nbytes % 4096 == 0:
                note = f"  ({nbytes // 4096} tf32/f32 tiles)"
            print(f"    #{seq:<5} {mnemonic:<10} 0x{addr:x}+{nbytes}{note}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: ttsim_trace.py <trace-file>")
    main(sys.argv[1])
