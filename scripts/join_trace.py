#!/usr/bin/env python3
# Copyright (C) 2026 zk4x
# SPDX-License-Identifier: Apache-2.0
"""Annotate a ttsim Tensix trace with the skamandros machine op per word.

Usage: join_trace.py <test-output-with-SKAM_DEBUG=5> <ttsim-trace>

The encoded listing at SKAM_DEBUG=5 prints every Tensix word with its source
op (`; 0xWORD ; #N Op`).  A trace line names the pipe and concrete word, so the
join is by (role, word).  A word that several ops emit lists all candidate
source tags on the trace line; repeated executions of the same word map to the
same tag list.
"""

import re
import sys
from collections import defaultdict


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    out_path, trace_path = sys.argv[1], sys.argv[2]
    text = open(out_path, errors="replace").read()
    labels = defaultdict(set)
    role = None
    in_prog = False
    for line in text.splitlines():
        if line.startswith("--- encoded programs ---"):
            in_prog, role = True, None
            continue
        if in_prog and line.startswith("--- "):
            in_prog, role = False, None
        if not in_prog:
            continue
        m = re.match(r"^(\w+) \(\d+ words", line)
        if m:
            role = m.group(1)
            continue
        if role is None:
            continue
        m = re.search(r";\s*0x([0-9a-fA-F]{8})\s+;\s+(#\d+\s+.*?)\s*$", line)
        if m:
            labels[(role, m.group(1).lower())].add(m.group(2).strip())
    pipe_role = {"unp": "unpack", "math": "math", "pack": "pack", "reader": "reader", "writer": "writer"}
    pat = re.compile(r"^(T t\d+ (\w+)\s+#\d+\s+\S+\s+0x([0-9a-fA-F]{8}))(.*)$")
    for line in open(trace_path, errors="replace"):
        m = pat.match(line.rstrip("\n"))
        if m:
            head, pipe, word, rest = m.groups()
            key = (pipe_role.get(pipe), word.lower())
            if key in labels:
                tags = sorted(labels[key])
                print(f"{head}{rest}  ; tags: {' | '.join(tags)}")
                continue
        print(line, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
