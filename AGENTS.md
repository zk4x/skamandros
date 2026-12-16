# Agent guidelines for skamandros

## Read NOTES.md first; a recorded rejection is final

Before any experiment, optimization or hypothesis, grep NOTES.md for the
mechanism and its key words (`depth`, the op, the kernel, the shape) and quote
the entry number beside the claim. A recorded rejection stays rejected unless
the owner overrides it; re-running one is a failed session, not a measurement.
Record every result (command, clock, commit) in NOTES.md in the turn it lands;
an unrecorded result does not exist. Card runs are free and are the timing
source: spend as many as a hypothesis needs, never one on a recorded rejection.

## Compression is a multi-criteria optimization

Programming is a multi-criteria optimization: minimize LOC while keeping
complete correctness and maximum performance. A smaller diff that loses a
value, a refusal, an edge case, or hot-path time is not compression; it is a
regression. Judge every refactor on all three criteria together — correctness
(integration/e2e), performance (the bars unchanged), and LOC — never on LOC
alone. Small passes are the means to debuggable code, not permission to weaken
either of the other two criteria.

## Comments and records describe the code, not the authoring process

Do not write provenance, authority, or workflow narration into comments,
docstrings, user-facing messages, or documentation. This includes:

- attributions to an owner, reviewer, coordinator, sibling, agent, session or
  lane;
- orders, rulings, approvals or decisions attributed to anyone;
- dates, status labels (green/red/owed/blocked/stopped), "un-ignore on green",
  "card wall", "host-green", or any other run-state narration;
- cross-references to a private notebook (`§N`), a commit hash, or another
  repository's file used as the reason for a change.

Write the mechanism, invariant, or measured number with the condition it holds
under; a sentence that says nothing about the code is deleted. A tt-metal
file/function citation is allowed: it names a checkable external specification.

## Always refer to tt-metal

Every `MirOp`, every lowering, and every emitted instruction sequence is written
by reading what tt-metal does first:

- the LLK: `~/Dev/cpp/tt-metal/tt_metal/tt-llk/tt_llk_blackhole/`
  (`llk_lib/`, `common/inc/`),
- the compute API: `~/Dev/cpp/tt-metal/tt_metal/hw/inc/api/compute/`,
- the kernels and tests that use them, and the matching
  `tt_metal/tt-llk/tests/python_tests/`.

The tt-metal function and file being transcribed are named in the code comment,
so the next change can check it. Do not infer a sequence from the ISA tables
alone when tt-metal has one. If ttsim refuses a sequence that tt-metal uses,
report the refusal with the tt-metal source it came from; do not replace it with
a guessed variant.

- **The protocol is tt-metal's, not ours.** A handshake, a barrier, a fence or a
  completion is transcribed from the tt-metal pipe/kernel that ships it --
  `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/pipes/mcast_pipe.inl` for a multicast,
  `api/dataflow/dataflow_api.h` and `.../blackhole/noc_nonblocking_api.h` for a
  NoC operation -- with the function and file in the comment. Where the two
  differ, tt-metal's form wins and ours is deleted. A mechanism of our own that
  is "equivalent" is the bug: it silently drops a step tt-metal took for a
  silicon reason (e.g. the receiver's `noc.async_atomic_barrier()` at kernel
  exit). Copy the sequence; do not re-derive it.
- **To reach a performance number, do what tt-metal does, exactly.** The bf8
  matmul to 100+ TFLOP/s comes from matching tt-metal's block shape, circular-
  buffer depths, exact ops, exact instruction sequence and launch protocol —
  same depths, same everything — transcribed function by function and file by
  file (`llk_math_matmul.h`, `bmm_large_block_zm.cpp`,
  `reader_bmm_tile_layout.cpp`, the reuse-mcast kernels). Diff our program
  against tt-metal's sequence and delete each difference; do not invent a
  depth, op or variant of our own.

## The compiler's only state is the Kernel

There is one program value: `kernel::Kernel` (`src/kernel.rs`) — the ops in a
slab with one program order, and the things ops name in slabs of their own
(`params`, `cbs`, `dsts`, `lregs`, `srcs`, `shapes`, `names`). There is no
second representation: no virtual kernel, no machine kernel, no `MirOp` beside
`Op`. An op names a `DstId`/`LRegId`/`CbId`; the pass that settles a physical row,
lane or L1 base writes the slab entry, never the ops.

**No other compilation state exists.** A pass may have any number of private
helpers and structs, but they are local to the call: built from the `Kernel`,
dropped when the pass returns. Nothing between passes — no cache, no side table,
no static, no "current program". Device/module state (`device.rs`, `runtime.rs`,
`module.rs`, `kmd.rs`) is the host's, not the compiler's.

**Every pass is a method on `Kernel` that mutates it**, one file per pass under
`src/passes/`:

```rust
// src/passes/<pass>.rs
impl Kernel {
    /// What this pass does, in one line.
    pub fn <pass>(&mut self) -> Result<(), ttStatus> { ... }
}
```

A pass that needs a new op list builds it locally and ends with `*self = out`.
A read-only projection (the encoders, the printers) takes `&self`.

**The order is the one that is correct** (owner, 2026-12-14):

1. **lowering** (`passes/lower.rs`) — every text op is rewritten into the
   machine ops that implement it, in place.
**Lowering is naive and correct; optimization belongs in a pass** (owner, 2026-12-16):
`lower.rs` emits the simple correct sequence; hoisting, strength reduction and
fusion are later passes. A lowering branch is only for semantics, never speed.
2. **allocation** (`passes/alloc.rs`) — every id is settled onto a physical
   slot.
3. **fusion** (`passes/alloc.rs`, `passes/optimize.rs`) — the row bodies and the
   role streams are merged into what the launch runs.
4. **synchronization**, all on the machine ops: the page crossings
   (`passes/sync_cbs.rs`), the `Dst` section handshake between math and pack
   (`passes/lock_dst.rs`), and the counting semaphores for unpacker, math and
   pack (`passes/optimize.rs::reg_sync`).
5. **every other optimization**, then the deadlock model and the encoders.

Placement depends on what a pass needs; an op-order change belongs before the
deadlock model, which walks the ops the launch actually runs.

## The ISA op is the op, 1:1

A machine variant of `Op` is one ISA instruction, and its fields are that
instruction's fields, one for one. When tt-metal's sequence needs a field the MIR does not carry yet,
the MIR type grows that field (taken from the ISA definition in `tt-isa`) so the
emitted word is exactly the instruction tt-metal emits. Do not grow a new
abstract operation, a convenience wrapper, or a subset op in its place.

Matching tt-metal is the default. A deviation is allowed only when the silicon
has shown that tt-metal's own sequence does not work on this card, and the
measurement is recorded beside the deviation.

## No implicit casts

There are no implicit conversions, anywhere. Every operand pair, `sel`,
comparison, `store` and `copy` has to name the same dtype; a mixed pair is
refused (`TT_ERROR_NO_IMPLICIT_CAST` and its related variants), never promoted. A
conversion is written out as `cast` (C rounding) or `bitcast` (the same bits).
The same rule holds inside a lowering: a sequence does not silently reinterpret
one dtype as another to make a shape fit. The one accumulation rule is the
hardware's: `matmul` and `sum`/`max` may fold an `f16`/`bf16` operand into a
wider `f32` accumulator (the accumulator's declared dtype is the fold's dtype).
That is accumulation, not an implicit cast, and it is checked explicitly.

## No cross-launch L1 persistence

L1 is a scratchpad with no coherence and no refill; nothing survives a launch
unless the program reads it again. Never reintroduce a cross-launch resident
page, a tag slot, an install-fingerprint skip, or any elision of the DRAM request
the text states. The tag machinery was deleted, not repaired; `tests/persistent.rs`
is gone and must not come back. CUDA has no persistent shared memory either:
cross-launch reuse there is a hardware cache or a persistent kernel, never a
programmer-managed "skip the load".

## L1 reuse is fusion

If a body wants to read a page once and use it for several consumers, that is
one kernel doing several things. The language grows until such bodies are
expressible at the model's shapes — huge, general bodies instead of small kernels
passing state through L1 that the compiler cannot guarantee is present. The
current refusals are the backlog and are fixed, not routed around: fused linear
single launch (`TT_ERROR_L1_ARENA`), the split's `TT_TODO_CB_READ_OUTSIDE_LOOP`,
the multi-page `expand` transport, and dense staged prefill group 4
(`TT_ERROR_L1_ARENA`). A refusal whose only correct fix would change a MirOp set,
an encoding value, or a pass order/signature is stopped and reported, never
guessed.

## Perf work is attribution first

Measure a bar as a hot kernel time: compile once, warm once, >=20 forwards on
the same compiled kernel and inputs, downloads outside the timer; report
min/median and spread. Never time a compile, first use or download; the
`wall - download` form is forbidden (negative on the asynchronous path).
Attribute each slow family between fixed per-launch cost (null kernel against
the ~18 us dispatch floor), DRAM at the card's recorded draw, Matrix Unit work
from the machine IR's MVMUL count and fidelity phase, and host plumbing — with
the dominant term and its arithmetic stated. Every fix records before/after
hot times and its mechanism, never a moved bar. An optional-target refusal
(Quasar) is not a Blackhole failure: record the boundary, call it no failure.

## Silicon timing: the timestamper, `SKAM_TRACE` and `SKAM_LAUNCH_TIMING`

The simulator ledger is functional timing; the card's clock is the debug
timestamper (`DebugTimestamper.md`): a 64-bit tile clock at
`RISCV_DEBUG_REG_WALL_CLOCK_L`, and a store of `token << 3` to `0xFFB121FC`
appends a record whose token is `event|source<<8|detail<<12`
(`mailbox::trace::token_with`).
- `SKAM_TRACE=1` arms it and after each launch's await `dump_trace` prints the
  launch's attribution then clears the buffer (one launch per dump). Events:
  each role's `START`/`RETIRED`, dispatcher phases (source 5: fan-out, iface,
  setup, released, joined, workers, done), and with `SKAM_TIMELINE=<depth>`
  each role's loop-tail trip (source 6..10 = reader/unpack/math/pack/writer,
  detail = site). It prints phase deltas, role spans and trip min/mean/max;
  `SKAM_TRACE=2` adds raw events. Silicon only: ttsim has no register aperture.
- `SKAM_LAUNCH_TIMING=1` prints host per-phase launch times and reads the wall
  clock across the await: `ticks / us` is the measured AICLK (e.g. 116000 ticks
  / 86 us = 1350 MHz).

Attribute by the phase table: `fan-out` = dispatch multicast barriers
(`dispatch.rs:fan_out`), `join` = serialised `DONE_AT` reports
(`dispatch.rs:report`), `roles` = the kernel (`SKAM_TIMELINE=0` trips against
the MVMUL count and fidelity); record the measured clock by each count.

## Debugging: print the IR first, and make one run answer every open question

**The IR is the debugger.** `MachineKernel`'s `Display` prints every role's ops
in execution order with the cb table and the machine's config; `SKAM_IR=1` prints
it and every role's encoded program. A question about a program is answered by
*printing* it, not by running it. Read the IR at the boundary the question lives
at (text `Kernel`, virtual `Kernel`, `MachineKernel`, encoded words), and only
then decide whether a launch can add anything the IR does not already say. The
printer is never "fixed" to hide a difference; if it under-reports, extend it.

- **A wrong datum: read the order and the credits, not five streams.**
  `SKAM_ORDER=1` prints the machine kernel in a linear extension of its own
  synchronization (each take after the post or push it pairs with, loops
  marked, a cycle named), so "who runs when" is one column. `SKAM_CB=1` prints
  every cb with its page shape, L1 base and per-trip page counts, `SKAM_SEM=1`
  the same table for semaphores, and `SKAM_VERIFY=1` makes a per-trip credit
  imbalance a named refusal (`TT_ERROR_CB_UNBALANCED`) at render, an incomplete
  synchronization order a refusal, and an unpack whose base write targets the
  other config context (loop trips included) a refusal. A coverage failure
  names `element N (page P, in-page I)`: page is the loop trip, in-page the
  `Dst` lane. Verification is a command:
  `SKAM_VERIFY=1 cargo test --test coverage`, or
  `scripts/ttsim_trace.sh verify <test>` for the compiler checks and the
  simulator audit on one run.
- **Print at the layer that differs, and diff *that* layer.** Text IR -> virtual
  IR -> machine MIR -> encoded words. Agreement at one layer proves nothing about
  the next: the machine listing prints RISC-V as mnemonics, which hides branch
  displacements and immediates, so two programs that differ in one word (a
  missing `SETC16 CfgIndex=5 NewValue=0`, the `SRCA_SET_SetOvrdWithAddr` clear)
  print identically. When a defect survives a layer, obtain a canonical diff of
  the next layer's artifact (one word per line, per role) before touching the
  card. `SKAM_IR=1` prints the encoded programs; diff *those*, not the MIR.
- **One artifact per compile, canonical and diffable.** Per role: the encoded
  words and the op list, plus the module's grid, params, cb table and program
  block layout. A semantic diff aligns the two word streams, normalises relocated
  branch targets (a prologue that shifts every target by N must not drown the real
  difference), and annotates each hunk with the op index that produced it.
- **Every cache in the encoder must say what it skipped.** `UnpackState.cfg`,
  `override_set`, `base`, the packer's `last_config`/`last_offset`, the movers'
  bases: each is a claim that the runtime state equals the listing's state, and at
  a loop head it does not (the runtime predecessor is the body's tail). Each
  elision must be tracable behind a log flag (op index, what was skipped, the
  cached value it was skipped on). `SKAM_LOG_SYNC` and `SKAM_LOG_WRITE_READ` are
  the pattern.
- **Verify the caches against the emitted stream, not the walk order.** Walk the
  encoded words as a CFG (back-edges included) and re-derive every cache's value
  at each instruction; a disagreement is a compile-time refusal naming the op. Any
  cache bug then becomes a compiler error instead of a card experiment, which is
  also this file's rule that a wrong program is refused before it runs.
- **One card run answers every open question.** A failing gate prints the whole
  artifact (every item, page, lane, per-trip value, the failing instruction's
  neighbours), never a summary like "worst at i": local post-processing is free,
  the next run is minutes. Shape questions are a *matrix inside one test and one
  process* (generate the variants, launch each, print a row per variant, assert
  the summary at the end), never one test per variant.
- **A probe is a fixture, not an edit.** Introspection that needs a kernel to
  write its internal state out is parameterised by its input page, so the next
  question needs no source change and no new gate.
- **Archive every run machine-readably**: the commits, sim or card, library hash,
  command, exit, wall, and the printed table verbatim. "What was measured for
  shape X" is then a query, not a re-run.
- **Simulator first.** A sim refusal that names an instruction or field
  (`unpack_to_dst: SRCA_SET_SetOvrdWithAddr=1`) is a compiler-bug signal, not an
  errand for the board: it names the emitted word that is wrong, so diagnose it
  from the IR and the words, statically.
- **Latency**: one script per loop (edit -> build the touched crate -> sim ->
  card if usable), kernel cache warm, no `SKAM_NO_CACHE`. Five commands per
  question is five chances to lose the context.

The rule, stated once: **no run whose output is not a complete table answering
all currently open questions, and no failing gate that reports a summary instead
of the artifact.**

## RULE (owner, 2026-12-13): a python parser is a debugger gap

Whenever a debugging step needs a python (or awk/sed) script to parse a trace or
a listing, the debugger is missing an output. The answer belongs in the tool that
already has the datum -- ttsim's trace, or the encoded listing -- on the line that
names it. Add it there and delete the script; a parser that stays is the gap
staying. No post-processing step is part of this debugger.

## Debugging a value: one command, and it prints the producer

The traced simulator answers "what produced this value/address" in one run.
`debug` runs the test once and prints, in order: every anomaly, for each anomaly
the config register and the instruction that wrote it, where each role spent its
clocks, and the test's verdict.

```
scripts/ttsim_trace.sh debug  <test>          # TTSIM_TEST=<file> for a non-e2e test
scripts/ttsim_trace.sh diff   <test> A=1 B=1  # two launches, the first divergence
scripts/ttsim_trace.sh watch  <test> <datum>  # one datum's whole timeline
scripts/ttsim_trace.sh perf   <test>          # the clock ledger: blocked/starved per role
scripts/ttsim_trace.sh region <test> math:0x…  # one loop body's period, min/median/max
scripts/ttsim_trace.sh trace  <test> [bits]   # per-opcode counts + unpack L1 reads
scripts/ttsim_trace.sh bench  <test>          # the test's own hot-run lines
scripts/ttsim_trace.sh build                  # rebuild the traced ttsim
```

Datum kinds for `watch`:

```
src_a:<bank>:<row>:<col>   one SrcA word, every write and every read
src_b:<bank>:<row>:<col>   the same for SrcB
dst:<row>:<col>            one Dst word
l1:<byte offset>           one L1 word (is the page a producer wrote ever written?)
cfg:<reg>                  one Tensix config register: every write, its writer,
                           the value it replaced, and the delta it applied
```

`watch` prints one line per write, one line per run of reads (with the clock
range), and after each line what every pipe is executing (`| now:`), so a
consumer that runs ahead of its producer is read off the file. A watch works
with `TTSIM_TRACE` unset as long as it names a datum and a tile.

An anomaly is printed in full once and then counted: the summary carries
`15x t135 unpack reads ... (141711..173239)`, so a kernel that does one wrong
thing per iteration does not bury everything else. Each anomaly line also says
whether anything ever wrote the page (`L1: nothing has ever written this page`
or `L1: last write in this page was by pack at clock N`), which is a fact about
the L1 map rather than an inference from zeros, and a wait that cannot pass
prints which semaphore and when its last post was:
`pack waits on sem 6 = 0, never posted`.

### What the audit proves, and how to read it

`debug` prints only the states ttsim's own model refuses to call a correct run:

- `unp reads N bytes of zero at L1 0x… (nothing wrote this page)`: the unpack
  read a page no producer filled. The two lines under it are the answer:
  `base cfgNN=0x… off cfg=0x… -> L1 0x…` names the config register and the page
  index that produced the address, then the register's last write says who:
  - `cfgNN=0x… (was 0x…, +Δ) written by <pipe> WRCFG @clock` -- a Tensix WRCFG,
    followed by the whole GPR file at the write, so both operands of an
    `ADDDMAREG base, base, index; WRCFG` are there (`g12` the new word, `g36`
    the index). `+Δ` is what the instruction added to the value the register
    held: a register that is read back and added to walks, and the deltas are
    the page-index sequence.
  - `cfgNN=0x… (was 0x…, +Δ) written by riscvN pc=0x… @clock` -- a RISC-V
    store, followed by that store's whole RISC-V register file (the
    `(LIMIT - SIZE) >> 4` the store read and the index it added), the last eight
    instructions before the store, and `provenance:`: which instruction wrote
    each register the store's expression touched, and the value it wrote, traced
    back through the copies (`or x6, x14, x0`) to the arithmetic
    (`add x14, x14, x15`) that produced the page index.
  The page start is `(cfg + 1) << 4` (`(value + 1) << 4` when watching the
  register); the page index is that minus the buffer's page 0, divided by the
  page size.
- `pack reads Dst row R col C which no math op wrote`: the packer's section and
  the matrix unit's section disagree.

`watch cfg:<reg>` prints the same provenance for every write of one register, so
a drift is one screen (`cfg[77] = 0x5237 (was 0x51af, +136) …`, then
`0x52bf (was 0x5237, +136) …`). A `+0` delta is the same value written twice.

`TTSIM_TRACE_PROV=1` prints the provenance of every unpack's config word, so a
good delivery and a bad one are compared in the same file; `TTSIM_TRACE_PC=lo:hi`
prints only the RISC-V lines in one pc window, with each instruction's rd and
its rs1/rs2 values, when the answer is a single address computation.

The last gap is closed by the two listings themselves: `SKAM_IR=1` prints every
encoded word with the machine-kernel op inline (`; #164 Sw { value: 5, base: 7,
at: 0 }`), and a trace line prints the instruction word it ran
(`pc=0x4f238 inst=0x0053a023`). Grep the word in the listing and the op is on
the line -- the lowering step that emitted the wrong address, with no parser in
between. `SKAM_MIR=1` prints the same ops as `core #N: op` when the whole stream
around it is wanted.

Each role's listing header carries its word count and the tensix/riscv split
(`math (746 words: 537 tensix, 209 riscv)`), and `--- placed programs ---`
prints each role's range and length (`unpack 0x4da20..0x4f324 (1601 words)`),
so a traced pc is `(pc - base) / 4` and the split says whether to look at the
core or the tensix queue before the run.

### Where it runs

The simulator source is `~/Dev/cpp/ttsim` (`TTSIM_SRC`), the trace build is the
`ttsim-trace` branch, and `scripts/ttsim_trace.sh build` writes
`src/_out/release_bh/libttsim.so` and copies `sims/blackhole/soc_descriptor.yaml` beside
it. Traces land in `/tmp/opencode/ttsim-<mode>-<test>.txt`, the test output in
the matching `.out`; every mode prints its own trace file, so no step parses one.
A run is one process: `debug` and each `watch` are one launch. The clock ledger
is printed by the simulator at each host read of tile memory and at exit (a
failing test never reaches exit, which is why the read prints it).

### Reading the ledger (perf work)

Every clock the tile cannot execute in is charged once per role, to what the
role was doing: `blocked` on the instruction at its FIFO head, `expanding` a MOP
or Replay, or `starved` with an empty FIFO. A starved role is waiting on its own
RISC-V thread -- that is the next place to look, not the pipe. The totals are
printed with the per-tile spread (`instr min/median/max`, `blocked
min/median/max`) because a sum hides one late tile, and with the op mnemonics
the blocks were paid for.

The op table carries each mnemonic's origin (`push`, `replay`, `mop`), which is
what separates a recorded instruction from an executed one: a matmul body that
records 16 MVMULs and runs 16 shows `MVMUL … (replay 15/16, push 1/16)` per
expansion, and the MOP count lines (`math mop expansions: template N`) say how
many expansions ran. A MOP never retires itself, so it has no op-table entry.

`TTSIM_REGION=<pipe>:<inst>` times one instruction word's successive retires on
one pipe: the period is a loop body's cost (one tile matmul, one k step), which
is the number an optimisation is compared on. Pooled per tile, so no period
spans two tiles.

The ledger also prints each RISC-V hart's pc at every stalled clock, but only
inside a kernel (`in a kernel` counts those): a tile that finished, or has not
started, sits in firmware while other tiles run. Each line is
`pc <addr> <word> <name> <ticks>`, and a word with low bits not `11` is a TTI,
printed as `tti:<mnemonic> tt=<tensix word>`: a core stuck at one TTI is
blocked pushing it (the tensix queue is full), which is a scheduling fact, not a
RISC-V one. Pooled over tiles because all tiles run the same kernel. Map a pc
with the listing's `--- placed programs ---` range: index = (pc - base) / 4.

`TTSIM_STOP=clock:<n>` or `TTSIM_STOP=pc:<addr>` dumps the full Tensix state at
that instant and stops printing, so one event is read without a whole run's
trace. `SKAM_IR=1` also prints `--- placed programs ---` with each role's L1 base,
so a traced pc is looked up in the listing as `(pc - base) / 4`.

Raw-run switches: `TTSIM_TRACE` bits `1` instruction lines, `2` RISC-V, `4`
full state dump, `8` a Src bank when it becomes valid, `16` the L1 an unpack
read, `32` each Dst read a pack makes, `64` each MVMUL's operands. Also
`TTSIM_TRACE_TILE`, `TTSIM_TRACE_OP`, `TTSIM_TRACE_AT`, `TTSIM_TRACE_AFTER`,
`TTSIM_TRACE_L1`, `TTSIM_TRACE_MAX`, `TTSIM_TRACE_FILE`, `TTSIM_TRACE_PC`,
`TTSIM_TRACE_PROV`, `TTSIM_AUDIT=1`, `TTSIM_PERF=1`, `TTSIM_REGION=<pipe>:<inst>`.
The audit's base-word item is the second-loop-trip wrong operand: `unpack 0
reads base cfg77 but the last base write for it was cfg76` names the operand
that read the other operand's page, one line, no trace diff.

An unpack read shorter than its tile (`+4` where a tile is `+1024`/`+1088`/
`+4096`) is an address-count bug: the count is printed, so compare the x-range
operand against the tile descriptor in the IR, never the L1 dump. `src_l1` is
the byte address the unpack's own arithmetic resolved (base `+1`, the exponent
section, first datum included), not the `cfg` word the state dump prints.

## Build modes

- **Everything runs in DEBUG**, including `cargo test --lib` and
  `cargo test --test e2e` (`--release` is forbidden for both), the zyx tests and
  the example's compile-only checks and dry-run surveys.
- The **one release run is the full model timing** (`../target/release/qwen35-tt`
  doing the full step); a release compile of anything else is wasted time.
- **The full `cargo test --lib` suite is under 5 seconds in DEBUG.** A single
  test over 60 seconds is a performance bug in that test; shrink its input or
  move it to e2e / an explicit gate. "It eventually finishes" is not a budget.

## The gate is the e2e suite, not the lib suite

**`cargo test --lib` tests nothing** (owner, 2026-12-11): it has been green
while real paths were broken and a launch wedged the card. A lib result is
never a gate, datum, or evidence for a change. Every change runs the targeted
test **and `cargo test --test e2e`** on the newest simulator
(`TT_METAL_SIMULATOR=/home/x/Dev/rust/skamandros/sims/blackhole/libttsim_bh.so`)
and on the card when usable; an ungated commit says so. If e2e fails from an
unrelated change, name the test and element and prove it on the parent commit —
never omit the run.

## Subagents may edit files (owner, 2026-12-14)

Every turn runs 1–2 `qwen4` subagents (never zero, never more than two). A
`qwen4` subagent **may edit files**: give it a named, self-contained change
(files, interface, done-condition) or a read-only fact with file:line. Stay off
its files while it runs, review the diff before committing, and dispatch the
next when one lands.

## The card

- **Card runs are free; take as many as the work needs.** Every `ttInit` is a
  power-state transition (AICLK/VCORE), but the one-run-per-change cap is
  lifted: run the card freely to measure unrecorded hypotheses. The exception
  is a wedge (below). Keep one process at a time and put every diagnostic
  switch already known in that process when one run can answer it.
- **A test never calls `ttInit`/`ttFree` around itself**, and nothing changes
  AICLK/VCORE between tests or to "settle" a run. The one open at process start
  and the `atexit` release are the only two transitions. `ttInit` is idempotent:
  call it once, not once per test.
- **A wedge is reported and nothing else happens**: report the exact element
  and command, then end the turn — no card access, no device-free work, no
  commands, no reads, no edits, no NOTES entry, no commit, no reasoning, no
  plan, until the board is reported reset. Never re-run or probe the wedging
  shape; the next card run waits for a fix from the printed artifact.
- **The card is the oracle; the simulator is a cheap pre-check.** A simulator
  red, refusal or value gap is **not an acceptance result** and not a regression
  to chase: only the card decides. Record a simulator gap by name in the
  suite's ledger so the suite stays runnable without the board; never fix the
  gap as the task.
- Never reset the card (`tt-smi -r` is prohibited): a reset historically trips
  the PSU and hard-shuts the machine.
- Hardware runs of the test suite are the oracle for compiler work and are
  allowed; a failed launch is reported, never retried blindly. Sim first.

- Formatting is zyx's `rustfmt.toml`; never restore a formatting-only change
  and never run `cargo fmt --check` as a gate.
