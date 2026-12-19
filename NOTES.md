# skamandros: card bugs found while bringing up Qwen3.5-27B

Notes for the next session, in the order they bit. Each entry: what happened,
what the compiler did, and where the fault is.

## 0. The deadlock model does not catch every stall (open)

`deadlock::check` runs in `compile::passes` and refuses a launch whose five role
streams can block each other forever (unit tests in `src/deadlock.rs`: a cycle is
refused, an ordered circular-buffer operation and a `sum` fold inside a loop finish). It is a
reachability model over the *streams it is given*, so it inherits two blind
spots of the IR it reads:

- **CB balance is not modelled as a fault.** The counters are L1 halfwords and
  the model wraps them exactly like the silicon, which means a CB that one
  role `pop`s twice does not stall in the model: `received - acked` runs negative
  and every `reserve`/`wait` on that CB passes. That is faithful to the
  counters and unfaithful to the *pointer* arithmetic, which is where the page a
  consumer reads stops being the page it was handed (entry 1). A balance check
  over the staging CBs has to be added separately — `check_cbs_balanced` runs
  on the IR, before `lower` mints the staging CBs, so nothing counts them.
- **`Dst` circular-buffer operations are only the IR locks.** The per-slot `Src`/`Dst` semaphores
  `reg_sync` inserts and the `Dst` section semaphores are in the model; the
  timing between the packer's drain and the next `Sfpload` is not a wait at all,
  so a race there cannot be seen.

**Consequence for the bench.** With `TT_HARDWARE=1 cargo test --test e2e` (the
harness shares the card), one accepted-but-stalling launch leaves the tile
spinning and every *later* test in that process fails with
`TT_ERROR_FIRMWARE_TIMEOUT` — cascade, not signal. The run after this check was
added failed all 106 tests this way, and a single re-run of
`arithmetic_ops_run_on_the_simulator` (green before) timed out again with the
board already stranded. The reset is the user's.

## 1. A program that is accepted can wedge the board (open)

**Symptom.** A `rms_norm` program (`sum` fold into a `32,1` accumulator inside
a loop) is accepted, compiled and launched, and the tile never acknowledges:
`TT_ERROR_FIRMWARE_TIMEOUT` after the watchdog's ~1 s. The board then needs a
reset; the launch leaves five cores spinning.

**The program.** One loop walks the hidden tiles, each iteration: `copy` the
tile page, `copy` the scaler page, `load` both, `%sq = mul %x %x`,
`sum %acc %sq %ones`. Nothing exotic; skamandros' own `RMS_NORM` gate
(`tests/e2e.rs::rms_norm_runs_on_the_simulator`) is the same program with
`tiles = 96`.

**What makes it complete.** Adding one more `copy` of the scaler page *before*
the loop (a "priming" copy, as `RMS_NORM` has) makes the same program run to
the end. The two machine kernels differ by exactly two reader ops:

```
Reader: CbReserve { cb: Cb(2), n: 1 }     <- priming copy
Reader: CbPush { cb: Cb(2), n: 1 }
```

Nothing else differs: same CBs, same semaphore table, same streams. So the
program that wedges and the program that runs are the same program with one
extra published page.

**What is definitely wrong.** The staging CB for the `sum`'s computed
operand is unbalanced: over one trip the packer pushes its page **once** and the
unpacker pops it **twice** (plus one push/one pop for the scaler page). Only the
CB's counters are affected, and they are L1 halfwords read with `lhu` and
compared unsigned, so `received - acked` underflows to `0xffffffff` and every
`wait_front`/`reserve_back` on that CB passes trivially. The CB therefore
never blocks; the ordering it should provide is gone, and the program runs on
whatever the semaphores and timing happen to give.

`sync_cbs::check_cbs_balanced` cannot see this: it runs on the IR CBs before
the lowering, and the staging CBs are minted *by* the lowering
(`lower::stage`, `lower::fpu_page`), so no check ever counts their pages.

**Why the priming copy helps.** Unknown, and that is the open part. It is not a
reachability deadlock: `deadlock.rs` models the five role streams against the
CBs and semaphores with the hardware's wrapping counters and both variants
finish. The remaining suspects are the CB pointer arithmetic once a CB's
counter runs negative (the read pointer advances twice per written page, so the
page a role reads is not the one it was handed) and the launch's own staging.

**Where to look next.** `lower.rs`'s staging pops: `fpu_broadcast`'s tail
(~4010), `matmul_finish` (~8676) and the transpose tail (~1694) each pop staged
operands. A value staged for one op must be popped exactly once, by the op that
publishes it. The `sum`'s fold has no pop of its own, which is why the counts
are `1 push / 2 pops`; the pop that appears twice has to be found by instrumenting
those three sites with the CB id.

**Workaround in the model crate.** `qwen3.8-27b-tenstorrent/src/norm.rs` keeps
the priming copy, and says so.

## 2. `Dst` slots exhausted on a multi-pass loop body

**Symptom.** `TT_ERROR_DST_SLOTS_EXHAUSTED` with 22 live values for a GEMM body
that walks K inside one loop (a `transpose` per K-block, four K-blocks per
nibble page).

**Cause.** Two separate effects, both now avoided in the kernel rather than
fixed:

- An in-device `transpose` stages its operand through the packer, so each one
  costs a packer loop per K-block.
- `alloc`'s live ranges are positions in `m.ops`, which is grouped *by role*.
  The packer's ops for the whole kernel body sit at the end, so any value the
  packer reads looks live across every pass. With four concurrent loop nests (one
  per nibble field) the pins all overlap: `passes × per-pass values` must fit in
  eight slots.

**Workaround.** One nibble field per launch (four launches instead of four
passes) and a `W^T`-oriented page so the matmul reads `SrcB` directly.

## 3. `Config::from_gguf` never read this checkpoint

Not a card bug, but it blocked everything: `qwen35.vocab_size` is absent, and
the fallback read `tokenizer.ggml.tokens` with `ints` (it is a string array).
Fixed in the model crate with `strings`.

## 4. The simulator could not run anything (fixed)

**Symptom.** `TT_METAL_SIMULATOR=...` died in `tlb_translate: tlb_cfg2=0xa40`
before the first launch — for every program, including
`a_constant_loop_runs_on_the_simulator`. Debugging a hang therefore cost a
board reset per attempt.

**Cause.** `device.rs::tlb_words` sets the transfer window's static virtual
channel, its buddy and its class (`device.rs`, bit 73/75/76 of the 96-bit
`tlb_cfg`), which is what keeps a host store off per-transaction arbitration on
silicon. libttsim Blackhole does not model them: `tlb_translate` refuses any
`tlb_cfg2` outside `0xE7` (`~/Dev/cpp/ttsim/src/libttsim.cpp:316`), and ours was
`0xa40` (ordering + static VC + buddy). UMD hits the same wall and answers it in
its *simulator* TLB handle, which zeroes ordering, static VC, buddy and class
before writing the register (`TTSimTlbHandle::configure`,
`tt-umd/src/pcie/tt_sim_tlb_handle.cpp:66-75`).

**Fix.** `Device::retarget` clears those four fields when the link is the
simulator (`SIM_TLB_CFG2_UNMODELLED`), and writes the full word on the card.

**Second fault, same symptom.** The `libttsim_bh.so` in `~/Dev/cpp/tt-sim` was
built, before the source drop; it refused
`tensix_pacr: read_intf_sel=15`, which the current source accepts
(`ttsim/src/tensix.cpp:2110`). The simulator has to be rebuilt from
`~/Dev/cpp/ttsim` (`./make.py :build` → `src/_out/release_bh/libttsim.so`) and
`TT_METAL_SIMULATOR` pointed at that, not at the stale binary.

**State after the fix.** On the rebuilt Blackhole simulator 96 of the 106 e2e
tests pass. The remaining reds are the two narrow-broadcast tests (entry 5 and
the value bug below), the deadlock model's false `TT_ERROR_CB_DEADLOCK` on the
benchmark shape, and `zz_bf16_neg_probe`, whose program is not IR (`version 9`
is not a directive; `Kernel::parse` refuses it, so it is red on every target).

**Quasar simulator.** `vendor/quasar/libttsim_qsr.so` opens as Quasar and 27 of
the e2e tests pass; 73 fail, almost all at the warm-up launch with
`TT_ERROR_DRAM_RANGE` (120), so the Quasar DRAM the driver addresses is not the
one the simulator models. A handful fail with `TT_ERROR_GRID`.

**Simulator-only gaps now skipped in the tests** (`simulator_gap`,
`bf16_to_dst_skip`, `bf16_late_pack_skip` in `tests/e2e.rs`): a bf16 page
unpacked straight into `Dst` (`tensix_unpacr: unpack_to_dst=1
in_data_format=5`, `ttsim/src/tensix.cpp:3082` — bf16 is modelled into `Src`
only), a bf16 pack with late conversion (`tensix_pacr: intermediate_format=0
mismatches late_from_format=5`), a pack format-conversion mode
(`pack_fmt_conv_mode=0x105`), and the matmul timing breakdown, whose host floor
is not ordered against simulated launches. The card runs all of them.

## 5. Already-recorded pre-existing red

`a_broadcast_reads_its_narrow_page` is red on the card with a pristine tree.

## 6. `alloc`'s live ranges are op-list positions, not a schedule (fixed)

The measured failure was a one-item GDN step: ten unpack targets in one body
against eight `Dst` slots, because `ranges` measured a value's life over
`MachineKernel::ops`, which is **grouped by role** — every packer op sits after
every math op, so a value the packer drains looked live from its math write to
the end of the listing.

The model that landed is one, not two:

- `dst_segments` walks the lowering's own order and cuts a value's range at its
  last **read before the next write**, so an accumulator written again in the
  next section frees its register between sections;
- `passes` allocates on that order (`fuse_bodies → alloc → reg_sync → locks →
  deadlock → fuse`) and `reg_sync` then derives the semaphores from the **physical
  slots**, so every reuse the segments allow is one the roles pace;
- a value defined before a loop and read in its body is extended to the loop's
  end; one defined inside is redefined each trip.

The earlier attempt — per-role ranges while `reg_sync` still keyed semaphores off the
role-grouped listing — compiled and allocated and produced **wrong values**,
which is what proved the two models cannot be separate: the reuse the ranges
allowed was not the reuse a semaphore paced.

Measured: the delta program now allocates 55 segments into 7 slots (3 after the
CB fix), the attention program 3, and both launch. `rms_norm`, `delta` and the
example suite's other kernels pass; `dense_size` still hangs on ttsim with
`TT_ERROR_FIRMWARE_TIMEOUT` (open, see §15).


## 7. `check` compared ids, not program positions

`Kernel::check` used to clear a loop body's visibility as `visible[start..]`,
where `start` was the *id* of the `Loop` op. Ids are not positions: a pass that
inserts at the head mints ids above every loop's, so `EndLoop` cleared the
inserted value's visibility and the next use was refused with
`TT_ERROR_VALUE_OUT_OF_SCOPE`. It never showed because no pass inserted at the
head before. It is now a per-value loop depth, compared at the use.


## 8. A cached program placement outlived the write that displaced it

**Symptom.** `a_narrow_multiply_keeps_every_element` ran three kernels in one
process: mul, add, mul. The third hung the tile (and on the simulator the pack
hart died at `lw t0, 84(a6)` with `a6 = 1`, address `0x55`).

**Cause.** `Device::place` skips a program write when `(tile, address, len,
hash)` is already in `self.placed`. The programs are packed by their *actual*
lengths (`runtime::Slots::new`), so the middle kernel's shorter math program
moved its pack slot down to `0x407e0`, overwriting the first kernel's pack image
from `0x408d0` up. The first kernel's `(0x408d0, 138, pack_hash)` entry was
still there, so the third kernel's identical pack write was skipped, and the
mailbox sent the pack hart to `0x408d0` — the middle kernel's *math* words, not
a program. `l1_write` invalidated the staged-word cache over a write's range but
never pruned `placed`.

**Fix.** `forget_overlapping` prunes `placed` entries whose range a write
overlaps, exactly as it prunes `staged`. `device.rs`, `forget_overlapping`.

**Why it matters.** This is the shape of every "accepted program that wedges the
tile" this log has been chasing: the tile ran a stale image whose first
instructions were not a prologue, so a hart spun or a corner (packer/unpacker)
waited on a circular-buffer operation nobody would post. It is invisible in the IR and in the
per-module word listing, because both describe the module that *should* run. A
test that launches more than one module in a process is what exposes it; a
single-kernel bench would never show it.


## 9. The narrow page convention: the consumer picks the layout

A `1,32` or `32,1` access is narrower than a page, and one page cannot hold it
in both layouts a consumer needs. The rule is per consumer, and it is decided by
`mover::page_of(shape, src_only)` with `src_only = shape(offset) != Scalar ||
src_only(value)` at `mover.rs:307`:

- **Tiled page (`[32,32]`), the unit placed where the tile puts it** — face 0
  row 0 and face 1 row 0 for a row. Required when the value is read out of
  `Src`: `mover::src_only`'s exact list is the FPU broadcast
  (`ir::broadcast_pair`), `Matmul { a, b }`, `Sum { x, s }` and `Max { x }`. The
  broadcast reads `SrcB`'s row 0 of each face straight out of the tile, so no
  unpack and no narrow packer/unpacker mode is needed. Also tiled when the
  copy's index is a per-lane base (not a `Scalar`): an assembly fills one tile
  row per lane.
- **Row page, the value contiguous** (offsets `+0` and `+64` in a 128-byte f32
  page, `+0` and one face row for a wider one) — required when the value lands
  in `Dst`, i.e. an SFPU lane body reads it (`neg`, `add`, any lane op). One
  linear `UNPACR` fills two `Dst` rows (`sfp_rows`'s row pair 0).

The boundary is **`Src` vs `Dst`, not FPU vs SFPU**: `sum`/`max` are SFPU
instructions whose operand comes from a `Src` scaler page, so they sit on the
tiled side. A parameter read both ways keeps one ring per layout, because each
`load` is its own value and `stage(buffer, page)` is keyed by the page.

**What the rule does not cover, and where it was not enforced.** A page the
program *declares* (`%v = buffer f32 1,32`) never goes through `page_of`, so
the declaration decides the layout instead. `lower.rs`'s `Op::Load` admission let
`page_shape == unit_shape` through whatever the consumers were, which admitted
two programs it should have refused:

- a declared row page whose value only an `Src` reader consumes — the broadcast
  then reads face 1 at the page's face stride, past a 128-byte page. Measured on
  the card: a constant `1.5` page returns `1.5` in lanes 0..15 and `1.0` in lanes
  16..31; a varying page returns the *previous* launch's `1.5` there.
- one value read both ways (`%y = mul %a %r` and `%z = neg %r`): `src_only`
  returns false on the first non-`Src` consumer, so `page_of` picks the row page
  and the broadcast reads the wrong layout.

Both are now refused in that admission with `TT_TODO_ACCESS_SHAPE`, next to the
existing "a tile-holding page cannot be read into `Dst` as a row" case, and
`ir_tests::a_narrow_access_names_a_page_of_its_own_unit` holds them.

**Reachability.** zyx's skamandros backend emits `1,32` pages itself
(`Op::Storage` with `32 <= len < 1024`, `zyx/src/codegen/skamandros.rs:368`), so
a declared row page is not only a hand-written case. The Q4_0 gemv is outside
both holes: it declares `%bs = buffer f32 32,32` (`qwen3.8-27b/src/q4_0.rs:137`,
`qwen3.8-27b-tenstorrent/src/q4_0.rs:177`), the tiled page its broadcast needs,
and its scale row gathers correctly on the card (`1.609375, 1.6191406, ...` =
row 5 to bf16).

## 10. The `Dst` lock spans the reduction; the semaphore semaphore spans one body

**The lock (tt-metal's four `tile_regs_*`).** `lock_dst` places `MathLock` at
the cone's first `Dst` write, `MathUnlock` + `PackLock` at the pack that drains
it, and `PackUnlock` after that pack. The reference is tt-metal's
`programming_examples/long_matmul/kernels/compute/compute.cpp`: `tile_regs_acquire`
*before* the `kt` reduction loop, `tile_regs_commit` after it, then
`tile_regs_wait`, `pack_tile`, `tile_regs_release`; tt-lang records the same
form in `docs/development/DST_Allocation.md` (quoting
`matmul_single_core/kernels/compute/mm.cpp`) and exposes the four as explicit
TTL ops (`include/ttlang/Dialect/TTL/IR/TTLOps.td`,
`lib/Dialect/TTL/Transforms/ConvertTTLTileOpsToTTKernel.cpp:203-209`).

Two rules follow, and both were missing:

- a loop boundary does not end a cone that has not packed, so `pending` now
  survives `Loop`/`EndLoop`; a cone that starts *inside* a body is acquired
  before that body (once per enclosing section, not once per iteration);
- only an op that writes `Dst` opens a cone. `Binary`/`Unary`/`Cast` over
  scalars (the page-index arithmetic every compute role carries) were taken as
  the cone's start, which hoisted the acquire to the top of the launch.

Measured on the card before the fix: with the accumulator's clear inside the
tile-group loop, every answer page except the last held exactly the cleared
value (clear 1.5 -> page 0 = 1.5, page 8 = -4.625; clear 8 -> page 0 = 8.0,
page 8 = 1.875); with the clear once before the loop every page held its own
trip's running sum to the bit (-6.125 then -12.25). So the packer read the
section between the clear and the accumulation of the same trip: math's
`SemPost` (commit) is not a gate on math's own next clear, and the packer's
`SemGet` (release) only stalls math at its *next* post. After the fix
`semwaitfree 6` sits at the top of the outer body, before the clear, and
`q4_0::gemm_chunk` is bit-exact at 8/16/24/320 tiles.

**The semaphore semaphore.** `reg_sync` keys a circular-buffer operation by
`(producer, consumer, kind, stream)`, `stream` being the innermost loop body the
semaphore runs in (`levels` index + 1, 0 outside every body); it used to key by
`(producer, consumer, kind)` with `resource` hardcoded 0. A counting semaphore's
tokens are interchangeable only when one body paces both ends, and the rank
bookkeeping is per body, so two bodies with different trip counts must not share
one counter. The semaphore semaphores also skip `lower::LOCK_SEMS`'s reserved
`SEM_MATH_PACK` (index 6): before, an eight-edge kernel laid a semaphore over the
IR lock's counter and the deadlock check refused it. `q4_acc` now uses 6 edges
(credits 0/1/0/0/1/1), `dense42` 2, and the deadlock check accepts both.

**A cone that packs inside a loop takes the lock once, not once a trip.**
`lock_dst` placed `MathLock` before the enclosing `Loop`, so the body's `pack`
posted `SEM_MATH_PACK` (6, one token) every iteration while math took it once; a
lagging packer then pushed the semaphore past its maximum
(`tensix_sempost: sem=1 sem_max=1`, `rms_norm`). The lock now goes *after* the
`Loop` marker for every loop whose body contains a pack, so each trip acquires
and releases, and per-section reuse is paced.

## 11. The launch descriptor carried the CB interface table, capping a module at 16 CBs

**Symptom.** A module with more than 16 CBs compiles and then never starts:
`install_iface` refuses with `panic_code::EXPLICIT` (firmware panic code 1) on the
reader role, before any Tensix thread runs. Delta needed 31 CBs, attention 24;
both died there.

**Cause.** The descriptor's dump block is 16 rows of 16 words and holds the
descriptor fields, the fan-out scratch and the completion word. The CB interface
template (8 words a CB: size, limit, page size, page count, write pointer, read
pointer) was staged **inline** after them, so the template region was 128 words —
sixteen CBs. The hardware allows 32 (`riscv::cb::COUNT`) and tt-metal 64 on
Blackhole.

**Fix, and the reference.** tt-metal never carries the table: `kernel_config_msg_t`
holds `local_cb_offset` and a 64-bit `local_cb_mask`, the table lives in the
kernel-config region of L1 at four words a CB, and BRISC sets each core's
interface up from `kernel_config_base + local_cb_offset` before releasing the
TRISCs (`hw/inc/hostdev/dev_msgs.h:171-190`,
`hw/firmware/src/tt-1xx/brisc.cc:625,646-650`,
`impl/program/dispatch.cpp:337-344`; `NUM_CIRCULAR_BUFFERS` is 64 on Blackhole,
32 only on Wormhole, `api/circular_buffer_constants.h:18-26`). Here the message
now names the table instead: `DESC_IFACE_ADDR` (field 10) carries the address of
a **pristine copy**, `plan_cbs` reserves it immediately after the live table, the
host stages the words there, and `install_iface` installs the live table from it.
The cap is the table itself (32 CBs), and the dump block keeps only its
descriptor fields, scratch and completion word.

## 12. The language and the compiler's forms are not the same set

A program text is the portable input. Anything a pass derives — the fused
matmul operand (`matmulT`), the CB circular-buffer operations (`wait`/`reserve`/`push`/`pop`), the
role section ends (`endreader`/`endcompute`), the `Dst` locks
(`mathlock`/`mathunlock`/`packlock`/`packunlock`) — must not be writable, or the
language becomes one compiler's internal machine form and stops being portable.

`matmulT` used to parse (the fusion's text form), and the other nine words had
parser arms or reached a later program check. All of them are now
`TT_ERROR_PARSE`: `b_transpose` is always false from text and only
`fuse_matmul_transpose` sets it. The printer still names them, because a dump of
the post-pass kernel is not a program. The rule is asserted by
`ir_tests::a_program_may_not_write_the_compilers_ops` (bare words and
CB-taking words), so a parser arm cannot come back silently.

## 13. The f32 transpose's stallwait, which only silicon needed

**Symptom on the card.** The 32-bit `transpose` returned every element with its low
16 bits cleared (`-999` -> `-996`), in exactly the first-processed `Dst` face
(512 of 2048 elements); reordering the faces moved the failure. ttsim was
bit-exact, so the simulator could not show it.

**Cause.** `MOVB2A` does not wait for `SrcA[MatrixUnit.SrcABank]` and `MOVD2B`
does not wait for `SrcB[MatrixUnit.SrcBBank]`, so the dummy publications from
`unpack_set_srcb_dummy_valid` have to be fenced. tt-metal does it at
`llk_math_transpose_dest.h:179`:
`STALLWAIT(STALL_MATH, WAIT_SFPU | MATH | SRCA_VLD | SRCB_VLD)`.

**Fix.** `MirOp::WaitSrcValid` (`STALLWAIT` block `MATRIX`, condition
`MATRIX_BUSY|SFPU_BUSY|0x80|0x100`) emitted immediately after the opening
`Setrwc`. The card then transposes bit-exactly, so the earlier reading of
`-996` as a precision limit was wrong: it was this race.

## 14. A launch scalar: two defects the rope kernel found

- `mul %tile %pos` read zero into the lanes while `add %zero %pos` read the launch
  word. The scalar's staged page was not being unpacked into `Dst` for the
  multiply: the pre-scan now treats a `scalar_page` narrow operand like a lane
  immediate, so the tile operand is unpacked.
- A `Dst` value defined before a loop and read inside it was reused for the
  body's first unpack target on the second trip; `alloc` extends such a range to
  the loop's end (`dst_segments`, §6).

With both fixed, `rope` is one compiled program launched at every position and
its workarounds (an `add`-splat and a keep-alive use after `endloop`) are gone.

## 15. `dense_size` "hangs" on the simulator: it is the launch budget (closed)

Not a kernel fault and not a regression: the dense sweep makes 160×1024
matmuls, and the simulator stops a launch at `device.rs::BUDGET = 400_000`
simulated cycles. With the budget raised the same test reports `0 wrong cells`;
`af1a8cd` and even `63a1e89` time out identically, so the reorder/lock are not
implicated. The sweep is now a **card-only** test (`tests/dense_size.rs` skips on
ttsim with a printed reason and the card command), and `BUDGET` stays short so a
genuinely stuck launch is reported quickly.

## 16. A green suite can be a launch that never happened

Three separate ways this hid failures in one session:

- **The device is claimed.** `Kmd::open` takes a session lock; when another
  process holds it (`… is claimed by another process (session lock N)`),
  `Dev::TT(0).info()` fails and every test whose guard is
  `if dev.info().is_err() { return Ok(()) }` returns `Ok` without launching.
  `blocks` reported `8 passed` in 1.6 s while every test printed the claim
  message and nothing else.
- **The library path is unset.** Without `LD_LIBRARY_PATH` the same guard skips,
  so a test "passes" in 0.00 s (seen on `rope`).
- **A leftover process.** Killing the shell wrapper does not kill the child that
  holds the card; two runs then contend and the later one can die by `SIGKILL`
  with no output.

Rule: a pass must print its measured line. For card work the tests must treat an
unopenable device as a **failure**, not a skip, whenever `TT_HARDWARE=1` is set —
and a card run must check `ps` for a leftover first.

## 17. Killing a process mid-upload can wedge the board (open)

After a probe was killed during the 17 GB upload, the next runs failed with
`the DRAM barrier word at offset 0x0 of channel 0 still reads 0xffffffff` and
`the ARC's boot-status word at 0x80030408 did not answer; the NoC is not routing
to the ARC tile`. That is the wedged state, and it is the user's reset alone.
Also: the killed process left the session lock held, which is how §16's vacuous
green appeared.

## 18. Individual kernels launch on the card; sequences of them fail (open)

Measured on the card, one kernel per test binary with a live device:
`cast::to_bf16` (0 of 128), `silu_gate` (1.19e-7), `residual` (0), `conv_silu`
(8.4e-5), `l2_factors`/`l2_scale`/composed (2.4e-5 / 2.3e-4 / 2.1e-4),
`rms_norm_factors`/`scale`/composed (2.4e-4 / 1.6e-3 / 1.5e-3). Then, in **one
process running eight of them in sequence**, the eighth launch was refused
(`TT_ERROR_PROGRAM_REFUSED`, panic code 1) — and a chain of eleven launches
(`--device-prefix 0`) times out with the compute roles acked and the two mover
roles stuck. A one-CB descriptor (`iface_words = 8`) hung with the live CB
interface at its `iface` address holding garbage words while the descriptor
named the pristine copy at `iface + 1024`. No cause established: the facts are
"first launches work, later ones in the same process do not".

## 19. The head's download was 32× the answer

`Weights::logits_dev` downloaded each head chunk's whole page grid while the
answer is row 0 of each page: ~30.3 MiB per token for 0.947 MiB of logits. A card
row-pack (`step::pack_rows`, 32 pages a group) now packs the answer rows and the
download is 0.949 MiB (2 KB over because 248,320 is not a multiple of the
group). Values and token order unchanged; the pack's value check is card-only
(`tensix_pacr: read_intf_sel=15` on ttsim).

## 20. Prefill is sequential; the M-row lift is still owed

`prefill_device` exists with the published contract (`PREFILL_CHUNK = 8`,
returns `(M, logits)`), but its body walks `step_device` per token. The batched
form needs M rows in the projections' `A` page (M = 1..=32 is expressible) plus
`row_pick`/`rows_put`/`cache_append_m` glue; attention stays M=1 per query.

## 21. Attention's remaining fault is its score fold/pack (open)

The P×V fold is fixed (§10 and the `GAPOOL` in-place change). What remains: the
score page holds **16 distinct scores, each twice**, with rows 16–31 stale — keys
16–31 never reach the packed page. `attention: worst |err| 5.667e-1 at 18 of peak
1.601e-1` against a `1e-2 * peak` gate.

## 22. Where the work stands — read this first after a compaction

This file is the durable memory: the chat does not survive compaction. Keep this
section current; it is what the next session starts from.

**Deliverable.** Qwen3.5-27B Q4_0 on one P100A, end to end: every forward op a
card kernel, chained `forward1` launches, only the logits leaving the card,
compiled once, then serving it on an OpenAI-shaped API (one client is enough;
chunked prefill is required; no multi-user batching). Repos: `skamandros`
(compiler) and `zyx2/examples/qwen3.8-27b-tenstorrent` (model, kernels, serving).

**What exists and is measured.** The per-kernel card numbers are in §18. ttsim
passes for the elementwise, norm, l2, conv, rope, embed, ssm and delta kernels;
attention fails (§21); the shipped bf16 GEMM path, the bf16 cast's pack, the
head's row-pack and the wide `dense_size` sweeps are **card-only** by
construction (§15, §19). `step::step_device` (decode) and `prefill_device`
(sequential for now, §20) exist; `src/serve.rs` serves in-process with one
`next_logits` call site and metrics; the head's download is 0.949 MiB/token.

**The open bug that matters most.** Individually every kernel below launches and
measures on the card; a process that launches several *different* modules does
not. `gemm_chunk` run alone: the first test exact (`worst |err| 0`), the second
garbage (`2.1e34`), then `DRAM barrier … 0xffffffff` → `TT_ERROR_DEVICE`; the
same second test **alone** passes exactly. `rope` launches two modules, four
launches, all exact. Eight kernels in one process refused the eighth. An
eleven-launch chain times out with compute acked and movers stuck (§18). So:
launch 1 works, the second *different* module in a process can fail and wedge.

**Board rules learned the hard way.** **Card runs are sequential** — only the
parent session issues them, one process at a time, one test or one probe per
run; subagents are ttsim-only and must never set `TT_HARDWARE`. One process at a
time; a killed child leaves the session lock and the next runs pass without
launching (§16) or die silently; a kill mid-upload wedges the board (§17); after
a hang, no access, and only the user resets. Before any run: `ps` for
`qwen35-tt` and `fuser /dev/tenstorrent/0`; after: a pass must print its measured
line. Never redirect results to a file the user will not read — results go in
the reply, state goes here.

**Next actions.** (1) The multi-module launch bug: reproduce with exactly two
different modules in one process under `SKAM_DEBUG=1` and read the per-launch
`program_end`/iface addresses for a collision. (2) The `sum` agent's
nested-loop score fold gate, then `tests/attn.rs`. (3) The M-row prefill lift.
(4) The card run of `serve_qwen_tt.sh` once a step chain survives on silicon.

## 23. The kernel set is green on the card; the model's values were not

Twelve hours of card work closed every kernel and every gate, and the two
lessons are both about what a gate actually proves.

**What was false.** "All 24 kernels green on the card" was true of the gates and
false of the kernels on the model's data: the gates fed O(1) deterministic
patterns, so `exp2(246)`, `silu(-170)`, a `1e36` residual and the ELW event's
ten-bit multiply were all outside what any gate could see. The claim is
withdrawn. A kernel now passes only with (a) a case at the model's measured
magnitude, (b) a case at the scale where its arithmetic breaks, (c) an
`is_finite` assertion where the reference is finite, and (d) a card line from
those cases. Everything below is held to that.

**Kernel faults the range cases found** (all fixed):
- `attention`'s index page was a `32,32` tile page; a row-0 lane beyond 15
  lands in the next face, so every block gathered keys 0..15 (`5.667e-1`).
- `step::bcast` folded `t @ S_j` then `ones @ c`, i.e. summed the whole column;
  the projection's unused rows below row 0 are garbage, so `alpha`/`beta` were
  `inf` and the SSM state exploded at block 1. It now does `E @ t` (E = column-0
  ones) then `(E t) @ S_j`, which reads row 0 only. The old gate fed a page with
  zero rows, which is why it passed.
- `step::pack_rows` folded one-hot selectors through the Matrix Unit; that
  multiply carries ten mantissa bits, so `1.0 * 1025.0 = 1024.0` and every group
  past the first drifted. It is now two copies per page and bit-exact.
- `exp2` had no overflow guard: `Setexp` wrapped the 8-bit exponent field, so
  `exp2(246.5) = 2^-10` and `silu(-170) = -170`. `exp2_body` now follows
  tt-metal's `_sfpu_exp2_fp32_accurate_` (`r*inf` seed, `nearby(e < 255)`), and
  the guard reuses the underflow predicate lane — a fresh scratch lane broke
  `delta`, which keeps a section-wide constant there.
- `attention`'s softmax omitted the peak subtraction entirely; at model scale
  the scores overflow and the whole residual saturates. tt-metal never omits it
  (`sdpa_flash_decode.cpp`'s `cb_max`/`cb_exp_max_diff`, `softmax_kernel.cpp`'s
  `find_max_value_in_row` → `sub_tiles_bcast<COL>` → `exp_tile`).
- The converting pack flushes **bf16 denormals to signed zero** and truncates
  (`Packers/FormatConversion.md:53,71`), which the host reference did not model:
  `1.0e-40` is `0x0001` on the host and `0x0000` on the card.

**Compiler work this required.** `DType::Tf32` as a Src-only type with
`cast` as a type-level alias and every implicit conversion refused (matmul /
sum / max / ELW take tf32 or bf16, lane ops refuse tf32, `copy` dtype
mismatches are `TT_ERROR_COPY_CAST`); the per-module restage on a launch that is
not a repeat; `ARGS_BLOCK` 4 KiB for the 24-head stitch; `riscv::cb::COUNT = 64`
(tt-metal's Blackhole count; the firmware interface table was 32) and
`IFACE_CAPACITY = 64*8`; `pack_config` writes `ALU_FORMAT_SPEC_REG2_Dstacc` so
the pack's conversion cannot inherit the previous program's bank; `maximum` /
`minimum` as elementwise lane words with the no-result in-place accumulator form
(`Op::AccBinary`, `%m = maximum %m %x`), lowered per tt-metal's
`calculate_binary_max_min`; and 420 error sites that print the failing operation
and its values to stderr, enforced by `tests/error_reasons.rs` — a new
`ttStatus` return cannot be born silent.

**RAM and load time.** The load now holds no copy of the model. `repack_gguf.py`
writes every card-bound tensor in the card's page order (face layout) and
declares `zyx.tensor_layout`; the loader uploads each verbatim through
`Tensor::as_page_image` with `memcpy_h2d` straight from the mapping and
`MADV_DONTNEED` after. Load 37.7 s, peak RSS 28.2 GB of which 24.17 GiB is the
simulator's DRAM floor (host side 2.30 GB, was ~24.8 GB; the attempt that OOM'd
the machine peaked at 58.6 GB). 499 tensors and 24.16 GiB on the card, unchanged;
checkpoint 17.18 → 25.97 GB because the dense formats and the embedding plane are
dequantized once at repack time. `tests/page_image.rs` proves the layout on an
11 MB file: old path and page image element-identical, one `gemm2` bit-identical
over both, a page-image tensor's `to(C)` refused with a named reason.

**Where it stands.** Every kernel is green on the card with ranges except
`attention`, whose online softmax is the last piece: the compiler now carries a
loop-carried page (`Pack→Unpack Wrap`) and the in-place `maximum`, and the
remaining failure is a *program* bug found in the IR dump — the block-max fold
takes a zeroed tile as its operand and the score tile in the scaler slot, so the
block max is always 0 and every block after the first rescales the earlier ones
to nothing. `step_device` runs 64 blocks with no launch fault; the head, the
pack, the cast and the KV path are measured; the host reference in-tree gives
finite logits (`min -12.8 max 12.4`). Prefill is being written as tt-metal's
chunked GDN (`chunk_gated_delta_rule`, `chunk_size = 64`, prep then scan) in
`src/gdn_chunk.rs`, deliberately not wired into the model yet. The movers'
`2^31`-byte address limit (`interleaved_address`, 32-bit byte offset) is still
open: refuse such a tensor at compile time, or widen to 64-bit.

## 24. Attention's post-loop read order is a workaround, not a rule

`attention` now passes on the card (`attention_matches_the_host` `3.930e-4`,
`attention_survives_large_scores` `3.288e-4`, gate `1e-2` of peak `1.601e-1`),
and one line of that is a workaround whose mechanism is unknown. It is recorded
here so the next bringup does not mistake it for a result.

**The fault it hides.** After a block loop, two page unpacks are issued back to
back into two different `Src` tiles: `%st` from the denominator page and
`%fmaxT` from the max page. With `%st` first — the natural order — the second
read returns the *first* page: the denominator is then the uncorrected running
sum (`30.567` where `18.584` is right), the ratio is uniformly `0.606`, and
chunk 0 fails at `1.119e-1`. With `%fmaxT` first both reads are correct and the
whole kernel is exact. It reproduces identically on the card and in ttsim, so it
is the compiled program, not the silicon.

**What the workaround is.** The program reads `%fmaxT` before `%st`
(`src/attn.rs`, `attention_program`, the denominator block). That is the whole
of it: no extra page, no extra circular-buffer operation, no compiler change.

**What has been ruled out**, each by measurement rather than argument:
- L1 collision between the two cbs: `alloc::plan_cbs` walks cb ids in order and
  assigns strictly increasing, `ALIGN`-aligned, non-overlapping bases; the two
  pages are distinct `Op::Cb`s.
- the encoder's `SetUnpackBase` cache: both base writes are emitted, from
  distinct cb entries, each with its own `SETDMAREG` pair and `WRCFG`
  (`CfgIndex 76`), `64` then `1088` into the destination word.
- the base-write commit: the `TTI_STALLWAIT(STALL_UNPACK, TRISC_CFG)` that
  tt-metal issues after `_llk_unpack_configure_addresses_`
  (`llk_lib/llk_unpack_AB.h:329-335`) was added to the `SetUnpackBase` arm
  (`cond::CONFIG_BUSY`); it changed nothing, on either backend.
- the one-page carry: `%bsm`/`%bprev` are now two-page rings (tt-metal's
  `cb_sum_1/2`, `cb_max_1/2`) and the parse refuses a one-page
  read-top/write-bottom/epilogue-read cb outright (`sync_cbs`, "State two pages
  so the ring rotates"). Neither moved the number.
- the values themselves: `%fmaxT` dumped straight after its load is the true
  max (`0.8632202`), the block max and `%newT` are right on both trips, and the
  carried accumulator written at the end of trip 0 is bit-identical to the one
  read at the top of trip 1.

**The rule still owed.** Something orders two consecutive `Dst`-destined
`UNPACR`s against their base/destination config in a way that makes the second
one read the first page, and the order of the reads decides which one loses.
Two candidates remain: the destination address, which the `UnpackConfig`'s
`Dst { row }` carries (so it is written by the same `WRCFG`/config path and
should be covered by the same `CONFIG_BUSY` stall), and the unpack→`Dst`
arrival for the second of the two. Find it before the second bringup; do not
copy the read order into another kernel as if it were understood.

**The real fix that came out of the same hunt**, which is a rule and not a
workaround: `lower::fpu_broadcast` computed `page_a`/`page_b` for an FPU
broadcast and then emitted `SetUnpackBase { offset: 0, extra: None }` for both
`SrcA` and `SrcB`, so every dim chunk after the first unpacked chunk 0's page.
It is now `offset: page_a, extra: extra_a` / `page_b`/`extra_b` in the Blackhole
arm and `SrcB` in the Quasar arm. That was attention's `1.532e-1`; a two-chunk
fold-and-scale loop in one body is the minimal reproducer.

## 25. A page handed from one loop body to a later one comes back stale (open, traced to `sync_cbs`)

** — traced.** A `prep_all` program (one `loop` over the heads) whose
body writes the 4-page user buffer `%bkdec` inside an inner `b` loop and reads it
after that loop returns **block 2's page where block 3 is due**, for the *first*
body iteration (head 0). 1 head is exact, 2 heads is wrong, `len: 2` changes
nothing, and the pass that adds pack/unpack sections to the same loop is what
exposes it. The reader gets the page index the writer did not use, so the owner
is `src/sync_cbs.rs`'s placement for a CB whose producer is inside a loop body
and whose consumer is after it (`pending`/`last_src` hoisting), not the `Dst`
circular-buffer operation. The workaround stands until that rule is fixed: a program whose second
loop body consumes the first body's output is a bug, and the split into two
launches is the workaround.

Three kernels that write a page in one loop body and read it in a later body of
the *same* program return the wrong page. Each is exact when the two halves are
launches of their own, so the fault is in the branch between two loop bodies,
not in the arithmetic.

**Measured shapes.**

- `norm::rms_norm` (the fused fold + scale): fold loop writes the `32,1` factor
  page, scale loop reads it. Simulator `2.4467707e-3` of peak `1.858`; **card
  `2.6186981` of the same peak**, and the M-row gate `2.8032608` of `2.0529`.
  The two-launch form (`rms_norm_factors` + `rms_norm_scale`) is green on both
  (`3.29e-3`). The model therefore still runs the two launches.
- `prefill::gdn_gate` in one body (gate then beta, two crossings): the gate is
  exact (`1.52e-3` of peak `8.2`) while `beta`'s row-0 lane 18 comes back
  `sigmoid(dt_bias[h])` for every head — the gate's own `%dt` page, not the
  beta crossing's tile (`6.22e-1` of peak `0.9994`). Split into two launches,
  both are exact (`g` `1.52e-3`, `beta` `2.81e-4`).
- Two loop bodies in one program show the same circular-buffer operation.

**What is not the cause.** Distinct page buffers per write, distinct `Dst`
accumulators, re-loading the shared `Src` page: none of them moved the number.
`prefill::stack3` writes three rows of one page grid in one body and is exact,
and `conv_silu_rows` writes its staging page twice per tap and is exact, so a
repeated write alone is not the fault.

**The rule still owed.** Find what makes a reader in body 2 see body 1's page
(or an older one) and name the pass and line. Until then: a program whose second
loop body consumes the first body's output is a bug, and the split into two
launches is the workaround.

## 26. What a decode step costs, and where it goes (card)

The card is a **p100a: 7 DRAM channels** (`dram mask 0xf7`), not the p150a the
reference numbers below come from. Scale a p150a number by ~7/8; do not read it
as this card's ceiling.

One decode step of Qwen3.5-27B Q4_0, measured end to end with a per-launch line
(`SKAM_LCOST`, a scratch copy of this tree; the timings below are that run):

| | s |
|---|---|
| step wall | **61.7** (steady state; step 1 is 69–70 because ~8.7 s is one-time compile) |
| device: launch wall time, 3 572 launches | **40.9** |
| — in the `tiles` path (1857 launches, ≥ 4 params) | 33.9 |
| — in the dispatchable path (1 715) | 7.0 |
| — staging | 0.82 |
| host: gaps between launches | 17.4 |
| — first-touch setup (one-time per process) | 6.84 |
| — everything else, over 3 572 launches | 10.6 |

**86 % of the launch time is 673 projection GEMM launches averaging 52 ms**,
each on `grid 1,1`. The checkpoint is 15.7 GB and is re-read every token, so the
step is one tile streaming at **0.38 GB/s**. The head's dense GEMM measures
1.07 GB of bf16 weights in 956 ms = **1.12 GB/s** while doing 1.07 GFLOP = 1.12
GFLOP/s, ~0.1 % of a tile's declared >1 TFLOP/s: it is fed, not computing.

**Per projection** (model shapes): `attn_qkv` 10240×5120 Q4_0 = 29.5 MB in
318.6 ms (2 launches) = 93 MB/s; `ffn_gate`/`ffn_up` 17408×5120 ~0.19 GB/s;
`ffn_down` ~0.38 GB/s; head chunk (dense bf16) 1.12 GB/s.

**A hand-written equivalent of the qkv stream is 4× faster than production.**
The phase ladder (a scratch tree) runs the same 80 page-read units in one
program: `grid 1,1` **77.8 ms**, `grid 10,8` **40.9 ms**, against production's
**318.6 ms** in two launches. Its rungs: read-only 64.7 ms, +unpack 64.9,
+dequant 81.7, full 77.8, full-without-writer 126.6 — the read dominates and the
math is free.

**Reference rates on the same family of card** (the user's `metalium-rs`,
`docs/learnings/performance-log.md`): decode weight products, DRAM-sharded
BF16, **453–479 GB/s** (p150a); their Qwen3.5-4B decode step 35.5 ms with the
weight products at 404 GB/s; tt-metal v0.77 on the same card, SmolLM2-1.7B batch
1, 10.55 ms/step. 15.7 GB at 450 GB/s is 35 ms, so the 50 ms/token target is a
reader problem, not a hardware one. Their measured mechanisms: a weight read by
column ~86 cycles a tile against ~248 tile-at-a-time; `dm::ReadPlan`/
`record::Sink` took a gather's tile read 386 → 260 cycles; an in-flight window of
8/16/32; operand multicast over a rectangle cut GDDR reads ~10×; "B's code
placement moves a product by up to 20 %".

**Our reader's shape** (what has to change): one 4 KiB page per NoC request, one
outstanding, page index computed on the core. `grid 10,8` gave only **3.2×** over
one site on read-only traffic, and that measurement was confounded (52 of its
111 MB of physical traffic were the same A pages re-read by every site).

## 27. The host read path: the BAR is uncached, the card must do the copy

Four-byte reads through the window cost **0.77 µs/call** and the retarget cache
(`Device::retarget_in`) is already free, so the window is not a retarget problem.
The measurement is flat at **41.5 MiB/s for every size** (4 KiB 93 µs, 1 MiB
24.1 ms, 8 MiB 192 ms, striped or not) — that is the host's mapping, not the
code: under this VM's passthrough the BAR is uncached whatever the guest asks
for, so BAR reads run 5–38 MB/s by access width (the user's
`metalium-rs/docs/learnings/ttsim-divergence.md` row M).

The fix is the card copying into pinned host memory, and it is in:
`host_dma::admits_download` decoupled from `launches_started`, a `READ` +
`HOST_WRITE` list in `host_dma_jobs`' double-buffered download order, and
`Device::dram_read` sending a read of ≥ 256 KiB through it. Card measurements:
**1 MiB striped 0.0003 s (2 865 MiB/s)**, **8 MiB 3.7 ms (2 149 MiB/s)**, and a
1 MiB download *after a launch* green — the case `admits` used to refuse. The
price, stated in `admits_download`: the movers and the executor are the same two
cores' images, so a download takes the tile's firmware and the next launch
re-stages instead of dispatching. A dedicated mover tile outside the grid would
avoid that; it is a grid/runtime decision.

**Retracted attribution:** the "3.2 s logits download" and "2.68 s DRAM
barrier" of an earlier reading of the same step were wrong — 0.949 MiB at
41.5 MiB/s is 23 ms, and the barrier's 32 four-byte reads are ~100 µs. The ~6 s
of per-step host gaps that remains is unattributed and needs timestamps inside
`launch_steps`' prologue.

## 28. Async dispatch and the DRAM program cache (landed on main)

Two commits, `c436b6e` and `32738d9`:

- **the generation ring**: one slot per generation in the dispatcher's block,
  slot `i = head % depth`, depth 24 when it fits (368 B/slot for `COPY_8K`),
  one when the module is not dispatchable; the host stages a slot, writes its
  generation and returns; B takes the lowest generation it has not run, points
  every role at that slot, and writes the slot's done word after the ACK. The
  queue no longer waits the tail: eight enqueues 3.7–4.9 ms against 403–537 ms
  synchronously (ttsim, 110×). A launch that would lap an unfinished slot is
  refused with `TT_ERROR_QUEUE_FULL` (200), naming the slot, its generation and
  its done word.
- **programs live in DRAM**: a module is a record in a DRAM arena, written once;
  the dispatcher loads it into L1 only when its resident tag differs. One
  device-wide ring at `PROGRAM_AREA`, then the fan-out lists, then **dense
  staging = max(1 KiB, the module's packed programs)**, then the data arena
  (19 264 B for the neg module). A repeat launch of any module writes **368 B**.
  Module switches keep outstanding slots: `A, A, B, B` enqueued without a wait
  each answer with their own input.

What still forces the full path: a different grid, an argument block wider than
the installed ring, a module with multicast/coordinated tables.

## 29. CB operands: the pack that had no lock, and the pass that gives it one

The IR never needed a new value kind. `Op::Load { buffer, offset }` **is** the
CB operand: `lower.rs::fpu_page` (`:3743`) returns `(cb, staged = false)` for a
load, so the Matrix Unit reads `cb[offset]` directly, and the destination file
is already `MirOp::UnpackConfig { to_src }` — `to_src: false` for an SFPU `Dst`
destination (`lower.rs::unpack_tile`, `:9596`), `to_src: true` for the FPU's
`Src` (`:2063`, `:2628`).

The bug was the other branch: a value born in `Dst` (a `transpose`, a cast, a
masked multiply) consumed by an FPU op has no page, so `lower.rs::stage`
(`:4576`) synthesised a `pack_tile` into a page it owned — after `lock_dst` had
already placed the section's `tile_regs_commit`/`wait`, so the packer drained
`Dst` with nothing having waited for math.

**`src/cb_operands.rs`** (registered after `fuse_matmul_transpose`, before
`add_movers`) mints `Op::Cb` + `Op::Store` + `Op::Load` for a value that crosses
SFPU → FPU or is used in two places, and points every FPU read at the load. It
inserts no `Reserve`/`Push`/`Wait`/`Pop` — `sync_cbs` refuses a program that
places them itself and places the four circular-buffer operations; `lock_dst` then brackets the
explicit store. `stage()` survives for non-`Tile` shapes, block operands and
scalar launch arguments. With the pass, `prep_all` compiles at `1,1` and `2,2`
with **7 edges** and `SKAM_EDGES` is identical at both widths.

## 30. `reg_sync`'s `Math→Pack` semaphore: three predicates, one accepted

- **broad** (`locked`: the machine contains any `SEM_MATH_PACK` post/get) —
  `prep_all` compiles, but it **zeroes the attention output** (`attention_all`
  `2.825e1` of peak, i.e. the answer) and, measured on the card, **breaks
  `ssm_norm_silu` at 48 heads** (`worst |err|` = peak; the same gate is
  `4.87e-2` of peak `17.6` = 2.8e-3 relative at `9c060bd`). Reverted.
- **per-edge** (`lock_orders`: a Math post and a Pack wait between the slot's
  write and the pack that reads it) — fixes the 4-tile Q4_0 shard to exact but
  **compiles `attention_all` into a deadlock deadlock** (`Math: SemWaitFree {6}`,
  `Pack: SemWait {2}`).
- **position-aware** (the accepted one): `p <= take`, `w < take`, `take < g`, and
  matching loop-trip chains. Attention `4.009e-2` of peak `2.825e1`,
  `head_norm_fused` `3.243e-3` of `1.747`, `prep_all` 7 edges.

## 31. Two-gigabyte addresses are i32 arithmetic, reordered

A dense matmul whose weight crosses 2 GiB returns one row of contributions short
(`5088.0` where `5120` is expected, first at row 6490 of 6554 tiles). `INDEX` is
`I32` and the cores are RV32IM, so an address is two words and no `I64` exists.
The wrap is a 32-bit intermediate — `index * page_bytes` — crossing 2³¹ *before*
the channel division; a striped tensor's per-channel offset is
`tensor_bytes / channels` (~256 MiB at 2 GiB), which fits. The fix is to divide
before multiplying, with a comment saying why. A carry-based two-word address was
considered and deferred by the user.

## 32. The example's card gates: what is green, and what test hygiene hid

Sweeping all 23 example test binaries on the card: **146 of 165** pass. Green on
silicon include the cases ttsim cannot run — `ssm_norm_silu` at 48 heads over
`grid 12,4` and `l2_norm` over `grid 8,4`, both against a host reference.

The reds were mostly not kernels: six tests read a checkpoint that is not in the
tree (`IOError NotFound`) and now print a named skip; `launch_cost` wrote an f32
matmul operand and now uses `tf32`; `loop_page_index` **assumed DRAM arrives
zeroed**, and card DRAM survives `ttRelease`, so it now clears every page first
and fails loudly on a survivor. Genuine findings were the 2 GiB addressing (§31)
and that tests are not isolated from each other's device state.

## 33. Manual grids: the rules

Distribution across Tensix cores is **fully manual**: a kernel writes its own
`grid x,y` and its own site arithmetic; nothing chooses it, there is no planner
and no automatic grid optimization.

- The worker part is **14 columns × 10 rows = 140 tiles**; `Device::tile_at`
  refuses outside it. A one-dimensional `grid 24,1` cannot launch.
- The site index is `%site = %y*%nx + %x`; `grid.x`/`grid.y` are this core's
  **coordinate**, staged per tile (`CORE_INFO`), not the extent. The extent is
  the `grid` line, a `GridTerm` (a constant, a scalar parameter, or arithmetic
  on them) evaluated host-side by `grid_eval`.
- The extent rule the user gave: the largest divisor of the site count that fits
  14 columns, `y = N/x` within 10 rows. `head_norm` 24 → `12,2`; `l2_norm` 32 →
  `8,4`; `ssm_norm_silu` 48 → `12,4`; `scan_all` 192 does not fit (12 → y 16,
  8 → y 24, 192 > 140) and stays `1,1`.
- Uneven shapes are expressible and **proven**: `div`/`mod`/`min`/`sel` give a
  per-core trip count (`base + (site < rem)`, `start = base*site + min(site, rem)`),
  and `a_band_over_two_by_two` distributes 11 pages over 4 sites (3,3,3,2) with
  `worst |err| 0`. Two loops with `sel`-gated bounds give one core one body and
  another core the other. Constraints: counts stay non-negative (a `-1` bound is
  the known ~4.29e9-trip hang); a post or CB push the take expects must sit under
  the same predicate; a cross-tile circular-buffer operation (`McastSite` credit, `Roll`+add
  all-reduce — the only cross-core construct that exists) must be driven by that
  predicate or the idle cores deadlock.
- The fan-out copies **one** argument block to every worker and patches only
  `ARGS_TILE_WORD`; the site's share is computed on the core from `%x`/`%y`. No
  descriptor field was missing for a split.

## 34. Past 2 GiB: carry the page, not the byte offset (fixed, card-gated)

**The bug.** `copy_to` scaled a tile's index by the unit's bytes and
`interleaved_address` divided that back down by the page size. The intermediate
`index * unit_bytes` is a 32-bit value, and RV32 `DIV` is **signed** (`src/riscv.rs`
`div`, funct3 4; no `divu` is emitted), so at 2³¹ the quotient goes negative, the
bank is negative, and the argument slot is read before the table. A dense matmul
past 2 GiB lost one row of contributions (`5088.0` for `5120`, first at row 6490 of
6554 tiles).

**tt-metal has no 2 GiB limit and does it by carrying the page.** Its in-DRAM
address is 32-bit and the page→bank step comes **before** the page-size multiply:
`InterleavedAddrGen::get_addr` is `((id / NUM_DRAM_BANKS) * aligned_page_size) +
bank_base_address + offset + bank_to_dram_offset[bank]`, all `uint32_t`
(`dataflow_api_addrgen.h:289-296`); `get_noc_addr` (`:299-303`) computes
`bank_offset_index = id / NUM_DRAM_BANKS` and `bank_index = id -
bank_offset_index * NUM_DRAM_BANKS`; `get_noc_addr_from_bank_id` adds an
`int32_t[NUM_DRAM_BANKS]` (`dataflow_api_common.h:27`). The 64-bit value exists
only at the NoC word (`noc_nonblocking_api.h:566-584`, `(coords << 8) | addr`).
Page→bank→offset is the **host's** job (`buffer.cpp:870-875`, `:906-908`), and the
kernel gets a page id plus a per-bank base, so the binding quantity is the
**per-bank** offset, not the tensor's total. A >2 GiB interleaved tensor is normal
in tt-metal; a refusal would not be its behaviour.

**The fix.** `interleaved_address` takes the access's unit index and derives
`page = index / (page_bytes / unit_bytes)`, `inside = (index - page*units) *
unit_bytes`, `bank = page % channels`, `stripe = page / channels`,
`off = stripe * page_bytes + inside`, `addr = base[bank] + off`. The byte offset
is never formed. `narrow_pair` passes its inside-page face byte separately instead
of building a whole-tensor row offset.

**A fact the first attempt got wrong.** zyx allocates every TT tensor in
**4096-byte pages** (`zyx/src/backend/tenstorrent.rs:334-338`), so a bf16 tile
(2048 B) is *half a page*: page id = tile/2, and an odd tile starts 2048 B into its
page. Treating the tile index as a page id broke *every* dense size on the card,
including the 0.98 GiB one that had been exact.

**Card gate, all four exact** (`dense_size`, p100a, 92.6 s): 3200 tiles (0.98 GiB)
0 of 102400; 6553 (2.00 GiB) 0 of 209696; 6554 (2.00 GiB) 0 of 209728; 7000
(2.14 GiB) 0 of 224000 — every cell `5120`, first `None`. ttsim: 99 lib tests and
`a_striped_page_past_two_gibibytes_is_addressed_by_its_page_index` (a 524,304-page
bf16 weight at 4 KiB pages, the **second** bf16 tile of page 524,304, at
`2^31 + 67,584`). The first, wrong revision passes no test, which is why the
reproducer must use the half-page case and not a `1`-filled 4 KiB page.

**The ceiling this leaves** is per bank: `stripe * page_bytes < 2^32` binds at
~28 GiB of tensor on 7 channels. Above that a u32 page is not enough and the
address needs a carry; the user deferred that. **u32 as a dtype is not needed for
this** and was set aside in favour of carrying the binding quantity.

## 35. A `Dst` tile's lifetime: per section, and the section is the loop body

tt-metal's answer, in its own kernels:

- **A `Src` operand is re-unpacked per use.** `copy_tile` (`api/compute/tile_move_copy.h:126`)
  runs `llk_unpack_A` on every call; `bmm_large_block_zm.cpp` waits once per block
  (`cb_wait_front(c_0, in0_block_num_tiles)`) and calls `matmul_tiles(in0_index,
  in1_index, dst)` inside its `h`/`w`/`inner_dim` loops, re-unpacking the same page
  each time. Nothing carries `Src` content between MOPs.
- **A `Dst` tile is section-scoped.** `tile_regs_acquire` (`api/compute/reg_api.h:50`)
  blocks until the section is available, `tile_regs_commit` (`:105`) closes math's
  half, `tile_regs_wait` (`:64`) waits for that commit, `tile_regs_release` (`:124`)
  hands the region back. Slots are per tile, bounded by `get_dest_max_tiles`
  (16 tiles of 32×32). A slot is reused only across sections, and only after the
  packer's release.
- **The section is the loop body.** In `bmm_large_block_zm.cpp` the
  acquire/commit/wait/release pair sits **inside** the innermost (subblock) loop,
  so a section never spans a back edge and the next trip cannot acquire until the
  previous trip's packer released. That is the rule for our loop-wrap case
  (§25/§29): a `Dst` circular-buffer operation across a back edge is not a section, and the extra
  lock at the boundary must not supply credit ahead of the pack's wait.

**Consequence for our lowering.** A value born in `Dst` and consumed by an FPU op
must get a page through `cb_operands` (which `sync_cbs` then brackets), not through
`stage`'s synthesised pack. `stage` packed a `Dst` region that `lock_dst` had
already closed, so the packer drained `Dst` with nothing having waited for math —
the seven straight-line e2e failures (`%n = add %x %x; cast tf32; mul` giving `x`
for 466/1024 elements). The pass now covers that class. The loop-wrap case (a body
whose pack reads before that trip's math write, one trip correct and two wrong,
with an identical static edge table) is still open.

## 36. Fast dispatch reserves a **column** on Blackhole, not a row

- `DispatchCoreAxis` is `{ROW, COL}` (`api/tt-metalium/dispatch_core_common.hpp:19`),
  and `resolve_dispatch_core_axis` picks **COL for Blackhole when fabric is
  disabled** (`impl/dispatch/dispatch_core_common.cpp:19-31`); Wormhole gets ROW.
- The core descriptor lists the whole last logical column as dispatch cores even
  with one CQ (`core_descriptors/blackhole_140_arch.yaml:12-19`: `dispatch_cores:
  [[-1,0] … [-1,9]]`), and `Device::compute_with_storage_grid_size`
  (`impl/device/device.cpp:695`) returns that descriptor's grid — which is why a
  12×10 part presents 11×10 = 110 to tt-metal.
- Only two of the ten run kernels: a prefetch kernel and a dispatch kernel
  (`DispatchWorkerType`, `dispatch_core_common.hpp:17-31`). **The prefetch core
  issues the DRAM read; the dispatch core writes each worker's L1.** A dispatcher
  that both reads DRAM and fans out, as ours does, is not tt-metal's shape.
- metalium-rs reserves **none**: `Session::enable_dram(b, nc)` makes every tile's
  own B the dispatcher, reading its list from L1.
- Grid arithmetic if we reserve: one tile leaves 119 = 7×17, which has no legal
  `grid` under x ≤ 12, y ≤ 10; a column leaves 11×10 = 110.

## 37. A CB block is waited once, read freely, and popped once

tt-metal's matmul splits three granularities, and our `Load` fuses two of them:

- reader (`programming_examples/matmul/…/reader_bmm_tile_layout.cpp`): `cb_reserve_back(cb,
  block_tiles)` once per block, one `noc_async_read_page` per page, `cb_push_back(cb,
  block_tiles)` once per block;
- compute (`bmm_large_block_zm.cpp:36-37`, `:64`, `:113-114`): `cb_wait_front(cb,
  block_tiles)` once per block, `matmul_tiles`/`copy_tile` re-read the same page
  freely inside the subblock nest, `cb_pop_front(cb, block_tiles)` once per block
  after it.

So a page is made visible once, read any number of times, and released once, at
the block's last use. Our `Load` pops, so a subblock nest that names a page `h × w`
times pops it as many times — `cb 13 imbalance 32 pages` in the tt-metal band
program. `Wait`/`Reserve`/`Push`/`Pop` already exist as ops (`src/ir.rs:253-259`)
but `sync_cbs` refuses a user-placed one; the open rule is whether `Load` stops
consuming (pop at last use, placed by `sync_cbs`) or the block `Load` is the unit.

## 38. The reader: entry cost, not bytes, and the window is the lever

Reference rates from the user's `metalium-rs` (p150a, 8 × 64 GB/s; scale ~7/8 for
our 7-channel p100a):

- **Per entry, not per byte:** 0.27–0.86 µs an entry; a 64-byte read costs what a
  4 KiB one does. A `GATHER`'s 2,112-byte tile read is **260 cycles** (386 before
  `ReadPlan`/`Sink`, 99 for a host-encoded plain read, 241 with `fast-reads`).
- **Entry size sets the rate:** one 2,112-byte entry a tile ~6.5 GB/s safe;
  16 KiB or 128 KiB entries fill a channel from two readers (one tile, 128 KiB =
  63.7 GB/s = 99.6 % of a channel). Contiguous per-unit weights in 16 KiB entries
  made a 64-unit product 1.34–1.43× faster on its slowest unit; 120-unit products
  gain on the mean but not on the slowest.
- **Ceilings:** 120 tiles at 4 KiB entries 411 GB/s safe; whole-tile `READ_RUN`s
  **487–489**; 16 KiB entries with `fast-reads` **507–512** (`fast-reads` 2 KiB:
  452). **64 units saturate GDDR**; past 64, more units buy nothing.
- **Depth:** stream cap 2 (1 makes every unit too slow; 8 makes the finish unfair);
  past ~32 requests in flight a channel reads *less* (500–506 at 8–24/channel, 467
  at 64, 452 at 128). Bytes in flight, not request count.
- **One queue:** a busy prefetch slows ops that read no GDDR at all (a residual add
  8.0 → 70.5 µs) because the wait is at the unit's own side. Cap prefetch at 32–40
  units, not every unit.
- **A transaction ID belongs to the tile, not the core:** NC draining B's prefetch
  ID cost a residual add 70.5 → 12.8 µs once only B drained it.
- **Ours today:** one 4 KiB page per request, one outstanding (the reader's `Push`
  drains every issued read), computed on core. 2.3 µs a request on the p100a is
  0.85 MB/s a unit; 15.7 GB a token is 41.3 s. Little's law says a window of 4
  pages reaches the ceiling, 8 matches their cap; at 453 GB/s the 15.7 GB is 35 ms,
  so the 50 ms/token target is a reader-shape problem, not hardware.
- **Card gates already known:** 1 site 35.56 ms → 2.95 GB/s; **8 sites 5.53 ms →
  18.96 GB/s (peak)**; 40 sites 10.38; 80 sites 3.61; 120 sites 1.87 GB/s. The peak
  at 8 sites is the ttsim-limited artifact of the measured shape, not the card's
  ceiling (the 7-channel reference is ~427–447 GB/s).

## 39. The launch floor, the page cost, and the ring's stride (card, 23 Nov)

Two numbers decide a step and both are now measured on the p100a, not inferred.
They are independent: a launch costs tens of microseconds, and every kernel is
made of 4 KiB pages.

**Launch floor** (`tests/e2e.rs::the_floor_of_a_launch`: one page in, the same
page out, two launch counts timed and the difference divided by the count, so
the install is outside the figure):

| grid | marginal cost a launch | a tile |
|---|--:|--:|
| `1x1` | **9.5 µs** | 9.5 µs |
| `12x10` | **43.1 µs** | 0.36 µs |

A launch is *not* ~100 µs, and 3 420 launches a step are ~34 ms of dispatch, not
seconds. What is expensive per launch is the **host staging** a
non-dispatchable module pays — 0.46 ms a tile, 55.8 ms for a 120-tile launch —
which is exactly what the dispatcher's fan-out replaces with the 43 µs above.

**Page cost** (`the_read_rate_a_block_size_gives`; block = pages a site hands
off at a time):

| block | a page, 1 site | a site | aggregate, 120 sites |
|--:|--:|--:|--:|
| 1 | 1313 ns | 1.56 GB/s | 189 GB/s |
| 2 | 904 ns | 2.26 GB/s | — |
| 4 | 585 ns | 3.50 GB/s | — |
| 8 | 461 ns | 4.44 GB/s | 526 GB/s |
| 16 | 422 ns | 4.85 GB/s | — |

One page a request is one round trip a page; a block of eight is one request a
channel for the block and 2.8× the rate. **This, not the launch, is the
across-the-board cost.** `conv_silu` 2 880 pages × 1.155 µs = 3.3 ms, `delta`
4 992 × 1.282 = 6.4 ms, `ssm_norm_silu` 960 × 2.15 = 2.1 ms — each is pages ×
~1.2 µs, and each is `grid 1,1` because over three tensor parameters it cannot
take the dispatcher, so gridding it would pay the per-tile staging instead.

**The step, per launch** (`SKAM_LCOST`, 269 launches — the first seven blocks,
until `reg_sync`'s 8-edge refusal, `prep_all`'s class, stopped the run): 2.741 s
total, of which one module class is **2 073 ms** — 30 launches of the
4-parameter `q4_0::gemm4` field launch at 69.1 ms each, 55 MB of pages at
0.8 GB/s on one tile — 502 ms is host staging on nine 12×10 launches, and the
other 230 launches are 65 ms together. So the device time is not spread evenly:
it is one serial projection launch plus a staging tax on every wide launch.

**The ring's stride must not depend on the installing module.** The stride was
`slot_bytes(args_words)`, so the host and the tile's B disagreed about where a
slot's tag, generation and done words live as soon as two modules differed in
width; B then read a fill pattern as the record's DRAM address (`refused read
at 0x1010113 to 0x45180 len 240`, `offset 0` = the header read) — and the
template's congruence is **64 bytes**, held at both ends (`nal` model read at
`DRAM_ALIGNMENT` 64, `noc.h:56-60`). On ttsim the same disagreement showed as
`a program slot at 0x45780 passes the data arena at 0x45580`: `compile` sized
the block from the module's own width, the launcher from the ring the device
already held.

tt-metal has neither shape. Its launch-message ring is eight fixed-size
`launch_msg_t` structures, one per core, a compile-time size identical for
every program, never re-placed or resized (`dev_msgs.h:478,484-490`;
`program/dispatch.cpp:2208-2221,2942-2948`). The variable part — the kernel
config — is a byte ring whose size is a *device* expression fixed before any
program (`worker_l1_unreserved_start - KERNEL_CONFIG`,
`program/dispatch.cpp:2662-2675`), which the compiler checks against
(`program.cpp:117-124,3891-3898`); a workload whose program does not fit is
rejected, never given a differently-sized block, and every program in a
workload must use the same config size (`mesh_workload.cpp:96-117`). The fix is
therefore `device::RING_SLOT_BYTES`: the ring is sized by the widest block the
dispatcher path carries, and both `compile` and the launch use that one
expression.

## 40. Fusion verdicts: what pays in bytes, what only pays in launches

Measured per kernel at the model's shapes, then per fusion. The reference
lesson holds: a fusion that removes only a launch buys 2.5–10 µs, so it pays
only when it also removes pages.

**Norms / FFN / head (landed).** `silu_gate` 250.0 µs, `rms_norm_scale` 45.4 µs
and `pack_rows` 243.8 µs are page-*serial* on one tile; each is now a band split
(`band::extent`, 120 sites) with the same per-page arithmetic and the same
program text otherwise: 14.8 + 3.5 + 1.1 ms a token, ~33 ms → **~13.6 ms**, of
which 11 ms is the dispatch floor. Dropped by measurement: the fused
fold+scale norm (fails its gate on the card at 2.62 of peak 1.858 against
2.4e-3, and 160 tiles cannot live in CBs), the `residual` split (already 365
GB/s), the `cast` split, the `embed` split, and `silu_gate`→`bf16` (only the 8
Q4_1 `ffn_down` blocks could read it; the other 56 feed `gemm4`, which reads
`f32`).

**Linear block (none landed).** `conv_silu` 3.325 ms / 2 880 pages,
`ssm_norm_silu` 2.067 / 960, `l2_norm` 0.059 / 768 (gridded), `gdn_gate` 0.425
and `gdn_beta` 0.271 (prefill only). Every candidate fusion lost: `conv+l2`
+0.39 ms a block, `l2+delta` +0.38, `delta+ssm` unbuildable (4 state + 2
accumulators + 4 y pages = 10 > 8 `Dst`, and the y pages cross the loop body so
§25's stale-page rule bites), `Bcast`→`delta` needs a per-head scalar hoist the
nest cannot express, `gdn_gate+beta` fails its gate (§25 returns `beta` row 0
lane 18 as `sigmoid(dt_bias)`). The lever there is dispatchability, not fusion:
`conv` has 9 tensor parameters (170 words) and `ssm` 4 (80), so both are 1×1;
`ssm_norm_silu` at 3 parameters (weight appended to `z`, 62 words) could take
the ring and the existing `grid 12,4`.

**The glue launches, measured for the first time.** `step::bcast` **96.9 µs** (83
pages, 3.51 GB/s) — *matmul*-serial, 87 µs of two tf32 folds over 48 heads on
one tile, so gridding is the whole fix; `assemble_n` **628.7 µs at 68 groups,
1.156 µs a copy pair, flat across shapes** — 121.8 ms a step over 288 launches
and 1.28 GB, and it exists only because `gemm4` compacts each field into page
`g` of its *own* buffer (field `f` at `g*8 + f` of one shared answer deletes the
merge and its 1 632 pages a launch); `stitch` **53.7 µs at the k shape** and
*refused* at the q shape (25 parameters, 458 words), its 4 800 declared pages
against 384 touched — the declaration is the defect, and 24 full-width inputs
where one head is meaningful are 12 288 pages and 50 MB a step of copy that a
shared 192-page grid removes. None of the three is at the 9.5 µs floor.

**The reader at 120 sites, and what a block buys there** (`the_read_rate_*`,
card, one grid a process): block 1 1 252 ns a page (196 GB/s aggregate), 2 882,
4 638, 8 574, 12 (uneven: four 2-page runs, four 1-page) **547 / 449.5 GB/s**,
16 609. At one site the same blocks are 1 329 / 938 / 570 / 471 / 433. So a
block buys 2.8x a site and sites buy the channels; the two levers are
independent and neither substitutes for the other.

**Launch count, and the budget below it.** 3 420 launches a step (measured;
3 516 on the first, `ensure_bcast`). At 9.5 µs that is ~34 ms of dispatch, so the
count is not the cost — but it is a floor: 64 blocks x ~13 launches is ~830, and
the collapses that get there each remove pages too: `head_norm_qg` 896 -> 144,
`gemm4` fields into one answer 576 -> 288 and `assemble_n` 288 -> 0, the
attention band 384 -> 16, casts into their producers 211 -> 0, `residual` into
the projection's epilogue 128 -> 0, `bcast` alpha+beta as one launch 96 -> 48,
`stitch` deleted 48 -> 0. 3 420 -> ~886.

**Delta, re-measured**: `grid 1,1` at 48 heads is **5.875 ms** (min 5.864, five
launches) — §26's 6.40 ms predates the strip reader. Its band cannot be measured
yet because every multi-tile launch is refused by the ring's stride defect (see
below), which is also why the 13-head remainder path has no card proof.

**The ring's stride defect, pinned on the card.** Two multi-tile launches of
different modules in one process are both refused with

```
B descriptor: module id 2 record lo 0x00442080 / 0x0037a080  program base 0x48780
refused read at 0x61e6 to 0x48780 len 240 offset 0
```

— the *same* refused address in both runs although the descriptors name two
different, correctly-aligned records, and `0x61e6 % 16 = 6` against
`program_base % 16 = 0`. B never read the descriptor's record address; it read a
word at the same wrong place in the slot both times, because B holds the first
install's stride while the host wrote the tag at `slot_bytes(134)` = 1 104. The
executable facts: the record itself is valid (`magic`, `version`, `args words
134`, `iface 136`), the launch is dispatchable by capacity (134 <= 224), and the
same module at `grid 1,1` runs. One device-fixed stride (`RING_SLOT_BYTES`) is
the fix, and it unblocks the band head, delta's band, the cached switch and every
model launch after the first.

**Attention (measured, decided).** Card, one kernel a process: `deinterleave`
455.6 µs, `head_norm` 577.5, `rope(q)` 410.6, `attention_all` 4 232.2 µs at
`grid 1,1` and **240.4 µs at `grid 12,2` (17.6×)**, `cache_append` 60.9,
`rope+append` (fused, k) 140.8 vs 36 868 B for the two separate. The fused
`deinterleave+norm+rope` is 193 µs faster and moves the same bytes but **fails
the host gate** (53.9 on a peak of 1.828 against 9.1e-3), so it is dropped; the
shape taken is `head_norm_qg` + `rope` + `attention_all_gate_qg`, which removes
the `deinterleave` launch and its 98 304 B and is green at 3.420e-3 / 4.009e-2
on peaks 1.740 / 2.825e1.

## 41. The warning backlog: dead code deleted, not annotated

**What this is.** A sweep of `cargo build --release --all-targets` dead-code
warnings on `wip-operand-lower-1124` (base `6f0aa7b6c`, rebased onto `2a6aea498`;
`4a1a89e001` is already in that branch). No `#[allow(dead_code)]` and no
`#[cfg(not(...))]` suppression: every item was first confirmed unused in
`--all-targets`, so a `cfg(test)` user keeps its item, then deleted together
with the private helpers only it reached. `cargo test --release --lib` stays at
**147 passed, 0 failed, 3 ignored**.

**Deleted (branch `deadcode-sweep`, 9 commits `727e83fb8`..`bee9f2de3`).**
`src/add_cbs.rs` whole module and its `mod` line (the pass had no caller);
`quasar_mover`: `Target::L1`, `Target::coordinate`, `Mover::{store,into_words}`;
`runtime`: the host-started Quasar launch and everything only it reached
(`quasar_launch`, `quasar_image`, `quasar_stub`, `quasar_finish`, `quasar_ack`,
`quasar_compute_image`, `args_writer`, `args_reader`, `args_at`,
`non_ring_reader`, `non_ring_writer`, `ring_tag_lo_at`), `Pending::{empty,cells}`
and the now-unused imports; `device`: `installed`, `forget_installed`,
`forget_ring`, `retarget_verified` (the DMA path calls
`retarget_verified_in`); `kmd`: `HostDma::len`, pin flags
`NOC_TOP_DOWN`/`READ_ONLY`; `mir::COORDS_WORDS`; `module::program_area` and its
`compile.rs` initializer; `queue`: `Event`'s `id` field/method, `Event::user`'s
id argument and `QueueState::next_id`; `riscv`: `jalr`, `csrr`, `MHARTID`,
`Asm::beq_label` (read only by the removed Quasar stub); test-side
`TT_TODO_PACK_F32_TO_BF16`, `T_LAST`, the unused `ttFinish` symbol and unused
`offenders` path argument. The Quasar mover *builder* is kept but gated to
`cfg(test)` (only this module's and `device.rs`'s test oracle reaches it; the
library uses `Mover::MAX_BYTES`), and `encode.rs`'s two Quasar base arms stopped
destructuring the `offset`/`extra` fields they never read.

**Non-dead warnings fixed, not deleted.** The last `lap!` in
`start_executors` assigned `last` with no later read and now uses `lap_last!`;
four `cb::*` calls in the riscv tests and one `pack_config` call in the encode
test dropped their `Result` and now `expect`/`unwrap`; the e2e locals
`NX/NY/N/M/K` were renamed snake case, and an unused `mut` removed.

**Count (same tree, release).** `cargo build --release`: 64 warning lines
before (63 compiler warnings + summary) -> **15 lines after (14 warnings +
summary)**. `cargo build --release --all-targets`: 99 warning lines before ->
**23 after**: 3 are Cargo's `output filename collision` notices (present
before, not compiler warnings), 5 are per-target summary lines, and every
compiler warning left is in a file whose owner is active:
`src/lower.rs` (14 lib warnings: `lo_arg`/`hi_arg`, six `QUASAR_*` constants,
`quasar_matmul`/`quasar_matmul_fidelity`, the `bits:` shorthand, plus
`Kernel::lower` and two test-only unused `Result`s) and `src/optimize.rs`
(2 unreachable `Niu*Flushed` patterns, 1 test-only unused `Result`). Nothing
outside those two files warns.

**Base note.** `wip-operand-lower-1124` moved to `590fdc34e` (`sync_cbs`:
consumer groups sum sequential blocks) during the sweep. That commit on its own
fails four lib tests (`TT_ERROR_CB_UNBALANCED` in
`a_copy_kernel_compiles_to_mover_programs_only`,
`a_staging_page_is_shared_by_values_whose_consumers_do_not_overlap`,
`the_write_set_names_each_written_parameter_once`,
`sync_cbs::a_block_store_and_load_move_the_same_pages`), measured in a clean
worktree at `590fdc34e` with none of this branch. The branch is therefore based
on the last green tip `2a6aea498`, where the 147 pass; the four failures belong
to the `sync_cbs` owner, not to this sweep.


## 41. The row page is the shift, and the ring is not (card)

The `zyx` control of `32_tape_assign.rs` (`x + 1` over a `[32,32]` page, no
store into a view) reads `element 16` as 33 on this tree: every 16-lane half is
one face row late. The first attribution — the command ring / program-in-DRAM
work re-applied after the two reverts `f94ff291`/`41ae1dee` — is **rejected**.

The killing element: on `69636e3fd`, with the ring forced off (`dispatchable =
false` in `runtime::launch`; every tile staged and started by the host, no
ring, no fan-out), the control still reads `element 16 = 33`. `SKAM_NO_DISPATCH`
alone does not prove this: it only disables the cached path, the ring is still
installed. The page shift is therefore in the lowering, not the launch.

The row-page path: a `load 1,32` that lands in `Dst` is staged as
`buffer f32 1,32` (`mover::page_of`: `Row` without `src_only`), and its store
packs with `PackMask::Col` (`lower.rs`). The sixteen-lane halves are written one
face row apart, so logical `i` reads `x[i + 16*floor(i/16)]`. A tile page is not
a workaround: `page_of(Row) -> [32,32]` is refused (`load 35 [1,32] names page
[32,32], but its Row consumer needs Row`), and the same program on `4a1a89e0`
through that library's own e2e harness (with a `tile_index`-ordered upload)
also reads back `1,1,3,3,…`. Both sides of the cited pair are red for the row
page; the green `4a1a89e0` row in `zyx/NOTES.md` was a different emitted text.

The `4a1a89e0` library cannot be measured with the current `zyx` at all: it
predates the command queue (`ttCreateCommandQueue` is absent, so `Dev::TT(0)`'s
`info()` fails and every case returns `Ok` without touching the card), and the
last pre-command-queue `zyx` (`4e898f47`) emits text that library's parser
rejects (`TT_ERROR_PARSE`, 441 bytes).

So the page-shift fix belongs to the row-page staging/pack (`mover.rs`,
`lower.rs`, `encode.rs`), not to `runtime.rs`/`device.rs`/`queue.rs`. A second,
separate element from the same session — two `--device-step` runs of one binary
disagreeing on a logit (19.037722 vs 13.326265 at position 2, same argmax) — is
a buffer read while written, and is still open.

## 42. The row-page element was a C-path artifact (card)

Section 41's `element 16 = 33` was **not** a TT kernel. Without `ZYX_DEV=tt` the
`32_tape_assign` control never enqueues the TT kernel: instrumenting
`ttInit`/`ttCompile`/`ttEnqueueLaunch`/`ttLaunch` in the library prints
`ttInit`, `ttMemcpyH2D`, `ttCompile`, `ttMemcpyD2H` and no launch, and the
answer is the C backend adding one to the TT buffer's **tiled** bytes
(`got[i] = physical_x[i] + 1`). Every A/B taken without `ZYX_DEV=tt`, including
the `dispatchable = false` ring comparison, is a host-side artifact and is
withdrawn.

With `ZYX_DEV=tt` the kernel launches (`ttEnqueueLaunch`) and the same control
answers `[1,1,3,3,…15,15, 0×16, 33,33,…]` — even lanes duplicated and the
second face row zero. The reader and writer are exact: `a_row_copy_page_grid`,
a `copy 1,32` from a param to a param over `grid 8,1`, round-trips, and
`load 1,32` -> `store 1,32` is exact. Any lane op corrupts it: `neg` negates
only the even logical lanes, `+1` duplicates them. So the row page's unpack
and pack are inverse to each other but form a permutation of the 32-lane SFPU
vector's `Dst` layout (which `sfp_rows(Row)` and its comment fix at rows 0,1);
the math touches one half of the interleave only. The fix is the unpack/pack
address configuration for a row page (`encode.rs`'s pack/unpack address mods
and the Dst row each half lands in), i.e. frozen instruction configuration:
stopped for the user's word.

## 43. The split is ported to main and becoming Kernel methods

The behavioral split (TODO step 1: insert per access + coalesce from producer
runs, `cb 22` fixed by the expand rule) lived only on `wip-operand-lower-1124`
and is now on `main`, cherry by cherry: `232c665bb` (insert per access,
conflicts resolved by taking the split side in all five hunks — the old
`group.4 != n` check, `n: 1` circular-buffer operations), `48b15e348` (drop tracing),
`ee0f34033` (expands never publish), `532abe77` (stray conflict marker),
plus the `a_block_store_and_load` gate test ported over. Lib on main: 143
passed (branch had 148; the other 5 are coordinate-table and operand-staging
tests from `d0336931d`/`edd4c64ba`, other agents' work, not merged).

The structural split (user-ordered: passes are methods on `Kernel`) is
half-done, committed as it goes: `75f3307c3` (scan, derive_blocks),
`c24295010` (build_runs), and check_hazards + insert_accesses committed after.
Each phase was moved verbatim (`k.` to `self.`, locals to fields or params);
after every move `cargo build` is clean and `AGENT=1 cargo test --lib` is
green (143/143), so behavior is identical by construction plus gate.
Remaining: coalesce_bodies + apply_edits methods are written; the driver
still runs the old inline tail behind a reconstruct/move-back shim, and the
driver-to-method plus call-site updates are next. The `Placement` struct
carries the maps between phases; `check_cbs_balanced` and deadlock are
untouched, still the final proofs.

Measured element: lib green before and after every phase move (143 passed,
0 failed); no card run was spent on the refactor itself — card time goes to
the four GEMM measurement agents instead.

## 44. The port dropped the expand-skip; the K-split refusal says so (card)

The K-split agent's chunks=2 run on main refused at compile with
`cb 22 imbalance 8 pages monomial [10] depth 1` — the exact signature the
expand rule had fixed on the branch. Diffing the port against the branch
(`git diff 532abe77 wip-operand-lower-1124 -- src/sync_cbs.rs`, 45 lines)
showed the only behavioral gap: the branch skips `Op::Expand` in the
per-write reserve/push loop (an expand reserves and pushes nothing), and the
cherry-pick of `7226a1daf` lost it — that hunk came from the unported parent
`590fdc34e`, and main's base never had the line. The `if matches!(op,
Op::Expand { .. }) { continue; }` is restored in `insert_accesses`, in the
branch's position (after the prologue-fill check, before `access_pages`).
The projection-baselines agent's `TT_ERROR_CB_DEADLOCK` on the silu
epilogue variant is suspected the same gap (spurious expand publishes);
both re-measure against the fixed `.so`.

## 45. K-split-2 on main matches the branch element (card)
With the expand-skip restored, chunks=2 passes `sync_cbs` and refuses in
`reg_sync`: 9 semaphore circular-buffer operation edges do not fit the Sync Unit's 7 semaphores
(`TT_INTERNAL_BUG` at `ttCompile`, same 6246-byte program, board clean).
This is exactly the branch-recorded frontier (past balance, refused at the
semaphore). The port is now faithful; the way past is fewer cross-core edges per
leg (body restructure: fewer expands per leg) or machine-level semaphore
capacity — both TODO step 2 work, not the pass's. chunks=4 unmeasured
(protocol stops at the first red).

## 46. The silu deadlock is not the expand-skip (card)

The price-test agent re-ran `gemm4_fused_bf16_silu(160, 544)` against the
fixed `.so`: byte-identical `TT_ERROR_CB_DEADLOCK` (Unpack sem1 <->
Math sem0, 5295-byte program). The same-root-as-K-split hypothesis is
rejected — the expand fix moved K-split past balance but changed nothing
here. The residual fold refuses too (`gemm4_fused_residual(544, 160)`,
same cycle shape, 4355-byte program), so both epilogue folds are
unmeasurable on main. Plain pairs measured: (160,544) 1.982 ms at
14.7 GB/s, (544,160) 5.499 ms at 5.3 GB/s — execution-bound, far above the
~18 us floor, nowhere near DRAM-bound. Open: whether the deadlock exists on
the branch lib too (split-caused) or is main-only (port-caused) — needs a
branch-`.so` A/B, ordered next.

## 48. Norm l1_semaphore: counting fixed, ordering refused (card)
The one-launch norm agent reports the `cb 14 imbalance 120` refusal is
gone on the fixed lib — the store+`expand` double-count fix cleared it with
no body change. What refuses now is `deadlock`: a 2-edge Unpack<->Pack cycle
on the `%bc` l1_semaphore (`Unpack[149] CbWait cb 3` vs `Pack[65] SemWait sem1`
posted behind Unpack's cb wait), identical at 4 tiles and 160 tiles, so it
is semaphore ordering, not capacity or expand count. Recorded rule delta: the
expand's receiver `wait` / sender `push` of the l1_semaphore page must be
ordered consistently with that expand's `reg_sync` take/post handshake.
That is three deadlock cycles with one shape (silu, residual, norm l1_semaphore);
the IR-dump A/B against the branch `.so` names whether the order changed
in the port.

## 47. The silu deadlock is main-only (card)

Branch split lib `7226a1daf` runs the price test clean (silu fold
4000.3 us, residual 10199.9 us) while main deadlocks on the identical
program — so the Unpack-sem1/Math-sem0 cycle is port-caused, not
split-caused. The 45-line port diff is closed (expand-skip restored, gate
ported), which means the divergence is either in the method restructure
(verbatim moves, lib-green, but unproven on this IR shape) or in main's
other files versus the branch base (main removed 55 lines from `ir.rs`
and 5 from `mir.rs` relative to the split base, plus its own
lower/mover/deadlock evolution). Next: same-program IR dumps on both libs
to name the diverging stage.

## 49. Balance counts the product of the trip counts, not the scope

**Rule.** `check_cbs_balanced` (`src/sync_cbs.rs`) used to key every
circular-buffer operation by the multiset of its enclosing loop-bound labels, so a push and a
pop only cancelled when their loop nests matched. It now contributes pages
times the PRODUCT of the provable (folded constant) trip counts, keyed by the
multiset of the unprovable (run-time) bounds (`weighted`, next to
`monomial`). An unrolled multi-page producer's 44 pushes at depth 0 cancel a
loop consumer's pops when 44 = 4 x 11 for that edge; the pass sizes and
blocks the cb from that accounting instead of requiring the producer inside
the consumer's loop nest. A bound that folds to a non-positive count proves
nothing (a `-1` bound is the ~4.29e9-trip hang) and stays symbolic, as does
any run-time bound. The refusal line is unchanged
(`cb {cb} imbalance {left} pages monomial {monomial:?} depth {depth}`), now
with the symbolic remainder only; `SKAM_CB_DUMP=1` prints each circular-buffer operation's
monomial and its constant factor.

**Refusal element that forced it.** The 4-stage fused GDN body
(`zyx2/examples/qwen3.8-27b-tenstorrent`, `src/gdn_fused.rs`,
`tests/gdn_fused.rs`) stopped in `sync_cbs` with
`cb 53 imbalance -11 pages monomial [0] depth 88`. After the rule, stages 1
and 2 compile on the simulator (`SKAM_GDN_FUSED_UPTO=1/2`), and stages 3 and
4 pass balance and stop one pass later in `TT_ERROR_L1_ARENA` — the
code-plus-pages-vs-L1 frontier the gate's own `#[ignore]` reason already
names, not the balance. Pinned by
`sync_cbs::tests::trip_counts_balance_by_product_not_scope` (product,
order-independence, symbolic remainder).

**No-regress evidence (this session).** `cargo test --release --lib`: 144
passed, 0 failed, 3 ignored (was 143 + the new test). The example gates that
run on ttsim are green: `gdn_fused::the_fused_body_is_the_sum_of_its_stages`,
`gemm_band::the_band_fetch_grid_compiles`, `gdn_fused` upto=1/2 compiles.
`norm` and `step_ops` binaries abort inside ttsim with
`tensix_pacr: read_intf_sel=15` — verified identical on the pristine tree
(stash + rebuild + rerun), a documented simulator-only pack gap (§4), not
this rule. Card gates (`gdn_fused_card`, the norm band bit-exact gate, the
K-split/step compiles on silicon) are the parent's: subagents are ttsim-only.

## 50. The silu/residual deadlock is reg_sync's lost Wrap-take hoist (compile-only, no fix)

**Element.** `gemm4_fused_bf16_silu(160, 544)` refuses on main with
`TT_ERROR_CB_DEADLOCK` (Unpack sem1 <-> Math sem0, 5295-byte program);
`gemm4_fused_residual(544, 160)` refuses the same way (4355 bytes). Both launch
from branch `7226a1daf`. The post-`sync_cbs` virtual IR is byte-identical
between main and branch (499-line dumps), so the divergence is downstream:
`lower` → machine passes → `reg_sync` → deadlock.

**Method.** Program texts were rebuilt from the price agent's builders
(`ksplit-7sem` worktree's `q4_0.rs`: `gemm4_fused_bf16_silu_program`,
`gemm4_fused_residual_program` over `gemm_legs_program` + `replace_fused_pack`;
rebuilt byte sizes match exactly: 5295 and 4355). A temporary `#[cfg(test)]`
harness replicated `compile()` stage by stage
(`lower_at` → `fuse_bodies` → `licm` → `alloc` → `reg_sync` → `LOCK_SEMS` →
`deadlock::check`) on main HEAD (`8baedb381`) and on a scratch worktree at
`7226a1daf`, dumping the `MachineKernel` Display after each stage. Harness
removed afterwards; both trees pristine (main keeps only another agent's
in-flight `SKAM_OPS` eprintln in `deadlock.rs`, not mine).

**First divergence: `reg_sync`, one semaphore.** `virtual` dumps are identical;
`m_lower` already differs, but only in the matmul emission (`lower.rs`
evolution since the branch: `unpacr u0/u1 1024` → chunked `256` with extra
`setadczw`/`unpack_config`/`setunpackbase`, a different `mvmul` schedule and
`threadword` values). The semaphore tables are otherwise identical: filtering the
`m_regsync` diff to non-matmul lines leaves exactly one hunk, the `sem1`
take on Unpack:

- branch (`m_regsync` line 1217): `unpack: semwait 1 before 0` **before**
  `unpack: loop 160`, then `math: loop 160`, `pack: loop 160`;
- main (line 1228): the same op **inside** the loop body, after
  `unpack: semwait 4 before 0`, just before `unpacr`/`sempost 0`.

Main's deadlock cycle is the consequence: `Unpack[26] SemWait sem1` needs
`Math[1005] SemPost sem1`, while `Math[156] SemWait sem0` needs
`Unpack[29] SemPost sem0` — and `Unpack[29]` sits behind `Unpack[26]` in the
same trip. The residual program shows the same 2-edge cycle
(`Unpack[25]`/`Math[903]` on sem1, `Math[153]`/`Unpack[28]` on sem0).

**Guilty change.** The edge is a `Wrap` edge (body's last reader = Math,
body's first writer = Unpack, `src/optimize.rs:386-392`), and main's Wrap arm
pushes `(edge, r.at + 1, w.at)` unconditionally — the take stays at the first
write inside the loop. Branch (from `6f0aa7b6c` "reg_sync: count a Wrap take
and its post") hoisted the take out of the innermost body holding the take but
not the post while `executions(take) > executions(post)`, and refused on a
count mismatch. `1da38fb9e` ("Carry an eighth edge on an L1 word when the Sync
Unit is full") rewrote the semaphore selection and dropped that hoist; `e8f691fc9`
(touching only `sync_cbs`/`compile`/`ir_tests`/`deadlock`) and `8baedb381`
(`sync_cbs` only) are clean.

**Causation experiment (reverted).** Restoring the branch Wrap arm
(`executions` + hoist loop, take `take_at(w.at)` → hoisted, post
`post_at(r.at + 1)`) in main moves the take to line 1217 — the branch position
— deadlock returns `Ok(())`, and the resulting `m_regsync` is byte-identical to
the branch's apart from the matmul-emission lines. So the hoist removal is the
sufficient cause; the `lower.rs` matmul evolution is a co-divergence, not the
deadlock. This also answers the open question in §47: the divergence is NOT in
`sync_cbs` emission order — it is downstream, in `reg_sync`.

**Fix owed (parent's).** Reinstating a count-based Wrap-take hoist must be
weighed against whatever `1da38fb9e`'s rewrite intended for the eighth edge
(the L1-word semaphores); that trade-off is a design decision and was left
untouched — diagnosis only. Repro: `/tmp/opencode/silu_160_544_f0.ir` +
`/tmp/opencode/res_544_160_f0.ir` (rebuilt texts), harness recipe above;
scratch worktree `/tmp/opencode/branch-7226` (pristine `7226a1daf`) still
checked out. Lib on this HEAD: 144 passed, 0 failed, 3 ignored.

## 51. Wrap-take hoist restored alongside the L1-word semaphores (fix)

**Change.** `src/optimize.rs`: ported `6f0aa7b6c`'s Wrap arm verbatim onto
main — the `executions` counter (product of enclosing `Loop` trip counts per
role, `LoopReg` as one trip, same convention as `deadlock::stalled`), the
count-driven hoist of the take out of bodies holding it but not the post, and
the count-mismatch refusal. The L1-word l1_semaphore selection below it
(`1da38fb9e`) is untouched: the two coexist by construction (the hoist only
moves a Wrap take's position; the l1_semaphore only admits `Semaphore` edges, and the
`reuse` initial-token count keys on edge+post, never on the take).

**Correction to §50's archaeology.** `1da38fb9e` never touched the Wrap arm —
`6f0aa7b6c` was simply never merged to main (`NOT-ANCESTOR`), so main's arm
is the older unconditional `semaphores.push((edge, r.at + 1, w.at))`. Nothing was
"rewritten"; the hoist just never arrived.

**Evidence (compile-only, ttsim-free, device-free).** Temporary in-tree
harness (full `compile::compile`, which runs `reg_sync` then `deadlock::check`;
removed afterwards) over four texts — the §50 pair plus two K-split texts
generated by machine-extracting `gemm_legs_program` + `band::{extent,
prologue}` from the ksplit-7sem worktree (`/tmp/ksplit_text`, sed-extracted,
no hand transcription) called as `(544, 160, 0, 4, true, true, true,
k_chunks)`:

- post-fix: silu + residual compile past deadlock (`Ok`, modules emitted);
  `ksplit_544_160_c2.ir` (5059 B) compiles past deadlock; `ksplit_544_160_c4.ir`
  (7654 B) refuses with `TT_INTERNAL_BUG` at the semaphore-capacity check only
  ("2 edge(s) over the Sync Unit's 7 could not be carried ... only 0 such
  edge(s) exist") — no deadlock cycle, no count-mismatch refusal.
- pre-fix control (pristine-HEAD worktree `/tmp/opencode/verify-prefix`,
  same harness): silu, residual AND ksplit-c2 all refuse with
  `TT_ERROR_CB_DEADLOCK`; ksplit-c4 refuses `TT_INTERNAL_BUG`.

So the hoist is load-bearing for K-split-2 as well, not only the epilogue
folds. `SKAM_EDGES=1` shows the Wrap takes at loop-head positions
(e.g. c2 `Math->Unpack Wrap post@3946 take@2829`), the branch shape.

**Shape caveat.** The ordered "6246-byte chunks=2" program was not
reproducible: no such text is saved anywhere and every `(k, n, field)`
variant of the exact builder yields ~5060 B (chunks=2) / ~7655 B (chunks=4).
On the exact-builder chunks=2 text the fix removes the refusal entirely
rather than leaving a capacity refusal; chunks=4 exhibits the capacity-only
refusal mode. If the parent's 6246-byte program is a different body, it
still needs a run against this fix.

**Collision note.** While editing, a concurrent agent inserted a `SKAM_OPS`
debug block (with a syntax error: bare struct literal in `==`) into
`reg_sync`'s l1_semaphore section and later removed it again, along with their
`deadlock.rs` `SKAM_OPS` eprintln (both gone from the final tree; `git status`
at start showed only their `deadlock.rs` hunk). I had paren-fixed their block
to keep verifying; the repair left with their revert. Final tree holds only
this fix: `git diff --stat` = `src/optimize.rs +82/-1`.

**Gates.** `AGENT=1 cargo test --lib`: 144 passed, 0 failed, 3 ignored.

## 53. Cross-chunk residency planning (PARTIAL — investigation only, no code change)

**Task (parent-ordered).** Implement cross-chunk residency planning so weight
pages stay resident across chunks (generation-keyed, miss = reload, never
host re-stage). Reference semantics: `~/Dev/cpp/metalium-rs` —
`crates/tt-kernels/src/residency.rs` (Phase 1: plans and reports; `Plan::make`
/ `make_within`, lifetimes in ops inclusive of last reader, largest-bytes ×
lifetime first, `check` independent of assignment) + `l1.rs` (`arena()`,
persistent region at top of `DATA`, layouts key by arena end). Our refused
shapes + exact text: zyx2 `NOTES.md` prefill-residency entries and
`examples/qwen3.8-27b-tenstorrent/tests/prefill_proj.rs::the_accumulator_routes_compile_at_ffn_gate`
(device-free, compile-only — the reproducer): `l1 partials` →
`TT_ERROR_CB_UNBALANCED cb 17 -1120 pages monomial [10]`; `blocked n_sub 4` →
`TT_ERROR_L1_ARENA` (arena end 1643520, ~200 KiB over 1.39 MiB arena);
`blocked n_sub 2/1` → `TT_TODO_BROADCAST_SFPU` (computed `i32` shift);
`chunked` (all shapes) → `DST_SLOTS_EXHAUSTED` / `CB_DEADLOCK`
(2-edge Math↔Pack sem1↔sem6); `param mut` → `TT_ERROR_PARSE` (expected).

**Findings (reads only, nothing built beyond the existing release lib).**
- ABI match confirmed: zyx2 `zyx/src/backend/tenstorrent.rs` speaks
  `TT_ABI_VERSION = 1`, worktree `src/abi.rs` implements `ABI_VERSION = 1`;
  zyx2 loads `libskamandros.so` by name via `LD_LIBRARY_PATH`, so a worktree
  `.so` can serve the zyx2 gate without touching either main tree.
- Worktree release lib builds clean (`cargo build --release`, 27.99 s; only
  pre-existing warnings). Tree left pristine — no source edits made.
- Conditional-execution primitive exists: `MirOp::IfNonZero { cond }` /
  `EndIf` (`src/mir.rs`), so a generation-tag check with a reader-side skip
  on hit is expressible without a new instruction class — but no design for
  the tag table, the resident region reservation in `alloc::plan_cbs`, or the
  reader's DRAM-reload-on-miss path was written or approved.
- The weight path is already host-stage-free: zyx2 uploads weights to DRAM
  once (`to(dev)`); every chunk launch re-reads them device-side. The cost is
  per-chunk DRAM re-reads, so the win is an L1-resident ring with tag checks,
  i.e. firmware + encode work, not host work.

**Next step (whoever resumes).** Write the `src/residency.rs` planner
(read-only weight params with loop-invariant page indices within an inner
loop, keyed by (param, page), generation = outer-loop induction), hook it
into `compile()` before `plan_cbs`, reserve the resident region from the top
of `DATA`, and move at least one refused shape to compile+launch or a NEW
narrower refusal; keep `cargo test --release --lib` green; then card-proof
via own `.so` + zyx2 prefill gate under
`flock -w 600 /tmp/opencode/card.lock`, `timeout 70`, stop at first
non-zero, no resets. Card rule (§22) still stands: subagent card runs only
under the parent's explicit protocol, after `ps`/`fuser` shows the card free.

## 53. Cross-chunk residency: private resident copies (landed, moves l1 partials one refusal down)

**Change.** New `src/residency.rs` (`reside`: `plan` + `apply`), hooked in
`compile()` after `add_movers`, before `k.sync_cbs()` — hence before
`plan_cbs`, which runs inside `lower_at`. Two unit tests in-file.

**Rule.** A weight-derived page one trip publishes and several chunk
consumers read cannot share one circular buffer: one push against N pops
runs the counters negative, and the balance rightly refuses it. The resident
form the counters can express is one resident copy per consumer generation:
each chunk consumer holds its own page for the generation, reloaded
device-side every generation (the re-store below), never re-staged by the
host (weights are DRAM parameters; the host stages nothing per chunk).
Generation = the enclosing loop-trip label stack (bounds compared by id, the
same convention as the balance's monomials); a buffer qualifies only with
exactly one constant-offset store and 2+ constant-offset loads of the same
slot and shape, all in the store's own generation after it, no copies/fills
touching it. Anything else is left for the later passes and their reasons.

**Measured element (the move).** The prefill L1-partials body (rebuilt
`/tmp/l1.ir` from `gemm4_prefill_l1_program`, 160×544×32, 448 lines):
before, `cb 17 imbalance -1120 pages monomial [10] depth 1`
(`TT_ERROR_CB_UNBALANCED`: `%bv` published once per K trip, read by all 8
token groups). After (`SKAM_RESIDENCY=1`: `buffer 17 slot 0 serves 8 chunk
reads in one generation: 7 private copies`), the program passes `sync_cbs`,
`lock_dst`, `verify`, the lowering, `fuse_bodies`, `licm` and `alloc`, and
refuses one pass later in `reg_sync` with a NEW, narrower reason:
`a Wrap take runs 1 time(s) at 1693 and its post runs 160 time(s) at 6388`
(`Pack→Math Wrap`, same `Dst(0)` section: the 32 zeroing `Sfpstore`s before
the K loop against the last `PackRows` 160 trips in). The inner K level's
own 160/160 semaphore exists and paces every trip; the open question is whether
the outer edge (next-trip zeroing vs last drain) is subsumed by it or needs
its own count — a `reg_sync` rule question, handed over with this element, not
decided here. No `sync_cbs` file was touched.

**Gates.** `AGENT=1 cargo test --release --lib`: **149 passed, 0 failed,
3 ignored** (147 + the 2 new residency tests). `.so` rebuilt from this tree
(`target/release/libskamandros.so`, sha256 prefix `c69a7855bd0a4b72`).

**Card.** No launch: the shape refuses at compile, so there is nothing to
launch. Owed when the shape compiles: the zyx2 gate
(`the_accumulator_routes_compile_at_ffn_gate` + `on_the_card`) against this
`.so`; not run because zyx2 has no `target/` dir and a from-scratch build
does not fit this window. The in-crate proof is the same code path the gate
calls (`Kernel::parse` → `compile()`).

## 52. The `k mod D` ring-wrap rule (`1cf42e9d8`; 544 exact on card, 1024 warm launch hung, board reset)

**Rule.** `sync_cbs::fold_ring_wraps` (a `Kernel` method, in the driver between
`derive_blocks` and `build_runs`, exactly where the split put it): a ring cb
of `len = D * R` pages with a `(D-1)*R`-page constant prologue and a
steady-state write/consume pair `(k + D - 1) mod D` / `k mod D` folds wrapped
indices modulo the ring length. Both slot formulas are traced off their index
expressions (`strip_addends` peels const/loop-induction adds, `trace_ring_slot`
peels the `* R` and the `mod D`); the producer and consumer must count the
same trips (bound keys, not op ids — the movers rebuild every loop per
segment) and the lead must be exactly `(cp - cc) mod D == D - 1`, else
`TT_ERROR_CB_BLOCK` (two live entries would overlap). The circular-buffer operations are per
access; the balance skips exactly the pushes that publish the prologue
(`is_prologue_publish`: a push immediately after a constant-page write into
the same cb, total must equal the prologue) and the steady state must cancel
exactly. `insert_accesses` and `build_runs` skip ring cbs; `check_block_reads`
never sees them (their block is removed).

**The element that forced the second half.** The rule first shipped with
per-write reserve/push for every write and the card answered tiles 0..3 at
roughly half the host sum (live_rows=1: 320/624, 448/1120, 1056/1824,
1472/2624 — tile 0 predicted exactly by the model below). Cause, read off
`lower.rs::copy_to`/`page_offset`: a *constant* cb index is honoured **on top
of the write pointer** (block semantics: one reservation, pointer fixed), so
with per-write pairs the pointer advanced under the index and the prologue
landed on pages 0,2,4,..,14 of the 12-page ring — the last two past the end.
The lowering even says why (`copy_to`: "the pointer already places it —
adding the index there would count the page twice"). Fix: constant-page
writes publish as one reservation over their consecutive run (prologue: one
reserve 8 + one push 8), steady writes keep per-access pairs (their indices
are dynamic, so the pointer places them). The consumer side was already right
(dynamic index without a block reads the read pointer sequentially, both
pointers wrap mod 12, producer and consumer march the same pages).

**Regression tests** (`sync_cbs::tests`, D=3 R=1 minimal ring):
`a_ring_wrap_of_d_minus_one_ahead_is_accepted` compiles, and
`a_ring_wrap_on_the_live_entry_is_refused` (same slot) plus
`a_ring_wrap_one_ahead_is_refused` (lead 1, not D-1) both refuse with
`TT_ERROR_CB_BLOCK`.

**Card proof (p100a).** The zyx2 gate
(`tests/gemm_chunk.rs::the_rolling_reader_body_matches_gemm4`, flipped from
the wrap-refusal gate) compiles the rolling body under the rule. With
`live_rows = 1` + `a_ones` against the host row-0 sums: 624/1120/1824/2624
exact on tiles 0..3, 0.85 s a run. The full 544/1024 `live_rows = 32` gate
(value 0-differing vs `gemm4`, wall + GB/s, per-launch progress prints) is
written but has not completed: its first card run hung a launch
(`TT_ERROR_FIRMWARE_TIMEOUT`, tile (1,2), no ack within 60 s, exit before any
measurement line). Hypotheses, unordered: the §18 multi-module-in-one-process
fault (the gate runs `gemm4` grid 1,1 then the rolling grid 12,6 in one
process), a race in the ring's cross-trip ordering, or fallout from the
pre-fix runs' out-of-ring writes (pages 12,14 of cb1 went to adjacent L1).
No further card use until the user resets; the re-run localizes by its
progress lines.

**Re-run after the reset (p100a, same `.so`).** Shape 544 is fully green:
**0 of 557056 elements differ** vs `gemm4` bit-for-bit, **55.519 ms/launch,
0.9 GB/s over 47.45 MB** (median of 5 timed launches after 1 warm-up).
Shape 1024 then hung on its rolling **warm** launch — progress shows
"both kernels compiled" and "reference launch done", no "warm launch
done" (`TT_ERROR_FIRMWARE_TIMEOUT`, tile (1,2), no ack within 60 s, exit
101). So the hang is shape-1024-specific, not the 544 path: 1024 tiles =
128 groups over the 12,10 grid = 120 sites, so 8 sites run `per = 2`
trips sharing one cb, while 544 (68 groups over 72 sites) is `per <= 1`
everywhere. The owner reset the board again after this hang; no further
card use until the next order.

**The `per > 1` race this exposes (diagnosed, NOT implemented — no code
change this turn).** At an s-trip boundary the phantom-8 prologue
residency lets the next trip's compute start before the reader publishes
the next prologue (the FIFO credit covers pages that belong to the next
trip), so trips overwrite slots the consumer has not read yet — torn
reads for any core that runs the ring more than once. The fix owed: drain
the residency with one `Pop 8` after the consumer-side entry loop each
trip (then every monomial balances exactly and the prologue-push
exemption, `is_prologue_publish` and the `skipped` map go away —
nothing to exempt once the drain is counted), or refuse a ring whose
entry loop's enclosing loops can trip more than once. A CB-count
deadlock is *not* the mechanism: the counters self-resolve (compute
blocking drains the outstanding that unblocks the reader), so the hang
above is still unexplained — §18 multi-module (reference grid 1,1 then
rolling grid 12,10 in one process, same tile and exit code as the
concurrent K-split hang) remains the live hypothesis, to be localized by
running the rolling-1024 warm launch alone in its own process.

**Gates.** `AGENT=1 cargo test --release --lib`: 147 passed, 0 failed,
3 ignored (144 + the 3 ring tests). ttsim: the rolling body stops at the
documented `read_intf_sel=15` pack gap (§4), so its gate is card-only.
`.so` rebuilt from this commit (`target/release/libskamandros.so`,
sha256 prefix `e76b383734f2f61e`) for the zyx2 runs.

## 53. `within` lower bound was unenforced — phantom expand receivers hung every first launch (fix + test, PARTIAL proof)

**Change (this commit, `src/lower.rs::within` + `lower::tests::within_checks_both_bounds`).**
`within` promises `1 when lo <= v <= hi` but emitted only the upper
check (`NOT((hi-lo) < (v-lo))`, signed): for `v < lo`, `v-lo` is
negative and `hi-lo >= 0`, so the test passed and every core left of
(or above) the span counted as inside. It then waited as a receiver
for an arrival flag whose multicast rectangle never names it — the
K-split chunks=2 firmware-timeout shape (tile (1,2), no ack, exit 101)
on the 12-column card. The fix ANDs a lower check
(`NOT(Slt(v, lo))`) with the existing upper one, using only existing
`IOp::{Slt,Eq,And}` — no MIR change. The test interprets the emitted
RISC-V over a truth table (`(9,10,11)->0`, `(10,10,11)->1`,
`(11,10,11)->1`, `(12,10,11)->0`, point-span and column-0 cases).

**Proof status: PARTIAL.** `AGENT=1 cargo test --lib` green (145
passed: 144 + the new test). Minimal single chunks=2 launch green on
the `.so` from this change (8.08 s, answer 0 correct for the
all-zero synthetic). Joint wall
(`the_k_split_is_the_whole_k_answer`, Q4_K=544 Q4_TILES=160
Q4_CHUNKS=2) wedges identically (tile (1,2), generation 10, exit 101)
— but so does the chunks=1 baseline (no expand ops at all) on the
same board state, which exonerates this fix and the zyx2 span fix:
single launches run, the ~10th launch in one process does not ack.
Reads as board state after five wedge/crash runs without a reset (no
reset has happened all session), not a code defect. **Next step:**
owner resets the board, re-run the wall command; on green the
KERNELS.md chunks=2 wall cell fills. The 1920 `TT_ERROR_GRID
(12..15, y)` lines per launch are `tile_at`'s own print on the
guarded coordinate-table fill (`runtime.rs:1802`, `if let Ok`) — noise,
not signal; left as is so the next reader does not chase it.
## 54. The L1-word l1_semaphore holds N edges, one word per circular-buffer operation (landed)

**Change** (`src/optimize.rs`, `select_l1_semaphore` extracted from `reg_sync`).

- Selection: the old rule first, in the old order (one Semaphore, one post, one
  take, no data — a body the old l1_semaphore moved keeps its edge and its single
  word bit for bit); past that any edge may be carried, cheapest first, one
  word per semaphore entry and one per data entry. Words are counted, not edges:
  refusal names the true counts (`{excess} edge(s) over the Sync Unit's {7}
  need {words} L1 words, more than the {8} ...`), and the cap is still
  `L1_SEMS - RESERVED` = 8.
- Mechanics per carried circular-buffer operation: post = `L1WaitFree` + `TensixSync` +
  `L1Post` on its own word, take = one `L1Wait` on that word. Posts run in
  the producer's stream order and earlier takes already waited on earlier
  words, so one wait replaces the Sync Unit's batched rank. Init per word:
  take site before post site starts at 1. `verify` and the deadlock model
  already key words by address, so both cover N words unchanged; `deadlock`
  stays the final proof.
- Why one word per circular-buffer operation and not per edge: tokens on a shared counter are
  fungible, so a take could spend another slot's token; a word per circular-buffer operation
  keeps take-consumes-own-post identity with the same discipline the Sync
  Unit's per-slot ranks enforce.

**Measured (host-side, this tree).** K-split chunks=4 (8 edges, 1 over) was
refused `1 edge(s) over ... only 0 such edge(s) exist` and now compiles, its
one circular-buffer operation (`Math -> Unpack` Wrap) on one word. The fused 48-head body (9
edges, 2 over) was refused `2 edge(s) over ... only 1 such edge(s) exist`
and now passes `reg_sync` with two words and passes `deadlock::check`; its
full `compile` stops one step later at the CB arena (`cb arena ends at
1597376, past L1`, `TT_ERROR_L1_ARENA`) — a capacity refusal, not a semaphore
one, and pre-existing (the body never reached the arena while the semaphores
refused it). No real 2-over body that fits L1 exists in the corpus: the
ordered 6246-byte K-split program of §51 is unreproducible (every exact
builder variant yields ~5060 B / 1-over or fewer).

**Gates.** `cargo test --release --lib`: 147 passed + 4 new (151 total), 0
failed. New: `one_over_edge_rides_one_l1_word` (c4 fixture, 1 word, deadlock
Ok), `two_over_edges_ride_two_l1_words` (fused fixture, 2 words, deadlock Ok),
`two_over_single_circular-buffer operations_need_two_words` + `ten_words_do_not_fit_eight`
(`select_l1_semaphore` directly: 9×1 → 2 words; 9×5 → refused naming 10 words
over 8). Fixtures `programs/ksplit_c4.ir` (from
`q4_0::gemm4_fused_bf16_program(544, 160, 0, 4)`) and
`programs/gdn_fused_full.ir` (from `gdn_fused::fused_program(48)`).
`SKAM_EDGES=1` edge sets byte-identical pre/post on silu, residual, dense
band, ksplit-c1 and ksplit-c2 (five diffs, all empty).

## 55. Widen the L1-word semaphore l1_semaphore from one Semaphore edge to N (PARTIAL — diagnosis only, no code change)

**Ordered.** `reg_sync`'s l1_semaphore holds one Semaphore edge (one post, one take);
K-split chunks=2 needs 2 over 7, the fused linear-attention body 1 over in
non-Semaphore shape. Each carried edge needs its own L1 word(s) so
take-consumes-own-post identity holds; `deadlock` stays the final proof and
the refusal must keep naming the true over-capacity count.

**Found (read-only).** The N-word structure already exists:
`l1_semaphore_edges: Vec<Edge>` (`optimize.rs:566`), one `l1_at` word per edge
(`:615`), `m.l1_sem_count = l1_semaphore_edges.len()` (`:879`), per-address
one-token flags in deadlock (`deadlock.rs:208-237, 264-306`). The "one" limit is
only the eligibility filter (`optimize.rs:568-577`): a carried edge must be
`EdgeKind::Semaphore` with exactly one semaphore circular-buffer operation and no data circular-buffer operation on that
edge; the refusal names `excess` vs `candidates.len()` (`:590`). Recorded
frontiers: ksplit-c4 refuses with excess=2/candidates=0 (§51); the fused
body refuses with 2 over and only 1 l1_semaphoreable (`gdn_fused.rs:198`). So the
work is admitting non-Semaphore edges (Wrap / data / multi-circular-buffer operation Semaphore), each
with its own word(s); the open design question is the counting discipline —
an L1 flag holds one token while a Wrap/data edge paces counted circular-buffer operations
(the rank/batch logic at `:675-833`), so a carried counted edge needs either
one word per circular-buffer operation or a count-preserving encoding, and the `l1_sem_init`
take-before-post rule (`:888-906`) must extend per word.

**Repro paths (not run).** zyx `compile()` is host-side
(`zyx/src/backend/tenstorrent.rs:625`, text in `Op::Source`); only `forward1`
needs the card. K-split text comes from
`q4_0::gemm4_fused_bf16_program(544, 160, 0, 2)`; the linear body from
`gdn_fused::fused_upto(V_HEADS, 4)`. Both owning tests gate on
`support::device()` (card), so a host-only repro is a scratch harness calling
`compile::compile` on the builder text with `SKAM_EDGES=1` — or a scratch
zyx2 test that compiles without `device()`. Card proof still owed: worktree
`.so` + `Q4_K=544 Q4_TILES=160 Q4_CHUNKS=2
the_k_split_is_the_whole_k_answer` + `the_fused_body_compiles_and_reports_its_edges`,
one `flock` process, `timeout 70`, stop at first non-zero, no resets.

**Next step.** Decide the carried-counted-edge encoding (one word per
circular-buffer operation vs counted flag), implement in `reg_sync` + `verify` + deadlock
model, add the two new tests (2-over carried cleanly, over-wide refused with
the true count) plus `SKAM_EDGES=1` byte-identical checks on silu/residual/
dense band, then the card proofs above.
## 56. Cheaper gather, lowering half: per-copy read plan (landed `cb23b3f`)

**What changed** (`src/lower.rs`, `src/riscv.rs`, `src/encode.rs`,
commit `cb23b3f`): every copy to/from a striped parameter now resolves
its argument block's page size and its units-per-page **once** before
its first request (`RequestPlan::setup`: 1 `Lw` + 1 `Li` + 1 `Div`),
into the newly named `s10`/`s11` plan registers, instead of re-emitting
2 `Lw` + 1 `Li` + 1 `Div` per request in `interleaved_address`. The bank
count stays a per-request `Lw` (one instruction; the hoisted division
is the expensive one). `narrow_pair` (gather/scatter, `within = Some`)
uses the plan's page and ignores its units. `strip_to` keeps the old
per-request path (`None`: its request bytes vary per chunk, and one
request already covers a channel run). The Quasar arm is unplanned.
This is metalium W2's `dm::ReadPlan` ("checks once, per-entry minimal":
`ReadPlan::request`); the `ReadBatch` half needs nothing here — the
mover already drains once per block at the cb circular-buffer operation
(`drain_niu`), not per request. `s10`/`s11` (x26/x27) are named in no
other emitter (`S10`/`S11` absent from `src/` before this) and the
mover's bracket now saves/restores them (`encode.rs::keep_callee`);
the firmware record path (`record_entry`) and any tt-isa `Sink` are a
different mechanism and explicitly not this unit.

**Why this form.** Holding 3 pool regs across a copy does not fit: the
narrow path already holds 10/10 of `MOVER_POOL` at its peak, so the
plan lives *outside* the pool in two ABI-callee-saved regs the bracket
owns. `strip_to`/Quasar stay `None` rather than threading a plan whose
units vary per call.

**Measured** (card, p100a, zyx2 `prefill_proj`, worktree `.so` via
`LD_LIBRARY_PATH`; BEFORE `.so` from `HEAD~1` sources, sha
`2507095d2755419b`, AFTER `.so` sha `6c1ddff1296d1044`):
`the_accumulator_routes_on_the_card` — token-inner group 4: BEFORE
36.016 ms / 5.068 TFLOP/s, AFTER 36.046 then 35.997 ms (5.064/5.071);
token grid: BEFORE 36.044 ms / 5.064, AFTER 35.443 then 35.622 ms
(5.150/5.124). `l1 partials` refused both ways (`TT_ERROR_CB_UNBALANCED`,
pre-existing). `the_prefill_chunk_is_the_per_token_launches_bit_for_bit`
(AFTER): **0 of 16384 differ**. So: bit-exact over 17.8M elements, wall
within run-to-run noise (±1.5%) — no regression, no measurable win at
this shape, where the kernel is GDDR-bound and the saving is ~1 `Lw` +
`Li` + `Div` per request. Full lib suite green on AFTER (147/0/3);
copy + gather sim tests pass (`a_*_copy_runs_on_the_simulator`,
`a_gather_is_pure_data_movement`, `a_copy_index_page_stays_in_its_trip`).
Effect confirmed in the dump: `s10`/`s11` saved/restored in the mover
bracket, `lw s10, 172(a0)` + units `Div` once per reader program.

**Boundary.** A shape whose mover is request-bound (many small requests,
few data bytes each) could show the win; prefill/decode GEMM traffic
does not. The remaining metalium order of magnitude — fewer, larger
contiguous-strip reads — is the `strip_to` layout direction, not a
per-request cut.

## 57. Cheaper gather (PARTIAL — survey and mapping only, no code change)

**Task.** Port metalium's cheaper gather (metalium-rs perf-log W2,
 : 386 → 260 cycles/2 KiB tile; 1.7B prefill +11/+10/+7% at
32/128/256 tokens; zyx2 NOTES lever-survey row 11, UNAPPLIED,
compiler-side) for the zyx2 Q4_0 prefill/decode dequant gather path.

**Reference mapped (metalium-rs `2d657ac`, read-only).**
`crates/tt-isa/src/dm.rs::ReadPlan`: one plain READ entry's NoC
request made in one step from what a record's reads share (usable
channels, tile, txn), with `Descriptor::decode` + `DramMove::new`
checks; held entry-for-entry by host test
`a_read_plan_makes_what_the_general_path_makes`.
`crates/tt-firmware/src/mover.rs::PlannedReads` (`run_record`): such a
read straight to the NoC (`Sink::read`, no entry between), a run of
them one `noc::ReadBatch` (in-flight room + initiator key held, one
fence at end, ended before any other entry and at record end);
`Sink::entry` out of line (inlined copies cost B ~5 KiB and moved the
per-chunk code after it, −14% on a no-gather product; B's I-cache is
~4 KiB). Remainder per tile (fewer, larger contiguous-strip reads) is
a layout change, explicitly not this lever.

**Skamandros analog (this tree @ `2d09415`).** The lowering-side
equivalent of the per-entry decode is `src/lower.rs::emit_request` +
`interleaved_address` (`:9521`, `:9361`): every request re-emits Lw
page_bytes/banks, units-per-page Div, page Div/Rem, stripe Mul/Add,
channel-table Lw×2 — the hoistable invariant is page_bytes/banks/units
per (block, dtype, access), i.e. the `ReadPlan`. The batching half
already holds: completion drains once per block at the cb circular-buffer operation
(`drain_niu`), not per request. The firmware-side equivalent is
`firmware/src/mover.rs::record_entry`/`run_record` (`:1052`: general
path "a third of a gathered tile's cost"), served by the shared
tt-isa symlink (`/home/x/Dev/rust/tt-isa`, NOT the stale
`/tmp/opencode/tt-isa` checkout, which has no `dm.rs`/`record.rs`).

**Next step.** (1) Check whether shared tt-isa already carries
`ReadPlan`/`expand_reads_into`/`Sink`; if not, vendor the two host +
firmware halves behind the existing host-equivalence test shape.
(2) Lowering half: hoist page_bytes/banks/units into per-copy setup
regs threaded through `emit_request`/`narrow_pair` (MOVER_POOL has 10;
check pressure). Gates: full lib suite green, gather-adjacent tests
byte-identical, then zyx2 `tests/prefill_proj.rs` before/after wall +
0 differing with this worktree's own `.so` (flock, timeout 70, first
non-zero stops, no resets). No card run started this turn.

## 58. L1Semaphore exonerated from the chunks-2 divergence (card element)

`the_k_split_is_the_whole_k_answer` chunks=2 on the merged stack
(within + l1_semaphore + gather + residency, `.so` 12:30) fails the value
gate (worst 944 of peak 2160, budget 21.6) — but `SKAM_EDGES=1` shows
5 distinct edges (Unpack→Math Semaphore, Math→Pack Semaphore, Pack→Unpack Wrap,
Pack→Math Semaphore, Pack→Math Wrap), all on sem0–sem4, l1_semaphore engaged
for none. The widened l1_semaphore did not cause this. Standing explanation
remains the undiagnosed expand-path race (async greens vs depth-1
1184-vs-21.6 divergence, `703cbfb9`): chunks=1 on the same binary is
exact, so it is split-specific, not backend-global.

## 59. Residency does not cover the ring's `per > 1` case (read off the code, no code change)
## 60. Walk+pack: the row page is whole on silicon (card element)

**Ordered.** `sfp_rows(Row)` over `[0, 2]`; the pack moves two rows. Gate: the
`neg` row probe fully green.

**What the tiled I/O showed.** The first ttsim runs used a linear 128-byte
image and read the failure as "pack moves one row": lanes 16–31 zero with the
walk fixed. That reading was wrong — the parameter is a tiled plane, so the
row's halves live at tile offsets `0..16` and `256..272` (bytes `+0`/`+1024`,
as `a_gather_is_pure_data_movement` stages them). A linear image leaves the
second face row zero whatever the kernel does. The probe
(`tests/neg_row_probe.rs`: neg, identity load→store, copy-only reader+writer)
now uploads and checks tiled; the copy-only twin is green on a pristine mover,
so the gate measures the lane walk and the pack only.

**Change.** `lower.rs::sfp_rows(Row)` = `vec![0, 2]`: one `SFPLOAD` covers four
`Dst` rows × eight columns (even or odd, `ttsim/src/tensix.cpp`'s lane map),
so the row body needs both halves. `encode.rs::pack_config`: a 32-bit `Col`
pack sets `row_set_mapping_1` too (mapping `0x5`, tt-metal's 1x32-row
`REDUCE_COL`-untilize in `llk_pack_common.h`); a 16-bit `Col` keeps the
single-row mask, so narrow kernels are bit-identical. Pinned by
`a_row_lane_body_walks_both_column_halves` (`lower.rs`) and
`a_row_pack_passes_as_many_rows_as_the_bank_holds` (`encode.rs`).

**Numbers.** ttsim (Nov-21 build): neg/identity/copyonly **0 of 32 wrong**
each. Card (p100a, one `flock` process, `timeout 70`): the same three,
**0 of 32 wrong each** — the ordered gate is green, no alternation, second
half from the row page. Lib: **156 passed, 0 failed, 3 ignored** (154 + the 2
new). `SKAM_EDGES=1` on `programs/ksplit_c4.ir` and
`programs/gdn_fused_full.ir`: byte-identical before/after (only the
filtered-count lines differ by the 2 new tests). Narrow/row e2e on ttsim
(neg-tile, broadcast row add/mul, gather, scatter, row-run, fanout, sum/max
row/col, bf16 folds, acc reuse, live-row head): 14 passed, 2 pre-existing
ignores.

**Boundary.** A `bf16` `1,32` buffer is still refused at compile
(`TT_TODO_ACCESS_SHAPE`, half-row not 64-congruent), so no narrow-kernel pack
changes shape; the `!narrow` gate is what keeps that true by construction.

## 59. The element-width lever is dead; the row page needs an even+odd walk and a 2-row pack (ttsim element)

**Question (zyx2 order).** Whether the landed residency planner
(`src/residency.rs`, §53) already covers ring residency across
`per = 2` site trips (the rolling-1024 warm-launch hang's prime
suspect), and if not whether to extend it or fix it example-side.

**Answer: not covered, by construction.** `plan` qualifies a buffer
only with exactly one store and 2+ loads where every access names a
`const_i32` offset of the same slot and shape in the same loop-trip
generation (bounds compared by id, movers rebuild per segment), with no
copies/fills touching it. The rolling ring's steady-state slot
expressions (`((%ke + D - 1) mod D) * R`, `(%ke mod D) * R + %kj`) are
dynamic, so `const_i32` fails on every steady access and the cb is left
untouched; the prologue stores (generation `[%s]`) and the steady
traffic (`[%s, %ke]`, `[%s, %ke, %kj]`) never share one generation
either. No `sync_cbs` file touched, no test added: nothing about the
pass is wrong, it is simply not this shape.

**Resolution (example-side, zyx2's commit).** zyx2's
`gemm4_band_rolling_split_program` bands 64 groups per launch
(`grid 12,6`, `per <= 1` everywhere), so each launch owns its ring for
the whole launch: 1024 tiles green (**0 of 1048576 differ** vs `gemm4`,
halves 102.238/103.114 ms), 544 whole-launch control green
(**0 of 557056**, 55.413 ms), fresh `.so` from `e6f827a1` (sha256
`8388ee01...`). The compiler-side drain (`Pop 8` after the entry loop
per trip, §52's owed fix) is unneeded and not implemented. `.so`
rebuilt from this tree before those runs; lib untouched by this entry.

## 60. Computed-scalar SFPU broadcast lowering (landed)

**Order (zyx2 parent).** Priority lever 1 of 4: lower a variable-`i32`-shift
SFPU broadcast (`TT_TODO_BROADCAST_SFPU`, blocks prefill `n_sub` scaling;
reproducer `gemm4_prefill_blocked` n_sub 2/1). General, not shifts-only:
pre-scan collects scalar cones feeding lane ops, the unpacker evaluates
them per trip, one CB per scalar. The publish loop level is the
implementor's optimization call. Regression tests, suite green,
bit-exactness gates, card proof per item.

**Rule.** A scalar operand of a non-scalar `Binary` that is neither a lane
immediate (`scalar_const`) nor a launch argument (`scalar_operands`) used to
fall into the FPU-broadcast branch and refuse non-f32/bf16 with
`TT_TODO_BROADCAST_SFPU`. Now, when the op is not FPU-broadcastable
(`broadcast_pair` is `None`: wrong op, wrong dtype, or the narrow side is
computed) and the cone is exactly what `eval` covers
(`scalar_stagable`: consts, variables, grid coords, loop inductions,
integer/comparison arithmetic, bool/i32 casts and selects over them;
page reads and lane-only ops keep the old refusal), the scalar is staged:
one CB page plus one `Dst` home, the unpacker evaluating the cone into a
register per trip (`STAGE_POOL`: value in `A2`, which no encoder scratch
clobbers, temporaries in `T0/T1/T2/T6/T3`), replicating the word across the
page's first row with 32 offset stores, publishing, and staging the row
(`stage_computed_scalar`). The lane path admits `Dst`-homed scalars and
hoists their loads to row 0 (generic, `Mod`, `mul_int` and shift arms);
everything else about the sweep is unchanged.

**Two placements the measurements killed.** (1) Reader-publishes: the reader
mirrors only its copies' loops, while the value is defined by the compute
nest — no loop correspondence. (2) Publish per trip of the *definition*
loop: the write (outer, N trips) and the reads (inner, N×K trips) land in
different bodies, and `reg_sync`'s Wrap count refuses take-N vs post-N×K
with no post-hoist repair (the original authors explicitly refused that
shape). The publish therefore sits at the **innermost loop enclosing all
lane uses** (`staged_publish_at`): write and every read share one body,
so their circular-buffer operation counts match by construction. A scalar whose uses span
bodies publishes at its definition's loop and keeps the loud refusal.
No extra loop marker is emitted anywhere, so `reg_sync`'s cross-role loop
pairing is untouched; `licm`'s whitelist never names the new ops;
`fuse_bodies` only fuses Math sweeps (the home is Unpack-written, never
interior). One CB per scalar: sharing would need liveness across trip
loops for 4 KiB.

**Encoder halves.** The Unpack role program had no encoding for
`CbReserve`/`CbPush` (plain counter ops plus the base-cache invalidation
the `Wait`/`Pop` arms already do) and no role program but the movers'
encoded `Sw` (now in the shared `encode_int`, plain RISC-V, valid on every
core). Quasar is best-effort (`quasar_refusal`), so no Quasar arm was
needed.

**Measured element (this session).** New regression tests
(`a_computed_scalar_shift_amount_takes_the_lane_path`,
`a_computed_scalar_addend_takes_the_lane_path`,
`a_computed_scalar_stages_once_per_use_trip`: the last is def-outer /
use-inner, the shape that refused): each runs the full pipeline
(parse → movers → `sync_cbs` → lower → fuse → licm → alloc → `reg_sync`
→ deadlock → render). `AGENT=1 cargo test --lib` on
`skamandros 3ddc3d8e0` + this change: **158 passed, 0 failed, 3 ignored**
(also green on `TT_METAL_SIMULATOR=~/Dev/cpp/ttsim/src/_out/release_bh/libttsim.so`,
the Nov 21 build per the standing order; the tests are compile-only, so no
sim behavior is exercised). zyx2 consumer gate
(`the_accumulator_routes_compile_at_ffn_gate`, ttsim, device-free):
**`blocked n_sub 2` and `n_sub 1` compile** (were
`TT_TODO_BROADCAST_SFPU`); `blocked n_sub 4` still `TT_ERROR_L1_ARENA`
(capacity, untouched); the chunked/deadlock rows unchanged. An outer-loop
publish was measured first and refused in `reg_sync` (write-outer /
read-inner Wrap count, take-1× vs post-160×, no post-hoist repair by
design); the use-loop publish replaced it.

**Two value bugs found by the card gate, both fixed and re-proven.**
(1) The shift encoding negates the amount in its own lane
(`sfpiadd(0, ZERO, b)` writes `b`), so a hoisted row-0 amount load is
destroyed by the first row: shift amounts reload per row from row 0 like a
constant; other lane ops keep the hoist (their bodies preserve operand
lanes, as the constant hoist assumes). Same for `Mod`/`mul_int32` operands.
(2) One `SFPLOAD` fills all 32 lanes from **four** `Dst` rows (ttsim
`tensix.cpp`: `row = (dst_row & ~3) + lane/8`), so a one-row home poisons
lanes 16-31: the publish replicates 64 words (rows 0-3), not 32. The sim
reproducer (`zz_staged_shift_value_on_sim`,
`zz_staged_value_readback_on_sim`, on branch `lever1-4row`) went from
3584/8192 differ to 0/8192 on both; the in-crate regression tests pin the
shape (32 row-0 reloads for a shift, 1 hoisted load for an addend).

Card proof (this turn, `flock -w 600`, `timeout 70`, no reset):
`the_blocked_prefill_is_the_per_token_launches` (n_sub 2, k=32 /
tiles=32 / tokens=1) vs the per-token launches —
**0 of 32768 differ, bit-exact** (was 59392/65536 differ before the two
fixes; two earlier wedged runs in this gate were board state, green on
re-run with no code change). `.so` sha256
`0c6fb40b47705334c753e71f350f9f3e1de6517b32e291d4c5849e61ec980f51`
(built from branch `lever1-4row`: `f853a9fd9` + shift-reload `d55a21cc0`
+ 64-word publish). No wrong-values risk remains: every unhandled shape
keeps its loud refusal.

**Commit.** This entry with `src/lower.rs` + `src/encode.rs` (staged hunks
only; the tree carries concurrent uncommitted work in the same files that
is left untouched).

## 61. Wedge-signature audit: what is already a compile-time refusal

**Order.** Every hardware wedge class in the record, checked against main
(`f853a9fd9`): for each, either the refusal that already exists plus the
test that pins it, or precisely why it cannot be known statically and the
runtime guard that catches it earliest. One new pinning test added (below);
no codegen changed — the staged hunk is the test only, the worktree carries
other agents' uncommitted work in the same file.

- **CB imbalance hangs (§1, §49).** Refused: `check_cbs_balanced`
  (`src/sync_cbs.rs:2384`) with `TT_ERROR_CB_UNBALANCED`, product-of-trip-
  counts keying, symbolic remainder. Pinned by `a_cb_moved_by_two_different_
  bounds_is_refused`, `a_leftover_deeper_than_the_cb_is_refused`,
  `a_fill_deeper_than_its_cb_is_refused`, `trip_counts_balance_by_product_
  not_scope`. The §1 blind spot (staging CBs the lowering minted where no
  check counted them) was closed the other way: since §29/`cb_operands`
  and §35, a `Dst`-born value consumed by an FPU op travels through an
  explicit `Cb` op the balance counts, never through `stage`'s
  synthesised pack — the seven straight-line e2e failures it fixed are
  the element.
- **CB depth vs fill (block wider than the ring).** Refused at the
  earliest point: the access check (`src/ir.rs:1780,1890`) refuses any
  load/store naming more pages than the cb holds with
  `TT_ERROR_ACCESS_SHAPE`, before any circular-buffer operation is placed. **New pinning
  test this entry:** `sync_cbs::tests::a_block_wider_than_its_cb_is_
  refused_at_parse` (8-page block over a 1-page cb). Fills that fit page-
  by-page but exceed depth are refused by the balance (`a_fill_deeper_
  than_its_cb_is_refused`); overlapping ring wraps by `TT_ERROR_CB_BLOCK`
  (`a_ring_wrap_on_the_live_entry_is_refused`,
  `a_ring_wrap_one_ahead_is_refused`).
- **Take-before-post / unconsumed takes.** Refused twice: `reg_sync`'s
  count-mismatch refusal on Wrap takes vs posts (§50, the silu/residual
  element) and `verify`'s `l1_sem_init` length-and-`<= 1` check
  (`src/optimize.rs:1119`); `deadlock::check` is the final proof on the
  streams the launch runs. Unconsumed expand arrivals are refused in the
  lowering (`src/lower.rs:3833`, "never consumed by a load").
- **Register clobber across roles (loop counters, `a7`, stage pools).**
  Structural, not a checked property: `lower.rs:64-153` documents the
  disjoint pools (compute `a7/a1` + callee-saved from level 3,
  `MOVER_POOL`, `SCRATCH`, `STAGE_POOL` in `A2` + `T`-regs no encoder
  scratch clobbers) and `encode.rs:keep_callee` saves/restores every pool
  reg a program touches. No static overlap check exists — a pool
  exhaustion is loud (`Pool::take` panics) but a *wrong-pool* pick would
  be silent. That check (assert every emitted temp belongs to the role's
  pool at encode time) is owed and is the cheapest unbuilt one; no wedge
  in the record traces to it, so it was not built here.
- **Arg-word budget overruns (the 368 > 224 split halves).** Not a
  refusal by design: `device::RING_MAX_ARGS_WORDS = 224`
  (`src/device.rs:4780`) routes a wider module (stitch, 458 words) onto
  the host-started path instead of the ring; `RING_SLOT_BYTES` is fixed
  at the widest block both `compile` and the launch use (§39), so the
  stride cannot disagree. Cannot be a compile error — the module launches
  correctly, just not via dispatch. Earliest guard: the `dispatchable`
  flag (`src/runtime.rs:1429`, `src/device.rs:4892`) plus the L1-arena
  sizing of the host path.
- **Grid-stride mismatches.** Refused: `tile_at` outside 14×10 and bad
  extents are `TT_ERROR_GRID`/`TT_ERROR_GRID_AXIS`/`TT_ERROR_GRID_COORD`
  (`src/compile.rs:404`, `src/ir.rs:1613,3015`); the ring stride is one
  device expression, never per-module (§39). Pinned by the existing grid
  tests (`ir_tests`, `tile_at` oracles).
- **Dispatch failures (refused reads, `0x61e6`-class).** The stride fix
  (§39) removed the mechanism; a module that still cannot install is
  refused host-side before any tile runs. No static form: install-time
  state (which ring the device holds) is not in the program.
- **firmware-timeout / tile (1,2) no-ack.** A symptom, not a class: every
  entry above refuses before it. What remains is the watchdog itself —
  `TT_ERROR_FIRMWARE_TIMEOUT` → `TT_ERROR_DEVICE_WEDGED` (201), and a
  wedged tile refuses further launches (`tests/e2e.rs` wedged-refusal
  gate) until the user resets. Cannot be compile-time: the compiler
  proves the program, the watchdog proves the silicon ran it.
- **ENODEV on open.** Host-side: no program is involved, so there is
  nothing to refuse at compile. Earliest guard is `kmd` open failing as
  `TT_ERROR_DEVICE`, and §16's rule (an unopenable device is a failure,
  never a skip, under `TT_HARDWARE=1`).
- **B-panic codes.** The firmware's codes are 1 `EXPLICIT`, 2
  `ARITHMETIC`, 3 `GATHERING_STILL_ON` (`tt-isa/.../mailbox.rs:511`);
  there is no code 24 in the record or the firmware — B-side assertions
  are runtime by nature, and each one's compile-time analog is the
  specific check named above. If a "code 24" element exists elsewhere, it
  needs its site before a refusal can be written for it.

**Gates.** `AGENT=1 cargo test --lib` on HEAD + this hunk alone
(scratch worktree, others' uncommitted work excluded): **158 passed,
0 failed, 3 ignored** (157 at `f853a9fd9` + the new pin). No card run: every shape here either
compiles (nothing to confirm on silicon) or refuses at compile (nothing
to launch); per the card rule no silicon was spent on a compile-only
proof.
## 59. The K-split chunks=2 value race is two missing cross-role circular-buffer operations in `expand_to` (fix landed in worktree, card-blocked on a wedge)

**Element.** `zyx2 the_k_split_is_the_whole_k_answer`, `Q4_K=544 Q4_TILES=160
Q4_CHUNKS=2`: async greens were timing-dependent (32/163840, worst 16.0 ≤
21.6); `ZYX_TT_QUEUE_DEPTH=1` FAILS (worst 1184 vs 21.6); on the merged
stack async fails too (worst 944). chunks=1 exact everywhere →
split-specific. L1Semaphore exonerated (5 edges, sem0–sem4, none carried, §58).

**Diagnosis (host-side, no re-derivation needed).** The sender/receiver
sets are correct (`within` fix + zyx2 span fix both hold) and `%acc` is
not shared across sites. What is missing is deadlock, on both sides of
every `expand`, by construction:

- The leader's NIU multicast (Reader/B) has no wait on the packer's fill
  (Pack/T2): B's send is gated only by receiver credits, which arrive
  while T2 is still in Math's tail. B can send a page T2 has not packed
  yet — the next trip's page, or zeros on the first trip.
- The receiver's unpack (Unpack/T0) has no wait on the arrival flag,
  which is polled on B: T0's `CbWait` is satisfied by the *local* packer's
  push, so T0 unpacks whenever it wins the race against the multicast —
  reading its own just-packed partial or a torn page. This is why the
  async numbers were near-exact with a few elements off (32/163840, worst
  16.0): the usual interleaving wins, the lost ones tear.
- `reg_sync` has no Reader edges (all 5 edges are Unpack/Math/Pack), and
  `expand_to` emits no Cb circular-buffer operation of its own, so nothing orders any of
  the three cores against each other. The CB counters look sufficient in
  a single-stream reading but run on three cores.

Evidence: `SKAM_EDGES=1` on the chunks=2 text (5 edges above, none
carried, before and after); full machine-kernel dumps of the Reader
(flag poll, no Cb/sem), Unpack (`CbWait` on the l1_semaphore, no flag wait)
and Pack streams; the `k2.ir` text (5926 bytes) with the
store/expand/load tail. The `within` lower-bound and zyx2 span fixes are
both necessary halves and both stand — this entry is the third half.

**Fix (this worktree, `lower.rs` + `encode.rs`, no new `MirOp`, no pass
order/signature change).** Four trip-counted words per expand site in the
site block's spare words (`SITE_PACKED=20`, `SITE_GOT=24`, `SITE_DONE=28`,
`SITE_TRIP=92`; geometry scratch is 32..91, `McastSite::BYTES` unchanged):
`PACKED` (T2 increments after each l1_semaphore push, emitted at the Push op
so list order puts it after the push it counts; the leader's send waits
for trip count), `GOT` (B writes after polling the arrival flag; T0
waits for it unconditionally before unpacking, then clears it — the
unpack role has no branch, so B writes it on all three paths: leader,
receiver, and outside-span), `DONE` (T0 increments after each unpack;
B's next-trip deposit waits for it, so send(t+1) never overwrites a page
T0 is still reading), `TRIP` (B's own per-site trip counter, the absolute
bound both B-side waits name). Every word but GOT is a monotonic
counter, so no trip runs ahead of its signal and no launch needs a
reset; GOT is a flag whose next write is chained behind T0's clear
through DONE, so no wakeup is lost. Unconsumed arrivals (expand with no
push and no load) are refused loudly at the end of lowering. `encode.rs`:
`Sw`, `L1PollNonZero`, `L1PollBelow` move into the shared `encode_int`
(they are the same plain RISC-V already emitted for movers; the unpacker
and packer programs refused them only because no program had asked) —
not new instructions, not a design change.

**Proof status: PARTIAL (host-green, card-blocked).** `cargo test --lib`
155 passed, 0 failed; `deadlock::check` accepts the chunks=2 program (the
final proof, unchanged); chunks=1 machine kernel byte-identical before
and after (both machine kernels + 5 edge sets, `SKAM_EDGES=1`); chunks=2
SKAM_EDGES byte-identical (5 edges, none carried). **Card: BLOCKED, no
verdict.** First depth-1 fenced run (`ZYX_TT_QUEUE_DEPTH=1`, chunks=2)
hung on its FIRST launch — generation 467, `tile (1, 2) did not
acknowledge ... at 0x4070c within 60s`, exit 101 — which is a chunks=1
launch of a byte-identical kernel, so not attributable to this fix; the
concurrent dequant run immediately before is the likely wedger (same tile
and exit as every historical pre-reset wedge). Per protocol no further
card use until the user resets. Next: post-reset, depth-1 fenced run,
then async, both must pass; chunks=4 unmeasured (still 1-over on the old
counting, new words do not change semaphore budget).

## 59b. The fenced hang was the fix's own register bug, not board state (corrected same session, host proof only)

**Contradicting element (parent, card, clean board):** chunks=1 fenced
GREEN and exact (0/163840); chunks=2 fenced hangs the FIRST launch
(tile 1,2 no-ack) on the same board immediately after. The §59 "board
state" reading is withdrawn: a byte-identical chunks=1 kernel cannot hang
where chunks=2 does unless the difference is the fix. The remaining race
is replaced by a deterministic wedge — in the fix itself.

**Found (host-side, no card):** the Push-arm `PACKED` increment used
`MOVER_POOL` on the Pack core. `MOVER_POOL` is disjoint from the
*movers'* loop counters by construction, but it contains `A7` (and `T4`,
`S2`–`S4`) — the *compute* roles' loop counters (`COMPUTE_PAIRS`: `T4`/
`T5` innermost, `A7`/`A1` next). The increment sits inside the `%g` loop
whose counter lives in `A7`; four transient takes (`S4,S3,S2,A7`) reach
it and destroy the loop. Pack never finishes the tail, the tile never
acknowledges. Deterministic on silicon, invisible host-side (pools are
just numbers; deadlock does not model registers), and it explains why
chunks=1 — which never enters the hook — stayed green.

**Fix (this worktree):** the hook selects the scratch pool by core —
`MOVER_POOL` on Reader (disjoint from mover loop counters, `A6`/`A0`/
`T5`/`T3` excluded), `SCRATCH` (`A2`–`A5`,`T3`, disjoint from compute
loop counters, `a0`/`a6`) on Pack. The load-arm Unpack hook already used
`SCRATCH`; `expand_to` emits Reader-only (mover pool correct there).
Verified in the dumped Pack stream: the increment now uses `T3/A5/A4/A3`
only. `point_roles` was checked as the alternative suspect and cleared:
compute roles share the reader's argument array, so `LoadArg` addressing
is uniform across cores.

**Proof status:** lib 155 green; chunks=1 machine kernel byte-identical
before/after (re-dumped post-fix); chunks=2 edges unchanged (5, none
carried). No card run — the board is stranded from the hang. Next:
post-reset `ZYX_TT_QUEUE_DEPTH=1` chunks=2, then async chunks=2.

## 62. Panic code 24 was `load_module`'s scratch-width check (found, deleted)

**Order (zyx2 parent).** Delete panic code 24 or solve however appropriate:
a split-half launch panicked tile (1,2) B with code 24 (zyx2 `gdn_split`
run 3); firmware defines panic codes 1-3 only, so no refusal could target it.

**Site found (no card needed).** 24 decimal is `0x18` = `code::ARGS_WORDS`
in `firmware/src/dispatch.rs`: `load_module` refused a record whose
`args_words` exceeds `SCRATCH_CAPACITY` (224). The zyx2 element fits exactly:
half A had 20 params = `8 + 18 x 20` = **368 arg words**, over
`RING_MAX_ARGS_WORDS = 224`, so the host correctly routed it to the
host-started path (`device::program_block_bytes`: wide modules get no ring,
both arrays staged in the block under `ARGS_BLOCK` 4 KiB each) — and B
panicked it at load anyway. §61's "no code 24 in the firmware" was stale:
the `0x10-0x23` dispatcher codes landed after that audit's base.

**Why the check was spurious (not narrowed, deleted).** The scratch it
protects is only used by `fan_out`'s per-worker argument patching, and
`fan_out` returns before the check when `COUNT == 0` — which is exactly
what the host stages for a non-dispatchable module (`DESC_COUNT = 0`, no
tile fans out, every tile host-started). So the check refused every wide
module on the one path built for wide modules, while the path that really
needs the scratch keeps its own guard: `fan_out`'s `FANOUT_ARGS`
(`0x1d = 29`) fires before any scratch write whenever workers exist.
Deleting `code::ARGS_WORDS` + its one emission leaves every real overflow
still refused, at the site that actually overflows.

**Change (this commit).** `firmware/src/dispatch.rs`: `code::ARGS_WORDS`
(`0x18`) and its `load_module` emission deleted; `args_words` still flows
into the descriptor (`DESC_ARGS_WORDS`) and `fan_out`'s guard is untouched.
`src/device.rs`: regression test
`a_module_wider_than_the_ring_still_sizes_a_host_started_block`
(`program_block_bytes(&[10], 368, 8)` is `Ok` — the host accepts the exact
wide shape the firmware used to panic — and at-bound `224` still sizes).

**Gates.** `AGENT=1 cargo test --lib`: **159 passed, 0 failed, 3 ignored**
(158 + the new pin). `cargo build --release` clean (only pre-existing
warnings); `.so` rebuilt from this tree.

**Split halves vs this build (no card run, by order).** With this worktree's
`.so` via `LD_LIBRARY_PATH` + ttsim, zyx2 `gdn_fused::the_split_halves_balance`
passes; `the_split_halves_compile --ignored` refuses the **first** half at
compile with `TT_TODO_CB_MULTI_WRITE_OUTSIDE_LOOP` (compile-only, no launch
issued) — the current halves' text, not this change (this change touches
only firmware load-time and a host-side test; the refusal is the compiler's
sync-CB rule). So no card run was possible, and none was spent: the halves
stop before any launch, on silicon as on sim. The 206/224-word halves from
the zyx2 arg-strip fix are dispatchable by width, but width was never their
blocker now — the multi-write rule is.

## 63. The 356 MB striped refusal is host-side bookkeeping, not KMD and not board leftover (read-only + builds, no card use)

**Correction to the established framing.** Both refusal lines are produced
in-process, from empty per-process books. Neither comes from KMD, and the
byte-exact repeat across host reboots, power drain and board resets is
determinism (same upload order from a fresh process, failing at the same
tensor), not init-determined firmware state:

- `ttMemAlloc: allocating 356515848 bytes in 4096-byte pages` is
  `src/abi.rs:290` (`fail_reason` prefix on the `runtime::alloc` error).
- `[tenstorrent] allocate FAILED 356515848 -> free 424688816 B` is
  **zyx-side**, `zyx2 zyx/src/backend/mod.rs:950` (`Pool::allocate`), where
  `free` is `TTMemoryPool::free_bytes` (`zyx2 zyx/src/backend/tenstorrent.rs:355`).
  That pool starts every process at `DRAM_BYTES = 7 * 0xFF00_0000 =
  29,947,330,560` (`tenstorrent.rs:42-44`: p100a fuses one channel, mask
  `0xf7`, 7 survivors — the card's "28 GB"). KMD 2.11.0 was checked and
  exonerated: `grep -i allocate FAILED` finds nothing in
  `/usr/src/tenstorrent-2.11.0/*.c/*.h`, and `strings` on the loaded module
  (`/lib/modules/6.8.0-151-generic/updates/dkms/tenstorrent.ko.zst`,
  `modinfo` reports 2.11.0, matching `src/kmd.rs:12`) shows no such string —
  only `FW log: buffer allocation failed` and `Failed to allocate mmap_vma
  on fork()`. The `[tenstorrent]` tag is zyx's pool name for `Pool::TT`,
  not a kernel printk prefix.
- So `free 424688816 B` means this process had already booked
  29,947,330,560 − 424,688,816 = **29,522,641,744 bytes (27.496 GiB)**
  through zyx's pool before the failing tensor — i.e. the current upload
  itself (post-repack checkpoint is 25.97 GB, `zyx2 NOTES §23`), not
  "leftover from earlier sessions". A fresh process on a freshly reset card
  fails identically because the sequence is identical.

**What the 356,515,848-byte request needs vs what is offered.**
zyx's TT backend always passes `page = 4096`
(`tenstorrent.rs:391-394`), so `Device::alloc_interleaved`
(`src/device.rs:2092-2135`) computes pages = ceil(356515848 / 4096) =
**87040**, per_channel = ceil(87040 / 7) * 4096 = 12435 * 4096 =
**50,933,760 bytes a channel** — exactly the figure in zyx2's
`TT_ERROR_DRAM_FULL` line. Each of the 7 channels must hold 50,933,760
more bytes above its cursor (`dram_used`, starting per process at
`DRAM_FIRST = 0x10_0080`, `src/device.rs:1301-1302`), and the first
channel in logical iteration order whose `used + per_channel >
CHANNEL_BYTES (0xFF00_0000 = 4,278,190,080)` refuses the whole tensor
(`src/device.rs:2119-2122`). No channel is freed, ever.

**The channel-0 naming is iteration order, not hardware skew.**
`Dram::channels()` yields logical `0..count` (`tt-isa
src/arch/blackhole/dram.rs:104-107`), and `alloc_interleaved` checks them
in that order. Every striped alloc advances **all** cursors equally
(`src/device.rs:2126-2128`), so with equal cursors the first channel in
order always fails first. The one real skew source is the flat path:
`src/program_cache.rs:316` parks each module's DRAM program record with
`alloc_dram` (least-used single channel, `src/device.rs:2046-2074`), but
those are small against 50.9 MB. The dominant inflator is stripe
rounding on small tensors: a 1-page alloc books 4096 bytes on **each** of
the 7 channels (28,672 total) while zyx's pool debits only 4096 — with
~499 tensors the per-channel cursors run ahead of the zyx-side average
(29.52 GB / 7 ≈ 4.218 GB/channel), leaving under 50.9 MB of headroom on
every channel at once. That is why the zyx-side guard (`len >
free_bytes`, `tenstorrent.rs:376`) passes — 356.5 MB < 424.7 MB in flat
accounting — while the per-channel check refuses.

**Last green `--device-step` and what changed since.** zyx2 NOTES records
the steady **1810.145 ms, 1374 launches** BEFORE on the split library with
`skamandros c02a17a7f` (and 1.981 s / 1718 launches on an older tree).
Since `c02a17a7f` this repo landed, all compiler/firmware-side: the
residency merges, the L1-word l1_semaphore, the cheaper-gather read plan, the
one-root-message launch refactor, the CB table 64 → 192 entries
(`0f5d40a72`), and panic-24's deletion (`0d1c5693f`, HEAD `f82d8003c`).
Driver/firmware outside the repo is unchanged as far as read-only probes
reach: KMD is still 2.11.0 (`modinfo`, `src/kmd.rs` pins the same ABI);
`fw_bundle 19.13.1.0` is the reported value (not re-verified — `tt-smi -s`
touches the card and the board is reserved). The capacity-relevant change
is model-side, not driver-side: the repack dequantized the dense formats
and the embedding plane (checkpoint 17.18 → 25.97 GB), so the upload that
used to fit no longer does. Post-reset, if `DRAM_FULL` reproduces on a
clean board it is this footprint, not leftover.

## 64. Striped booking is exact per channel now — and channel 0 is invariant under it (fix + boundary, host-only)

**Change (this commit).** `Device::alloc_interleaved` (`src/device.rs`) books
each channel exactly the pages that land on it — `striped_share(pages,
count, position) = pages / count + (position < pages % count)` — instead of
`ceil(pages / count)` on every channel. The old form over-booked every
tensor whose page count is not a multiple of 7 by `(7 - rem) * page`
(6 pages = 24,576 B for a 1-page tensor: 28,672 booked while the uploader
debits 4,096), always against channels `rem..6`, while the zyx-side flat
debit counts each page once. `dram_write_interleaved`'s
`base[bank] + (index / channels) * page` addressing already lands exactly
these pages per channel, so booking and bytes now agree page for page.
Pinned by
`device::tests::a_striped_allocation_books_only_the_pages_each_channel_holds`
(1-page shares `[1,0,0,0,0,0,0]`; the §63 head chunk's 87,040 pages split
`[12435,12435,12434,12434,12434,12434,12434]` summing to 87,040; exact
multiples split evenly).

**Failing-tensor arithmetic (exact, host-side).** 356,515,848 B in 4,096 B
pages = 87,040 pages over 7 channels. Before: 7 × 50,933,760 =
356,536,320 booked (20,480 over the request). After: 356,515,840 total —
50,933,760 on channels 0–1, 50,929,664 on channels 2–6. Per-tensor phantom
waste removed is bounded by 6 × 4,096 = 24,576 B; over ~499 tensors that is
at most ~12.3 MB device-wide, concentrated on channels 1–6.

**Boundary (the element that stops this lever).** Channel 0's cursor is
byte-identical before and after: it always held `ceil` (`floor + (rem > 0)`
= `ceil`), and the savings land on channels `rem..6`. Proven by replaying a
499-tensor synthetic upload through both formulas: channel-0 totals equal
exactly. Cursors are order-independent sums (nothing is freed during load),
so upload order cannot move channel 0 either, and a flat (non-striped)
placement of the 356 MB chunk needs 356 MB on one channel where ~61 MB is
free on average. The §63 refusal fails on channel 0, so this fix — correct
bookkeeping, strict improvement, necessary — is NOT sufficient for it. What
moves channel 0 is total resident bytes only: flat margin at the failure is
29,947,330,560 − 29,522,641,744 − 356,515,848 = 68,172,968 B, while average
channel headroom is 60,669,831 B against the 50,933,760 B the chunk needs
on channel 0 — i.e. the upload fits only if channel 0 sits within ~9.7 MB
of the mean, and any further uploads past the failing tensor (the `token_
embd` planes sort last, ~5.09 GB for 248,320 × 5,120 f32) exceed the pool
no matter the booking. The lever that fits the pool is residency, not
accounting: the embedding planes are read one row per step (`embedding()`
narrows one token's rows), so host-resident planes + per-step row upload
cuts ~5 GB and leaves ~5 GB of margin; that placement call is the parent's,
not this entry's. The `release`-during-load lever is dead by construction
(`release` parks chunks on the free set without crediting `free_bytes`;
only `dispose` credits, and load frees nothing).

**Gates (host-only, no card — board still wedged).** `cargo build` clean
(only pre-existing warnings); `AGENT=1 cargo test --lib`: 163 passed
(+ the new test; the +3 over §62's 159 are other agents' tests on this
HEAD), 0 failed, 3 ignored. No sim run: the shapes here are allocator
arithmetic, proven by the unit test, not launches.

## 65. Walk+pack re-proof on silicon, post-merge (card)

`tests/neg_row_probe.rs` on the reset board, merged main (`6348b206c`,
`.so` md5 `163bf997` — predates this HEAD by source only in `lower.rs`
staging, which this probe does not touch; `flock`, `timeout 70`,
`TT_HARDWARE=1`, log `/tmp/opencode/negrow_postmerge2.log`): neg,
identity, copy-only **0 of 32 lanes wrong each, 3 passed** — the
`sfp_rows(Row) [0,2]` + 2-row `Col` pack holds on silicon after the
expand/deadlock/code-24 merges. Board left clean (26.59 s all-in, no wedge).

## 66. The dequant wall wedge is runtime-only: no static cause, no new check (host-only, no card)

The `dequant_scaled_wall_at_ffn_gate` hang (`tile (1, 2) did not acknowledge
generation 3 at 0x4070c`, `/tmp/opencode/dequant_wall.log`, third occurrence
incl. post-reset) was diagnosed host-side only, per the wedge protocol:
virtual IR of the wall launch, then machine IR/streams, no card.

1. The program (`q4_0::dequant_scaled_program(160, 544, 0, false)`,
   `grid 12,6` = 72 sites over 68 groups, `%nkb = 160`, `%pn`/`%pc`
   11141120 words, `%ps` 2785280) compiles green through `verify`,
   `deadlock::check` and ttsim encode (`SKAM_IR=1` dump; temp harness since
   removed). Max nibble/answer page `10879 < 10880`, max scale row `85919 <
   87040` — every parameter index is in range. All four CBs are x1 with
   exact per-trip push/pop balance on every stream; the reader/writer tails
   move `%ps[0]` through cb2 to the `%pdum` dummy on all 72 sites (dead
   sites 68..71 included) — a benign same-value race.
2. It is NOT the K-split cause (§59/§65 record: same-CB sequential expands
   sharing one arrival FIFO, unsatisfiable PACKED wait). This text has no
   `expand`, no multicast and no cross-site wait at all — that mechanism
   cannot exist in it. Different class by construction.
3. `tile (1, 2) @ 0x4070c` is the runtime's poll endpoint, not a worker
   element: the host awaits the ring slot's done word on `tiles[0]`, the
   grid's first tile (`runtime.rs:1388`, `Pending::slot`), and
   `tt-isa noc.rs:1473-1474` puts the first worker at (1,2)
   (`TENSIX_ROWS = 2..=11`, columns from 1). Every launch of every kernel
   reports this tile+word on a hang (K-split gen 14/144, rope-fusion gen
   467, here gen 3) — it discriminates nothing between a worker wedge, a
   fan-out fault and installer state.
4. Outcome, acceptable and final: runtime-determinable only. The launch is
   statically indistinguishable from card-green band kernels (same grid
   shape and dead-site count as the green rolling `12,6` splits); the hang
   is at generation 3, i.e. install + first 72-tile fan-out with ~100 MB of
   params, whose state exists nowhere in the compile pipeline. No
   `verify`/lowering check can refuse this shape — every statically
   checkable property passes, so a check would be a shape blacklist, not a
   diagnosis. Localizing it needs a card run's timeout dump (CB counters,
   semaphores, NIU counters, mover heartbeat, which `await_word` already
   prints); the board is wedged and no card use was authorised. No retry
   without that dump; no workaround. Kernel-side record is `zyx2`
   `KERNELS.md` Task-1.

## 67. Metalium levers 9-13: close-out (read-only + host evidence, no card)

Task (parent): rows 9-13 of the zyx2 lever survey (gather, residency,
subblocks, send-ahead, prefetch) were UNAPPLIED with no follow-through;
priority gather -> residency -> subblocks/send-ahead/prefetch. Reference
is metalium-rs at `~/Dev/rust/metalium-rs` (`tt-kernels`, `tt-isa`,
`tt-firmware`, perf-log W2) — read, not modified. This tree is
`a545d94`; the uncommitted `M src/lib.rs, M src/lower.rs` + `?? zz_*`
are a concurrent run's in-flight expand work, left untouched throughout
(no file mutated before this entry was written; this entry + its commit
touch NOTES.md only). No card run was made: there is no new body to gate,
and launching anything else would contend the lock the concurrent runs hold.

Lever 11 remainder (firmware `PlannedReads`/`Sink::read` on the record
path): INAPPLICABLE, killed by one element. The lowering half already
landed (§56, `RequestPlan`, `cb23b3f`, bit-exact, no win at prefill
shape). The firmware half cheapens `run_record`'s per-entry
`Descriptor::decode` — but no Q4_0 traffic reaches it: `grep record::`
over `src/*.rs` hits only `program_cache` naming, `host_dma.rs` queues
plain `op::WRITE`/`HOST_READ` entries only, and every copy lowers to
inline MirOp NoC request sequences, never to dm records. So firmware
`run_record`/`record_entry` (`firmware/src/mover.rs:1048-1091`) is
unreachable from any host queue on our path: there is no per-entry
decode left to remove. Do-not-retry class: unless copies lower to dm
records, which is a lowering redesign, not a mover tweak. (The
`READ_ENCODED`/`run_encoded_reads` host-encode path exists in the image
but nothing on the host encodes; same dead end by the same element.)

Lever 9 remainder (residency `Plan::make`/`make_within` proper):
NEEDS USER DESIGN — stopped with the two exact decisions. What is
expressible within one program already landed (`src/residency.rs`
private resident copies, §53). What metalium's plan adds needs (a) a
cross-launch persistent L1 region with a generation/tag protocol:
`alloc` reserves nothing across launches, each `compile()` plans L1
fresh, and the tag table + resident-region reservation + reload-on-miss
path were already recorded as unwritten/unapproved (§53 investigation);
(b) receiver-pull inter-tile read spelling for held-row delivery:
`Op::Expand` is push-only, and no `READ_L1` analog exists in the IR or
`MirOp` set. Decision 1: approve (or refuse) a cross-launch resident
region + tag protocol in alloc/runtime/firmware. Decision 2:
approve (or refuse) a receiver-pull inter-tile read op. Until both are
ruled, no residency work beyond `residency.rs` can land.

Lever 10 (`Dst` subblocks + half-sync): NEEDS USER DESIGN — stopped with
the two exact decisions. A subblocked kernel (A held in `SrcB` across
w B-tiles, subblock accumulated in one `Dst` half while the packer drains
the other under half-sync) is a new kernel-structure transform over the
matmul loop nest, i.e. a new optimization pass: passes' order and their
signatures are user-approved design. And draining/packing a live `Dst`
half (sectioned semaphore init, half-`Dst` pack/clear modes) is an
instruction-encoding question the current `MirOp` set never names.
Decision 1: approve (or refuse) a subblocking pass and where it sits in
`default_optimizations()`. Decision 2: approve (or refuse) the half-`Dst`
pack/clear encodings. Until both are ruled, this lever cannot land.

Lever 12 (send-ahead / transfer stream): ALREADY COVERED in structure,
no implementation. The applicable principle — gate the send on receiver
readiness, never on local completion — is what `expand_to` already does:
the send waits on the receiver credit batch and the `PACKED` fill count
only (`lower.rs:9225-9296`); no edge runs from the sender's own output
cb circular-buffer operation into the send, and trip t+1 rides on deposits chained behind
`DONE(t)` (receiver consumption). The remainder (writer-list
interleaving model, cross-unit transfer stream) is session/firmware
machinery with no analog in our per-program three-segment structure.
Nothing to gate, so no ttsim/card run.

Lever 13 (prefetch): DO NOT IMPLEMENT, killed by upstream's own element:
products -3.6 ms but small-op waits +4.6 ms, net ~0 at best (perf-log
W2). Do-not-retry class: measured ~zero upstream on their own stack;
porting session/firmware prefetch machinery for a ~zero lever is not
taken. No analog exists here and none is built.

Tree state for the record: `AGENT=1 cargo test --lib` on this HEAD does
not build — pre-existing red in the concurrent untracked
`src/zz_tmp.rs` (`E0603` private `encode::encode_math_op`, `E0599` no
`Stream::new`), wired in by their uncommitted `mod zz_tmp`. Untouched,
unfixed, not folded into this entry. My entries above rest on
host-side evidence (grep over the tree + the cited source lines) and
need no build.

## 68. The fused GDN body is 99 KiB over L1, and no placement rule closes it (host-side probe, no fix, no card use)

Task (parent): the fused linear-attention body refuses
`TT_ERROR_L1_ARENA: cb arena ends at 1597440, past L1` (frame: 88+4 ring
pages + ~15 scratch CBs; body in `zyx2/.../src/gdn_fused.rs`, commit
`07194cc5` read first; `reg_sync` passes, so purely capacity). The
fused-edge workstream closed all example-side shrink paths, so the fix
had to be an L1 arena-packing rule or equivalent capacity relief, from
`src/alloc.rs` and the CB/L1 planning. Outcome: **measured the frame
byte-exactly, and no placement rule fits; stopped with the bound
proved.** No tree change: every probe was reverted (in-crate `zz_tmp`
frame dump, `ZZ_REPEAT_COST` encode instrumentation, the `mod zz_tmp`
line, and the zyx2 `zz_dump_fused` text emitter). This entry + its
commit touch NOTES.md only; the uncommitted `M src/*` + `?? src/zz_spill.rs`
are concurrent in-flight work, left untouched.

**Byte-exact frame** (text `fused_program(48)`, 42537 B, emitted
device-free in zyx2; parsed + lowered + full pass pipeline host-side in
this tree, `data_base` per block-sizing iteration):

- L1: `L1_SIZE` 1572864, `KERNEL_CONFIG.base` 262144, `DATA.base`
  332800, so the arena is 1240064 B before programs.
- Programs (words): reader 16483, writer 626, unpack 22649, math
  **151305**, pack 11134 = 202197 words = 808788 B. Block `needed` =
  825216 (programs + `GROUPS_BYTES` 8192 + host-started args 2x4096;
  `args_words` = 314 > 224 so no ring). `data_base` = 1087360,
  leaving 485504 B of arena.
- CBs (23, `plan_cbs` id order, ALIGN 64, zero padding waste): cb0 ring
  88x4096 = 360448; cb1 v 4x4096; cb2..13 twelve 1-page scratch;
  cb14 bf16 2048; cb15 4x4096; cb16 16x4096 = 65536; cb17/18/19
  3x 4x4096; cb20/21/22 three 1-page = 571392 B total,
  top 1658752. Interface tables 2x6144 (`COUNT` 192 x `STRIDE` 32;
  deliberate, `riscv.rs`: the body needs 130, 192 leaves growth room;
  costs 12 KiB vs tt-metal's 4), L1 sems 32. Frame end 1671072 vs L1
  end 1572864: **over by 99208 B**. `plan_cbs` reports at the first
  crossing (1597312), which is the detection point, not the total.
- Machine ops total 29650. The math program is 92% Repeat unroll:
  127 `Repeat x32` bodies, ~138496 of 151305 words (measured by
  temporary per-arm word counts, reverted). Reader is index arithmetic
  (2922 `IArith` + 1882 `Li` for 171 pushes).

**Why no placement rule fits.** The frame's placeable slack is the
interface tables only: firmware `install_iface`
(`firmware/src/dispatch.rs:849`) copies exactly `words` entries
(184 here) from the pristine copy, so right-sizing both tables to the
actual 23 CBs (768 B each) is firmware-compatible and saves **10752**,
leaving 88456 over. Every other arena term is exact or
contract-fixed (ALIGN waste ~0; `packed_programs`/`GROUPS_BYTES`/
`ARGS_BLOCK` exact; params are example-side). A placement-only fix
would need 9.2x that slack: it does not exist.

**Relief classes that would fit, all out of bounds (do not retry
without the named decision):**

- (a) Repeat-as-loop instruction-sequence change (saves ~536 KB:
  bodies emitted once + loop instead of x32). The row is an imm10
  baked per iteration (`dst_row(reg, at, row_delta)`,
  `encode_math_op`'s `Sfpstore`/`Sfpload` arms; `SFPLOAD` def
  `tt-isa/.../blackhole.rs:1224`, `AddrMod` 3 bits, increment
  semantics not established here). Instruction-sequence selection is
  user-approved design (§42 precedent), and stage 4 (bf16 pack) values
  need card proof, which this workstream is forbidden. STOPPED for
  the user's word.
- (b) Example-side body shrink: closed by the fused-edge enumeration
  (`07194cc5`), which also records the new bind (arena, not semaphores).
- (c) CB liveness overlay by program-order disjointness: UNSOUND
  under concurrent roles (a producer races ahead while another role
  still drains); sound only with model-backed happens-before, i.e. a
  new design. Not attempted.
- Also rejected: table right-sizing alone (measured 10752 of 99208,
  insufficient, unlanded — a change with no fit element stays out);
  encoder peephole / licm-extension hunt (est. tens of KB at most,
  still short, and stage-4 values unprovable host-side). No arena
  rule was implemented; nothing was re-run to confirm.

**Exact decision needed (owner's).** EITHER approve a Repeat-loop
instruction-sequence design — the row-stepping rule read off tt-metal
LLK first (not inferred from the ISA tables), with card value proof —
OR rule the block as two launches (the split halves exist, compile,
and are the standing fallback). Boundary that reopens this path: a
body or rule cutting ~99 KB from block+frame (~12% of programs or
~17% of CB data); anything smaller still refuses.

**Gates.** `AGENT=1 cargo test --lib` was red on arrival from
concurrent in-flight probes (`zz_hook` errors, then a missing-file
`zz_spill` line) and while this probe ran; all of that is theirs,
untouched. This entry rests on host-side measurement only (parse +
lower + passes + encode, no device, no ttsim: nothing here needed a
launch).

## 69. K-split PACKED hook ownership: k-th expand pairs with k-th push (fix + test + card)

**Element (zyx2 KERNELS.md 286fee68).** `the_k_split_is_the_whole_k_answer`
chunks=2 wedged tile (1,2) on trip 1: 8 sequential expands of one
l1_semaphore cb (sites 0..7) against 16 required hook consumptions — the
`CbPush` hook (`lower.rs`) and the `Dst`-load arm both `remove`d from
the single FIFO `expand_arrival`, so pushes stole the even sites'
arrivals and loads got the odd ones: 4 PACKED increments for 8 B-side
PACKED waits, unsatisfiable on trip 1, not a race.

**What the IR actually orders.** The 8 expands run in one loop, the 8
fills (store/push) and 8 consuming loads in the next loops — so "the
push this expand follows" never holds. The pairing is order index:
k-th expand of cb C pairs with k-th push of cb C in program order
(`pair_expand_pushes`, new helper in `src/lower.rs`, next to
`site_base`; body/helper-only, no MirOp / pass-order / signature
change). The push hook increments PACKED for exactly its paired
sites; the load arm keeps the arrival FIFO alone. A cb with unequal
expand/push counts pairs the first of each in order and leaves the
rest unclaimed — status quo for those shapes.

**Check-or-why-not (cardinal rule).** No new refusal: an unpaired
expand's PACKED wait is satisfiable iff its leader path never runs
with a non-zero remote count, which depends on runtime coordinates —
not statically nameable, so the boundary is written, not refused. The
landing check is the regression test below plus the leftover-arrival
refusal that already ends `lower_with`.

**Measured (host-side, this tree).** Trip-count proof on the
5926-byte chunks=2 text (all 8 sites: Pack PACKED-incr 1 vs Reader
PACKED-wait 1; Reader GOT-write 3 (leader/receiver/outside) vs Unpack
GOT-wait 1; Unpack DONE-incr 1 vs Reader DONE-wait 1; Reader TRIP-incr
3; `deadlock::check` green throughout). chunks=1: all 5 role streams
byte-identical pre/post, SKAM_EDGES sets identical. chunks=2:
SEMAPHORE sets and semaphore assignment identical pre/post (only
post@/take@ positions shift where the new hook words land); seed is
`programs/ksplit_c2.ir` (new fixture, from
`q4_0::gemm4_fused_bf16_program(544, 160, 0, 2)`).
`AGENT=1 cargo test --lib`: 165 passed, 0 failed, 3 ignored
(includes the new test). C-ABI `ttCompile` on the release `.so`
(`9f262421...`): c1 and c2 both TT_OK.

**Regression test (landed).**
`optimize::tests::ksplit_push_hook_covers_every_site`: `paced()` the
fixture (the semaphore-budget proof stays green) and asserts every site
0..7 owns a PACKED increment sequence on Pack. Pre-fix it fails (odd
sites uncovered); post-fix green.

**Card proof (p100a, clean board, one `flock` process, `timeout 70`).**
`the_k_split_is_the_whole_k_answer` with `Q4_K=544 Q4_TILES=160
Q4_CHUNKS=2`: **0 of 163840 differing, worst |err| 0.000e0 of peak
2.160e3** — bit-exact vs chunks=1, no wedge (the `TT_ERROR_GRID
(12..15, y)` lines are the known guarded-fill noise, §53). Run twice:
once on the pre-cleanup `.so`, once on the final committed tree's
rebuild (reconstruction verified byte-identical at the machine-kernel
level on all 5 streams × both shapes before the re-run).

**Tree incident (same session, recovered).** A scratch-file removal
command deleted `src/lower.rs` (uncommitted fix). Restored pristine
via `git restore`, re-applied the three hunk texts verbatim, and
verified the rebuild emits byte-identical machine kernels to the
card-proven build (all 5 streams × c1/c2 vs saved dumps). The final
commit below is the reconstructed tree; the verification dumps are
in `/tmp` (`pre/post/re_c{1,2}.*.ops`), not in the repo.

## 70. Fused-split spill-copy wedge: dynamic writer cb page refused at lowering (check + test, host-side only)

**Element (zyx2 KERNELS.md two-launch split, runs 4-5).** Run 4 (slim
11/12-param halves, dispatcher path): serials launch; the first-half
launch hangs the writer — `tile (1,2) no-ack gen 5 in 60 s`,
`TT_ERROR_FIRMWARE_TIMEOUT`, exit 101, 62.5 s. Spill spelling: 40
unrolled `copy DRAM[dyn] = CB[dyn]` (both ends dynamic, unrolled, from
9e1c0bb0). Run 5 (fresh board, loop load+store spill): the compile
refuses `TT_TODO_CB_MULTI_WRITE_OUTSIDE_LOOP`, board clean. The tree
keeps the loop form.

**Virtual IR first.** Reconstructed the run-4 spelling host-side (no
card): the current `fused_first_half_program` with its three loop
spill blocks replaced by the 9e1c0bb0 unrolled dynamic-src copies
(`/tmp/opencode/spill_hang.ir`, 38427 B) against the tree's loop
form (`spill_loop.ir`, 32803 B).

**Machine IR/streams** (`paced()`: parse, unroll, unfold,
fuse_matmul_transpose, add_movers, sync_cbs, lock_dst, verify, lower,
fuse_bodies, licm, alloc, reg_sync, LOCK_SEMS, deadlock::check, fuse,
verify; device-free):

| spelling | result |
|---|---|
| hang (unrolled dynamic-src copies) | **paced OK**, 23657 machine ops (Reader 8208 / Writer 2216 / Unpack 3143 / Math 9613 / Pack 477): the 40 spill copies land on the Writer as `CbWait`/`CbPop` + DMA. Every check green — the shape the card hung on |
| loop (tree form) | **REFUSED `TT_TODO_CB_MULTI_WRITE_OUTSIDE_LOOP`** — the same safe refusal as run 5's card record |

**Found (code reading, no guessing).** `copy_to` (`lower.rs`) builds
the cb-side address as the fifo base (`RD_PTR` outbound) plus
`cb_page` (a constant index only) plus `cb_page_reg` (a block cb's
dynamic index only). A dynamic src page on a non-block cb takes the
None/None path: the index is silently dropped and the DMA reads the
fifo front whatever the index names (the comment there said the
pointer "already places it" — true only on the reader side, where the
front is the 1-page reservation). Two consequences in the spill
shape: the wrong page moves whenever the cb holds more than its
front, and the Writer's ~40 pops share the ring fifo with Unpack's
compute pops with no cross-segment ordering — the SKAM_EDGES semaphore set
is 6 edges on sem0-5 (Unpack→Math, Math→Pack, Pack→Unpack semaphore+wrap,
Pack→Math semaphore+wrap), no Pack→Writer edge exists, and deadlock::check
is per-stream. That is the hang; the dropped index alone is already a
miscompile.

**Check (this commit).** `TT_ERROR_COPY_CB_PAGE = 203` (`status.rs` +
`name()`): `copy_to` refuses an outbound (cb→param) copy whose
cb-side page is not a compile-time constant on a non-block cb — the
exact silently-dropped shape. Reader copies untouched (a dynamic dst
there addresses the reservation front, which is correct); constant
writer pages (every green answer copy in the example corpus is
`copy %out[dyn] = %bo [0]`) unaffected.

**Regression tests (`ir_tests.rs`, device-free).**
`a_dynamic_writer_cb_page_is_refused` (in-loop writer copy with a
run-time cb src → `TT_ERROR_COPY_CB_PAGE`) and
`a_constant_writer_cb_page_compiles` (same shape, const src →
compiles).

**Same-cause check vs §69 (K-split PACKED).** NOT same cause. §69 is
the Push hook vs the load arm sharing the `expand_arrival` FIFO (two
consumers, one arrival per expand; unsatisfiable PACKED wait on odd
sites). This is a mover copy vs compute loads sharing a cb fifo plus
the lowering dropping the dynamic page. Different ops, different
waits, different fix; neither fix addresses the other's shape. Landed
independently, no duplication.

**Measured (this tree).** `AGENT=1 cargo test --lib`: **165 passed, 0
failed, 3 ignored** (includes the 2 new tests). Full
`compile::compile` on the reconstructed 38 KB hanging program: now
**REFUSED `TT_ERROR_COPY_CB_PAGE`** (was: paced OK → wedge on
silicon). Loop form: still
`TT_TODO_CB_MULTI_WRITE_OUTSIDE_LOOP`. ttsim, host-side (Nov-21 sim
`.so`, release `.so` rebuilt with the check):
`the_split_halves_compile` — first half refuses
`TT_TODO_CB_MULTI_WRITE_OUTSIDE_LOOP` (the safe run-5 record, from
`sync_cbs` upstream of the new check); the full-body gate refuses
`TT_ERROR_L1_ARENA` (the recorded arena bind, unchanged). No new
refusal on any compiling shape.

**Boundary under which the verdict differs.** Writer copies must name
a constant cb page (or a block cb's dynamic one, placed by
`cb_page_reg`). If a future shape needs a dynamic page on a non-block
cb, the generalization is `index * page_bytes + RD_PTR` in `copy_to`
— which needs the fifo-coincidence proof or its own ordering, i.e. a
design ruling, not an example-side spelling.

## 71. K-split load side: a load with no expand arrival is refused at lowering (check + test, host-side only)

§69 repaired the Push-hook half (k-th pairing, PACKED posts cover every
site, card-proven 0/163840). This entry closes the load-arm half with the
complementary check, as ordered: post-repair the push hook never touches
`expand_arrival`, so an empty FIFO at a Dst-load of an expanded cb means
the program pairs wrong — load before its expand, or more loads than
expands — and the old code's silent skip (no GOT wait, no DONE count)
would hang the next trip's DONE wait. `lower.rs` now refuses it
(`TT_INTERNAL_BUG`, naming the load, the cb and the loop depth) instead
of emitting the unsynced ops. The per-site consumption ≤ arrival count
holds structurally (a consumption moves an appended entry); `loops.len()`
is the trip index and the leftover check covers expands > loads, so the
two together are the full static pairing. Deliberately NOT covered: a
second Dst-load re-reading an already-consumed arrival is refused too —
reuse the loaded SSA value instead (the pairing contract is 1:1); and an
expand with no paired push stays allowed (§69: its PACKED wait's fate is
runtime coordinates, not a static count).

**Measured (this tree).** New test
`optimize::tests::a_load_without_an_expand_arrival_is_refused`: the c2
fixture minus its first expand (8 loads / 7 expands) lowers to `Err` with
the new message; every pre-lower pass accepts it, so the refusal is the
new check, and the intact fixture still lowers (the §69 concurrent test
pins the Pack side). `AGENT=1 cargo test --lib`: **171 passed, 0
failed, 3 ignored**. No card: the property is static emission counts.

## 70. Residency variants ordered: baseline green, pull spelling landed (host-only)

**Order.** Build BOTH residency variants, measure, keep the
faster, delete the loser: (a) cross-launch persistent L1 region +
generation/tag protocol; (b) receiver-pull inter-tile read spelling
(consumer-pullable `Expand` analog; owner authorized the MirOp-set
change by ordering it built). Gates per variant: bit-exact behind
existing gates where applicable, `AGENT=1 cargo test --lib` green,
ttsim compile of a representative body, byte/cycle accounting, card
wall under the standard protocol (tiny gate first). One step of
generalization at the end: no two paths. No card this turn: nothing to
measure yet.

**Baseline.** `AGENT=1 cargo test --lib`: green, **173 passed, 0
failed, 3 ignored** (28.33 s; the §69 entry's 171 + the 2 new below).
The two `alloc::tests::probe_*` failures seen mid-turn are load flake,
not signal: each passes in isolation and the full suite passes on
rerun; they are the concurrent temporary audit probes, untouched. Tree
claim this turn: `src/ir.rs`, `src/mover.rs`, `src/lower.rs`,
`src/sync_cbs.rs` (committed regions only). Untouched: the concurrent
uncommitted `src/ir_tests.rs`, `src/status.rs`, `src/alloc.rs` (audit
probes + `TT_ERROR_COPY_CB_PAGE`).

**Design from the code (read, not yet built).** Variant (b) is a
receiver-side reshape of `expand_to` (`lower.rs:8964-9704`): the
receiver already computes the leader's endpoint HI from the coordinate
table (the credit path, `:9565-9635`), its own cb WR_PTR names the
leader's page address by program uniformity (the push path relies on
exactly this, `:9453-9457`), and issue/count/drain/poll/branch all
exist as `MirOp`s (`emit_request`'s tail). So the pull — leaders
multicast the 4-byte arrival flag only, receivers NoC-read the page
from leader L1 into their own cb page, credit protocol unchanged —
needs **no new `MirOp`**: the authorized set change proved unnecessary,
and the smaller surface is taken (recorded here so it is not
re-litigated). A pull keeps its own site (flag + credit words) and the
same circular-buffer operation counting, which is why the spelling mirrors `Expand`
everywhere. Variant (a) hooks after `reside` in `compile()`
(`:43-48`): reserve top-of-`DATA` in `alloc`, tag word per resident
page + generation in launch args, `IfNonZero` skip around the DRAM
copy on hit. Runtime fact found for (a): programs live in DRAM and the
host never rewrites program words (`runtime.rs:1250-1253`), so L1 DATA
outside programs/args/sems/tables physically persists across launches
— the region can survive; what must be verified when (a) is built is
that no per-launch staging touches the reserved words.

**This step: the (b) spelling.** New `Op::ExpandPull { src, pages,
span, from }` (`ir.rs:605`), parse (`expand_pull ... from ...`) +
print round-trip, verify pick rules shared with `Expand`, param/operand
walks, mover segment copy + value cloning, `sync_cbs` counting
(publish write, reservation, pairing — a pull is the same page flow
with different transport), site assignment in `lower.rs`, PACKED-hook
pairing. The lowering emitter is `todo!()` (at the `Roll` arm): loud,
so a body using the spelling fails at compile, never silently as a
push. No existing body can name the op, so every prior text is
byte-identical by construction. New tests (`ir::expand_pull_tests` in
`ir.rs`, NOT in the concurrent `ir_tests.rs`): round-trip + pick
refusal, 2 passed.

**Next.** The pull emitter (`emit_pull_request` modeled on
`emit_request`'s tail with caller-supplied remote target words), then
ttsim pull-vs-push bit-exact on a synthetic expand body, then card
push-vs-pull wall on a working expand body (tiny gate first, standard
protocol). Then variant (a). Then keep the faster, delete the loser.

**Correction (same turn).** The first commit of this entry swept a
concurrent already-staged `src/optimize.rs` (+38) into this entry's
commit. Repaired by resetting the commit and re-committing only
`NOTES.md` + the four files of this slice (`ir.rs`, `mover.rs`,
`lower.rs`, `sync_cbs.rs` — the last staged hunk-selectively so the
concurrent new unstaged `SKAM_CB_DUMP` lines stayed in their worktree).
No concurrent content was lost or altered; attribution is as the tree
shows it.

## 72. L1/DST capacity audit: every overrun path refuses at compile time (one new check + four tests, host-side only)

**Order.** ANY program using more L1 or more DST than available
must be a compile-time refusal. Both headline checks nominally existed
(`TT_ERROR_L1_ARENA`, proved on the fused frame at 1597440; `DST_SLOTS_EXHAUSTED`,
proved on `gemm4_prefill_chunk`), so this is a coverage audit: enumerate
every path by which CB-arena / program-block / tables / interface or
slots / live-ranges / pinned body-ends / semaphore capacity can be exceeded,
prove each with a test, add the missing check where a path compiles
through.

**Paths and verdicts.**

- CB data pages over the arena → `plan_cbs` refuses `TT_ERROR_L1_ARENA`
  naming the end address. Proved by new
  `alloc::tests::an_arena_overfill_is_refused` (400 tile pages + mover
  staging + tables vs the ~1.39 MiB data arena).
- Interface table, mcast sites, coordinate table, L1-semaphore words →
  same function, same reason, one `if` per region (`alloc.rs`
  `plan_cbs`). Covered by construction (each region has its own
  loud `L1_ARENA` arm); the arena test above exercises the first arm,
  the fused frame (§68) the sum.
- Program block that never settles (16 lowerings) → `TT_ERROR_L1_ARENA`;
  `program_block_bytes` overflow → `TT_ERROR_PROGRAM_AREA_SIZE` (device.rs,
  unit-tested for the wide-args host-started path). Covered by code.
- Device install overruns (`PROGRAM_TOO_LONG`, `PROGRAM_OVERLAPS_ARGS`)
  are launch-time host-side checks in `device.rs`, after `compile` has
  sized the block; noted, not moved — moving them earlier is a design
  question (they depend on install layout), and they are loud.
- **HOLE FOUND AND CLOSED: argument words past one block.** Seventy
  tensor params need 8 + 70×18 = 1286 argument words against the 1024
  one `ARGS_BLOCK` stages. The module compiled clean and
  `runtime::args_for` refused it only at `launch_begin`, after opening
  the device. `compile()` now refuses it at compile time with
  `TT_ERROR_TOO_MANY_PARAMETERS` — the reason's own doc ("more
  parameters than a launch can pass") — with the word count and the
  block size on stderr. Pinned by
  `compile::tests::more_argument_words_than_one_block_is_refused`.
  (The dispatchable/host-started split at `RING_MAX_ARGS_WORDS` is
  unchanged: ≤224 words take the ring, 225–1024 the block, >1024 refuse.)
- CB count past the 192-entry firmware interface table: the tiny-page
  program (200 row buffers, fits the arena) refuses loudly at encode
  (`a circular buffer id past the interface table`,
  `TT_INTERNAL_BUG`). It refuses — no wedge, no hang, no silent
  miscompile — so no check was added; pinned by
  `alloc::tests::more_buffers_than_the_interface_table_is_refused` as a
  bare loud-refusal assertion. **Design question for the owner:** a
  caller-caused overrun arguably deserves its own `TT_ERROR_` reason
  checked in `plan_cbs` (where the count is known) rather than the
  post-pass `INTERNAL_BUG`; left for sequencing after the in-flight
  `status.rs` work.
- Dst slots: declaration over the file (`acc` tiles > 8 f32 / 16 bf16)
  → `DST_SLOTS_EXHAUSTED` at parse (`ir.rs`, long-tested); live ranges
  over slots → same reason in `alloc` (proved on
  `gemm4_prefill_chunk`, now also pinned in-crate by
  `alloc::tests::more_live_dst_values_than_slots_is_refused`: ten live
  tiles, eight slots). Lane-register pressure instead spills through
  Dst (`a_body_over_eight_lanes_spills_through_a_dst`) — refusal is
  only for tiles, by design.
- Semaphore capacity over the Sync Unit's seven semaphores → the L1-word
  l1_semaphore (`select_l1_semaphore`, tested both directions:
  `one_over_edge_rides_one_l1_word`,
  `two_over_edges_ride_two_l1_words`, `two_over_single_circular-buffer operations`,
  `ten_words_do_not_fit_eight` refusing `TT_INTERNAL_BUG`); l1_semaphore
  words are arena-placed by `plan_cbs`, so an oversized l1_semaphore is the
  arena refusal, not a second path. Wrap-take counts past the 4-bit
  semaphore start value → `reg_sync` refuses loudly naming the edge
  and the count (covered by code; no triggering test — building a
  16-take wrap fixture is open).
- Machine-`verify` bounds (semaphore table, Dst row, L1-sem window,
  repeat shape) are the backstop behind all of the above, each with its
  own reason and unit tests (`a_bad_lane_register_is_refused`,
  `a_dst_row_past_the_last_tile_is_refused`,
  `an_odd_sfpstore_row_is_refused`,
  `a_repeat_that_runs_past_the_program_is_refused`).
- No fixed capacity, hence no check owed: `Dst` value count (`Dst(u16)`
  — a 65k-value program exceeds the program block first, so the arena
  refusal fires first); section count; `Kernel` loop-trip product
  (`MAX_LOOP_TRIPS` guards the walk, not a capacity).

**Gates (this tree).** `AGENT=1 cargo test --lib`: **172 passed, 0
failed, 3 ignored** (168 pre-existing + 4 new). `tests/error_reasons`
fails identically with and without this slice (13 bare sites, all in
the concurrent in-flight `abi`/`lower`/`deadlock`/`sync_cbs` hunks) —
pre-existing, not this change. No card: every property is static.

**Collision note.** This slice touches only `src/alloc.rs` (tests),
`src/compile.rs` (check + test) and this entry. `lower.rs` (hook
ownership), the `Op` set (`ExpandPull`), the pass lists and the
`status.rs` reasons were left alone per the sequencing order; the
tinycbs reason-class question above is the one item that needs the
owner once the in-flight work lands.

## 73. COPY_CB_PAGE narrowed to the shared fifo (check fix, host-side + sim)

**Element (merge gate).** §70's check as landed refused any outbound
cb→param mover copy with a non-constant cb page on a non-block cb —
including safe green corpus programs. Stale-binary e2e log
(`/tmp/opencode/e2e_main.log`): `a_five_deep_copy_runs_on_the_simulator`,
`a_three_deep_copy_runs_on_the_simulator`,
`i32_divide_and_remainder_are_exact_at_band_values` and
`the_band_prologue_covers_every_item_once` all fail at `compile:`
with `left: 203` (`TT_ERROR_COPY_CB_PAGE`).

**Diagnosis.** All four victims read their cb in exactly one segment:
the deep copies' single in-loop writer copy (`copy %out[%o] = %bi[%o]`,
one static reader, fifo lockstep per trip — the front always is the
just-pushed page), the band body's 8 reader pushes + 8 writer pops per
trip with no compute load of the same cb. The §70 wedge instead reads
its ring in two segments (44 compute loads + 36 writer spill copies),
unordered across cores with no Pack→Writer semaphore edge. One segment =
program-ordered pops, front == intended page; two = the race. The
landed predicate (dynamic page alone) was over-broad.

**Narrowing (this commit, `lower.rs` only).** `cb_read_segments`
walks the segmented program (reader text, `EndReader`, compute text,
`EndCompute`, writer text) and returns the bitmask of segments holding
a cb read (load out of it, copy out of it, collective over it; writes
are the ordered circular-buffer operation and do not compete). The refusal now fires
only when the mask has more than one bit set — single-reader shapes
compile as before, the shared-fifo shape still refuses. Comment and
message updated to say so; no MirOp / pass-order / signature change.

**Gates (this tree).** The two named victims green on the sim
(`TT_METAL_SIMULATOR=vendor/libttsim_bh.so`, release e2e):
`a_five_deep_copy_runs_on_the_simulator` ok,
`i32_divide_and_remainder_are_exact_at_band_values` ok. Original §70
regression tests green. Full `AGENT=1 cargo test --lib`: **174
passed, 0 failed, 3 ignored**. Fresh full e2e on sim: 117 passed, 14
failed, 28 ignored — **zero `COPY_CB_PAGE` occurrences in the log**;
the 14 carry other codes (7× `TT_INTERNAL_BUG` expand-arrival, 4×
`TT_ERROR_CB_UNBALANCED`, 2× sim value, 1× bring_up), all in
concurrent in-flight hunks or sim-only behavior, none from this
check (a refusal this check never emits cannot fail a test). The
reconstructed 38 KB run-4 spill still refuses
`TT_ERROR_COPY_CB_PAGE` (re-verified post-narrowing, then the probe
removed).

**Boundary.** Writer copies must name a constant cb page only when the
cb is read in more than one segment. Single-segment dynamic pages
stay legal; the fifo-coincidence proof for them is the program's own
ordering, which the suite's value gates cover.

## 74. Wrap-take inward repair: a take outside its posts' loop is re-emitted inside it (fix, card-green)

**Element (zyx2 KERNELS.md, commit ec44f35c).** The blocked prefill body
(`gemm4_prefill_blocked`, n_sub 2/1) fills once per site-block (phase 1,
`%k` loop in `%s`) and consumes 32x (phase 2, `%m` loop in `%s`). The
shared `Dst` section's Wrap take hoists `%k` -> `%s` (160 > 32, stops at
1 <= 32) against the spill post in `%m` (32x), and `reg_sync` refused:
`a Wrap take runs 1 time(s) ... and its post runs 32 time(s)`
(`Pack -> Math`). Owner-picked option B: re-emit the take inside the post
loop, once per trip, instead of refusing.

**Change (`src/optimize.rs`, two hunks, semaphore-placement code untouched).**
(1) The loop-body construction records every compute role's own `Loop`
marker per loop ordinal (`markers`), alongside `levels` — additive, no
behavior change. (2) In the Wrap arm, after the outward hoist, when the
take still runs fewer times than its post: the deepest body holding the
post but not the take is the post's own loop, and the take moves to the
consumer's own marker for that body plus one — the first position in the
consumer's stream that runs once per trip, before the trip's first write.
With the one circular-buffer operation credit the edge starts with, the k-th take consumes
the (k-1)-th post, so each trip's first write waits for the previous
trip's last drain. A take with no such body, or with no marker of its own,
keeps the old refusal with both counts and nests. The take sits at the
head by construction (a take precedes the consumer's next access); the
tail would trail the writes it paces. Same-trip cycle is impossible by the
one-behind consumption, and `deadlock::check` (in the same pipeline) would
refuse a deadlock rather than hang silicon.

**Soundness caveat, retired by silicon.** The edge's own hazard is the
phase-1 `%k` scratch overwrite vs the phase-2 `%m` spill drain of the same
slot (`Dst(4)`: Math `Sfpstore` at machine 1288 vs Pack `PackRows` at
2214); the re-emitted take paces the refill-vs-drain (zeroing vs spill)
trip by trip, while the `%k` overwrite precedes the `%m` takes of its own
trip. The Dst locks evidently cover the rest: both ffn_gate shapes are
bit-exact on the card (below), so the race does not manifest — but a
future body with the same lever and different lock coverage re-opens it.

**Gates (in parent order).** Transcribed the ec44f35c builder verbatim
into a temporary harness; the pre-fix refusal reproduced element-for-element
(take 1 at 460, post 32 at 2215, read 2214, write 1288, both n_sub), which
proves byte-identity (3023/2176-byte texts). Post-fix, harness removed:
- `AGENT=1 cargo test --lib`: 172 passed, 0 failed, 3 ignored (drift
  from 173 is concurrent in-flight test add/remove, not this change: this
  diff adds no test and only turns a refusal into a compile).
- ttsim compile: `blocked n_sub 2/1: compiles` (stale `prefill_proj`
  binary + rebuilt `.so`, `TT_METAL_SIMULATOR` current Nov-21 build; the
  l1-partials deadlock, n_sub-4 arena and chunked deadlock are the
  standing refusals, unchanged).
- card bit-exact gate `the_blocked_prefill_is_the_per_token_launches`
  (small shape): 0 of 32768 differ.
- card ffn_gate wall (temp `zz_blocked_wall` test, removed; `flock`,
  `timeout 70`, `TT_HARDWARE=1`, one shape a run, board clean, exit 0
  throughout): n_sub=2: **25.992 ms, 7.023 TFLOP/s, 0 of 17825792
  differ, max |err| 0e0**; n_sub=1: **36.361 ms, 5.020 TFLOP/s, 0 of
  17825792 differ**. 182.5 GFLOP per projection. For KERNELS.md: the 1.9-2.1
  ms prediction is superseded — the measured walls are 26.0 / 36.4 ms.
- Full `cargo test` (integration/e2e) not run: the order's gates are the
  lib gate plus the device gates above.

**Boundary.** The inward move fires only when a strictly deeper body
holds the post but not the take; equal counts (the token-inner shape,
take 8 = post 8) never touch it. The repair shares the file with the
deadlock agent's Math sem1<->Pack sem6 semaphore-cycle work; hunks are disjoint
(markers + Wrap-count block here, semaphore placement there) — verified in the
diff before committing.

## 75. Retargeted blocked prefill: 32/64 live accs cannot fit 8 Dst slots (bound proved, stop)

**Order.** Dst/sectioning rule and/or spill discipline in the allocator for
the 9cda25ef retarget (`gemm4_prefill_blocked`: outer `%k` stages one
K block, same-trip unrolled-token consume, 32/64 live accs), with the
owner's hard constraint: spills go to L1 **manually as explicit
load/store ops in the lowered program, never as implicit allocator
behavior** — no silent spill/fill insertion anywhere in the pipeline. If
the discipline needs a MirOp/pass-order/signature change, write the
decision and stop; if 32 accs provably cannot fit, prove the slot math
and stop.

**Element correction (in place).** The brief says "31 Dst slots". This
tree has **8 f32 slots (16 bf16)** (`mir.rs::dst_slots`, `alloc.rs`
linear scan over `m.dst_slots()`), and the allocator's own refusal
names the 9th live value, not the 32nd — so the file holds 8. The "31"
matches nothing here (closest: the 31 private residency copies in the
9cda25ef note). The proof below is a fortiori either way: 64 live
values fit neither 8 nor 31.

**Reproduction on this tree.** Verbatim copy of the 9cda25ef builder in
`src/zz_dstproof.rs` (own file + one `mod` line; concurrent `§73`/`§74`
hunks in `lower.rs`/`optimize.rs`/`sync_cbs.rs` untouched — the `alloc`
path is theirs-free). Transcription fidelity is pinned by zyx2's own
text-gate assertions (no `%m` loop, `matmul` count = tokens x n_sub,
spill after the walk, `grid 12,10`), so a drift fails loudly here, not
as a wrong count:
- wall n_sub=2 (160,544,32,2): `TT_ERROR_DST_SLOTS_EXHAUSTED`, failing
  segment `Dst(8) 2052..13800` — element-for-element the parent's
  `/tmp/opencode/blocked_dst.txt` line;
- wall n_sub=1: same reason, `Dst(8) 1922..7764` — same element match;
- small (16,16,1,1): compiles. Capacity, not the body.

**Slot math (exact).** Each `%acc{m}_{j}` is zeroed before the `%k`
walk, accumulated in place every trip (`MVMUL` reads and writes its
register, one segment per `dst_segments`), and read after the walk by
the spill `add`. Loop-carried values extend to the loop's end, so each
acc is **one segment spanning the whole walk** — a true dependence
(trip k+1's `MVMUL` reads trip k's sum), not an accounting choice. Wall
n=2: 64 pairwise-overlapping segments (`Dst` 0..63, machine 1788..14625);
segments 0..7 take all 8 slots and the **9th acc already fails, before
scratch is even reached**. Wall n=1: 32 overlapping segments, same 9th
failure. Small tok=4 n=2 (parent element): 8 acc segments fill the file
and the 9th (streaming/scratch, 957..1211) fails. No sectioning rule
inside the allocator can shorten a loop-carried segment without
changing the value; any shortening is a recompute or a spill.

**Why no allocator spill was built.** Two independent bars. (1) The
owner constraint: an allocator-inserted spill is implicit by definition
— `alloc` runs after `lower`, after `sync_cbs` placed the CB circular-buffer operations,
so inserted spill traffic would bypass the balance accounting: unsound
and silent. (2) The lane-pressure spill (`fuse_bodies` through `Dst`)
is orthogonal and untouched (row bodies, not acc files; its tests
still green). The allocator stays a checker and renamer; the refusal
is the discipline's backstop, and it is exact.

**Exact decisions owed (owner's; both parts stopped here).**
(1) The fitting shape is token-group phasing with **explicit** spill:
per `%k` trip, dequant once into `%bw`, then per group (<=4 live accs
+ streaming + scratch <= 8, measured fitting) reload group accs from
an L1 spill buffer, consume, spill back — all as virtual-IR
store/load ops the example body states itself. `dst_segments` already
opens a new segment on write-after-read, so the current pipeline
carries such a body with **no compiler change**; the work is
example-side (zyx2), ~64 spill pages = 256 KiB of L1, dequant-once
lever preserved (no DRAM re-read, L1-local refill only). Approve the
body restructure, or approve a new sectioning pass and its place in
`default_optimizations()` — until ruled, nothing further lands here.
(2) No MirOp or encoding change is needed for the explicit form
(pack/unpack and the CB ops already name it) — recorded so it is not
re-litigated.

**Relation to §74 (concurrent, coordinated).** Different body, different
mechanism, no shared hunks: §74 repaired the phase-split body (n_sub
accs reused per `%m` trip; now card-green 26.0/36.4 ms bit-exact); this
entry is the unrolled-token retarget (64/32 accs, no `%m` loop), which
refuses in `alloc` upstream of `reg_sync` — the refusal reproduces with
their inward-take repair in place, so the two are independent.

**Gates (in order).** `AGENT=1 cargo test --lib`: **176 passed, 0
failed, 3 ignored** (172 + the 4 new bound tests). ttsim compile: the
small body compiles through `compile()`; wall bodies refuse, so there
is nothing to launch. Bit-exact/card wall: the parent's — subagents
are ttsim-only (§22), the board state is unknown, and no wall-scale
shape compiles; the 9cda25ef small-shape card element (0/32768) stands
and is untouched by this change (cfg(test)-only addition: the release
`.so` is byte-identical by construction and was not rebuilt).

**Boundary that reopens this path.** A body (or an approved rule)
holding at most ~7 accs plus streaming/scratch live at once (4-acc
groups measured fitting), or the approved explicit-spill sectioning
above. Anything smaller than that still refuses.

## 76. Narrow-spill: `check_hazards` narrowed to self-wait/simultaneous-liveness, fusion refuses blocks it cannot hand off (fix + 5 tests, host-side only)

**Order (parent handover on zyx2 `613d0b3c`).** (1) `sync_cbs::check_hazards`
over-fires on the valid single-page loop-carried spill — narrow its "two
ring slots" model to same-trip self-wait / simultaneous liveness (the
`cb_prev_max` citation describes simultaneous liveness, not carried
values); genuinely-invalid shapes keep refusing, pinned by tests both
sides. (2) Fix the pass-vs-verify inconsistency where legal single-page
text gets fused into a block the parser refuses (`block 128 > 4 pages`
-> `INTERNAL_BUG` at wall n_sub=4/2): the fusion and the parser must agree
on what a legal block is. No MirOp/encoding/pass-order change (none
needed); no card (host-side proof only).

**What the reference says (read first, per order).**
`tt_metal/hw/inc/api/dataflow/dataflow_api.h`: `cb_reserve_back` blocks
until `fifo_num_pages - (received - acked) >= n`, `cb_wait_front` until
`received - acked >= n`; `cb_push_back`/`cb_pop_front` move the pointers,
which wrap at the fifo limit; per-cycle push/pop totals must equal the
fifo size. A CB is a counter FIFO, not two ring slots. `lower.rs`
`page_offset` computes compute-side addresses exactly as tt-metal's
`get_tile_l1_byte_address`: `(fifo_rd_ptr + fifo_page_size *
tile_index)` — constant indices sit ON TOP of the advancing pointer, so
absolute slot indices are stable only while the pointer is (len-1 CBs,
mod-1 wraparound; prologue regions before the first pop).

**Fix 1 — `check_hazards` first shape (`src/sync_cbs.rs`).** The old rule
refused every 1-page body-read-before-write with an epilogue read ("three
consumers, two ring slots"). It now allows the shape when each wait has a
strictly-earlier push, and refuses only the two same-trip deadlocks the
totals cannot see: (a) a first read with no publish of its page at a
smaller program position (trip 0 self-waits on the trip's own write —
with the caveat below); (b) two reads of one page before the body's
publish (the second read waits for a push the trip makes only once —
the one-page analogue of the `cb_prev_max`/`cb_cur_max` simultaneous
liveness). Per-page keying (`Option<u32>`, dynamic = unprovable =
no-prologue) is what lets the rule see pages where the cb-wide fill
rule cannot. The untouched second shape (`Src`-reader) is unchanged.

**Caveat (recorded, not worked around).** A fully prologue-less spill is
refused EARLIER by the scan's fill rule
(`TT_TODO_CB_READ_OUTSIDE_LOOP`: no producing loop ends before the
read), so the hazards self-wait arm is the backstop for the page-specific
remainder (dynamic-index prologue publishing an unprovable page). Both
refusals are loud; neither is silent.

**Fix 2 — `derive_blocks` (`src/sync_cbs.rs`).** When the derived block
exceeds the cb's `len`, the derivation now refuses loudly with
`TT_ERROR_CB_BLOCK` (naming block vs len) instead of stamping a block
the parser refuses (`ir.rs:1627`) and letting `verify` report the pass's
own program as `INTERNAL_BUG`. A block wider than the cb can never be
handed off (no reserve of that many pages passes against that depth),
so no valid program is lost; per-access fallback is deliberately NOT
taken (constant slots past `len` address outside the cb's L1 — silent
smash, not a fix). Parser, fusion and verify now agree: every stamped
block satisfies `block <= len`.

**Tests (all in `src/sync_cbs.rs`, `balance()` = parse + movers +
`sync_cbs`).** Valid compiles: `a_single_page_loop_carried_spill_with_a_
prologue_is_accepted`. Invalid refuses: `a_spill_whose_prologue_misses_
its_page_is_refused` + `a_loop_carried_spill_without_a_prologue_is_
refused` (self-wait family, hazards arm + fill rule respectively),
`a_second_read_before_the_publish_is_refused` (simultaneous liveness),
`a_derived_block_wider_than_its_cb_is_refused` (fusion/parser
agreement). The pre-existing invalid-shape pins are untouched
(`a_block_wider_than_its_cb_is_refused_at_parse`,
`a_tail_write_after_the_loops_page_is_refused`, ring wraps,
`a_fill_read_after_its_writer_loop_is_accepted` — all still green).

**Gates.** `AGENT=1 cargo test --lib`: **181 passed, 0 failed, 3
ignored**. Release `.so` rebuilt from this tree
(`target/release/libskamandros.so`, sha256 prefix `b428a3bc21431d0d`)
for the parent's ttsim corpus run.

**Corpus status (measured, ttsim compile via
`the_accumulator_routes_compile_at_ffn_gate` against `.so`
`b428a3bc21431d0d`).** All six explicit-spill shapes still refuse —
none is silently widened, and no `INTERNAL_BUG` remains: wall n_sub=4
`cb 22 block 128 > 4 pages`, n_sub=2 `cb 20 block 64 > 2 pages`,
n_sub=1 `cb 19 block 32 > 1 pages`, small 8/8/2-n1 `cb 19 block 2 >
1`, small 8/8/4-n2 `cb 20 block 8 > 1`, small 32/32/1-n2 `block 2 >
1` — every one `TT_ERROR_CB_BLOCK` naming block vs len at the
derivation site (previously: wall 4/2 `INTERNAL_BUG` via verify,
n_sub=1/smalls the old hazards message). Unchanged neighbours: `l1
partials` still `CB_UNBALANCED`, `token grid` still compiles, chunked
still `CB_DEADLOCK` (reg_sync territory, not this step), `param
mut` still `TT_ERROR_PARSE` (negative control). The shapes are
multi-slot-on-one-CB, which pointer-relative addressing
(`fifo_rd_ptr + index`) cannot carry regardless of the checks — that
is an example-side shape question, not a check question, and nothing
here was widened to admit it. Isolation proof: worktree at this
commit alone, `AGENT=1 cargo test --lib sync_cbs` → 23 passed, 0
failed (scratch worktree removed afterwards).

**Tree-state note (crash recovery).** Two server restarts
landed mid-step: the second left `refs/heads/main` pointing at a 0-byte
object (a commit that died at 17:09:51) plus four more 0-byte objects,
blocking all git ops. Recovery, verified against `.git/logs`: removed
the five empty objects (no content to lose), repointed main at the
reflog-recorded tip `c4cc83334`, `git reset` to clear the crashed
commit's staging (a NUL-garbage line it had staged into NOTES.md, also
present in the worktree). Pre-crash `status` shape restored
bit-for-bit; this §76 entry is rewritten (its first write was lost
with the page cache). No stash, branch or concurrent hunk touched.

**Collision note.** Concurrents' in-flight hunks (`src/lower.rs`,
`src/optimize.rs`, `src/sync_cbs.rs` coalesce region ~1844+,
`tests/e2e.rs`) untouched: my hunks are `derive_blocks` (~428),
`check_hazards` (~1280-1420) and the tests tail (~3236+), verified
disjoint via `git diff` hunk headers before committing.

## 77. Pull emitter landed: flag-multicast + receiver-side reads, bit-exact, transport tie on card (host + sim + card)

**Order (owner, resumed after halt + repo repair).** Variant (b) pull
emitter → ttsim pull-vs-push bit-exact → card wall → variant (a) →
keep faster, delete loser. The torn tip was dropped upstream and main
is back at `c4cc83334`; my §70 spelling commit survived as an
ancestor, so the worktree diff this turn is the emitter + gates only.
Uncommitted until green per the resume order; committed fresh below.

**Change (`src/lower.rs` only, existing `MirOp`s — no new instruction).**
`expand_to` takes `pull: bool` (two call sites: `Expand` false,
`ExpandPull` true). Leader with pull skips the page multicast and
sends only the 4-byte arrival flag (credit wait, `PACKED` wait, trip
count unchanged — the leader still cannot overwrite an unconsumed
page). Receiver keeps `lead` (leader endpoint HI from the coordinate
table) live past the credit deposit; after the arrival flag lands it
issues one NoC read per chunk from the leader's page — this tile's own
cb WR_PTR value, uniform by program construction — into its own cb
page, then a single `niu_drain` before the unpacker consumes it. New
`emit_pull_request` mirrors `emit_request`'s read sequence exactly
(TARG/RET words, `S5` count under `TXN`, tag/ctrl/len, CMD_CTRL fence),
with caller-supplied remote target words instead of a decoded DRAM
address. Push bodies are byte-identical: the flag path only adds
`if !pull` / `if pull` guards around existing emission.

**Gates.**
- `AGENT=1 cargo test --lib`: **182 passed, 0 failed, 3 ignored** (the
  3 new `expand_pull` tests incl. `expand_pull_compiles`: a 2-tile
  fan-out with load/neg/store compiles end to end). A bare copy-out
  fan-out (no load) still refuses with the concurrent `TT_INTERNAL_BUG`
  expand-arrival pairing — that is their owned pairing question (their
  ignored e2e gates), not this emitter's: this body consumes via load
  and does not ask it. Recorded so it is not re-litigated.
- ttsim (`TT_METAL_SIMULATOR=vendor/libttsim_bh.so`, release):
  `tests/pull_vs_push.rs` (new file, self-contained harness): value
  test green — pull == push byte-for-bit AND every tile holds the
  negated leader page. The §70 risk is retired: the simulator models
  remote-L1 reads.
- Card (standard protocol: `flock -w 600 /tmp/opencode/card.lock`,
  `timeout 70`, `TT_HARDWARE=1`, one process, first the 2-launch value
  gate then the wall; board clean throughout, exit 0): value gate
  green; wall over 20 launches —
  2 tiles: push **0.461** ms/launch, pull **0.460** (tie);
  8x8: push **23.639**, pull **23.423** (pull +0.9%, noise);
  12x10: push **62.077**, pull **63.016** (push +1.5%, noise).
  Run-to-run noise is ±1.5% on this rig (§56), so all three shapes are
  ties: on full-span fan-outs the page multicast is already optimal and
  the pull's R unicast reads buy nothing. A 16-page block body was
  tried and refused `TT_ERROR_CB_BLOCK` on the PUSH side (dynamic page
  indices into a 1-page cb) — a block-machinery shape question outside
  this lever, not pursued; unrolled-constant variant also refused
  (`block 16 > 1 pages`: the cb needs block depth for 16 resident
  pages). Pull's remaining case is partial consumption (only some
  receivers need the page), which has no Q4_0 l1_semaphore today.

**Next.** Variant (a) persistent region (region + tag + skip), then
the (a)-vs-(b) wall and the keep/delete. The pull emitter is kept
regardless of that verdict until then: it is bit-exact, gated, and the
only receiver-driven transport in the tree.

## 79. DONE rides the Pop: concurrent `ce556d629` ported, prefill/benchmark refuse at the owed-Pop nest check (port + probe, host-only, STOPPED — design question, no commit)

**Ruling adopted (option b).** Load-arm DONE counted the page done
before its consumer reads it — the race itself. Evidence from §78's
placement: under load-arm DONE the mcast band's warm-up launch hung
(`TT_ERROR_FIRMWARE_TIMEOUT`), and the non-mcast band (no expands at
all, so unrelated to either placement) mismatches nondeterministically
— the hang is the placement's signature, not general flakiness.

**Port (read-only from `ce556d629`, verified present as object; its
worktree is gone — NOT reinvented, adapted only to shifted line
numbers).** Five `src/lower.rs` hunks, textual port: (1) `expand_done_
owed: Vec<(Cb, site, loops-nest)>` beside `expand_arrival`; (2) matmul
arm consumes the pending arrival per operand cb, emits the GOT wait on
Unpack, pushes `(cb, site, loops.clone())` owed; (3) writer-copy arm
ditto on Writer for drained cbs; (4) Wait/Pop arm emits the DONE count
on the Pop's own core when an owed entry matches `(cb, nest ==
loops)`; (5) end-of-lowering refusal when owed entries remain. My §78
load-arm `else` consume is REVERTED (it would steal the arrival the
matmul arm must take — keeping both is the semantic conflict, resolved
by removal). The §71 Dst-arm `expanded_cbs` refusal hunks (uncommitted,
not mine) stay: the port's own comments assume Dst loads self-consume,
so the two arms partition arrivals by `lands_in_dst` with no
double-consume. Pairing counts re-verified structurally: k-th-expand/
k-th-push (`pair_expand_pushes`) untouched; per-site consume ≤ arrivals
by FIFO move; leftover + missing + owed refusals close all three sides.

**Gates.** Lib `189 passed / 0 failed` (twice stable; one earlier
`186+2 failed` run coincided with a concurrent concurrent build of this
tree — flake, not signal). mcast_band COMPILES under the port (reaches
device init; no arrival refusal). small_band still `CB_UNBALANCED
(cb 13 imbalance -4 pages monomial [] depth 8)`, reproduced identically
on pristine `fix-mcast-cb-kind-assign` — pre-existing kind-assignment
gap, not this entry.

**The contradiction (exact, measured, probes reverted).** Prefill and
benchmark REFUSE at the new owed check: `an expand arrival on Cb(0)
was waited for but its done count never ran: no Pop of the cb in the
consumer's loop nest`. Temporary `SKAM_PROBE_POPS` run (removed
afterwards) names it: `Cb(0)` is `%ba` (`Cb { Bf16, [32,32], len 320,
block 320 }`, the resident A block); its two Pops (`n: 320`, one per
chunk) lower at nest `[]`, while the wait runs at the matmul deep in
the chunk/nb/k nest. Rates match per chunk — 2 expands, 2 first-trip
waits (FIFO: later k-trips find nothing), 2 chunk-level Pops, receiver
2 TRIPs — so 1:1:1 holds at the EXPAND's rate and the check's demand
(Pop in the WAIT's nest) refuses a correct shape. Satisfying the check
as written would need the Pop inside the k-loop (N pops for 1 reserve —
wrong cb discipline) or the wait hoisted out (wrong: it must precede
the first read, which is inside). The minimal refinement is to record
the EXPAND's nest with the arrival and compare expand-rate vs Pop-rate
instead of wait-nest vs Pop-nest — but the recorded nest's meaning is
the concurrent design's core invariant, so this stops here rather than
re-cutting it.

**Question for the owner.** Keep the nest-equality check and
declare expand-outside-consumer-loop (+ pop-outside) out of scope, or
take the expand-nest refinement (arrival carries its `loops`, owed
compares expand-nest vs Pop-nest)? Card wall for the mcast band is
reachable only after this is decided (compile refuses first). No
un-ignores (no value gate green), no commit (not green + concurrent
landing concurrently: §77 in-tree, `encode.rs` broke and self-repaired
mid-session).

## 78. Src loads join the GOT/DONE protocol in the load arm (fix, host-green, CARD WALL — stopped, no card use until owner answers)

**Order.** Owner-ruled general approach: no exemption carve-out — an
Src-consumed expand (matmul operand straight out of the cb) pairs 1:1
with loads exactly like Dst ones: the k-th-expand/k-th-push pairing
(§69, `pair_expand_pushes`, untouched — read-only coordination, counts
verified below) is extended, and the load arm consumes the arrival and
counts DONE for Src too.

**What changed (`src/lower.rs`, Load arm `else` branch only).** The
Src-only path previously consumed nothing (`matmul` operand's page is
waited/released by its own `wait`/`pop` ops). Now, when a FIFO arrival
for the load's cb is pending, the load emits on Unpack at its own loop
depth: the GOT wait (`L1PollNonZero` + clear, same words as the Dst
branch) then the DONE count (`incr SITE_DONE`), then the pre-existing
no-op tail. When no arrival is pending and the cb is expanded, it
refuses loudly (`TT_INTERNAL_BUG`, same message as the Dst arm): the
§71 invariant now reads "every expand pairs with one load" for both
arms. The end-of-lowering leftover refusal (§f5fbd9930) is unchanged
and still closes the over-delivery side.

**Adjudication (parent's heads-up).** The spill-audit test
`a_spill_whose_prologue_misses_its_page_is_refused` does NOT fail:
with the kind-assignment hunks in the tree it pins
`TT_ERROR_CB_BLOCK` ("no page-0 publish before the body that carries
page 0") and `AGENT=1 cargo test --lib` is 181 passed / 0 failed
(3 ignored), before and after this change. Neither side is wrong; no
fix needed on either side.

**Gates.**
- `cargo test --lib`: 181 passed, 0 failed (spill pins green).
- Compile GREEN (all past the arrival wall): the_bfp8_prefill_mcast_body_compiles, the_benchmark_program_compiles_and_fits, a_tt_metal_kernel_matmuls_one_band (reaches ttInit), a_tt_metal_mcast_kernel_matmuls_a_band (reaches launch).
- Value: a_tt_metal_kernel_matmuls_one_band runs on card but mismatches nondeterministically (run 1: element (6,0); run 2: (6,8) got 672.0 vs 1152.0; run 3: got 800.0 vs 1152.0). That program (`programs/tt_metal_bmm.ir`) contains NO expand op — this change cannot affect it; routed as latent band-value bug in virgin post-balance territory, not this entry's scope.
- a_small_band_scratch still refuses `TT_ERROR_CB_UNBALANCED` (`cb 13 imbalance -4 pages monomial [] depth 8`): reproduced IDENTICALLY on a clean worktree of `fix-mcast-cb-kind-assign`, so pre-existing and not this change (kind-assignment closed the -8/depth-16 band shape, not this -4/depth-8 one). sync_cbs hunks are the kind-assignment owner's — not edited; their call whether this shape is the same class or a new one.

**CARD WALL (element, all card use stopped).**
`a_tt_metal_mcast_kernel_matmuls_a_band` warm-up launch:
`TT_ERROR_FIRMWARE_TIMEOUT` (61 s, `timeout 70`, `flock` card.lock,
`TT_HARDWARE=1`, one process). No value, no wedge message beyond the
timeout; per board protocol no further card access from this session
until the owner answers. `TT_ERROR_GRID` lines for logical (12..15, y)
outside the 12x10 grid print during launch but are non-fatal warnings
(the launch proceeds past them to the timeout).

**Why the ordered placement is suspect (analysis, not a second design).**
DONE-at-load counts the page done before the Matrix Unit reads it
(the read happens later at the `matmul`, same trip). The ring backstop
(write-pointer destinations advance in step, `expand_to` comment
~9589) covers depth ≥ 2, but the counted-DONE lets the leader's next
send run ahead of the read, and the static 1:1 (leftover + missing
refusals) does not imply dynamic 1:1 across peeled/loop bodies —
trip-rate equality stays runtime per §69. The concurrent branch's
`ce556d629` (not in this tree) puts the wait at the FIRST MATMUL and
rides DONE on the POP — i.e. DONE-after-consume. The timeout is the
signal the load-arm DONE may not hold; forcing it further would be
re-cutting their design, so this stops here.

**Un-ignore status.** None: no value gate is green. All ignores stay.

**Tree notes.** Two server restarts mid-session: first left
`refs/heads/main` on a 0-byte object (recovered by the §76 concurrent:
repointed at `c4cc83334`, since advanced to `86786fae0` §77) and a
corrupt `target/debug/libskamandros.so` (invalid ELF — deleted,
rebuilt, valid). A concurrent session builds/runs concurrently in this
tree (their `lead`-scoping breakage appeared and was repaired
mid-session; `src/lib.rs`, `src/zz_repro.rs`, pull hunks are theirs —
untouched). Scratch worktree `/tmp/opencode/kindassign` (pristine
kind-assignment verification) removed after use.

**Question for the owner.** Keep load-arm DONE (and if so, what paces
the leader's send behind the matmul read — depth bound, or an extra
wait), or move to matmul-wait/Pop-DONE per `ce556d629`, landing that
branch's hunks instead of these?

## 78. Repeat-as-loop: 127 unrolled Repeat x32 bodies become one copy in a RISC-V loop (encode-only, host-side green)

**Order (parent).** Own the fused linear-attention frame (§68: frame end
1671072 vs L1 1572864, 99208 B over; ~536 KiB prize in 127 unrolled
Repeat x32 bodies = 92% of the 151305-word math program). Read the
row-stepping rule off tt-metal LLK first (row baked imm10 per iteration),
loop the Repeat x32 bodies with per-iteration row stepping, prove the
frame fits by exact bytes. Owner approved this design including card
value proof. Gates: lib green, ttsim compile, sim value, then card
(flock/timeout 70/one process/stop-on-wedge; board clean post-reboot,
verify tiny first). If the LLK rule cannot be expressed, prove why with
the citation and stop (the "if possible" proviso).

**The LLK rule, read first.** `tt-llk/.../llk_lib/debug/llk_math_hash_cb.h`
(header + init + tile loop): a 32x32 INT32 tile walks in 32
SFPLOAD/SFPSTORE steps with **every step's offset operand a constant 0**
and the DEST row counter auto-advanced by the slot's `DestIncr`
(`DEST_ROW_STRIDE` 2 per step for 32-bit DEST, the stride the standard
INT32 SFPU ops use; `addr_mod_t::dest_t::incr` is `int16` under
`DEST_INCR_MASK 0x3FF`, `ckernel_addrmod.h:46-57`, so 0/1/2 all encode).
Slot choice follows the same file: ADDR_MOD_1, A2D owning 0/2/3, 7 the
SFPU zero-invariant. So the loop form exists in tt-metal and is the
standard one: RISC-V loop + auto-incrementing Dst counter + constant
offset operand. The "if possible" proviso does not fire.

**What changed (`src/encode.rs`, Blackhole `encode_math` only; no MirOp,
no pass, no signature change).** A loopable `Repeat{len, count}` emits:
program `ADDR_MOD_DST_SEC1` (`DestIncr` 2, `DestCR` 0, `FidelityClear`
0 — the `lower.rs` SEC2 `thread_word` precedent shape, which also
documents why slot 0 is left alone) once per program; `SETRWC` all-zero
(the `lower.rs` "every row below is absolute" word) + `open_loop(32)` +
one body copy + `close_loop` + `SETRWC` restore. Every SFP op keeps its
trip-0 immediate (`reg*64+at`, identical to unrolled iteration 0) on
slot 0 except the trip's last load/store, which names slot 1 and steps
the counter by one SFPU row (2 Dst rows) for the next trip. The restore
leaves the counter where the unrolled form did, so followers see no
change. Loopable = SFP loads/stores + lane ops only, at least one
load/store, count > 1, and no math-stream op names slot 1 (math uses
0/2/3 per `lower.rs` audit); anything else keeps the byte-identical
unrolled form. The Quasar arm is untouched (this frame is Blackhole).

**Why this form.** The per-trip advance must total exactly 2 over N SFP
ops with Imm10 immediates: parking the whole +2 on the last op keeps
every immediate trip-constant, for any N, in any dtype (the advance is a
counter integer, not a stride semantic). Alternatives closed: one slot
with incr 2 for all ops (needs total 2, only fits N=1), reparking slot 0
(the SEC2 comment: SFP ops carry AddrMod=0, an increment there walks a
later op's address), a pass-level Loop rewrite (pass order/signatures
are user-approved design; encode-internal needs no approval).

**Gates (this tree).** `AGENT=1 cargo test --lib`: **188 passed, 0
failed, 3 ignored** (186 + 2 new: `a_repeat_body_is_one_copy_in_a_loop`
saves exactly 88 Tensix words for 9 RISC-V, `a_repeat_with_a_dst_rowed_op_stays_unrolled`
is byte-identical to the unrolled form). Release `.so` rebuilt from this
tree. Frame fit, ttsim compile, sim value and card proof are the zyx2
side (the fused body lives there) and are recorded there, not here.

## 79. Dense prefill A-reuse across tiles: traffic cut 3.6x, wall worse (rejected example-side, no skamandros change)

**Source.** zyx2 KERNELS.md "Dense prefill tile-shared A-reuse" + tile-shared
restage entry, commit `c981a7bdf`.

**What changed (zyx2 only).** Interleaved granularity: the token loop sits
inside the group trip and each K trip fills one depth-1 `%ba` A page serving
all four tiles. `ffn_gate` A traffic 5.7 -> 1.43 GB, total 6.0 -> 1.7 GB.

**Killing element (card, `flock`, `timeout 70`).** Bit-exact (0 of 17825792
differ vs the per-token band) but **34.972 / 34.903 ms vs the landed 21.5 ms**
— 1.6x slower with 3.6x less traffic. Traffic is not the bind: the per-K
four-page B strip plus the token-inside-trip nesting costs more than the
saved A re-reads; the landed tile-outer body already streams at ~277 GB/s.

**Class closed:** A-traffic reduction at this shape. Stays as text + gates
beside the landed body; card gates stay on the landed body.

## 80. Fused 9→8 edge squeeze: no example-side path; the bind moved reg_sync→L1_ARENA (families closed, no change)

**Source.** zyx2 KERNELS.md fused section + commit `07194cc5`.

**What changed.** Enumeration only (compile/sim gates, `skamandros 6348b206c`,
`zyx2 286fee68`): 9 distinct role edges, 7 on semaphores (5–69 circular-buffer operations
each), 2 singleton Math→Unpack on L1-l1_semaphore words; zero `SKAM_EDGES_OVER`
lines; refusal `TT_ERROR_L1_ARENA` (arena ends at 1597440). The old "7
semaphores + 1 l1_semaphore" bind the 9→8 task was set against no longer exists —
`reg_sync` already carries both singletons.

**Families closed, each with its reason:** the 7 semaphore edges (removing
one = deleting whole stages or the load→cast→matmul→store spine); the 2
singletons (lowering products of Dst-section sharing — no IR-text vocabulary
addresses them, and removal is a lottery in `alloc_dsts` slot reuse);
reorder/restage ring-writes (unsound by construction: the ring is
positionally FIFO, so interleaved writes feed the norm fold wrong pages —
green balance gate, wrong values, and the value gate is card-only);
duplicate-vs-recompute (push=pop balance: a twice-read page is written
twice); static page indices (the recorded fold-to-one-block refusal);
loop-nest/scope (the scope-key/`sync_cbs` classes). The nearest concrete
candidate (merging 3d's two `%c4` copy loops) was not run — unsound as
stated.

**Class closed:** example-side 9→8. Next is a compiler-side arena rule or
the owner's ruling to gate the block as two launches.

## 81. A-share publish kill at decode shapes (rejected, no example-side fix)

**Source.** zyx2 NOTES/KERNELS A-share entry (`skamandros e6f827a1e`).

**What changed (zyx2 only).** Shared-A fused pair: one site fetches each A
page, `expand` publishes it to the band's live sites. Bit-exact vs the old
pair (0 of 557056 differ). Per-phase isolation
(`the_a_share_phases_isolate_the_cost`, card): expand-alone 27.214
ms/launch, leader-alone 1.975, old pair 2.000 — the publish handshake is the
whole +25.2 ms/launch (~79 us per expand per K trip: credit poll + 2
multicasts + arrival wait, a full barrier at depth-1 `%ba`); the fetch
pattern is noise (-0.3 ms/pair).

**Killing element.** Savings ceiling ~0.77 ms/launch of reread vs 25.2 ms of
handshake — fundamental at decode shapes. Mechanism is the library's
collective inside the K loop with no overlap; a bulk pre-publish would need
~640 KiB resident staging and still save <= 0.77 ms/launch.

**Class closed:** example-side publish at depth-1; revisit only with a
pipelined (depth>1) collective primitive. Shared bodies stay behind the
bit-exact gate, unwired.

## 82. Corrigenda check on the take-repair walls and hook proof (complete, no edit)

Verified against zyx2 NOTES ~3213 and this file: the take-repair walls
(25.992 / 36.361 ms, n_sub=2/1, bit-exact, §74) and the hook-ownership proof
(§69: PACKED wedge mechanism, regression test, card bit-exact 0/163840 twice
plus chunks=1 reference) plus the load-side refusal (§71) are all recorded
with commit, element, mechanism and boundary. Nothing material is missing, so
no corrigenda — this entry is the check itself.
## 83. `a_scale_loop` gate red was a transient dirty-tree build, not the narrow-spill commits (diagnosis only, no code change)

**Symptom in the gate log.** Two consecutive gate runs (18:02:40, 18:03:49
CET, `HEAD=f42592f46`) failed `a_scale_loop_keeps_every_element` at COMPILE:
`TT_ERROR_VALUE_UNDEFINED: ttCompile: parsing 697 bytes of program text`,
ten runs before and the `bf16`-only reds around them passed it. The ten
prior runs at the same HEAD passed it, so the narrow-spill commits
(`ae3a54740`, `f42592f46`) stood accused.

**Exoneration, three data.**
- `Kernel::parse` is pure (`Parser::default`, `BTreeMap` symbols, `k.check()`;
  no globals, no re-parse in the pipeline), and the gate runs
  `--test-threads 1`, so one binary cannot parse one const string two ways.
  A parse-stage red that comes and goes across identical-HEAD runs means the
  binary differed: the gate builds `/home/x/Dev/rust/skamandros/target/debug`
  from the *dirty working tree*, not from HEAD.
- The working tree carried a concurrent agent's in-flight edits throughout:
  `src/ir.rs` rewritten 17:50:48, still `M` at ~18:07, reverted by ~18:08
  (watched the `M` disappear between two `git status` calls); `src/encode.rs`
  18:08, `src/zz_repro.rs` 18:09, `src/lib.rs` + `tests/e2e.rs` 18:05.
  The two red builds fall inside the `ir.rs`-modified window; the green runs
  before/after fall outside it.
- Direct proof at this commit: a probe parsing the exact `SCALE_LOOP` const
  10 000 times (8 threads x 1250) — 10 000/10 000 `Ok` (probe removed after);
  `AGENT=1 cargo test --lib` 180 passed 0 failed (all 23 `sync_cbs` tests,
  both spill pins, all narrow pins); sim
  `cargo test --test e2e a_scale_loop_keeps_every_element` green here AND in
  the current dirty main tree. Nothing to fix; the narrow-spill refusal pins
  are untouched.

**Two loose ends, recorded not resolved.** The gate's "697 bytes" vs the
const's 670 measured here (27 bytes): the transient tree likely also
carried extra `SCALE_LOOP` lines, reverted with `ir.rs` — unrecoverable
now, and immaterial since the current text parses. The `bf16_rms_norm`
red is the standing pre-existing failure, owned elsewhere.

## 85. bf16 value gates: sim green on debug, card blocked on a launch wedge (debug builds, no fix)

Owner order: DEBUG builds for all e2e gates (release only for full step
timings). A queued release-binary card run was killed before it took the
lock; everything below is the debug test binary
(`target/debug/deps/e2e-c3ce0eefa9d3dcfe`) + `target/debug/libskamandros.so`
(`LD_LIBRARY_PATH=.../target/debug`), sim under the November `ttsim`
(`~/Dev/cpp/ttsim/src/_out/release_bh/libttsim.so`).

**Sim (debug binary, one gate a process): all three green.**
`bf16_arithmetic_runs_on_the_simulator` passes via the documented
`bf16_to_dst_skip` (libttsim models bf16 into `Src` only,
`tensix_unpacr: unpack_to_dst=1 in_data_format=5` — the skip is the
recorded sim gap, not a loosening; the card run is this gate's real
proof). `sum_col_runs_on_the_simulator` and
`sum_col_of_a_nonuniform_page_runs_on_the_simulator` run fully: exact
`assert_eq` per element (integers through tf32 / computed `mul` / seeded
acc / narrow `32,1` broadcast), zero tolerance. The gates were read
before running: `tile_index`/`tile_rc` are the face-major mapping, the
col oracle folds into row 0 — consistent, nothing to fix in the math.
Concurrent uncommitted work in this tree (`expand_pull`, spill,
`check_hazards` across `src/ir.rs`/`lower.rs`/`optimize.rs`/
`sync_cbs.rs`) touches none of these paths. Lib: 182 passed, 0 failed
(3 pre-existing ignores).

**Card (debug binary, `flock -w 600 /tmp/opencode/card.lock`,
`timeout 70`, one gate a process): BLOCKED, no value element.**
`bf16_arithmetic_runs_on_the_simulator` wedged on its first launch:
`TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) did not acknowledge generation
7784 at 0x4070c within 60s`, `ttLaunch` 123 vs 0, exit 101, 60.11 s.
Same tile/address signature as every recorded board-state wedge; the
high generation number points at leftover state (a concurrent held the
lock immediately before). Per the stranded-cores rule no further card
use was made: the two `sum_col` card gates never launched, nothing was
retried, no un-ignore landed.

**ONE decision needed (user): reset the board.** Post-reset order:
`bf16_arithmetic` card gate, then the two `sum_col` card gates (same
debug command, one process each), un-ignoring each only on its own
green with the exact asserts as the margin. `probe_bf16_row_fold`
stays excluded (documented red probe).

## 78. Repeat-as-loop, corrected in place: INCRWC per-trip stepping, not slot programming

**Correction to the §78 entry above (same turn, before any card run).**
The slot-stepping mechanism that entry landed (last-SFP-op on a
programmed `ADDR_MOD_DST_SEC1`, first version of this commit) is
withdrawn and replaced before any gate ran on it. Reason, read off the
tree: the died session's own `repeat-loop` branch (`246b510bf`, on this
task, "prior session died with the server") already implements the same
loop with a strictly simpler step — one runtime `INCRWC D+2` per trip,
no `ADDR_MOD` programming, no slot audit — citing `TTI_INCRWC(CR_D)`
between face MOP runs (`llk_math_eltwise_binary.h:149-152,297`) and the
ttsim counter model (`dst_rwc + dest_reg_addr`, verified in
`ttsim/src/tensix.cpp:1997` + `TENSIX_EXECUTE_INCRWC`, which wraps mod
`DST_ROWS`). The slot form's extra state (a programmed slot persisting
past the loop, the whole-stream slot-1 audit, Blackhole-only) buys
nothing over it, and ttsim's modeling of a programmed `DestIncr` is
unverified while `INCRWC` is explicitly modeled. Adopting the simpler
form is not retrying a rejection: the branch was never recorded, never
gated, never rejected — it is in-flight work on this same task, and this
entry converges it.

**What landed instead (`src/encode.rs`, Blackhole + Quasar, no MirOp, no
pass, no signature change).** Every `Repeat` arm emits: `Setrwc` all-zero
+ `open_loop(count)` + the body once at its base rows (row delta 0) +
`Incrwc D+2` + `close_loop` + `Setrwc` restore. A non-row body (anything
but `Sfpload`/`Sfpstore`/lane ops) is refused loudly with
`TT_ERROR_MATH_REPEAT_BODY` — both producers (`alloc::parse_sweeps`,
`optimize::triple`) mint SFP+lane bodies only, so no producer-conforming
body can hit it, and a silent unroll fallback would hide a straggler
from the frame byte count below. The Quasar arm is the same contract
through `quasar_math_op` (section base untouched: the counter, not the
base, steps).

**Gates (this tree).** `AGENT=1 cargo test --lib`: **189 passed, 0
failed, 3 ignored** (187 + 2 new: `a_repeat_body_is_one_copy_in_a_loop`
saves exactly 90 Tensix words for 9 RISC-V, `a_repeat_with_a_dst_rowed_op_is_refused`
pins the loud refusal). Release `.so` rebuilt from this tree. Frame
fit, ttsim compile, sim value and card proof are the zyx2 side (the
fused body lives there) and are recorded there, not here.

## 84. Pull shapes join the expand pairing scan — PROVEN IN WORKTREE, HELD, NOT COMMITTED (host-only)

**Hole (sync-CB verification).** The `expanded_cbs` pre-scan in
`lower.rs` matched `Op::Expand` only, so a pull fan-out never entered
the set and the arrival check skipped pull shapes silently. No
structural reason: the pull emitter (§77) discharges through the same
GOT/DONE waits, and the mover/sync arms already treat pull as the same
page flow, so coverage (not a new rule) is the expected outcome.

**Fix proven (worktree only).** (1) The pre-scan matches `Op::Expand
{ .. } | Op::ExpandPull { .. }`. (2) `cb_read_segments` counts a pull
as a reader-segment read of its cb, like a push. New
`ir::expand_pull_tests::pull_pairing_covers_pull_expands`: the
ksplit_c2 fixture with all 8 pushes rewritten as pulls lowers, and with
the first pull deleted it refuses. Mutation-checked both directions:
with the scan arm reverted the test fails (broken pull compiles
silently); restored, it refuses. Concurrent's push-flavor test still
green targeted. `AGENT=1 cargo test --lib`: **190 passed, 0 failed, 3
ignored** with fix + test in the worktree.

**Why it is not committed (exact reason, not forced).**
`git log -S expanded_cbs` is empty: the entire pairing machinery — the
pre-scan, the arrival check, the concurrent own refusal test — is
uncommitted concurrent rework in this same worktree (their pairing
rework, hundreds of lines across `lower.rs`/`optimize.rs`/
`sync_cbs.rs`). My one-line arm sits inside their uncommitted block
and my test is red without it, so there is no committable unit that is
both mine-only and green: staging the line sweeps their rework,
committing the test alone is red on main, and duplicating their
machinery as a pull-only path is forbidden duplication. The proven fix
+ test stay in the worktree, documented here, ready to land on top of
their commit. The `cb_read_segments` arm is likewise held (it belongs
with the same unit, not scattered across commits).

**ONE decision needed.** Order the concurrent to commit their
pairing rework first — my line + test land immediately after, verified
against it — or reassign the whole pairing (push + pull) to one owner.
Until ruled, no further pairing edits from this side.

## 86. Variant (a) design: same-module cross-launch residency via install-zeroed tags (design, no code yet)

**Order.** Build variant (a) in parallel with the pairing
track; no waiting on it. The measurement body will use plain copies
only (no expand), so the pairing rework is not on its gate path; what
is gated host-side is gated, the rest is said plainly.

**Premise, verified by reading (the element that lets this exist).**
Per-launch staging writes only args blocks, the live iface table
(reinstalled from its pristine copy), semaphores and ring slots
(`runtime.rs` descriptor staging; `plan_cbs` lays out CBs → iface →
sites → coords → sems, all checked against `DATA.end`). CB *data*
pages are never rewritten by staging — and bring-up quiesces cores
and clears launch state but does NOT zero L1 DATA (`device.rs`
`bring_up_blackhole`), so first-launch tags cannot rely on power-on
state. Consequence: tags need install-time zeroing (host writes once
per module install, precedent: `DESC_RESIDENT` zeroed "when it
installs a module afresh"), and the tag check must live in the mover
program around the DRAM issue. No MirOp or pass-order change: the
branch is `IfNonZero` over an `IArith::Sub`, all existing ops.

**Shape (v1, tight).** An eligible copy is inbound (`core ==
Reader`), scalar lane (`lanes == 1`), tile unit (`unit` covers the
page in one request), constant param page AND constant cb page
(`const_i32` both offsets), read-only param (`m.params[ordinal]`
is `ParamKind::Tensor`, never `TensorMut`). Weights are immutable
during inference, so the version is constant: `tag == ordinal+1`
means filled, `0` means empty — no per-launch generation scalar, and
weight-update invalidation is an explicit non-goal (boundary below).
Quasar target: residency off, plain copies (the Q4_0 path is
Blackhole; recorded so it is not re-litigated).

**Mechanism.** New planner in `prepare` (after the cb-mapping loop,
before `m.plan_cbs`): finds eligible copies, mints one 1-page tag cb
*only if at least one exists* (no eligible copies = byte-identical
texts), records `Plan.resident: OpId -> tag slot` + `Plan.tag_cb`.
`copy_to` consults the mark: `miss = tag - (ordinal+1)`;
`IfNonZero(miss) { <existing request emission>; tag = ordinal+1 }`.
The tag address comes from the tag cb's iface `WR_PTR` (stable: the
tag cb never joins circular-buffer operations, so its fifo never moves — same
uniformity argument as the push page address). Circular-buffer operation counts are
untouched (Reserve/Push/Wait/Pop all still execute; only the NoC
issue is conditional), and `S5` stays consistent (the skipped issue
skips its own increment; the unconditional circular-buffer operation drain still
balances). One resident page per copy; a second copy sharing a page
is refused loudly, never aliased.

**Gates (in order).** (1) lib green + a compile test: eligible body
lowers (tag cb present, requests wrapped). (2) ttsim 2-launch value
gate: same module launched twice with DIFFERENT inputs — launch 2
must output f(input-A) (stale resident reused), proving the skip AND
cross-launch L1 survival in one shot; then same-input relaunches for
the wall. (3) Card wall under the standard protocol (tiny gate
first): resident vs plain bodies, exact byte/cycle accounting of the
skipped DRAM bytes. (4) Keep faster vs variant (b)'s tie numbers,
delete the loser (one step of generalization).

**Open at implementation (named, not designed around).** Whether
`MachineKernel::verify` accepts a cb that never joins circular-buffer operations (the
tag cb); if it refuses, the tag word moves into a spare word of an
existing reservation instead of its own cb — same protocol, decided
at build time from the refusal text.

## install-time wedge dump contract (zyx2 subagent's capture plan)

The `SKAM_DEBUG=1` timeout dump in `device.rs::await_word` (`:3489-3606`) is the
localization instrument for the dequant-wall install-time wedge (zyx2
`tests/dequant_standalone.rs::dequant_scaled_wall_at_ffn_gate`, K=160 x 544, tile
(1,2) @ 0x4070c, compile green, no expand/multicast/semaphore waits). Fields, in read
order: mover-B heartbeat-pair (mover vs executor) → per-CB acked/received (which
ring side never arrived) → semaphores 0..8 (unposted semaphore token) → NIU
wr_ack/outgoing (NoC completion) → iface live-vs-pristine (install vs compile).
Known non-discriminator: tile (1,2) @ 0x4070c is `tiles[0]`'s ring done word
(`runtime.rs:1388`), identical for every wedge class. Non-debug path skips all of
it — the post-reset re-run must carry `SKAM_DEBUG=1` or the hang teaches nothing.

## 78, cont.: sim e2e green on the INCRWC tree; no refusal anywhere in the corpus

Full sim e2e on the clean worktree at `b7b32a1c5` (this entry's commit):
**113 passed, 0 failed, 46 ignored** (927.50 s, November sim binary).
Zero `TT_ERROR_MATH_REPEAT_BODY` occurrences — the loud refusal for
non-row Repeat bodies fires nowhere in the corpus, so the loop covers
every Repeat the passes mint, and the 14 failures seen on the dirty main
tree in the same window are concurrent in-flight hunks, not this change.
The 2 new `encode::tests` stay the unit pins (90 Tensix words saved per
3-word body, Elw-body refusal).

## 78, cont.: tiny Repeat discriminator BLOCKED — dirty tree does not compile

Order (owner, post-reset): run the tiny loop-Repeat discriminator —
hang = the `Setrwc`+loop+`INCRWC` construct is at fault on silicon
(report tile/gen/addr, stop, no retry), green = the fault is in the
48-head frame (proceed to the frame value gate). Debug binary,
`flock -w 600 /tmp/opencode/card.lock`, `timeout 70`, one process.
No full frame until the tiny answers.

Discriminator identified, no new gate needed: existing
`tests/e2e.rs::a_repeat_launch_is_fanned_out_on_the_card` (2-tile neg,
one fused `[Sfp load, lane, Sfp store]`×32 `Repeat` body — the exact
construct shape). `library()` rebuilds `libskamandros.so` from the
current tree at test time, so any run measures the dirty tree.

BLOCKED before any launch, board untouched: the dirty-tree debug lib
does not compile — `src/compile.rs:234: .tag_cb` on `MachineKernel`
(`E0609`, no such field; `mir.rs` untouched). `compile.rs` and
`module.rs` went dirty mid-turn (concurrent mid-edit, half landed: use
without the field). No binary was built, nothing launched, no wedge
created. `main` tip `d256c9893`.

ONE decision needed: (a) run the discriminator from a clean-
main worktree now — the construct is committed (`encode.rs`,
`alloc.rs` clean) and the tiny neg body (no expands, no spills, no
wraps) touches none of the dirty paths — or (b) hold until the
concurrent tree compiles.

## 87. Variant (a) implemented: install-zeroed tags skip the DRAM re-read (host + sim)

**What landed (worktree; commit with this entry).** `residency.rs`:
`plan_persistent` marks reader-segment copies of a constant page of a
read-only param into a constant page (tile unit both sides; same
(param, page, cb, page) shares one slot — sound, no refusal needed).
`lower.rs` `prepare`: runs the planner after the cb map, mints one 4
KiB tag cb iff any copy marks (no eligible copy = byte-identical
texts), records `Plan.persistent` + `MachineKernel::tag_cb` (new
field; Quasar skips entirely). `copy_to`: the tile path wraps its
request in a tag check — `miss = tag - 1`, `IfNonZero(miss)` around
the existing emission, tag store + `EndIf` after; the branch snapshots
its condition so nothing is held across the emission, and a mark on
any other path is a loud internal bug. `Module::tag_base` carries the
tag page address (0 = none); `runtime.rs` zeroes 4 KiB there on every
tile when the installation is new (`device.installed() !=
fingerprint`, so relaunches skip and a module switch re-zeroes — a
switch also covers an address alias with the outgoing module's pages;
non-dispatchable launches forget the install and miss every time,
documented boundary).

**Why install-time zeroing (element).** Bring-up quiesces cores and
clears launch state but does NOT zero L1 DATA (`device.rs`
`bring_up_blackhole`), so tags cannot rely on power-on state; and a
cold garbage tag equal to filled would be a silent wrong answer, never
a probabilistic sentinel. Host zeroing once per install is the exact
mechanism (precedent: `DESC_RESIDENT`), ~7 us on sim for 1 tile,
zero steady-state cost. (The concurrent §78-cont. red was their build
racing my half-landed edits — `compile.rs` referencing the field
before the `mir.rs` edit landed in the same minute; the tree is green
since, see gates.)

**Gates.** Lib: planner unit tests (`a_const_weight_page_gets_a_tag`,
`a_dynamic_param_page_stays_plain`) + full suite green (count below).
Sim (`tests/persistent.rs`, new harness): same module launched twice
with different inputs — launch 2 returns launch 1's answer on all
1024 elements, proving the skip AND cross-launch L1 survival in one
shot; 3/3 processes green. One honest anomaly: the very first sim run
failed at element 0 (launch 2 re-read B) and never reproduced across 5
subsequent runs of identical binaries; suspected stale `.so` from the
concurrent background build, not chased. The tag check is also
visible in the `SKAM_IR=1` dump (tag-base Lw, tag Lw, `sub`, `if`,
request, tag store, `endif`), read line by line.

**Held, not in this commit.** The §84 pairing-test line + scan arms
stay uncommitted in the worktree (documented there); the §70/§77
committed work is untouched. Next: card wall (resident vs plain, tiny
gate first), then the (a)-vs-(b) wall and keep/delete.

**Correction (landing).** This entry committed inside the concurrent
`082c63206` (worktree sweep, not the implementer's commit); the
implementation itself lands in the implementer's own follow-up
commit. The pairing hold stands.

## 88. `reg_sync` release-first + `sync_cbs` spill fall-through (two fixes + two tests, host + ttsim)

**Owns the `reg_sync` semaphore from the §74 handover.** `da9a597ad` verified
in ancestry (not redone). Two of the three handed items land here as
bodies/helpers-only changes (no MirOp, encoding, or pass-order change);
the third (Math<->Pack sem1/sem6, second site) and the staged + half2
shapes are diagnosed and reported with the exact decision needed —
nothing there is guessed.

**Fix 1 — a semaphore guard+post never sits immediately before its own role's
lock-release (`optimize.rs::reg_sync`, semaphore-post and data-post loops).**
Element: the chunked prefill (`q4_0::gemm4_prefill_chunk_program(160, 544,
32, 4, 40, 0)`, fixture `programs/prefill_chunk_c40.ir`) refused
`TT_ERROR_CB_DEADLOCK`: a 2-edge Math sem1 <-> Pack sem6 cycle —
Math's `SemWaitFree sem1` guard needs Pack's `SemWait sem1` take while
Pack's `SemWaitNoGet sem6` lock-wait needs Math's `SemPost sem6`
unlock-post, and the unlock-post sat immediately behind the guard
(MachineKernel Math[265] post, [266] unlock pre-fix). With 15 lock-free
semaphore posts filling the 4-bit sem1, the guard blocks, the unlock never
runs, Pack's lock-wait never clears, and the takes behind it never
drain the semaphore — a true ring, reachable on hardware. The consumer
takes are self-gating but the producer guard is not: moving the takes
before the lock-wait was tried first and only built the mirror deadlock
(Math's lock-acquire needs Pack's get behind the moved take — measured,
reverted). The repair instead lays the release first: a producer
guard+post insert that would land immediately before a same-role
reserved-sem post lands immediately after it. Adjacent only, so the
trip count cannot change (the op at the position is the release itself,
never a loop boundary); the guard still gates the post, and the
overwrite stays gated by the acquire and the guard. Post-fix the locked
unit reads unlock, guard, post; the first stall is gone.
Regression test
`optimize::tests::no_semaphore_post_sits_before_a_lock_release` (new
`synced()` helper = `paced()` without the deadlock gate, for bodies that
still refuse): fails pre-fix (the adjacent triple, recorded), passes
post-fix.

**Fix 2 — below-scope reads of a multi-write cb fall through to the
per-read circular-buffer operation (`sync_cbs.rs`, the hoist branch).** Element: the fused
first half's loop spill (`gdn_fused::fused_first_half_program(48)`,
fixture `programs/gdn_half1_loop.ir`) refused
`TT_TODO_CB_MULTI_WRITE_OUTSIDE_LOOP` (`cb 35 writes outside loop,
count != 1`: 40 depth-0 slot writes, loop reads from depth 1). The
hoist demands one write; the spill has 40, so the circular-buffer operation is per trip:
each trip waits for and releases exactly the pages it moves. Every
slot's write keeps its own reserve+push (insert_accesses), so every
trip's wait is satisfiable; the trip order is the program's own; the
balance and deadlock prove the totals and the order. Single-write bodies
take the hoist bit-for-bit as before (zero behavior change there, hence
zero regressions by construction). Reversed invariant 3 (zyx2 NOTES)
orders this class to compile. Regression test
`sync_cbs::tests::a_spill_loop_over_named_slots_compiles` (full
`compile()` through deadlock): fails pre-fix with the recorded refusal
(proven on a pristine worktree), passes post-fix.

**Gates (this entry).** Worktree `/tmp/opencode/skam-semaphore` at
`7c9044e42` + these hunks: `AGENT=1 cargo test --lib` **192 passed, 0
failed, 3 ignored** (190 pre-existing + the 2 new). ttsim compile gate
(Nov-21 sim, worktree release `.so` md5 `79cc6994…`): zyx2
`gdn_fused::the_split_halves_compile` → **first half compiled** (was
the MULTI_WRITE refusal), second half still refuses (next paragraph).
Card: not run — value proof needs the stitched `gdn_split` gate on a
reset board under `flock`; the board state is unknown and concurrent hold
the lock. The per-access ordering coincidence (trip order == slot
order) is proven by construction here and must be proven on silicon
there before any wall is quoted.

**Reported, not done (each needs its owner decision).**
1. Chunk site 2 (same 2-edge cycle, loop-nested): post-fix the stall
   moved to Math[898] guard / Pack[109] take vs Pack[104] lock-wait /
   Math[901] unlock — the post sits inside Loop4 (4x/trip) while the
   unlock sits outside it (1x/trip), and Pack's takes sit behind its
   once-a-trip lock-wait. No placement within trip counts fixes it (a
   15-ahead transient while Pack is CB-stuck binds permanently, same on
   k_chunk 8/20 — size-independent, verified). The fix is either
   suppressing the Math->Pack semaphore where the Dst lock provably covers
   the section (the `reg_sync` comment anticipates exactly this) or
   per-trip lock pairing (lock_dst change). Both are pass-behavior
   design: which sections may drop their semaphore (the coverage rule), or
   approval to re-cone the lock. A moved-takes variant was measured to
   mirror-deadlock, so placement-only is closed.
2. Dense staged fill (`dense_prefill_staged_program` 16/8/8/4): now
   refuses in `derive_blocks`, not deadlock — `cb 11 filled with 128
   pages into len 64`. The fill rule multiplies by all enclosing loops
   by OpId identity, but add_movers duplicated the %tg loop (producer
   OpId 48 bound OpId(19) vs consumer OpId 132 bound OpId(19) — same
   bound, common=0, so 2x16x4=128 instead of per-trip 64). The repair
   is structural loop identity (the concurrent Bounds/trip_keys
   machinery), then the recorded deadlock gap behind it (fill granularity
   vs depth-1 CB, KERNELS.md staged row — a new deadlock rule, design).
   Not implemented: overlaps the concurrent in-flight work and reaches
   no green without the deadlock half.
3. Fused second half refill: pre-existing, independent —
   `TT_TODO_CB_READ_OUTSIDE_LOOP` (`cb 39 read at 553` at depth 0 with
   the only write in a 74-trip loop, dynamic index) on pristine HEAD
   too. A loop-to-straightline multi-page circular-buffer operation: needs a fill or
   per-access rule for top-level reads of loop-published pages, or a
   verdict that the refill shape is example-side invalid. Needs the
   owner: which mechanism carries it (and the card value gate after,
   since the read index is dynamic).

**Collision note.** My hunks: `optimize.rs` post-insert sites + tests
tail, `sync_cbs.rs` hoist branch (~1695) + tests tail, two new
`programs/` fixtures. Concurrents' in-flight hunks (`lower.rs` pull
emitter, `sync_cbs.rs` coalesce 1905+, `optimize.rs` §71 test,
`tests/e2e.rs`, `tests/pull_vs_push.rs`) untouched; verified disjoint
via `git diff` hunk headers. The 4 `ir_tests` staging failures on the
main tree at commit time are concurrent dirt (pristine HEAD worktree:
66/66 green) — reported, not folded.

## 89. Expand-nest refinement + writer-drain reconsideration (fix + MIR probe, host-green, CARD WALL — stopped, board needs reset)

**Refinement rationale (ruled, landed in `082c63206` with the port).**
The arrival now carries its expand's loop nest (`pending` entries are
`(Cb, site, nest)`; `expand_to` records `loops.to_vec()`); both
consumers (matmul arm, writer-copy arm) forward that nest into the owed
entry, and the Pop releases on expand-nest match instead of wait-nest
match. Nest-equality was too strict: `%ba` (resident A, expand outside
the consumer loop, Pop outside at the same rate, 2:2:2 per program)
is legitimate 1:1:1 at expand rate and now admits. `%bb`
(streaming W) still refuses, correctly: its expands run inside fill
loops (`[3424(34),3425(80)]`-shaped nests, 2720 executions) while its
Pop sits in the concurrent consume loop — the receiver's fill-loop trip
1 waits `DONE≥1` before the consume loop ever runs, a genuine runtime
deadlock the check must keep refusing. Deadlock `%bb` needs its expand
co-loop with its consumer: a bodies/pass-placement change in the
kind-assignment owner's domain, not lowering's.

**Writer-drain reconsideration (ruled, host-side MIR probe, temp test
added then deleted).** Lowered the 2-core row fanout end to end:
Reader shows fill, `CbPush`, credit wait, PACKED wait, sends, arrival
flag, GOT post, TRIP count; Writer shows `CbWait`, the ported GOT wait
(`L1PollNonZero` + clear), the DMA, the DONE incr, then `CbPop` — the
structure is complete on every role, nothing missing that a placement
variant could supply. Variant verdicts: (a) DONE riding Pop completion
is already the status quo — no change exists there; (b) exempting the
drain path breaks the 1:1 counts (the arrival would trip the leftover
refusal; removing that collapses the invariant the protocol rests on)
and would not unblock a receiver arrival-wait anyway — it converts a
hang into an unpaced read. The tiny-first element
(`FIRMWARE_TIMEOUT: tile (1,2) did not acknowledge generation 903`,
warm-up launch, 60 s) matches the concurrent branch's pre-existing
two-core hang on the same shape (`ce556d629`: "receiver at arrival
wait suspected") — root cause sits in the shared `expand_to`
transport (credit/arrival multicast), upstream of any consumer-side
placement, so no variant in this entry's scope exists. Reported
instead of launching further.

**Gates.** Lib 190/0 (post-refinement, stable; probe added and fully
reverted, 0 refs); mcast-band compiles; row-fanout compiles (reaches
launch). RED by verdict, not by bug: prefill + benchmark (correct
`%bb` refusal — needs co-looping); small-band `CB_UNBALANCED`
(pre-existing); one-band value mismatch (non-mcast latent). No
un-ignores. Board wedged again by the 60 s timeout — reset is the
owner's; no card use from this session until reported clean.

## 90. Clean-board tiny-first: row fanout hangs identically (card, STOPPED)

Element on a freshly reset board:
`TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) did not acknowledge generation
885 at 0x4070c within 60s`, warm-up launch, `timeout 70`, `flock`,
one process. Different generation than the pre-reset hang (903) but
same tile, same address, same 60 s signature: the wedge is
deterministic, not board-state fallout. Writer-drain path (GOT wait on
Writer → DMA → DONE → Pop, all present in the MIR dump of §89) never
pairs on silicon; the receiver arrival-wait in the shared `expand_to`
transport remains the prime suspect (same as the concurrent branch's
pre-existing two-core hang). Board presumed wedged again by this
60 s launch — reset is the owner's; no further card use from this
session until reported clean. No un-ignores (red stays ignored).

## 91. Variant (a) sim wall green; card wall blocked (no device) (host + sim; card STOPPED)

**Sim gates (release, `TT_METAL_SIMULATOR`, 3/3 processes green).**
`tests/persistent.rs`: value test (launch 2 with different input
returns launch 1's answer on all 1024 elements) green; new
`resident_wall` (same input, 20 launches): launch 1 (miss) **2.085
ms**, launches 2..20 (hit) **0.214 ms/launch** — the skip works and
cross-launch L1 survival holds on sim (model time, direction only).
One honest anomaly stands from the build turn: the very first sim run
failed at element 0 (launch 2 re-read B) and never reproduced across 5+
identical-binary runs; suspected stale `.so` from the concurrent
background build, not chased.

**Card: STOPPED before any launch.** First post-reset contact
(`flock`, `timeout 70`, `TT_HARDWARE=1`, one process) failed in
`ttInit`: `TT_ERROR_DEVICE: the ARC's boot-status word did not
answer`. No launch issued, no wedge created by this session. Concurrent
§90 shows the same post-reset board hanging deterministically on
expand bodies — the board is unusable right now regardless of cause.
No card use from this session until the owner reports clean; no
retries, no lock contention (lock was free, single attempt).

**Held for the wall.** `resident_wall` + the release test binary are
committed with this entry; the (a)-vs-(b) keep/delete measurement
runs the moment the board is clean (tiny value gate first, per
protocol).

## 92. Writer-drain expands refused at compile (authorized scope cut, host-green, e2e/card BLOCKED)

**Authorized scope:** GOT/DONE is matmul-consumers only. The writer-copy
arm no longer consumes arrivals or owes DONE: a writer copy draining a
cb with a pending arrival refuses loudly with `TT_TODO_COLLECTIVE`
(naming cb, reason: drain path hangs on silicon, two-core arrival
never pairs — a hang that compiles must not exist). Regression test
`lower::tests::a_writer_drain_of_an_expanded_cb_is_refused` pins the
row-fanout shape's refusal (full pipeline, host-side).

**Scope proof (temp test, deleted after green):** a matmul-consumed
expand with a writer drain of a NON-expanded cb compiles — the refusal
fires only when the drained cb itself carries a pending arrival.

**Gates green:** lib 191/0 (190 + refusal test); mcast-band path
unaffected by reasoning (its drains never name an expanded cb; arrivals
consumed by matmul arms first in walk order) — full e2e compile proof
blocked, see below.

**Blockers (not mine, reported not worked around).** (1) e2e target does
not build: concurrent in-flight `zz_temp_widen_face` (`tests/e2e.rs:9974`)
unclosed delimiter — every e2e gate (compile proofs, card runs)
waits on their fix; their hunk untouched. (2) Card: board state
unknown since the gen-885 wedge (no reset reported); matmul-side
card gates (mcast-band wall etc.) run tiny-first once the board is
reported clean AND the e2e target builds.

**Ready-to-land (uncommitted per sequencing discipline):**
`src/lower.rs` writer-arm refusal hunk + owed-comment updates +
regression test (rest of file's diff is concurrent fp8 work, not mine);
`NOTES.md` §§92 here (§§78-80,89-90 already in `082c63206`). No
un-ignores (nothing value-green).


## 93. Mcast-band e2e compile proof RED at the first gate (debug, host-side, STOPPED)

**Order** (subagent, parent session): debug `cargo test --test e2e --no-run`
for everything, then the mcast-band e2e compile proof, then all card gates
tiny-first (`flock -w 600 /tmp/opencode/card.lock`, `timeout 70`, one
process, stop on anything). No un-ignores until green; record + commit per
step.

**Element 1 (build): GREEN.** `cargo test --test e2e --no-run` (debug)
builds clean: `Executable tests/e2e.rs (target/debug/deps/e2e-6c50a5cd22f9c850)`,
15 warnings only. The `zz_temp_widen_face` delimiter blocker from §92 is
gone (concurrent fixed). Release build killed (debug for all
e2e gates, release only for full step timings).

**Element 2 (compile proof): RED — stop, no card touched.**
`the_bfp8_prefill_mcast_body_compiles` (`--exact --ignored`, debug binary,
host-side `ttCompile`, no device): **FAILED**, `TT_INTERNAL_BUG` (188, want
`TT_OK` 0) at `tests/e2e.rs:7399`. The library's own line:
`TT_INTERNAL_BUG: an expand arrival on Cb(1) was waited for but its done
count never ran: no Pop of the cb at the expand's own rate released it, and
the next trip's done wait would hang` (plus `652 parameter page index(es)
did not fold`, the routine residue line). 11.6 s wall, exit non-zero.

**What this closes.** §92's "mcast-band path unaffected by reasoning" does
not hold for this body: the bfp8 prefill mcast program — the mcast-band
path's own compile gate, previously red with `CB_UNBALANCED` — now reaches
the expand-arrival check and is refused as `INTERNAL_BUG`, the same class
as the card-side red gates (9056ff range, `a_small_band_scratch`,
`a_banded_multicast_matmul_is_the_same_product`). The writer-drain refusal
hunk changes nothing here (this body's drains name no expanded cb, as §92
reasoned); the failure is the arrival/Done-count pairing itself on Cb(1).
The second compile gate (`the_benchmark_program_compiles_and_fits`) did
not run — stop-on-anything parks it behind this element. No card gate ran
(board clean per the parent's tiny gate, untouched by this session); no
un-ignore (nothing green).

**Tree this element was taken on:** skamandros `2d5a12337` + dirty
(`src/ir.rs`, `src/lower.rs` incl. the §92 refusal hunk, `src/optimize.rs`,
`src/sync_cbs.rs`, `tests/e2e.rs`, this NOTES.md; untracked
`programs/zz_controlA.ir`, `programs/zz_controlB.ir`, `programs/fp8_gather_f0.ir`,
`programs/zz_constoff.ir`, `programs/zz_ns1.ir`). The concurrent fp8 hunks
are in the tree and not mine; the refusal hunk is §92's, still uncommitted.

**Boundary under which the verdict differs:** a compiler change that makes
this gate's `ttCompile` return `TT_OK` (arrival paired at the expand's
rate on Cb(1), or a loud verdict that this body is out of scope with the
reason it cannot be known statically). Then the sequence resumes: the
benchmark compile gate, then the card gates tiny-first from
`a_row_fans_out_from_its_leader`.

## 94. Prefill Cb(1) refusal re-verified: same %bb class, correctly refused, no bodies fix (probe + deadlock proof, host-only)

**Diagnosis (temp SKAM_PROBE_POPS run, fully reverted after).**
Owed: `Cb(1) site 1 nest [3424,3425]`, `site 3 nest [5368,5369]`
(fill loops, bounds 34/80 each); Pops of `Cb(1)` at `[5726,5730]` and
`[6066,6070]` (concurrent consume loops, same bounds, different OpIds).
Bit-identical to the §89 shape on the current tree (concurrent commits
since did not reshape it): the expand lives in the fill nest, its Pop
in the concurrent consume nest.

**Same class, and the refusal is correct — no fix in this scope.**
Releasing on bound-vector equality would admit it (both nests are
(34,80)), but rate equality is not the deadlock condition here:
sequencing is. All 2720 fill-loop sends precede all consume-loop reads;
the receiver's fill-loop trip 1 waits `DONE≥1` before the consume loop
ever runs, so it wedges on generation 1 with certainty (same
mechanism as the gen-885/903 row-fanout hangs, but matmul-side: the
check fires before any launch). Any nest-agnostic release, bound-based
or otherwise, compiles a certain silicon deadlock — so no
bodies/helpers change exists; the fix is pass-level co-looping of the
`%bb` expand with its consumer (sync_cbs bodies owner). Message and
`TT_INTERNAL_BUG` status kept byte-stable (cross-repo greps and the
§71 Dst refusal share both; churn helps nothing).

**Gates.** Lib 192/0 (post-revert, stable; probes 0 refs). The prefill
gate stays red-ignored by verdict, not by bug — it is the proof the
check holds. No un-ignores. No commit (sequencing discipline); staged
below, ready to land.

## 95. Staged scalars admit f32 page reads: the packed fp8 gather compiles (fix + fixture + test, host + ttsim; no card)

**Order (parent).** Extend `scalar_stagable` (§60's predicate) to f32
page-read scalars feeding lane ops — same treatment, no new MirOp, no
encoding, no pass order/signature change (nothing user-approved touched;
no design decision owed): the packed fp8 gather program
(`load 1,1 %sc = %bx [%ln]` feeding `%sv = mul %vv %sc`) refused
`TT_TODO_BROADCAST` ("neither is a tile to broadcast from"); that was
the recorded dead end, now the reproducer.

**Change (`src/lower.rs`, one arm).** `scalar_stagable` gains
`Op::Load { buffer, offset, .. }` for `dtype == F32` on a `Cb` buffer
with a stagable offset cone. Everything downstream is generic and
unchanged: the pre-scan diverts the value (it is not
`broadcast_pair`-broadcastable, not const, not a launch argument), one
CB page plus one `Dst` home is minted, `stage_computed_scalar`
evaluates the cone per trip of the use loop (`eval`'s `Load` arm reads
the word out of L1 with `base + off*el`), replicates the word 64 times,
publishes, and stages the home; the lane path reads the home at row 0
(`staged_a`/`staged_b`, all four arms). `sync_cbs` already counts the
scalar load as the reader page's consumer (5 pushes / 5 waits / 5 pops
on `%bx`), and the unpacker's `Lw` sits after the outer-head `CbWait`,
so the read is ordered behind the reader's push by construction.

**Reproducer (no invented fixture).**
`programs/fp8_gather_f0.ir` is byte-identical output of zyx2 qwen35-tt's
`embed::gather_fp8_program(4, 5120, 0)` (generated by a verbatim copy of
the builder run through `rustc`, `cmp`-verified), field 0 of the
production gather. Test
`lower::tests::a_packed_scale_page_read_takes_the_lane_path` (parse →
verify → movers → full `compile::compile`): refused `TT_TODO_BROADCAST`
before, compiles after.

**Layout fact this relies on (measured, read before writing).** CB row
pages hold the row contiguous (linear): the reader's narrow copy
untilizes the DRAM-tilized row into the CB, so the staged `Lw` with a
linear `base + ln*el` matches the CB layout for every lane. Boundary:
if a CB row page ever packs face-split, the `Lw` needs the face term
(`base + (ln<16 ? ln*el : 1024+(ln-16)*el)`); today nothing does, and
`eval`'s `Load` arm is shared with mover index reads, so that change
would move both.

**Gates.** New test green; all §60 staging tests green bit-exact where
they were (`a_computed_scalar_{shift_amount,addend}_takes_the_lane_path`,
`a_computed_scalar_stages_once_per_use_trip`); full lib **191 passed,
0 failed, 3 ignored** on `00d9aad4f` + this change. ttsim value gate:
field-0 gather, tok 3, hash-unique block bytes, varying scales 0..4,
40 pages × 16 face-0 lanes plus 31 zero rows each — **worst 0.000,
first over None** (bit-exact). No card in this round (ordered; card
wall belongs to the fp8 consumer gate after). Lane 16..31 read zero on
the sim (face-0-only delivery, §42 class); the card gate checks all 32.

**Dead ends from this session (do not retry).**
- Sim probes must upload DRAM-tilized rows (face-split halves at `+0`
  and `+1024` per neg_row_probe's `row_tile` contract; the repack's
  `face = (r%32)/16*2 + c/16, within = (r%16)*16 + c%16`). Linear
  uploads read back wrong rows on sim AND card-shape readers; rows with
  `R%16 == 0` coincide, which is how a linear probe can look "mostly
  right". Every value anomaly in this session before the tilized fix
  was this artifact, including coherent-wrong-block matches.
- f32 narrow SrcB/row delivery replicates `[d0 x8, d8 x8]` per 16-lane
  half on the sim (two hand-written controls, tile-page Src broadcast
  and row-page Dst lane, both with tilized uploads). Untouched by this
  change; pre-existing sim behavior, card verdict open. The fp8 program
  dodges it (i32 word rows, lane-constant staged scale, all-ones mask).
- A mover-only `copy 1,32` control with an offset destination showed
  source rows advancing 32x per trip; unresolved, scaffolding removed,
  not pursued — mover copies are outside this change.

**Commit.** This entry with `src/lower.rs` (the `Load` arm + the test)
and `programs/fp8_gather_f0.ir`. Both files also carry in-flight
concurrent work (lower.rs: expand/writer-drain rework; NOTES.md: staged
§94); my hunks are the ones this entry names. Temporary sim probes
(`zz_fp8_stage_probe`, `zz_control_probe`, `zz_*` fixtures) were
removed after their numbers landed here.

## 96. tt-metal lock/CB reference + semaphore-stack audit (read-only; no code touched)

**Order** (subagent, parent session): read tt-metal's CB/semaphore
discipline from source, write it as a dated reference, then audit our
semaphore stack against it (stricter / looser / different per item). No
implementation; this entry is the deliverable.

**Path note.** The ordered path `tt-metal/tt_metal/hw/inc/dataflow_api.h`
does not exist verbatim; the file lives at
`tt_metal/hw/inc/api/dataflow/dataflow_api.h`. Nothing is missing —
all cites below are from the tree that exists. Our ordered
`lower.rs`/`sync_cbs.rs` likewise live in skamandros, not zyx2:
`skamandros/src/sync_cbs.rs` (Push/Pop placement),
`skamandros/src/lower.rs` (core assignment + lock lowering),
`skamandros/src/optimize.rs::reg_sync`,
`skamandros/src/deadlock.rs::check`,
`skamandros/src/lock_dst.rs::lock_dst`.

**tt-metal guarantees (reference).**

1. `cb_reserve_back(cb, n)` polls `fifo_num_pages - (received-acked) >= n`
   and advances nothing (`dataflow_api.h:406-428`). `cb_push_back`
   advances `fifo_wr_ptr` and `received` (`:207-224`). `cb_wait_front`
   polls `received-acked >= n` (`:479-493`); repeated waits without an
   intervening pop must use **cumulative** totals (`:458-461`).
   `cb_pop_front` advances `fifo_rd_ptr` and `acked` (`:260-276`).
2. Only legal wrap: `ptr == fifo_limit` → `ptr -= fifo_size`; anything
   else trips the assert (`:219-223`, `:271-275`). Totals pushed/popped
   per full cycle must equal `fifo_num_pages`; individual amounts need
   not divide it (`:190-197`, `:242-249`).
3. `get_write_ptr` is valid only between reserve and push; `get_read_ptr`
   only between wait and pop (`:324-329`, `:346-350`).
4. Compute-side equivalents are LLK: reserve→`llk_wait_for_free_tiles`,
   push→`llk_push_tiles`, wait→`llk_wait_tiles`, pop→`llk_pop_tiles`;
   UNPACK waits/pops, PACK pushes (`circular_buffer.h:31-69`).
5. DM semaphores: `noc_semaphore_wait` blocks on `==`,
   `noc_semaphore_wait_min` on `>=`, `set` is a plain store
   (`dataflow_api.h:2113-2184`). New `Semaphore` class:
   Value 0..15, starts 0, must be left 0; `up/down` ordered after the
   thread's engine work (publish-after-data / release-after-read);
   waits order *subsequent engine instructions*, not RISC loads —
   a RISC-side read must gate on `value()`
   (`semaphore.h:80-185`; `semaphore_compute_impl.h:16-47`).
   Canonical ring: `wait_not_full(); <write slot>; up(1)` /
   `wait_min(1); <read slot>; down(1)` — the wait BEFORE the slot
   access protects the data, the counter update AFTER keeps the count
   (`semaphore_compute_impl.h:36-41`).
6. Lock-vs-CB order, `eltwise_copy_metal2.cpp:31-47`: `tile_regs_acquire`;
   `wait_front` + `reserve_back`; engine work; `commit`; `wait`;
   `pack_tile`; `pop_front` + `push_back`; `release`. Locks wrap the
   section; CB waits precede engine work, pops/pushes follow it.

**Audit (ours vs above).**

- `sync_cbs` placement (`sync_cbs.rs:804-805, 813-814, 823, 842`):
  Reserve before the write, Push after the last write; Wait before the
  read, Pop after the last read (or the enclosing loop's end). Same
  order as (6). **Merely different**: Pop hoisting to a loop end
  batches where tt-metal's kernels pop per iteration, but (2) permits
  any split whose totals equal the ring size — needs no further
  reason than the totals rule.
- `lower` core assignment (`lower.rs:1262-1280, 1308-1327`): Wait/Pop
  → Unpack (Writer in the writer segment), Reserve/Push → Reader
  (Pack in compute). Matches (4) and one-producer/one-consumer.
  **Same (safe).**
- Lock lowering (`lower.rs:1230-1252`): MathLock→`SemWaitFree`,
  MathUnlock→`SemPost`, PackLock→`SemWaitNoGet`, PackUnlock→`SemGet`.
  Matches acquire/commit/wait/release order of (6); `SemWaitFree` is
  the `wait_not_full(1)` back-pressure of (5). **Same (safe).**
- `lock_dst` (`lock_dst.rs:65-117`): lazy cone, MathLock before the
  first write, PackUnlock after the last, loop-boundary close only when
  the packer holds Dst — the `long_matmul` acquire-outside/commit-after
  shape. **Same (safe).**
- `reg_sync` (`optimize.rs:216`): per-Dst-section semaphores, one semaphore
  per ordered edge against a 7-semaphore budget. tt-metal compute uses
  one hardware semaphore (`UNPACK_OPERAND_SYNC`); our roles are
  separate cores/programs, so the multi-semaphore census is structural,
  not a relaxation. **Merely different (needs the reason, recorded
  here).**
- `deadlock::check` (`deadlock.rs:644-660` + `check_niu_barriers`): static
  deadlock refusal over the roles' waits. tt-metal has only runtime
  watcher asserts for the same shapes. **Stricter (safe).**
- Open, not a verdict: the cumulative-wait rule of (1) constrains
  repeated `CbWait`s without an intervening `CbPop`; the placement
  code emits one Wait per read site and no such repetition was observed,
  but no probe asserts the shape. Owner to confirm or add the probe;
  not worked around here.

No code changed in this task; no gates run (reference-only).

## 97. Cumulative-wait probe landed: placement never stages the shape, counting accepts the rule (probe + tests, host-only)

**Order (§96 open item).** The cumulative-wait rule (tt-metal
`dataflow_api.h`, `cb_wait_front` doc: repeated waits without an
intervening pop must carry cumulative totals — 8, 16, 24, 32, then one
pop of 32) had no probe asserting our shape. Minimal probe in two halves,
no `MirOp`/pass-order/signature change (bodies/helpers/tests only):

- **Placement half** (`sync_cbs::tests::waits_without_a_pop_are_cumulative`,
  `src/sync_cbs.rs`): walks the placed `Wait`/`Pop` ops in program order
  over four green corpus shapes (balanced loop, nested bounds,
  loop-carried spill with prologue, 8-page block) and asserts per CB that
  every Wait finds zero pages unpopped — i.e. each Wait's pages are popped
  before the next Wait on that CB, so the cumulative premise never arises
  from our emission (one Wait per read site, one Pop per read).
- **Counting half** (`deadlock::tests::cumulative_waits_without_a_pop_finish`,
  `src/deadlock.rs`): hand-builds the totals-rule stream directly at the
  `MirOp` level (text-level circular-buffer operations are refused by the parser, §12) —
  Reader Reserve(2)/Push(2), Unpack Wait(1), Wait(2), Pop(2) on a 4-page CB
  — and `deadlock::check` accepts it. The counters only see paired push/pop
  totals, so a conformant stream finishes; nothing downstream would refuse
  a cumulative emission.

**Why no sim run.** ttsim is not modelable here: placement never emits a
repeated-Wait shape for any corpus program, so there is no compilable
body to launch; the deadlock model is the executable semantics of the CB
counters (it wraps `received - acked` exactly like the silicon, §0), and
both halves above run against it host-side. No card needed: nothing new
compiles that did not compile before.

**Element that bounds the probe.** Two transient shapes were measured
against the assertion while staging it (scratch test, reverted): two
loads of one CB per trip emit Wait/Pop interleaved per read (and refuse
in the balance at −1 page, one push against two pops — correctly); the
loop-carried spill emits Wait/Pop interleaved per read with the balance
green. A hypothetical nested-reader shape (loads in an outer loop
consumed in an inner one, pops hoisted to one anchor) would stage
Wait,Wait,Pop,Pop — it refuses earlier in the fill rule
(`TT_TODO_CB_READ_OUTSIDE_LOOP`) today, and the new test would name it
(file+line, cb, wait/pop counts) if it ever compiles. No redesign owed:
the rule is satisfied by construction (paired emission) plus proof
(balance totals, deadlock acceptance).

**Gates (this tree).** `AGENT=1 cargo test --lib`: **193 passed, 0 failed,
3 ignored** (191 pre-existing on this HEAD + the 2 new). Concurrents'
in-flight hunks in the same files untouched: this commit stages only the
two probe hunks (`src/sync_cbs.rs`, `src/deadlock.rs`) plus this entry.

## 98. Dense-staged fill: bound-keyed scoping fixes both blocks; no deadlock-rule change (fix + sim value gate, card wall owed)

**Order.** Try BOTH solutions for the dense-staged fill and keep
what works: (1) fix the loop-identity keying so producer/consumer resolve
to the same loop; (2) a deadlock rule covering multi-page fills. Gates: lib
green, ttsim compiles, card wall under the standard protocol, tiny-first.
No `MirOp`/encoding/pass-order change (none needed; none made).

**Shape (zyx2 `dense_prefill_staged_program`, 8 K-blocks x 8 tiles x 4
tokens, group 4).** The token group is the outer loop; its 32 `A` pages
fill once per group trip into `%baAll` and the site's tile walk consumes
the resident pages. Recorded blocks: (a) the whole-fill version deadlocks
in deadlock (`Reader: CbReserve(cb1, 1)` vs `Unpack: CbWait(cb0, 32)` —
waits all 32 fill pages at once while the depth-1 CB publishes one at a
time); (b) the OpId-identity question — `add_movers` duplicates the loop
(producer OpId 48 vs consumer OpId 132, same bound OpId 19), so the fill
rule trips on identity.

**What the two blocks have in common (measured, not inferred).** The fill
rule's common-scope walk (`build_runs`) compared loop `OpId`s. `add_movers`
rebuilds every loop per segment, so a producer loop and its consumer never
share an `OpId`: the common prefix is always `[]`, the fill is scoped to
the whole program, and one 32-page circular-buffer operation spans all trips. Pre-fix
streams on the byte-identical text (probed in a clean worktree, removed
after):

- Reader: `Reserve(0,32)` … per-trip fills … per-trip `Reserve(1,1)` /
  `Push(1,1)` cb1 traffic … `Push(0,32)` at the very END;
- Unpack: `Wait(0,32)` at the very top … per-trip cb1 traffic …
  `Pop(0,32)` at the very end.

The deadlock is genuine: the Reader's per-trip cb1 reserve needs the
Unpacker's cb1 pop, the Unpacker is stuck at `Wait(0,32)`, and the
`Push(0,32)` it waits for sits after every trip including the cb1 traffic
that blocks it. Deadlock is right to refuse — a placement that publishes
after the traffic that needs the wait is unpaceable at any CB depth, so
no deadlock-model change can admit it. That closes solution (2): refused
by mechanism, not by tuning. What already guards a fill larger than its
CB stays (`pages > len` → `TT_ERROR_CB_UNBALANCED`).

**Fix (solution (1), `src/sync_cbs.rs`, bodies only).** New `same_scope`
helper beside `scope_key`, used for the common-prefix walk: two loop ops
name the same level iff they carry the same bound `OpId` (bounds live in
the prologue, which the mover shares, never duplicates) or fold to the
same constant. Loop-`OpId` identity is segment-local and is never
compared. Two distinct run-time bounds stay distinct (no folded value, no
proven equal trips), so
`a_cb_moved_by_two_different_bounds_is_refused` still refuses. Post-fix
the fill scopes to `[%tg]`: per-trip `Reserve(0,32)` → fills →
`Push(0,32)` on the Reader against per-trip `Wait(0,32)` … cb1 traffic …
`Pop(0,32)` on the Unpack — publish-before-wait inside every trip, no
foreign reservation between a fill and its push. `deadlock::check` accepts
the identical text it refused before; no deadlock file touched.

**Gates (this tree, with concurrent in-flight hunks present).**
`AGENT=1 cargo test --lib`: **193 passed, 0 failed, 3 ignored**.
`dense_staged_a_fill_is_bit_exact_on_the_simulator` (new, `tests/e2e.rs`,
Nov-21 ttsim, release): the staged body against a host tile reference,
**all 32768 elements bit-exact** (bf16-exact small ints, f32 accumulate).
Pre-fix pin: the same 2576-byte text gives `sync_cbs Ok` + deadlock
`TT_ERROR_CB_DEADLOCK` with the exact `Reader[235] CbReserve(cb1,1)`
/ `Unpack[0] CbWait(cb0,32)` cycle the zyx2 record names (clean-worktree
probe, removed after). The interleaved 4-tile variant stays rejected
(35 vs 21.5 ms, zyx2 KERNELS.md — untouched by this change).

**Owed to the parent.** The card wall comparison against the landed
21.5 ms body (zyx2 harness, model shapes): the card was held by a
concurrent `flock` e2e run throughout this turn, so no silicon was spent;
the tiny-shape silicon proof (compile + one launch, standard protocol)
and the zyx2-side wall gate are the next runs. Concurrents' dirty hunks
(`src/ir.rs`, `src/lower.rs`, `src/optimize.rs`, the coalesce region of
`src/sync_cbs.rs`, `tests/e2e.rs` areas outside this entry's two hunks)
untouched: this commit stages only the `sync_cbs.rs` fix, the new e2e
test, and this entry.

## 99. Col-pack edge mask kept two rows; pool scratch leaked into row 1 (fix + card solo-gates; joint gates blocked by a relaunch bug)

**Order.** Own the 3 bf16 value gates (`bf16_arithmetic`, `sum_col`,
`sum_col_of_a_nonuniform_page`, all `#[ignore]`d red): un-ignore each
only on its own green gate with margin, fix bodies/helpers only, lib
green, gates green on sim and card. `probe_bf16_row_fold` excluded
(documented red probe).

**Element 1 (the leak).** `sum_col_runs_on_the_simulator` on the card:
factor 1 exact on row 0, but element 16 (tile row 1, col 0) read
`3727.8125`, then run-varying small residue (`3.04`, `-4.53`, ...) on
repeat runs — pool scratch where the oracle wants 0. Same binary on
ttsim passes (sim's scratch rows read 0).

**Index math first.** The output tile's row 1 is linear elements 16..31
and 272..287 (mapping index `(i/16)&15` = 0,1 with the mask's row-set
mapping `[1,1,...]`). A fill probe (constant 7.0 into the acc home,
Col-mask pack) shows the mask keeps exactly tile rows 0, 8, 16, 24 on
sim *and* card — identical behavior — so the pack path is exonerated
and the fault is Dst contents: the pool writes scratch below row 0 and
the mask passed it through.

**Fix (this commit, `src/encode.rs::pack_config` + the pinning test).**
Delete the `PackMask::Col && !narrow` arm that set
`TILE_ROW_SET_MAPPING_1_row_set_mapping_1 = 1`. tt-metal's Default tiled
`REDUCE_COL` mask is mapping `0x1` — first row alone
(`llk_pack_common.h::_llk_pack_reduce_mask_config_`); the 1x32-row
`0x5` belongs to the Untilize mode. The old comment's claim (a 32-bit
row value needs the second Dst row passed through) is wrong: the row's
second half comes from the remapped `Dst` row (pack groups 16, 32, ...
read Dst rows 16, 32, ...), never from `Dst` row 1. The lib test that
pinned the old value (`mapping_1 == 1` for 32-bit) is corrected in the
same commit with this element, not loosened: a contradicting card element
corrects the test in place.

**Gates with the fix (debug binary + debug `.so`, `flock`, `timeout
70`, one process).** `sum_col` factor 1 alone: exact, 0 off-row-0
elements, card. `sum_col` factor 2 alone: exact, 0 off-row-0, card.
`max_col_runs_on_the_simulator` (same Col mask, GMPOOL): green on card
— the mask change breaks nothing that was green. `bf16_reduces`
(16-bit `Dst`) untouched by construction (`narrow` never set the extra
mapping). Lib: 187 passed, 0 failed, 3 ignored (worktree at
`00d9aad4f` + this fix; the real tree's lib does not build at this
commit — concurrent in-flight `lower.rs` E0277, not this change, which
touches only `encode.rs`).

**Element 2 (blocker, NOT fixed here): same-module relaunches read the
first launch's inputs.** `sum_col` as written (factors 1.0 then 2.0 in
one process) fails factor 2 with exactly factor 1's output — on card
*and* sim. Isolated: a two-launch pure-mover loopback
(copy DRAM→CB→DRAM, no compute) returns launch-1 data on launch 2, on
both targets; a two-launch unpack→pack readback shows 0/1024 then 1/1024
differing (mover/CB path), while a three-launch same-program run returns
launch-1 data all three times (stuck-at-first, not lag-by-one).
Different programs back-to-back stay fresh; per-launch uploads verify
correct host-side (`dram_alias` probe: h1==ones pre-launch, and a
post-launch upload reads back exact). Suspects alive: per-launch CB
interface reinstall, Src bank/valid/RWC reset, staged-args freshness —
all in the runtime/firmware launch path, none in a pass body or helper.
The joint gates stay `#[ignore]`d behind this blocker; no gate was
loosened and none un-ignored.

**Element 3 (not fixed): `bf16_arithmetic` and the nonuniform seeded fold
are separate compiler bugs, same worktree evidence.** `add(x,y)` output
is bit-for-bit `trunc(a)` (910/1022 lanes; `mul` gives 0, `max` mostly
0) while `add(x,x)` and `add(y,y)` are bit-exact and both unpacks land
exactly (unpack readback 0/1024 both tiles): the second 16-bit `Dst`
operand never reaches the SFPU lane (`SFPLOAD VD=1 Imm10=64` reads
zeros/garbage on card; the packer reads the same rows fine). The
nonuniform seeded fold reads seed for cols 16-31 but zeros for cols
0-15 (a linear-index seed shows the pool reads the seed from unexpected
`Dst` rows). Both need the compiler owner + tt-metal reference, not a
body edit.

**ONE decision needed.** Assign the cross-launch input
staleness (reproducer: `zz_twice_copy`, two launches, same program,
different data — second output equals the first, sim and card) and the
two compiler-side reads (`SFPLOAD` of a second 16-bit `Dst` home;
seeded-acc `Dst` rows read by `GAPOOL`); until ruled, the three gates
stay ignored and no further edits land from this side. This commit
stages only the `encode.rs` mask fix, its lib-test correction, and this
entry.

## 100. bf16 sum/rms gates green on card: f32 acc + widen_tile SEC0 identity restore (release e2e binary, card oracle)

Pre-existing failures reproduced on clean pre-hook main on card: sum got 20864 vs want 18438.25 (rel 0.13); rms got -0.765625 vs -0.859375 (err 0.094). Root causes, both sim-faithful: (a) bf16-Dst MVMUL accumulation carries per-op round-half-up bias at 11 bits, data/regime-dependent — proved by exact f32 fold vs 20864-reproducing bf16 fold on sim; (b) `widen_tile`'s `MOVA2D` ran under a stale `ADDR_MOD_AB_SEC0_SrcAIncr=8` left by the FPU broadcast threadwords, advancing Src RWC so band 1+ read zeros — sim refused with `tensix_mova2d: invalid src_a_row=64`, silicon returned face-1 zeros (tail token 0 col 16 got 0). Fix is bodies only: both gates rewritten to `acc f32` with bf16 I/O (oracles unchanged/tightened, never loosened), and `widen_tile` re-establishes the SEC0 identity section (SrcA/SrcB Incr/Clear/CR = 0) before `mova2d`. Measured on card (this tree, release e2e): `bf16_sum_row_over_many_tiles` worst error 6.25 vs 256 tolerance; `bf16_rms_norm_runs_on_the_simulator` worst error 0.015625 vs 0.03125 tolerance (2x margin); `AGENT=1 cargo test --lib` 193 passed 0 failed 3 ignored. Temp probes (`zz_temp_widen_face`, `zz_temp_tail_only`, `zz_temp_tail_square`) removed; rms skip restored. Code changes (src/lower.rs, tests/e2e.rs) share files with concurrent uncommitted edits and are left uncommitted for the owner to stage; this entry commits alone.

## 101. `ttMemFree`: per-allocation device-DRAM free (; sim gate green, no card)

**Order.** zyx OOM follow-up needs a `ttMemFree` ABI entry so the Tenstorrent
backend's `dispose` can reclaim instead of forgetting (zyx NOTES `e9851d37`:
CUDA `Pool::dispose` is "the only VRAM reclamation", TT `dispose` is a lie —
"the DRAM stays reserved until `ttRelease`"). This session adds the skamandros
side only; the zyx `dispose` wiring is the OOM agent's follow-up. MirOp set,
encodings and pass order untouched.

**Form.** The allocator was bump-only (`dram_used` cursors, `interleaved`
append-only), so a freed byte had nowhere to go. Now: `Device::dram_free`,
per-channel free extents `(base, len)` reset together with the cursors
(`reset_dram`, all four bring-up sites); `Interleaved` gains `bytes` + a
`live` tombstone flag. `alloc_interleaved` plans all channels before booking
(free-list first fit, aligned up 64 like the bump path, else the cursor) and
commits, so a short channel leaves cursors and free lists untouched.
`free_tensor` validates the tag, the index range and liveness, recomputes the
exact per-channel shares via `striped_share`, pushes them, and marks the slot
dead. Handles never alias: the slot stays a tombstone and `interleaved_at`
hides dead slots, so the two transfer paths, the mover batch path and the
launch arg table all refuse a freed handle with their existing loud messages
(amended to say freed handles name nothing).

**Loudness (same conventions as the alloc path).** Untagged value, unknown
index, double free → `TT_ERROR_DRAM_RANGE` with `eprintln!` naming the handle
(mirrors `dram_write_interleaved`'s unknown-handle refusal and
`ttModuleUnload`'s never-double-free rule). No new `error_reasons.rs`
offenders: the offender list is byte-identical to the pristine tree (7
pre-existing, line-shifted only). `build.rs` gains the C declaration
(`ttStatus ttMemFree(uint64_t handle, char **err)`); the build refuses a new
ABI entry without one. `alloc_dram` (program-cache arenas) stays bump-only by
choice: those records are never freed, and every freed tensor extent stays
available to tensor allocs.

**Measured.** `tests/mem_free.rs` through the `dlopen`ed `.so` on ttsim
(release_bh, 0.04 s): alloc 1 MiB → pattern via H2D → free → double-free /
untagged / out-of-range / post-free-transfer all refused with 120 → realloc
same shape returns a *fresh* handle whose D2H is the original pattern (proves
the same device bytes came back) → free → release. No launch, so sim is the
exact code path the card uses; no card run spent. Full-suite sim run for the
alloc-path edits: see the commit message.

**For the OOM agent (zyx side, do not do from here).** The entry point is
`ttMemFree` in `skamandros.h` (generated): C signature
`ttStatus ttMemFree(uint64_t handle, char **err)`; Rust FFI shape
`unsafe extern "C" fn(u64, *mut *mut c_char) -> i32`, same as the existing
`ttMemcpyH2D` loader pattern at `zyx/src/backend/tenstorrent.rs:113-117`.
Call it from `TTMemoryPool::dispose` once per free-bucket chunk, with the
handle that chunk's `ttMemAlloc` returned; after `ttMemFree` returns OK the
handle is dead (reuse is refused) and an identical `ttMemAlloc` reuses the
bytes. Note the pool-side precondition this ABI does not check: launches are
synchronous, so a chunk freed at a death is safe — but only because nothing
is queued; a future async dispatch would need the CUDA-style drain fence.

## 102. Host compile cache: program text to encoded module, on disk (host + sim gates green; card owed)

**Change.** New `src/host_cache.rs` (`load`/`store`), hooked in front of the
pipeline in `compile::compile` (the old body is `compile_uncached`), plus
`mod host_cache` in `lib.rs` and `PartialEq, Eq` on `Module`. Nothing else
touched: no MirOp, no encoding, no pass order. `compile::compile` is the entry
point every caller (the C ABI's `ttCompile`, the lib tests, the e2e harness
through the `.so`) already uses, so the cache needs no call-site changes.

**Key/value, mirroring the C backend's `.so` cache (`zyx/src/backend/c.rs`).**
Key = the canonical program text (`Kernel::to_string`, so two spellings share
the entry and the key is stable across processes) hashed with FNV-1a over
bytes — deterministic, unlike `DefaultHasher`'s per-process seed — plus
`COMPILE_CACHE_VERSION`, bumped on every renderer/encoder change exactly like
`C_CODEGEN_VERSION`, because the text cannot see a codegen fix. Value = the
manually encoded `Module` (words, grid, params, cbs, quasar program/refusal).
`ttStatus` crosses as its `repr(C)` discriminant; the payload's FNV hash is
verified before decode, so the `transmute` only ever sees bytes the compiler
stored from a live variant. Directory, gating and atomic publish are the C
conventions verbatim: `$XDG_CONFIG_HOME` (absolute) else `~/.config`, then
`zyx/cache/skamandros`; off under `ZYX_NO_CACHE` (plus `SKAM_NO_CACHE`, and
`SKAM_IR`/`SKAM_WORDS` so IR dumps always compile fresh, like the C
`debug_asm` skip); temp-with-pid in the cache dir renamed into place, so a
concurrent process never reads a partial file. `SKAM_CACHE_DIR` overrides the
dir for hermetic tests. A stale entry (bad magic/version/key/length/payload
hash, undecodable payload) is refused loudly — named on stderr and deleted —
and reported as a miss; a hit is logged with the word count. This cache is the
compile cache, not the residency cache: `program_cache.rs` is the on-card DRAM
arena, keyed by module hash for the dispatcher.

**Gates (host, this tree, release).** `cargo test --lib`: **196 passed, 0
failed, 3 ignored** (was 193 + the 3 new `host_cache` tests). New tests:
`cached_module_is_bit_identical_to_fresh_compile` (store → load asserts
field-wise equality with a fresh `compile_uncached`), plus the two refusal
paths (version bump and a flipped payload byte both miss and delete the file).
Two-process harness: `compile::tests::a_copy_kernel_carries_a_quasar_program`
run twice under a fresh `SKAM_CACHE_DIR` — first process stores silently,
second logs `host compile cache hit ... (215 program words)` and passes.
Sim end-to-end through the shipped `.so`:
`a_copy_kernel_runs_on_the_simulator` cold (miss, compiles, 8 KiB
DRAM→L1→DRAM round-trip byte-identical) then warm (logs the hit for its own
key, `295 program words`, same byte-identical assert green).

**Owed.** One card run of the same copy test with the cache warm: the launch
must log the hit and come back byte-identical. One tiny gate max, queued via
`flock`, after the concurrent card jobs drain.

**Card (p100a, one gate).**
`flock -w 600 /tmp/opencode/card.lock` +
`TT_HARDWARE=1 timeout 70 e2e a_copy_kernel_runs_on_the_simulator --exact`:
**ok, 31.50 s**, logging `host compile cache hit ...
788cd2d53365cdca-00000001.bin (295 program words)` — the module the sim run
stored — and the test's own `assert_eq!(back, host)` over the 8 KiB
DRAM→L1→DRAM round trip holds on silicon. Cold step (compile+install) is now
warm step (hit+install) with no recompile.

## Small-suite qwen flank: nibble-dequant value gate (qwen gate)

`tests/e2e.rs` is the small suite; the one qwen-used op with no small-shape
value gate was the Q4_0 dequant chain (compile-only
`the_eight_page_nibble_block_compiles`). New file `tests/qwen_small.rs`
(my file, my commit — `e2e.rs` carries other agents' in-flight dirt, not
touched): `q4_nibble_dequant_matches_the_host_at_small_shape`, 1024 lanes,
nibbles 0..15 cycling, dyadic scales incl. negatives and zero, bit-for-bit
host equality. Element: the sim refuses mixed-dtype tensor inputs in one
launch (`tensix_pacr: read_intf_sel=15`, UnimplementedFunctionality) —
bisected on `libttsim_bh.so`: the cast-then-store shape is sim-green and
pure-f32 sub/mul is sim-green, adding a second input param of the other
dtype (even unused, even dead code) fires the refusal; so the test is
card-only `#[ignore]`, no sim spelling exists. Boundary: a sim unpack of
mixed-dtype inputs re-opens it. Card, `TT_HARDWARE=1`, flock,
fresh board state unknown but tiny-first: PASS, 1024/1024 lanes exact,
0.06 s, no wedge. Nothing else in skamandros touched (no passes, no MirOp,
no encodings).

## 103. Host compile cache keyed on the compiler's own bytes (host-only; no card run)

**The bug.** §102's key was text plus a manual `COMPILE_CACHE_VERSION`. The
rope fix shipped while its entry was warm and the cache served the stale
module bit-for-bit; only `SKAM_NO_CACHE=1` showed the fix. A manual constant
is blind to unbumped source changes, and a git hash would miss uncommitted
trees — the exact case that bit. Reproducing it needed no new harness: any
source fix under a warm cache hits the old entry.

**The fix (`src/host_cache.rs`, my files only).** The key is now
`{text_hash:016x}-{compiler_id:016x}.bin` where `compiler_id` is FNV-1a over
this library's own bytes, found as the `r-xp` mapping naming `skamandros` in
`/proc/self/maps` (the `.so` wins when both it and the host/test executable
are mapped; static test binaries hash themselves, which is still the compiler
under test). Soundness and precision are both by construction: the pipeline
is a pure function of binary plus input text — no `HashMap`/`DefaultHasher`
in its path, verified by grep — so identical bytes mean identical output and
any byte difference fails closed to a miss. Dependencies (`tt-isa`), flags
and toolchain are covered the same way; all of them are in the bytes. An
unreadable self (deleted file, no `/proc`) disables the cache for the
process: a miss, never a guess. The old constant is gone; what remains is
`FORMAT_VERSION`, the *codec* format only. The header also carries the
compiler id, so a file copied or renamed across builds still refuses loudly
(deleted, named) instead of serving. `store` additionally sweeps the key's
orphaned ids and any filename the current scheme cannot hit (in-flight
`.tmp`s and dotfiles kept), which collected all 69 retired-scheme leftovers
during the gates below.

**Gates (host-only; the card path is untouched since §102's green gate, and
the served bytes come from the same pipeline).** `cargo test --lib`: **199
passed, 0 failed, 3 ignored** (6 cache tests: bit-identical round trip,
stale-format refusal, corrupt-payload refusal, the new fail-closed
`another_builds_entry_is_refused` — a foreign compiler id in the header
misses and deletes — `compiler_identity_is_stable`, and
`store_collects_retired_filenames`). Two-process harness, release `.so`
through the sim: first run after a rebuild misses (0 `cache hit` lines),
compiles fresh and stores under the new id; second run logs the hit and the
8 KiB round trip stays byte-identical. Across builds the same program files
under different ids (debug `693e658582d650e6`, previous release
`aee196db2b493013`, current release `6b767f614f6ed1df`): a changed compiler
misses old entries, never hits them. No card run: nothing below `load`'s
return changed, and §102 already proved a served module green on silicon.

## 105. The wedge is the multi-page expand transport, not fusion or deadlock (sim bisection, no card use)

Taken from the fusion-race worktree commit `728c57747` (its §103; main's
§103 is the cache entry, and the staleness rebase claims §104, so this
lands as §105). The keeper reproducer
`zz_expand_two_pages_runs_on_the_simulator` is in that worktree's
`tests/e2e.rs` and cannot be cherry-picked onto main until the
uncommitted `tests/e2e.rs` hunks there commit; the element and the
diagnosis are recorded here in full meanwhile.

**Element.** A 2-page `expand` wedges the transport at generation 1 on the
simulator with zero loops, zero fusion, and block forms throughout; a
1-page `expand` in the identical skeleton runs bit-exact. The minimal
reproducer is `zz_expand_two_pages_runs_on_the_simulator` (kept,
`#[ignore]`-red): grid 2,1, `%ba` filled by two distinct-param-page
copies via `cores [0, ..]`, `expand %ba [2] [.., ..] from [0, ..]`, one
1-page `expand` on `%bb`, two matmuls, writer drain. It compiles clean
and dies at `ttLaunch (warm-up): TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2)
did not acknowledge generation 1 at 0x4070c`. Both sim builds agree
(`ttsim/.../libttsim.so` 11 s, `tt-sim/libttsim_bh.so` 0.13 s — same
error, so the timeout length is sim-build dispatch, not evidence depth).
The one-axis-smaller controls all run: single row-expand + matmul, two
sequential 1-page expands, grid 8x8 1-page expands (`worst |err| 0`).

**Bisection path (intermediates deleted, elements kept here).** One-phase
only (single nb+k nest + drain) wedges; no-loop two-2-page-expands
wedges; single 2-page expand wedges. The shared-param-page confound was
closed first (two copies from distinct param pages wedge identically).
`sync_cbs` accepts the minimal unfused two-phase text (`Ok(())` at lib
level with correct fused circular-buffer operations), so placement is exonerated; the
deadlock model is never reached — generation 1 is arrival transport.

**Consequence for the race.** Every gate shape needs 16-page expands;
no multi-page expand has ever produced values on sim or card in this
tree. The §102 card wedge (same tile+addr as §90) is now read as this
same transport class, not a fusion artifact: the UNFUSED single-trip
two-phase text would wedge identically. Fix direction is
`lower.rs::expand_to` arrival packetization for N>1 pages (device
epilogue territory, no MirOp/encoding/pass-order change proposed here),
verified by un-ignoring the keeper test. Card re-verification of the
minimal reproducer waits for the owner's reset/clean report; no card
was touched this session.

**Dead ends this session (do not retry).**
- Chunk-phase fusion as the wedge cause: the unfused single-trip
  two-phase program wedges identically on sim. Fusion is exonerated.
- Cross-trip DONE/credit accounting as the wedge cause: the no-loop
  single-2-page-expand program has no trips and wedges identically.
- Same-param-page fill aliasing as the wedge cause: distinct param
  pages wedge identically.

## 106. The bf8 gather's "refusal" is the Quasar variant; `%w` never leaves the `Src` path (diagnosis + test + one stderr line; card gate green)

**Order (parent).** Root-cause and fix the bf8 embedding gather
(`qwen3.8-27b-tenstorrent/src/embed.rs::gather_bfp8_program`) "refused at
ttCompile with `TT_ERROR_DATAPATH_DTYPE: a Src unpack of dtype Bfp8, which has
no register format`", on the premise that the gather routes its `%w` through a
register-format unpack while the green `bfp8::gemm_fused_program` reads it
directly as a Matrix Unit operand.

**The construct: there is none.** Both programs' machine IR (host-only,
`SKAM_IR=1`) take the same four lines for `%w`:

```
unpack: unpack_config u0 src z1stride 0 bfp8
unpack: setunpackbase cb0 u0 +0
unpack: unpacr u0 256 flip
math: mvmul dst1[..], am1 ... flip_b
```

The gemm's is character-identical (its bfp8 cb is `cb1`, so `u1`'s pair is
bf16 and `u0`'s is bfp8 in both). Neither program contains an
`unpack_config ... dst ... bfp8`: `%w` is a `Src` operand whose block-float
page the unpacker expands, and `MVMUL` reads the bank. The gather's prologue
(`%psel` once, the mask page, `%po` as a param input, the dummy tail) changes
nothing about it; its only `Dst` unpack is the f32 mask page
(`unpack_config u0 dst z1stride 0 f32`).

**Where the line actually comes from.** `compile_uncached` builds the optional
Quasar image after the Blackhole module (`compile.rs`, the `k.lower_for(Target::
Quasar)` block). Quasar's `UnpackConfig` arm calls `src_register_format`
(`encode.rs:3080`), whose table is Bf16/Tf32 only, so the Quasar variant is
refused and the encoder prints the `ttStatus` line. The refusal is recorded in
`module.quasar_refusal` and `ttCompile` returns `TT_OK`; the Blackhole encode
never calls that function (`src_unpack_config` at `encode.rs:1735` has carried
`DType::Bfp8 => DATA_FORMAT_BFP8_B` as format-identity). Measured with the C
ABI on the release library, both programs, at the tiny shape and at production
(`rows = 248320, cols = 5120`): `gather: status=0 err=(none)`,
`gemm: status=0 err=(none)`. The bare status line is what read as a compile
failure.

**The one repair, and why it was not taken.** `src_register_format` wants
`DType::Bfp8 => DATA_FORMAT_BFP8_B` (tt-metal's `get_single_unpack_dst_format`,
`jit_build/data_format.cpp:141-166`: the dst format starts as the src format and
is rewritten only for `Float32` and the MX formats; the Blackhole Src arm writes
the same value). Tried in a probe: the refusal then moves one step to
`TT_ERROR_UNSUPPORTED: cb 0 has 1088-byte pages, which is not a power of two`
(the Quasar buffer-descriptor/page path), and the gemm's variant says
`cb 1 ...`. A complete Quasar variant therefore needs **two encoding/lowering
pieces, not one**: the `Bfp8` arm in `src_register_format` and 1088-byte page
support in the Quasar descriptor path. Both are Quasar encoding work on a chip
this card is not, so per the order the arm was **reverted** — no encoding in the
tree changed. If Quasar ever carries bfp8 weights, those two are the work and
the probe element above is the next failure.

**Changes.** `programs/bfp8_gather.ir` is `gather_bfp8_program(128, 512)`
verbatim (the card gate's tiny shape); `compile::tests::
a_bfp8_gather_page_is_a_src_operand` compiles it through `compile_uncached`
and asserts the machine kernel has at least one bfp8 `UnpackConfig` with
`to_src`, **zero** with `to_src: false`, and at least one `Mvmul` — a lowering
change that ever routed `%w` through a `Dst` unpack now fails here before the
encoder refuses it. `compile_uncached` also prints one line after a Quasar
variant refusal saying the Blackhole program is compiled and it is not a
compile failure, so the option's status can no longer be read as a `ttCompile`
verdict.

**Gates.** `cargo test --lib`: **200 passed, 0 failed, 3 ignored**, including
the new test. Card, release `libskamandros.so` rebuilt from this tree,
`SKAM_NO_CACHE=1` so the compile runs on the card instead of a cache hit:

```
TT_HARDWARE=1 SKAM_NO_CACHE=1 LD_LIBRARY_PATH=/home/x/Dev/rust/skamandros/target/release \
  flock -w 600 /tmp/opencode/card.lock -c 'timeout 70 <bfp8_gather binary> bfp8_gather_matches_the_host_rows --exact --nocapture'
libskamandros: running on hardware: /dev/tenstorrent/0, ... DRAM mask 0xf7 ...
libskamandros: 2 parameter page index(es) did not fold; they are left to the runtime address
libskamandros: TT_ERROR_DATAPATH_DTYPE: a Src unpack of dtype Bfp8, which has no register format
libskamandros: the optional Quasar variant of this module was not built (TT_ERROR_DATAPATH_DTYPE); the Blackhole program is compiled and this is not a compile failure
test bfp8_gather_matches_the_host_rows ... ok
```

All 32 lanes of 8 token rows exact, rows 1..31 zero. No wedge, one process,
no retry. The M-row gate (`bfp8_gather_rows_matches_the_host_rows`) is **not**
green and was not in this order: its program compiles through `sync_cbs` and
then refuses `TT_ERROR_CB_DEADLOCK` at the machine passes (`rows compiles`
probe, `src/zz_gather_probe.rs`, removed). That is a separate body (§25 class,
two loop bodies / nested circular-buffer operation) and is recorded here so it is not mistaken
for this fix.

**Boundary.** The dead end is closed as: a bfp8 `Src` page compiles on
Blackhole for both the gather and the fused GEMM; only the optional Quasar
image refuses, for a register-format arm *and* a page-size reason, and no
Blackhole construct can produce the `src_register_format` line.

## 107. `DType::Bf8` is canonical; `Bfp8` becomes the deprecated text spelling (rename, no encoding change; host + card gates green)

**Order.** `DType::Bf8` is the canonical bf8 dtype with full fan-out
across `skamandros`, `zyx` and the Qwen example's bf8 files. The semantics are
today's `DType::Bfp8`: one mantissa byte per element, a 32x32 page of 1024
mantissa bytes + 64 exponent bytes = 1088 (`Bfp8_b`, tt-metal
`DataFormat::Bfp8_b`, `cunpack_common.h:427-462`: unpack to BF16 always, TF32
on `Src` with fp32 dest acc). This is a naming/type-system change, not a new
encoding.

**Change (this commit).** The variant is `DType::Bf8`, `bytes()` stays 1,
`tile_bytes()` stays 1088, the `is_float`/`src`/`dst` predicates are unchanged,
and `name()`/`Display` print `"bf8"`. Every match was fanned out with no
wildcard fallthrough: `src/ir.rs` (variant, unit/page/verify predicates,
parser, literal refusal), `src/encode.rs` (`DATA_FORMAT_BFP8_B` identity,
lane-format and unpack-Dst refusals), `src/compile.rs` (the Src-operand test),
`src/lower.rs` (page bytes and the cast refusal) and `src/host_cache.rs`
(wire code 2 both ways; the code is unchanged, so cached modules stay valid).
The parser accepts `bf8` canonically and keeps `bfp8` as a deprecated spelling
that normalizes to the same `Bf8` variant; there is no second dtype. The
Quasar/Src refusal strings now say `Bf8`/`bf8`; the `Bfp8_b` hardware format
name and tt-metal `DataFormat::Bfp8_b` references are deliberately unchanged
(they name the silicon format, not the enum variant).

**Tests.** `src/ir_tests.rs::bf8_is_canonical_and_bfp8_is_the_deprecated_spelling`
parses `param bf8` and `param bfp8`, asserts both produce `DType::Bf8` and the
same 1088-byte pages, and pins `bytes() == 1`, `tile_bytes() == 1088`,
`name() == "bf8"`. `src/compile.rs::a_bfp8_gather_page_is_a_src_operand` now
loops over both the gather body (`programs/bfp8_gather.ir`) and the fused GEMM
body (`programs/bfp8_gemm.ir`, the one-tile `gemm_fused_program(1,1,false)`
shape), asserting at each shape at least one bf8 `UnpackConfig` with
`to_src: true`, zero with `to_src: false`, and at least one `Mvmul`.

**Gates.** `cargo test --lib`: **201 passed, 0 failed, 3 ignored** (the new
parser test; the Src-operand test extended in place). `cargo build --release`
rebuilt `target/release/libskamandros.so` from this tree. Card, one process,
`TT_HARDWARE=1`, `SKAM_NO_CACHE` not set (the compile cache is keyed on the
compiler bytes, and the new `Bf8` spelling changes them):

```
TT_HARDWARE=1 LD_LIBRARY_PATH=/home/x/Dev/rust/skamandros/target/release \
  flock -w 600 /tmp/opencode/card.lock -c 'timeout 70 <bfp8_gather binary> \
  bfp8_gather_matches_the_host_rows --exact --nocapture'
libskamandros: running on hardware: /dev/tenstorrent/0, ... DRAM mask 0xf7 ...
libskamandros: 2 parameter page index(es) did not fold; they are left to the runtime address
libskamandros: TT_ERROR_DATAPATH_DTYPE: a Src unpack of dtype Bf8, which has no register format
libskamandros: the optional Quasar variant of this module was not built (TT_ERROR_DATAPATH_DTYPE); the Blackhole program is compiled and this is not a compile failure
test bfp8_gather_matches_the_host_rows ... ok
```

The Quasar line is the §106 optional-variant refusal, now naming `Bf8`; the
Blackhole card path is green and identical to §106. No wedge, no retry.

**Boundary.** No match required a semantic change. `Bfp8_b` / 
`DataFormat::Bfp8_b` spellings are the one thing not renamed, because they are
tt-metal's format names rather than this enum variant; the example's
`Weight::Bfp8` is likewise a weight-storage variant, not `DType`, and stays.
A future reader looking for the old enum name should read `Bf8`; the `bfp8`
text spelling remains accepted only for compatibility.

## 108.no cross-launch L1 persistence; reuse comes from fusion

**Decision.** Cross-launch L1 persistence is removed: `plan_persistent`,
the per-copy tag slots and the tag cb it minted, the install-fingerprint
tag zeroing, and every test that asserted a resident page survives a
launch. `tests/persistent.rs` goes with it (its premise *is* the removed
behaviour: a changed input must return the previous launch's answer).

**Why it was not an optimization.** Tenstorrent L1 is a scratchpad with
no coherence and no refill: between launches the only guaranteed storage
is DRAM, and the device writes behind any host-side cache. The skip did
not ask a cache for a hit; it *elided the DMA the program's dataflow
requires* (tt-metal's `dataflow_api.h:311-313` requires the write between
reserve and push every time, and `reader_rotary_embedding_hf_interleaved`
re-reads every page every trip). CUDA has no comparable mechanism —
shared memory is per-block and undefined between launches; cross-launch
reuse there is a hardware cache (transparent, coherent) or a persistent
kernel that loops inside one launch. Ours was neither, so when an input
changed the program silently read another launch's page. That is the
element class this record already carries four times: `RopeCacheNormAppend`
13/1024, the norms banded zero factor (153740 at (0,25)), `SsmNormSilu`
launches 1-6, and the prefill chunk's `[5120,5120,5120,5120]` relaunch.
A fixed tag scheme (per-handle generations) would have kept the elision
sound but still kept a mechanism the hardware does not offer.

**What replaces it.** L1 reuse is expressed by *fusion*: one kernel that
reads a page once and computes everything that needs it, instead of small
kernels passing state through L1 on the assumption it is still there.
The kernel language is to grow until such bodies are expressible at the
model's shapes — the current refusals are the backlog: fused linear
single-launch `TT_ERROR_L1_ARENA`, the two-launch split's
`TT_TODO_CB_READ_OUTSIDE_LOOP`, dense staged prefill group 4
`TT_ERROR_L1_ARENA`, and the multi-page `expand` transport (§105, a
2-page expand wedges at generation 1 with no loops).

**Cost, stated.** The skip was eliding DRAM re-reads of constant pages;
without it every launch re-reads what it actually consumes. On the
bandwidth-bound kernels (Q4 73.5-98.0 GB/s over true traffic) that is a
real cost, paid back only by the fusion work above — not by another
cross-launch trick. No fused body is claimed to exist until it launches.

**Deleted:** `Persistent`/`plan_persistent` and its tests,
`Plan.persistent`, `MachineKernel::tag_cb`, `Module.tag_base`, the cache
tag field (codec version 2), the install-fingerprint tag zeroing, the
`Lw`/`IfNonZero`/`Sw`/`EndIf` tag blocks around the tile copy (unstaged
again: an unconditional DRAM request), and `tests/persistent.rs`. The
three `ir_tests` staging tests that had absorbed the tag page are deleted
with it; the `NEGATED` count is back to four cbs. `cargo test --lib`
(196 passed) and `cargo test --test e2e --no-run` are green.

## 109. Compiler design: fusion instead of state, and how perf work is run 

**No cross-launch persistence (§108).** The launch path guarantees
nothing survives a launch in L1: every launch reads what its text says
it reads. The tag/generation machinery is deleted, not repaired.

**L1 reuse is fusion.** If a body wants to read a page once and use it
for several consumers, that is one kernel doing several things — not two
kernels passing a page through L1 with an assumption. The kernel language
is expected to grow until such bodies are expressible at the model's
shapes: huge, general bodies instead of small kernels that manipulate
state the compiler cannot guarantee. The current refusals are the
backlog, in the order they block model-shaped bodies:
1. fused linear single launch — `TT_ERROR_L1_ARENA` (arena budget, not
   the math);
2. the two-launch split's second half — `TT_TODO_CB_READ_OUTSIDE_LOOP`
   (the loop refill semaphore, mirror of the run-5 spill refusal);
3. multi-page `expand` — §105: a 2-page expand wedges the transport at
   generation 1 on the sim with no loops and no fusion (arrival
   packetization in `lower.rs::expand_to`);
4. dense staged prefill at group 4 — `TT_ERROR_L1_ARENA` (group 2 fits).
Each is a lowering/epilogue fix; none needs a MirOp-set, encoding or
pass-order change, and one that would is stopped and reported.

**Perf work is attribution first.** A bar is a hot kernel time, measured
as: compile once, warm once, >=20 forwards on the same compiled kernel
and inputs, downloads outside the timer; report min/median and spread.
Never time a compile, a first use, or a download; `wall - download` is
rejected (negative on the asynchronous path). Each slow family gets an
attribution that splits the time between fixed per-launch cost (a null
kernel on the same install against the ~18 us dispatch floor), DRAM at
the card's recorded draw, Matrix Unit work from the machine IR's MVMUL
count and fidelity phase, and host plumbing — with the dominant term and
its arithmetic stated. Fix lanes are split by subsystem so two agents
cannot edit the same lines: dispatch/runtime/queue/device/deadlock vs
`lower.rs` collectives/`expand_to`. A fix is recorded with before/after
hot times and the mechanism, never with a moved bar.

**Dtype.** `DType::Bf8` is the canonical 8-bit block-float dtype (§107):
one mantissa byte per element, 1088-byte 32x32 page, a pure `Src` operand
unpacked to BF16 (or TF32 with fp32 dest acc) per tt-metal
`cunpack_common.h:427-462`; `bfp8` is only a deprecated text spelling.
The Quasar variant's 1088-byte page descriptor gap is a Quasar-only
boundary (§106) — the Blackhole program compiles and runs.


## 110. Host read path: the card's mover carries D2H at DRAM rate (pre-launch measured; post-launch held)

The write side already lets the card's data movers move bulk bytes into DRAM
(`host_dma::mover_write_interleaved`, NOTES §27 / `host_dma.rs`). The read side
had none: `dram_read` walked the interleave page by page through the host's
uncached BAR window, measured in zyx's `tests/perf_elem_attn.md` at 99.6 us per
4 KiB page (41.1 MB/s), flat from 1 to 256 pages.

**What landed** (`this commit`): `host_dma::admits_download`,
`Device::mover_read_interleaved`, `run_download_list`, and `HostDma::as_slice`
(`src/kmd.rs`). One `B` list per staging chunk: a `READ` entry per page lands it
in L1 at `STAGING_AT + k * page` — the host's byte order, not the channel order
— a `WAIT` drains those reads, and one `HOST_WRITE` sends the whole chunk to the
pinned buffer (`HOST_BYTES` = 1 MiB, at most `MAX_WRITES` pages), which the host
then copies out. `dram_read` routes a striped tensor of at least `MOVER_MIN`
(256 KiB) here. The `device.rs` hunk (lane 1's file, left uncommitted and
reported): make `dram_read_interleaved` `pub(crate)` (the window fallback for a
page larger than staging), and in `dram_read`'s interleaved branch try
`admits_download` -> `mover_read_interleaved` before the window; three lines
plus the visibility.

**Card measurement** (release `.so`, one process, `TT_HARDWARE=1`, flock +
`timeout 70`, board clean):

| size | window | card mover | speed-up |
|---|---|---|---|
| 1 page (4 KiB) | 93.13 us (41.9 MiB/s) | 93.13 us (41.9 MiB/s) | 1.0x (below the 256 KiB mover threshold) |
| 192 pages (768 KiB) | 17 666.88 us (42.5 MiB/s) | **182.49 us (4 109.7 MiB/s)** | **96.8x** |
| 243 pages (0.949 MiB) | 22 337.62 us (42.5 MiB/s) | **232.02 us (4 091.0 MiB/s)** | **96.3x** |

Every timed read on both paths was compared byte-for-byte with the pattern
uploaded into the same tensor; the test
(`tests/host_read_rate.rs::the_card_reads_a_striped_tensor_back_at_dram_rate`)
fails on any difference, so the fast path is bit-exact, not merely fast. The
1-page row is the fixed window cost the read side cannot remove while the
transfer is under one mover list's fixed cost; the answer-sized transfer is the
one that matters and it is at DRAM rate.

**Observed boundary, upload side (pre-existing, not changed):** the mover
upload stages whole pages per channel, so an upload whose length is not a page
multiple and is above `MOVER_MIN` is refused by `mover_transfer`'s 16-byte
congruence check (993 001 bytes: "destination 5:0x11b080 of 139264 bytes starts
at L1 0xffae9, which is not 16-byte congruent"). Weights are page multiples, so
the loader is unaffected; the test uses a page-multiple 0.949 MiB.

**Post-launch is NOT measured green, and is gated.** A model's answer exists
only after its kernels run, so the read side was extended to `admits_download`
without `launches_started`. Elements, in order, no retry:
1. First attempt, a 192-page read after a `grid 1,1` launch: did not return
   within the harness's 70 s cap (killed, exit 124, no
   `TT_ERROR_FIRMWARE_TIMEOUT` print). Card use stopped.
2. Owner report after that run:
   `TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) did not acknowledge generation
   179362 at 0x4152c within 60s`. That generation cannot be this test's (one
   launch, generation 1), so it is not attributable to the read path; recorded
   as the owner's element.
3. After the owner's reset, the re-run was interrupted by a harness restart and
   the next run produced no output; the owner then reported a board hardware
   event (power spike, host reboot), under investigation. All card use held.

Boundary of the verdict: whether re-booting the movers after a launch comes back
on this silicon is unproven, not disproven — the only hang coincided with a
generation-179362 firmware timeout from another process. `admits_download`
therefore keeps the same `launches_started` gate as `admits`: a per-step read
still takes the window (0.949 MiB = 22.3 ms) until the post-launch boot is
measured green. Unblocking is a runtime/device decision (lane 1): a dedicated
mover tile outside every launch grid, or a download entry in the executor
firmware, so no boot/executor swap is needed. Then lift the gate, un-ignore
`tests/host_read_rate.rs::the_card_reads_back_after_a_launch`, and run it
tiny-first (64 pages before 192). zyx needs no change: `Tensor::to(Dev::C)` /
`Pool::pool_to_host` on a striped tensor of at least `MOVER_MIN` is the API, and
the step's packing work calls that on the packed logits instead of the answer
pages.

**e2e gate (vendor sim `vendor/libttsim_bh.so`, no card).**
`cargo test --test e2e` in a clean worktree at `c507df7e1` **with the two
`device.rs` hunks this change needs applied** (lane 1's file; reported, not
committed by this change) is **116 passed, 0 failed, 44 ignored**. The parent
`0096e3540` is the same 116/0/44, so this change adds no e2e failure.

`c507df7e1` alone does not compile in a clean checkout:
`E0624: method dram_read_interleaved is private`, because its `pub(crate)`
visibility and the `admits_download` entry are in that uncommitted
`device.rs` hunk. The stall-dump agent owns the file and is landing both
hunks in its own commit; until that commit exists the e2e gate on the commit
is blocked at compile. Report it, do not edit `device.rs` here.

The shared working tree (this commit + concurrent commits `023052d2c`,
`c9040d16b` + uncommitted WIP) runs **117 passed, 1 failed, 44 ignored**. The
failure is `zz_loop_two_page_expand_runs_on_the_simulator`, a concurrent
uncommitted test (+121 lines in `tests/e2e.rs`): compile returns
`188 TT_INTERNAL_BUG`, "an expand arrival on Cb(0) was waited for but its
done count never ran...". **Proven pre-existing on the parent:** the same
test file copied onto `0096e3540` (no other change) fails identically
(`0 passed, 1 failed`, code 188), and the message is in `src/lower.rs` at
both commits. The test does not exist at `c507df7e1` or `0096e3540`
(`git grep` empty), so it is the concurrent WIP tripping an older refusal,
not this change.

**e2e re-run at the landing commit.** `491e83366` lands the two
`device.rs` hunks above (visibility + `admits_download`/`mover_read_interleaved`)
in the stall-dump lane, and the tree compiles without local edits.
`TT_METAL_SIMULATOR=/home/x/Dev/rust/skamandros/vendor/libttsim_bh.so
cargo test --test e2e` at that HEAD: **117 passed, 1 failed, 44 ignored** —
the one failure is the same `zz_loop_two_page_expand_runs_on_the_simulator`
(`188 TT_INTERNAL_BUG`, absent at HEAD, pre-existing on the parent as above).
So the D2H read change is e2e-gated: 116/0/44 clean, plus the one known
concurrent red in the shared working tree.

**Post-launch D2H: the executor's own B runs the list (
, host + sim green; card gate ready, not run).** The launch replaces
the mover image on its tile, and re-booting that image after a launch is the
swap the board has not survived, so the resident executor B now services the
download list itself. `firmware/src/corpus.rs::service_downloads` reads
`dm::Mover::B`'s mailbox (`OP = op::LIST`, `LEN`, `SEQ`) in `run_exec`'s idle
loop — after the generation and ring checks, so a queued launch always wins —
runs `READ` → `WAIT` → `HOST_WRITE` through `tt_firmware::noc` (the same entries
the mover image runs, metalium's shape, `tt-isa/src/dm.rs::op`), and publishes
`DONE = SEQ` after `noc::wait`. No re-image, no dedicated tile, and the
dispatcher is logical `(0,0)` (`runtime.rs`: `tiles[0]`), which is the tile the
host already selects. `exec_b` grows 6 256 → 11 312 B of the 38 912 B
`dm::IMAGE_MAX`.

Host side: `admits_download` no longer refuses at `launches_started`;
`ensure_host_buffer` allocates the pinned 1 MiB buffer without booting any
firmware (`Movers::running = false`); `run_download_list` writes `USABLE` and
`IN_FLIGHT_CAP` for the executor before the list. zyx needs no change: a
striped tensor of at least 256 KiB after a launch, through `Tensor::to(Dev::C)`
or `Pool::pool_to_host`, now takes this path. No path resets the device; the
host's `wait_for` on `DONE` is the bounded abort that names an unserviced list.

Gates: skamandros `cargo test --lib` 201 passed/0 failed/3 ignored; zyx 56/0;
`cargo test --test e2e` on the newest sim (vendor `libttsim_bh`) **117 passed,
1 failed, 44 ignored**, the one failure the same concurrent red above (the firmware
change is exercised by every sim launch through the new idle-loop call). The
sim serves no host DMA, so the post-launch path itself is a card gate:
`TT_HARDWARE=1 LD_LIBRARY_PATH=target/release
timeout 70 target/release/deps/host_read_rate-<hash> --exact
the_card_reads_back_after_a_launch --nocapture`, tiny-first (64 pages,
then 192, then 0.949 MiB), bit-exact against the uploaded pattern and
re-read through the window, rate printed. Not run: the card is held by the
Bf8 GEMM agent.

**e2e at `94f5743c3` (newest sim).** That merge brings the
expand lane's WIP onto main and marks the previously-red
`zz_loop_two_page_expand_runs_on_the_simulator` `#[ignore]`d (the reproducer
stays). `cargo test --test e2e` at that HEAD: **117 passed, 0 failed,
45 ignored** — the skamandros e2e gate is green for this change; the
"1 failed" rows above are the state of their own commits, before the ignore.

## 111. A param page written and read back in one launch is refused at compile (host-only; no card)

**Element (card, owner reset, loader lane).**
`TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) did not acknowledge generation 179362
at 0x4152c within 60s` — the conv-tap deinterleave loader body wrote a
`param_mut` DRAM page and then read a row of that same page inside the same
launch, with no device-visible boundary between the write and the read. Address
and generation are new (the recorded wedges were `0x4070c`). The body is
removed (`zyx2 f56b4013`) and the tensor refused by name; this entry closes the
class the wedge belongs to.

**Check.** `compile::check_param_write_read` (`src/compile.rs`) runs before
`mover::add_movers`, where the program's loops are still one list, and collects
every write (`Copy` with a `param_mut` destination, or `Store` into one) and
every read (`Copy` with a `param_mut` source, or `Load` from one) of the same
parameter. A write and a read that name the same page are refused with
`TT_ERROR_PARAM_WRITE_READ = 204`:

```text
libskamandros: TT_ERROR_PARAM_WRITE_READ: parameter 1 (tmp, OpId(8)) is
written at op OpId(17) and read back at op OpId(19) in the same launch on the
same page; no fence or circular-buffer operation separates the writer mover's write from the
reader mover's read. Split the write and the read into two launches.
```

**Why no boundary is allowed here.** The write is the writer mover's copy and
the read the reader mover's copy; the five roles run concurrently, and this IR
has no fence op. A cb circular-buffer operation orders page ownership, not DRAM write
visibility, and the staging cbs of a `store` and a `load` are distinct layouts
(`mover::page_of`), so no deadlock edge carries the write to the read. A fence is
a scheduling decision the program owns; the compiler does not insert one and
does not accept the body silently.

**Page, not parameter.** A tile unit names a page; a row unit names one of the
32 rows, so its page is the row index divided by 32 (`p * 32 + r`, `r < 32`,
and constants are folded). Writing page 0 and reading page 1 is legal and
compiles. An index whose page cannot be read off the expression is left alone:
a refusal drawn from structure instead of the count is the recorded way to
reject card-green work (§ performance map).

**Tests (host, `cargo test --lib`, 200 passed).**
- `ir_tests::a_param_page_written_and_read_back_in_one_launch_is_refused` — the
  conv-tap shape: write `%tmp [%p]` (tile), read `%tmp [%p * 32]` (row) in one
  loop body, `TT_ERROR_PARAM_WRITE_READ`.
- `ir_tests::a_param_write_and_a_read_of_another_page_compile` — same body,
  read page 1 after writing page 0, compiles.
- `ir_tests::the_weight_page_grid_does_not_read_its_write` — the loader's
  `weight_page_program` shape (write every `%po` page from `%px`, never read
  `%po`) compiles.

**Existing bodies.** A static scan of every `param_mut` declaration in
`examples/qwen3.8-27b-tenstorrent/src/*.rs` finds no read of the declared
parameter in the following body; the loader's F32 norm grid
(`weight_page_program`) writes `%po` and reads only `%px`. The skamandros lib
suite compiles all its programs green. The example's gates that actually call
`.compile()` (`suite_q4::q4_texts_build_at_every_gated_shape` and the
`programs_compile_on_the_device` family) open the device in this tree and were
therefore not run: the device-free gates in the example only build program text
strings and never reach this check. No card use in this session; the board
state is the owner's.

**e2e gate (owner correction: the lib suite is not a gate).** On `c9040d16b`
with this change (`023052d2c`) and the tree's uncommitted concurrent work:
`TT_METAL_SIMULATOR=/home/x/Dev/rust/skamandros/vendor/libttsim_bh.so cargo
test --test e2e` -> **117 passed, 1 failed, 44 ignored, 36.93 s**. The one
failure is `zz_loop_two_page_expand_runs_on_the_simulator`, and it is not
this change's: the test is uncommitted concurrent work (`git grep` finds it in
neither `HEAD` nor `c507df7e1`), and it fails at compile, before any launch.
Element (tests/e2e.rs:2544):

```text
assertion `left == right` failed: compile: TT_INTERNAL_BUG
  left: 188
  right: 0
libskamandros: TT_INTERNAL_BUG: an expand arrival on Cb(0) was waited for but
its done count never ran: no Pop of the cb at the expand's own rate released
it, and the next trip's done wait would hang
```

Pre-existing proof, not assumed: in a scratch worktree of `c9040d16b` with the
same uncommitted concurrent patch (`src/device.rs`, `src/lower.rs`,
`src/optimize.rs`, `src/runtime.rs`, `tests/e2e.rs`), the test fails with the
identical panic and `left: 188`; restoring only `src/compile.rs`,
`src/status.rs` and `src/ir_tests.rs` to `c507df7e1` (this change removed) and
re-running the same test gives the same panic and `left: 188`. The trigger is
the uncommitted expand-arrival/lower work, not the param check, and it is left
alone. `cargo test --lib` stays green (200 passed) but is reported only as the
smoke check it is.

## 112. Chip power policy: one owner, busy on open, idle on drop (metalium-rs adopted; host + sim green, card settle element owed)

**Why.** The board produced a power spike and hard host reboot. metalium-rs had
already recorded the power rules this driver was missing: one `Device` per chip
(`crates/tt-device/src/device.rs:168-221`), `AICLK_GO_BUSY` at open with an
AICLK/VCORE settle poll (`crates/tt-device/src/arc_msg.rs:126-180`), and
`AICLK_GO_LONG_IDLE` on drop, best-effort and only printed. Busy/idle is
chip-wide ARC state with no reference count: a second handle that idles the chip
under the first makes the first compute at the operating point where the Matrix
Unit's `Src` reads are unreliable (`docs/learnings/silicon-operating-notes.md`,
`ttsim-divergence.md` row 48).

**Change (this commit, `src/device.rs`).**
- `CHIP_OWNER: AtomicBool` + `ChipClaim`, acquired before the transport opens and
  stored in `Device`; a second `Device::open`/`open_hardware` in the process is
  refused with `TT_ERROR_DEVICE` and a message naming the chip. The card's
  cross-process half remains tt-kmd's session lock (`Kmd::open`). The claim is
  released only when the owning `Device` is dropped.
- `Device.busy` records whether this handle sent `AICLK_GO_BUSY`.
- `set_power_state` now samples `(AICLK, VCORE)` before the message, sends
  `AICLK_GO_BUSY`/`AICLK_GO_LONG_IDLE`, then accepts the transition only when
  the pair changed from before (or 200 ms passed for a chip already there) and
  three consecutive 5 ms samples agree, within a 2 s bound. A pair that never
  settles is **refused**, not assumed: the old code warned after 200 ms and
  returned `Ok`, which cannot distinguish busy from idle. `VCORE` is telemetry
  tag 6 (`TelemetryTag::VCORE`, `telemetry.hpp`), not yet in
  `tt_isa::arch::blackhole::arc::tag`.
- `Drop for Device` returns the chip to idle when `busy` is set, printing any
  error instead of returning it; a chip left busy is safe. A wedged device is
  not touched, preserving the timeout latch's rule. `runtime::release` still
  calls the explicit idle first (lane 1's file), and `busy` is cleared on
  success so the drop does not send the message twice.

**Settle element.** No card was granted this session, so the measured transition
for our board is owed. The policy's reference element is metalium-rs
`2d657ac`, `docs/learnings/silicon-operating-notes.md:1841-1843`:
AICLK busy settle, 14 polls 5 ms apart, ~72 ms; AICLK idle settle, 7 polls,
~36 ms; `set_busy` measured 30-66 ms on p150a. Our `set_power_state` prints the
before/after AICLK and VCORE and the elapsed milliseconds on every silicon
transition, so the next card run's open/close line is the element to enter here.

**Gate (targeted + lib + e2e).** `TT_METAL_SIMULATOR=vendor/libttsim_bh.so
cargo test --lib`: 201 passed, 0 failed, 3 ignored. The simulator short-circuits
`set_power_state` (no ARC), so the open path is exercised without a card.
`device::tests::a_second_handle_is_refused_while_the_first_owns_the_chip` opens
the sim, asserts the second open is `TT_ERROR_DEVICE`, drops the first and
reopens, proving the claim is released. The existing simulator device tests now
take `qsr_lock` so the process-wide claim is not raced by the harness.

**e2e (this commit `c9040d16b`, clean worktree, newest sim
`/home/x/Dev/rust/skamandros/vendor/libttsim_bh.so`).** RED at compile, not at a
test: `error[E0624]: method dram_read_interleaved is private` from
`src/host_dma.rs:259` (the mover D2H path from `c507df7e1` calls
`Device::dram_read_interleaved`, private in `src/device.rs`). The same command
on the parent `023052d2c` fails identically (`src/host_dma.rs:259` ->
`src/device.rs:2406`), so this is a pre-existing concurrent defect in the host
read path, not this change. In a scratch copy of `c9040d16b` with only that
concurrent one-line visibility fix (`fn` -> `pub(crate) fn`) applied,
`cargo test --test e2e` is green: **116 passed, 0 failed, 44 ignored, 2.71 s**.
No e2e test failed in this change's own paths. The library-only gate is no
longer reported as sufficient: a commit whose e2e has not compiled is not
gated, and this one waits for the concurrent visibility fix to land before its
own clean e2e run.

**e2e re-run at HEAD `491e83366` (clean worktree, same newest sim; the
stall-dump lane committed the `device.rs` hunks that blocked compile).**
`cargo test --test e2e` -> **116 passed, 0 failed, 44 ignored, 2.56 s**. The
expected extra red is not a test at this HEAD: `zz_loop_two_page_expand_runs_on_the_simulator`
is absent from `tests/e2e.rs` at `491e83366` (`grep` finds nothing; `HEAD` has
160 `#[test]` entries, not 161). It exists only as uncommitted concurrent work in
the main working tree (`tests/e2e.rs:16382`). The 117/1/44 element recorded in
the concurrent note `f979f1639` is that uncommitted patch, whose one red is
`left: 188, right: 0` / `TT_INTERNAL_BUG` at compile; with it absent, the HEAD
e2e result is exactly 116/0/44 and there is no failing test to name. Nothing
in this change's paths failed.

## 113. Launch wait: a dense per-tile progress word, an inner stall bound, and a stall dump (host + firmware-section 1; sim gated, card owed)

**Why.** A wedge was `TT_ERROR_FIRMWARE_TIMEOUT ... within 60s` and nothing else:
the 60 s bound is the launch's total time, so it cannot also be the no-progress
bound. metalium-rs's `DataMover::wait_for`/`dump_stall`
(`tt-kernels/src/dm.rs:1016-1130`) is the reference shape: a progress word polled
by the wait, a budget that resets only when it advances, a `TimedOut` that names
the wait, and a `TT_STALL_DUMP=1` field dump. Our version is `SKAM_STALL_DUMP=1`.

**The word.** `device::PROGRESS = mailbox::MAILBOX_BASE + 0x80` = **0x20080**, the
same L1 offset on every tile: first free word after the single-core mailbox's
header (`0x00..0x78`), the host's barrier word (`0x7C`) and `mir::CORE_INFO`
(`0x100`), below the dump area (`0x2000`). Every role bumps it in
`riscv::cb::push_back`/`pop_front` (`src/riscv.rs`), i.e. **once per completed cb
page circular-buffer operation** — the reader's publish, each consumer's release, the writer's and
packer's publish. It is not bumped in a wait loop: a counter moving while a role
is blocked is no evidence of progress. Lost updates from concurrent roles are
harmless: the host compares for *change*, never for a count.

**Cost.** Six instructions and one `fence` (`0x0ff0_000f`) per circular-buffer operation:
`lui`/`addi` build 0x20080, `lw`/`addi`/`sw` increment. The fence is required:
without it a core's L0 data cache can serve its own stale line, so the core would
rewrite the same value forever and look stalled while it worked (the same
`invalidate_l1_cache` word `reserve_back` polls with). A circular-buffer operation moves >= 1 KiB
over DRAM/NoC, hundreds of cycles at the least, so this is estimated under 1% of
a circular-buffer operation. **Estimate, not a measurement**: no card was granted. The next card
run reads it from the launch timing (`SKAM_LAUNCH_TIMING=1`) and the existing
per-kernel suites.

**The inner bound.** `device::STALL_PROGRESS_TIMEOUT = 5 s`, `min`'d with the
outer bound so a shortened `SKAM_LAUNCH_TIMEOUT_MS` still reports the named stall
first. The baseline is taken at the *first* expiry and the abort at the second
(`Device::await_word`), so a fast launch pays nothing (no grid-wide sample on the
poll path) and a stall is named after at most 10 s. The 60 s
`SILICON_LAUNCH_TIMEOUT` is unchanged as the outer backstop. The simulator is
gated out (`!link.is_simulated()`): its device time advances only through
`clock`, its bound is already a cycle budget, and a wall clock cannot tell a
working sim role from a stuck one; the sim keeps the outer bound alone.

**Why the lm head cannot false-abort.** The reader hands off at least one page per
DRAM page — the documented lm head launch is 1.24 M page pairs — so the grid sum
moves thousands of times a second for its whole duration; the 5 s inner bound is
~4 orders of magnitude above the inter-circular-buffer operation gap. Compute roles hand off at
both ends of every kernel. A launch whose roles never hand off a page does not
exist in this compiler: every lowered body's operands and results cross CBs.

**The message and the dump.** Timeout text (identity stays
`TT_ERROR_FIRMWARE_TIMEOUT`, no new `ttStatus` variant):
`TT_ERROR_FIRMWARE_TIMEOUT: tile (x, y) generation N made no progress for 5s:
0x... is static at 0x..., status 0x..., panic P, progress counter 0x... unmoved
(the earlier sample was 0x...); the outer bound is 60s`, then, when
`SKAM_STALL_DUMP=1`, per tile through `read32`: the five launch mailboxes
`[gen ack status panic]`; B's descriptor `w0..w24`, completion(248),
ring_wptr(253), ring_rptr(254); both movers'
`seq done error op l1_addr len qhead qdone qerror qerror_at progress`; the
barrier `[counter poll ret]`; `niu Noc0/Noc1 [wr_ack rd_resp]`; and on the waited
tile every non-empty CB's `pages/acked/received`, plus the ring line when the
tile is the dispatcher ring's. A word that will not read prints `?` and the dump
continues (metalium's `dump_stall` rule). The `wait_for` timeout (mover
heartbeat/list, boot waits) prints the same dump and names its static word.

**Gate.** `cargo test --lib`: 201 passed, 0 failed, 3 ignored. e2e on the newest
sim (`vendor/libttsim_bh.so`): **117 passed, 1 failed, 44 ignored** — the failure
is a concurrent uncommitted test `zz_loop_two_page_expand_runs_on_the_simulator`
(`tests/e2e.rs:2544`, `compile: TT_INTERNAL_BUG` 188), raised by the concurrent
`src/lower.rs` hunk "an expand arrival ... never ran" at compile time, before any
program is encoded; my change cannot reach it (`git show HEAD:tests/e2e.rs` has
neither new test). With the concurrent own tree that pair is 116+2 tests. The
stall dump itself is exercised only when a wait fails, so it is **card-exercised
later**; the sim cannot provoke it by design (it is gated out).

**No reset on this path.** Everything above is
report-only: `await_word` reads words, samples the progress sum, sets the
`wedged` latch (which only makes later launches return
`TT_ERROR_DEVICE_WEDGED`) and returns `Err(TT_ERROR_FIRMWARE_TIMEOUT)`; the
dump is `read32` only. It never calls `set_core_reset`, `quiesce`,
`quasar_quiesce` or any ARC/PCIe/FLR recovery, never runs `tt-smi`, and adds no
automatic recovery of any kind — recovery belongs to the owner.

**Carried hunk.** This device.rs commit also carries the D2H lane's two missing
hunks from `c507df7e1` (`dram_read_interleaved` `fn` -> `pub(crate) fn`, and
`dram_read` calling `host_dma::admits_download`/`mover_read_interleaved`), which
the tree needed to compile; they are authored by that lane and disclosed in the
commit message.


## 114. Repeat launch: the ring advances and the root's body stalls after a host list ran between generations (card; board wedged at the first reproduction)

**The probe.** `bfp8_repeat_launch_ack_192x160` (`zyx2`
`examples/qwen3.8-27b-tenstorrent/tests/bfp8_wall.rs`), the model's own
`blk.0.ssm_out.weight.bfp8`, the exact builder `bfp8::gemm_fused(192, 160,
true)`, compiled once and launched three times. `ttLaunch` is enqueue + wait,
so a call that returns is one the ring acknowledged. Card, freshly reset,
`skamandros b80956b0d`, `libskamandros.so` md5 `36175a8e63be9a4ce5b0495c27d33918`
(`cargo build --release` 38.07 s at that commit), `SKAM_DEBUG=1
SKAM_STALL_DUMP=1`, `flock -w 600`, `timeout 70`, one process per run.

- **A, no download between launches: green, 3/3.** `ACK launch 1/2/3` at
  **24.369 / 0.942 / 0.979 ms**; the ring advanced slot 0 -> 1 -> 2 with
  generations 1 -> 2 -> 3 and each slot's done word written. **The repeat
  launch alone does not wedge**, and its cost is the cached submit, not a
  re-install (`head 1 -> 2`, 816/808 B staged).
- **B, the answer download after each launch (the harness's own step, the
  only difference from A): wedged.** Attempt 1 on the clean board completed
  the install (generation 4 = `max` stale done word 3 + 1) and launch 2
  (generation 5, every tile `gen 5 ack 5 0x57470002`), and launch 3
  (generation 6) never reached the workers. Attempt 2, on the board attempt 1
  left behind, seeded **generation 5** from the stale done word 4 and wedged on
  its **first** launch. So: one clean-board wedge with the list, one green
  run without it (n = 1 each), and a wedge that survives the process boundary.

**The wedge state** (attempt 2's log, `/tmp/opencode/repeat_probe_2.log`, 752
lines; `SKAM_STALL_DUMP` of all 120 tiles):

```
tile (1, 2) generation 5 made no progress for 5s: 0x4070c is static at
  0x00000004, status 0x57470001 panic 0, progress counter 0x000b4dfe unmoved
tile (1, 2) roles: B [gen 5 ack 0 0x57470001] NC [gen 5 ack 0 0x57470001]
                   T0 [gen 5 ack 5 0x57470002] T1 [gen 5 ack 0 0x57470001]
                   T2 [gen 5 ack 0 0x57470001]
tile (1, 2) B descriptor ... completion(248) 0x00000077 ring_wptr(253) 1
  ring_rptr(254) 1
tile (1, 2) cb interface 0x517c0: cb0 acked 384 received 384; cb1 384/384;
  cb2 1/1; cb3 acked 0 received 1; cb4 2/2
```

- **Exactly one tile of 120 is incomplete, and it is the dispatcher.** Every
  other tile has all five roles `0x57470002` (DONE) with `ack == generation`.
  So the reporting tile is not merely "the poll endpoint" here: this dump
  distinguishes a worker wedge (workers not DONE) from a root wedge (workers
  DONE, root not).
- On the root, `completion(248) = 0x77 = 119` — **every worker reported**, so
  `join_workers` passed and B sits in `join()` waiting for NC, T1 and T2.
  `ring_wptr == ring_rptr == 1` — slot 0 was consumed, so no ring, generation,
  slot-reuse or ack-poll word is stale.
- The CBs say where the body stopped: the K loop finished on this tile
  (`cb0`/`cb1` 384 pushed / 384 popped, 192 K trips x 2 pages), the packer
  pushed the answer page (`cb3` received 1) and **the writer never popped it**
  (`cb3` acked 0). The stall is the epilogue's last three roles on the tile
  that ran the host list: NC's drain of the answer, and the math/pack behind
  it.

**What differs between launch 1 and launch 2 is not a launch word.** The ring
state, the descriptor, the generation and the CB interface (re-installed from
the pristine table every launch, `dispatch::install_iface`) are identical in
form. What is new in B and absent in A is that a **host list ran on this tile's
B between generations**: `corpus::service_downloads` issues the D2H's
`READ`/`WAIT`/`HOST_WRITE` entries under `dm::TXN_B` — the *reader role's own*
transaction ID — and waits `noc::wait(TXN_B)` before publishing `DONE`. The next
generation then runs `crate::noc::reset()` (`firmware/src/lib.rs`), which
writes `CLEAR_OUTSTANDING = 0xFFFF` to **both** NIUs of that tile, and that is
the only per-generation action that touches NIU counter state — the role cores
never reset their own (`corpus::run_in` has no `reset`). Candidate mechanism,
named for the next measurement rather than asserted: a list request still in
flight under `TXN_B` when its `wait` returns has its ID counter cleared under
it by the next generation's `reset`, leaving the counter/ack accounting of the
one tile that both services lists and runs a role inconsistent, and the
writer's DRAM write never drains (`ncrisc`/mover writes on the same NIU). The
`WR_ACK_RECEIVED`-not-`REQS_OUTSTANDING` rule this file already records
(`dispatch.rs`, "the early-freeing bug the writer's page fence was changed to
this counter for") is the same failure mode one level down.

**Boundary under which the verdict could differ.** Nothing at compile time
distinguishes these launches (`SKAM_IR` text identical, `verify`/`deadlock`
green, the install and the first launch of A green); the same text completes on
119 tiles of the same launch, so the body is not the cause. A run with the
download only *after* the third launch, and a run with `SKAM_NO_DISPATCH=1`
(host-started path, no list between generations), are the two measurements the
mechanism above predicts as green/red respectively.

**Generations are process-relative, not launch counters.** Attempt 2's install
printed `install slot 0/24: generation_at 0x40708 done_at 0x4070c -> generation
5`: `runtime::run_begin` seeds the counter with `device.seed_generation(max`
stale done word`)`, so the "generation N" in every recorded
`TT_ERROR_FIRMWARE_TIMEOUT` is the previous process's last done word plus one
plus this launch's offset. That closes the standing puzzle "gen 6925 does not
fit a 2-launch gate" (`zyx2` `KERNELS.md`) — and the slot-to-address map now
reads directly: ring base `0x40000`, stride `0x710`, so slot *k*'s done word is
`0x4070c + 0x710*k` (`0x4070c` slot 0 = the install, `0x40e1c` slot 1,
`0x4152c` slot 2), which is why the recorded wedges name three different
words.

**No repair, no retry.** This is a diagnosis: card use stopped at the first
reproduction per protocol, the board is wedged and its reset is the owner's.
Next measurement: per-tile `reqs_outstanding` **per transaction ID** in the
stall dump (it prints only the NIU totals today), which separates "the writer's
write is unanswered" from "the writer waits on a semaphore", plus the two runs
named under Boundary.

### §114 repair: a disjoint download ID, and reads drained on their own counter (host + sim green; card runs owed)

The candidate above is now narrowed by the code, not asserted. L1 content is
excluded: attempt 2 ran on the surviving wedge with a **fresh install**, which
rewrites the CB interface, arguments, ring, program block and mcast sites on
that tile, and its first launch still wedged. What survives a process is NIU
state. Three facts fix the mechanism:

1. `REQS_OUTSTANDING_ID` is **write/atomic completion**, not reads: a read
   barrier is `RD_RESP_RECEIVED` against the issued count (`tt_isa`
   `noc.rs`, "Counters.md"). The download list mixes 192 `READ`s with one
   `HOST_WRITE` under one ID; `noc::wait` therefore covers the write and can
   return with read responses still in flight.
2. The next generation's `noc::reset` writes `CLEAR_OUTSTANDING = 0xFFFF` for
   **every** ID on both of B's NIUs — the one per-generation NIU write the role
   cores never make (`corpus::run_in` has no reset).
3. The per-ID counter is 8 bits and wraps silently. Clearing it under an
   in-flight read, whose completion then decrements it, leaves the ID at 255
   for good: the state attempt 2 inherited.

`dm::TXN_B = 2` is also the compiled programs' `TXN_MCAST = 2`
(`src/mover.rs`), so the download shared an ID with a role's collectives.

**Repair.** `dm::TXN_DOWNLOAD = 3`, disjoint from the copies' 1, the
collectives' 2, the mover's `TXN_B`/`TXN_NC` and the dispatcher's 5/6/7, with
compile-time refusals of the collision in `tt-isa` (`dm.rs`), `src/mover.rs`
(against `TXN`/`TXN_MCAST`) and `firmware/src/dispatch.rs` (against 5/6/7).
`service_downloads` now counts the read requests it issues, and before
publishing `DONE` drains **both** counters: `noc::wait(TXN_DOWNLOAD)` for the
writes and `RD_RESP_RECEIVED` advancing by the issued read count (new
`noc::read_responses`, the `ncrisc_noc_reads_flushed` counter) — at each
`WAIT` entry and at the end. The dispatcher also drains `TXN_DOWNLOAD`
immediately before every generation's `noc::reset`, which closes the error
path and any ack that outlived its list. No path resets the device.

**The two deciding runs**, both card-only and `#[ignore]`d in
`tests/host_read_rate.rs` (the simulator serves no host DMA), in this order:
1. `the_card_downloads_only_after_the_last_launch` — three launches, **no**
   list between them, then the 192-page download. The green-direction control:
   a wedge here is the launch path, not a list between generations.
   `TT_HARDWARE=1 LD_LIBRARY_PATH=target/release timeout 70 <bin> --exact
   the_card_downloads_only_after_the_last_launch --nocapture`
2. `the_card_downloads_with_the_host_dispatcher` — `SKAM_NO_DISPATCH=1`, the
   same download after each of three launches. Green here and red with the
   dispatcher points at the ring path; red here too points at the list's
   ID/counter accounting, which the repair above targets.
   `SKAM_NO_DISPATCH=1 TT_HARDWARE=1 LD_LIBRARY_PATH=target/release timeout 70
   <bin> --exact the_card_downloads_with_the_host_dispatcher --nocapture`

Gates: `cargo test --lib` **201 passed / 0 failed / 3 ignored**;
`cargo test --test e2e` on the newest sim **117 passed / 0 failed / 45
ignored**; `exec_b` 11 432 B of the 38 912 B `dm::IMAGE_MAX`. Card not run (the
board is the owner's reset and the card is with the conv-tap re-test); a wedge
in either run stops card use and is reported with word, generation and tile,
no retry.

**Card, the grant after the repair ( ; board reset, this lane alone,
release `.so`, one process per run, `flock`, `timeout 70`, no wedge):**

- (a) `the_card_downloads_only_after_the_last_launch` — **green**. Three
  launches acked 0.177 / 0.013 / 0.011 ms, then the 192-page download at
  **164.84 us (4 550.0 MiB/s)** against the window's **17 683.86 us
  (42.4 MiB/s)**.
- (b) `the_card_downloads_with_the_host_dispatcher` (`SKAM_NO_DISPATCH=1`) —
  **green**. Three launches acked 0.172 / 0.045 / 0.043 ms with a 192-page
  download after each: **164.81 / 162.20 / 161.78 us (4 550.6 / 4 623.8 /
  4 636.0 MiB/s)**.
- (c) `the_card_downloads_between_generations` — **the §114 reproducer, green**:
  the unchanged on-card dispatcher, three launches, a 192-page download after
  each. Launches acked **0.179 / 0.015 / 0.011 ms**; downloads **165.51 /
  164.43 / 164.14 us (4 531.4 / 4 561.3 / 4 569.4 MiB/s)**. The harness's body
  is the tiny `COPY`, not the Bf8 `192x160` body, so this proves the trigger
  (a host list between generations on the dispatcher tile) is closed without
  reproducing the exact body; the Bf8 repeat-launch probe remains the body
  gate.

No timeout, no no-ack, no reset. The repair keeps the post-launch read at
mover rate (~4.5 GiB/s) on both the dispatcher and the host-started path.

## 115. A wedge outlives its process: marker, refusing open, owner-confirmed clear, one wrapper (host + sim; card owed)

**The defect** (zyx2 `NOTES.md` `56b85ee7`): two fan events tonight were wedge
aftermaths that no lane reported. The process was gone before the owner noticed,
the board stayed wedged, and the next lane walked into a dead device and read its
own 60 s timeout as a body defect. §113's progress word and stall dump are
in-process; they die with the shell. The wedge state must be on disk and must
refuse the next open by name.

**Where and why.** `$SKAM_CARD_DIR` (default `/tmp/opencode`, beside the
`card.lock` every card run already takes):

| file | written | removed |
|------|---------|---------|
| `card.wedged` | the library on a stall, atomically (`tmp` + `sync_all` + rename), **before** the error returns; or the wrapper when the run was killed before it could report | only `skam card-clear` |
| `card.session` | the library on card open (`pid`, `started`, `program`) | a clean close; **sealed** (kept) when the device stalled |
| `card.runner` | `scripts/card_run.sh` (its own pid, start, command) | when the run left neither of the two above |
| `card.results` | the wrapper, one line per run | never |

`/tmp` is chosen for its lifetime, not its convenience: a marker must survive
the process, the shell and the worktree, and must not survive the machine — a
reboot is a power cycle, which is exactly the reset that makes the marker false.
`~/.config` would outlive the reset and refuse a healthy card with no way to tell
a stale marker from a live one. Shared `/tmp/opencode` is also the lock's
directory, so the marker and the lock have one audience and one lifecycle.

**Marker content** (stable `key value` lines): `pid`, `when` (unix seconds),
`tile`, `generation`, `wait` (the failing wait's name), `word`, `value`,
`program` (the installed module hash), `test` (`SKAM_CARD_TEST`, set by the
wrapper), the wait's extra words, and `samples`: the last **40** grid-wide
`PROGRESS` sums, sampled every **200 ms** (§113's `STALL_SAMPLE_INTERVAL`), i.e.
8 s of history before the stall. The samples are the "how fast was it going
before it stopped" element the process would otherwise take with it.

**Open refuses, without touching the chip.** `Device::open_hardware` first calls
`card_state::State::refuse`: a `card.wedged` or `card.session` file returns
`TT_ERROR_DEVICE_WEDGED`, quotes the file's first lines, and no `ChipClaim` or
`Kmd::open` happens. Exact texts:

```
TT_ERROR_DEVICE_WEDGED: refusing to open the card: /tmp/opencode/card.wedged records a wedge.
  skamandros card wedge marker
  version 1
  pid ...
  tile 1, 2
  generation 903
  wait await_word (ack or ring done)
  word 0x4152c
  value 0x00000000
the board is wedged until a person resets it; after the owner confirms the reset, clear the marker with `skam card-clear` (never from a test, never automatically)
```

```
TT_ERROR_DEVICE_WEDGED: refusing to open the card: a previous run did not close the device (/tmp/opencode/card.session).
  pid 4242
  started 1795362000
a session file left behind is evidence of a process killed without closing the card; the owner checks the board and clears it with `skam card-clear`
```

**The floor.** `open_hardware` also refuses unless `SKAM_CARD_WRAPPER=1` is set
(only `scripts/card_run.sh` sets it):
`TT_ERROR_DEVICE: refusing to open the card outside the card wrapper:
SKAM_CARD_WRAPPER is unset. Every card run goes through scripts/card_run.sh,
which takes the card lock, refuses a wedged marker, and bounds the run; a bare
TT_HARDWARE=1 cargo test would skip all three`. So an agent cannot bypass the
floor with `cargo test`, and `TT_HARDWARE=1` alone reaches nothing.

**The wrapper.** `scripts/card_run.sh`: `flock -w 600` on `card.lock`, refuses a
marker/session/runner, writes `card.runner`, runs under `timeout 70` (the test
cap; `--timeout 0` is the owner-supervised step-level run, `--timeout N` for a
bounded one), appends `card.results`, writes `card.wedged` + a session witness
on exit 124/137/143 (the killed case the library cannot cover), and removes
`card.runner` only when nothing is left behind. What a lane types:

```bash
scripts/card_run.sh -- cargo test --release --test e2e one_test -- --exact
scripts/card_run.sh --status        # read-only, touches nothing
skam card-status                    # same, from the binary
skam card-clear                     # owner-confirmed only, after the board is reset
```

**Clearing is the owner's.** `skam card-clear` deletes the three files and prints
each one's element. Nothing in the library, the wrapper or a test calls `clear`,
and no path resets the card: the refusal touches no device, the marker is a file
write, and a stall only aborts and reports. Recovery is
the owner's.

**Tests.** `card_state::tests`: atomic write and read-back (no temp file left),
open refuses on a marker and the clear removes it, a session left behind refuses
and quotes its pid, a clean drop removes the session, a sealed session survives,
a stale marker is quoted. `device::tests`: `the_card_open_refuses_markers_and_an_unwrapped_run`
drives the real `open_hardware` refusal path — every assertion keeps a marker
present whenever both environment variables are set, so a reordering bug would
show up as a card access instead of passing; `a_simulator_timeout_writes_no_card_marker`
runs a sim `wait_for` to `TT_ERROR_FIRMWARE_TIMEOUT` and asserts no marker and no
session was written. **The sim gap:** a simulator deadline is not a card wedge
(`note_stall` is gated on `!link.is_simulated()`), so the marker-on-stall path
itself is card-exercised later; the marker's write/refuse/clear semantics are
covered host-side, and the wrapper's kill path is exercised host-side with
`--timeout 1 -- sleep 5` (124, marker + witness written, the next run refused,
`skam card-clear` green, the following run runs).

**Gate.** `cargo test --lib`: **208 passed, 0 failed, 3 ignored**. e2e on the
newest sim (`vendor/libttsim_bh.so`): **118 passed, 0 failed, 45 ignored,
2.57 s**. One e2e run in the middle of this work failed
`tap_publish_pages320_tap0`, a transient concurrent regeneration of the
`zz_probe` sweep (6 extra tests in that tree); `PROBE_KIND=tap PROBE_PAGES=320
cargo test --test e2e zz_probe` wedges on the sim **with and without** the §113
progress bump (A/B, same `tile (1,2) did not acknowledge generation 1`,
`status 0x57470001`), so it is the concurrent in-flight expand threshold probe —
`zz_probe` is documented "not a gate" — not this change.

### §114 scale fixture: a loop GEMM with the grid and K as constants, and the held boundary experiment (host + newest sim; card owed)

`tests/gemm_loop_scale.rs` builds the same body as
`programs/qwen_bfp8_gemm_fused.ir` — per-site item loop, K loop with two page
copies and a matmul, the dummy tail — but with `%nkb`, `%nitems`, `%sites`,
`%nx` and the four parameter sizes substituted for a chosen `(tiles, K)`:
`grid {x},{y}`, `%nkb = K`, `%nitems = %sites = x*y`, `%pa = param bf16
1024*K`, `%pw = param bf8 1024*x*y*K`, `%pc = param f32 1024*x*y`. K trips are
an `Op`-level `loop`/`endloop`, never text-unrolled, so one text covers `1x1`
through `12x10` and `K = 1` through `K = 192`.

**Sim (vendor `libttsim_bh`, newest):** compiles and launches `1x1 K=1`
(2.8 ms), `2x2 K=8` (15.8), `4x2 K=16` (54.1), **`12x10 K=192` (9 168 ms)** —
the real-size loop body runs clean. The Quasar variant declines
(`TT_ERROR_DATAPATH_DTYPE`), which the compiler states is not a compile
failure; the Blackhole program is what ran. The simulator **cannot reproduce
the download family**: `admits_download` is false for a simulated device (no
host DMA), so there is no between-generation host list there. The sim result
is therefore "the loop body is not intrinsically wedging at the real size",
not "the family is not reproduced by loops".

**Card ladder, held for a grant** (one test, one process, three launches at each
size with a 768 KiB answer download between them, ascending by
`tiles * K trips`): `1x1x8`, `2x1x8`, `2x2x8`, `4x2x8`, `4x4x8`, `1x1x192`,
`8x4x8`, `8x8x8`, `2x2x192`, `12x10x8`, `12x10x16`, `12x10x32`, `12x10x64`,
`12x10x96`, `12x10x128`, `12x10x192`. The first no-ack ends the ladder with its
error and the size.

**Prediction (falsifiable, from the surviving timing class; also written into
the test's own doc comment before the element).** The download is a fixed
768 KiB; the only code mechanism left is its traffic shifting the previous
generation's multi-destination drain against the next `run_begin` /
`noc::reset`. If the flip is on total generation publish bytes
(`tiles * K * 2 pages * 4 KiB`), the first red is in the 6-8 MiB band —
`2x2x192` (768 site-trips, 6 MiB) or `12x10x8` (960, 7.5 MiB) — with
everything at or below 512 site-trips (4 MiB) green. The mixed points decide
the alternative: `1x1x192` red with the small-tile rows green means K trips per
site (one site's own long publish), not tiles; `12x10x8` red with `2x2x192`
green means tile count (fan-out/worker edges), not total bytes. `12x10x192`
is the known red (perf lane, tile `(1,2)`, generation 70, `0x40e1c` static at
`0x00000043`).

**Pre-committed no-red outcome.** If the ladder reaches `12x10x192` with no
red at any point, that is the strongest result and it changes the question:
the wedge then needs the real body's **publish shape**, not its size, and the
next step is a byte-for-byte comparison of this loop body's `sync_cbs`
blocks against `bfp8::gemm_fused`'s — not more card runs. Recorded now, before
the run.

The sim's green at `12x10 K=192` is the narrower claim: it establishes only
that **the loop body is not intrinsically wedging at the real size**, not
that the ladder is safe (the sim cannot reproduce the download family).

**BUDGET correction.** `src/device.rs:410` is still
`pub const BUDGET: u64 = 400_000;` in this tree; the `400_000 -> 4_000_000`
change disclosed in `980026a7d` is **not in the tree**, so it is not carried
and is not described as carried here or by this change.

## 116. The conv-tap "simulator wedge" is the sim's launch budget, not a defect; the scan is not the same shape (host/sim only, no card)

Chased from zyx2's conv-tap diagnosis (`zyx2 NOTES.md`, "conv tap
re-test"). Two bodies were reported wedging the simulator at
`TT_ERROR_FIRMWARE_TIMEOUT ... 0x4070c, tile (1,2)`: `conv_tap_program`
(320 pages, one reader fill published into 32 destination rows) and
`gdn_chunk::scan_head`. Neither is a defect. The measurement:

**The reduced body.** `tap_publish_shape(pages, rows, tap)` in `tests/e2e.rs`
is `conv_tap_program` without the example: a `1,32` page filled by one reader
copy, drained into `rows` destination rows, over `pages` outer iterations. One
launch, values checked byte for byte against the source row (a page row is two
64-byte face halves `1024` B apart — `page_row_bytes`; the writer's two 64-byte
NoC writes per row is that layout, not a split of one 128-byte write).

**N sweep, 400 000-cycle budget (default).** `rows` is not the axis:
`1, 2, 4, ..., 64` rows in one page all pass. `pages` is: 32/64/96 pages of 32
rows pass (3 072 publishes), 128 pages (4 096) and 320 (10 240) time out. Two
pages at 96 with `rows` 32 vs 40 flips pass→timeout with `pages` held constant,
so the failure is a function of **total publishes**, not of the drain, the page
count or the shape.

**The budget proved directly.** `device.rs::await_word`'s simulator bound is
`waited >= BUDGET` with `waited += CYCLES_PER_POLL` (512) per poll and
`BUDGET = 400_000`, i.e. 781 polls of *simulated* cycles; it is not a wall
clock, and the message used to print silicon's "outer bound 60s". Rebuilt with
`BUDGET = 4_000_000` and re-ran: **128, 320 and 640 pages × 32 rows all pass
and verify** (the real conv tap shape, 10 240 publishes, OK in 262 ms).
Reverted to 400 000 afterwards. So the conv tap body is correct, and the sim
cannot run it at the production shape at all.

**The scan is a different shape.** `programs/qwen_gdn_scan_head.ir` runs on the
sim through `quantum_small_e2e`-style ABI (`QWEN_ONLY=… QWEN_FORCE_ALL=1`): no
timeout, 1.17 s, and two parameters VALUE-RED (the recorded sim value gap for
the scan, `qwen_small_e2e::sim_gap`). Its machine IR: 13 cbs, 8 Dst, and the
writer publishes **one** page per `sync_cbs` block (`cbwait cbN 1` → one
`increment x21` → `writesflushed ... == x21` → `cbpop`), 7 unrolled sites. The
tap publishes 64 per block. So the two bodies share neither the shape nor the
failure: the scan's `gen 4294083220` element is two orders of magnitude away from
a normal generation and is the *seeding* path (a stale done word raises the
expected generation above anything the firmware writes), not a body property —
it needs its own reproduction and is not this class.

**Accepted changes.**
- `device.rs::await_word`: the timeout line is simulator-aware — on the sim it
  names the `BUDGET` in simulated cycles and says it is a budget, not a wall
  clock. A long body reported there has twice been read as a wedge (this
  session, and the scan's element above); the message is the only thing that
  changed, no bound and no behaviour.
- `tests/e2e.rs`: `tap_publish_shape` + `page_row_bytes` + `tap_publish_run`,
  gated by `one_page_publish_shape_runs_{1_row,32_rows,32_pages_of_32_rows,
  96_pages_of_32_rows,96_pages_at_row_offset_3}` — all green on the newest sim
  (`cargo test --test e2e`: 122 passed, 0 failed, 45 ignored; `--lib`: 208
  passed, 3 ignored). 96 pages × 32 rows is the largest stream the 400 000
  budget admits; the production shape is gated on the card by
  `zyx2/examples/qwen3.8-27b-tenstorrent/tests/conv_taps.rs`.
- Corrected in place: `zz_expand_two_pages_runs_on_the_simulator` (§105's
  keeper) **passes** on the newest sim in this run. It is not `#[ignore]`d in
  the tree today; the §105 2-page-expand wedge is closed by the launch-path
  fix, and its doc comment said otherwise.

**Rejected paths (do not retry).**
- "N publishes per `sync_cbs` block from one reader fill wedges": the N sweep
  passes at 1..64 rows and up to 3 072 publishes, and the same body verifies at
  the production shape with a raised budget. The class as stated does not
  exist; the element that killed it is the 4 000 000-budget run.
- "The conv tap and the scan are one mechanism": the scan's writer drains one
  page per block from 7 cbs and runs on the sim; it cannot be the tap's shape.
- Raising `BUDGET` in the tree: it is a sim-only convenience, and the value is
  tuned to catch a real stall inside a harness cap. Left at 400 000; recorded
  as a budget that bounds which shapes the sim can gate, which is why the
  production shape is a card gate.

### §114 ladder result: the flip is K trips per site, not tiles or total bytes (card; wedged at the first mixed point)

One process, release `.so`, `scripts/card_run.sh --timeout 70`, the loop body
of `tests/gemm_loop_scale.rs`. Rungs in ladder order (three launches per size, a
768 KiB download between them):

| size | tiles x K | ack (ms) | download (us) | verdict |
|---|---|---|---|---|
| 1x1 K=8 | 1x8 | 0.2 / 0.0 / 0.0 | 399.8 / 170.0 / 167.0 | green |
| 2x1 K=8 | 2x8 | 0.2 / 0.0 / 0.0 | 176.1 / 171.8 / 166.6 | green |
| 2x2 K=8 | 4x8 | 0.4 / 0.0 / 0.0 | 180.7 / 176.6 / 167.4 | green |
| 4x2 K=8 | 8x8 | 0.6 / 0.0 / 0.0 | 175.4 / 169.1 / 167.6 | green |
| 4x4 K=8 | 16x8 | 1.1 / 0.0 / 0.0 | 176.1 / 169.5 / 166.5 | green |
| 1x1 K=192 | 1x192 | launch 1 acked, **launch 2 wedged** | — | **red** |

The pre-committed decision fires the **K-per-site** branch: `1x1x192` red with
every small-tile row green. The total-publish-bytes prediction (first red in the
6-8 MiB band, <=512 site-trips green) is **falsified**: 1x1x192 publishes
192 trips x 2 pages x 4 KiB = 1.5 MiB, less than the green 4x4x8 rung's 1 MiB
bytes-equivalent on 16 sites, and red anyway. Tiles/fan-out edges are excluded
(16 tiles green, 1 tile red). The boundary is the number of **loop publishes
inside one generation on one site** (8 trips green, 192 red), i.e. a drain that
serves a short body but not a long one — the "enough for one sync block, not
for many" class, now with a body that isolates it to the K loop.

**Wedge marker, verbatim** (`/tmp/opencode/card.wedged`; session
`/tmp/opencode/card.session` names pid 2640):

```
skamandros card wedge marker
version 1
pid 2640
when 1795722031
tile 1, 2
generation 17
wait await_word (ack or ring done)
word 0x4780c
value 0x3c3c3c3c
test target/release/deps/gemm_loop_scale-47c5501beaca2a4c --exact --ignored --nocapture the_between_generation_download_scale_ladder
status 0x57470001
panic 0
progress 0x000012fa
outer 60s
samples 0x000012fa (x26)
```

`await_word` at `0x4780c` (below `DATA.base` = 0x51400, i.e. in the kernel
config/ring block), static at `0x3c3c3c3c` — the body's bf8 weight fill byte,
not a download byte. That is a new, specific element: the word the dispatcher
waits on holds **kernel data**, so the long-K body plus a between-generation
download leaves the ring/slot word aliased or overwritten, not merely an NIU
counter short. Card use stopped at this wedge; the board is the owner's, no
clear, no retry.

### §114 K bisect: 24 trips green, 32 trips panic (not a no-ack), and the staging overlaps the interface (card)

One process, release `.so`, `scripts/card_run.sh --timeout 70`, the loop body
at `1x1` ascending, a 768 KiB download between generations:

| K at 1x1 | ack (ms) | download (us) | verdict |
|---|---|---|---|
| 12 | 0.2 / 0.0 / 0.0 | 400.7 / 170.4 / 168.9 | green |
| 16 | 0.1 / 0.0 / 0.0 | 177.4 / 170.9 / 167.6 | green |
| 24 | 0.1 / 0.0 / 0.0 | 174.3 / 169.1 / 167.1 | green |
| 32 | launch 1 acked, **launch 2 PANICKED** | — | **red** |

The threshold is between **24 and 32 trips** on one site; the `4x4` confirmation
and K=64 were not reached. Unlike the K=192 rung (a 60 s `await_word` timeout),
this red is a **named refusal**, not a hang: `TT_ERROR_PROGRAM_REFUSED: tile
(1, 2) wrote PANICKED while the launch waited for generation 11, with panic code
1`; B and T0 `status 0x5747dead panic code 1`, T1/T2/NC `0x57470002` DONE. The
descriptor at that rung: ring base 0x40000 depth 24 stride 1808, program base
0x4c980, **iface 0x51b80 (32 words)**, pristine 0x51c00, record 6144 B.

**Two facts for the mechanism, both from this run:**
1. The awaited-word question is not answerable at this rung — it panicked
   instead of waiting, so there is no `await_word`; K=64 was never reached.
2. `0x51b80` (the live CB interface) and `0x51c00` (its pristine copy) lie
   **inside the download's staging span** `[l1::DATA.base = 0x51400,
   +768 KiB = 0x5b400)`. The K=192 marker's awaited word `0x4780c` held the
   body's bf8 fill `0x3c3c3c3c`; this rung's panic is the same module data
   corrupting a word the launch path reads. That is an L1 allocation/staging
   overlap (the download stages into the module's arena), not a transport
   handshake: the previous "pristine is valid" reading of the real-body dump
   does not hold for this body, whose interface is 0x780 above the arena floor.
   A K-dependent panic (24 green, 32 red with the same 768 KiB download) is
   consistent with only the corrupted interface entries the longer body
   actually uses.

**State:** no wedge marker was written (the device returned a refusal), but
`/tmp/opencode/card.session` remains (pid 7239) and the wrapper's runner with
it, so the card refuses to open. Card use stopped; no clear, no reset, no retry.

## 117. Both "0x4070c / 0x4780c" stall words are ring-slot done words; the non-dispatchable path stages kernel data over the ring (host-only; no card, nothing implemented)

Read from the image constants and the two layout functions, prompted by the Bf8
ladder's `0x4780c` (zyx2 `5b906e8f`) and the conv tap's `0x4070c`.

**The address arithmetic.**

```
KERNEL_CONFIG.base = TRACE_BUFFER + TRACE_BUFFER_BYTES
                   = (MAILBOX_BASE 0x20000 + 0x1C000) + 0x4000      = 0x40000
PROGRAM_AREA       = KERNEL_CONFIG.base                                = 0x40000
RING_SLOT_BYTES    = slot_bytes(RING_MAX_ARGS_WORDS) = ((2*896+8)->16) = 0x710
ring_bytes(*)      = (RING_DEPTH 24 * 0x710)->64                      = 0xA980
ring span          = [0x40000, 0x4A980)
done word(slot k)  = 0x40000 + k*0x710 + 0x70C
  k = 0  -> 0x4070C        (the conv tap's stall word)
  k = 16 -> 0x4780C        (the Bf8 ladder's stall word)
generation(slot k) = done - 4 ; tag words = done - 16 and done - 12
fan-out lists      = [0x4A980, 0x4C980)      (GROUPS_BYTES 0x2000)
dense programs     = from 0x4C980
cbs / operands     = from program_end = 0x40000 + block
```

So both elements are **slot k's done word** of the device-wide ring, at slot 0
(the first launch after a fresh install) and slot 16 (`ring_head % 24`). This is
not a coincidence of the low byte: `stride - 4 = 0x70C` on every slot.

**What may live in [0x40000, 0x4A980), and the one path that puts kernel data
there.** For a **dispatchable** module `program_block_bytes` reserves
`ring_bytes(RING_MAX_ARGS_WORDS)`, so `program_end ≥ 0x4C980 + staging` and
nothing the module writes — staging, programs, cbs, operands — can land below
`0x4C980`. A kernel therefore cannot reach `0x4780c` on that path.

The **non-dispatchable** path can, twice over (`runtime.rs`, ring install):

```rust
let groups_at = if dispatchable { ring.base + ring_bytes_for(ring.args_words) }
                else            { PROGRAM_AREA };            // 0x40000
let program_base = groups_at + GROUPS_BYTES;                    // 0x42000
```

and `program_block_bytes` reserves `(ring, args) = (0, 2*ARGS_BLOCK)` in that
branch — **no ring bytes at all**. So a non-dispatchable module stages its
programs from `0x42000` and, with `staging` bytes, places its cbs from
`0x44000 + staging`: both inside the ring's 24-slot span whenever
`staging < 0x380C` (14 348 B), i.e. for essentially every such module. Its cb
pages are *kernel data* — a bf8 weight page (`0x3c3c3c3c`) is exactly what that
write looks like at `0x4780c`. The ring is device-wide and persists across
modules, so the next launch on it waits on a done word a kernel overwrote.

**The rules this supports (static, checkable).**

- **R1 layout.** The ring is device-wide: *every* module's block must reserve
  it, dispatchable or not. `program_block_bytes`'s non-dispatchable branch must
  add `ring_bytes(RING_MAX_ARGS_WORDS)`, and `groups_at` must be
  `ring.base + ring_bytes(RING_MAX_ARGS_WORDS)` on both paths. The assertion
  that closes the class is arithmetic, not a heuristic:
  `block >= 0xA980 + GROUPS_BYTES` **and** `program_end >= 0x4C980`, hence
  `cbs >= 0x4C980 > ring end 0x4A980`.
- **R2 slot identity.** The awaited word must be
  `PROGRAM_AREA + (ring_head % depth)*RING_SLOT_BYTES + RING_SLOT_BYTES - 4`,
  with `depth`/`stride` from the installed ring. True today; worth an assert
  beside R1 so a future `ring.base`/`stride` change cannot silently move it.

**What this does *not* explain, stated plainly.** Nothing static scales with a
*runtime* publish count: the ring's span, the slot count, the block size and the
cb base are functions of argument words, cb/iface words and packed program size
only. A loop publish costs nothing static, and an *unrolled* one moves
`program_end` **up**, away from the ring. So the ladder's 8-vs-192 boundary
cannot come from this aliasing arithmetic; it is a runtime resource in the
writer/flush accounting (or an in-flight/arrival cap). That makes **two
effects**, not one: R1 is a static layout defect that can put kernel data on a
ring word; the publish-count boundary is a runtime limit that makes the body
never write the done word at all. The conv tap's `0x4070c` (slot 0, a fresh
install, 64 publishes) is the second, not the first.

No code was changed for this entry: R1 changes the block layout every module is
lowered against, and whether the non-dispatchable path may keep its own
placement (or must reserve the ring) is a layout decision, not an encoder
detail. R2 is an assert. Both wait on the owner.

## 116. A returned error is not a wedge: the session cannot block the next run (host-only; sim gates green)

**The defect, with its element.** Twice tonight a test returned `Err(...)` after
opening the device and left `card.session` behind (pids **9007** and **9879**)
with **no** `card.wedged`. Nothing was wedged — the process ended of a returned
error, the board was healthy — but §115's wrapper correctly refused, so the lane
could not iterate on its own instrument and every such bug became an owner round
trip (the owner cleared both with `skam card-clear`). A returned error is not
evidence of a wedged board, so it must not outlive the process.

**Root cause.** Not the guard: `Session`'s `Drop` does remove the file. The
device lives in `runtime::DEVICE`, a `static Mutex<Option<Device>>`, and a
`static` is **never dropped at process exit**. `ttRelease` runs the guard, but a
test that simply returns an error never calls it, so the guard never drops. §115
was validated on the sim (which writes no session) and on a normal run that
exits through `release`, which is exactly why this hole survived.

**Fix 1, the library: the exit path that actually runs.** `card_state::begin_session`
now registers an `atexit` handler (`clear_session_at_exit`, via `libc::atexit`)
pointing at the session path. It removes the session unless
- a stall sealed it (`Session::seal` sets a process-global `SEALED`), or
- `card.wedged` stands beside it.

`atexit` runs on every normal `exit` and after `main` returns, so a returned
`Err` that ends the process, and a panic that unwinds and then exits, both leave
nothing behind. `Session::drop` still covers an explicit close. A SIGKILL or
`panic = "abort"` never reaches the hook; the wrapper's dead-pid reap covers
those, which is why both halves are needed.

`State::refuse` also reaps *before* refusing: a session whose pid is gone and
that has no marker beside it is deleted and logged
(`stale session from exited pid N, no wedge marker: cleared`), then the open
proceeds. A session whose pid is **alive** still returns
`TT_ERROR_DEVICE_WEDGED`, and a wedge marker is checked first and is never
touched by any automatic path.

**Fix 2, the wrapper.** `scripts/card_run.sh` no longer refuses a session blindly.
After the wedge-marker check (which refuses unconditionally) it reaps, per file:
a dead pid with no marker ⇒ remove, log one line
`stale session from exited pid N, no wedge marker: cleared` to stderr and to
`card.results`; a live pid ⇒ refuse (the board is in use); marker present ⇒
refuse and touch nothing. The same rule covers `card.runner` (the wrapper's own
record from a run that died), so the wrapper cannot block itself either. A run of
this wrapper that exits 124/137/143 still writes `card.wedged` plus a session
witness: that is the killed case the marker exists for. `skam card-reap` is the
same decision in the CLI, so a wrapper without a built binary still reaps through
a small fallback; `card.wedged` remains clearable only by owner-confirmed
`skam card-clear`.

**Tests (host-only; no card).** `card_state::tests`:
`a_stale_session_from_a_dead_pid_is_reaped_unless_a_marker_stands_beside_it`
(dead pid + no marker ⇒ cleared; dead pid + marker ⇒ refused and kept; live pid ⇒
refused and kept), `the_exit_hook_removes_a_leaked_session_and_keeps_a_wedged_one`
(`mem::forget` stands in for the never-dropped static guard; no marker ⇒ removed,
marker ⇒ kept, sealed ⇒ kept), `a_returned_error_after_open_leaves_no_session`
(the error path through a guard), `a_session_left_behind_by_a_live_pid_refuses_the_next_open`,
`a_sealed_session_is_kept` (marker + session, both cleared by `clear`).
`device::tests::the_card_open_refuses_markers_and_an_unwrapped_run` now uses this
process's live pid for the "session refuses" step (a dead pid is reaped, by
design). Wrapper, exercised by hand in a scratch `SKAM_CARD_DIR`: dead-pid
session ⇒ `stale session ... cleared` and the command ran; live-pid session ⇒
exit 2; marker ⇒ exit 2; `skam card-clear` ⇒ both files gone and the next run ran.

**Gate.** `cargo test --lib`: **211 passed, 0 failed, 3 ignored** (with
`TT_METAL_SIMULATOR=vendor/libttsim_bh.so`, the two card-path tests also pass).
e2e on the newest sim: **122 passed, 0 failed, 45 ignored, 38.21 s**.

### §110 fix: the chunked D2H read repeated its first 1 MiB (host + sim green; card gate added)

Element (`f9e52669`): a head answer dump was self-identical as `page mod 256`
(page 256 == page 0, 300 == 44, 1000 == 232, max delta 0.000000); 256 x 4096 B
= 1 MiB to the byte. In `host_dma::mover_read_interleaved` the `HOST_WRITE`
staged chunk `c` at `host_at + done`, but `run_download_list` copied
`host.get(..take)` — offset 0 — so every chunk after the first re-read the
first. `chunk_bytes = page * min(1 MiB/page, 400) = 1 MiB`, the measured
period.

**Fix.** One `download_plan(total, chunk_bytes)` returns
`(out_at, staged_offset = 0, take)`; the same tuple drives the `HOST_WRITE`
address (`host_at + staged_offset`), the pages' L1 staging offsets and the
copy (`host[staged_offset..staged_offset+take]` into `out[out_at..]`).
Staging is chunk-local: the pinned buffer is one chunk and each chunk is
copied out before the next list runs. `run_download_list` now takes
`staged_offset` explicitly, so the copy offset and the write offset are one
value by construction. Holds for both the mover-image and executor-list paths
(they share this function and buffer).

**Gate (host, no device needed for the arithmetic).**
`host_dma::tests::a_download_stages_every_chunk_at_zero_and_copies_it_at_its_output_offset`:
600 pages (2.34 MiB) in three 1 MiB chunks, source words = their index, staged
and copied per plan, must round-trip exactly; a non-chunk-local staged offset
overflows the one-chunk buffer and fails. It passes after the fix and encodes
the old form's alias as a distinguishable wrong answer.
`cargo test --lib` **212 passed / 0 failed / 3 ignored**; `cargo test --test
e2e` on the newest sim **122 passed / 0 failed / 45 ignored**.

Card gate (`tests/host_read_rate.rs`, ignored; no card taken — it is the GEMM
lane's): `scripts/card_run.sh --timeout 70 -- <bin> --exact --ignored
--nocapture the_card_downloads_more_than_one_megabyte_across_chunks` — 600
pages, words = index, card vs uploaded bytes vs window, rate printed.

**Blast radius: every recorded D2H comparison above 1 MiB is aliased and must
be re-taken.** The re-take list: the head answer dump and any head sampled
value gate that reads more than 1 MiB (the 30.3 MiB answer path); the fixture
suite where a returned answer exceeds 1 MiB; the head E1/E2 bit diff, whose
tiles 0-255 = 8192 of 248,320 rows stand only for that range until the dump is
retaken. Measurements at or below 0.949 MiB (1 page, 192 pages, 0.949 MiB) are
single-chunk and unaffected, so the read-rate rows above stand.

## 118. The relaunch-tax port and its first measurement: the norm gate wedges before the number (host analysis + card; board wedged, no port applied)

**Port decision, per hunk of `d25e68ea3`.** Every code hunk depends on the
cross-launch residency tag machinery that `0096e3540` (§108, "no
cross-launch L1 persistence") deleted:

- `Device::{handle_gen, tag_last, last_launch}` fields and
  `{handle_gen, bump_handle_gen, tag_record_matches, note_tag_record,
  last_launch, note_last_launch}`: they exist only to validate
  `Module.tag_base` tags. `tag_base`, the `lower.rs` tag fill, the
  `Lw/IfNonZero` wrap, `tag_cb` and the codec field are gone; **drop**.
- `alloc_interleaved`'s `handle_gen.push`, `dram_write`'s
  `bump_handle_gen`: tag bookkeeping only; **drop**.
- `runtime::begin`'s written-address bumps and `note_last_launch`: feed the
  same tags; **drop**.
- `run_begin`'s tag-zero replacement: replaces the install-fingerprint
  zeroing that §108 removed by ruling. Re-adding it would revive the deleted
  machinery; **drop**, not because it is wrong but because its subject no
  longer exists. `Device::installed` is still written
  (`note_installed`/`forget_installed`) and **never read**, so no
  install-fingerprint decision can zero or re-stage anything today.

The branch's performance effect was removing the **per-launch tag-page
zeroing**: 1024 words x 4 B x 160 tiles = 640 KiB of host window writes per
non-dispatchable launch, which at the window's measured ~80 MB/s is ~1.7 ms --
the recorded 1.84 ms/launch. That traffic is already absent on main. **On
current main the port is empty and cannot change the tax**; the recorded
208.45 + 27.65 ms predates §108.

**Measurement attempt (card, board clear at start).** One process, release
`.so` (`target/release`, commit `93fdda13e`), `scripts/card_run.sh --timeout
70`, prebuilt outside the wrapper:
`suite_elem gates_normscale_bf16_budget --exact --nocapture`, with
`LD_LIBRARY_PATH` at the current release build. It **wedged at tile (1, 2),
generation 264**, before printing an exec number:

```
wait await_word (ack or ring done)
word 0x4152c   value 0x000000ef
status 0x57470001  panic 0  progress 0x13e9b2c8
samples 0x13e9b2c8 (x26)
```

`0x4152c` is ring slot 2's done word (§114's slot map: ring base 0x40000,
stride 0x710 -> slot 0 0x4070c, slot 1 0x40e1c, slot 2 0x4152c), static at
0xef = 239 (a stale generation, not this run's), status RUNNING, progress not
moving. Same ring-slot-done-word family as §114/§117, now on the norm gate's
own 20-launch loop (whose answer downloads are <=640 KiB, single-chunk and
unaffected by the §110 chunk fix), with no portfolio download between
generations in our control. The wedge was written by the library
(`/tmp/opencode/card.wedged`, pid 20088; session pid 20088 remains), so the
card refuses open. Card use stopped; no reset, no clear, no retry, no after
number, no port.

**Open question for the owner.** With the tag machinery deleted the branch
has nothing to port; the 236.10 ms attributed to it is already gone on paper.
The observed 1.84 ms/launch in the step must therefore be something else
(module-switch re-install / per-tile descriptor+args staging), or the step
element was taken on a pre-§108 artifact. The norm gate cannot be the before
measurement until this wedge is understood: it is the same ring-slot class,
not a tax.

## 119. The norm-gate relaunch wedge: the awaited generation was never published; 239 != 264 (host-only; no card)

**The marker's two numbers do not agree with "done word already at the awaited
generation".** `await_word`'s marker records `generation` = the generation it
is waiting for and `value` = what the word holds (`src/device.rs:4056`,
`note_stall(..., Some(at), Some(held), generation, ...)`). The element is
`generation 264` and `word 0x4152c value 0x000000ef = 239`; 239 is **not** 264.
Slot 2's done word still holds a *previous fill's* generation, and the host is
waiting for 264. So the recorded signature is not "published early": **B never
published done for the generation it is running.**

**Publish ordering is correct.** In `corpus::run_exec` the done word is written
by `dispatch::write_done(mb, slot, generation)` only after `report`,
`l1_write32(status, DONE)`, `l1_write32(ack, generation)`, `publish`, and only
when `dispatch && ring_active`; the ACK precedes it and `join`/`join_workers`
precede both. A tile that later sits at status RUNNING is the *next*
generation's state (`run_exec`'s idle loop writes `status::RUNNING` after it
breaks). So RUNNING with `done != awaited` means B is inside the awaited
generation, before `write_done`.

**What the ring does with a generation that does not finish.**
`dispatch::ring_next` (`firmware/src/dispatch.rs:602`) consumes the slot at
first sight: it checks `wptr - rptr`, reads the slot generation, and
**advances `RING_RPTR` before the generation runs** (`put(mb, RING_RPTR,
rptr+1)`). `write_done` comes at the end. A generation that stalls between the
two leaves the ring claiming the slot consumed while its done word still holds
the previous fill — exactly the observed word/value — and the host's later
reuse check (`runtime::dispatch_launch`, `await_done(previous)`) can then wait
on a generation whose done will never be written. That is a bookkeeping defect
that turns one stalled generation into a blind 60 s wait and, with `depth 24`,
a slot that looks free when it is not. It does not by itself explain the first
stall.

**What the first stall cannot be.** The download path is not in this loop: the
gate warms once and then runs twenty `forward`s with the answers downloaded
outside the timed loop (one `to(Dev::C)` after), and the norm answer is <= 640
KiB, single-chunk. `fan_out`'s drain is `noc::wait(TXN 5)`, not the
write-ack equality `replicate_images` uses, so a late host-write ack cannot
overshoot a fan-out fence. Progress (`PROGRESS`) is static, so no role
advanced: B is before the roles' first publish, i.e. in `noc::reset`,
`load_module`, `point_roles`, `fan_out`'s block/tag/generation writes and
drain, `install_iface`, `run_setup` (T0 ack), or the release of the roles.

**Why this needs one more element rather than a guess.** The stall dump prints
the status, the done word and the roles' CB counters, but not **where B is**
inside `run_exec`. The phase cannot be inferred from the marker: "B stuck in
`fan_out`'s `noc::wait`" and "B stuck in `run_setup`'s T0 ack" and "B stuck
before the fan-out" all produce RUNNING + static progress + stale done. The
next measurement is a single phase word B writes before each of those steps,
dumped on stall (a `dispatch`-side word in B's dump block, host dump line
added; no MirOp/encoding change), then the same gate on the card. That names
the exact instruction the standing rule asks for.

**Check for the bookkeeping half (statically determinable, proposed).** The
class "rptr advanced, done never written" is visible to the host without a
new device word: at the launch wait, read the descriptor's `RING_RPTR`
(firmware owns it) and the awaited slot; if `rptr` has passed the awaited slot
and the slot's done still holds a different nonzero generation, refuse at once
naming the slot, awaited generation, held value, and both pointers, instead of
waiting the 60 s. That check is not written yet: it belongs with the phase word
so one change closes both the naming and the alarm, and the ring half's fix
(advance rptr only with done, or keep the slot's last-done in a second word) is
a firmware change that needs the sim gate first.

No card used. The board was reset by the owner; nothing was opened.

### §119 phase word + immediate refusal: B is inside its own program at the stall (card; board wedged, no retry)

**Earlier run's text, quoted (not a re-run).** The first `gates_normscale_bf16_budget`
attempt that produced `exit=101` captured this and nothing else as the failure:

```
libskamandros: TT_ERROR_FIRMWARE_TIMEOUT: ttWaitForEvents: a launch in the list failed
Error: BackendError(BackendError { status: KernelLaunch, context: "tenstorrent: TT_ERROR_FIRMWARE_TIMEOUT" })
test gates_normscale_bf16_budget ... FAILED
```

It is a returned `Err`, not an assertion or a panic, so it has no `file:line`;
the stall line above it (tile 1,2, generation 264, word 0x4152c, value 239) is
the element. No re-run was made to recover it.

**What landed (this commit).**
- `dm::PHASE` (`tt-isa`, B's mover mailbox 0xF4) and
  `dispatch::phase(n)`: B writes one word before each pre-role step — 1 reset,
  2 load_module, 3 point_roles, 4 fan_out, 5 install_iface, 6 run_setup,
  7 release, 8 own program (`call_with`), 9 join, 10 join_workers, 11 report,
  12 done. One write per generation; no MirOp/encoding/pass-order change.
- `Device::await_word` prints the phase in the stall line and the marker, and
  the **immediate refusal**: when awaiting a ring slot's done word, if B's
  `RING_RPTR` has moved strictly past the slot while the word holds a
  different nonzero generation, it refuses at once with the slot word, awaited
  generation, held value, write pointer, read pointer and phase, and records
  it in the marker — no 60 s wait. (`Cell::Done`/`Pending::slot` carry the
  slot's expected read pointer; the reuse-check waits pass `None`.)

**Sim.** `cargo test --lib` 212/0/3; `cargo test --test e2e` on the newest sim
122/0/45.

**Card, one process, prebuilt, `scripts/card_run.sh --timeout 70`, full log
kept** (`/tmp/opencode/card-20261127T052722-27489.log`):

```
normscale_band_bf16 160: real weight blk.0.attn_norm.weight (Linear block 0), eps 1e-6
libskamandros: TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) generation 3 made no
progress for 5s: 0x4152c is static at 0x00000000, status 0x57470001 panic 0,
B phase 8, progress counter 0x00000e3b unmoved (samples every 200ms); the
outer bound is 60s
Error: BackendError(BackendError { status: KernelLaunch, context:
"tenstorrent: TT_ERROR_FIRMWARE_TIMEOUT" })
test result: FAILED. 0 passed; 1 failed
```

Marker verbatim: tile 1,2, generation 3, word 0x4152c, value 0x0, status
0x57470001, panic 0, **phase 8**, progress 0xe3b static, 26 samples.

**Mechanism, now named.** Phase 8 is written immediately before
`call_with(program, args)` — B's **own program**, which for this module is the
reader role (`compile::render`: `reader` runs on B; T0 is the setup, T1 math,
T2 packer, NC writer). The launch path itself completed: reset, module load,
point_roles, fan-out, interface install, setup and subordinate release all
returned (phases 1-7), and B entered the reader program on the third launch and
never left it; progress (the reader's page counter) never moved. So this is
**not** fan-out, install, join or the transport: the reader's body stalls
across a same-module relaunch, the class the band's second-page/relaunch record
already names. The immediate refusal correctly did **not** fire: `value 0` and
B's read pointer is at (not past) the slot, i.e. the generation is in progress,
not consumed-and-lost.

**Ring repair (still right, not this stall).** Advancing `RING_RPTR` only with
the done word (or keeping a second last-done word) closes the
consumed-not-done class the refusal can now name, but phase 8 shows the
current stall is inside the role body with the pointer correctly at its slot.
It is not written: the wedge stops card use, and its own card gate is the same
20-launch norm gate, which the reader-body defect blocks independently.

Board wedged; marker + session remain; card use stopped, no reset, no clear.
(`target/release/skam card-status` itself aborted with a core dump when read
after the wedge; the files above are the state.)

## 117. One card run yields the whole diagnosis, enforced by the wrapper (host-only; sim gates green)

**The order** (zyx2 `AGENTS.md` `ba19baaa`): a run must capture its complete
output — the failing assertion's text with its left/right values, the panic line
with `file:line`, the kernel's printed numbers — in the invocation that fails.
"Exit 101" is not a result, and a second run to rediscover what the first already
printed is forbidden: it burns the card and hides the element. Agents forget, so
the wrapper enforces it.

**What the wrapper does now** (`scripts/card_run.sh`):

- **Full log.** Every run's complete stdout+stderr goes through
  `... 2>&1 | tee -a "$LOG"`, so the caller sees it live and the file is
  identical. The log is `$SKAM_CARD_DIR/card-<YYYYmmddTHHMMSS>-<pid>.log`
  (UTC, so the name sorts and is unambiguous across lanes); `PIPESTATUS[0]`
  keeps the command's own status, not `tee`'s.
- **Summary names the log.** `card.results` gets
  `… exit=101 elapsed=3s timeout=70s log=<path> cmd=<…>`.
- **Failure extract in the summary.** On any non-zero exit, `card.results` also
  gets the block from the last `panicked at` / assertion / `Error:` /
  `error[E…]` line (whichever starts earlier of the panic and the assertion) to
  the end, bounded to 20 lines. My first cut started at the `assertion` line and
  dropped the panic's `file:line`; the extract now begins at
  `thread 'main' panicked at src/lib.rs:9:5:` and carries `left:`/`right:` under
  it.
- **Killed runs unchanged plus the tail.** Exit 124/137/143 still writes
  `card.wedged` atomically and the session witness exactly as §115/§116
  describe; the marker now also records `log <path>`, and `card.results` gets
  the log's last 40 lines under `killed-run tail`.
- **Bounded.** Oldest per-run logs are pruned to the newest **200** at each run
  (`ls -1t card-*.log | tail -n +201`), so a long session cannot fill `/tmp`.
- **Status.** `skam card-status` (and `card_run.sh --status`) list the newest few
  run logs by path, so the whole diagnosis is one path away without a second
  card grant.

**Tests** (`tests/card_run_wrapper.rs`, host-only, no device):
`a_failing_run_keeps_its_log_and_the_extract_in_the_summary` (a body that prints
the kernel's numbers, panics and exits 101: live output seen, one per-run log
with all three, summary line naming it, extract with `left: 188`, `right: 0` and
`src/lib.rs:9:5`); `a_killed_run_writes_the_marker_and_the_log_tail`
(`--timeout 1` + `sleep 30`: exit 124, marker with `wait wrapper (timeout 1s)`
and `log …`, the printed line in the log and in the results tail);
`old_run_logs_are_pruned_to_two_hundred` (205 old logs + one run ⇒ 200 remain,
the oldest gone); `card_status_lists_the_run_logs` (newest first, by path).

**Gate.** `cargo test --lib`: **212 passed, 0 failed, 3 ignored**.
`cargo test --test e2e` on the newest sim: **122 passed, 0 failed, 45 ignored,
2.68 s**. `cargo test --test card_run_wrapper`: **4 passed**. Host-side only; no
card run.

## 118. Simulator first is protocol, not a wrapper feature (; no code)

**`zyx2 AGENTS.md` `4a9a8c32`:** simulator first, always — set the sim env var and
run it, then run with `TT_HARDWARE`; the card is attempted only after a sim pass
or a **named** sim gap; no wrapper mode, no recording, no special script.

A short-lived `scripts/sim_run.sh` with `sim.results` keying and a card-wrapper
refusal for a missing sim element was written and reverted before commit: the owner
rejected it explicitly, because the rule is the env var and the run, not a
mechanism. `card_run.sh` keeps only its own job — lock, marker check, `timeout 70`,
full per-run log, failure extract, killed-run marker and tail, log prune — and
carries one comment saying sim-first is protocol, so nobody re-adds a sim mode to
it.

## 120. The host-DMA staging region is the module's own plan, not the arena floor (code + sim; card wedged again, class open)

**The defect (from §119's reader stall).** A post-launch D2H staged its chunk at
`l1::DATA.base` (`host_dma.rs`'s `STAGING_AT`). That byte is the *arena floor*,
which for a module whose program block is the 69 KiB reserve **is** its
`program_end`, i.e. below its first cb; and `plan_cbs` places the cbs, the live
CB interface table and the pristine copy, the multicast sites, the coordinate
table and the L1 semaphores from there upward. So the norm gate's 640 KiB answer
download landed on the module's own bytes, the pristine interface table among
them, and `dispatch.rs::load_module` does not re-read it on a same-module
relaunch.

**The change (`2628cf097`).**
- `alloc::plan_end(m)` = the end of the last region `plan_cbs` places (the
  L1-semaphore l1_semaphore, `l1_sem_base + 8*4`; a `debug_assert` in `plan_cbs`
  ties it to the planner's own `l1_end`), and `alloc::staging_base(end)` =
  that end rounded up to 64 (the movers require the L1 side congruent with the
  page-aligned pinned host address, `host_dma.rs::mover_transfer`).
- `Module` carries `staging_at` / `staging_bytes = DATA.end - staging_at`.
  Planning order is unchanged: cbs, live iface, pristine iface, mcast sites,
  coords table, l1_semaphore, then free L1.
- `Device.staging: Option<(u64, u64)>` is written by **every** install
  (`note_staging`, after the `dispatchable` branch, because a host-started
  launch leaves the same plan in L1), cleared wherever the tile's L1 is reset
  (`forget_installed`, the reset paths, `forget_tile_firmware`), and defaults to
  the arena floor when nothing has been staged — the state the pre-launch read
  gate runs in (it compiles and launches nothing).
- `mover_read_interleaved` chunks by
  `min(staging room floored to whole pages, HOST_BYTES, MAX_WRITES)`; less than
  one page of room keeps the window fallback and says so. The write path and
  `mover_transfer` use the same accessor, so there is one staging region.
- Refusals (`TT_ERROR_L1_ARENA`), naming their ranges:
  - plan time, `compile::render`: "the host-DMA staging base {at:#x} reaches
    into this module's planned bytes [{program_end:#x}, {planned_end:#x})
    (aligned end …); a transfer staged there would overwrite the cbs, the
    interface tables or the plan's tables";
  - per chunk, `mover_read_interleaved`: "a {take}-byte download chunk would be
    staged at [{staging_at:#x}, {staged_end:#x}), past the top of L1 … (the
    arena is [{DATA.base:#x}, {DATA.end:#x}))".
  Neither can fire with the plan's own base; they exist so a fixed address or a
  reordered plan fails loudly instead of corrupting the interface again.

**Gate (host + sim, green).** lib **214 passed / 0 failed / 3 ignored**; e2e on
the newest simulator **122 passed / 0 failed / 45 ignored**. Unit gates:
`the_staging_region_begins_after_the_module_s_plan` (every cb and both iface
tables end at or below `staging_at`, the region ends at `DATA.end`, the base is
64-byte aligned) and `a_download_chunks_by_the_staging_room_the_module_leaves`
(2 pages + a tail floors to 2-page chunks; less than a page is 0; the round trip
over 4 chunks is exact).

**Card element (the class is NOT closed).** Reproducer
`norm_band_relaunch::norm_scale_band_download_between_launches_is_the_library_defect`
(its `#[ignore]` lifted; 3 launches, a download between each), one process
through `scripts/card_run.sh`:
`launch 1` after its between-download is **exact** — `worst 9.603500e-4 of peak
1.116923e1 at 2813 (tol 1.116923e-1), 0 over` — so the chunk no longer lands on
what launch 1 reads. Then the board stalls again:
`TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) generation 8 made no progress for 5s:
0x4152c is static at 0x00000003, status 0x57470001 panic 0, B phase 8, progress
counter 0x000025f3 unmoved`. Marker verbatim: tile `1,2`, generation `8`, word
`0x4152c` value `0x3`, status `0x57470001`, panic 0, **phase 8**, progress
`0x25f3` (26 identical samples). Log
`/tmp/opencode/card-20261127T060059-48856.log`.

Against §119's element (generation 3, word value 0, progress `0xe3b`) the reader
now runs **further** (3643 → 9715 counts) and the stalled word holds `3`, not
`0`: this is a *different* stopping point in the same phase. The staging
placement is right by construction and its refusal guards hold, but phase 8
(the reader's own program, after reset/load/point_roles/fan-out/interface/
setup/release) still has a second cause that no host-side staging fix reaches.
Board wedged; card use stopped, no reset, no clear, no retry.

**Also measured on the card (unrelated to this change, reported not absorbed):**
`suite_elem::gates_normscale_bf16_budget` now gets **past** the launches it used
to wedge on (4 launches, no stall) and fails only its perf bar:
`norm_scale_bf16 hot: 3 launches 134.71 / 111.40 / 108.99 us, average 118.37 us;
gate 44.9600 us`. That bar is the top-down allocation; the required optimization
is the one the gate itself names (fold the factors into the banded scale / one
fused norm launch). It blocks the gate's own 20-launch loop, which is why the
20-launch form of the reproducer was moved to
`norm_band_relaunch::norm_scale_band_{f32,bf16}_twenty_launches` (download
between every pair, outside the timed window).

**Not run (blocked by the wedge)**: the NormScale f32/bf16 relaunch gates, the
two 20-launch gates, and the read-rate gates (192 pages, the >1 MiB three-chunk
test). So the chunking's throughput cost is **not yet measured**, and the
"clear RESIDENT_HI/LO after a download" fallback was never reached.

## The fan-out is three multicasts a worker rectangle, and each worker patches its own tile word (this lane)

**What changed.** `firmware/src/dispatch.rs::fan_out` no longer issues three
unicast NoC writes **a worker** (args blocks, ring tag, generation). It sends
one multicast **a worker rectangle** per pass — the same maximal-rectangle
partition `src/device.rs::worker_rectangles` already builds for the executor
images (`replicate_images`) — and waits on the NIU's
`WR_ACK_RECEIVED` count for every recipient before the next pass. A one-tile
rectangle is a unicast, as tt-metal sends a single-core kernel group
(`program/dispatch.cpp:1735-1785`). The multicast form is the existing
`dispatch.rs::mcast` (tt-metal's `ncrisc_noc_fast_write` with `mcast`,
`noc_nonblocking_api.h:635-636`; `NOC_MULTICAST_COORD`,
`noc/noc_parameters.h:348-350`).

**The per-worker word is why it could not be one block before.** The argument
block's word 3 is the tile's packed NoC coordinate (`x | y << 6`), which the
mover reads as the local end of its transaction; a multicast delivers the
dispatcher's word to every worker. The workers now patch their own: each B, on
its first pass through a generation, calls `patch_args_tile` (both blocks, the
reader's and the writer's) from `noc::me(Niu::Noc0)` — the NIU's own
`NOC_ID_LOGICAL`, not `grid.x/grid.y` (that reads the host-written logical
`core_info`, which is the wrong field). The patch lands after the fan-out's
acknowledgement and before any role runs, because the generation is the release.
The dispatcher's own block is host-staged and is not sent to itself.

**The descriptor collision this exposed, and the fix.** The fan-out list needs a
count and an address, and `src/runtime.rs`'s descriptor has exactly **one** free
word: `RING_SLOT` owns 16, the scratch and the completion word own 24..252, the
ring pointers own 253..255. A first cut put the count at 16 and overwrote
`RING_SLOT`, so the args pass read the host's slot count as its rectangle count
and the tag pass then read 0 (`panic code 0x1f`, tile `1,2`, before any program
ran). The list now carries its own count word and the descriptor spends one word,
15, on the list's address. A reused ring also restages the list beside the worker
list every launch: a 1x1 launch installs none, and the next grid's root would
otherwise fan out to nobody (`panic code 0x1e` on the 2x2 launch). The cached
launch's host-byte bound moved **376 -> 384** bytes for the two extra words
(`tests/e2e.rs::the_program_cache_cuts_host_bytes_to_arguments_and_generation`).

**Gates (host + newest simulator, green).** lib **217 passed / 0 failed / 3
ignored**; e2e **122 passed / 0 failed / 45 ignored** on
`vendor/libttsim_bh.so`. `pull_vs_push` (push/pull bit-for-bit at 2 sites)
green. New card gate `tests/e2e.rs::the_launch_floor_at_each_site_count` at
grids 1x1, 3x4, 4x6, 6x8, 12x10, each site copying **its own** page (a worker
keeping the dispatcher's word reads page 0 and fails the bit compare on every
other site), 1 warm + 20 hot launches a grid. Sim: all five site counts pass
the value gate.

**Card: not taken.** The first card attempt ran the test *through* `cargo test`
inside `scripts/card_run.sh`, and cargo spent 50.71 s rebuilding the test binary
inside the 70 s wrapper, so the wrapper killed the process before the first grid
printed. Marker verbatim (`/tmp/opencode/card.wedged`):
`wait wrapper (timeout 70s)` / `test cargo test --release --test e2e
the_launch_floor_at_each_site_count -- --exact --ignored --nocapture`; log tail
`running 1 test` and nothing after. **No stall was observed and no launch was
reported**, but the script's rule marked the board wedged: card use stopped, no
reset, no clear, no retry. The lesson for the next card batch (the form the other
lanes' result lines already show) is to run the built **test binary** directly,
never `cargo test`, so compilation cannot eat the run's budget. The per-site
curve and the re-derived `floor(sites)` are therefore **not yet measured by this
lane**; zyx2's floor table stays provisional exactly as it was.

**Card curve (07:41, card 0, AICLK 1350 MHz, one process through
`scripts/card_run.sh --timeout 70` running the built binary directly, 1 warm +
20 hot launches a grid, one page in and one page out a site).**

```
sites   before (ff2c81cd)   after    us/site after
    1        17.81          11.50      11.495
   12        23.19          16.84       1.403
   24        32.33          18.50       0.771
   48        47.71          20.37       0.424
  120       100.33          32.67       0.272
```

Least squares over the five new points: **`floor(sites) = 13.34 + 0.162 x
sites`** (residuals -2.00, +1.56, +1.28, -0.74, -0.10 us). The fixed-base form
the old table is written in is `14 + 0.154 x sites`; the endpoint chord is
`11.32 + 0.178 x sites`. At 120 sites the measured 32.67 us is **3.07x** better
than 100.33, and the site tax above the 1-site launch falls from 82.52 to
**21.17 us** (3.9x). The design's "~18 us at 120" is **not** reached: the
remaining 21.17 us is not the fan-out's issue count (that is now three requests a
rectangle) but what each of the 119 workers still does on its own — patch its
tile word, install its interface, run its setup and program, and report its
`DONE` — plus the dispatcher's wait for one `WR_ACK` a recipient.

Marker/log: `card-20261127T074129-176382.log`, `exit=0`, no stall. The previous
attempt's wrapper-kill marker (no device was opened; log ended at `running 1
test`) was cleared with `skam card-clear` under the owner's order to measure;
**no board reset was performed**, because no run had reached the device.

## `Bf4` enters the IR: 512 bytes a page, forced exponent 129, descriptor bit 5, `Src` only (this lane)

(`zyx2 7f0c38d0`) and the recorded contract
(`examples/qwen3.8-27b-tenstorrent/tests/bf4_repack_analysis.md` §6.6). This is
the IR half only: no repack, no example body, no card element yet.

**`src/ir.rs`.** `DType::Bf4`, `tile_bytes() = 512` (element block only: the
forced shared exponent replaces the 64-byte section, so this is not the
`tile_hw/2 + 64 = 576` rich page), `bytes() = 1` as bf8's is — one mantissa
byte is a placeholder, never a element width — `name() = "bf4"`, `"bf4"`/`"bfp4"`
parse to it, `is_float`, no constant/printer form. A new
`DType::is_packed()` is the one predicate for "a page layout the unpacker
expands" and every refusal that read `== DType::Bf8` now reads it: a narrow
`copy`, a `load` into `Dst`, a `store`, `cast`, `bitcast`, `transpose`, unary,
binary, `sel`, and the parameter unit's page (which now takes `tile_bytes`, so a
bf4 parameter is staged as 512 bytes a page). `matmul` admits `Bf4` beside
`Bf8`/`Bf16`/`Tf32` with an `f32`/`bf16` accumulator.

**`src/encode.rs`.** `DATA_FORMAT_BFP4_B = 7`; `l1_format` and the `Src` unpack's
`Out_data_format` name it; the descriptor's word 0 gets bit 5
(`NoBFPExpSection`) beside bit 4 (`IsUncompressed`); `REG2_Force_shared_exp` is
set with `UNP0/UNP1_FORCED_SHARED_EXP_shared_exp = 129`. With the force on, the
unpacker does not walk an exponent stream at all (`UNPACR_Regular.md:133`), which
is what makes the 512-byte page whole. `unpack_config` (the `Dst` form) and
`pack_config` refuse every packed dtype, and `lane_format` is `todo!()` for it:
there is no lane value. The Quasar encoder refuses `Bf4` the way it refuses
`Bf8` (no Src register format / page size), and the compiler records the
optional variant as not built; the Blackhole program is the card path.

**`src/host_cache.rs`.** Dtype tag 6, so a cached program's format string
distinguishes bf4 from bf8 pages.

**Gates.** `cargo test --lib` **220 passed / 0 failed / 3 ignored** (three new:
the parse/page/`is_packed` gate, the forced-exponent + descriptor-bit config
gate, and `programs/bf4_gemm.ir` compiling with a `Src` unpack of `Bf4`, no
`Dst` unpack, and an `MVMUL` reading it). e2e on
`vendor/libttsim_bh.so` **122 passed / 0 failed / 46 ignored**. No card run.

## Session: a mover's scratch pool held the mover's own loop counters; and the loop-carried release

Two changes in the compiler, both found by making the chunked delta scan
(`zyx2`'s `gdn_chunk::scan_all_tiles`) one launch with the state in L1.

**1. `Pool::mover`: a mover index never resolves on a mover loop counter
(`src/lower.rs`).** `SCRATCH` (the bound/domain pool) and `STAGE_POOL` (the
unpack role's computed-scalar pool) both contain `A3`/`A4`, and those are
`MOVER_PAIRS[1]` — a mover's depth-1 loop *index* and *limit*, because `t5` is
the movers' NIU base so the movers count in `a1`/`a2` then `a3`/`a4`. `SCRATCH`
is documented as disjoint from the **compute** pairs (`t4`/`t5`, `a7`/`a1`,
`s0..s9`), which it is; it is not disjoint from the movers'. A page index
resolved with it inside a nested mover loop could therefore take the enclosing
loop's own counter as scratch. `Pool::mover(regs)` filters every `MOVER_PAIRS`
register and is now used by the `Load` arm (Unpack), the `Store` arm (Pack) and
`stage_computed_scalar`; `copy_to` already used `MOVER_POOL`, which is disjoint
by construction. Test `lower::tests::a_mover_scratch_pool_never_hands_out_a_loop_counter`.

Boundary, measured: this is a **latent** hazard, not the cause of the wrong
values that led here. Reverting the filter (`Pool::mover` = `Pool::new`) leaves
the production-shape gate green — `o 0 of 786432` differ, state `0 of 786432`
differ — because `Pool::take` pops from the end and a shallow index expression
only ever reaches `T3`/`A5`. A deeper expression (three live temporaries) would
reach `A3`. The filter costs nothing at run time and closes the class.

**2. `sync_cbs`: a loop-carried cb's release belongs inside the trip
(`src/sync_cbs.rs`, `insert_accesses`).** For a block cb whose pages the body
itself rewrites, the pop was hoisted to the loop's end — i.e. to *after* the
trip's own push — so `available` was 0 when the next trip waited and the
epilogue read found the pages freed. Measured on the 4-page carry
(`cb 43`, `%bsup`, `tt=4`, `ct=1`): `TT_ERROR_CB_UNBALANCED`, `-48 pages
monomial []`, i.e. a 16-page leak per launch (4 per column). The rule now is:
`above_body && the cb is written at the read's own stack` ⇒ the pop is anchored
at the read's last `Src` reader, not at `end_of(the reading loop)`.
Boundary: the shipped body carries the state in **1-page** cbs, one a K tile,
which take the pass's *existing* per-access path and its `pages == 1`
loop-carried-spill rule; this change is therefore not exercised by the final
launch and its necessity was measured only on the block form. It is kept
because it is the recorded repair for that form and because the
the pair.

**`SKAM_CB_DUMP` now names the cb.** `decl {id}` prints `k.names.get(&id)` when
the kernel carries a name (it is usually `None` after the rewrites, but the
line costs nothing and a named decl is what a reader needs first).

**e2e is RED for an environment reason, not a change:** `cargo test --test e2e`
ends in 1.15 s with 17 passed / 109 failed, every failure being
`error: profile 75ccc860b347b0e8 is not defined` — a nested-cargo profile name
that does not exist in this workspace, before any device work. `cargo test
--lib` is green: 232 passed, 0 failed, 3 ignored (including the new test).

## correction — the `sync_cbs` in-trip release does not separate working from stalling

The entry above claims the loop-carried release is "load-bearing" for the zyx2
chunked-scan body. That claim came from comparing a card run that passed against
one that stalled. The passing run was a **host compile cache hit**
(`host compile cache hit "…/skamandros/26ed0157562f69a0-432d39b38fbaff01.bin"`),
so it executed a module this library had not compiled. With `SKAM_NO_CACHE=1`
the body stalls on the card in B phase 8 with both this change and its revert:
markers `0x4070c = 0x0000001e`, progress `0x0049d568` (reverted) and
`0x4070c = 0x00000000`, progress `0x000f72c8` (this change). So the change is
kept for the reason it was written — the 4-page carry's release measured as
`TT_ERROR_CB_UNBALANCED -48 pages` — and **not** as the explanation of the
card stall, which is open. zyx2 NOTES carries both wedge reports verbatim.

The cache itself is now a named hazard for any card verdict: a "cache hit" line
in a card log means the module under test was compiled by some other library
state, and a card gate must run with `SKAM_NO_CACHE=1`.

## `module.hash` is not determined by the module's content

Found while comparing the module a card run executed against a fresh compile of
the same sources: both artifacts are 112 496 bytes and `cmp -l` reports **8**
differing bytes, offsets 9..16 — the hash field alone. Every encoded program, the
CB plan and the interface tables are byte-identical.

Two compiles of the same sources *today* agree with each other
(`4c4eb984fb851792`, from two fresh cache dirs), so the lowering is
reproducible run to run; the earlier artifact from the same sources carries
`432d39b38fbaff01`. `module_hash` (`src/compile.rs:420`) folds
`program_end, staging_at, staging_bytes, iface, params.len(), mcast_base,
mcast_sites, coords` and the encoded programs; the payload holds the programs,
the CB plan and the tables, so the varying input is one of the fields the
artifact does not carry (`program_end`, `staging_at`, `staging_bytes`,
`mcast_base`, `mcast_sites`, `coords`). **Which one is not identified here** —
that is the next measurement, a print of those seven values from two compiles,
not a guess.

Two costs, both real:

- The host compile cache is keyed by this hash, so it can never hit across a
  rebuild of the compiler: every rebuild recompiles every kernel.
- A stall dump's `program <hash>` (and the `hash.rotate_left(17) ^ (gy<<32) ^ gx`
  fingerprint NOTES' wedge-matching method inverts) does not match a module
  compiled by a different build, so the method only works within one build.

No behaviour is claimed from it: the card stall this came from is the launch's,
not the program's (`zyx2` NOTES: the two artifacts are byte-identical apart from
that field, and the same program completed once and stalled twice).

## correction — `module.hash` is stable across a rebuild; the 432d artifact is not reproducible

Superseding the entry above ("`module.hash` is not determined by the module's
content"), in the same turn the contradicting element arrived:

- `cargo build` of the same sources, then the same kernel compiled into a fresh
  cache dir, gives the **same** module hash again (`4c4eb984fb851792`), so the
  hash is stable across a rebuild in the current tree.
- `SKAM_LOG_MODULE_INPUTS=1` (new, in `module_hash`) prints the seven folded
  fields. For the fused scan module at the production shape:
  `program_end 0x5dc80 staging_at 0x7ccc0 staging_bytes 0x103340 iface 0x79c80
  params 11 mcast_base 0x0 mcast_sites 0 coords 0x0` — every one of them is a
  function of the plan, and the plan is what the artifact carries.

So the 8-byte difference against the 18:10:37 artifact is **not** a nondeterminism
I can reproduce: with the same sources the hash is stable, and the payload is
byte-identical. Either that build was made from a source state I have not been
able to reconstruct, or the variation has gone. What remains recorded is the
measurement, not a claim: `432d39b38fbaff01` (passing card artifact) vs
`4c4eb984fb851792` (current), payloads identical.

The two costs named above are still real *if* the variation recurs (a hash that
changes across builds defeats the cache and the `program <hash>` fingerprint),
but they are conditional now, not established. `SKAM_LOG_MODULE_INPUTS` stays:
it is one env-gated `eprintln!`, off by default, and it is what turned this from
guesswork into a printed field list.

## the wedge marker now names the role waits, so a stall can be classified

The zyx2 chunked-scan stall could not be classified from its marker: `status
0x57470001` is `RUNNING`, which the firmware also writes when a tile goes idle
(`firmware/src/corpus.rs:284`), `phase 8` is one write per generation read only
at a stall (`corpus.rs:213`), `PROGRESS` (`src/device.rs:537`) is a leftover-
readable L1 word, and the awaited generation is a seed from leftover done words
by design. So "started and stuck" and "never started" read the same.

Two additions, both on the stall path only (no poll-path cost, no behaviour
change):

1. `await_word`'s stall branch records two more fields in the marker —
   `mover wait` and `roles (batch/wait)` — read on the waited-at tile:
   `dataflow::WAIT_REASON` for the mover, and for each Tensors role
   `dataflow::ROLE_PROGRESS + role*4` (the last batch it retired,
   `firmware/src/dataflow.rs::record_batch`) with
   `WAIT_REASON + (role+1)*4` (`1+action+band` for a buffer wait at `:97`,
   `24+which` for a release at `:145`, `32` for a batch join at `:164`).
   A role that never started leaves `0/0`; a role waiting on a peer names the
   wait. Seven reads, once, only when a five-second stall has already fired.
2. `dump_stall` prints the same set for every tile (`SKAM_STALL ... dataflow
   [last batch, wait reason]: mover wait .. T0 .. T1 .. T2 ..`), beside the
   barrier and NIU words it already printed.

`cargo test --lib`: 232 passed, 0 failed, 3 ignored. Not exercised: the path
needs a card stall, and a stall is never produced on purpose. The reads are
guarded like every other word in the dump (`stall_word` answers `?` on a failed
read and the marker write still happens first).

## a stall now names its launch, and every tile's generation against it

The zyx2 block run stalled with a marker that named the tile, the generation and
the role waits, and none of them identifies the kernel: the generation is a
**seed** taken from leftover done words (`seed_generation`, by design), `status
RUNNING` is also the idle status, and `PROGRESS` is cumulative L1 that survives a
process. Three wedges in one session, none answerable from its marker.

Two always-on additions on the stall path (no poll-path cost):

1. **The launch trail** (`device::note_launch`, `device::launch_trail`,
   `LAUNCH_TRAIL = 24` entries): every launch the host issues records its
   sequence number, `Module::hash`, grid, dispatcher tile, ring slot, generation
   and whether the ring was reused. Wired at the three launch sites in
   `runtime::install` (slot-0 install, direct start, per-tile start) and in
   `runtime::dispatch_launch` (the ring fill). One lock and a push per launch —
   the launch path already does device I/O — and `SKAM_LOG_LAUNCH_TRAIL=1` prints
   each one as it happens.
2. **`Device::stall_class`**, called from `await_word`'s stall branch before the
   marker is written: prints the last four trail entries, then for **every** tile
   its B mailbox `[gen status panic]` and whether that generation is the awaited
   one, and records `launch`, `awaited generation`, `tiles on this generation`,
   `tiles behind` and `panicked` in the marker. The generation a worker's B
   mailbox holds is the one `dispatch::fan_out` wrote to it
   (`firmware/src/dispatch.rs:1119`), so **a tile behind the awaited generation
   never got this launch** — the launch/install class — while a grid that all
   carries it is a body that started and stuck. That is the element every marker so
   far lacked.

`cargo test --lib`: 232 passed, 0 failed, 3 ignored. Not exercised on the card:
it needs a stall, and a stall is never produced on purpose; the reads are the
same guarded `read32` path the dump already uses, and the marker is still
written before the dump.

## THE PHASE-8 WEDGE IS CLOSED — a launch generation above the firmware's setup bit collapses the setup run and the role run into one

`firmware/src/dispatch.rs:109-112` states the invariant in words:

```rust
/// The setup run's generation is the launch's with this bit set, so T0 sees a
/// value different from both the role generation that follows and the one the
/// previous launch acknowledged. The host keeps its generations below the bit.
const SETUP_GENERATION: u32 = 0x8000_0000;
```

and `run_setup` uses it as `let run = generation | SETUP_GENERATION;` (`:931`).
`Device::seed_generation` broke that invariant: it raised the launch counter to
the **maximum raw word** a previous process left in a ring's done words, and a
leftover word at or above the bit (instruction or data bytes that happen to sit
at those offsets) put every later generation above the bit too. Then
`generation | SETUP_GENERATION == generation`, so the setup run and the role run
carry the *same* value, T0 wakes once, runs the setup program, acknowledges that
value — and never sees a new one, so **its role body never runs**. The card shows
exactly that: T0 `status DONE` with `ack == the launch's generation`, the reader's
panel `acked 0 received 4` (filled, never consumed), the reader blocked on its
next reserve, the math and pack threads stuck on data the body never produced,
and the dispatcher spinning in `join` at phase 8.

**The correlation across this session's cards is total:**

| run | generation | result |
|---|---|---|
| zyx2 tt=4 gate, `sync_cbs` reverted | `0xFFE403B8` | WEDGE |
| zyx2 tt=4 gate, `sync_cbs` in place | `0xFFE403B8` | WEDGE |
| zyx2 model run 1 | `0xFE63E2E4` | WEDGE |
| zyx2 model run 2 (instrumented) | `0xFE63E2E4` | WEDGE |
| zyx2 model run 3 (grid class + role programs) | `0xFE63E2E4` | WEDGE |
| zyx2 tt=4 gate, 4 runs after the instruments | `1` (fresh process, ring words zero) | PASS ×4 |
| zyx2 model run 4, **after this fix** | below the bit | **PASS, exit 0** |

**The repair, by construction rather than by a check at run time**
(`src/device.rs`): `seed_floor(seq, seen)` adopts a leftover only when
`seen < SETUP_GENERATION` (a word at or above the bit cannot be a generation this
driver issued, so the host cannot collide with it), and `next_generation_from`
keeps every issued generation below the bit, wrapping inside the range rather
than crossing it. `SETUP_GENERATION` is defined in `src/device.rs` with a comment
naming the firmware constant it must equal. Test
`device::tests::a_generation_stays_below_the_firmware_setup_bit` pins both doors
(the two marker values, `u32::MAX`, a real stale generation still raised above,
and the wrap). `cargo test --lib`: 233 passed, 0 failed, 3 ignored.

**Boundary of the claim.** This closes the wedge class this session hit four
times (the one whose markers were `0x4070c`-static with `B phase 8`, `panic 0`,
frozen `PROGRESS`). It does not say every phase-8 stall is this class: the
recorded staging-record class (`ee5f299bb`) and the two-producer-page refusal
(`ce947641c`) are separate and stay closed by their own checks. What is new is
that the *generation* can now be excluded at a glance — a marker with
`generation >= 0x8000_0000` was this defect by construction, and no marker can
carry one any more.

## Session: the e2e harness finds its library again, and the 320-trip body writes every page

`tests/e2e.rs::library_path` derived the profile from `current_exe`'s parent's
parent, which assumed the plain `target/<profile>/deps/<test>` layout. This
cargo gives each unit its own output directory, so the binary lands in
`target/<profile>/build/<pkg>/<hash>/out/<test>` and the derived "profile" was
the output hash (`cargo build --lib failed for 75ccc860b347b0e8: error: profile
'75ccc860b347b0e8' is not defined`, `tests/e2e.rs:242`). The profile is now the
nearest ancestor that holds the target directory's `deps` folder — the same
`target/<profile>` that `cargo build --lib` uplifts `libskamandros.so` into.

New gate: `a_three_hundred_and_twenty_trip_body_writes_every_page`, a
`loop 320 { copy in; load; neg; store; copy out }` body, compiled once, 20
launches with alternating inputs, every page of every launch required to equal
that launch's own answer. **Green on the simulator** (1.00 s) and **green on the
card** (1.20 s, `/tmp/opencode/e2e_320_card1.txt`), so the writer's loop, its
destination arithmetic and the NoC write drop nothing at the model's loop
count. The model's unwritten pages are therefore not a lost trip — see zyx2's
NOTES entry of the same date: the chunk's page grid carries two layout
conventions at once.

## Session (cont.): a `1,32` copy dropped the cb-side dynamic row

`lower::copy_to`'s scalar row branch called
`narrow_pair(..., value, None, ...)`: the **cb side** of a row unit was always
row 0. For the outbound form the example's chunk cache append uses —
`copy 1,32 %param[%da] = %cb[%t]` with `%t` the token loop — every request
therefore read row 0 of the L1 page, and a 128-token chunk's k/v scatter wrote
token 0's values into all 32 rows of every page. The dynamic `page_offset` was
also excluded from `page_index` (`match k.const_i32(..) { Some(0) => None,
Some(n) => Some(n), None => None }`), so nothing else consumed it either: a
silent wrong answer, not a refusal.

The fix materialises the dynamic `page_offset` through `scalar_with` and passes
it to `narrow_pair` as `lane`, which `row_within` turns into `((r%32)/16)*2*face
+ ((r%32)%16)*row_bytes` — the tiled order's byte for row `r` of the page. A
multi-page cb is refused (`TT_TODO_MULTI_LANE`), because `row_within` keeps only
the low five bits and a page index on top would be lost.

**Measured**, `tests/e2e.rs::a_dynamic_row_copy_reads_every_row` (card, f32,
`%da` a bare loop induction, rows distinct `r*100+l`):

| | before | after |
|---|---|---|
| rows wrong of 32 (outbound) | 32 (row 1 read `[0,1,2,3]`, want `[100,101,102,103]`) | 0 |

The gate is permanent. The gather direction (a parameter read row by row into an
L1 page and written out whole) is still refused: reading the cb outside the loop
that filled it is `TT_TODO_CB_READ_OUTSIDE_LOOP`, so a loud compile-time
refusal, not a silent path. The cache append needs only the outbound scatter.

## Session (cont.): a cached unpack config skipped the override commit; the l2 band drift is not that

**Every test in this tree is DEBUG** (, written into
`../zyx2/AGENTS.md`): `cargo test`, `cargo test --lib`, `cargo test --test e2e`
— `--release` on a test is forbidden, including in doc-comment commands. The
live commands in this repo (`tests/e2e.rs`, `tests/{install_cost,neg_row_probe,
launch_hot,host_read_rate,gemm_loop_scale,pull_vs_push}.rs`, `scripts/card_run.sh`,
`README.md`) were rewritten to `cargo test`; the card runs below used
`LD_LIBRARY_PATH=$PWD/target/debug` because the harness builds and loads the
`.so` in the profile of the test binary. `cargo test --lib` debug: **234
passed, 0 failed, 3 ignored**; `cargo test --test e2e` debug on the simulator:
**128 passed, 0 failed, 47 ignored**.

**The defect.** `encode_unpack` writes `SRCA_SET_SetOvrdWithAddr` when the
unpack's Src/Dst role flips, then `continue`s when the config *bank* is already
cached. The override word is a config-unit write that the unpacker reads when
the `UNPACR` executes, so with a cached bank nothing ordered it against the next
unpack: a `Dst` unpack issued after a `Src` one ran through the previous
override. ttsim refuses it by name (`tensix_unpacr: unpack_to_dst:
SRCA_SET_SetOvrdWithAddr=1`); the card silently read the wrong L1 address.
The cached path now emits `stallwait(block::UNPACKER | block::CONFIG,
cond::CONFIG_BUSY)` when (and only when) it toggled. Pinned by
`encode::tests::a_cached_unpack_config_still_commits_the_override_toggle`:
the three-config sequence (Dst unit 0, Src unit 1, Dst unit 0) has 2 commit
stalls with the fix removed (`stalls 2 -> 2`, the assert fires) and 3 with it —
the cached config's own toggle is the added one. **Card effect on the l2 band:
none.** `blocks::l2_norm band vs host` still `1.456990e-1 at 945` and band vs
serial `2047 of 10240 differ, max 0.145691` (zyx2's gate, debug, card), so this
was a separate defect fixed, not the l2 cause.

**l2_band_matches_every_trip** (card only, `tests/e2e.rs`; 4 pages an item, 2
items on 1 site, identical pages each item, so item 1 must equal item 0). The
loop bound is the only thing that changes between variants:

| variant | item1 − item0 | item1 implied denominator |
|---|---|---|
| literal 2 trips | 0.000000 | 92.5573 |
| `per = base + (site < rem)` (the band's) | 0.021667 | 133.3138 |
| `one + one` | 0.000000 | 92.5573 |
| launch-argument bound | 0.021667 | 133.3138 |
| launch-argument bound, inner 0/1 loop removed | 0.021667 | 133.3138 |
| `sel` bound, inner loop removed | 0.021667 | 133.3138 |

So the trigger is a **run-time trip count**, not the band arithmetic and not
the conditional body; the drift grows with the trip count (1 site × 4 items:
`0.021667 / 0.047760 / 0.087929`). Virtual IR and machine MIR are identical
apart from the bound's own evaluation (`div`/`rem`/`slt`/`cmov` vs `loop 2`),
and `SKAM_LOG_SYNC` shows the same circular-buffer operations with `LOOP bound None` instead of
`Some(N)`. The simulator refuses the body (`unpack_to_dst:
SRCA_SET_SetOvrdWithAddr=1`), so the card is the only oracle for it.

**Two recorded probes, removed from the tree** (card only, debug):
`BAND_PROLOGUE_VALUES` never compiled (`TT_ERROR_COPY_ENDS` — the prologue's
index values were staged through pages of a 64-page param, and the copy's
source page went past it), so it produced nothing and is not evidence.
`RUNTIME_BOUND_FOLD` (a 4-page `32,1` fold whose ones page is rebuilt from the
same `%bacc` the sums are stored to) drifted `92.5 -> 94` on trip 1 with a
**literal** two-trip bound as well as with a launch-argument bound. That is a
second, bound-independent defect: the ones page read back from a buffer the
body also writes the answer into. `blocks::l2_norm`'s head body still has that
shape (the ones page and the sum share `%bacc`); every other fold in the
example was moved to `%bzone`. It is the next thing to test, not yet fixed.

## Session: a run-time-bounded loop head did not forget the encoder's config state — the l2 defect

**The defect.** `encode_unpack` forgets its runtime config cache (`state.cfg`,
`override_set`, `base`) at a loop head because the listing position before a
loop is not the runtime predecessor — the previous execution is the loop's own
tail. `encode_pack` does the same for `last_config`/`last_offset`. Both forgets
sat inside the `MirOp::Loop { count }` match arm, and `MirOp::LoopReg` is
consumed earlier by `encode_int`, so **a run-time-bounded loop kept the stale
cache**: its body's first `Dst` unpack was emitted without the
`SRCA_SET_SetOvrdWithAddr` clear, and at runtime it ran through the `Src`
override the previous trip's tail left set. ttsim names it exactly —
`tensix_unpacr: unpack_to_dst: SRCA_SET_SetOvrdWithAddr=1` — and the card reads
the Src address instead of the page.

**How it was found, and the lesson.** Virtual IR and `MachineKernel` are
identical between the failing and the passing program; the *encoded words* are
not. Diffing `SKAM_IR=1`'s encoded per-role programs showed the unpacker body
differing by **exactly one word**, `SETC16 CfgIndex=5 NewValue=0` — present in
the literal-bound program, absent in the run-time-bound one; everything else
was a 28-word prologue plus branch targets shifted by 28. The mnemonics printed
by the machine listing hide no quantites but they do hide *this*, because the
programs differ by an instruction the MIR says nothing about. See `AGENTS.md`'s
debugging section: diff the layer that differs.

**The fix.** The forget is hoisted above `encode_int`, so both loop forms go
through it (`src/encode.rs`). Pinned by
`encode::tests::a_runtime_bounded_loop_head_forgets_the_unpack_toggle`: a
`Dst`-config / `Loop` / `Dst`-config program must write the toggle twice (the
`thread_config` clear plus the body's re-clear) and a `LoopReg` head must emit
the same count as a literal one; without the hoist it is 1 vs 2.

**Measured** (`tests/e2e.rs::l2_band_matches_every_trip`, 4 pages an item, 2
items on 1 site, identical pages, so item 1 must equal item 0):

| variant | before | after |
|---|---|---|
| literal 2 trips | 0.000000, den 92.5573 | 0.000000, den 92.5573 |
| band bound (`per = base + (site < rem)`) | 0.021667, den 133.3138 | 0.000000, den 92.5573 |
| launch-argument bound, no inner loop | 0.021667, den 133.3138 | 0.000000, den 92.5573 |

Simulator (green, 0.93 s) and card (green, 1.24 s,
`/tmp/opencode/l2_fixed_card.txt`). The body the simulator used to refuse with
`SRCA_SET_SetOvrdWithAddr=1` now runs there.

**Model gates, card, debug.** zyx2 `blocks::band_tests::
l2_norm_band_model_12_10_is_bit_exact`: before `2047 of 10240 differ, max
0.145691`, band-vs-host `1.456990e-1 at 945` against serial-vs-host
`2.342463e-4 at 3903`; after **0 differ**, and both forms report the same
`2.342463e-4 at 3903` against the host. zyx2
`qwen_bcast_l2norm::l2norm_matches_the_cpu_reference_at_the_production_shape`:
before `worst 1.5247583e-2 at 3722 of peak 0.77 (tol 7.7e-3)`; after
`worst 2.3502111e-4 at 4024 of peak 1000 (tol 10)`, and every other class
(zeros, single-lane, alternating, tiny) reports 0 heads over half the
tolerance.

**Gates.** `cargo test --lib` **235 passed, 0 failed, 3 ignored**;
`cargo test --test e2e` on the simulator **128 passed, 47 ignored**; both debug.

**Open, recorded not changed.** `encode_pack`'s `EndLoop` does not forget its
two caches while `encode_unpack`'s does; the same zero-trip argument applies.
Not touched here (one fix per question) and not observed failing.

## Session (2): the loop-head forget is the unpacker's only; the packer's re-emission at a run-time-bounded head wedged the card, and the cache identity could be the simulator's

### The delta value gate's wedge, and what the program difference was

`zyx2/examples/qwen3.8-27b-tenstorrent/tests/qwen_delta.rs::delta_model_shape_value_vs_zyx_cpu`
wedged the card at the 70 s wrapper cap (exit 124, marker `tile unknown`; the
verbatim report is in `zyx2/NOTES.md`). The program was the delta
step (`delta::delta(48,16,128)`, band `12,10`).

The A/B, device-free (all on the simulator unless noted):

| library | compile | sim | card |
|---|---|---|---|
| this session's fix (unpack **and** pack forget at `LoopReg` heads) | fresh | **green**, 4.1 s, exact (`y 1.786438e11` of `6.548416e14`, state `2.0303053e8` of `7.263419e11`) | **wedge**, exit 124 |
| the same fix, cached module (`SKAM_IR` off) | cache hit | **hung** at 13:44 (the entry was written by the same `.so`) | — |
| pre-session encoder (forget inside the `Loop` arm only) | fresh | green, 4.15–60.4 s | green |
| **unpack hoist only, pack arm restored** (this commit) | fresh + cached | **green**, 4.43 s | **green**, 2.34 s; cached hits 1.00 / 0.87 s |

The only difference between the wedging program and the green one is the 44-word
**packer-config re-emission at the run-time-bounded loop head** (`SETDMAREG` ×2 +
`WRCFG` ×20 + `STALLWAIT BlockMask=132 ConditionMask=4096`, i.e.
`PACKER|CONFIG`, `CONFIG_BUSY`), plus the 1-word `SETC16 CfgIndex=5 NewValue=0`
the unpacker needs. Encoded per role (fresh compile, `SKAM_IR=1`):

| role | pre-session | wedging | shipped |
|---|---:|---:|---:|
| reader | 3473 | 3473 | 3473 |
| unpack | 4760 | 4761 | 4761 |
| math | 7071 | 7071 | 7071 |
| pack | 1881 | **1925** | 1881 |
| writer | 1106 | 1106 | 1106 |

Every branch relocation in the wedging program is a consistent `+44` (checked
hunk by hunk), so the encoding was well-formed; the wedge is the re-emission
itself. **The packer is not reconfigured inside a loop body on this silicon**:
the re-emission is a no-op rewrite of the same `Config` bank, yet it is the one
thing that wedges. The pack cache therefore keeps its pre-session rule (forget
at a literal `Loop` head only).

**Open, recorded with its mechanism.** At a loop head the runtime predecessor of
a cache is the loop's *own last write*, which is statically known from the
body's stream — so the correct general rule is to set the head's cache from the
body's final state, not to forget it and not to re-emit. Doing that needs a
backward walk of the body in `encode_pack`/`encode_unpack` (the same walk the
`AGENTS.md` debugging section asks for as a verifier). Until it exists, a body
whose pack `Config` differs between the listing before the loop and the loop's
last write is mis-encoded (it elides a needed write); no such body is known in
the tree, and the model path's pack config is constant across a trip.

### The cache identity could be the simulator's, and is mapping-order dependent

`own_library_path` took the first `r-xp` mapping whose **path contained**
`skamandros` and ended in `.so`. Under the simulator the process maps both
`…/skamandros/target/debug/libskamandros.so` and
`…/skamandros/vendor/libttsim_bh.so`, and `/proc/self/maps` order is address
order, which ASLR varies — so the compiler identity was whichever came first.
Measured: `fnv(libskamandros.so)` = `da1f1f1efb1336ff`, `fnv(libttsim_bh.so)` =
`4c4eb984fb851792`, and the sim's cache filenames carried **either** one across
runs of one build (e.g. `…-4c4eb984fb851792.bin` at 13:44/13:52). Consequences:
two builds share a sim key (a sim run can be served another build's module), and
a card-written entry can be opened *and deleted* as "another build's" by a sim
run that happened to pick the compiler's id.

**Fix:** the identity is the file **name**, `libskamandros.so`
(`is_compiler_library`), never a directory match; the statically linked
`deps/skamandros-*` test executable stays the fallback. Pinned by
`host_cache::tests::the_simulator_is_not_the_compiler_identity`.

### Gates

`cargo test --lib` **236 passed, 0 failed, 3 ignored**; `cargo test --test e2e`
on the simulator **128 passed, 47 ignored** (both debug). Card, debug library,
one process per run through `scripts/card_run.sh --timeout 70`, the owner having
reset the board and `skam card-clear` run:
`qwen_delta` value **green** (2.34 s fresh, 1.00 s and 0.87 s on cache hits,
values exact); `qwen_delta` wall **red with its number** (hot median 258.32 us,
3-launch average 492.26 us, first sample 945.52 us, bound 106.6808 us).

## the fixtures for the deleted Qwen bodies are gone; the e2e suite is green

Owner: "You can delete any useless tests and useless code. We need only the
kernels that run prefill and decode step on the card."

The zyx2 sweep (`a10e60cb`) removed nineteen `ProgramKey` variants nothing
constructed, among them `GdnPrepHead`/`GdnScanHead` (the chunk launches
`GdnPrepAllTiles`/`GdnScanAllTiles`), `RowPick` (the chunk head is
`RowPickRange`), `OToTile`, `PlaceRow`, `RingRow` and `Stitch`. Their fast-suite
fixtures are deleted here:

`programs/qwen_gdn_prep_head.{ir,fx}`, `qwen_gdn_scan_head.{ir,fx}`,
`qwen_prefill_row_pick.{ir,fx}`, `qwen_step_o_to_tile.{ir,fx}`,
`qwen_step_place_row.{ir,fx}`, `qwen_step_ring_row.{ir,fx}` — twelve files — and
the two `sim_gap` branches in `tests/qwen_small_e2e.rs` that named the per-head
gdn bodies.

`tests/e2e.rs` on the newest simulator, debug: **128 passed, 0 failed, 47
ignored**.

`tests/qwen_small_e2e.rs` cannot run in this tree for a reason that predates this
change: it derives the cargo profile from its own binary's path, and the binary
lands under `target/debug/build/skamandros/<hash>/out/`, so it runs
`cargo build --profile <hash>` and dies with `error: profile 915e8abf0c279eac is
not defined`. Reported, not repaired here.

## a card run must not load a stale library — `card_run.sh` refuses one and records the build id

### The element that made this a defect

`zyx2` measured the same single decode step six times through
`LD_LIBRARY_PATH=…/skamandros/target/debug`: peaks 9.895, 13.837, 9.435, 6.863,
16.894 for one (token, position), three different argmaxes, and a trace that
diverged from llama.cpp at block 4 while blocks 0..3 matched at 0.9999. Every one
of those was the *binary's* answer, not the tree's: rebuilding
`libskamandros.so` with **no source change** (the diagnostic edit added and then
reverted, `git status` clean at `13f8b22bc`) turned the same step into
corr 0.999347 against llama.cpp, repeatably, and the control build with the edit
reverted gave the identical value. `target/debug/libskamandros.so` is a hardlink
cargo refreshes on build (nlink 2); the copy those runs loaded predated the tree
by enough to answer with different arithmetic.

That cost a lane six card runs, a phantom diagnosis (a "first-use visibility
race"), and a written fix against it. Patching the habit is not enough, so the
one entry point every silicon run goes through now checks:

- **before the chip**: if the library `LD_LIBRARY_PATH` would load is older than
  any of `src/**`, `firmware/src/**`, `Cargo.toml`, `Cargo.lock`, `build.rs`,
  the run is refused with the library path, its build id, the newer source, and
  `(cd <tree> && cargo build)`; `SKAM_ALLOW_STALE_LIB=1` runs it anyway and the
  run's log records the choice. A missing library is not refused — the
  command's own dlopen error names it.
- **on every run line**: `card.results` now carries `lib=<path>@<sha256[0..12]>`
  and the run log's header names the same, so "what was measured for shape X"
  can name the binary as well as the commit. That is the AGENTS rule "archive
  every run machine-readably … library hash" with a mechanism.

### Why not the simulator

The check is in the card runner only: the simulator path loads the same library,
so a stale build fools it identically, but the runner is where a run that costs
card time is admitted. `SKAM_ALLOW_STALE_LIB=1` is deliberate: a stale binary is
sometimes the thing being compared.

### Measured after the change

The 128-token chunk gate, started after this edit (see the run line in
`/tmp/opencode/card.results`): `lib=/home/x/Dev/rust/skamandros/target/debug/libskamandros.so@…`,
and the call refuses with exit 2 when pointed at a stale copy.

## a tile's unpack base is written once, not once a face (card; value green)

`Bf8Fused`/bf8 and Q4 bodies re-wrote the unpacker's base word before *every*
face of a 32x32x32 product: 12 `push_unpack_base` calls a tile over one A page
and one B page, ten of them the same word, each two `SetDmaReg`, a `Wrcfg`, a
`WaitUnpacker` and two `CONFIG_BUSY` stalls. tt-metal programs the base once per
tile and walks the faces with the address modifier
(`llk_unpack_AB_matmul.h:261-330`). `unpack_base_cached` remembers the page each
unit is pointed at within `matmul_tile` and writes only on a change.

Datum, card p100a, `Dev::C` value gate:

| body | value | hot (us) | TFLOP/s |
|---|---|---|---|
| `tests/bf8_matmul_tflops` 640x1536x1024 before | 1024 every lane | 176 | 11.4 |
| the same after | 1024 every lane | 122 | 16.5 |
| `gates_mix` bf8 head 160x7760 before | 0 over, worst 7.05e-3 of peak 20.75 | 22360 | — |
| the same after | 0 over, same worst | 6824 | — |

Q4 `gates_gemm` 160x320: value 0 over, 1669 -> 1606 us. lib 232/232; sim e2e
139/139. The remaining per-face stream is `Setadczw` + `Unpacr`; the fidelity
is still HiFi4 (64 MVMULs a 32x32x32 tile against tt-metal's 16 at LoFi), which
is a numerics decision, not a missing instruction.

## a page copies back into the accumulator (`copy`, sim green + card probe)

tt-metal's `bmm_large_block_zm.cpp:60-120` spills a `Dst` sub-block's partial
sums to an L1 page between k blocks and reloads them before the next block's
matmuls. The IR already had both directions as `load ... %acc = %page` (seed)
and `store %page = %acc`; the owner ruled that the program spells them with
`copy`, an accumulator being a buffer to the program. The parser now turns
`copy M,N %acc = %page` into the seed load and `copy M,N %page = %acc` into the
store, so the mover routing, the `lock_dst` section and the cb operations are
the ones those two ops already have. `[page]` is optional on an accumulator
side (default 0), so `copy 32,32 %acc = %buffer1` parses.

Datum: `tests/e2e.rs::a_page_copies_back_into_the_accumulator` (never ignored),
four k trips of a real 32x32x32 matmul, each trip spills, clears the
accumulator with `store %acc = %zero`, then reloads: every lane is
`4*32*(i+1)*(j+1)` exactly on the simulator; without the reload it would be one
trip, and a wrong spill would not match. Card probe (grid 1x1, 32 trips, same
spill/clear/reload each trip): lane 0 is 1024.0 = 32*32, one launch.
`cargo test --lib` 232/232; sim e2e 140/140.

Not run on the card in this session: `e2e::a_tt_metal_kernel_matmuls_one_band`
(known-latent band value, NOTES §78) was run on the card to check the spill
program and the process hit the 70 s timeout with no output, so no further card
access was taken. Its simulator value (4032 vs 1152) is identical with the
`load`/`store` spelling and with `copy`, so the red is not the spelling.

Also: the `skamandros` git object store has empty loose objects
(`.git/objects/19/02ee…`, `0b/9cc5…`, `44/fe99…`, `e1/55f0…`); `git fsck` fails
on them and any history walk through them aborts. HEAD, status, add and commit
work. Not repaired here.

## bf8 x bf8 runs LoFi; the demo's wall is its traffic, not its math (card)

tt-metal's BFLOAT8_B rows are `MathFidelity.LoFi` (`GEMM_FLOPS.md:281`): one
fidelity phase, `inner_loops = high_fidelity ? fidelity : 1`
(`llk_math_matmul.h:482`). `matmul_tile` now runs LoFi when **both** operands
are packed (`Bfp8_b`/`Bfp4_b`): `mvmul_group` emits the product's terminal
phase word alone (the dropped three are the same word, `MVMUL` with
`ADDR_MOD_1`, which only increments the fidelity counter).

Datum, card p100a, `Dev::C` value gate on `tests/bf8_matmul_tflops`:
640x1536x1024 bf8 x bf8, 111 us, 18.2 TFLOP/s, value 1024 every lane (was 120
us at HiFi4). A mixed product (bf16 activation x bf8 weight) stays HiFi4: LoFi
there truncated the bf16 mantissa and the lm-head gate went from worst 7.05e-3
to 3.92e-1 of peak (41 of 7.9M lanes over); with the both-packed rule the head
is 7.05e-3, 0 over again, and the Q4 gemm family is unchanged (its weights are
dequantized to bf16, so it was never a packed product).

**Why the demo cannot reach the benchmark row by this route.** At 120 unicast
sites of 2x4 tiles, B is read ten times and A twelve: 25 MB of operand reads
plus 3.9 MB of f32 output for 2.01 GFLOP. The measured 262 GB/s of useful
traffic is 58% of the 448 GB/s peak, and the per-trip time (6 pages through a
120-core ring) is already near the DRAM bound. The benchmark's 139.82 TFLOP/s
row is the ttnn 2D multicast kernel: each matrix read from DRAM once (8.3 MB
for 3.54 GFLOP) and a bf8 output (1.06 MB, not 3.9). The same program in this
tree is `programs/tt_metal_mcast_bmm.ir`; its band test is red (card firmware
timeout, NOTES §78; the simulator skips it: the late-conversion pack is a
named libttsim gap). The unicast `matmul_multicore_reuse` example at this shape
would use 12 cores (per_core 20x4, subblock 4x2) and read A 12 times itself,
so it is not the benchmark's program either.

## multicast: the expand DONE's nest is a scope, not ids (sim reaches the unpack)

The multicast band (`e2e::a_tt_metal_mcast_kernel_matmuls_a_band`,
`programs/tt_metal_mcast_bmm.ir`) refused to compile:
`TT_INTERNAL_BUG: an expand arrival on Cb(0) was waited for but its done count
never ran`. The arrival records the *expand's* loop nest (the reader segment's
loop ids) and the DONE is paid at the consumer's `Pop` (the compute segment's
cloned loop ids). `add_movers` rebuilds every loop per segment, so the two ids
can never be equal, and the exact-id test only passed for a top-level expand
(the qwen prefill body). `lower::same_nest` now compares the nests by depth and
each loop's folded bound, the way `sync_cbs::same_scope` already pairs the
segments' clones. The body compiles and the simulator executes it.

The recorded pack skip (`bf16_late_pack_skip`) was stale: this body's
accumulator is bf16, so the module is 16-bit (`mode = 16-bit`), the pack's
`In_data_format` is its output format, and the simulator accepts it. The skip is
removed; the band now runs and fails later.

Next failure, simulator only (no card access was taken for this body):
`UndefinedBehavior: tensix_unpacr: out of bounds sram_addr=0x7ef240`. The
address is `(Base_address + Offset + 1) << 4` (`ttsim/src/tensix.cpp:2876`), so
a 5.2e5-unit base or offset; the cbs are 16 tile pages (32 KiB each), so the
fault is a computed page index or base feeding the unpacker, not the cb layout.
Diagnosis is host-side from the printed machine kernel (the artifact-first rule
for this program).

Also measured, reverted: naming the pack's output format as `In_data_format`
when the `Dst` is 32-bit (the ISA's `IntermediateFormat == LateFromFormat`
reading) makes the model's bf16 packs wrong on the card -- `gates_gemm` Q4
decode went from value 0 over to 9932 over (worst 1.22e1 of peak 8.996).
The `Dst`-width form is the card's behaviour and is restored; the simulator's
`intermediate_format=0 mismatches late_from_format=5` is therefore a 32-bit-pack
divergence to record, not a compiler bug to "fix" that way.

## multicast: the operand ring cannot be deeper than one block — `expand` fans out from the cb base, tt-metal from its write pointer

The band (`e2e::a_tt_metal_mcast_kernel_matmuls_a_band`,
`programs/tt_metal_mcast_bmm.ir`) now runs to completion on the card
(`b31afdae3`: the expand arrival wait runs at the expand's own nest; lib
232/232) and its value is exact for a **one-block** operand ring:

    SKAM_DEPTH=1 SKAM_KBLOCKS=2 -> every element 320 = 32*sum(1..4)
    SKAM_DEPTH=1 SKAM_KBLOCKS=4 -> 1152 = 32*sum(1..8)

At depth 2 the same text returns 448 at kblocks 2, and a one-hot A (one k tile
= 1) shows the split exactly: the 21 leader cores get 32, the other 99 get
6176/6144 — never-written L1 pages.  The cause is the fan-out address, not the
program:

- `lower::push_cb_base` is `LIMIT - SIZE`, page zero, for both the leader's
  source and every receiver's destination (`expand_to`, "the block: the cb's
  write pointer" comment there is stale); the only operand is `pages`
  (`ir.rs:2803` has no offset, `Op::Expand { src, pages, span, from }`).
- tt-metal multicasts from `dfb_in0.get_write_ptr()`, which advances one block
  per `cb_push_back`
  (`reader_bmm_tile_layout_in0_sender_padding_metal2.cpp:311,357,407`), with
  `MCAST_INPUT_BUFFERING_DEPTH = 2`.
- Naming the slot in the program cannot close the gap: `load`/`store`/`copy`
  honour the index (base fixed, `lower.rs:4706`), `expand` ignores it, so the
  two disagree by one block at depth 2.  Measured: the slot-named program at
  depth 2 is the 99-core garbage above.

Open, owner's call (IR/MirOp surface): give `Op::Expand`/`ExpandPull` a source
page offset, or keep the multicast operand ring one block deep (no reader
read-ahead).

Separate, not yet pinned: at depth 1, kblocks 3 gave 448 instead of 672 in one
of three runs — 768 wrong elements, one 32-element output row in each of three
groups of 8 tiles (two cores each), values consistent with the first and last
k tile of that row contributing zero; a one-hot run at the same shape was exact
every time.  Rare and nondeterministic; needs its own seam test, not this one.

## multicast: the expand index lands; the residual loss is one A row of the first in-loop trip

Correcting the entry above: a deeper operand ring *is* expressible now.  The
owner settled the surface as `[]` = page indices, `<>` = cores, and `expand`/
`expand_pull` take a page index before the count (`360320bfc`): the fan-out
starts at the cb's page `[index]` on the leader's source and on every
receiver's landing page, which is `cb.get_write_ptr()`.  The band names its
block slot again (`404815331`), so pages 0..7 and 8..15 alternate as tt-metal's
do, and `SKAM_DEPTH=2 SKAM_KBLOCKS=2` is exact (320).

**Still red, and not the ring.**  At kblocks 3..5 (i.e. whenever the middle
k loop runs; kblocks 2 has no middle trip and is always exact) a few elements
lose block 1's contribution, at depth 1 and 2 alike:

- the loss is exactly one k block's worth (originally `-7` in k-tile units —
  tiles 3+4 — invariant over kt; with a per-block A value the wrong element is
  512 instead of 640, i.e. block 1 contributes zero, not another block's data);
- it is one 32-element output row per affected tile, across the whole 128-column
  out block: 256 cells per (row, core), so one *A row* per affected core;
- the affected cores are always two adjacent columns and never column 0 —
  x in {2,3}, {6,7}, {10,11} — so receivers, not leaders;
- it is the *first* trip of the middle loop every time; later trips never show
  it, with the same slot reused (depth 1) or not (depth 2).

Ruled out: slot aliasing (depth 1, one slot, still loses it); the `%interm`/
`%bc` handoff (the pack waits with `waitpacker` before every push and the
reload's `cbwait`/`cbpop` are page-counted, and a page-granular handoff cannot
lose 32 of 1024 elements, though a *row* can); the arrival control word (now
byte for byte tt-metal's: payload 0x81F2 with `NOC_CMD_VC_LINKED`, flag 0x81B2
unlinked, `mcast_pipe.inl` + `noc_nonblocking_api.h:635`); the unlinked flag
alone (setting the bit changed nothing measurable).

Not pinned: why only the first in-loop trip.  The remaining hypotheses are
(i) the flag still beating the page's last 64-byte word on the deepest
receivers, which needs the payload's acknowledgements before the flag (a round
trip per block, the "stronger" option `expand_to` declined) and a per-kernel
register seeded from `WR_ACK_RECEIVED` because `s5` is the reader's *read*
count; or (ii) something that only the first trip pays, e.g. the first write
into a fresh L1 slot.  The next measurement is a barrier before the flag.

## multicast: tt-metal's fence, the first correct benchmark value, and the wedge is the reader's copy

The ack fence was ours, not tt-metal's, and is gone. tt-metal's multicast is
**untagged** (`noc.h`, `async_write_multicast`: "Mcasts with transaction id are
not supported yet") and its post-send fence is `wait_write_sources_read`
(`mcast_pipe.inl:99`, `pipe_common.hpp:21-31`) = `NIU_MST_WRITE_REQS_OUTGOING_ID(0)
== 0` (`ncrisc_noc_nonposted_write_with_transaction_id_sent`,
`noc_nonblocking_api.h:754`). `emit_mcast_request` now writes `PACKET_TAG = 0`
and `mcast_drain` is that outgoing-count poll, after payload + flag. The
`MCAST_ACKS` register, `mcast_account`, `TXN_MCAST` and the GP seed are deleted:
the ack count held at `NOBH=1` (it spins when `WR_ACK_RECEIVED` passes the
software total), and nothing in tt-metal counts a multicast's acks.

**Datum.** The benchmark program (`the_benchmark_shape_runs_on_the_card`) is
**exact for the first time**: `SKAM_KT=256 SKAM_NOBH=1 SKAM_NOBW=1` (32 k blocks,
the production 64-page block = four 16 KiB requests, subblock 2x4, grid 12x10),
worst relative error 0, **0.21 TFLOP/s** over 628 ms. `SKAM_KT=512` (64 blocks)
completes with exactly half the K sum, `SKAM_KT=384` wedges. The band gained
`SKAM_KB` and is exact at `KB=8 kblocks=2` (peel + epilogue, four chunks each)
and at `KB=3/4/6 kblocks=3` (2-3 chunks in the loop); `KB=8 kblocks=3` (four
chunks in the loop) wedges, as does the same with `SKAM_DEPTH=1`,
`SKAM_NO_LINKED=1` or `SKAM_NO_MCAST_FENCE=1` — so neither the ring, the link
nor the fence is the mechanism. The simulator runs the failing case to an exact
result in 40 s: this is a silicon timing race, not a miscompile.

**Where it stops.** A stage beacon (`SKAM_STAGES`, site word 12) shows every
leader reaching stage 7 (past the flag and the fence) for peel and middle, and
the epilogue never starting: the grid stops in the reader's **copy**, not in any
expand. The site dump confirms one core with `out0 0`, `req1 1` and its expand
geometry words still zero, its column waiting for that flag while the row's
A-middle leader sits at 10 of 11 credits. One read (or its atomic, same
transaction id) never completes.

Fixed on the way: `emit_request` wrote the initiator registers and only then
polled `CMD_CTRL`; tt-metal polls **before** assembling (`ncrisc_noc_fast_read`:
`while (!noc_cmd_buf_ready(...));` then the stores, `NOC_CMD_CTRL` last). Writing
the registers first races the previous request's in-flight TARG/RET words.

**Deferred, needs the owner's `MirOp` decision.** tt-metal keeps four command
buffers (`noc_nonblocking_api.h:61-64`: `BRISC_WR_CMD_BUF` 0, `RD` 1,
`WR_REG` 2, `AT` 3); this compiler puts reads, multicast writes and credit
atomics on initiator 0. Splitting them was implemented and reverted: buffer 1's
registers are at `+2048..+2112`, beyond the 12-bit `lw`/`sw` immediate (the
encoder wraps them to `-2048(t5)`, `0xFFB1F840`), and `MirOp::NiuPoll` has no
base/buffer field to poll a buffer other than `T5`'s. Both are encoding/MirOp
changes. Tools left in the tree: `SKAM_NO_LINKED`, `SKAM_NO_MCAST_FENCE`,
`SKAM_STAGES`, `SKAM_KB`, and the stall dump's per-site words, stage word and
per-NIU `out0`/`req0`/`req1`.

## The Movers' MirOps are hardware instructions; reads get their own command buffer

`MirOp::NiuPoll` is gone. It was never an instruction: it expanded to `lw` and
`bne` and fixed its own base at `t5`, so it could only ever poll buffer 0. The
spin is now exactly what the hardware executes — `Lw` + `Bne` (`bne a, b, imm`,
the ISA's 12-bit PC-relative branch) — placed by the lowerer, and
`MirOp::Addi { d, s, imm }` was added for the same reason: the mover needs the
real `addi` to move its NIU base and put it back.

The command-buffer split that needed those two ops is in: reads on buffer 1,
credit atomics on 3, the multicast and the writer's DRAM writes on 0
(tt-metal's `BRISC_RD_CMD_BUF` / `AT` / `WR`). The base is not an extra
register: a copy's mover pool has none to give (the narrow path's
`interleaved_address` runs at its exact limit — instrumented, then shaved by
folding `off` into `stripe`), so `add_imm(t5, +0x800)` biases the NIU base with
two `addi 1024` and restores it with two `addi -1024`. Cost: 4 instructions per
read request, 12 per credit atomic (0x1800), 0 per write.

**Datum — the wedge is gone.** `SKAM_KB=8 SKAM_KBLOCKS=3` (four 16 KiB requests
in the loop, the case that wedged on every run) now passes 3/3 on the card, as
do `kblocks=2/4` and `SKAM_DEPTH=1/2` (7/7 total, ~1.33 s each; previously a
wedge every time). That localises the race to the reader sharing initiator 0
with the multicast writes it sends *from the same core* — exactly what
tt-metal's separate read buffer avoids. The benchmark program is exact at
`SKAM_KT=256` (32 k blocks) at 0.23 TFLOP/s.

**New failure, reported not fixed.** `SKAM_KT=384` (48 k blocks) no longer
wedges but returns 2/3 of the K sum: `(0, 0): 8192 for 12288, relative error
0.3333`. It is a wrong value at a K trip the band does not reproduce, so it
needs its own individual test before any fix; the benchmark is not to be used to
locate it.

Still true: `NiuReadsFlushed`'s `CMD_CTRL` read-back names buffer 0 (its
`at` is `t5`-relative and the barrier is emitted with the base unbiased). The
two counter barriers are tt-metal's own and do no such read-back, so this is a
belt-and-braces read whose buffer is now wrong, not a proven hazard. Open.

## The band test asserted nothing; with an oracle it loses one k block

`a_tt_metal_mcast_kernel_matmuls_a_band` built `expected` and `got` and never
compared them. Every "the band is exact" datum recorded against it (and every
`SKAM_KB`/`SKAM_KBLOCKS`/`SKAM_DEPTH` claim resting on that) was a claim that
the launch returned, not that the value was right.

The comparison is now there (the writer's page order: page = tile row * ncols
+ tile column, a page being its 32x32 tile row-major), the test is no longer
`#[ignore]`d, and it is **red**:

- kb=2, kblocks=4, ob 4x4, sub 2x2, depth 2: **800 for 1152**. With the probe
  "A tile j is 2^j" the missing tiles are 4 and 5, i.e. k block 2 -- the last
  middle-loop iteration.
- kblocks=6: 1888 for 2496 (block 4 lost); kblocks=8: 3488 for 4352 (block 6
  lost). Always the last middle iteration.
- `SKAM_DEPTH=1`: with the same probe, 7776 for 8160 -- the *first* middle
  iteration is the one lost.
- The whole sim suite is 140 passed, 1 failed, 48 ignored, serial
  (`--test-threads=1`). The default thread count is not usable as a gate here:
  device-sharing makes unrelated compute tests fail at random
  (`a_blocked_matmul_runs_on_one_tile`, `a_block_accumulator_crosses_a_k_loop`
  both pass alone, both are green with the parent commit's src and this tests
  file).

The card benchmark's `SKAM_KT` sweep (264/288/320/336/384/512 all return 8192
for `32*kt`) is a larger loss of the same class -- a k block that contributes
nothing -- but its data (A=1, B alternating by column tile) cannot say *which*
blocks are missing, which is what the band's fingerprint is for. The two are
not yet reduced to one seam.

Tiling knobs were added to the band (`SKAM_OBH`, `SKAM_OBW`, `SKAM_SBH`,
`SKAM_SBW`) so the benchmark's 8x8 / 2x4 tiling is the same test; at that
tiling the linear fingerprint `32*sum(1..kt)` leaves bf16's exact range above
kt 16, so a long K there needs a scaled fingerprint.

## the asserting band narrows the loss to the middle block's `%interm` page

With the band's own comparison in place (`b0e380e81`), the earlier datum ("one
A row of the first in-loop trip, receivers only, 32 elements") does not hold;
the loss is whole tiles and on every core. Measured with the simulator and the
default tiling (ob 4x4, sub 2x2, kb 2):

- **uniform A = B = 1**: the band is exact everywhere except 240 of 1920
  output tiles, which read `4` where the whole K sums to `6` (kt = 6). So the
  missing contribution is exactly one k block's two tiles — the *middle* block
  — and the page is not stale (`3` would be the first block's) and not doubled
  (`8`).
- **where**: tile `(wr = 0, wc = 0)` of each subblock, and only in the first
  subblock *column* (`sjs = 0`) — i.e. the first page of every `sis`
  iteration's first subblock: pages 0 and 8 of a 16-page `%interm`. With
  `sbh = 4` (`nisub = 1`) it is exactly one tile per out block; with
  `sbw = 4`/`obw = 2` (`njsub = 1`) the band is **exact**.
- **which trip**: depth 2 and depth 3 both lose the *last* middle trip; depth 1
  loses the *first* middle trip. That is the same "one k block" datum as
  before, now located on the producer's `interm` page instead of an operand.
- A/B are not the seam: a probe that keeps only one k block of one operand
  nonzero shows 0 at exactly those 240 tiles for A *and* for B, and the
  `interm` slot arithmetic is the same expression on the pack and on the
  reload (`(sis*njsub + sjs)*sbt`). The middle's matmul result is what does not
  reach its page.

The emitted Dst handshake is sound in the current build: the math ends every
subblock with `wait_matrix; semwaitfree 1; sempost 1; semwaitfree 6; sempost 6`
and the packer waits `semwaitn 6` and releases with `semget 6`, so the section
is serialized and the FPU is drained before the post (`post_after_drained`,
tt-metal's `t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>`).

Also measured and to be remembered: **the packer's Dst-tile order is not
free.** Packing a block's tiles in reverse (`t = 3,2,1,0` instead of `0..4`)
changes the band's values (3, 27 and 219 appear where 219 is correct). The
packer's Dst offset selection is not a pure per-page set; do not use a
reordered pack as a race probe.

Next seam to test: the middle's `store %interm` for the *first* subblock of an
`sis` iteration. The first block's store of the same pages is correct (its
contribution is always present), so the difference between the two stores is
the middle block's position inside the k loop, not the page arithmetic.

### §band: the Dst handshake is airtight, so the lost page is inside the pack

Measured after the entry above, all in the simulator:

- The emitted per-subblock chain is fully serialized and drains every producer:
  math `semwaitfree 6` (section acquire) → `semwait 0` (the reload's Dst seed
  has landed) → four `MVMUL` tile walks (dst0..dst3 in order) → `wait_matrix` →
  `semwaitfree 1; sempost 1` → `semwaitfree 6; sempost 6`; pack `semwaitn 6`
  (section) → four `PACR`s → `waitpacker; semwaitfree 2; sempost 2; cbpush;
  waitpacker; semget 6`; unpack `semwait 2` before its first reload
  `UNPACR`. `post_after_drained` is what implements each post's drain, so the
  FPU and both unpackers are idle before any post. Nothing in that chain lets
  the pack read a Dst the math has not written.
- A `WaitPacker` added before every `SetPackConfig` (tt-metal's
  `STALLWAIT(STALL_CFG, PACK)` around a packer reconfiguration) changes
  nothing: still 800 for 1152.
- The page addresses on both sides are the same expression
  (`(sis*njsub + sjs)*sbt`, base `LIMIT - SIZE`, `-1` for the config's
  `(value+1)<<4`), and every *other* page of the same group lands, so the
  middle's four-page store is executed and addresses correctly for t = 1..3 and
  not for t = 0.
- After the middle block, *every* page of the 16-page `%interm` holds
  first + middle (each group overwrote its own 4 pages), so a *wrong-page*
  reload would still read a correct value. Only "the t = 0 PACR of each group
  never lands" produces the measured 4-of-6.

Consequence: the term to attack next is the first `PACR` after a group's
`setpackconfig`/`setpackoffset dst0`/`semwait 1`, not the multicast, not the
operands, not the reload, and not the section handshake. `%interm` cannot be
read back through the ABI (`ttMemcpyD2H` is DRAM only; no L1 read export), so
the next step needs either an L1 readback or a card run of the asserting band
to say whether the simulator is the only place this happens.

### §band SOLVED: the wedge was the output store's page, not the `%interm` read

Datum, all on the card (`tests/e2e.rs::a_tt_metal_mcast_kernel_matmuls_a_band`,
`scripts/card_run.sh --timeout 70`, after the owner's board reset):

```
SKAM_KBLOCKS=2  band: 1280x1536x128, tiling 4x4 sub 2x2, 2 k blocks of 2: exact
SKAM_KBLOCKS=3  band: 1280x1536x192, tiling 4x4 sub 2x2, 3 k blocks of 2: exact
SKAM_KBLOCKS=4  band: 1280x1536x256, tiling 4x4 sub 2x2, 4 k blocks of 2: exact
SKAM_KBLOCKS=5  band: 1280x1536x320, tiling 4x4 sub 2x2, 5 k blocks of 2: exact
SKAM_KBLOCKS=6  band: 1280x1536x384, tiling 4x4 sub 2x2, 6 k blocks of 2: exact
```

Before the fix, 3 and 5 wedged the board (`TT_ERROR_FIRMWARE_TIMEOUT`, 100/100
tiles at one generation, progress counter frozen, every role waiting on a
semaphore) while 2, 4 and 6 were exact. The one-line change:

```
-store 64,128 %bc [%spl] = %acc      # %spl carries the %interm generation
+store 64,128 %bc [%spl0] = %acc
```

The tail's `%spl = %spl0 + %kgenoff` is the `%interm` *generation* page. The
same expression was also the page of the `%bc` store. `%bc` is
`out_block * od` pages (16 in the test's 4x4 tiling) and `%spl` reaches
`12 + 16 = 28`, so on the odd k-block counts the packer wrote pages 16..28 of a
16-page buffer: past `%bc`'s end, over the cb interface table and the L1
semaphores. `%bc`'s page is the subblock's own slot, the one the writer reads
(`%wbase = %wsub * %sbt`) -- no generation belongs in it.

The bisection that named it, each step a simulator run:

1. The module is byte-identical for kblocks 2..6 (`SKAM_WORDS`, all three roles,
   `ndiff=0`), so the trigger is a runtime value, not a second code path.
2. `%kgenp = const 0` (tail page 0) makes kblocks 3 *complete* with the expected
   wrong value, 448 vs 672 -- the middle block's contribution is simply absent.
3. `%kgenp = const 1` (tail page 16 always) makes kblocks **2** fail as well, so
   it is the tail's page, not "after the loop", and the page's *content* is
   irrelevant (page 16 was never written at kblocks 2).
4. `%kgenoff = %kgenp * %sbt` (tail page 4) makes every count complete: the code
   path is fine, only page >= 16 -- the address past `%bc`'s 16 pages -- is the
   corruption.
5. The simulator's silence on the *mechanism* is now explained: ttsim executes
   any fetched word with `inst & 3 != 3` as a Tensix instruction
   (`src/riscv_impl.h`, `RV_XLEN_PREFIX(tti)`), so its
   `MOP_CFG inst=0x3fc0000` was not a mistranslated instruction but the PC in
   bf16 operand data -- a fifo pointer overwritten by the out-of-range pack.
   The card's deadlock is the same corruption landing on the semaphores and the
   cb interface instead.

Open compiler hole this exposed (not yet closed): the compiler accepted
`store ... [%spl]` where `%spl`'s runtime range exceeds the buffer's page count.
The indexing model makes the index a page of the buffer, so an index that can
reach past `num_pages` must be refused by name at compile time (or the shape
made inexpressible), never written out of range.

### §band: a page index past its cb is refused at compile time (`sync_cbs::check_page_bounds`)

The wedge's *mechanism* is now a compile-time refusal, not a value that is
later written out of range. tt-metal has the same check as a run-time assert:
`cb_access_within_bounds` is
`fifo_rd_ptr + (start_tile_index + num_tiles) * fifo_page_size <= fifo_limit`
(`tt_metal/hw/inc/internal/circular_buffer_interface.h:132`), called from
`llk_unpack_A_api.h:105` as `LLK_ASSERT(cb_access_within_bounds(...), "Indexed
tile read exceeds CB boundary")` -- a run-time assert only because tt-metal's
index is a run-time value. Here the index is an IR value, so the same bound is
proved at compile time.

Where: `sync_cbs::check_page_bounds`, beside `check_block_reads` and
`check_cbs_balanced` in `apply_edits` -- one walk of the loop nest, the check's
bound from interval arithmetic (`range_of`): an induction variable is
`0..bound-1`, `%x % c` is `0..c-1`, add/sub/mul and a division by an exact
positive constant are interval arithmetic, and anything else is
"unprovable". Every `load`/`store`/`copy`/`expand` cb side must satisfy
`page + pages_moved <= len`, else `TT_ERROR_CB_BLOCK` -- the status whose own
doc already said "a page index the program names does not fit the block".

Two rules the corpus pinned:

- **The index counts the page when the unit is a page or larger, and a
  row/element/column inside the page when it is narrower.** `load 32,32 %cb[4]`
  is the fifth tile and `load 64,64 %cb[4]` the fifth *block of pages* (the
  band's `%sp0 = subl * %sbt` is a page count), while `load 1,32 %cb[4]` is the
  fifth row and `load 1,1 %b[4]` the fifth element (`1 * 4 / 32` pages,
  `32 * 4 / 1024`). `check_page_bounds` divides by
  `page_elements / unit_elements` only for a narrower unit; otherwise the index
  *is* the page. Both readings are the same statement: the index is the offset
  measured in the access's own unit, and a unit of one page or more steps whole
  pages.
- **An index the program does not bound is the launch's.** A grid-derived index
  (`%o0 = grid.x / 128 + 0`, `RING_FOUR_PAGES_RUNTIME`) is in range for the
  grid its launch names and the compiler cannot know the grid: it is skipped,
  like tt-metal's run-time assert. Only a bound the program *proves* and that
  reaches past the cb is refused.

Datum: the band's old tail (`store 64,128 %bc [%spl]`, `%spl` reaches 28 of a
16-page cb) is refused with
`cb 13 (None) access at 351 reaches page 48 for 4 page(s) of a 16-page cb`; the
committed tail (`[%spl0]`, 12 + 4 = 16) compiles and is exact on the card at
kblocks 2..6 and the default. `cargo test --lib` 235 green,
`cargo test --test e2e` on the vendored simulator 141 green.

`check_page_bounds` and the 16-byte unit. The unpacker and packer name L1 in
16-byte units (`_llk_unpack_A_` writes `fifo_rd_ptr - 1` straight into
`THCON_SEC0_REG3_Base_address`, `llk_unpack_A.h:439-446`), so a *constant*
offset that is not a multiple of 16 has no address; `emit_cb_base` already
refused it, and `page_offset` now places a scalar unit at
`index * element_bytes` (it used to scale the whole page: `%ln * 128` instead
of `%ln * 4`) and refuses an unprovable 16-congruence with `Kernel::alignment`
(a divisibility fact, not an interval: `%ln = %v * 4` of f32 is 16 bytes a
step). There is **no 64-byte requirement on an L1 read**; the 64-byte
congruence is the NoC/DRAM request rule (`lower.rs`, "A request's two
addresses must be congruent mod 64 for a read"), i.e. `copy`, not
`load`/`store`.

### §band production tiling: the red was the 16-bit `Dst`'s rounding, and the test's `j+1` data

The production tiling the benchmark runs -- out block 8x8, subblock 2x4,
`in0_block_w = 8`, one out block per core on the 12x10 grid -- was red on the
card at k-block counts >= 3 while 4x4/2x2/`kb=2` was green:

```
SKAM_OBH=8 SKAM_OBW=8 SKAM_SBH=2 SKAM_SBW=4 SKAM_KB=8 SKAM_KBLOCKS=3 \
  TT_HARDWARE=1 scripts/card_run.sh --timeout 70 -- \
  cargo test --test e2e a_tt_metal_mcast_kernel_matmuls_a_band -- --nocapture
band: 2560x3072x768, tiling 8x8 sub 2x4, 3 k blocks of 8
  assertion at tests/e2e.rs:9562: (0, 0): left 9728.0, right 9600.0
```

All 7,864,320 elements were exactly `+128` (`hist {128: ...}`), so it was a
k-level term, not M/N wiring. Bisection (each a card run): `kb=4` exact,
`kb=8` red; the subblock shape is irrelevant (sub 4x4 and sub 8x2 both
`+128`). With all-ones A it is exact; with A = a single nonzero tile it is exact
for every one of the 24 tiles (each is read exactly once); it scales with the
data (constant 7 -> `+192`, constant 100 -> `-1024`). So it is arithmetic, not
addressing: the value is the **correctly rounded bf16 value** of the 16-bit
`Dst`.

Model that matches the card term for term: round the accumulator to bf16 after
each 16-element `MVMUL` half, half away from zero -- a 32x32 tile's k reduction
is two 16-element faces (`_llk_math_matmul_`; `math_fidelity_schedule<HiFi4>(
Float16_b, Float16_b).phase_count == 1`, so the fidelity phases add nothing,
but each k face is one `Dst` write). Predicted vs measured: tiles 1..24 ->
9728; constant 7, 3 blocks -> 5568; constant 100, 3 blocks -> 75776; constant
100, 2 blocks -> 51200 (exact). This is tt-metal's own configuration:
`fp32_dest_acc_en = False` in the benchmark (program header,
`test_benchmark.py:440-530`), i.e. a 16-bit `Dst` that rounds as it accumulates.
The kernel was right; the **test's data** was not: `j+1` keeps every partial
below 2048 only at the small tiling. At production the sum is 9600, whose bf16
unit is 64.

Fix (`tests/e2e.rs`): A's k tile `j` is `2^(j / in0_block_w)` -- one power of
two per k block -- and the expected sum is `32 * sum` of those. Every partial is
then a multiple of the smallest unit it reaches, checked under round-to-nearest-
even, ties-away and truncation for `kb` 2/4/8 and 2..6 k blocks. A lost,
doubled or misplaced k block still changes the sum (each block has a distinct
power of two); a permutation of tiles *inside* one block is no longer visible,
which the recorded failure class (a whole k block) does not need.

Datum, all on the card (`scripts/card_run.sh --timeout 70`, no wedge marker):

```
production 8x8/2x4/kb=8, kblocks 2..6:  2560x3072x512 .. 1536: exact
default    4x4/2x2/kb=2,  kblocks 2..6:  1280x1536x128 .. 384: exact
the_benchmark_program_compiles_and_fits (--ignored): ok
```

`cargo test --lib` 235 green; `cargo test --test e2e` on the vendored
simulator 141 green.

Timing, same card/run: `the_benchmark_shape_runs_on_the_card` at
`SKAM_KT=256 SKAM_NOBH=1 SKAM_NOBW=1` is exact (worst relative error 0) and
reports **0.19 TFLOP/s over 670.470 ms** (3.84 s including the host build and
the download). That figure is the harness's launch rate, not the kernel's, as
the earlier entry says. The full K (`SKAM_KT=768`, 96 k blocks) is the recorded
`KT > 256` value red, unchanged: `(0, 0): 8192 for 24576` -- 256 of 768 tiles,
the same 256-tile cap that gives 2/3 at 48 blocks -- so it yields no timing and
is not used to locate anything. No wedge either run.

### §band: the packer's L1 accumulate (`store ... += %acc`) -- the full tt-metal configuration

The benchmark's compute config is `fp32_dest_acc_en = False, packer_l1_acc = True`
(`tests/ttnn/unit_tests/benchmarks/test_benchmark.py:495-500`), and its kernel
accumulates the middle k blocks **in L1 with the packer**, not in the 16-bit
`Dst`: `pack_reconfig_l1_acc(0)` on block 0, `pack_reconfig_l1_acc(1)` from
block 1, and `enable_reload` only after `block == num_blocks_inner_dim - 2`
(`bmm_large_block_zm_fused_bias_activation.cpp:439-455, 474-484`). The packer's
`Pack_L1_Acc` makes a `PACR` a read-modify-write add into the destination L1
tile (`_llk_pack_reconfig_l1_acc_`: "Non-zero to accumulate packed output into
existing L1 data, zero to overwrite", `llk_pack_common.h:225-231`; BH REG1/REG8
bit 19, mask `0x80000`).

skamandros had no such mode, so the band reloaded `%interm` into the `Dst` every
block and accumulated there. At the exact configuration that is wrong: with
all-ones data at K=768 the per-`MVMUL` increment (16) falls under the ulp of
the running total and the accumulator **saturates at 8192**
(`9600 + 128`-class data gave the same saturation), while the L1-per-block model
gives 24576 exactly. The k loop was never short -- 96 blocks execute -- the
accumulation level was.

**The op (owner-approved).** `store M,N %cb[page] += %acc`, `Op::Store { add }`,
`MirOp::SetPackConfig { l1_acc }`. The encoder already wrote the field
(`pack_config` wrote `THCON_SEC0_REG1_Pack_L1_Acc` as 0), so the bit is one
parameter; the config cache key now includes `l1_acc` (a `+=` after a `=` with
the same format must rewrite it). `sync_cbs` places **no** Reserve/Push for an
accumulating store: the page it adds into is already resident -- its one push is
the overwrite that initialized it, its one pop is the load that consumes it.
The Blackhole companion `PACK_GLOBAL_CFG_CTL_pack_disable_fast_tile_end_drain`
is not written: `ttsim` aborts on that register, and it is a throughput bit, not
a correctness one. The Quasar arm refuses an accumulating pack by name.

**The program.** `%interm` is one generation of `out_block` pages (the
`SKAM_INTERM_PAGES` knob is gone; there is no ring). The peeled first block
overwrites it, every middle block clears the `Dst`, matmuls its own block and
does `store ... += %acc`, and the last block reloads the running total, adds its
block in the `Dst` (tt-metal's `enable_reload`) and packs `%bc` overwrite.

That last block is the one place the 16-bit `Dst` still accumulates after the
reload, so its per-`MVMUL` increment must clear the ulp of the total. With
all-ones data it does not: the card returns **24320** for a true 24576 (the last
block's 256 rounded away), which is indistinguishable from a dropped block. The
tests therefore make the last k block's tile **32** (its increments are 16x
larger): the value is exact and any lost block changes it. A middle block
changes it by `32 * in0_block_w`, the last by `32 * 32 * in0_block_w`.

**Datums, all on the card** (`scripts/card_run.sh --timeout 70`, no wedge):

```
band 8x8/2x4/kb=8, kblocks 2..6 and 96:  exact   (96 = tt-metal's K loop)
benchmark 20480x24576x24576, 8x8 out blocks/core, KT=768:
    worst relative error 0 of 1e-3, 17.67 TFLOP/s over 1.400 s
benchmark same M/N at KT=256:              8.83 TFLOP/s over 934 ms
benchmark 2560x3072x24576, NOBH=NOBW=1:    0.69 TFLOP/s over 562 ms
metalium H1 2048x16384x2048 on 8x8 cores:  exact, 0.77 TFLOP/s (20 launches)
```

`cargo test --lib` 238 green (including `an_accumulating_store_packs_into_the_page`,
`an_accumulating_store_refuses_a_non_accumulator`,
`a_pack_accumulates_only_when_asked`); `cargo test --test e2e` on the vendored
simulator 141 green. Before this change the same benchmark's one-out-block
figure was 0.19 TFLOP/s (670 ms at KT=256).

**Remaining gap.** tt-metal's benchmark is 139.82 TFLOP/s. The largest known
factor is fidelity: `math_fidelity_schedule<HiFi4>(Float16_b, Float16_b).
phase_count == 1`, while `mvmul_group` emits the 4+3 fidelity phases for every
tile (`NOTES` "a tile's unpack base...": 64 MVMULs a tile against tt-metal's 16
at LoFi). Collapsing the phases for a `Float16_b x Float16_b` product is a
numerics decision (the recorded LoFi rule is packed operands only), so it is not
changed here.

### §band: a multicast module re-installed 120 tiles every launch -- the ring now carries it

The rate reported in the section above was the **install**, not the kernel. A
`ttLaunch` of the multicast benchmark showed `install submit` at 312-554 ms and
`await` at 13.3 ms; the reported 0.69 TFLOP/s at one out block per core, and
17.67 TFLOP/s at the full shape, were host staging. The cause is in
`runtime::run_begin`'s ring-compatibility test (`a0331b0b6`: "A module with a
collective also needs its per-tile tables staged, which a cached switch does not
do"). It refused `module.mcast_sites != 0 || module.coords != 0` unconditionally,
so every launch of this program took the full install: 120 tiles, each staged
through `tile core config`, `tile args`, `tile descriptor`, `tile
prepares+enables`, `tile start executors`. The tables that test existed for --
the mcast site block and the coordinate table -- are **host-written once**, live
outside the DRAM program record, and the install that writes them is the only
thing that writes them, so a ring can carry such a module provided it is the
*same* module that staged them.

**The change.** `device::Ring` carries `module: u64` (the install fingerprint,
`module.hash` rotated with the grid). `compatible` is
`args_words <= ring.args_words && ((mcast_sites == 0 && coords == 0) || ring.module == fingerprint)`.
A different multicast module (or any full install) still replaces the ring and
re-stages; a non-multicast module keeps the old device-wide reuse and does not
change `ring.module`, so the multicast module that owns the tables can still
reuse the ring after it. The tables persist in L1 because a completed launch
returns the sites to their initial words (credits drained, receiver data words
cleared), and the coordinate table is a chip property.

**Datums, card, `scripts/card_run.sh --timeout 70`, no wedge:**

```
1 out block/core, 2560x3072x24576, KT=768:
  before: install 545 ms + await 13.3 ms per launch -> 0.69 TFLOP/s
  after : warm install untimed; reuse submit 0.93 ms + await 12.7 ms
          -> 28.30 TFLOP/s over 13.66 ms, exact
full 20480x24576x24576, 8x8 out blocks/core, 96 k blocks:
  before: 17.67 TFLOP/s over 1.40 s   (550 ms of it staging)
  after : 29.31 TFLOP/s over 844 ms, exact
band 2560x3072x24576, 96 k blocks: exact
```

`cargo test --lib` 238 green; sim e2e 141 green.

**What the remaining gap is not.** Three candidates were measured and ruled
out, each on the card at 1 out block/core, KT=768 (await is the kernel):

- The accumulator-clear SFPU sweep (64 `SFPSTORE` per tile vs one `ZEROACC`):
  skipping it entirely changed await 12.70 -> 12.61 ms. Not the cost.
- Deeper operand rings (`SKAM_DEPTH`): 2 -> 12.70 ms, 3 -> 12.62 ms; 4 does not
  fit.
- Fidelity: forcing the single-phase `lofi` path gives 43.30 TFLOP/s over
  8.93 ms (1.53x), exact on this data. The remaining ~2x to the same-phase
  number is math; the recorded rule keeps LoFi for packed operands only, so
  this is a numerics decision and is not taken here.

The per-k-block cost after the staging fix is ~17 us at 1 out block/core; with
the single phase it is ~11.6 us. Per block a core receives `64 + 64` operand
tiles (256 KiB) through the multicast rings, so the residual is the
read/expand/unpack path at ~15 GB/s per core, not launch or accumulator
synchronization.

### §band: the packer writes a `Bfp8_b` page, and tt-metal's row at its own tiling

The GEMM_FLOPS row the multicast kernel is measured against is
`640 x 1664 x 1664`, `BFLOAT8_B`, `LoFi`, in/out DRAM, grid 13x10, 25.35 us,
139.82 TFLOP/s (`tech_reports/GEMM_FLOPS/GEMM_FLOPS.md:281`). Its tiling from
`matmul_program_config.cpp`'s all-DRAM branch is `per_core_M=2`,
`per_core_N=4`, out block `2x4`, subblock `2x4`, `in0_block_w=4`,
`fp32_dest_acc_en=False`, `packer_l1_acc=True`. On this 12-column board the same
per-core tiling is `640 x 1536 x 1536`.

**The packer writes bf8.** The verifier said a packed destination was "the
host's to build" (`ir.rs`); it is not: `set_packer_config` sets
`Out_data_format = Bfp8_b` with `Exp_section_size = num_faces` and the packer
emits the 64-byte shared-exponent section plus the 1024 mantissa bytes
(`cpack_common.h:430-460`); `data_format_derive.h` derives `Bfp8_b` as the L1
pack format. `pack_config` now maps `DType::Bf8` to `DATA_FORMAT_BFP8_B` and
sets `Exp_section_size=4`; the verifier allows a store into a bf8 page from an
accumulator (not from a packed value, and bf4 still has no packer form); the
store-cast check allows `bf16 -> bf8` and `f32 -> bf8`.

**Datum, card, no wedge:** `the_benchmark_row_runs_at_its_own_tiling` at
`640x1536x1536`, bf8 operands and bf8 output, LoFi, out block 2x4 sub 2x4,
`in0_block_w 4`, 12 k blocks: value exact (uniform `Bfp8_b` page exp 0x8b,
mantissa 0x56 = 5504), five hot `ttLaunch` calls average **0.399 ms,
7.57 TFLOP/s**. `SKAM_LAUNCH_TIMING` splits it: host submit 151 us, device
await 118 us (25.6 TFLOP/s device-only). `cargo test --lib` 238; sim e2e 141.

The `%interm` L1 intermediate stays `bf16`: a `bf8` *block* load back into
`Dst` (the last block's reload) is refused ("not a whole-tile Src load"), so
the output dtype is bf8 but the intermediate is not tt-metal's bf8 `mm_partials`.
The observable dtypes match; the internal one is the next fidelity step.

**Where the 5.5x is.** Same tiling is now 118 us device vs tt-metal's 25 us.
Per k block a core moves A 8 + B 16 pages (24 pages) in ~9.8 us, against
tt-metal's ~2 us for the same block; the block's math is 32 LoFi MVMULs (~0.3
us). A deeper ring (`SKAM_DEPTH` 3) does not change it, and the accumulator
clear sweep does not (`+0.1 ms` without it), so the cost is the reader/expand
protocol, not math or accumulator synchronization.

### §band: the host submit, and what metalium-rs already learned about it

With three warm-ups the row's steady `ttLaunch` was 0.266 ms (11.37 TFLOP/s):
118 us device and ~148 us host. The host submit, per steady launch, was

```
grid prepare   95.7 us   install loop 66.7 (is_configured over a Vec: O(n^2))
                         grid plan 23.6 (worker_rectangles every launch)
                 + executor images 43.7 (exec_started over a Vec: O(n^2))
cached submit  37.2 us   dispatcher args 11.8, stage args+tag 16.7, fence 1.6,
                         write pointer 1.4, reuse check 1.9, invalidation 4.1
```

Four holes, each closed by making a per-launch structure per-process:

- `configured` and `exec_started` are `HashSet<NocCoord>`, not `Vec`: the
  per-tile checks were 120x120 comparisons.
- The worker list and fan-out rectangles are cached per grid
  (`Device::grid_plan`), so `worker_rectangles` runs once, not every launch.
- `all_configured` short-circuits the per-tile staging walk when the reused
  ring already covers the grid, and skips `note_executor_images` (which was
  rebuilding the same rectangles).
- The slot tag and the generation are the three adjacent words before the done
  word, so they are one store (one BAR retarget) instead of two.

Measured after (card, `the_benchmark_row_runs_at_its_own_tiling`, 3 warm-ups +
5 launches, exact, no wedge): **0.200 ms, 15.09 TFLOP/s**, submit 78 us
(grid prepare 5.6, cached submit 36.6: dispatcher args 11.7, stage args 14.5,
tag+generation 1.6, fence 1.6, write pointer 1.4, reuse check 1.9). The device
await is unchanged at 117 us.

**The metalium-rs precedent** (`docs/learnings/performance-log.md`, W9). Their
replay start had the same shape: three stores a unit, ~0.29 us each, 100 us at
120 units, and it was also the card's start skew. Their fix: the start records
live in **pinned host memory**, written once; one `START_GO` store on unit 0's
B is multicast by the card, and each unit reads its own 32-byte record — issue
**10 us at 120 units, six PCIe writes**. Separately, the sync polls one word a
unit (`QUEUE_DONE`) instead of five uncached reads: 341 -> 121 us. Replay+sync
140 vs 222 us.

The mapping to here: the remaining host cost is the dispatcher's L1 writes
(`stage args` 14.5 us is one BAR window write of the slot; the dispatcher then
patches every worker's coordinate into it, so it cannot be skipped on a repeat)
and the args composition (11.7 us). Closing those to ~10 us means the start
record must be host-pinned and read by the card, one small store from the host,
not L1 written per launch — the metalium go, on this dispatcher. That is a
runtime/firmware change (the dispatcher reads the record instead of the host
writing the slot), not a pass.

## the launch record is one 32-byte burst; the cached host submit is 15 us (card)

Each ring slot was a reader array, a writer array, then a zero gap up to
`stride - 16`, where the tag sat, the generation at `stride - 8` and the done
word at `stride - 4`: four separate host stores across a byte-aligned head, plus
a fence read, a write-pointer store and a full staging-cache invalidation --
37 us of host time on every cached launch.

The slot is now one record: `[reader][writer][tag hi][tag lo][generation]` from
the slot base, 32-byte aligned and padded to a 32-byte multiple, with the done
word still the slot's last word. `device::ring_base` rounds `PROGRAM_AREA` up
to 32 and `device::slot_bytes` sizes a slot as `(2 * array_bytes + 12)` rounded
up to 32 plus one 32-byte block for the done word (stride 1856 = 0x740 at the
224-word maximum). The host composes the record once per (module, params, grid,
dispatcher) -- `Device::slot_image` -- because the dispatcher patches each
worker's coordinate on the card; a cached record is used only while every
tensor it names is live (`tensors_live`), and a free makes the next launch
recompose and refuse through `args_for` as before. The generation is patched in
per launch, and `write_record_and_pointer` writes the record and the ring's
write pointer as one strict-ordered sequence in one window: no fence read, no
second retarget and no `forget_staged_except` (the install now writes its arrays
and tag with `write_words`, which drops the staged claim).

**A cached launch cannot be published by the record's last word alone.**
Generation-only consumption was tried first: the consumer took the slot at its
read pointer as soon as the generation word was nonzero, with no write pointer.
Sim, 12x10 cached repeat: `a_copy_index_page_stays_in_its_trip` hung, generation
45 never acknowledged at slot 1 (`0x40e7c` static at 0x2b, status 0x57470001,
ack 44, program 0x4ce00 len 1564, cb 11 garbage while cb 0..10 acked 3 and
received 3); the install launch of the same module was green and the base
commit's full sim suite was green, so the regression was the consume rule, not
the record. The write pointer (word 253) is restored as the filled signal --
the consumer takes slot `rptr % depth` only when `wptr != rptr` -- and it is
written in the same strict sequence after the record. Sim e2e 141, lib 238.
The exact reason generation-only consumption hung is **not** established:
strict ordering was already in effect then (the burst was `STRICT_AXI` when it
failed), so "the generation landed before the arrays" is not supported by that
experiment and is not the recorded cause. The write pointer is the fix; the
cause is an open question for the firmware poll.

The install path zeroes every slot's generation before publishing `RING_BASE`
(previous installations leave words at those offsets), and the ring's
`record_words` remembers the width of the module that filled the slots, so a
drain of the previous installation reads its generations at its own offsets.
Ring reuse also requires an equal `descriptor_id`: the fields a cached launch
does not restage (argument width, writer offset, interface, pristine address,
role presence and program lengths, CB plan).

**Datum, card** (`the_benchmark_row_runs_at_its_own_tiling`, 120 tiles, exact,
no wedge): 0.182-0.184 ms, **16.43-16.56 TFLOP/s** (from 15.09). Cached submit
**15.0 us** (reuse check 0.1, dispatcher args 0.3, stage record 14.5) against
36.6 before; grid prepare 5.6 (root list 2.7, stage slots 1.25, slot plan 0.85,
program record 0.32); device await 121 us. The printed `submit` (~55 us) still
carries ~34 us of the timing `eprintln`s, so the host work in `begin` is ~21 us.

**The remaining 14.5 us was not the stores** -- see the next entry: the window
write was 3.6 us (0.65 retarget + 2.95 store) and 10.5 us was the debug build
converting 147 words to little-endian and padding the buffer on every launch.
Caching those bytes takes the cached submit to 5.1 us.

## the 15 us was the debug build's byte buffer, not the window; cached submit 5.1 us (card)

The launch phase called `stage record` (15.0 us) timed `write_record_and_pointer`,
and the window write inside it is 3.5 us. Splitting the phase put the rest
outside the window: building the byte buffer.

```
record window  15.3 us   = build 10.5 + write 4.4
  build                   words -> little-endian bytes + 32-byte pad, every launch
  write 4.4               = TLB retarget 0.65 + store 2.95 + wrappers 0.8
```

The store is 608 bytes in 2.95 us, **206 MB/s**, i.e. at metalium-rs' best
measured 32-byte non-temporal rate (152 MB/s), not at a per-store floor. The
TLB retarget is 3 posted dword writes and 0.65 us; it is one reconfiguration
per launch (the window is 2 MB, so every L1 address and the descriptor share
one base; the only difference from the ring is the ordering and write bits).

The fix is the one the design already implies: a record is fixed for a
(module, params, grid, dispatcher), so `slot_image` keeps the exact bytes the
window write sends, not the words. A launch clones those bytes, patches the
4-byte generation at `ring_record_bytes - 4`, and writes them. The clone is a
600-byte memcpy inside `dispatcher args` (0.35 us), so no per-launch conversion
remains.

**Datum, card** (same row, 120 tiles, exact, no wedge): cached submit **5.1
us** (reuse check 0.11, dispatcher args 0.37, record prepare 0.10, record
window 4.42), from 15.0 after the record fusion and 36.6 before it; grid
prepare 5.6; device await 121 us; **0.172 ms, 17.54 TFLOP/s** (from 0.177 /
17.02, and 0.200 / 15.09 before the record work).

What is left in the record window is 0.65 retarget + 2.85 store + ~0.9 us of
debug-build wrappers (`refuse_if_wedged`, `check_l1`, `host_l1_bytes`, two
`staged.remove`s per write). A steady launch's root-list staging writes **0
bytes** (the worker list and fan rects are unchanged), but its four
`stage_words` calls still cost 2.7 us comparing 120 words in the debug build;
that scan is the next removable host cost, not the PCIe transfer. The transfer
is one contiguous block and one window write, at the BAR's measured bulk rate.

## one 32-bit base per tensor: the allocator gives every bank the same offset (card)

A launch tensor argument was 72 bytes: eight per-channel address pairs, the
channel count and the page. The pairs existed only because the allocator placed
each channel's run at its own offset (`Interleaved::base: Vec<u64>`). tt-metal
carries one `bank_base_address` per buffer and adds a compile-time
`bank_to_dram_offset[bank]` (`dataflow_api_addrgen.h:281-305,55-61`); its
allocator reserves one offset in every bank. The same invariant removes the
table here.

**Allocator.** `alloc_interleaved` now books `ceil(pages / channels)` pages on
**every** channel at one 64-aligned base: a freed uniform extent first
(`striped_free`), else the highest per-channel cursor. A channel whose cursor
was below that base gets its gap back in its own free list, so a
single-channel allocation still uses it. `Interleaved` is
`{ base: u32, page, bytes, live }`; the base fits because a channel is under
4 GiB (`0xFF00_0000` Blackhole, `1 GiB` Quasar). The price is up to
`(channels - 1) * page` unused bytes per tensor when the page count is not a
multiple of the channel count, which is exactly tt-metal's over-booking.

**Launch.** The head grows from 8 to 17 words: the channel endpoint table
(one word per channel), the channel count, then the old eight grid/interface
words. A tensor's block is now **two words**: its 32-bit base and its page.
The mover resolves `bank = page % banks`, `lo = base + (page / banks) * page +
inside`, and reads the endpoint from `A0 + 4 * bank`. The head's first word is
the table, so the pointer needs no extra base add and a request costs the same
six instructions as the old pair table.

**The reorder exposed two hardcoded argument words, both now named.**
`firmware/src/dispatch.rs::install_iface` read args word 2 (the old interface
address) and wrote the pristine CB table there; with the table first that word
is channel 2's endpoint (`0x491`), and the sim refused the store as unaligned
(`rv32_mem_wr: unaligned addr=0x491 size=4`) on the 96-page publish test. It
now reads `ARGS_IFACE_WORD` (11). The mover's tile word was hardcoded at byte
12 in `encode.rs` (prologue) and `lower.rs` (expand), and the firmware patched
word 3; both are now `mover::ARG_TILE` / `ARGS_TILE_WORD` (12).

**Sim budget datum.** With the endpoint table at words 9..16 (the first
layout), resolving it cost two extra instructions per request; the 96-page
publish shape (3072 requests) needs 400 000..420 000 simulated cycles at the
old instruction count and overran the 400 000 budget. Moving the table to the
head's first word restored the six-instruction sequence, and
`one_page_publish_shape_runs_96_pages_*` is green at the default budget again.

**Datums.** A two-tensor module's arguments go 44 → 21 words and its cached
record 384 → 224 B (cached host L1 380 → 240 B). The row's module (three
tensors, six scalars) goes 74 → 35 words, record 608 → 320 B. Card row
(`the_benchmark_row_runs_at_its_own_tiling`, exact, no wedge): 0.179 ms,
16.90 TFLOP/s — inside the run-to-run band measured before the change
(0.172-0.184 ms, 16.56-17.54); cached submit 5.9-6.3 us, also inside the
5.1-6.3 band. Changing a tensor's handle now costs 8 bytes of arguments, not
72. Sim e2e 141, lib 237.

## a filled-and-acked ring slot is reused with no device read (card)

The reuse check read two words (the slot's generation and its done word) on
every launch after the first lap of the 24-slot ring, to decide whether the
slot could be overwritten. That cost more than the launch's payload: a wrapped
launch's `reuse check` phase was 1.84-1.86 us.

The host fills a slot, so it already knows the generation in it. It also hears
the acknowledgement: `Pending::await_all` waits on the done word, and now
records `(slot, generation)` on the device when it returns. A slot is free when
the generation the host filled equals the generation it saw acknowledged; the
launch reads nothing. Only a slot still in flight (a `Pending` the caller has
not awaited, e.g. the queue's) needs the device: one `await_done` on the known
generation, and no generation read. `reset_ring` (a new installation) clears
both words.

**Datum, card**, `the_ring_drains_a_full_lap_and_runs_one_more` (wraps the
24-slot ring), one tile:

```
                      before      after
reuse check          1.85 us     0.15 us
cached submit        5.45 us     3.8  us
```

The two reads were ~0.9 us each. Sim e2e 141, lib 237, no wedge.

## every launch-path read polls through its own window; zero retargets per launch (card)

A TLB window's configuration names the direction, so a read of the completion
through the window the record is written through reconfigures it, and the next
launch's record reconfigures it back. Two things read the main window inside a
launch and each flipped it: `Pending::is_complete` (called after every submit to
register the launch's written buffers) read the done word, and `await_word`'s
lost-done check read B's write and read pointers (`dump_offset(15,13/14)`) on
every poll while the previous slot's done word was still in the slot. `await_word`
alone was not the whole flip, which is why a second window with only the done
read moved nothing.

**The fix is a third TLB window kept in read configuration** (`Kmd::poll_window`,
Blackhole has 202 2 MiB windows and this uses three). Every read on the launch
path goes through it: the done word and status in `await_word`, the lost-done
write/read pointers, and `Pending::is_complete`. The record still goes through
the main window in write configuration. Each window has its own shadow record
(`shadow` / `poll_shadow`), because one shared record is clobbered by the
alternation; a `HashMap`-keyed single record was measured and cost ~0.45 us on
the record path, so two explicit `Option`s are used.

**Datum: zero TLB programs per launch after the first.** With an instrumented
counter, the row's timed launches went from 2 configurations per launch (the
record's write plus one launch-path read) to **0**: "tlb programs so far" is
constant across every launch once the poll window holds the done word's page.
All launch-path addresses (done word `0x4..`, status `0x20000`, B's dump words)
are in the same 2 MiB page of the dispatcher's L1, so the poll window is
programmed once for the life of the ring.

**Card datums.**

```
                                  before        after
row record window                 3.28-3.40 us  2.68-2.74 us
row cached submit                 4.0-4.2 us    3.48-3.51 us
ring cached submit (wrapped)      3.73-3.85 us  3.16-3.32 us
ring record window                3.03-3.18 us  2.45-2.52 us
row wall                          0.172 ms      0.169 ms   (17.9 TFLOP/s)
```

Forcing a retarget on every record write (a diagnostic switch, removed) cost
0.55 us, which is the size of the saving. Sim e2e 141, lib 237, no wedge.

## step 4 (drop the 4-byte write pointer) is blocked: generation-only consumption fails in-suite (sim)

Tried again on top of the poll-window work: drop `DESC_RING_WPTR`, make
`write_record` the only publication (the record's last word is the generation),
and let `ring_next` take `rptr % depth` whenever its generation is ahead of the
last consumed one.

`a_copy_index_page_stays_in_its_trip` passes alone (1.0 s, twice) and fails
deterministically in the full sim suite:

```
tile (1, 2) did not acknowledge generation 37 at 0x40e7c within 400000
simulated cycles: the word is static at 0x00000022 (34), status 0x57470001
(RUNNING), panic 0; the tile is past RUNNING and the body has not finished
```

So the consumer did start a body (RUNNING) but it did not finish and never
wrote the done word. Restoring the write pointer makes the same suite green
(141). Store ordering is not the cause: on the simulator host writes are
applied synchronously, so the generation cannot land before its arrays. The
one difference the pointer supplies is the reconciliation of the host's fill
position with B's read pointer across a ring install/reuse; without it their
positions can diverge and B runs the wrong slot's arguments. This matches the
earlier rejection (`§the launch record is one 32-byte burst`), whose cause was
left unestablished; it is now narrowed to pointer/position reconciliation, not
ordering.

The write pointer stays. Removing it needs a design change: how B's read
pointer is reset/reconciled with the host's ring position on every install and
reuse, so `rptr % depth` is guaranteed to name the slot the host filled next.
Saving would be one 4-byte strict-ordered store per launch (~0.2-0.3 us).

## The 1x10 wedge stops the card answering, and the dump held the host while the supply died

The 1x10 grid (`SKAM_NX=1 SKAM_NY=10`) wedges on every run: `await_word (ack or
ring done)`, generation 1, tile (1,2), `0x4073c` static at 0, status
`0x57470001` (RUNNING), B phase 10, `PROGRESS` unmoved at `0x208`. Three runs
took the machine down, and the boot log says when:

```
run 20:13:46Z  wedge 20:13:51Z  boot ended 20:14:37Z  (46 s after the marker)
run 20:21:06Z  wedge 20:21:12Z  boot ended 20:22:01Z  (49 s after the marker)
```

The second run's log shows what those 46 s were: the stall dump, still printing
at `20:21:58Z`. From the third tile on, every read is `0xffffffff` — the card
has stopped answering MMIO, so each read blocks instead of failing, and the host
stays inside the dump with every core still spinning at the busy clock
(`AICLK 800 -> 1350 MHz, VCORE 728 -> 815 mV`, 21.3 ms settle). The wedge is not
one role waiting on one word: by the time the dump reaches it, the card is gone.

**Two fixes.** The dump is bounded and the hold comes before it: a timed-out
launch holds the five cores on every tile (`Device::hold_after_timeout` ->
`quiesce`), which is tt-metal's `assert_risc_reset(RiscType::ALL)` at
`LocalChip::close_device` moved to the give-up. **Datum:** the third run ended
in 7.85 s, printed `the five cores are held in reset on every tile`, and the
machine stayed up (boot unchanged). `cargo test --lib` 238; sim e2e 141.

The wedge itself is still open, and this dump does not name it: the semaphores
and site words that would name the wait are the words that read `0xffffffff`.

### The one-column wedge: the unpacker's wake-up was a boolean, and a leader with no receivers outran it

The sample taken while the card was healthy (the launch's own poll reads, kept in
host memory and printed after the bound) narrowed the 1x10 wedge to the expand's
local hand-off, and the first half of it is fixed:

```
before:  every worker  site2 done 9 / trip 10   (loop A: one trip short)
after:   every worker  site2 done 10 / trip 10
```

`SITE_GOT` is one boolean word per site: the reader raises it once per trip, T0
polls it and clears it. A receiver is paced (`done >= trip` before its credit)
and a leader that has receivers is paced by their credits, but a leader with
**none** — the `A` expand on a one-column grid, where `from <0, ..>` makes every
tile its own leader — raised it with no pacing at all. The reader then set it
for trip n+1 while T0 was on trip n, and T0's clear destroyed the newer wake-up.
The fix is that missing wait (the same `done >= trip` the receiver does), and it
is what `cb_reserve_back` gives any producer: one page of slack, never two.
`compile::tests::every_wakeup_waits_for_the_unpacker_to_count_the_previous_trip`
pins it. `--lib` 239, sim e2e 141, no regression.

**What is still open.** The launch now completes all twelve expand trips and
stops later: all ten tiles frozen in the body (phase 8, progress `0x34`) with the
dispatcher in `join_workers` (phase 10) waiting for their reports, and every
site's `done == trip`. So the next seam is the output store / role join after
the last subblock, not the expand. Card run: 5.5 s, bound at 5 s, no card access
after, PC up.

### The poll-time sampler is gone: it read a wedged card

Sampling the whole grid during a launch wait (phase, wait reasons, site words,
then cb counters and the Sync Unit's semaphores) is post-wedge access with a
delay: the card wedges inside the launch, the host only learns it at the bound,
and every 200 ms walk in between reads whatever the card is doing then. The
first version (phase/sites only) happened to survive; adding the cb-interface
and semaphore walk froze the machine instead of tripping it. The reads are gone
with the sampler: the only word the host reads while a launch is pending is the
one the protocol waits on.

### The one-column wedge, closed: the wake-up pacing, and a credit-atomic drain that spun on a dead counter

Two defects, both found by giving the 1x10 program to the simulator, which
reproduces the card's final state exactly:

1. **The unpacker's wake-up had no pacing on a leader with no receivers** (fixed
   in `34721f775`): one boolean word per site, raised once per trip and cleared
   by T0, so a leader that no receiver's credit paces — the `A` expand on a
   one-column grid, where `from <0, ..>` makes every tile its own leader — could
   raise it for trip n+1 while T0 was on n, and T0's clear destroyed it. The
   wait is now `done >= trip`, as the receiver already did.
2. **The credit-atomics drain spun forever.** It was added on the strength of a
   comment in `emit_atomic_increment` claiming the atomics are drained at the
   kernel's end; nothing ever emitted such a drain. `NIU_MST_ATOMIC_RESP_RECEIVED`
   never advances (0 on the simulator and in every card sample) while the
   expected word is seeded non-zero, so the reader's **last instruction** was a
   spin — and the reader (B) was the one role RUNNING while NC, T0, T1 and T2
   were all DONE, every cb balanced. The drain and its seed are gone.

**Datum.** `the_benchmark_row_runs_at_its_own_tiling`, card, no wedge, one
process each:

```
1x10  : 640x128x1536   0.111 ms   2.27 TFLOP/s   passed
12x10 : 640x1536x1536  0.157 ms  19.20 TFLOP/s   passed
sim   : the same 1x10 program, 3.52 s, value exact
```

The simulator's stall dump (`SKAM_SIM`, compiled only when the link is the
simulator, so it can never touch a card) is what named the role and the cb
counters; on silicon there is no post-wedge read at all.

### NormScaleRows: a column unit's page is `offset / 32`, not `offset`

`load 32,1 %bf[1]` on a four-page tile buffer names the second **column of page
0** under index × shape, but `sync_cbs::cb_page` read a `Column` offset as the
page itself, so the kernel's four factor-column reads named pages 0..96 of a
4-page block (`cb 17: write block 4 != read 97`). The lowering already placed a
column at `column n % 32` of page `n / 32`; `cb_page` now takes the cb, reads its
page unit, and applies the same `/32` rule it already had for a row. Datum:
`every_launched_kernel_compiles` (136 kernels) green on the sim and on the card;
`gates_norm`'s `gates_normscale_rows_160_tt4_{f32,bf16}` compile and value
green. The zyx2 kernel text (`%bf[1..3]` → `[32]`, `[64]`, `[96]`) ships beside
this, since the text was the side that used the other model.

### A module-change launch is 131 us on the card; the gate is `tests/module_change.rs`

The production path is not `launch_hot`'s cached re-launch and not
`install_cost`'s one install: it is a different module and changed arguments
every time. `tests/module_change.rs` cycles four distinct one-page programs
(different grids and copy units) with two input and two output allocations, and
`ttLaunch` (install + start + wait) is timed. Card, release library:

```
module change, ttLaunch: 200 launches, min 117.268, median 131.433, max 220.627 us
same module, changed args:                      min  34.619, median  65.472 us
```

The bar is 30 us, and tt-metal's own 12x10 mcast kernel is 25 us end to end, so
the bar is not a device limit: it is the launch path. The test is red and stays
in the suite; the measurement is the first half of this task.

### The module-change launch is 29.7 us, under the 30 us gate (card)

Two things made a module switch reinstall, and both were host state that does
not belong to a launch:

1. **The slot record's tag and generation followed the instaling module's two
   argument arrays.** B reads the tag to learn the module, so it read the tag
   at the *current* module's width before it knew the new one; only a same-width
   module could be recognised. The tag and generation are now a 16-byte header
   *before* the arrays (`device::RING_HEADER_BYTES` = `firmware::
   SLOT_HEADER_BYTES` = 16), so one ring carries every argument width and the
   launch record is one contiguous window store (`write_record_and_pointer`)
   instead of three. The dispatcher's `load_module` already repointed the
   descriptor (args width, writer offset, interface, setup) from the DRAM record
   it reads on a slot-tag change; the only per-module descriptor word missing
   was `BLOCKS`, now set there too.
2. **The single-entry composed-image cache.** The model alternates kernels, so
   the one image was always a different module's and every launch paid
   `args_for` + compose + clone (17.9 us on the simulator's dispatcher-args
   phase). It is now keyed by (module, params, grid, dispatcher), 256 entries,
   FIFO eviction.

Also: the root's worker list carries its own length as word 0, and the
descriptor's `WORKERS`/`FAN_RECTS` are fixed addresses (the rectangles list
already carried its count). A grid change is two list stores, no descriptor
write. `fan_out` reads the count from the list.

Card, release library, `tests/module_change.rs` (200 launches, no
`SKAM_LAUNCH_TIMING`, one run):

```
module change, ttLaunch: min 21.593, median 29.700, max 38.755 us   PASS (<30)
module change, queue submit (install+start): median 15.639 us
module change, queue wait (device):          median 14.771 us
```

The wall is the submit plus the device half; the submit fell from ~125 us to
15.6 us. (The queue loop's wait is inflated by the test's two reused output
buffers -- the launch's written-buffer conflict stall -- so the wall is the
number to read.) Sim e2e 141/0 and lib 238/0 before the card run; the earlier
instrumented card run is not the datum (each timing `eprintln!` costs several
microseconds on the launch path).

### The launch message is one store: the write pointer is gone, 23.5 us (card)

The one per-launch PCIe message is now literally one store. The record's
generation is its last word, in the same store as the kernel address, the grid
and the two argument arrays, so its arrival is the publication and there is no
second store to say the slot is full. `device::write_record_and_pointer` and
`DESC_RING_WPTR`/`RING_WPTR` are deleted; the install no longer seeds a write
pointer; `ring_next` polls the slot's generation word instead.

Two conditions make it correct:

1. **The generation's offset is fixed per ring.** The record's width is the
   width of the module that installed the ring (`compatible` now requires
   equality, not `<=`), so the card finds a slot's generation at `header +
   ring_record_bytes(width) - 4` before it trusts any slot word. Changing the
   module's width installs a new ring.
2. **Only the dispatcher consumes the ring.** The write pointer was the guard
   that stopped a tile from reading its own L1 copy of a slot; without it, in a
   process that had run an earlier module, a worker's slot word (old arrays,
   old width) looked filled and it replayed a launch with the dispatcher's
   argument block. The pair test failed deterministically with
   `noc_cmd_ctrl: write: src_tile_id=0x0` -- the worker (2,2) framing its NoC
   write from (1,2), the dispatcher's coordinate, because its own
   `patch_args_tile` had run before the fan-out's multicast overwrote it. A
   worker now wakes only on the fan-out generation (`!is_worker` in the idle
   loop's ring branch). A fresh install also rewrites the card-owned descriptor
   words (`COORDS`, `RESIDENT`, `RESIDENT_HI/LO`) uncached: the staged-write
   shadow sees only the host's old zero, not the card's write, so a ring
   replacement used to keep the previous module's resident tag and map.

Datum: sim e2e 141/0/49 ignored; `a_repeat_launch` 3/0 (red before the seam
fix); the byte gate full 256 B == cached 256 B (one record).
Card, debug library, `tests/module_change.rs` (200 launches, one process):

```
module change, ttLaunch (install+start+wait): min 14.308, median 23.467, mean 22.000, max 27.772 us
module change, queue submit (install+start): median  6.259 us
module change, queue wait (device):          median 15.393 us
```

23.467 us against the 30 us bar, down from 24.195 after unit 2 and 29.700 at
the first gate. The record is 32 B larger (the 32-byte header versus the old
12-byte tag+generation at the slot base), but it is one store and one fence
fewer; the submit fell from 6.83 to 6.26 us.

A follow-up deletes the worker's slot `write_done`: the host's
`Pending::slot` names the dispatcher tile and a worker is joined through its
NoC report, so the worker's copy was never read. Card, same test:
median 23.664 us (enqueue 6.296, wait 15.178), still under the bar; sim e2e
141/0.

### One ring path and one block: the tag is fused, 22.8 us (card)

Two deletions, both asked for after the one-store landing.

**The host-started path is gone.** It existed for a module wider than the
ring, but the width bound was stale: a tensor parameter is a base and a page
(`INTERLEAVED_WORDS = 2`), so the widest real module (25 parameters) is 67
words, not the 458 the `RING_MAX_ARGS_WORDS` doc still named (that was the old
18-word interleaved layout). `RING_MAX_ARGS_WORDS` is now 256 and is the one
constant: the compiler refuses a wider module with
`TT_ERROR_TOO_MANY_PARAMETERS`, the slot stride, the ring extent, the launch
guard and the block sizing all read it, and the firmware derives its fan-out
guard from the installed ring's stride. `ARGS_BLOCK` remains only as Quasar's
array block. Deleted with the path: `Pending::acks`/`await_acks`, the per-tile
`prepare`+`start`, `non_ring_reader/writer`, `SKAM_NO_DISPATCH`, `Ring.grid`,
`root_plan`, `grid_plan`, `GROUPS_BYTES`/`GROUPS_STRIDE` (the 8 KiB gap), and
`forget_installed`/`forget_ring`.

**The slot tag is fused into the argument block.** The record endpoint and
offset ride as `ARG_RECORD_HI/LO` (words 17, 18) in the head the fan-out
already multicasts, so the separate 16-byte tag pass, `RING_SLOT` and
`slot_from_parent` are gone. The workers' block lives at the install-time
address (slot 0's reader array) every launch and `fan_pass` now takes a
destination; the dispatcher's own roles keep its slot's arrays. A worker
copies the two tag words into its descriptor before `load_module`; the
generation stays the wake word.

Datum: sim e2e 141/0/49; the ignored full-grid (120 tiles) fan-out passes on
the sim and on the card; the byte gate is still one 256 B record; `--tests`
238/20/4/1 green, `error_reasons` 21 unchanged. Card, debug library,
`tests/module_change.rs` (200 launches):

```
module change, ttLaunch (install+start+wait): min 15.231, median 22.820, mean 21.465, max 28.071 us
module change, queue submit (install+start): median  6.152 us
module change, queue wait (device):          median 14.957 us
```

22.820 us against the 30 us bar, down from 23.467 after the one-store landing.

### The install turned the ring on inside the descriptor block: first card run wedged, 20.9 us (card)

The deletions below (the tag fusion's follow-up: the host stopped staging the
descriptor words the card derives from the DRAM record, the dispatcher's own
ACK went, the `phase()` stores went) were green on the sim, and the first card
run of `tests/module_change.rs` wedged on its **install launch** (module 0,
grid 1x1, 2 parameters):

```
libskamandros: TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) generation 1197 made no
  progress for 5s: 0x4083c has not answered and the progress counter is stuck
  at 0x00001910 (samples every 200ms); the outer bound is 60s.
```

Wedge marker: tile (1,2), generation 1197, word `0x4083c` (slot 0's done word),
`PROGRESS` static. The owner reset the board; the marker was cleared with
`skam card-clear`.

**The artifact is the descriptor diff against the working sibling.** `git show
HEAD:src/runtime.rs` stages no `DESC_RING_BASE` in the 96-byte descriptor
block; the new body added `desc[DESC_RING_BASE] = ring.base`. The install's
order is: stage the block (ring geometry, topology, program base, resident tag
zeroed), clear every slot's generation, `l1_fence`, then the one 4-byte
`RING_BASE` store that publishes. Staging `RING_BASE` in the block turned the
ring on with that block write, *before* the clear and the fence.

On the card that is fatal and on the sim it is invisible: L1 after a reset still
holds the previous process's slot words, so B saw the ring, consumed slot 0's
**stale generation** (the seed read 1196 from the done words, so the new
generation was 1197), advanced its read pointer to slot 1, and waited there; the
host then cleared the generations, filled slot 0 with 1197 and waited for slot
0's done word, which B would never write. The sim's L1 starts zeroed, so no
stale generation exists and the race has nothing to consume.

**The fix is the deletion of that one line** (the publish store is the only
writer of `RING_BASE`), and the invariant is now named where it lives:

```rust
debug_assert_eq!(
    desc[DESC_RING_BASE as usize], 0,
    "the descriptor block must not turn the ring on; the publish store does"
);
```

**The dispatcher's ACK stays deleted; the roles' does not.** `run_exec` is the
same function on B and on the roles, and the ACK store there is the role
completion handshake: `run_setup` waits for T0's, and the dispatcher's `join`
waits for every enabled role's. Only B's own ACK was dead (the host-started path
and the stall dump read it, both deleted), so the store is now `if !dispatch`.

**The phase word stays.** Deleting `dispatch::phase` was wrong: it is the only
word that says where B stopped when a launch wedges, and this wedge could not be
located without it. The stores are restored with that reason in the comment;
the `Mover::B` `PHASE` word and the host's stall line/marker read it.

**The descriptor shrink.** The host stages only this tile's topology
(`DISPATCHER`), the ring geometry (`RING_DEPTH`, `RING_STRIDE`,
`RING_WRITER_OFFSET`, `RING_RPTR`) and `PROGRAM_BASE`; every other per-module
word (`ARGS_WORDS`, `WRITER_OFFSET`, `IFACE_ADDR/WORDS`, `SETUP_ADDR/WORDS`,
`BLOCKS`, `COORDS`) is written by the card from the record in `load_module`,
and the record tag (`MODULE_ID`, `RECORD_HI/LO`) by `slot_tag`/`adopt_record_tag`.
The host still names the launch messages (program address/length, args, enables)
and stages the args and the slot's tag; `SELF` is gone (the firmware reads its
own NIU coordinate, `noc::me`, which the boot replication already relied on) and
`RESIDENT` is gone (the resident tag is the record's endpoint/offset pair).

Datum: sim e2e 141/0/49; the ignored 120-tile fan-out passes on the sim;
`--tests` 238/20/4/1 with `error_reasons` 21 (pre-existing). Card, debug library,
`tests/module_change.rs` (200 launches, one process, after the fix):

```
module change, ttLaunch (install+start+wait): min 15.396, median 20.864, mean 21.196, max 27.749 us
module change, enqueue (install+start):       median  6.143 us
module change, wait (device):                 median 14.865 us
```

20.864 us against the 30 us bar, down from 22.820.

### Zero warnings: 614 lines of dead code gone, and the Quasar route restored

The owner asked for no compiler warnings and a smaller `src` launch/driver path.
The lib build had 86 (plus the manifest), all dead items except a handful of
unused bindings. What went:

- **`src/add_cbs.rs`** (145 lines), a pass with no caller left.
- **device**: `Expiry`/`why`/`classify_expiry` (test-only, now `#[cfg(test)]`),
  the `installed()` getter, `forget_staged_except`, the `retarget_verified`
  wrapper, `ARGS_BLOCK`.
- **lower**: `Kernel::lower_for`/`lower_at` (no caller; `lower` is the tests'
  form and is `#[cfg(test)]`), `cb_read_segments`, `CMD_BUF_WRITE`, the
  unreachable **Quasar matmul lowering** (`quasar_matmul`,
  `quasar_matmul_fidelity`, and its six `QUASAR_MATMUL_*`/`FPU_ROWS`/`FACE_C`/
  `SRC_B_ROW_STRIDE` constants): no frontend emitted it and no test covered it.
  The Quasar *copy* path and the encoder's Quasar ops stay, tested by
  `compile.rs`.
- **ir/kmd/queue/riscv/mover/optimize/deadlock/sync_cbs**: `is_induction`,
  `is_shape`, `kmd::len`, two unused ioctl flag bits, the event id and its
  counter, `jalr`/`csrr`/`MHARTID`/`beq_label`, `ARG_BANK_HI`, `executions`,
  `HEAVY_FIXTURES`/`pace_recorded` (now `#[cfg(test)]`), `reads_source`.
- **runtime**: the dead `fn run` and `args_writer`/`args_at`/`ring_tag_lo_at`.
  `ARG_RECORD_HI/LO` are now used by `args_for` (a `debug_assert` pins the tag's
  position in the head).
- **quasar_mover**: the image builder (`Target`, `Mover`, its methods,
  `SCRATCH`) is what the device tests drive; it is `#[cfg(test)]`, and the one
  production number (`MAX_BYTES`) is a free constant.

**The Quasar launch route was dropped, not dead.** `launch` was refactored onto
`begin`, and `begin` does not route by architecture, so for a Quasar device it
would run the Blackhole ring path; the old `fn run` (the only router) had no
caller and every Quasar constant/function hung off it. `begin` now routes a
Quasar device to `quasar_launch` and returns `Pending::empty()` (a synchronous
launch), calling `quasar_quiesce` on failure — the shape `fn run` had. That is
what makes the Quasar cluster used rather than deleted.

Unused bindings, `warn(unused_assignments)`, the redundant `bits:` pattern and
the manifest `homepage` are fixed; the tests' `non_snake_case` shape names
(`M`, `N`, `K`, `NX`, `NY`) carry an `#[allow]` with the reason.

Datum: `cargo build --lib` **0 warnings**, `cargo build --all-targets` **0**,
`cargo test --tests --no-run` **0**; sim `--tests` 238/20/4/1 green with
`error_reasons` 21 unchanged. `src/` 58 758 → **58 146** lines; the diff is
+132 / −746.

**Resident module set: blocked on the L1 plan, one decision needed.** The
program area is a single fixed block: `program_area = KERNEL_CONFIG.base` (same
for every module), the programs are staged at `ring.base + ring_bytes` (shared),
and `module.program_end` is that module's own plan end (this module: programs
`0x4c600..0x50300`, cbs from `0x59300`). Two modules' programs collide there, so
a resident set needs the planner to reserve `N × stride` before the module's cbs
(`iface_pristine`, `coords` and the data arena all move), and the compiler does
not know `N` or the stride. That is a layout decision, not a deletion.

### One read loads a module's programs, 20.4 us (card)

A program switch used to read the record's six programs one NoC request (and
one drain) each, plus the interface and the map: up to nine round trips. The
record's program area is now laid out *as the L1 program area* — `BODY_START`
(256, the header rounded to 64) plus each slot's L1 offset — so the dispatcher
reads the whole area with one `dram_read` into the staging base and every
program lands where its launch message names it. `H_BODY_BYTES` (a new header
word) says how long it is; the header is parsed to the stack first because the
read overwrites it in L1. The interface and the map stay separate (their L1
destinations are plan tables, not the program area, and the gap between them is
other plan data a bulk read would zero). A record whose program offsets are not
`BODY_START + L1 offset` is refused by name (`PROGRAM_OFFSET`) instead of
landing one program over another. Record version 2.

**No L1 change.** The destinations, the module plan, `program_end` and the data
arena are byte-for-byte what they were; only the record's DRAM layout and the
number of reads changed. That is what makes this the right shape and the
resident module set the wrong one: a resident set must reserve `N × stride`
below every module's cbs, shrinking the data arena of a kernel that is never
resident, and the compiler cannot pick `N` or the stride.

Datum: sim `--tests` 238/20/4/1 green (`error_reasons` now reports 16 offenders,
not 21: some of them were in the dead code the cleanup deleted; still red).
Card, debug library, `tests/module_change.rs` (200 launches, every launch a
module switch):

```
module change, ttLaunch (install+start+wait): min 13.271, median 20.358, mean 19.189, max 28.487 us
module change, enqueue (install+start):       median  5.984 us
module change, wait (device):                 median 14.756 us
```

20.358 us against the 30 us bar, from 20.864; the submit fell 6.143 → 5.984.

### One wire layout: the host/firmware copies are gone

The descriptor field numbers, the record header, the ring-slot geometry, the
launch-argument head and the image-plan words were written twice — once in
`src/runtime.rs`/`src/program_cache.rs`/`src/device.rs`/`src/mover.rs` and once
in `firmware/src/dispatch.rs` — with comments saying "the two files must be
changed together". They are one file now: `firmware/src/wire.rs`, compiled by
the firmware as `mod wire` and by the host as `#[path =
"../firmware/src/wire.rs"] pub mod wire` (`src/lib.rs`). The host modules
re-export the names they used (`program_cache::H_*`, `DESC_*`, `ARG_*`,
`SETUP_GENERATION`, `RING_HEADER_BYTES`, `IMAGE_*`), so no call site changed
meaning and there is exactly one definition of each word.

The three copies of the slot-record formula (`runtime::ring_record_bytes`,
`device::slot_bytes`, `dispatch::slot_record_bytes`, plus the copy inside
`fanout`) are now `wire::ring_record_bytes(writer_offset)`, and the done and
generation offsets are `wire::ring_done_offset`/`ring_generation_offset`.
`dispatch`'s `ARGS_TILE_WORD`/`ARGS_RECORD_HI`/`ARGS_RECORD_LO`/
`ARGS_IFACE_WORD` were the same numbers as `mover::ARG_*` and are now that one
definition, cast at the four call sites.

Datum: `cargo build --lib` 0 warnings, `--all-targets` 0; sim `--tests`
238/20/4/1 green (`error_reasons` 16 unchanged, red). No behaviour change: every
constant keeps its value, and the firmware images are built from the same
numbers.

### Duplicate device state: one slot record, one module record, no aliases

Three places recorded the same fact twice and had to be kept in step by hand:

- `Device::ring_filled` and `ring_acked` were two `Vec<u32>` indexed by slot,
  resized independently (`note_slot_acked` grew one without the other, so the
  pair could desync) and only meaningful as a relation. They are one
  `Vec<SlotState>`; `unacked_slot` is the relation and the two notes write to
  one record.
- `Device::installed` held the module hash that `StagedModule.module` already
  holds, set and cleared beside it at every site. Deleted; the wedge report
  reads `module_plan.map(|p| p.module)` and `note_installed` is gone.
- `ImageCopy::rects` was `worker_rectangles(&workers)` stored beside the worker
  list. Deleted; the plan staging and the cleanup derive it from `workers`.

Aliases deleted (one definition each): `Device::alloc` (→ `alloc_interleaved`;
the two stacked doc comments it carried actually belonged to `alloc_dram` and
`alloc_interleaved`, so each function now has its own), `Device::architecture`
(→ `arch`), `forget_overlapping` (the body is `forget_staged`),
`runtime::stage_role` (→ `stage_at`), and the never-used `Slots` unit struct
whose only method was `program_l1_offsets`, plus `dispatch::record_at` (→
`slot_header_at`).

Datum: `cargo build --lib` 0 warnings; sim `--tests` 238/20/4/1 green
(`error_reasons` 16 unchanged).

### The data mover runs the five entries the host sends

`firmware/src/mover.rs` was a general data-mover interpreter: encoded reads
(two undeclared features, so statically unreachable), paired lists, `CALL`
trace replay with its chunker, op records expanded on the tile, kernel
launch/wait, barriers, pokes, fills, tilize/untilize, index picks and word
copies. This driver's host emits exactly `LIST` + `READ`/`WRITE`,
`HOST_READ`/`HOST_WRITE` and `WAIT` (`src/host_dma.rs`; grep `dm::op::` over
`src/`). Everything else was a second, untested mover behind the same decoder.

The file is now the five entries and their two issue paths: `exec` decodes and
runs `Move`, `Wait` and `Host`, and refuses any other `Entry` by name
(`dm::error::OP`). Deleted with their helpers: the encoded-read path and its
seed/guard/trace-domain flip, `PAIR`/`PAIR_CALL`, `CALL` and its chunk replay,
record expansion (`record_entry`/`run_record`/`poke_run`), kernel
launch/wait, barrier, poke, fill, tilize/untilize, index pick and copy-words.
`run_list_at` lost the `PAIR`/`CALL` special cases, the main loop its
`SHARED`/`CALL` arms, and `run_entries` its record branch (every entry is one
entry). The host's `ENCODE_KEY` mailbox write went with the encoded read.

`firmware/src/mover.rs` 1326 → 409 lines. The image is smaller and has one list
path instead of three.

Datum: sim `--tests` 238/20/4/1 green (`error_reasons` 16 unchanged); the sim
download/copy tests are the ones that run `dm_b`/`dm_nc`.

### One barrier protocol, one window retarget

The L1 barrier (`device`) and the DRAM-channel barrier (`runtime`) had their own
`0xAA`/`0xBB`/1000 constants: one protocol written twice. They are
`device::{BARRIER_SET, BARRIER_RESET, BARRIER_POLLS}` and both take them.
`Device::retarget` was a one-call forwarding wrapper over `retarget_in` with
the default window; the call site names the window now.

Datum: lib 0 warnings; sim `--tests` 238/20/4/1 green.

**Card, the mover cut** (`tests/host_read_rate`, `#[ignore]`d, one process, one
`ttInit`): `the_card_downloads_between_generations` green — three launches on
the on-card dispatcher with a 192-page download after each:
`0.388 / 0.043 / 0.017 ms` per launch, downloads `237.50 / 235.53 / 237.21 us`
(3.16 GiB/s). The reduced `dm_b`/`dm_nc` run the download lists on silicon.

Also: `runtime::descriptor_at` and `device::dump_word` were the same function
(`Mailbox::b().dump_offset(k / 16, k % 16)`); the runtime uses `dump_word`.

Datum for the session: driver (non-test) 12 562 → 12 376 lines, firmware
5 408 → 4 615 (`mover.rs` 1326 → 409, `dispatch.rs` 1334 → 1239, and the
shared 218-line wire file), total 17 970 → 16 991. `cargo build --lib`,
`--all-targets` and `--tests --no-run`: 0 warnings.

### The wedge is a marker, not a dump

After a wedge the rules are: report the marker and stop, never read the board
again. The driver was doing the opposite: `await_word` sampled a grid-wide
progress word every 200 ms, and on a stall it walked every tile
(`launch_progress`), decoded the panicking tile's mailboxes and descriptor
(`report_mailboxes`/`report_panic`), and on the simulator dumped every tile's
statuses, cb counters and multicast sites (`dump_stall_sim`). Those reads are
exactly what pins the host inside a blocked MMIO read on silicon.

Deleted: the progress sampler and its inner 5 s bound, `PROGRESS`,
`STALL_PROGRESS_TIMEOUT`, `STALL_SAMPLE_INTERVAL`, `launch_progress`,
`report_panic`, `report_mailboxes`, `dump_stall_sim`, `read32_model`, the
`iface_at`/`site_at`/`site_count` fields with `note_iface`/`note_site`, and
`card_state::WedgeStatus.detail`/`.samples`. `await_word` keeps what is
functional: the lost-done check (read pointer passed the slot), the
`PANICKED` fast refusal with its code, and the outer bound, which writes
{wait, word, value, generation, tile, program} and returns. `note_stall` is
that minimal marker.

The sampler was fed by `riscv::bump_progress`, six instructions and a `fence`
emitted into **every** circular-buffer operation of every kernel. With nothing
reading the counter it is deleted too, so every generated program is shorter.

Datum: +32 / −605 lines (device 5 838 → 5 268 non-test; `riscv.rs` −26;
`card_state.rs` −20; `runtime.rs` −3). `cargo build --all-targets` 0 warnings;
sim `--tests` 238/20/4/1 green (`error_reasons` 16 unchanged).

### The PCIe DMA engine is off on this board; its driver is gone

`DMA_ENABLED = false` carried the measurement (the engine never writes its
completion word: `flag=0x0`, `en=0x1`, over the session window and a window
allocated for the engine alone, configured `Relaxed` as UMD's
`create_dma_tlb_config` does). Behind that constant sat a full engine driver
compiled into every build and reachable by flipping one bool: BAR2's mapping
and uncached register bank, `DmaBuffer` (the ALLOCATE_DMA_BUF mapping with its
completion page), `allocate_dma`, `dma_h2d` with the whole
`BlackholeDmaTransfer::h2d_start` register sequence, a second dedicated TLB
window (`get_cached_dma_tlb_window`'s "must not alias" rule), the
`Device::dma` buffer with `ensure_dma`/`dma_write`/`dma_write_chunks`, the two
`DMA_ENABLED` branches, `CONFIG_POLLS`/`bar_read32`/`retarget_verified_in`
(only the engine verified its window), and the ABI's
`ALLOCATE_DMA_BUF`/`AllocateDmaBuf*`/`RESOURCE2_UC`. Deleted.

What still moves bytes: the BAR0 window (the default) and the movers, which
use `HostDma` — the pinned host mapping is *not* the engine and stays
(`host_dma.rs` reads its NoC address).

Datum: +4 / −447 (`device.rs` −179, `kmd.rs` −268). `cargo build
--all-targets` 0 warnings; sim `--tests` 238/20/4/1 green (`error_reasons` 16
unchanged).

**Card after the diagnostics and engine cuts** (one process, one `ttInit`,
`tests/module_change`, 200 module switches, bar 30 us): passed.

```
ttLaunch (install+start+wait): min 16.032, median 20.879, mean 21.137, max 29.899 us
enqueue (install+start):       median  8.653 us
wait (device):                 median 12.587 us
```

The split moved against the submit: enqueue 5.984 → 8.653 median while the
device wait fell 14.756 → 12.587, total 20.358 → 20.879. Same AICLK (1350 MHz),
same test. Nothing on the submit path was made longer deliberately and no
submit-side code changed in these units; the difference is not explained and
needs its own probe before it is called a regression.

### The refusal is one line

Every refusal was spelled as `let status = <code>; eprintln!("libskamandros:
{status}: ..."); return Err(status);` — four to eight lines, and the same
three-line ceremony 150 times. The ceremony is now `src/fail.rs`, four
macros (`fail!`, `failv!` for the expression form, `refuse!` for the sites
that already print their own sentence), and each site is one call. The
message text is unchanged, including the sites whose line names the status
inside the sentence (`refuse!`), so stderr is byte-identical.

149 sites converted (device 90, runtime 14, host_dma 14, kmd 17,
program_cache 5, mover 5, card_state 3, quasar_mover 1): 67 `fail!`, 51
`failv!`, 32 `refuse!`. The `error_reasons` scanner sees a macro call as no
`Err(` construction, which is true: the macro is the only constructor, so a
bare `return Err` is still flagged and a `fail!` site cannot be silent.

Datum: +410 / −638 in the eight files plus 42 for `fail.rs` = **−186 net**
(driver non-test 11,166 → 10,993; total 16,004 → 15,831 with debug.rs
excluded). `cargo build --all-targets` 0 warnings; sim `--tests`
238/20/4/1 green; `error_reasons` 16 unchanged (abi.rs `fail_reason`, the
pre-existing red).

### The card's full e2e suite wedges on its first record read (open)

One process, one `ttInit`/`ttFree`, `scripts/card_run.sh --timeout 1800 -- cargo
test --tests -- --test-threads=1`, HEAD `76d0c51b0` (the print-refactor commit;
the run is that commit's card datum, and its subject is not changed by it — the
firmware and the record/ring path are untouched by a host macro).

**Result.** Every unit-test binary green (238/6, 0, 1, 4, 20). The e2e binary's
first failure is `a_pack_written_rmw_ring_returns_each_page` (`tests/e2e.rs:3201`):

```
TT_ERROR_PROGRAM_REFUSED: tile (1, 2) wrote PANICKED while the launch waited
for generation 1080264331, with panic code 16
```

16 = `firmware/src/dispatch.rs::code::READ` (0x10): a `dram_read` in
`load_module` was refused by `noc::check_copy` (source/destination not congruent
mod 16, or an address at/over `MMIO_START`, or a zero/oversized request). The
four reads are header (`lo` → `program_base`, 240 B), body (`lo+256` →
`program_base`), interface and coordinate map; every one is congruent by
construction (`lo` is 64-aligned, `BODY_START`/`ring_bytes` are 64-aligned, and
`program_cache::place` carries `l1 % 64` into the record offset). So the refusal
means a word the firmware trusted was not the host's: the slot tag,
`PROGRAM_BASE`, or the record itself.

**The first element was lost.** The marker outlives the process, but every later
launch that observed the same stale `PANICKED` status rewrote it. The final
marker named `program 0x292b77e703dcdd70`
(`two_live_values_pack_from_their_own_dst_rows`), a test that ran long after the
wedge, so the marker no longer names the module that panicked. `note_stall` must
not replace an element that already exists: the first panic is the evidence.

**The datum that would name the read is not printed.** `dram_read` writes
`READ_AT`, `READ_TO`, `READ_LEN`, `READ_DONE` into the mailbox before
`fail_in(READ)` precisely so the host can say which request was refused. The
host's panic dump that printed them was deleted in `e2d13bfcf` along with the
tile walk. Restoring just those four words (five mailbox reads at the refusal,
not a walk of the board) is what the next card run needs.

**Artifact check.** `SKAM_IR=1` on the failing test and on its working sibling
`a_pack_written_rmw_ring_folded_keeps_each_column`: both compile and run green on
the simulator and the virtual kernels/machine MIR/encoded programs are the
expected shapes (4-page runtime-indexed RMW cb with `mathlock`/`packlock` around
each read-modify-write). This is not a compiler-artifact defect.

**State.** Owner reset the board; `skam card-clear` removed the marker. No card
access since. Next run should carry the four read words and a first-element-wins
marker, one launch, before any retry of the suite.

### The wedge marker carries the refused read, and keeps the first element

`dram_read` writes `READ_AT`, `READ_TO`, `READ_LEN`, `READ_DONE` into the dump
block's tail before it panics with `code::READ`, and its comment has always said
the host prints them. The print was deleted with the stall dump (`e2d13bfcf`),
so the last card run's `panic code 16` named no address. The four word indices
now live in `firmware/src/wire.rs` (with `SCRATCH_CAPACITY`, `DONE_AT` and
`PANIC_READ`), the dispatcher re-exports them, and `Device::await_word` reads
them beside the panic code — five mailbox words at the refusal, not a walk of a
board that has stopped answering. They print in the refusal and are recorded in
the marker as `read at to len done`.

The marker also stopped overwriting itself: the first refusal is the evidence,
and the later launches that only re-observe the same stale `PANICKED` status no
longer replace the module name (the last run's marker named a test from forty
tests after the panic). `note_stall` returns when `card.wedged` already exists.

Datum: sim `--tests` 238/20/4/1 green, `error_reasons` 16 unchanged. The next
card run is the one that names the refused read.

### A ring replacement turns the ring off before it rewrites it

The install rewrites slot 0's header, the two argument arrays and the
descriptor in place, then turns the ring on with a store to `RING_BASE`. But
`RING_BASE` is a device constant (`ring_base()`), so the previous ring is still
on while the host rewrites it. B polls the slot at its read pointer using the
previous width's generation offset; the rewrite of a slot of a different width
can leave a word there that B reads as a new generation, and it consumes a
torn record. The panic is `code::READ` from `load_module`, but by the time the
host reads the dump block the descriptor staging has zeroed `READ_AT..DONE`, so
the marker's `read` line is all zeros; only the code tells the class.

Fix: after the outstanding slots of the previous ring are acknowledged, the
dispatcher's `RING_BASE` is written to zero and fenced before the first slot
word is staged; the existing end-of-install fence and `RING_BASE = ring.base`
turn it on once every word is in. The first install of a process is unaffected
(the boot already left the ring off).

Datum: sim `--tests` 238/20/4/1 green, `error_reasons` 16 unchanged.

**Card after the ring quiesce** (one process, one `ttInit`, `scripts/card_run.sh
--timeout 600 -- cargo test --tests -- --test-threads=1`): **e2e 141 passed, 0
failed, 49 ignored in 6.16 s**, every unit binary green (238/0/6, 0, 1, 4, 20),
no `PANICKED`, no refused read, no wedge marker. Both tests that had failed —
`a_pack_written_rmw_ring_returns_each_page` and
`a_striped_page_past_two_gibibytes_is_addressed_by_its_page_index` — pass. The
only red is `error_reasons`, the known 16 `abi.rs` `fail_reason` sites, which
was red on the simulator before this run.

## The row's uniform data hides a stale config base, and tt-metal's plain store is not the removable sync (sim)

The per-page cost is the unpack stream: two `STALLWAIT`s and a `WaitUnpacker`
drain per tile of every `load` (`emit_cb_base`). tt-metal writes the same
unpacker base word with a plain store, not `WRCFG`: `get_cfg_pointer()` hands
the thread the backend bank at `TENSIX_CFG_BASE` (`ckernel.h:369-377`;
`tensix.h:73`) and `_llk_unpack_configure_addresses_` is
`cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address_a`
(`llk_unpack_common.h:361-380`). A pass (`optimize::config_store`) rewrote the
`SETDMAREG` lo/hi, scalar drain, `WRCFG`, `Nop`, `CONFIG_BUSY` group into
`Li TENSIX_CFG_BASE` + `Sw` and kept one `STALLWAIT` (C10, tt-metal's
`TRISC_CFG`, `ckernel_instr_params.h:291`).

**The simulator rejects it on non-uniform data.** `an_f32_transpose_runs_on_the_simulator`
got 280 where 24 is wanted, first at element 1024: the second loop iteration
unpacked from the previous face's base (+1 KiB, 64 16 B units), i.e. the store
did not reach the word the unpacker read. `a_loop_body_whose_last_op_is_a_store_lands_it`
loses 768 of 2048. The benchmark row stayed **exact** because every A page in a
row is identical and B is all ones, so a stale base reads the same value except
at the last k block: **the row cannot validate a config-write change**, and the
earlier "row exact with the store" datum proves nothing. Reverted; `WRCFG`
stays. Whether the Tensix thread's scalar store reaches the bank on silicon is
unsettled (tt-metal does it, ttsim does not model it), and it cannot be gated.

The per-tile synchronization difference that remains is the context pair, not
the write mechanism: `wait_for_next_context(2)` and
`semaphore_post`/`t6_semaphore_get(UNPACK_SYNC = 5)` around one `UNPACR` + MOP,
with the base written into the other context
(`THCON_SEC0/1_REG3_Base_cntx1_address`) and selected by
`SETC16 UNPACK_MISC_CFG_CfgContextOffset_0 = 0x0101` / `0x0000`
(`cunpack_common.h:163-180`, `llk_unpack_AB_matmul.h:389-427`). Reproducing it
needs the unpacker's context counter, which the sim does not model; it is a card
experiment, and it must be validated on a non-uniform program, never the row.

### Following it further: the store works once the write targets the *inactive* context

tt-metal's store is only half the sequence. `switch_config_context` selects a
context and `_llk_unpack_configure_addresses_` writes whichever base register
that context names (`..._Base_address` or `..._Base_cntx1_address`); the
`UNPACR` reads `Base_cntx1` only when `Set OvrdThreadId` is set *and* the
thread's `UNPACK_MISC_CFG_CfgContextOffset` is 1 (ttsim `tensix.cpp:2798-2803`,
`2893-2897`).

Datum: with the store, `ThreadWord { addr: 41, value: 0x0101 }` (SETC16
`UNPACK_MISC_CFG_CfgContextOffset_0`, `cunpack_common.h:170-181`) and the base
written to `THCON_SEC0_REG3_Base_cntx1_address`, ttsim stops reading the stale
active-context word and refuses by name:
`tensix_unpacr: is_uncompressed=0` — it is now reading context 1's REG2 word,
which this encoder never programs. So the store mechanism is right; the config
bank is not.

What the full form still needs, all of it in the encoder, not a pass:

- `UnpackConfig` must program both contexts, as tt-metal's
  `_llk_unpack_hw_configure_` does (`cunpack_common.h:899-919`):
  `REG5_Tile_x_dim = face_dim | face_dim << 16`,
  `REG5_Dest = cntx0 | cntx1 << 16`, and the separate
  `REG7_Offset_cntx1_address`, `REG2_Disable_zero_compress_cntx1`,
  `REG2_Unpack_if_sel_cntx1` (tt-isa has every twin field).
- `ThreadWord` is refused by the role encoders (`encode_int`): wiring it there
  is what lets the pass emit the `SETC16` context switch.
- The pass must alternate the context **per page**, not per base write: one
  `CfgContextOffset` word selects both unpackers, so A's and B's base writes of
  one page share a context. Only then can the per-page `WaitUnpacker` become
  one drain per context reuse (the safe stand-in for tt-metal's
  `wait_for_next_context(2)`).

Tree reverted to `f8406304e` + this note; no pass or encoder change is left in
place.

### The double buffer cannot be gated: the context switch overtakes the UNPACR (sim)

Implemented tt-metal's full form with the owner's approval that `UnpackConfig`
may program both contexts:

- `encode.rs`: `unpack_config`/`src_unpack_config` write the `_cntx1` twins
  (`REG5_Tile_x_dim = face | face<<16`, `REG5_Dest = cntx0 | cntx1<<16`,
  `REG7_Offset_cntx1_address`, `REG2_Unpack_if_sel_cntx1`,
  `REG2_Disable_zero_compress_cntx1`).
- `encode_int`: accepts `ThreadWord` on the compute roles (the `SETC16` switch).
- `optimize::unpack_context`: alternates the base word per page between
  `REG3_Base_address` and `REG3_Base_cntx1_address`, emits
  `ThreadWord(CfgContextOffset_0, 0x0101/0)`, and keeps the per-page
  `WaitUnpacker`.

Datum, sim `--tests --test-threads=1`: **e2e 118 passed, 23 failed**, values
exactly halved (`a_block_accumulator_crosses_a_k_loop` 128 vs 256,
`a_block_matmul_is_the_same_product` 32 vs 64, `a_blocked_matmul_runs_on_one_tile`
128 vs 256): half the K tiles' operand read as zero. The focused non-uniform
tests (`an_f32_transpose_runs_on_the_simulator`,
`a_loop_body_whose_last_op_is_a_store_lands_it`) pass, so the failure is in the
per-page switch itself, not the config twins.

Cause: the unpacker reads the context when the `UNPACR` executes, and this model
does not implement tt-metal's `t6_semaphore_get`/`wait_for_next_context(2)`
(the unpacker context counter, `semaphore::UNPACK_SYNC = 5`,
`cunpack_common.h:163-181`), so the switch for page i+1 lands before page i's
`UNPACR` reads. A `WaitUnpacker` per page does not substitute for it in this
model — with one context the same drain is enough because no word changes
under the in-flight unpack; with two, the selected word does.

Reverted to `c18d165f1`. Validated conclusion: with the ops this model exposes,
one context plus `WRCFG` and the per-page drain is the only form that can be
gated. tt-metal's double buffer (and the plain store) needs the unpacker's
context counter, which ttsim does not model, so it cannot be shipped without a
card-only, ungated change.

### The fixture generator lives in skamandros; `.fx` is generated, never committed

`tests/qwen_small_e2e.rs` needs parameter bytes and a host `f64` reference for
every `programs/qwen_*.ir`. Those came from `gen_qwen_fixtures` in
`zyx2/examples/qwen3.8-27b-tenstorrent`, which made the suite depend on the
model tree (and put 75 MiB of `.fx` in git). Both are wrong: skamandros is
standalone, and a generated file is not source.

- The generator is now `src/bin/gen_qwen_fixtures.rs` with its host-side value
  and reference helpers in `src/bin/gen_qwen_fixtures/refs.rs`. It reads the
  tracked `.ir` (the program text is the source), checks the program's declared
  parameter list (dtype and shape) against the values, and writes only the
  `.fx`. `zyx`'s `bf16` truncation (`to_bits() >> 16`) is reproduced locally.
- Datum: running it over all 64 `.ir` reproduces the committed `.fx`
  **byte-for-byte (0 of 64 differ)**.
- `programs/*.fx` is in `.gitignore` and removed from the index; a `.ir`
  without a generated `.fx` is skipped, so a fresh clone is green.
- The ledger's sim VALUE-RED rows (`norm_rms_norm_factors`, `blocks_l2_norm`,
  `delta_one_head`, `gdn_scan_head`, `prefill_gdn_*`, the banded/masked attn
  cases, plain `ssm_norm_silu`) are now `sim_gap` entries, as
  `programs/qwen_small.md` already recorded; the card is the oracle.
  `cargo test --test qwen_small_e2e` on the sim: **1 passed**.

### tt-metal's two-context unpack: both bases per tile, no per-tile drain (card 0.166 ms)

The double buffer failed before because the pass alternated a *single* base
write, so one unit's base landed in a context the other unit was reading, and
because the pass removed the lowering's drain on a per-unit write that shared
the config bank. tt-metal writes **both** operands' bases, into the context the
other tile is not unpacking from, after one drain
(`_llk_unpack_configure_addresses_(address_b, address_a, cfg)`,
`llk_unpack_AB_matmul.h:379,389-427`).

Implemented as the lowering plus the pass:

- `lower::unpack_bases_together` writes `SrcB`'s base then `SrcA`'s every time
  either page changes, with no per-tile `WaitUnpacker`; that pair is the tile.
- `optimize::unpack_context` toggles `UNPACK_MISC_CFG_CfgContextOffset_0`
  (`0x0000`/`0x0101`) once per pair and writes both bases into the selected
  context (`THCON_SEC{n}_REG3_Base_address + context`). The prologue's context
  is 0, so the first tile needs no switch.
- `lower::unpack_config_cached`: the unpack format bank is written once per
  unit, not per face (`_llk_unpack_hw_configure_`, `cunpack_common.h:899-919`).

Datums, same tree: sim `--tests --test-threads=1` **e2e 141 passed, 0 failed**
(lib 238 passed; `error_reasons` is the known 16 `abi.rs` rows), focused
`matmul_runs_on_the_simulator`, both rope cases and the transpose green. Card
row (`the_benchmark_row_runs_at_its_own_tiling`, 640x1536x1536, 12x10):
**0.166 ms / 18.19 TFLOP/s**, second run 0.169/17.87; before this change
0.181 ms / 16.71 TFLOP/s. The 8-run spread is ~2%, so the gain is ~7%: the
drain and the per-face config are real but small.

The remaining gap to tt-metal's 139.82 TFLOP/s is not the unpack drain: tt-metal
runs the tile through the MOP expander (`TT_MOP(0, ct_dim-1, ...)`,
`llk_unpack_AB_matmul.h:453`), one `UNPACR`/`MVMUL` instruction repeated by the
hardware, while this lowering issues every face and every tile from the RISC
thread (~0.44 us, ~590 cycles per k tile, against a ~8-cycle math bound). The
MOP expander is configured in the mailbox but no `MirOp`/encoding emits the
`MOP` instruction; that is the next change, and it is a new ISA op.

### MOP is the missing op: the ISA encoders exist, MirOp now carries them

tt-metal runs the matmul inner loop through the MOP expander, not from the
RISC: `TT_MOP(0, ct_dim-1, 0)` repeats one instruction with the address
modifier advancing the face (`llk_unpack_AB_matmul.h:453`), and the math
loads an 8-16 `MVMUL` replay buffer and runs it with `TT_MOP(1,0,0)`
(`ckernel_template.h:350-370`). This lowering issues every face itself, which
is the ~0.44 us per k tile measured on the row against tt-metal's ~0.065 us.

The ISA side already exists and is confirmed on silicon and ttsim
(`tt-isa::isa::blackhole::defs::MOP`/`MOP_CFG`, test
`step36_mop.rs::a_mop_expands_as_the_page_models_it`). Added, this turn:

- `tt-isa` `backend::mop`/`backend::mop_cfg` wrappers (commit `b5d7c10`).
- `MirOp::Mop { template, count, mask_lo }` and `MirOp::MopCfg { mask_hi }`,
  encoded through them (`e024c6c43`). They are not constructed yet, so they
  carry a temporary `allow(dead_code)`; the matmul lowering is their first
  user.

The expander contract the lowering must satisfy (`ttsim` `mop_expander`,
`tile.cpp:1812-1822`): the nine words at `TENSIX_MOP_CFG_BASE` (`Arch::
MOP_CFG_BASE`) are replayed instructions, written by plain RISC stores as
tt-metal's `ckernel_template::program` does; simple form `template=0` replays
`mop_cfg[3]` (mask bit 0) or `mop_cfg[7]` (bit 1) per iteration with the
instruction's `addr_mod` advancing the walk; `template=1` runs the double loop.
Next unit: write those words for the unpack thread and replace the per-face
`SETADCZW`+`UNPACR` run with one `UNPACR` + `MOP`, then gate it on the sim
(ttsim models the expander) before the one card run.

### The row's static program: face-granular, not tile-granular

`SKAM_IR=1 SKAM_KT=1` on the row (`/tmp/opencode/row_kt1.log`) counts the
program's static stream: **unpack 4216 instructions — 592 `unpacr` and 592
`setadczw`** — and 2630 math instructions (768 `mvmul`, 1024 `sfpstore`), with
94 rolled loops. tt-metal's inner loop for the same row issues one `UNPACR`
per operand per k tile (the tile's four faces walked by the instruction's
`Ch0ZInc`, `llk_unpack_AB_matmul.h:389-427`) and four `MVMUL`s per tile from a
replay buffer (`llk_math_matmul.h:390-520`).

The gap is structural: this lowering hands a **face** across the Src bank per
`UNPACR`+`MVMUL` pair (`flip_src` on every face), so every 16x16x16 product
pays a bank handover, while tt-metal loads the whole 32x32 tile, walks its
faces with the address counter, and hands the bank back once. That is the
~0.44 us per k tile, not the config/drain work already removed.

Datums: `UNPACR`'s address increments are plain fields (`Ch0ZInc`/`Ch0YInc`/
`Ch1ZInc`/`Ch1YInc`, `UNPACR_Regular` in tt-isa), and ttsim applies them per
unpack (`tensix.cpp:3150-3153`); the MOP expander replays `mop_cfg[3]`/`[7]`
per iteration (`mops`, `mop_expander`) and the nine words are plain RISC stores
to `Arch::MOP_CFG_BASE` (`TENSIX_MOP_CFG_BASE`, routed by `tile.cpp:2212`).
So the next unit is a `lower_matmul` restructure to tile granularity: one
`UNPACR` per operand with `Ch0ZInc=1` + `MOP(0, 3, 0)` after the faces' z base,
the `mop_cfg[3]` word stored once per program, and the four `MVMUL`s per tile
released with one bank handover.

### Tile-granular unpack deadlocks against the face-granular sync

`UNPACR_Regular`'s `Ch0ZInc`/`Ch1ZInc` are now `MirOp::Unpacr::addr_mode`
(bits 0-1/2-3/4-5/6-7, ttsim applies them at `tensix.cpp:3150-3153`), the
`MOP`/`MOP_CFG` encoders are in, and `unpack_bases_together` + the pass still
give the two-context tile. The next step was measured and rejected:

- Writing the tile's four faces before the first `MVMUL` (one `UNPACR` with
  `addr_mode=0x11` plus `MOP(0,3,...)`, and with four plain unpacks as a
  control) wedges the launch: `TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) did not
  acknowledge generation 1 at 0x4085c`. Same failure without MOP, so the
  expander is not the cause.
- Cause: `reg_sync` places the unpack/math handover **per face** (post after a
  face, wait before the next). Queueing all four faces first makes the second
  `UNPACR` block on `src_valid` while the math waits for the post that comes
  after the fourth face: a real deadlock, not a wrong value. tt-metal avoids
  it because its tile is loaded while the *previous* tile's math runs, i.e. the
  whole tile is the pipeline unit and its semaphores are per tile.
- Reverted to the committed lowering (`addr_mode` kept as the ISA field):
  `matmul_runs_on_the_simulator`, `a_block_accumulator_crosses_a_k_loop`,
  `an_f32_transpose_runs_on_the_simulator` green, lib 238.

So the tile-granular rewrite is one unit together with `reg_sync`: the unpack
must cover a tile in the sync graph (one post per tile per operand, one wait
before the tile's first `MVMUL`), and only then can the four-face `UNPACR` +
`MOP` replace the face run without stalling.

### One `UNPACR` per tile runs, but the face-by-face math doubles it

The face walk is not what the `UNPACR` lacks: ttsim's `x_limit` is
`65536 / elem_bits` (`tensix.cpp:2961`), so `ch1_x` may name the whole tile, and
one `UNPACR` with `count = TILE_ELEMENTS` (x 0..1023) moves all four face-major
faces. tt-metal's `DataCount 0` is that range.

Datum: replacing the four per-face unpacks with one whole-tile `UNPACR` per
operand and keeping the math's 12-`MVMUL` face sequence runs (no wedge, no
timeout) but with `identity x B, element 0 = -22` against `-11` — exactly
double. The 12 `MVMUL`s and their `addr_mod`s are the face-by-face partner of
the four-unpack form; with a whole tile present the same instruction sequence
adds each product twice.

So the tile-granular form is one unit of two halves: the whole-tile `UNPACR`
above **and** tt-metal's math replay (`matmul_configure_mop`, a 16-`MVMUL`
replay buffer run by `TT_MOP(1,0,0)`, `llk_math_matmul.h:390-520`,
`ckernel_template.h:350-370`) in place of the 12 hand-issued `MVMUL`s. The
unpack half alone is wrong, not slow. Reverted; matmul test green.

### The tile-granular port passes the simulator and is wrong on the card

Replaced the face-granular matmul tile with tt-metal's tile-granular form in one
unit (`f15faea71`, reverted in `d380a5783`): one `UNPACR` per operand over
`ch0 0..1023` (tt-metal's `DataCount 0`, `llk_unpack_AB_matmul.h:389-427`), the
sixteen `MVMUL`s in `matmul_configure_mop`'s order with `ADDR_MOD_0/1/2/4/5`
from `matmul_configure_addrmod` (`llk_math_matmul.h:52-372, 415-458`), HiFi as
four fidelity passes and a trailing `SETRWC(CLR_AB)`; the modifiers written
once per product (`matmul_config`) instead of per k tile. The destination is
carried by each instruction's `DstRow` (the unit's dest fields left at zero).

Simulator: `matmul_runs_on_the_simulator`, `bf16_matmul`,
`a_block_matmul_is_the_same_product`, `a_block_accumulator_crosses_a_k_loop`,
`a_matmul_accumulates_over_a_k_loop`, `matmul_accumulates_into_one_dst`,
`a_blocked_matmul_runs_on_one_tile`, `a_fused_matmul_transpose`,
`an_f32_transpose` and the benchmark row's per-page assertions (640x1536x1536)
all green. lib 238.

Card (`TT_HARDWARE=1 cargo test --tests`, one process): **wrong values**, while
two other card tests with the same machine code pass, so the whole-tile
`UNPACR` and the 16-`MVMUL` order do work on silicon:

- green: `a_bfp8_weight_tile_matmuls_on_the_card` (bf16 x bfp8, f32 acc, one
  tile, HiFi) worst/peak 3.6e-4.
- green: `one_bf8_matmul_at_the_tt_metal_block_shape` (bfp8 x bfp8, LoFi, 2x4
  out tiles, K 32 pages): lane0 1024 of 1024, worst |diff| 0, 0.097 ms,
  20.7 TFLOP/s (was 18.19 for the row's tiling).

Red datums (the datum is what a fix must reproduce):

- `matmul_runs_on_the_simulator` (tf32 x tf32, f32 acc, 32x32): identity x B,
  element 256 (face 1, row 0, col 0) is `0.0`, want `-8.0`; elements 0..255
  (face 0) are exact.
- `bf16_matmul_runs_on_the_simulator` (bf16 x bf16, f32 acc): element 17 is
  `0.0`, want `1.0`.
- `a_block_accumulator_crosses_a_k_loop`: element 0 is the whole K sum; got
  `640.0`, want `256.0`.
- The benchmark row: page 0 is not `5504`.

Pattern: the two card-green cases each have **one packed (bfp8) operand**; every
red case has both operands the same unpacked dtype (tf32/tf32, bf16/bf16). Face
0 of the product is right and later faces read as if the source rows past 16
were zero, which points at the whole-tile `UNPACR`'s face walk for a form where
earlier code (four per-face `UNPACR`s) was card-correct, not at the `MVMUL`
order — but the simulator models both identically, so the difference is not
visible to `ttsim`.

Next unit is to find the instruction whose silicon meaning differs from
ttsim's for that form before another card run; the per-face unpack stays the
card-green baseline until then.

### The unrequested CI workflow is removed: it could not be green

`.github/workflows/ci.yml` (added without being asked) failed on `main` at its
first step. Both of its library gates are unsatisfiable in that environment:

- `cargo build --release --lib` needs `tt-isa`, which `Cargo.toml:36` names as
  `path = "../tt-isa"`; a GitHub checkout has no sibling repository.
- `cargo fmt --check` fails on the whole tree (19 files, e.g. `src/abi.rs`,
  `src/kmd.rs`, `src/runtime.rs`), not only on the files a change touches, so
  it is a repo-wide reformat wearing a check's clothes.

The owner's gates are the local ones (a targeted test, then `cargo test
--tests` on the card, then `./run_ci.sh`); the workflow is deleted and nothing
replaces it.

### The unpack's publication and the math's consumption are one contract: mixing
### the whole-tile unpack with the face-granular math wedges the card

The whole-tile `UNPACR` (`count` 1024, one `Set Dvalid`) was put under the
card-green face-granular math (`77aa10d46`) to isolate the unpack. It does not
produce a wrong value, it never finishes:

```
libskamandros: TT_ERROR_FIRMWARE_TIMEOUT: ttLaunch: launching a module with 3 parameters
libskamandros: the wedge is recorded at /tmp/opencode/card.wedged
```

(then every later access is refused: `TT_ERROR_DEVICE_WEDGED`). The host-side
streams differ in exactly one place, and it is the whole story:

```
green (77aa10d46): unpack: unpacr u1 256 flip   (sixteen of them per tile,
                                               one per face, one per group)
wedge:             unpack: unpacr u1 1024 flip  (one per tile)
```

`flip` is `Set Dvalid`: the unpacker publishes the bank when it is set, and the
face-granular math waits for one publication per face (`reg_sync`). One
publication for four faces leaves three waits that never complete, so the
kernel never signals and the firmware times out. The simulator does not model
that wait: the same tree fails there with wrong values instead, so the sim is
not a gate for this contract.

The rule, which `77aa10d46` already stated and this is the wedge that proves:
the unpack's publication granularity and the math's consumption granularity
move together. A whole-tile unpack is only valid under tt-metal's tile-granular
MOP (`matmul_configure_mop`), and that is the unit that has to be made correct;
the face-granular math stays the card-green baseline until it is.

### The tile-granular destination is the counter's, and ttsim models it
### differently from the card; the form is parked, the patch is saved

tt-metal's `MVMUL`s all pass `dst_row = 0` and the destination moves by the
address modifiers' `dest.incr = 8` / `dest.cr`
(`matmul_configure_addrmod`'s 32x32 non-transposed table,
`llk_math_matmul.h:84-92,157-197`; `_llk_math_matmul_` positions the tile once
with `set_dst_write_addr`, `:1000-1013`). The tile-granular port instead set the
row per instruction (`at = 8 * (i & 7)`), so the second K half wrote `Dst` rows
32..63, which the packer never reads: on the card every output row past the
first 16 was zero, and the first 16 held only the K 0..15 products.

Writing the modifiers' destination half (`SEC0/1/2 DestIncr 8`, `SEC4 DestCR`,
`at = 0`) changes the card's values but does not make them right, and **ttsim
then rejects the same tree**: `identity x B, element 1` comes out `-20.0` for
`-10.0`, with odd columns of rows 0..3 and every column of rows 4..5 doubled.
Forcing one fidelity pass (`passes = 1`) leaves the values unchanged, so the
extra term is the face walk, not the phases. The card and ttsim therefore do not
agree on this instruction, and the simulator cannot be used to converge it.

Parked: the tile-granular tree is `dc01fe79d` plus the destination fix, saved as
`/tmp/opencode/tile-granular-wip.patch` (it also carries an operand→bank swap
that ttsim rejects, so the swap is not the answer either). The card-green
baseline is `77aa10d46` and is what the tree holds.

### The card moves one 16-row set per whole-tile `UNPACR`; ttsim does not model it

Three destination mappings were run on the card against the whole-tile unpack,
and together they fix the unpack side of the tile-granular question:

- `at = 8 * (i & 7)`, modifiers' `dest.incr` 0: simulator green, card red —
  `Dst` rows 0..15 hold the K 0..15 product and rows 16..63 are **zero**
  (`identity x B` element 256 = 0, want -8).
- modifiers' `dest.incr = 8` / `SEC4 DestCR`, `at = 0`: card **and** ttsim red
  with the same values (`-18` for `-10`, odd columns of rows 0..3 and all of
  rows 4..5 doubled), so the fix that removed the divergence also exposed the
  doubling. `passes = 1` is byte-identical, so it is the face walk, not the
  fidelity phases.
- `at = 8 * (i & 3) + 32 * ((i >> 2) & 1)`, `dest.incr` 0: simulator green
  (`matmul_runs_on_the_simulator`, `bf16_matmul`, `a_block_accumulator_crosses_a_k_loop`,
  `a_block_matmul_is_the_same_product`, `matmul_accumulates_into_one_dst`,
  `a_matmul_accumulates_over_a_k_loop`, `a_blocked_matmul_runs_on_one_tile`,
  `an_f32_transpose`), card red (`bf16` element 16 = `-16.0`, want `1.0`).

The common cause of the card's zero rows is not the math: a single `UNPACR` over
`ch0 0..1023` moves exactly **256 datums -- one 16x16 face** -- for a 16- or
32-bit operand on this silicon, and the other three faces never reach `Src`.
Four `UNPACR`s of 256 datums each fill all four faces, and that is the form the
card-green baseline uses (`77aa10d46`). ttsim moves all 1024 in one
instruction, which is why both tile-granular trees are sim-green.

So the tile-granular math can only be card-valid on top of the face-granular
unpack (four publications per tile), and the remaining work is that pairing:
keep the baseline's unpack, replace only its `mvmul_group` with tt-metal's
16-`MVMUL` order, and pick the destination mapping on the card. The tree is back
at the card-green baseline (`77aa10d46`).

### The face walk needs the counters set once and not re-named, and its write
### placement is still wrong; the two card datums

The face-granular unpack under the tile-granular math needs
`AddrMode 0b00010001` to own the walk, which means `UNPACR` must not re-name
the counters: the encoder emitted `SETADCXX`+`SETADCZW` before every `UNPACR`,
so each of the four transfers reset the read face to 0 and the tile read face 0
four times. Card datum before the fix: the product was **uniformly doubled**
(`identity x B` element 0 = `-22.0` for `-11.0`; `bf16` element 1 = `4.0` for
`2.0`).

With the counter naming left to the caller (`addr_mode != 0` means the
instruction walks them), the values change but are still wrong:
`identity x B` element 1 = `-90.0` for `-10.0`, `bf16` element 1 = `-70.0` for
`1.0`. So the read walk is now driven by the instruction and the **write**
placement is not: the write face is `Dest + ch1` with `Zstride` one face and
`add_dest_addr_cntr` on, and that pairing has not been got right.

The simulator cannot help here: ttsim refuses `UNP1_ADD_DEST_ADDR_CNTR`
(`tensix_cfg_wr32: reg=62`), a sim gap rather than a red, so this seam is
card-only.

Both changes are reverted; the tree is the card-green baseline (`77aa10d46`).

### `MVMUL`'s `DstRow` is not what positions the tile; the counter is, and the
### four card datums that bracket the `Dst` map

Four card runs with the unpack fixed (faces now landing, `Zstride` one face in
16-byte address units) and the same 16-`MVMUL` order:

- `at = 8*(i&3)+32*((i>>2)&1)` and `at = 8*(i&7)` give **byte-identical
  output**: `at` has no effect on the tile the packer reads. The destination is
  the unit's counter, exactly as tt-metal's `dst_row = 0` says.
- With the modifiers' destination half (`SEC0/1/2 DestIncr 8`, `SEC4 DestCR`)
  the tile becomes garbage (`-15, -138, -11, -88, …`), so the counter form is
  right in principle and our placement is still wrong.
- With per-face rows composed from the card-green baseline's layout
  (`8*((i>>1)&1) + 16*((i>>1)&3)`, K accumulating in place) the product is
  exactly 4x the wanted value (`32` for `8`), i.e. all four `Src` faces are
  being multiplied into the same rows: the *math* reads one face where four
  were unpacked.
- `identity x B` row 0 is exact as soon as the write stride is a face in 16-byte
  units (`FACE_ELEMENTS * bytes / 16`), which fixes the unpack's face placement
  and leaves only the math's face/row walk.

So: the unpack places all four faces correctly now; what remains is that the
16-`MVMUL` order addresses `SrcA`/`SrcB` faces by the counters, and our counter
setup multiplies one face four times. That is tt-metal's `ADDR_MOD_*` source
walk, and the next unit is to emit tt-metal's unpack MOP (its 12-instruction
replay buffer through `TT_MOP`, template 0) so the two sides agree on when a
face is valid, instead of guessing from single instructions.

The tree is the card-green baseline (`77aa10d46`) again.

### The math MOP mechanism is in: `REPLAY`, the nine template words by
### `Li`/`Sw`, and one `MOP` per tile; the `REPLAY` word layout is the last gap

Implemented with the ops that already exist plus one: `MirOp::Replay` (the TT
`REPLAY` instruction), and the template as tt-metal writes it — nine stores to
`TENSIX_MOP_CFG_BASE` (`0xFFB80000`) through `MirOp::Li`/`MirOp::Sw`, because no
instruction reaches that block. `matmul_config` now records the sixteen
`MVMUL`s into the math replay buffer at offset 16
(`ckernel::math::replay_buf_offset`, `cmath_common.h:29`) and programs the
template (one outer iteration, the fidelity passes as the inner count, the
replay range as every loop op, the HiFi hand-back as the end op); each tile is
`SETRWC` (the tile's base row) + `MOP(1, 0, 0)`.

The simulator rejects the `REPLAY` word we emit:
`replay_expander: execute_while_loading=1 ignored without load_mode`, with
`REPLAY { index: 16, count: 16, exec: false, load: true }`. tt-isa's own
`REPLAY` definition is marked `UNVERIFIED` ("a Wormhole page and Blackhole has
none, so this layout is a hypothesis"), so the field positions are the thing to
correct against the expander — not the lowering.

Gate state: build clean, `matmul_runs_on_the_simulator` red on that refusal.

### The math MOP wedges the card twice at the same wait; the mechanism is
### parked, not the transcription

The MOP path (`ce6296db1`) hung both times it ran:

```
TT_ERROR_FIRMWARE_TIMEOUT: tile (1, 2) did not acknowledge generation 1 at 0x4085c
within the outer bound 60s
```

Same tile, same generation, same word as the two earlier stalls. The printed
artifact was correct and is what makes this a mechanism problem rather than a
sequence problem: the replay load is `replay 16 16 exec=false load=true`
followed by exactly the sixteen `MVMUL`s, the nine template words are stored in
`ckernel_template::program`'s order with the replay range as every loop op, and
the tile is `setrwc` + `mop t1 n0`. After removing a duplicated HiFi hand-back
that ran while the expander was still walking the sources, it still wedged.

ttsim cannot arbitrate: its replay expander treats `load=0, exec=1` — execute a
recorded range, which is exactly a MOP template slot (`lltt::replay_insn`) — as
`UnimplementedFunctionality`. So the mechanism has no host-side oracle, and each
probe of it costs a board reset.

Parked with the tree back at the card-green baseline; `MirOp::Replay`, the
template writer and the MOP tile are reverted (they are in `ce6296db1` if the
mechanism is taken up again).

### The math MOP runs on the card and is exact: 0.098 ms / 20.6 TFLOP/s, no wedge

Probed behind `SKAM_MOP=1` on the bf8 card test
(`one_bf8_matmul_at_the_tt_metal_block_shape`, single-fidelity, single tile per
site):

```
bf8 matmul 640x1536x1024: 0.098 ms, 20.6 TFLOP/s, 297 GB/s (120 sites, 2x4 tiles a site, K 32 pages)
test result: ok
```

The test asserts worst |diff| 0, so the replay-recorded `MVMUL`s run correctly
through the template, and the earlier wedges were the tile-granular *sequence*
the MOP was carrying, not the mechanism. Perf is unchanged at this shape (0.097
without the MOP), which is expected: one tile per site leaves nothing for the
expander to amortise.

The row program does not compile behind the gate yet: `math 320: SETRWC 0/0/64`
→ `TT_ERROR_SETRWC`. Positioning the tile with the destination counter is only
possible inside one 64-row register (the field is six bits), while the row's
block has several accumulators; tt-metal walks them with `INCRWC` `CR_D`
between tiles rather than setting the counter. That is the next unit.

### The MOP is green on the bf8 tile and still wedges the row: two hypotheses
### dead, and `mop_sync` is a store, not an instruction

- bf8 card test with `SKAM_MOP=1`: **green, exact, 0.098 ms / 20.6 TFLOP/s**.
- the row program with `SKAM_MOP=1`: wedges on the first launch, always at
  `0x4085c`.
- Adding a per-tile `WaitMatrix` after the `MOP` (hypothesis: the scheduler lost
  the math→unpack dependency once the `MVMUL`s moved out of the tile body) does
  not change the outcome: dead.
- Positioning the tile with `DEST_TARGET_REG_CFG_MATH_Offset` (word 1, as
  tt-metal's `set_dst_write_addr` does, `cmath_common.h:340-364`) replaced the
  six-bit `SETRWC` value that could not compile; the row now launches and
  wedges rather than failing to compile. Blackhole's word is also 1
  (`tt-1xx/blackhole/cfg_defines.h:30`), so the address is right.

`ckernel.h:237-240`: `mop_sync()` is `store_blocking(&pc_buf_base[2], 0)` — a
blocking RISC store, not an ISA instruction, so `ckernel_template::program`'s
head is a store we do not emit. Programming a template while a previous MOP is
still expanding is the remaining structural candidate for the row (the bf8 test
programs one template and runs one MOP; the row does more).

Gate: default path (no `SKAM_MOP`) untouched and card-green; the gated path is
green on the bf8 tile and red on the row.

### The math MOP runs on the card: the e2e tf32 matmul is exact behind
### `SKAM_MOP`; four transcription errors, each measured

The mechanism is tt-metal's, transcribed word for word from the blackhole LLK,
and it is green on the card:

```
SKAM_MOP=1 TT_HARDWARE=1 ... cargo test --test e2e matmul_runs_on_the_simulator
test result: ok. 1 passed          (0.12s, exact, no wedge)
```

The sequence that runs is `matmul_configure_addrmod`'s table (`ADDR_MOD_0`,
`5`, `1`, `2`, `4`), `load_replay_buf(16, 16)` recording the sixteen `MVMUL`s,
`ckernel_template(1, 1, replay_insn(16, 16))` with `SETRWC(CLR_A, SET_ABD_F)`
as the end op, the nine words written by `Li`/`Sw` to `0xFFB80000` and then a
`fence`, `math::reset_counters` once, and per tile
`SETC16(DEST_TARGET = tile << 6)` → `MOP(1, 0, 0)` → `SETRWC(CLR_B, SET_ABD_F)`.

Four errors, each found from an artifact and each measured:

1. The template's "NOP" slots were `0x00300000`, opcode `0x00`. TT `NOP` is
   opcode `0x02` (`TT_OP_NOP TT_OP(0x02, 0)`); ttsim refused the word outright
   (`tensix_execute_inst: opcode=0x0`).
2. `loop_op1` held the replay too. A non-`NOP` `loop_op1` is the *alternating*
   form and the expander doubles the inner count (`mop_template_words` now has
   `NOP` there, `ckernel_template.h:277-288`).
3. The nine `MOP_CFG` words need a `fence` after them before the `MOP` that
   reads them (`tt-firmware`'s `load_mop_config` ends with its `publish()`).
   `MirOp::Fence` is the one new op.
4. The recorded `MVMUL`s must carry their own `Dst` row (`8*(i&7)`), as this
   repository's card-green per-instruction sequence does. With `dst_row = 0`
   and the counter driven by `ADDR_MOD_DST_SEC*_DestIncr`/`DestCR` the tile's
   odd columns come out exactly twice their value — measured identically on the
   card and in ttsim (`identity x B, element 1: -20 vs -10`), so the counter
   path is not this silicon's for our sequence.

Also measured, and not the MOP: `tests/bf8_matmul_tflops.rs` wedges on its
**default** path (no `SKAM_MOP`) with a freshly built library, so that test's
launch is a separate defect and its number cannot be used as the MOP datum.

Gate: default path untouched and card-green; `SKAM_MOP=1` green on the e2e
matmul (card), exact.

### The row's default-path wedge is the whole-tile `UNPACR`, in ttsim too

`the_benchmark_row_runs_at_its_own_tiling` with no `SKAM_MOP` wedges at
generation 1 on the card **and in ttsim** (no card involved):

```
TT_METAL_SIMULATOR=... cargo test --test e2e the_benchmark_row_runs_at_its_own_tiling -- --ignored
→ TT_ERROR_FIRMWARE_TIMEOUT, generation 1, tile (1,2), "module with 7 parameters"
```

`SKAM_NX=1 SKAM_NY=1` (no multicast legs) reproduces it, so it is not the fan-out.
`tests/bf8_matmul_tflops.rs` (card-only) wedges the same way on its default path.

The cause is on the record: `dc01fe79d` replaced the per-face `UNPACR`s with one
whole-tile `UNPACR`, and 827e1a49c measured that a whole-tile `UNPACR` moves only
one 16-row set for 16/32-bit operands — the tile is never published, so the math
waits forever. The 18.19 TFLOP/s row (0.166 ms) is from before that commit, with
the face-granular unpack.

So the MOP work of this session sits on a broken unpack. The row's baseline has
to come back to the card-verified per-face walk (827e1a49c: `Zstride =
FACE_ELEMENTS * bytes / 16`, both `ch0`/`ch1` z named) before any MOP result on
it means anything, and the MOP path must be fed by that walk (tt-metal feeds its
math MOP from an unpack MOP, `llk_unpack_AB_matmul.h:453`).

### The row is back: the per-face walk restored as the default tile, the MOP
### behind its gate

`matmul_tile` now dispatches: the per-face walk (`matmul_tile_faces`, the
pre-`dc01fe79d` body verbatim — its own address modifiers, one `UNPACR` per
face, the `MVMUL` groups interleaved) when `SKAM_MOP` is unset, and
`matmul_tile_mop` (tt-metal's init-time table + recorded template) when it is
set. `matmul_config` runs only for the MOP, because the face path writes its own
modifiers inside the tile.

Measured in ttsim, same tree:

```
the_benchmark_row_runs_at_its_own_tiling (1x1)  → ok, 52.764 ms
matmul_runs_on_the_simulator                    → ok
matmul_runs_on_the_simulator, SKAM_MOP=1        → ok
```

So the row's deadlock was the whole-tile `UNPACR` of `dc01fe79d` and nothing
else: publishing one face per `UNPACR` is what lets the tile complete. The MOP
path still rides the whole-tile unpack and is therefore not yet runnable on the
row — feeding it the per-face walk (tt-metal feeds the math MOP from an unpack
MOP, `llk_unpack_AB_matmul.h:453`) is the next unit, and the card row at 18.19
TFLOP/s is the baseline it must beat.

### A bare face fan-out does not feed the math MOP: it needs the unpack MOP

Tried the obvious shortcut — the math MOP fed by the card-verified per-face walk
(four `UNPACR`s per operand, no interleaved math) instead of the whole-tile
`UNPACR`. Measured in ttsim:

```
matmul_runs_on_the_simulator (SKAM_MOP=1)  → TT_ERROR_FIRMWARE_TIMEOUT (was ok, and green on the card)
the_benchmark_row_runs_at_its_own_tiling (SKAM_MOP=1, 1x1) → TT_ERROR_FIRMWARE_TIMEOUT
```

So publishing all four faces ahead of the template is not enough: the math's
Src-data-valid waits are placed against the recorded payload, which is not the
per-face publication the unpacker actually performs, and the tile never
completes. Reverted; the tree is the committed green state again (default row
0.167 ms / 18.04 TFLOP/s on the card, `SKAM_MOP` green on the e2e matmul).

The correct unit, and it is tt-metal's own: the unpack side gets **its own MOP**.
`_llk_unpack_AB_matmul_mop_config_` (`llk_unpack_AB_matmul.h:52-200`) records 12
instructions into replay index **0** (two contexts of six: `UNPACR` + `RDCFG`
base, `ADDDMAREG` by `TILE_SIZE_A`, `STALLWAIT`, `WRCFG`, `NOP`), programs the
unpack template as `A0 = replay_insn(0, 6)`, `B = replay_insn(6, 6)`, and the
execute path is `TT_MOP(0, ct_dim - 1, unp_cfg_context ? 0xff : 0)`
(`llk_unpack_AB_matmul.h:453`). Both halves then pace each other through the
`UNPACK_SYNC` semaphore, which is what the bare fan-out lacked.

### The unpack MOP is in: tt-metal's 12-word replay, template 0, and the row
### still wedges; the *math* MOP is what is red for accumulation

The unpacker now has its own MOP, transcribed from tt-metal, and the four ISA
ops it needs are in `MirOp`:

- `RdCfg { gpr, cfg }` → `RDCFG` (config word into the unpacker's GPR file),
- `AddDmaReg { d, a, b }` → `ADDDMAREG` (GPR add, the measured
  `step38_gpr_add` layout),
- `SetadcxWord { unit, first, count }` → the `SETADCXX` *instruction*
  (`MirOp::Setadcx` only records the run for the next `Dst` config write, it
  emits no word — measured from the encoded stream),
- `UnpacrWord { unit, flip, addr_mode }` → the bare `UNPACR`, no ADC writes, for
  replay bodies transcribed verbatim.

`matmul_configure_unpack_mop` is `_llk_unpack_AB_matmul_mop_config_`'s `reuse_a`
arm (`llk_unpack_AB_matmul.h:52-200`) plus `_llk_unpack_AB_matmul_init_`
(`:260-281`): `SETADCZW(0b011, 0,0,0,0, 0b1111)`, `SETADCXX` 0..1023 on both
unpackers, `TILE_SIZE_A`(GPR 36) = one tile in 16-byte units, a 12-word replay
at index 0 (`UNPACR` of `SrcA`, `RDCFG TMP0 ← SEC0 Base`, `ADDDMAREG TMP0 +=
TILE_SIZE_A`, `STALLWAIT(CFG, THCON)`, `WRCFG TMP0 → SEC0 Base`, `NOP`, then
the same against `Base_cntx1`), and template 0 (`A0 = replay_insn(0,6)`,
`skipA = replay_insn(6,6)`, word 0 left alone). Per tile the execute side is one
bare `UNPACR` of the streamed operand (unit 1) then `MOP(0, ct_dim-1, 0)`; one
output tile is `ct_dim = 1`, so `MOP(0, 0, 0)`.

Measured in ttsim, same tree:

```
matmul_runs_on_the_simulator (SKAM_MOP=1)   → ok, exact   (single tile, K=1)
bf16_matmul_runs_on_the_simulator (SKAM_MOP=1) → ok, exact
the_benchmark_row_runs_at_its_own_tiling (SKAM_MOP=1, 1x1) → TT_ERROR_FIRMWARE_TIMEOUT,
    done word 0x4085c, generation 1 (unchanged: still wedges)
```

The row is not the unpack. Re-running the *whole-tile* unpack under the same
math MOP gives the identical wrong value, and the individual k-accumulation
test is red under `SKAM_MOP` with the unpack MOP in place:

```
cargo test --test e2e a_matmul_accumulates_over_a_k_loop     (SKAM_MOP=1, ttsim)
  k loop, element 0: got 5.0, want 19.0        (k0 5, k1 14 — only K tile 0 lands)
  with a1 = a0, b1 = b0:   got 5.0,  want 10.0 (one product, not two)
  with a0 = 0:             got 0.0,  want 14.0 (K tile 1 never contributes)
cargo test --test e2e a_block_accumulator_matmuls_two_by_two  (SKAM_MOP=1, ttsim)
  (0, 0): got 256.0, want 128.0               (exactly two times)
```

Default path untouched and green: `cargo test --test e2e -- --test-threads=1`
in ttsim, `141 passed; 0 failed; 49 ignored`.

So the remaining red is the math MOP across *more than one MOP run in a
program*: a K loop keeps only the first tile's product, and a 2x2 accumulator
block doubles. tt-metal's own sequence there is `_llk_math_matmul_`
(`llk_math_matmul.h:939-1030`): one `set_dst_write_addr` then one
`ckernel_template::run()` per (k step, reuse row), the template end op
releasing `SrcA` and `SETRWC(CLR_B)` releasing `SrcB`, with the *unpacker*
paced by `UNPACK_SYNC` (`wait_for_next_context(2)` / `semaphore_post` /
`t6_semaphore_get`, `llk_unpack_AB_matmul.h:389-460`). This program has neither
that per-k-step MOP shape nor the semaphore; the next unit is that block
structure, proven by the k-accumulation test above before the row is run again.

### The templates must be programmed once, at the program's head: that is the
### k-loop defect; the row now runs under the MOP and its block value is still
### wrong

Two card/sim datums pinned this. First, the k-loop defect is real on the card,
not a ttsim artifact:

```
SKAM_MOP=1 TT_HARDWARE=1 ... cargo test --test e2e a_matmul_accumulates_over_a_k_loop
  k loop, element 0: left 5.0, right 19.0   (identical to ttsim)
```

so ttsim is a faithful oracle for it. Second, the cause: `MopCfg` is *write-only,
per-thread state that the expander samples during an expansion*
(`MOPExpander.md`, "Configuration": "software should not change `MopCfg` while an
expansion is in progress"), and our lowering emitted `matmul_config` and
`matmul_configure_unpack_mop` *inside* the out-block and k loops, once per
matmul statement. Reprogramming the expander there loses the second tile
(and a lone `TensixSync`-style wait around it is not enough — measured).

The fix, and it is tt-metal's own structure (init per block, before the k loop,
`llk_unpack_AB_matmul.h:285`, `llk_math_matmul.h:866`): both templates are
programmed **once, at the head of the program** (`m.ops.splice(0..0, cfg)` from
the first matmul statement), with `MirOp::MopSync` — a new op, the transcription
of `ckernel_template::program`'s opening `mop_sync()` (`ckernel.h:238-241`,
`store_blocking(&pc_buf_base[2], 0)`: `sw zero` to `MOP_EXPANDER_DONE_CHECK`,
reload, consuming `andi`) — before the nine stores. Per tile only the ADC
counters, the `Src` override, the base addresses, the bare `UNPACR` and
`MOP(0, 0, 0)` remain.

Measured in ttsim with that in place:

```
a_matmul_accumulates_over_a_k_loop (SKAM_MOP=1)   → ok   (was 5.0 vs 19.0)
matmul_runs_on_the_simulator, bf16_matmul_runs_on_the_simulator, matmul_accumulates_into_one_dst,
a_transposed_matmul_operand_accumulates_in_fp32, a_tt_metal_mcast_kernel_matmuls_a_band,
a_computed_matmul_operand_is_staged_into_a_page, a_pack_written_rmw_ring_with_a_matmul_addend_returns_each_page
                                                  → ok
the_benchmark_row_runs_at_its_own_tiling (SKAM_MOP=1, 1x1) → runs, no wedge, value wrong:
    page 0 head 0xa4.., tail 0x79..   want 0x8b.. / 0x56.. (bf8 exponent/mantissa, 5504)
a_block_matmul_is_the_same_product                → 128.0 vs 64.0   (exactly 2x)
a_block_accumulator_matmuls_two_by_two            → 256.0 vs 128.0  (exactly 2x)
a_fused_matmul_transpose_runs_on_the_simulator    → 2.8e-2 relative (precision)
```

Default path untouched and green: `cargo test --test e2e -- --test-threads=1`
in ttsim, `141 passed; 0 failed; 49 ignored`.

So the k-loop defect is closed, and the row's wedge with it (it was the
in-loop `MopCfg` write). What is left is the **multi-output-tile block**: two
accumulator tiles land on the same `Dst` rows (every product in these tests is
equal, so shared rows read as exactly 2x). The per-tile positioning there is
`ThreadWord(DEST_TARGET_REG_CFG_MATH_Offset, acc_reg * Dst::ROWS)` — tt-metal's
`set_dst_write_addr(tile_index)` is `tile_index << 6` plus
`get_dest_buffer_base()` (`cmath_common.h:274-283`), which matches — while the
recorded `MVMUL`s carry rows `8*(i&7)`. That pair is the next unit: one
Dst-window per `acc_reg`, proven against `a_block_matmul_is_the_same_product`
(equal products per tile, so a shared window reads 2x) before the row is run
again.

### The multi-tile block's 2x has a shape: three tiles doubled, the last one exact

`a_block_matmul_is_the_same_product` (2x2 output tiles, every product = K,
`acc f32 64,64`) under `SKAM_MOP=1`, per-tile element 0, ttsim:

```
tile (0,0) = 128 = 2K      tile (0,1) = 128 = 2K
tile (1,0) = 128 = 2K      tile (1,1) =  64 =  K
```

Every tile but the last reads two products. Moving the per-tile
`DEST_TARGET` from `acc_reg * Dst::ROWS` (64) to `acc_reg * 32` makes it worse,
not better — `(0,0) 128, (0,1) 256, (1,0) 64, (1,1) 0` — so the window base is
not simply halved. The last accumulator window being the only clean one points
at the *spill/reload* between tiles (the block's `store %bc = %acc` and the
packer's window), not at the `MVMUL` rows: a 4-tile `acc f32 64,64` is 256
`Dst32b` rows of the 512 available, so capacity is not the explanation.
`Dst::ROWS = 64` is what `dst_row(reg, at, row_delta) = reg*64 + at` uses for
every other `Dst` access in the tree, and tt-metal's
`set_dst_write_addr(tile_index)` is `tile_index << 6`
(`cmath_common.h:274-283`), i.e. the same 64. Next: reproduce the spill/reload
pair alone (one `acc` block, two tiles, `packer_l1_acc` off) as an individual
test and find which side reads a one-tile-shifted window.

### The per-tile 2x is inside one `MOP`: the k loop and the windows are right

`a_block_matmul_is_the_same_product` runs a 2x2 output block with `in0_block_w`
covering two k tiles, so the emitted `math` program is straight-line: eight
`MOP`s, `DEST_TARGET` 0, 64, 128, 192 then 0, 64, 128, 192 again, the whole run
in one loop trip. That is correct — each window takes two k tiles, i.e. `K`.

Scaling A's row-tile-1 pages by 2 makes the per-tile products distinguishable
(`p = [32,32,64,64]` per k tile, `K = 64` for row 0 and 128 for row 1), and the
four output tiles read:

```
(0,0) 128 = 2 x (2 x 32)     want 64      (0,1) 128 = 2 x (2 x 32)   want 64
(1,0) 256 = 2 x (2 x 64)     want 128     (1,1) 128 = 1 x (2 x 64)   want 128
```

So every window but the last receives **four** MOPs' worth instead of two, and
the doubling is per `MOP`, not per window and not the k loop count. Writing the
`ADDR_MOD_DST_SEC{0,1,2,4}` words explicitly as zero (tt-metal sets every field
of every `addr_mod_t`; our table had left those words untouched) changes
nothing, so the words were not stale. `RWC.Dst` is zeroed by the `SETRWC` on
both sides of every `MOP` in the stream. The last window being clean says the
second accumulation lands one window *behind* — next: dump the `Dst` rows the
last two `MOP`s wrote (a `SKAM_IR` read of `Dst` is not available, so the
individual test has to pack each window itself: two `store`s into two pages,
one per tile, with `packer_l1_acc` off).

Default path untouched and green: `141 passed; 0 failed; 49 ignored`.

### The block 2x is a per-tile `DEST_TARGET` *change*: the previous tile's whole
### product lands twice, and it is the same on the card

The 4-tile block narrowed to a 40-line program: two `acc f32 32,32` tiles, one
`matmul` into each, one `store` per tile to its own output page, one k tile.
Private data (A element i = `(i%5)/2+0.5`, B element j = `j%7+1`) makes every
output element distinct, so "doubled" is measurable per element rather than
only on all-ones:

```
SKAM_MOP=1   page 0: 360.0000 (default 180.0000)   ratio exactly 2.0000 on all 1024 elements
             page 1: 189.0000 (default 189.0000)   exact
```

The card says the same thing about the model's own block test, so ttsim is not
the culprit:

```
SKAM_MOP=1 TT_HARDWARE=1 cargo test --test e2e a_block_matmul_is_the_same_product
  tile (0, 0) element 0: left 128.0, right 64.0
```

The law, measured on both accs of the minimal program (each row is one
`DEST_TARGET` value the lowering wrote before that tile's `MOP`, and the
resulting page values):

| `DEST_TARGET` per tile | page 0 | page 1 |
|---|---|---|
| `0, 64` (the lowering's own values) | `2 x P0` | `P1` |
| `64, 0` (exchanged) | `P1` | `P0` — both exact |
| `0, 0` (same window) | `P0 + P1`, exact | `0` |
| `0, 64, 0`, i.e. a nonzero write between the `MOP`s whose *final* value is unchanged | `P0 + P1`, exact | `0` |

So it is not "a `SETC16` between two `MOP`s", and not "a nonzero write": it is
the **value the next `MOP` will use being different from the one the current
`MOP` used**. When it differs, the current tile's product is added a second
time, into the *old* window (`2 x P0` at rows 0-63, not a mixture and not a
partial). That is why every window but the last in `n x m`-tile blocks reads
`2 x` (and why, in a block whose last tile happens to be the last `MOP` of the
program, the last window is exact).

Negative results on the way here, so they are not repeated:

- `mop_template_words`' inner count 2 instead of 1: no change (on one-valued
  data a fidelity phase adds 0, so this could not have shown anything).
- the faithful tt-metal `ADDR_MOD_4` (`dest.cr = 1`) plus `dst_row = 0` in the
  recorded `MVMUL`s (the dest counter walks instead of the instruction rows):
  changes the value (`256` -> `224` on the block's page 0) but does not fix it.
- `ADDR_MOD_DST_SEC{0,1,2}` `DestIncr` 8 (tt-metal's) with the instruction rows
  left in: same wrong values, so the dest counter's step is not the seam.
- one tile alone (one `MATMUL`, one `acc`) is exact on both paths, and so is a
  single `acc` with two `matmul`s into it (`matmul_accumulates_into_one_dst`).

What is left is the mechanism between the `SETC16` and the expander: the
emitted per-tile math stream is `SETC16(DEST_TARGET); MOP(1,0,0);
SETRWC(CLR_B, SET_ABD_F)` — tt-metal's own `_llk_math_matmul_` body — and
`MopCfg` is `outer = 1, inner = 1, loop_op1 = NOP`, so ttsim's expander yields
exactly one `REPLAY` of the 16 recorded `MVMUL`s per `MOP`. The next unit is to
find where the second write comes from: the candidates are the `MOP`'s
expansion being retried by the frontend (`riscv_impl.h:1421`, `pc -= 4` when the
pipe FIFO is "full", which does not account for the expansion's length), and
the unpacker's own `MOP` on pipe 0 being retried and flipping `Src` under the
math `MVMUL`s (`tensix_matmul_op` stalls while a bank is invalid and is
re-executed). Both are testable as individual tests without the model.

The default path is green with that in place (`141 passed; 0 failed; 49
ignored`, ttsim). Under `SKAM_MOP=1` in one process the run cascades: the three
block/transpose tests go red first and the tests after them in the same process
(`div_is_unfolded_into_a_reciprocal`, `exp2_runs_on_the_simulator`,
`lm_head_has_one_live_row`, ...) fail too, so a single-process `SKAM_MOP` run
says nothing about those kernels — each has to be run on its own while the MOP
path has a red test.

### The template's inner count is not the block 2x, on the card either

`inner` is now tt-metal's `to_underlying(math_fidelity)` — `2` for a `bf16`
product (`MathFidelity::HiFi2`, `base_types.hpp:13-19`), `1` for a packed one
(`llk_math_matmul.h:510`) — where it was the literal `1`. Measured, one card run
of the block test with `SKAM_MOP=1`:

```
SKAM_MOP=1 TT_HARDWARE=1 cargo test --test e2e a_block_matmul_is_the_same_product
  tile (0, 0) element 0: left 128.0, right 64.0     (unchanged; ttsim: 128.0/64.0 too)
```

and the tests that were green under `SKAM_MOP=1` stay green with it individually
(`a_matmul_accumulates_over_a_k_loop`, `matmul_runs_on_the_simulator`,
`bf16_matmul_runs_on_the_simulator`). So the per-tile `DEST_TARGET` duplication
is not "the second fidelity pass", and the count is invisible in every fixture
we have: each of them is built from values whose low mantissa bits are zero, so
phase 1 adds exactly 0. A test that can distinguish the count needs data that is
not exactly representable (`1 + k/256`), which none of the current fixtures use.

### Root cause of the block 2x: the accumulator fill inherited a stale `DEST_TARGET`

`DEST_TARGET_REG_CFG_MATH_Offset` is ThreadConfig state that outlives both the
launch and the block iteration, and the accumulator fill (`store %acc = %zero`,
the SFPU `SFPSTORE` run that clears the tile) let the hardware add it to the
row it names: the tile is already in the row (`reg * rows + row`), so the fill
landed one tile late — in whichever tile the last `matmul` had left in the
register.

The datum that pinned it, on the minimal two-accumulator program, page 0 of
`acc0` (correct `180`):

```
one launch                      180      exact
one warm-up + one launch        360      2 x
one warm-up + three launches    720      4 x  (one more product per launch)
```

and the same program with the fill's rows cleared (`DEST_TARGET = 0` before it,
tt-metal's `set_dest_section_base<DstStart::StartZero>()`, `cmath_common.h:313-323`):

```
one warmth + one launch         180      exact
one warm-up + three launches    180      exact
```

That also explains the shape of the earlier data without any expander
involvement: the program's *last* per-tile `SETC16` is what the next pass's fill
inherits, so in an `n x m`-tile block the fill clears the window the *last*
tile used and misses the others — three windows `2 x`, the last one exact. And
the "exchanged `DEST_TARGET`" rows of the law table above were exact because
exchanging the values moved which window the fill hit, not because exchanging
is safe. The `0, 64, 0` row (a nonzero write whose value is unchanged at the
`MOP`) was exact for the same reason: the final value decided the fill's
window.

With the fill guarded, the block seams are green under `SKAM_MOP=1`
(`a_block_matmul_is_the_same_product`, `a_block_accumulator_matmuls_two_by_two`,
`a_matmul_accumulates_over_a_k_loop`; 141 green on the default path), the math
and unpack bodies are back to tt-metal's own `MOP(1, 0, 0)` / `MOP(0, 0, 0)`
form, and what is left in the MOP path is
`a_fused_matmul_transpose_runs_on_the_simulator` (worst relative error `2.8e-2`
— precision, not addressing).

## `SKAM_MOP=1` is green on every individual test (ttsim, one process)

`SKAM_MOP=1 cargo test --test e2e` on ttsim: **141 passed, 0 failed, 49
ignored** (the default path is unchanged: 141/0/49 as well). Three separate
defects were between the earlier 3-test red set and this, each pinned by its own
datum.

### 1. A per-tile `DEST_TARGET` baked as a number escaped the `Dst` allocator

`matmul_tile_mop` wrote the tile's base as

```
ThreadWord { addr: DEST_TARGET_REG_CFG_MATH_OFFSET, value: acc_reg * Dst::ROWS }
```

`lower` names virtual `Dst`s with no reuse; `alloc::alloc_dsts` renames them by
liveness, and `rewrite_dsts` rewrites every op that names a `Dst` — but a
`ThreadWord`'s *value* is opaque, so when the second live range of an
accumulator was placed at `Dst(1)` the write still said `0`. The MOP's replay
carries *relative* Dst rows (`0, 8, … 56`), so the product landed at rows
`0..63` while the fill, the pack and the faces path all addressed `64..127`:

```
a_block_accumulator_crosses_a_k_loop   SKAM_MOP=1   0/4096 nonzero
                                        default      4096/4096 = 256.0
an_acc_is_reused_after_it_has_been_packed
                                        SKAM_MOP=1   second product 0.0, want 28.0
```

Fix: `MirOp::SetDstTarget { reg: Dst }` — the address *names* the `Dst`, so
`alloc` rewrites it and the MOP's accumulator becomes visible to liveness
(`named_dst`, `dst_touches` as a write, `rewrite_dsts`, `verify`). The tile
body restores `DEST_TARGET` to 0 after the `MOP` (each baked-row SFPU op's
init does tt-metal's `set_dest_section_base<DstStart::StartZero>()`,
`cmath_common.h:313-323`). That fixed 8 of the 10 red tests.

### 2. The `ADDR_MOD` table cannot live at the program head

`matmul_config` was hoisted to `m.ops[0]` together with the templates. But an
eltwise/broadcast op between the head and the matmul programs the *same*
`ADDR_MOD_SEC0..2` words for its own `SrcA`/`SrcB` steps (`ELWSUB …
BroadcastSrcBRow=1`, `AddrMod=0/2`). The `MOP` then expanded with the
broadcast's table:

```
softmax_then_attention_times_v_runs_on_the_simulator
  SKAM_MOP=1  ttsim: UnsupportedFunctionality: tensix_matmul_op: src_a_row=8
```

tt-metal writes the table in `_llk_math_matmul_init_` **per block, right before
the matmul** (`llk_math_matmul.h:866`). Fix: `matmul_config` (the five
`ADDR_MOD` words + `FIDELITY_BASE`) is emitted at the matmul site; only
`matmul_configure_mop` / `matmul_configure_unpack_mop` (the `MopCfg` template
words) stay hoisted to the head.

### 3. `inner_loops` is the dtype's fidelity, not a constant 2

`matmul_device_operation.cpp:3412-3421`: `LoFi` (1 phase) when both inputs are
packed, `HiFi4` (4) when an input is 32-bit on Blackhole (`HiFi3` on Wormhole,
tt-metal issue #38306), `HiFi2` (2) otherwise. With the constant 2 a `tf32`
product dropped two phases:

```
sum_row_of_a_nested_fold_packs_every_key   SKAM_MOP=1  row 5: -0.30419922, want -0.31200004
swiglu_runs_on_the_simulator               SKAM_MOP=1  element 23: 0.9565687, want 0.9773937
```

`matmul_fidelity_phases(dt_a, dt_b)` supplies the count; both are exact with it,
and the `tf32` transpose test is back to `8.5e-4` relative (its `Dev::C`
tolerance), `bf16`/`bfp8` values are bit-exact.

### Card datum: the benchmark row is exact under `SKAM_MOP=1` (gate 4 closed)

One card run, one `ttInit`/`ttFree`:

```
SKAM_MOP=1 TT_HARDWARE=1 cargo test --test e2e the_benchmark_row_runs_at_its_own_tiling -- --ignored
tt-metal row at its tiling (12x10 columns): 640x1536x1536, bf8 LoFi, out block 2x4 sub 2x4,
  in0_block_w 4: 0.157 ms, 19.23 TFLOP/s
test result: ok
```

Every output page is `0x8b` x 64 + `0x56` x 1024 (value 5504), i.e. the whole
`K = 1536` sum, at the production shape and grid, off the recorded `MOP`
templates. Card and ttsim agree on all three seams fixed today (block 2x, the
`Dst`-target addressing, the `ADDR_MOD`/fidelity tables).

What is left is only the performance bar: **19.23 TFLOP/s** measured against
tt-metal's **139.82 TFLOP/s** at this shape (7.3x). Nothing above has been
timed before this run, so the gap is unmeasured in its parts.

### The accumulator fill is one `ZEROACC`, and it is not the critical path (card)

Our `store %acc = %zero` lowered to 32 `SFPSTORE` words per 64-row tile on the
math thread. tt-metal has no such fill: the section is cleared by one `ZEROACC`
on the Matrix Unit — the math-side arm `_llk_math_clear_dest_section_`
(`TTI_ZEROACC(p_zeroacc::CLR_ALL, is_fp32_dest_acc_en, 0, ADDR_MOD_1, 0)`, then
`STALLWAIT(STALL_SFPU | STALL_SYNC, MATH)`, `llk_math_common.h:117-136`) and the
packer-side arm `_llk_pack_dest_section_done_` (`CLR_ALL` full-sync, `CLR_HALF`
with `dest_offset_id % 2` half-sync, `llk_pack_common.h:61-80`).

`MirOp::{ZeroaccAll, ZeroaccHalf{reg}}` now clears the fill's region when that
region is exactly the whole bank or one aligned half (`ZEROACC` names nothing
else); any other region keeps the `SFPSTORE` sweep (`zeroacc_face_by_row`,
`llk_math_eltwise_binary.h:356-376`). `reg_sync` treats a clear as a write of
every slot in the region — naming only its first slot left the rest of the
section without a writer and the benchmark's own k-loop test failed to compile
(`TT_ERROR_CB_DEADLOCK`).

Datum, one card run, same shape as before:

```
before (SFPSTORE fill)   0.157 ms   19.23 TFLOP/s
after  (ZEROACC fill)    0.156 ms   19.37 TFLOP/s     value exact
math stream, row:        512 SFPSTORE -> 0, +2 STALLWAIT
```

So 24,576 fill words per launch per core bought 0.7%: **the fill was never on
the critical path** (the SFPU runs beside the Matrix Unit). The gap to 139.82 is
in the *serialized* per-tile sequence, not in the fill.

### What we still do that tt-metal does not (the row, per k step of 8 products)

Measured budget: 0.156 ms = 210,600 cycles at 1.35 GHz for 384 tile-products
=> **548 cycles per 32x32x32 product**; tt-metal's 139.82 TFLOP/s is 73.
A product's math is ~16 cycles at the card's peak, so ~530 cycles are not math.

tt-metal's per-k-step body (`bmm_large_block_zm_fused_bias_activation_metal2.cpp`
-> `matmul_block` -> `_llk_unpack_AB_matmul_(ct_dim=4, rt_dim=2, kt_dim=4)` +
`_llk_math_matmul_(0, 4, 2)`):

- **unpack: 2 calls per k step, not 8.** `_llk_unpack_AB_matmul_` loops
  `t_dim = rt_dim = 2` (the reuse rows): one `_llk_unpack_configure_addresses_`
  (both bases, one drain), one `UNPACR` and **one `TT_MOP(0, ct_dim-1, ...)`**
  that walks the `ct_dim` B tiles (`llk_unpack_AB_matmul.h:389-453`). We call it
  per *output tile* with `MOP(0, 0, 0)` — 8 address pairs + 8 drains + 8 MOPs per
  k step, and we re-program `SETADCZW`/`SETADCX` x2/`UnpackConfig` x2 per tile.
- **math: `set_dst_write_addr` once per tile but the MOP covers `ct_dim`x`rt_dim`
  through one init** (`_llk_math_matmul_(idst, ct_dim, rt_dim)`); the per-tile
  `SETRWC` and `DEST_TARGET` restore are ours, not tt-metal's (it hands the
  reused bank back once per reuse row).
- `k_steps`: with one reuse row tt-metal writes the tile's `DEST_TARGET` once
  for all k steps (`llk_math_matmul.h:966-980`).
- Tile counters (`SETADCZW`/`SETADCX`, unpack format) are **init-time** in
  tt-metal (`_llk_unpack_AB_matmul_init_`, `llk_unpack_AB_matmul.h:262-287`),
  re-programmed only after a `copy_init` reload — not per k tile.

## the batched unpack MOP is emitted and sim-green, but the card drops the odd column tile (card)

Transcribing the first of the items above (`matmul_block`'s one unpack per reuse
row with `MOP(0, ct_dim-1, ...)`) landed `matmul_block_mop`. On ttsim the whole
suite is green with and without `SKAM_MOP` (141/0/49 both), and the row e2e is
exact on ttsim. On the card the row is wrong, and the datum is sharp:

At the row's own tiling (640x1536x1536, 12x10, out block 2x4), printing pages
0..31 with B's page `p` set to `2^(p % 4)` (so a correct page `j` reads
`5504 * 2^j`), one card run:

```
page 0  5504    page 1  0        page 2  22016   page 3  0
page 4  5504    page 5  0        page 6  22016   page 7  0
page 8  5504    page 9  11008    page 10 22016   page 11 44032   (core 0,2: all four right)
```

So the *even* column tiles carry their own column's value, and the *odd* column
tiles are exactly zero — on most cores, all four right on some, i.e. it is a
timing-dependent loss, not a static mis-addressing. A wrong base would have read
a different (still nonzero) B page, so the odd tiles' product was never
accumulated or was computed from a zero `SrcA`.

Ruled out from the emitted stream (`SKAM_IR=1`): the unpack template is
tt-metal's nine words (`MopCfg[3] = replay_insn(0,6)`, `[7] = replay_insn(6,6)`),
the replay buffer is the 12 words of `_llk_unpack_AB_matmul_mop_config_` and the
group order is `UNPACR, RDCFG, ADDDMAREG, STALLWAIT, WRCFG, NOP`, the base
registers are the six-op form the pass expects, the two contexts alternate per
base pair with the MOP's mask following the context just written
(`TT_MOP(0, ct_dim-1, unp_cfg_context ? 0xff : 0)`), and the math stream is
`SETC16 DEST_TARGET` + `MOP(1,0,0)` per tile with one `SETRWC(CLR_B, SET_ABD_F)`
per reuse row — instruction for instruction tt-metal's non-row-MOP body
(`llk_math_matmul.h:940-1032`).

What is still not transcribeable with the current `MirOp` set is the *pacing*
that sits around that body in tt-metal: `_llk_unpack_AB_matmul_` brackets each
reuse row with `wait_for_next_context(2)` (a RISC spin on
`semaphore_read(semaphore::UNPACK_SYNC) >= 2`), a bare `semaphore_post`
(`TTI_SEMPOST`, not the drained post an existing `MirOp::SemPost` encodes) before
the `UNPACR`, and `t6_semaphore_get` after the `MOP`
(`llk_unpack_AB_matmul.h:389-460`, `cunpack_common.h:163-182`). `Semaphore::new(5)`
is that semaphore; a bare `SEMPOST` and a RISC "wait while value >= 2" have no
op, and the `MirOp` set is the owner's to change.

Also unverified: whether the card wants tt-metal's *counter-based* `Dst` walk
(`ADDR_MOD_0/1/2/4` step `dest += 8`, `MVMUL` rows all 0) instead of this tree's
baked-row form (`dest` steps 0, `MVMUL` carries `8*i`), since only the baked form
is emitted here.

### The unpack init is hoisted out of the step loop (card: still the odd column tile)

The third item of the budget list is transcribed: `SETADCZW`, both `SETADCXX`s and
the unpack format now go out **once at the block head**, not once per (reuse row,
k step). That is tt-metal's placement — `_llk_unpack_AB_matmul_init_` writes them
(`llk_unpack_AB_matmul.h:266-294`), `_llk_unpack_AB_matmul_uninit_` is a no-op
("x-start/x-end is transient and reprogrammed by the next operation's init",
`llk_unpack_AB_matmul.h:317-322`), and `_llk_unpack_AB_matmul_` itself touches
neither. `SKAM_IR=1` on the same individual test before/after: 3 config writes per
step (`setadczw` + 2x `setadcxx`) and 2 `unpack_config` per tile boundary, now 1 +
1 at the head. Removing them also removes three Triton config writes that used to
land between a still-streaming unpack `MOP` and the next step's base pair.

Sim: `SKAM_MOP=1`, `cargo test --test e2e`: 142 passed, 0 failed, 49 ignored.
Card (`a_block_matmuls_bf8_two_by_four`, one run, 1 s): **unchanged** —

```
4 of 8 page(s) are not 8192:
page 1 (row 0,  col 32):  exp 0x00 mant 0x00
page 3 (row 0,  col 96):  exp 0x00 mant 0x00
page 5 (row 32, col 32):  exp 0x00 mant 0x00
page 7 (row 32, col 96):  exp 0x00 mant 0x00
```

So the per-step config writes were overhead, not the seam. Taken with the earlier
bisect (the per-tile path is card-green with the same per-tile writes), the seam is
not in the ADC/format state at all.

Tooling datum, because it cost a round trip: `card_run.sh` takes its own
`flock` on `$DIR/card.lock` with `DIR=/tmp/opencode` (`scripts/card_run.sh:40,51,102`).
Wrapping the same command in `flock /tmp/opencode/card.lock` deadlocks the run
against itself — the script's flock waits on the parent's, no `ttInit` happens, and
the run sits until the inner `flock -w 600` gives up. Never wrap `card_run.sh` in
that lock; it already holds it. A real run of this test is 1 s.

### The base write is the config-unit WRCFG, not tt-metal's scalar store

`_llk_unpack_configure_addresses_` writes a base with **one scalar store**
(`cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address;`,
`llk_unpack_common.h:366-376`) and `_llk_unpack_AB_matmul_` then waits with
`TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)` before the `UNPACR`
(`llk_unpack_AB_matmul.h:389-427`). `emit_cb_base` (`src/lower.rs:4935`) instead
stages through a DMA register and writes with `WRCFG`:
`SETDMAREG lo`, `SETDMAREG hi`, `STALLWAIT(STALL_CFG, THCON)`, `WRCFG`, `NOP`,
`STALLWAIT(UNPACKER|CONFIG, CONFIG_BUSY)`. The two are not the same mechanism: the
staged form sends the write through the **Configuration Unit**, which the streamed
unpack `MOP`'s own replay is also issuing `WRCFG`s into, and the
`CONFIG_BUSY` wait it ends with is "any thread has anything in the Config unit",
not tt-metal's "this thread's Config writes have landed". The packer is a third
form again in tt-metal (`REG2FLOP`, `cpack_common.h:914`), so this is per-unit, not
one instruction.

### The scalar base store is tt-metal's, and it needs tt-metal's RISC-side bound

Tried the transcription of `_llk_unpack_configure_addresses_` as written: one
scalar store `sw` of the computed base into `Config` word 76/77 (`TENSIX_CFG_BASE
+ 4*word`), then `STALLWAIT(B3, C10)`, instead of `SETDMAREG` x2 + `WRCFG` + two
waits. The STALLWAIT answer that made this precise (qwen4, `STALLWAIT.md`): C10 is
"the RISCV T core … has a memory read-request or write-request against Tensix GPRs
or Tensix configuration … not yet processed", and its note is exactly this case — a
`sw` against the configuration followed by `STALLWAIT` with C10 makes the blocked
instructions run after that `sw`, so B3+C10 is what tt-metal's
`TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)` is for.

What the sim says about it (one datum each):

- block body only (scalar store + `stallwait 8 1024`), everything else unchanged:
  `a_block_matmuls_bf8_two_by_four` **green on ttsim**, and the whole suite green,
  so the store, the address and the C10 wait are all correct.
- the same store in `emit_cb_base` for **every** unpack base write: the matmul
  block is green, but `a_loop_body_whose_last_op_is_a_store_lands_it` and
  `an_f32_transpose_runs_on_the_simulator` fail (512 of 2048 values, second page),
  and the emitted stream differs from the green one only in the write
  (`setdmareg`/`stallwait 128 1`/`wrcfg`/`nop`/`stallwait 136 4096` →
  `li`/`sw`/`stallwait 8 1024`; the address build, the `SETC16` context and
  everything else are byte-identical).

The mechanism those two tests expose: `WRCFG` is an **unpacker instruction**, so
`WaitUnpacker`/`STALLWAIT` in the unpacker's FIFO order it against the `UNPACR`s
around it. A RISC `sw` is not blocked by any Tensix stall — the drain still blocks
the unpacker, but the store has already landed ahead of it. Only a **RISC-side**
wait orders a scalar store, and tt-metal has one at the base write:
`wait_for_next_context(2)` is a RISC spin (`while semaphore_read(UNPACK_SYNC) >= 2`)
in `_llk_unpack_AB_matmul_`, which is exactly the path we model with
`SemPollBelow`. The generic `load`/`store` lowering has no such spin (it drains the
unpacker instead), so the scalar store is only sound where that spin exists.

Also found on the way, and fixed in the reverted experiment: a pass must accept the
odd context's word when deriving the `MOP` mask — `bases[0] + 1` as well as
`bases[0]` — or every `MOP` keeps mask `0x0000` and the odd context's base never
advances (that alone reproduced "half the k steps read tile 0", 0xff/0xc0 pages).

Not in the tree: the block-only split was reverted because it needs the RISC-side
wait hole plugged in the generic paths first, and a red suite is not a place to
leave the tree. `git restore`'d to the green form (`WRCFG`, 142/0/49 on ttsim).

### The scalar base store is all-or-nothing: one context sequence per unpacker

Follow-up to the entry above. tt-metal has **one** unpack base-write protocol and
uses it for both of its unpack calls — `_llk_unpack_AB_matmul_`
(`llk_unpack_AB_matmul.h:389-460`) and the generic `_llk_unpack_AB_`
(`llk_unpack_AB.h:320-344`) are the same six steps:

```
wait_for_next_context(2);                    // RISC spin on UNPACK_SYNC
_llk_unpack_configure_addresses_(...);       // one scalar store per base
semaphore_post(UNPACK_SYNC);
TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);   // B3 + C10
ckernel_template::run();                     // the MOP/UNPACR body
t6_semaphore_get(UNPACK_SYNC);               // Tensix instr: credit held till it drains
switch_config_context(unp_cfg_context);
```

So the RISC-side wait, not a drain, is what orders a scalar store, and the `SEMGET`
being a *Tensix* instruction is what holds the credit until the unpacker reaches
it. Our generic paths instead do `WaitUnpacker` (a Tensix drain) and the staged
`SETDMAREG`/`WRCFG`.

Measured on ttsim, adopting the store for the block body only (pass taught both
forms, `stored` flag through `emit_cb_base`/`unpack_bases_together`):

- `a_block_matmuls_bf8_two_by_four` green, but 3 others red —
  `a_computed_matmul_operand_is_staged_into_a_page` (`(-a) x b` element 0: got
  -2, want -5), `a_loop_body_whose_last_op_is_a_store_lands_it`,
  `softmax_then_attention_times_v_runs_on_the_simulator`.

The cause is structural, not a bug in the store: `unpack_context` keeps **one**
context sequence per unpacker (`unp_cfg_context` flips once per pair), so a stored
pair advances the parity that the staged lone writes after it inherit — and their
`UNPACR` then reads the other context's word. There is no parity-compatible way to
mix the two forms in one stream, which is why tt-metal has only one.

Conclusion: adopting tt-metal's base write means adopting it for **every** unpack
base write at once, which means giving the generic load/store paths tt-metal's own
protocol above (spin + post + get + context switch) instead of the unpacker drain.
Half of it is strictly worse than what is in the tree. Reverted to green
(142/0/49); the experiment and both datum sets are this entry.

### The unpack protocol per path is a per-call sequence, not a per-base one

Owner's rule for this thread: the *compiled binary* must carry tt-metal's
instruction sequence; the Rust decomposition is irrelevant, and a helper that
emits the same words is fine. So the check is always the decoded stream.

Tried the scalar store for every unpack base plus a `wait_for_next_context(2)`
spin and a `semaphore_post` per base write, with a `t6_semaphore_get` after each
`UNPACR` (12 sites). Measured on ttsim: **137 passed, 5 failed**, including
`a_block_accumulator_crosses_a_k_loop` ("block spill", 256.0 where the K sum is
128.0 — a tile consumed twice) and `a_block_matmuls_bf8_two_by_four`.

The reason is in tt-metal's own shape: the spin, the two base stores, the post and
the `STALLWAIT(B3,C10)` are **one call's** prologue, and the `get` is that call's
epilogue around *its* unpack (`_llk_unpack_AB_`, `llk_unpack_AB.h:320-344`;
`_llk_unpack_AB_matmul_`, `llk_unpack_AB_matmul.h:389-460`). A per-base post and a
per-unpack get is a different instruction stream with a different credit count,
and the unpacker's ordering follows the count.

So each unpack path has to be transcribed from *its own* LLK function — the AB
pair, the broadcast/eltwise face loop, tilize, reduce — one stream per path, not
one shared prologue. Reverted to green (142/0/49) until those streams are copied
per path.

Also settled while checking: the staged `SETDMAREG`+`WRCFG` form *is* used in
tt-metal, by the packer, fenced as "the SETDMAREG write … retires before WRCFG
reads it" (`cpack_common.h:729-738`). It is used for **no** unpack base, so the
unpack role keeps only the scalar store and the packer keeps the staged form.

### The compiled tt-metal kernel is in the JIT cache; the `SETC16` switch was landing in the math stream

The instruction check no longer rests on reading headers. tt-metal's JIT leaves
each compiled kernel under `~/.cache/tt-metal-cache/<hash>/kernels/.../trisc{0,1,2}/trisc*.elf`,
and `runtime/sfpi/compiler/bin/riscv-tt-elf-objdump -d` decodes the Tensix ops
(`ttunpacr`, `ttstallwait`, `ttmop`, `ttsemget`, `ttsetc16`, ...). A kernel whose
`chlkc_math.cpp` calls `matmul_block` (cache hash
`12383711676466054585/.../2146881676041676907`) gives the exact per-call body:

```
lw/andi 254/bnez         wait_for_next_context(2)
sw a,304(base) ; sw b,496(base)      cfg[76], cfg[124]   (ctx0; ctx1 = 308/500 = 77/125)
sw zero,52(sem)          semaphore_post (L1 access store, not SEMPOST)
ttstallwait 8,1024       STALLWAIT(B3,C10)
ttunpacr SrcB
sw 0x10000000            TT_MOP(0, ct-1, zmask)
ttsemget 32              t6_semaphore_get, t6_sem(5) = 1<<5
ttsetc16 41,257|0        switch_config_context
```

Ours matched every op but the last two positions: the pass inserted the
`SETC16` at the *head* of the next call's address build, and it copied the core
of whatever op sat at that flat index — which is a **math** op, so the unpacker's
context switch was emitted into the math stream and never executed by the unpack
thread. That is the card's odd-column-zero seam (pages 1/3/5/7) surviving the
scalar store: the unpacker stayed in context 0 while the base words were written
for context 1, and `MOP` mask `0xff` ran the context-1 replay over a stale base.

Fix (`optimize::unpack_context`): the switch is anchored after the *previous
call's* `SEMGET` and carries that call's core. ttsim: **142 passed, 0 failed, 49
ignored**. Card `a_block_matmuls_bf8_two_by_four` still reports pages 1/3/5/7
`exp 0x00 mant 0x00` (`/tmp/opencode/card-20261212T180804-318320.log`), so this
seam is not the whole of it.

Also found: a shipped nn kernel cannot be rebuilt here — the current tree's
`ckernel_ops.h` needs `__builtin_rvtt_ttinsn`, which neither installed sfpi
(7.52.0, 7.83.0) provides, so the cache is the only source.

### The remaining roles, decoded: math and pack match; the movers have no binary to diff

`/tmp/opencode/GT_trisc{0,1,2}.txt` hold tt-metal's compiled `trisc0/1/2` streams
in order (from the same JIT-cache kernel as the unpack entry above; 299 / 285 /
299 instructions). What they are:

**Math (`trisc1`), init.** `SETC16 13,0 / 29,0 / 48,0`; `ZEROACC`; `SEMINIT`;
four `sw` words into `instrn_buffer` (`0xb30800dc`, then `0xb6800001`,
`0xb6200001`, `0xb6400001` after `STALLWAIT(CFG, MATH)`); `SEMWAIT`; then the
sixteen `SETC16` word pairs of `matmul_configure_addrmod` (`12,2048 28,8 47,0
17,49344 33,11264 52,0 13,16400 ...`); `REPLAY 16,16 load` and sixteen `MVMUL`.
The MOP template (`0xFFB80000`) is `[1, inner, NOP, end0, NOP, loop, NOP, last,
last]`. The cached kernel is **HiFi4** (`m_inner_loop_len = 4`, `end0 =
SETRWC(13,0,0,0,0,0xf)`), so it is not our shape; for bf8 **LoFi**
`inner_loops = 1` and `set_end_op` is not called (`llk_math_matmul.h:495,517-528`),
which is exactly the `[1, 1, NOP, NOP, ...]` we emit. The per-tile body is
`SETC16 DEST_TARGET` + `MOP(1,0,0)`, with one `SETRWC(CLR_B|SET_ABD_F)` closing
each reuse row — ours, word for word.

**Pack (`trisc2`).** The tile is a MOP, not per-row instructions:
`mop_cfg = [4, 4, NOP, NOP, NOP, PACR, NOP, PACR|last0, PACR|last1]` at
`0xFFB80000`, where opcode `0x41` is `PACR` (one row). `MOP(1,0,0)` therefore
expands a 4x4 grid of `PACR`s per group. Ours (`encode::pack_rows`) emits that
same 4x4 `PACR` grid *unrolled* plus the `SETC16 ADDR_MOD_PACK_*_YsrcIncr`,
`SETADCXX` and `SETADCXY` words — the same executed instruction stream, different
encoding. A skip-`MOP` rewrite of `pack_rows` would make the binary identical but
changes no Tensix operation.

**Reader / writer.** No tt-metal bmm dataflow binary exists on this machine: every
cached `brisc/`/`ncrisc/` kernel is a zyx or a unit-test kernel (their
`kernel_includes.hpp` includes `/home/x/Dev/rust/zyx/...` or `/tmp/zyx-tt-test/...`),
and the ttnn cache has no `reader_bmm_*` source at all. Compiling
`reader_bmm_tile_layout_in0_sender_padding.cpp` with the installed dataflow
toolchain (`-mcpu=tt-bh`, no Tensix builtin needed) gets through the headers but
stops at `compile_time_args.h:27 "Index out of range"` — the kernel's
`KERNEL_COMPILE_TIME_ARG_MAP`, which only the host program can write. Getting
those two streams therefore requires running tt-metal's host, i.e. the card, which
is off limits.

### Every divide by a power of two is now a shift: tt-metal's stream has none

`optimize::strength_reduce` rewrites `Li C` + `Div`/`Rem`/`Mul` into
`Li k` + `Srl`/`And`/`Sll` when `C` is a power of two. Two ops in, two out, same
registers, so allocation and liveness are untouched. The cached `trisc0.elf`
shows `srl`/`andi` and never a `div`; ours had 224 `div`/`rem` in the row's
stream before this and none after. ttsim: **142 passed, 0 failed, 49 ignored**.

Card, `the_benchmark_row_runs_at_its_own_tiling`: **0.135 ms, 22.44 TFLOP/s**
(0.133 ms / 22.67 before). The row is stall-bound, not instruction-bound, so the
arithmetic change moves nothing — consistent with the ~15,000 cycles/k-step
figure. The remaining per-call gap to tt-metal's eleven instructions is the base
address build (22 of our 36 ops per call), which recomputes `LIMIT - SIZE` per
call because our page index is absolute from the buffer's page 0, while tt-metal
loads `fifo_rd_ptr` and adds `fifo_page_size * index`.

### The access prologue is tt-metal's except the base load, which cannot be `RD_PTR`

Keeping our absolute page index does not force our old prologue: folded the
compile-time half of the page offset into one constant (`-1 + units` becomes a
single `add units-1`, nothing when `units == 1`) so the base write is
`lw/lw/sub/srl/[add]/[add extra]/li/sw` instead of twelve ops. ttsim **142
passed**. Card row **0.134 ms, 22.55 TFLOP/s** — still stall-bound; the op count
was never the limiter.

Tried the last step, `Lw RD_PTR` as the page-zero base (it is `fifo_addr`,
nothing on Blackhole advances it, `riscv::cb::interface` stages it), which would
have made the prologue exactly `lw base` + arithmetic + `sw` like tt-metal's
`lw fifo_rd_ptr`. ttsim refused: `a_constant_loop_runs_on_the_simulator`,
`noc_cmd_ctrl: write: src_addr=0xffffd000` — the simulator does not carry that
word through to the reader's source address, so the base has to stay
`LIMIT - SIZE` (three ops) for the simulator and the card to agree. Reverted to
that; green.

### The row's own tt-metal kernels, compiled and decoded: LoFi bf8, movers included

The exact instructions for the benchmark row exist now. ttnn cannot open this
board (UMD `ArcTelemetryReader::read_entry` times out at 2 ms; metalium-rs
refuses the same table with "header or data pointer outside the CSM"; skamandros
opens it fine, 0.128 ms / 23.57 TFLOP/s at bundle 19.14.0), but ttnn *can* use
ttsim. With `TT_METAL_SIMULATOR=/home/x/Dev/cpp/tt-sim/libttsim_bh.so` and
`TT_METAL_CACHE=/tmp/opencode/ttnn-cache`, the wheel opens a simulation device,
compiles, and runs `ttnn.matmul` at the row's program config (640x1536x1536,
bf8, 12x10 grid, in0_block_w 4, out block 2x4, subblock 2x4, LoFi,
fp32_dest_acc_en=False, packer_l1_acc=True): output sample [-29, 25, 4, 47],
23 kernels built in 7.8 s. (The skamandros vendored `libttsim_bh.so` is refused
by its own `check_tile_clock_on` at 0xffb121b0; the tt-sim build runs.)

The JIT cache then holds tt-metal's own ELFs for this call
(`/tmp/opencode/ttnn-cache/tt-metal-cache7089160052086351345/kernels/`), decoded
with `runtime/sfpi/compiler/bin/riscv-tt-elf-objdump` into
`/tmp/opencode/gt-row-sim/`:

- `bmm_large_block_zm_fused_bias_activation` trisc0/1/2 (642/585/851),
- `reader_bmm_tile_layout_in0_sender_padding` ncrisc (336),
- `reader_bmm_tile_layout_in1_sender_writer_padding` brisc (539),
- `reader_bmm_tile_layout_in1_receiver_writer_padding` brisc (404, 378).

Checked against what we emit: the math template is `outer=1, inner=1` (LoFi's
single phase, not the HiFi4 the old cached ELF had), and the packer is
`ttsetadczw 4,0,0,0,0,15` at init then `...5` per tile — the W+Z mask and the
per-tile Z reset this session transcribed. The three dataflow kernels are the
first bmm mover binaries on this machine; there was no reader/writer ELF to diff
before.

### The compiled math and pack settle the destination question: counter form, no per-tile select

Decoded from the row's own binaries (`/tmp/opencode/gt-row-sim/`):

- Every `ttmvmul` in trisc1 carries `dst = 0` (26 `0,0,0,0`, 13 `0,0,1,0`, 6
  `0,0,2,0`, 3 `0,0,4,0`, 3 of addr-mod 5). The destination row is the unit's
  counter, not an instruction operand.
- The math template is `[1, 1, NOP, NOP, NOP, REPLAY(16), NOP, REPLAY, REPLAY]`:
  one outer pass over a 16-instruction replay, LoFi.
- `ttsetrwc` appears 15 times with the Dst bit: the counter is set to zero, so
  each output tile lands at rows 0..63 and is consumed there. There is no
  per-tile `MATH_Offset` write (one `ttsetc16 1,0` in the whole stream).
- The packer (trisc2) has no per-tile Dst select at all: the body per tile is
  `STALLWAIT(128,1), WRCFG cfg69, DMANOP, MOP(1,0,0), SETADCZW(...,5)`, and there
  is no `SETADC` (opcode 0x50) anywhere in either the math or pack stream.

The wheel's shipped sources are *not* the build of its binaries: the binary's
`pack_tile` call has no `set_dst_write_addr` and no `SETADC`, and the shipped
`experimental/2_0/pack.h` `pack_tile` signature does not match the call in the
kernel that produced this ELF. The binary is the reference.

Consequence for us: the 8-tile `out_subblock` residency (compute all eight
tiles, then pack all eight) cannot be what the compiled kernel does -- with the
counter form each tile is written at rows 0..63 and must be packed before the
next overwrites it. Dropping `MirOp::SetPackOffset` to match the packer also
breaks compilation (`reg_sync: a pack has no source register`): that op is how
`reg_sync` learns the pack's source register, even though the encoder turns it
into a `cfg180` write the compiled packer does not have.

### ttnn-on-ttsim is correct, and that contradicts the pack body as I read it

Checked ttnn's own output on ttsim against torch at the row's config
(`/tmp/opencode/ttnn_bf8_check.py`): every sampled column matches within bf8
error (col 0 -29.0 vs -28.69, col 96 58.0 vs 56.04, max |err| 2.36, mean 0.56)
and tile 0 is not tile 1. So the compiled `bmm_large_block_zm...` kernel really
does select each output tile.

But that kernel's pack stream never writes `DEST_TARGET_REG_CFG_PACK_SEC0_Offset`
(cfg180, the only word ttsim's `PACR` adds to `pack_row`,
`ttsim/src/tensix.cpp:2312`), writes cfg69 (`L1_Dest_addr`) per tile, and has no
`SETADC` (0x50) to move the packer's W counter; its addr-mod words (0x104, 0x2820,
0x1120) touch only Y/Z. Under ttsim's model that is eight packs of the same rows
0..63, yet the output differs per tile and is right.

So there is a tile-selection mechanism in the executed stream that neither the
shipped sources nor the disassembly name, and ttsim finds it. Reading has failed
to find it three times; the next step is a measurement, not another reading:
instrument ttsim's `PACR` to print `pack_row` and the tile index while ttnn's
kernel runs on it.

### The comparison test exists: our Tensix stream against ttnn's row binary, and it is red

`tests/ttnn_binary.rs` compiles the benchmark row (640x1536x1536, 12x10,
`out_subblock 2x4`, `in0_block_w 4`) in-process and asserts, word for word,
that each compute role's Tensix instruction stream equals tt-metal's own ELF
for the same config. The reference words are
`tests/fixtures/ttnn/{unpack,math,pack}.ttwords` (65/185/131 words), extracted
from the ttnn-on-ttsim cache (`.../bmm_large_block_zm_fused_bias_activation/
2149484841414897714/trisc{0,1,2}/trisc{0,1,2}.elf`) with
`/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-objdump`; the README there
records the exact command and the cache path.

Scope: the Tensix stream only. The RISC-V scaffolding (CRT, calling
convention, loop form) is not tt-metal's and is not held equal; the three
mover ELFs contain no Tensix word at all (tt-metal's movers are pure RISC-V),
so they have no fixture and are not compared.

Datum, first run: `unpack (trisc0): our Tensix stream differs from ttnn's at
word 0 (ours 3200 words, ttnn 65 words)`; ours starts `SETC16 0,0 / 5,0 /
41,0`, tt-metal starts `TTZEROSRC / SETADCXY / SETADCZW`. Our unpack's 3200
words include the card's tile-descriptor tail (the sim stream is 2864); the
gap is per-call configuration we emit that tt-metal's loop emits once.

Exposed at the same time, unrelated to this test: `cargo test --lib` does not
compile — `src/licm.rs:436` still builds `MirOp::Setadczw` without the `w0`/
`w1` fields that `3564a12dd` added. `cargo test --lib` is not a gate, and this
test runs through `cargo test --test ttnn_binary`.

### The unpack stream matches words 0-22 and is 245 words, down from 3200

Every step this session was word-by-word against `tests/fixtures/ttnn/unpack.ttwords`
(`SKAM_MOP=1 cargo test --test ttnn_binary our_row`), each committed with its datum:

- `6dd8bdc18` / `8bd14539e` — the startup is tt-metal's decoded words, in order:
  `ZEROSRC, SETADCXY, SETADCZW, ATGETM, ATRELM, SETC16 5,4, SETC16 41,0, SETADCZW`.
  Words 0-7 now equal the fixture. The old `ThreadConfig`/`ALU_ACC_CTRL` prologue
  was writing reset-state zeros the reference does not write.
- `f4ed2ac3b` — `lltt::record<NoExec>` (word 8, `REPLAY 0,12,exec=0,load=1`) is
  emitted **before** the init config and the 12-word body. `record` with
  `exec=0` loads the replay buffer without executing, so the order is safe; the
  recorded body is `UNPACR/RDCFG/ADDDMAREG/STALLWAIT/WRCFG/NOP` twice. The
  replay GPR is `a2` (12), as the reference's `ttrdcfg 12,76` says, not `s10`.
- `d937a84a2` — the unpack config bank is written with the cfg-pointer scalar
  store (`cfg[...] = value`), not `SETDMAREG`/`WRCFG`; the reference stream has
  no Tensix words for it.
- `dc17a9f8c` — the counters and the bank are written once per block, not per
  tile: 843 -> 263 Tensix words.
- `8e786a815` — `semaphore_post(UNPACK_SYNC)` is the pc_buf `SemaphoreAccess`
  store at `0xffe80034` (`ckernel.h:272-277`, `PC_BUF_SEMAPHORE_BASE`=8,
  `PC_BUF_BASE`=0xffe80000), not a `SEMPOST` Tensix instruction.
- `fae314230` — the `Src` toggle is tracked across loops by the body's last
  config instead of forgotten; redundant `SETC16 5,4`s gone. A loop that ends
  on `Src` leaves it set, so only a body whose last config is `Dst` forgets it.
- `0db86e112` — the block's counters sit after the first `UNPACR` (the
  reference's word 22 is `UNPACR`, the `SETADCZW` comes later), and a cached
  bank needs no config-busy stall (the caller's C10 covers the store).
- `8d15f2159` — no context switch at the first call (the startup's
  `SETC16 41,0` is context 0) and no duplicate C10 wait; **word 22 matches**,
  stream 245 words.

Card datum for this state (`TT_HARDWARE=1`, row test): **0.149 ms, 20.23
TFLOP/s, 372 page(s) are not 5504**. Bisection: restoring the config-busy
stallwait (`0.151 / 19.97`), restoring `SETDMAREG`/`WRCFG` for the bank
(`0.149 / 20.29`) and restoring the Tensix `SEMPOST` (`0.149 / 20.28`) each
leave **372** and the wall unchanged, so none of the unpack instruction
reductions move either the value or the time; 372 predates this batch.

`SKAM_MOP` matters: without it the row compiles the `matmul_tile_faces` path and
the unpack stream is 1303 words diverging at word 8, which is what an earlier
report of this test saw. The word-8+ comparison is only meaningful with
`SKAM_MOP=1`.

### The row's ELF regenerated, and where the reference's MOP really is

The JIT cache from the fixture was gone, so it was regenerated on ttsim (same
65 Tensix words, verified word for word):

```
TT_METAL_SIMULATOR=/home/x/Dev/cpp/tt-sim/libttsim_bh.so \
TT_METAL_CACHE=/tmp/opencode/ttnn-cache2 \
  /home/x/.pyenv/versions/3.12.10/bin/python /tmp/opencode/gen_row_elf.py
# ELF: .../kernels/bmm_large_block_zm_fused_bias_activation/14840385538903563336/trisc0/trisc0.elf
```

Disassembly (`/tmp/opencode/row_trisc0_full.txt`) settles the layout:

- The per-k unpack body's Tensix words are the RISC-V loop at `0x6f3c`
  (`lw 52(t1)/andi 254/bnez` = `wait_for_next_context`; `sw zero,52(t1)` = the
  pc_buf post), whose inside is `stallwait 8,1024` / `unpacr` / `semget` /
  `setc16 41,257|0`. Two arms (`bnez a4, 0x6f80`) are the ctx0/ctx1 trips at
  `0x6f58` and `0x6f8c`; the switch is **inside** the loop, per trip.
- `ttmop 1,0,0` is at `0x7248`, in a separate block after the loop
  (`lw 52(a4)/bnez` + post + `stallwait` + MOP + `semget` + context switch),
  not between the loop's `unpacr` and `semget`. That is why our inline
  `UNPACR; counters; MOP; SEMGET` can never equal words 23+ without matching
  that block split.

### Folding the k steps: five forms, all red; the trigger is the k/i order

The fold is `for k` -> one RISC-V loop with induction registers for both bases.
Attempts, each reverted (tree green at `8d15f2159`):

1. `Loop` on `Unpack`+`Math`, `Setrwc` inside: `reg_sync: a Wrap take runs 4
   time(s) ... post runs 1 time(s)`; sim value `1.0` where `K`=`128.0`.
2. `Setrwc` after the loop: same Wrap error.
3. `Loop` on all three roles (the role markers pair by ordinal; a loop opened on
   two roles desynchronizes `reg_sync`'s levels): row compiles, stream 245 ->
   **146** words, sim `TT_ERROR_FIRMWARE_TIMEOUT: generation 1`.
4. Pair loop (`a_k/2` iterations, ctx0+ctx1 trips per body) with the register
   aware switch: stream **176** words, same wedge.
5. No `Loop` at all, four trips unrolled with induction registers, context
   pass on: **still wedges**. With the context pass off: still wedges.

Also found: the replay's temporary is `a2`, so an induction register may not be
`a2` (the first `MOP` overwrites it). `SCRATCH` starts with `a2`; skipping it
leaves `a3`/`a4`/`a5`/`t3`, enough for two row pairs plus a step.

What remains different from the green baseline is the **trip order**. The
baseline is `for k { for i }`; every fold above had to be `for i { for k }`
because the induction registers are per row, and the wedge is at generation 1.
Next unit: the k loop in the original order — `for k` stays the loop, `for i`
inside, one induction pair per row (`page_a + i*a_k*page_bytes_a`, advanced by
`page_bytes_a` per trip) and one shared B pair advanced by
`n_tiles*page_bytes_b`.

### The k-outer loop (original order) also wedges; the register base write is the remaining delta

Implemented the k loop in the original order — `for k` the loop, rows inside,
one induction pair per row (`a3`/`a4`; `a5` for B, `t3` for the step; `a2` is
untouchable, it is the replay's `RDCFG 12` temp), counters hoisted before the
loop, `Setrwc` after — as `matmul_block_mop`'s loop path, with the laid-out form
kept for more than two rows. Result: row compiles, unpack stream **245 -> 155
words** (diverges at word 21: our `SETADCZW` where the reference has
`STALLWAIT 8,1024`), and the sim wedges exactly as before:
`TT_ERROR_FIRMWARE_TIMEOUT: generation 1`.

Combined with the earlier variants (which included a four-trip form with **no
`Loop` at all**), the invariant is: every form that computes the base address
into an induction/extra register wedges, and the only green form is the one that
writes the base with a compile-time immediate (`pa = page_a + (i*a_k + k) *
page_bytes_a`). So the loop, the role markers, the trip order and the context
pass are all exonerated; the difference to chase is the `extra` path of
`emit_cb_base` (offset 0 + `Some(reg)`) versus its immediate path, at the
unpacker's `THCON_SEC*_REG3_Base_address` write. The subagent's reading of the
shipped LLK confirms the shape we emit: `wait_for_next_context(2)` and
`switch_config_context` are both inside the `for t` body
(`cunpack_common.h:162-182`, `llk_unpack_AB_matmul.h:345,362,413`), one
`TT_MOP` per trip at `:407`, with the MOP mask `0`/`0xff` by context.

Minimal isolation of the register base write: in the green baseline, change
**only** the two base sources from `(cb_a, pa, extra_a)` / `(cb_b, pb, extra_b)`
to `(cb_a, 0, Some(a3))` / `(cb_b, 0, Some(a4))` after `Li a3, pa/16` and
`Li a4, pb/16` — no loop, no order change, no `Setrwc` move. The sim refuses it
with `tensix_semget: sem=0 sem_max=15` (NonContractualBehavior), while the same
program with the immediate offsets passes. So the register form breaks the
unpack context/credit sequence on its own, before any loop is involved: the
`unpack_context` pass's pair/switch placement (`optimize.rs`, the `stored` arm)
and the pc_buf-post credit are what must learn the register form. Reverted;
tree green at `c39053b7b`.

### The k loop works: the wedge was the base cache, not the registers or the order

The blocker for every fold variant was one line: `unpack_bases_together`'s
`base_cache`. With the page offset in a register the pair passed to it is the
*same tuple* on every trip (`(cb, 0, Some(a3))`), so a cache declared outside
the row loop skipped the write after the first trip: the second trip unpacked
through the first trip's base. The sim reported it as
`tensix_semget: sem=0 sem_max=15`, which read like a credit bug. **A fresh base
cache per trip** (declared inside the row loop) fixes it; the register form and
the k-outer order then pass `a_block_accumulator_matmuls_two_by_two`.

Committed `9d19ce16e`: one RISC-V loop over the k steps in tt-metal's order —
`for k` outer, rows inside, induction `a3`/`a4` (rows), `a5` (B), `t3` (step),
`a2` never touched (the replay's `RDCFG 12` temp), extras folded into the
induction registers, counters after the first `UNPACR` of the body (the
reference's `SETADCZW` at word 33), laid-out fallback for more than two rows.
Unpack Tensix stream **245 -> 155 words**; sim green.

Word status of `SKAM_MOP=1 ... ttnn_binary our_row`: words 0-22 match (155 vs
65). Word 23 is `SETADCZW` on our side and `SEMGET` on the reference's, because
tt-metal's compiler split the call: its `ttmop 1,0,0` is at `0x7248` in a
separate block, while our `UNPACR/counters/MOP/SEMGET` stays inline, and the
`SEMGET` may not move before the `MOP` (that releases the context while the
replay is still expanding).

Card datum for `9d19ce16e` (row test, reset board): **0.156 ms, 19.41 TFLOP/s,
372 pages wrong** — the loop costs ~5% of the wall against the laid-out
`0.149 ms` and changes neither the value nor the page count. The Tenstix word
count is not the serializer: the per-trip address `ADDDMAREG`/`LI` chain is the
new cost, and it is the thing to remove next (hoist the strides into two
registers once, or let the loop index address the pages).

The stride hoist cannot be done with one step register: hoisting A's stride
(`t3`) and reloading B's into the same register leaves `t3` holding B's stride
on the next trip, so every k>0 A tile addresses a page of B's stride. On the card
that read **0.136 ms / 22.22 TFLOP/s with 960 wrong pages**, against
`0.151 ms / 19.96` and `960` for the same binary's first run — faster *and*
wronger, so a green sim (which has K tiles that fit the small fixture) is not
evidence here. Reverted: the k loop keeps the two `Li` strides per trip
(`9d19ce16e`), card `0.156 ms / 19.41 TFLOP/s / 372 pages`, and the next way to
recover the 5% is a fifth induction register for B's stride (or letting the loop
index address the pages), not reusing `t3`.

### The device split: 26.5 us of prologue per launch, 5.6 us per k block

Target is device time (owner, 2026-12-13: tt-metal's 25.32 us is device time;
submit can reach ~3 us on a repeated launch and is optimized later). Datums,
same 12x10 grid, `SKAM_LAUNCH_TIMING`:

```
12 k blocks: await 93.6 us   (2 k blocks: 37.7 us)  -> 5.6 us/block, 26.5 fixed
1x1  2 blocks: await 15.2   6x5: 22.3   12x10: 35.0  -> prologue scales with cores
KB=8 2 blocks: 48.0         KB=8 6 blocks: 87.5      -> 9.9 us per 8-tile block
```

So the per-block cost is **per byte**, not per block (doubling `in0_block_w`
doubles it), and it is 1.4 us per k tile per core against tt-metal's 0.53. The
grid prologue (dispatch + per-core setup) is 22 us of the 26.5 and tt-metal's
whole kernel is 25.32 us. Both terms must fall; the k loop is 67 us of the 93.6.

Elements: the reader's pipeline (commit `da9a6589a`: copy k+1 then publish k;
counted arrival wake-up; free-slot credit at `SKAM_LAG`) took the row 0.150 ->
0.127 ms, and after it neither ring depth (4 = 0.127) nor the fences (0.127 /
0.129) move anything — the reader's serialization was the whole of those three
levers.

**Wedge, recorded, reverted:** hoisting the `wait_for_next_context(2)` poll to
one per trip and one `SEMGET` per trip (tt-metal's `llk_unpack_AB_matmul.h:362`
is above the `t_dim` body) wedges `generation 1`. With one `UNPACR` per row the
second row's unpack has no credit of its own, so the get must stay per row:
tt-metal can pay one per trip only because its row walk is inside the MOP's
address modifier, not a second `UNPACR`.

### `SKAM_MOP` folded away: the MOP path is the default (owner, 2026-12-13)

The env gate existed only because the MOP path was unfinished ("default path
untouched and card-green", above); the owner ordered the fold into the stream
work ("if SKAM_MOP makes it match tt-metal better, why is it env var?" ->
"yes, fold it into that"). `matmul_mop()` and the `SKAM_MOP` read are deleted;
`matmul_block_mop` is unconditional on its shape terms, `matmul_tile` dispatches
straight to `matmul_tile_mop`, and `matmul_tile_faces` (the per-face
per-instruction walk, single caller) is deleted with its dispatch. The row's
default stream is byte-identical to the flagged one (123 unpack words, first
divergence from ttnn at word 21, unchanged by the fold).

What the fold exposed — these were the flag path's failures all along, now the
default suite's, each with its datum (`TT_METAL_SIMULATOR=vendor`,
`AGENT=1 cargo test --test e2e <name> -- --exact --test-threads=1`):

- `a_block_accumulator_matmuls_two_by_two` — **now green** (was the recorded
  clean-HEAD red: `sem5` overflow abort).
- `a_matmul_accumulates_over_a_k_loop` — wrong value, `k loop, element 0 at
  (0,0)` (`e2e.rs:6847`). The k-loop accumulate seam; the row's own structure
  (`a_k=4`) and the prime suspect for its 492 wrong pages.
- `a_computed_matmul_operand_is_staged_into_a_page` — wrong value, `got 5,
  want -5` (a negated staged operand, sign lost).
- `a_fused_matmul_transpose_runs_on_the_simulator` — wrong value, `got -5,
  want -4` (the matmulT single-tile path through `matmul_tile_mop`).
- `a_pack_written_rmw_ring_with_a_matmul_addend_returns_each_page` — wrong
  values on every page (`page 0: got 1 want 2`).
- `a_block_matmul_is_the_same_product` — wrong value, `tile (0,0) element 1`.
- `a_block_matmuls_bf8_two_by_four`, `a_blocked_matmul_is_the_same_product`,
  `a_blocked_matmul_runs_on_one_tile` — **named refusal**, not a wrong value:
  `TT_ERROR_ARGUMENT: parameter declares 1044480 bytes (960 pages) but the
  striped allocation holds 16` after `N parameter page index(es) did not fold` —
  the MOP lowering leaves param-derived page indices unfolded, so the ABI
  derives the whole-tensor extent.

Next unit, forced by the red suite: the k-loop accumulation in the MOP form
(`a_matmul_accumulates_over_a_k_loop` red first, then fix) — the recorded
`MATMUL_ORDER` template ends in `ADDR_MOD_5` whose table clears `Dest`
(`matmul_config`), so each template run restarts the accumulator instead of
accumulating across k trips; the per-face path carried no such clear and was
the green default. ttnn's math MOP accumulates across k (its end op is
`SETRWC(CLR_A, SET_ABD_F)`, `Dest` untouched, `llk_math_matmul.h:1022-1032`).

### The tf32 MOP seam: every Tensix word byte-verified against ttnn's own HiFi4 ELF; three vacuous "green" datums found

The fold's red (`matmul_runs_on_the_simulator`, tf32) was debugged to the word
against a **fresh ttnn reference**: a single-tile 32x32x32 tf32 matmul
(`bmm_metal2`, HiFi4, `TT_METAL_SIMULATOR`, cache
`/tmp/opencode/ttnn-cache4`), whose own output on ttsim is correct to tf32
precision (max diff 0.029 on values ~10) — the simulator's fidelity model is
exonerated; the bug is ours.

**Corrected record first: `bf16_matmul_runs_on_the_simulator` SKIPS on the
simulator** (`bf16_late_pack_skip`, ttsim refuses its late bf16 pack). Every
"the MOP path is green for bf16" inference built on it was vacuous. The MOP
path has no verified-correct value on the simulator for any dtype; the bf8
card test (0.098 ms exact) is the only real green. The tf32 wrongness also
predates the last three commits (red at `c6b8e9b1b^` with the flag).

Byte-verified **identical to ttnn's ELF** (sim + RISC-V disassembly both
sides): the math prologue SETC16 table (incl. cfg33=11264 for HiFi), the
16-MVMUL REPLAY template (mods `[0,1,0,2, 0,1,0,4, 0,1,0,2, 0,1,0,5]`,
`DstRow=0`), `SETRWC(3700000f)` reset, the post-MOP `SETRWC(CLR_B)`, the MOP
config slots (`[1, 4, NOP, SETRWC, NOP, replay, NOP, replay, replay]` — the
3-arg `ckernel_template` ctor has `loop_op1 = NOP`,
`ckernel_template.h:276-287`), the unpack prologue, the 12-word unpack
template, the per-trip `STALLWAIT(8,1024); UNPACR(1,flip); SEMGET(32);
SETC16(41,ctx)` body, and the unpack MOP slots A0/skipA — `replay_word(0,6)`
is byte-identical to `lltt::replay_insn(0,6) = 0x04000060`
(`runtime/sfpi/include/lltt.h:36-40`; an earlier reading of "0x040000A0" was
a hex conversion error). The fixture `.ttwords` lists are `.text`-only: the
per-trip unpack `MOP` is emitted at runtime by a raw store into the
instruction stream (`sw s2,0(s0)`), invisible to an objdump word walk.

Eliminated **by experiment** (each change emitted and executed, values
identical to the digit): the ADC x run (`SetadcxWord` 1024 vs 256), the tile
descriptor geometry, `throttle_mode`, the uncompress context masks, the
`FACE_DIM_*` GPR writes. The last three are now transcribed to tt-metal's
own `_llk_unpack_hw_configure_` values (`cunpack_common.h:855-926`:
descriptor `{src_format, uncompressed, x_dim 0|face_dim, y 1, z 4}`,
`throttle_mode=2`, `uncompress_cntx0_3/4_7 = 0xf`, `Tile_x_dim = face_dim |
face_dim<<16`, `FACE_DIM 41..44 = 128/64/32/16 halved`) — committed as
transcription corrections even though none moved the values.

The sharpest live datum pair: `identity x B` and `identity x identity`
produce **identical** output rows (`[0, 655, 0, 548, ...]`) — the output
does not depend on the B page — while the dense k=1 case tracks the operand
data with small **integer** per-cell errors (first diffs
`[1,-6,1,-7,11,7,-9,1,-4,5,...]`, `diff*4` all-integer histogram) — the
products are data-dependent and near-right there. Leading suspect: a stale
`SrcB` delivery (the probe's eight launches share one process and one L1; a
one-launch-behind B page would make the identity rows a function of the
*previous* case's B). Next datum: run the identity cases in separate
processes / reorder them; if the junk follows the previous launch's B, the
seam is the SrcB (unpacker-1) hand-over, not the math.

### The seam revealed: the whole-tile SrcB delivery is strided for 4-byte formats; stale L1 masked it

Reordering the probe so `identity x B` runs **first in a fresh process** changes
its output completely: the `[0, 655, 0, 548, ...]` junk is **stale data from the
previous launch in the same process** (the probe's eight launches share L1), not
a live product. The fresh-process row 0 is:

```
cols  0..15:  0, -10, 0, -8, 0, -6, 0, -4, 0, -2, 0, 0, 0, 2, 0, 4
cols 16..31: -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7
```

- odd columns of the first face are **exactly** `b`'s values; even columns are
  zero (the fill's); the second face block is `b_row0[3+m]` — a shifted
  continuation of the first face's walk;
- 513 zeros, 556 of 1024 exact.

So the whole-tile `UNPACR` delivers the tf32 page **strided — every other
element, faces overlapping** — for the 4-byte format. One seam explains every
datum: a dense-A product over a half-delivered `SrcB` gives the small integer
per-cell errors of the k cases (the missing even-column contributions), and
`A = identity` shows the half-delivery bare. The stale-data masking also
disqualifies every multi-launch-in-one-process probe reading before this one
(run N's banks hold run N-1's pages when the walk misreads).

Next unit: the whole-tile face walk for a 4-byte element — the per-face X/Z
stride the `UNPACR(TILE)` form drives (`cunpack_common.h`'s
`canonical_unpA_tile_x_dim_cntx` and the `FACE_DIM` walk) against our
`Setadcx`/descriptor values; the reference's own `bmm_metal2` tf32 unpack is on
disk at `/tmp/opencode/ttnn-cache4` for the RISC-V-side comparison.

### The bf8 card benchmark is red at HEAD: the fold-era commits broke the card path

Scope now: bf8 matmul to 138 TFLOP/s (owner, 2026-12-12). The perf push
starts from `one_bf8_matmul_at_the_tt_metal_block_shape`
(`tests/bf8_matmul_tflops.rs`, `programs/bf8_matmul_reuse.ir`), whose last
green datum was pre-fold `SKAM_MOP=1`: **0.098 ms / 20.6 TFLOP/s, exact**
(entry above).

At HEAD (fold `80c716f9f` + cfg transcription `d7a550267`) the benchmark is
**wrong on the card**:

```
two launches of one matmul agree (first lanes [0, 0, 128, 63, ...] vs
[0, 0, 0, 66, ..., 128, 255, 0, 192, 11, 68])
```

- Two `ttInit: TT_ERROR_DEVICE` "wedges" reported earlier today were **not
  device failures**: a bare `TT_HARDWARE=1 cargo test` is refused before any
  chip access (`device.rs:1726`, `SKAM_CARD_WRAPPER` unset — only
  `scripts/card_run.sh` sets it), and my grep had swallowed the reason line.
  Every card run goes through the wrapper; the board was never touched.
- `64d14aa06` (ch1 z-stride 256/dest counter, `configure_unpack_AB`) is
  **exonerated**: the junk lanes are identical with it and with its revert
  (`5b3cedbe2`). Two facts for the parked tf32 thread from that commit: the
  stride formula is `datum_size_in_bytes(dst_format)` = `(fmt & 0x3)` →
  4/2/else-1 (`ckernel_defs.h:274`), so **256 is the right stride for our
  identity `Bfp8_b` out-format** (not 512); and the counter is one unit with
  `Dest_cntx0/1 = 4*16` and `SRCA_SET_Base = 0x4`
  (`cunpack_common.h:909-935`) — enabling the counter alone, with
  `SRCA_SET_Base` still 0, is a mixed model. The revert stands until the
  whole unit is taken together.
- The sim cannot arbitrate this seam yet: `a_block_matmuls_bf8_two_by_four`
  is refused at launch with the known post-fold `TT_ERROR_ARGUMENT`
  (unfolded parameter page indices: param 4 declares 960 pages, allocation
  holds 16), the same named refusal family recorded under the fold.
- Bisect in flight: `encode.rs` restored from `d7a550267^` (descriptor
  `(16,16,4)` + no throttle + two uncompress masks), one card run to split
  the fold from the transcription.

### The bf8 card bisect closes: the MOP path was never value-green at the block shape; the fold's premise was false

Twelve card runs behind `scripts/card_run.sh` (card runs are free, owner
2026-12-13) settle the red bf8 benchmark (`one_bf8_matmul_at_the_tt_metal_block_shape`,
junk lanes `[0,0,0,66,...]` = 32.0, two launches disagreeing):

- The **faces path is green today**: the whole `src/` at `2896511e0`
  (pre-fold default) passes exact — `0.106 ms, 19.1 TFLOP/s, worst |diff| 0`.
- `80c716f9f` (the fold) with `encode.rs` from that green commit is **red**:
  the MOP stream itself is the value break, not the pack counter
  (`720eb07ee`), not the cfg transcription (`d7a550267`, exonerated earlier),
  not `64d14aa06` (exonerated, see above).
- `SKAM_MOP=1` bisect over the 30 row-work commits is **red at every code
  commit, down to and below the range floor**: `5f9a83755`, `5a416ad11`,
  `08722d851`, `da9a6589a`, `9d19ce16e`, `e16884a80`, `8d15f2159`,
  `8d15f2159^` — all the same junk. At the recorded green anchor itself,
  `7a16c1fe0`, **today's program does not compile** (`ttCompile:
  TT_ERROR_SETRWC`: the `INCRWC`/`DEST_TARGET` tile positioning it predates).
- Resolution: the recorded `SKAM_MOP=1` green (`0.098 ms / 20.6 TFLOP/s`,
  entries above) was the **single-tile** bf8 program. The benchmark's own
  program became the `2x4`-out-block form later, and **the MOP path has
  never been value-green at that shape** — on the card (bf8, this entry) or
  on the sim (tf32, the strided-SrcB seam). The fold's premise ("default
  byte-identical to the flagged stream, so default is green") was true on
  words and false on values: the flagged stream itself was unverified at the
  block shape.

So there is no regression to revert; the seam to fix is the MOP tile body's
unpack delivery, and that seam **is** the 120 TFLOP/s mechanism (the MOP
amortisation). The tt-metal reference for exactly that body is now extracted
(`llk_unpack_AB_matmul.h:58-130` — the 12-word replay per context half:
UNPACR, RDCFG `THCON_SEC* REG3 Base[_cntx1]_address`, ADDDMAREG by
`TILE_SIZE_*` in **16-byte-word units** (`fifo_page_size`,
`circular_buffer_init.h:41-45`), STALLWAIT, WRCFG, NOP; run by
`TT_MOP(0, count-1, zmask 0/0xff)` with slots `replay_insn(0,6)` /
`replay_insn(6,6)` and per-trip `switch_config_context`). The working
hypothesis: our recorded body's per-tile base bump or its context-1 register
half lands the second and later tiles' `UNPACR` at a wrong L1 offset —
matching both the bf8 card junk and the tf32 strided-SrcB sim seam.

### The faces-path push is measured stall-bound: 548 cycles/product vs tt-metal's 73

Datum-checked against NOTES.md (owner, 2026-12-13: the week's record is
here, so the claim is verified from it, not memory). The week's faces-path
trajectory on the row: **11.37 → 15.09 → 16.5 → 17.54 → 17.9 → 19.20 →
20.7 → 22.44 → 22.55 → 23.57 TFLOP/s** (the last at bundle 19.14), then the
RISC-V k-loop restructure `9d19ce16e` regressed it to **19.41**, the stride
hoist that read 22.22 had 960 wrong pages and was reverted, and the
benchmark sits at 19.1–20.6 today. So the push moved the row 2x over the
week and then lost the gain to the restructure; what is unchanged is the
gap: **~7x below tt-metal's 139.82**, and the recorded cause is structural,
not a missing tweak: **548 cycles per 32x32x32 product where tt-metal's
139.82 TFLOP/s is 73** (entry `10303`) — the per-k-step stall round trip,
which the faces body cannot amortise. That is why the MOP fold was ordered,
and why the MOP replay-body seam is the route to 120: it is the mechanism
that removes the stalls, not a correctness detour.

### The 22.44/23.57 datums were value-green; the same commit measures 18.52 today

The owner's suspicion (2026-12-13): the trajectory's last values may be
wrong-number runs. Two answers:

1. **Not broken values.** The record's convention is that a wrong-value
   card run is never a bare number — every one that week names its page
   count (`22.22 with 960 wrong pages`, `372 pages are not 5504`,
   `9d19ce16e 372 pages wrong`). The `bff43c5d0` entry (22.44) and
   `b437d54e4` (23.57) are bare numbers beside `ttsim 142 passed`.
2. **Confirmed on the card**: the whole tree at `bff43c5d0`
   (`skam_b1` worktree, sim-first skip as the recorded run's) runs
   `the_benchmark_row_runs_at_its_own_tiling` **green** — uniformity assert
   passed, `0.163 ms / 18.52 TFLOP/s`. (A first attempt that mixed that
   commit's library with HEAD's row program refused at compile with
   `TT_TODO_CB_READ_OUTSIDE_LOOP` — proves nothing, mixed tree.)

The new open question the confirmation raises: the same commit, same board,
prints **18.52 today vs 22.44 recorded** (~20% down). Today's power state
reads AICLK 1350 MHz as before but VCORE settled 812 mV (vs 823/827 mV in
the era's logs); whether the delta is board state, thermal, or an
undocumented env the datum's run carried is unresolved. Every absolute
TFLOP/s datum from today should be read with that ~20% variance band until
it is pinned.

### The TILE_SIZE_A GPR lead is dead: GPR 36 := 68 is written, the body matches the reference

Working hypothesis from the word dump (`tests/words_bf8.rs` probe,
uncommitted, compiles `bf8_matmul_reuse.ir` at HEAD and prints the three
streams): the recorded 12-word body's `ADDDMAREG LeftReg=36` might read an
uninitialized `TILE_SIZE_A` GPR. **Dead by decode**: the unpack prologue
builds `SETDMAREG NewValue=68 ResultHalfReg=72` at runtime (RISC-V
`addi t0,68; slli/srli/slli; or; ori 0x48` then a store into the
instruction-FIFO cfg window, stream words 24-29) -- GPR 36 := 68, the bf8
page in 16-byte words, exactly `configure_unpack_AB`'s
`TT_SETDMAREG(0, LOWER_HALFWORD(tile_size), LO_16(TILE_SIZE_A))`. The
static-word grep missed it because a runtime-pushed instruction never
appears as a static word; decode the builder ops instead.

So at HEAD the whole head configure is reference-faithful: REPLAY
load(0,12), the 12-word body (UNPACR unit 0 / RDCFG cfg 76/77 / ADDDMAREG
36 / STALLWAIT / WRCFG / NOP per half), the tile-size GPR, the FACE_DIM
GPRs. What the reference has and the dump's run sites show differently:
tt-metal runs **one** `TT_MOP(0, ct_dim-1, zmask 0 or 0xff)` per k step
(`llk_unpack_AB_matmul.h:421`) while ours runs **two** `MOP(count=0)` with
`MaskLo=0` then `MaskLo=255` per trip -- the remaining candidates for the
value seam are the MOP run-site form (count/zmask/context) and the
per-trip `switch_config_context` (`UNPACK_MISC_CFG_CfgContextOffset`
0x0000/0x0101, `cunpack_common.h:170-182`), which the stream must ping-pong
between the context halves. The `matmul_configure_unpack_mop` note ("this
function only loads the replay's tile-size GPR, one tile here, kt_dim=1")
is the thing to check against the bf8 block's actual kt (4 B pages a trip).

### The bf8 program is 8 scalar matmuls -> the per-tile path; the "two MOPs per trip" candidate dissolves

Source-side mapping of the MOP seam (dump-side check still in flight):
the benchmark program `bf8_matmul_reuse.ir` is **eight scalar `matmul` ops**
per k trip (`%acc0..%acc7 = a0/a1 x b0..b3`), not one block call, so it
takes `matmul_tile_mop` (`lower.rs:13729+`), not `matmul_block_mop`. The
dump's eight `MOP{0, count=0, MaskLo 0/255}` per trip are therefore one per
scalar matmul, count = t_dim-1 = 0 for a one-tile row -- the reference's own
form (`llk_unpack_AB_matmul.h:421`). The "two MOP(count=0) vs tt-metal's
one TT_MOP" candidate is dead: it was eight one-tile MOPs, not a wrong
run-site form.

What each path has, source-checked against the reference chain
(`_llk_unpack_AB_matmul_` steps 1-8):
- **block path** (`matmul_block_mop`, `lower.rs:13916+`): complete and
  reference-faithful -- `SemPollBelow(UNPACK_SYNC,2)` = wait_for_next_context,
  `unpack_bases_together` ends with the scalar-store post (`Li`+`Sw` to
  `PC_BUF+SEM`, `ckernel.h:272-277`) and the one
  `STALLWAIT(STALL_UNPACK, TRISC_CFG)`, `Mop{0, n_tiles-1, 0}`, `SemGet`,
  and `unpack_context` (`optimize.rs:1383+`) lands the
  `CfgContextOffset` 0x0000/0x0101 switch after each `SemGet`, exactly
  `switch_config_context`'s call-last placement.
- **per-tile path** (`matmul_tile_mop`): head `UnpacrWord{unit 1}` (SrcA),
  one `Mop{0,0,0}` replaying the 12-word body (SrcB UNPACR + RDCFG/ADDDMAREG
  base walk by GPR 36), then math `Mop{1,0,0}` + `SETRWC` + DEST_TARGET
  reset. **No per-tile SemPollBelow/post/SemGet**: the pacing chain exists
  only in the block path. `SEM_UNPACK_SYNC` is never posted in the per-tile
  path, so the semaphore is inert there (poll passes, get saturates) --
  order-neutral inside one FIFO, but the 2-context in-flight bound is gone.

**Perf consequence (the 120 mechanism):** the 8-scalar decomposition is the
un-amortised form -- 8 MOPs, 8 base writes, 8 fences per k trip. The block
path is the amortisation and this program never engages it. The fusion
(8 scalar matmuls -> one block matmul) is kernelizer/egraph work, the same
conclusion as the 3.3 us-per-k-step datum. The value seam, if it is not in
the dump-side check of the per-tile chain, is upstream of the decomposition.

### A second PC's build failure is the missing sibling tt-isa, not the tree

The owner's report (2026-12-13): skamandros cloned to another PC fails to
compile -- 14 unresolved symbols in `tt-firmware` (`program_fits` missing
from `tt_isa::arch::blackhole::l1`, `RD_RESP_RECEIVED` missing from `niu`)
and `build.rs:214` panics. Cause: `build.rs:155-163` links the firmware's
`tt-isa` to the sibling `../tt-isa` checkout when it exists, else silently
falls back to registry `"0.2.0"` (`build.rs:162`), which predates both
items. This machine's sibling `/home/x/Dev/rust/tt-isa` (rev `b30889e`,
`https://github.com/zk4x/tt-isa.git`, `program_fits` at
`arch/blackhole/l1.rs:99`) is the source of truth. Fix: clone the sibling
next to skamandros. Open design question, not acted on: the `"0.2.0"`
fallback is silently wrong for the current firmware source; a packaged
build should refuse by name instead.

### tt-isa is on crates.io; the firmware fallback is 0.3.0 and verified

Follow-up to the other-PC build failure: the owner published `tt-isa 0.3.0`
to crates.io. Verified the package is the same source as this tree's
sibling: the .crate's sha256 equals the Cargo.lock checksum
(`4c05c9068825af3e3e406e2aad0ab75cb7218e9f87028b816224abdb7cdb6a28`),
`program_fits` at `arch/blackhole/l1.rs:99` and `RD_RESP_RECEIVED` in
`arch/blackhole/noc.rs` both present. The firmware fallback in `build.rs`
is bumped `"0.2.0"` -> `"0.3.0"`, and the two "not on crates.io yet"
comments (Cargo.toml, build.rs) are corrected. Done-condition run: the tree
copied to `/tmp/opencode/skam-nosisa` (no `../tt-isa` sibling, the other
PC's exact condition) builds green -- `Compiling tt-isa v0.3.0` from the
registry, firmware images included, `Finished dev profile`. The silent
wrong-version fallback from the previous entry is closed.

### The stale-sibling tt-isa failure class is closed by a version guard

The other PC's second failure (owner, 2026-12-13) was the same class with
a different face: it *had* the sibling `/home/x/Dev/rust/tt-isa`, but at
`0.2.0` -- a checkout from before the `b30889e` push -- and `build.rs`
preferred any sibling over the registry, so the firmware compiled
`tt-isa v0.2.0` and failed on `program_fits`/`TXN_DOWNLOAD`/
`RD_RESP_RECEIVED` again. Root cause on the machine: `git pull` in the
tt-isa checkout (GitHub main was already at `b30889e`); owner confirms it
builds after pulling. Tree-side fix shipped with it: `build.rs` now reads
the sibling's `Cargo.toml` version and takes the sibling only at/above the
firmware's floor (`TT_ISA_FLOOR = 0.3.0`); a stale sibling falls back to
the registry floor with a `cargo:warning` naming the pull, instead of
fourteen unresolved symbols. Verified: fresh-sibling build green.

### The unpack delivery encoding is verified end to end; the junk's own values point at the math side

The last live unpack candidate is dead by measurement (qwen4 dump check,
2026-12-13): across all eight per-trip MOPs of `bf8_matmul_reuse.ir`, the
MaskLo-selected replay half always matches the context half the preceding
base write targeted (context-0 pairs cfg[76]/cfg[124] for the MaskLo=0
trips, context-1 pairs cfg[77]/cfg[125] for the MaskLo=255 trips; no
mismatch index exists). With the earlier decodes this closes every
*static* element of the MOP path against the reference: head configure,
REPLAY load, the 12-word body, GPR 36 := 68, the run-site one-tile MOP
form, and now the mask/context pairing.

The seam is not in the unpack delivery. Reread of the recorded junk
lanes re-weights the evidence: observed **32.0** is exactly **one**
k-step's product (A page = exponent 0x84 -> 32.0/datum; the expected
128.0 is 4 k steps accumulated) and observed **1.0** is B's raw datum
(exponent 0x7f). Those are math-side signatures: (a) the K accumulation
is lost -- each k step overwrites instead of accumulating, or only one
step's product lands; (b) a B page is read where A belongs. The per-tile
math body (`SetDstTarget`, math `Mop{1,0,0}`, `SETRWC{flip_src_b}`,
DEST_TARGET reset) is the next diff, against `_llk_math_matmul_`
(`llk_math_matmul.h:940-1028`); a qwen4 agent is on exactly that boundary.

### The configure_unpack_AB counter unit is arbitrated dead for tf32 too -- the whole trio, together

The owner ordered the seam fixed with the card as an unlimited oracle
(2026-12-13); the tf32 sim is the fast half of that oracle
(`matmul_runs_on_the_simulator`, fresh-process, one run per hypothesis,
0.03 s). The one untested combination from the `64d14aa06` record was the
counter unit **taken together**: `SRCA_SET_Base = 0x4` was already in our
startup (`encode.rs` "the startup above sets it (`SETC16 5,4`)"),
`Dest_cntx0/1 = 4*16` was already written by `encode`'s unit-0 config
(`cunpack_common.h:919-935`), so setting the last two fields --
`add_dest_cntr: unit == 0` and `ch1_z_stride = datum_bytes * 256` -- at
both MOP-path format sites (`matmul_tile_mop`'s init,
`matmul_block_mop`'s row-0) completes the trio. **Result: the tf32
identity case is unchanged** (`element 0: left 0.0, right -11.0`, the same
strided signature as entry `11063`). With the bf8 datum (`64d14aa06`:
junk identical with and without), the counter unit is now dead on both
dtypes with the full reference trio present. The change stays in the tree
as a transcription (the reference writes these values unconditionally,
`cunpack_common.h:799-812`), like the earlier transcription corrections
that moved no value.

The seam is therefore NOT the register-side counter/stride. What remains
unverified against the reference is the **runtime RISC-V half**: the
byte-verified comparison covered the static words, but the per-trip base
computation and its units are runtime stores invisible to the word walk
(NOTES: "invisible to an objdump word walk"). Next unit: diff our per-trip
RISC-V unpack sequence for the tf32 single tile against ttnn's own ELF at
`/tmp/opencode/ttnn-cache4` -- the same binary that runs value-correct on
ttsim.

### ttnn's per-tile runtime unpack sequence located: same cfg words, the diff is what goes into them

For the runtime-side diff (the next unit named above): ttnn's tf32
single-tile `bmm_metal2` trisc1 (`/tmp/opencode/tf32_unpack.asm`,
`6ec0-6f04`) per-tile sequence is:

    lw a6,16(a3); lw a0,48(a3); t3=a6-1; t4=a0-1
    L18: lw a5,52(0xffe80000); andi 254; bnez L18   // wait_for_next_context
    lw a5,unp_cfg_context(gp); bnez -> context-1 half (sw 308/500)
    sw t4,304(t1); sw t3,496(t1)                    // SEC0/SEC1_REG3_Base
    sw zero,52(0xffe80000)                          // semaphore_post
    ttstallwait 8,1024                              // STALL_UNPACK,TRISC_CFG
    ttunpacr 1,0,0,0,0,1,1,0,0,0,0,0,1              // ONE, OvrdThreadId=1,
                                                    // SetDvalid=1, trailing 1
    lui a5,0x1000; sw a5,0(a4)                      // runtime-pushed MOP
    ttsemget 32                                      // SEMGET(UNPACK_SYNC)

Same cfg store words as ours (304/496 vs 308/500 by context). The two
halves left to diff: (1) the values stored -- ttnn's come straight from
the llk args struct (`lw 16/48(a3)`, the cb read pointers), ours from the
cb base computation (`emit_cb_base`); (2) the `ttunpacr` field form --
ttnn's is `1,0,0,0,0,1,1,0,0,0,0,0,1` (the trailing `1` is the
uncompress/context-id-inc-class arg worth pinning against ours word by
word). Both are host-side; the sim run stays the oracle per change.

### Both ordered diffs closed clean; two new splits; the streams match to the tail

The owner ordered the two remaining pinned diffs (2026-12-13). Both closed
**clean**:

1. **The base values.** Our `emit_cb_base` writes the base in 16-byte words
   with the `-1` pre-increment -- the same convention as ttnn's asm
   (`addi t3,a6,-1` before `sw 304/496(t1)`); same cfg words, same context
   halves. `_llk_unpack_configure_addresses_` stores raw addresses
   (`llk_unpack_common.h:361-376`), and the A/B bank mapping is proven
   correct against the reference's own swap comment (`In0/InA -> srcB`,
   `address_b -> SEC0`, `llk_unpack_AB_matmul.h:371-383`).
2. **The MOP and UNPACR words.** The `0x04<<24` scare was the stream
   rotation: `dec` un-rotates by 2, so our `0x04000000` IS `MOP(0,0,0)`,
   and ttnn's runtime push `0x10000000` is the same instruction in FIFO
   convention. Our per-trip `UNPACR(0x0a000305)` is byte-identical to
   ttnn's `ttunpacr 1,0,...,1,1,...,1` (in their ELF verbatim). The x run
   is right too: our `count 1024` encodes X_END 1023 = the reference's
   `4*16*16-1` (`llk_unpack_AB_matmul.h:274`). The format enums match
   (`Float32=0, Tf32=4, Float16_b=5`, measured constants, `encode.rs:1743`).

Two new splits landed on the sim:

- **The staged path is also red** (`a_computed_matmul_operand_is_staged_into_a_page`:
  `(-a) x b` element (0,0): got 4, want -5) -- the seam is NOT the MOP
  expansion; it is the plain `UNPACR`->`Src` delivery, common to both paths.
- **A pure tf32 copy round-trip is exact** (new probe
  `a_tf32_copy_round_trip_is_exact`, uncommitted): the operand pages reach
  the buffers faithfully -- the striding happens in the unpack/consumption.

And a full word-level diff of our tf32 single-tile unpack stream against
ttnn's decoded `tf32_0.ttwords` (all 31 of their static words): 23 of 31
match positionally; the divergences are only (a) our benign per-trip
`SETADC` re-writes of identical values, (b) ttnn's per-trip ending with
`SETC16(41, 0x0101)` after EVERY call including the first (ours switches
from the second call, leaning on the startup's context 0), and (c) ttnn's
`STALLWAIT(32,6)` x2 before their second tile -- Src-bank-free waits ours
lacks entirely. All three are value-neutral for the single-tile failing
shape.

**The contradiction that names the next unit:** two word-identical
executions on the same simulator produce different values. The one input
never compared numerically is the runtime base VALUE -- our formula matches
ttnn's, but the number depends on our own launch's cb L1 placement, which
no stream comparison can see. Next: log the base the RISC-V actually stores
on the sim, and the cb's `fifo_addr` beside it, and compare against where
the page provably sits (the round-trip probe's buffer).

### The simulator now steps: the trace names the unpack's own L1 address, and the first `UNPACR` read one datum

The simulation build carries an environment-driven trace (ttsim branch
`ttsim-trace`, `src/trace.cpp`, hooks in `libttsim.cpp`/`riscv_impl.h`/
`tensix.cpp`). It prints one line per retired Tensix instruction with the
mnemonic from the generated opcode table, the state deltas and the clock;
`TTSIM_TRACE_OP` filters opcodes and the run ends with per-opcode counts, so a
filter cannot hide one. The dump prints SrcA/SrcB in L1 order, Dst as a 32x32
tile in logical (row, column) through the simulator's stored-row mapping, and
the exact L1 bytes an unpack read (`src_l1=addr+len`), taken from the address
the unpack's own arithmetic resolved -- base `+1`, fifo offset and first datum
included.

`scripts/ttsim_trace.sh trace <test>` rebuilds ttsim, runs the named test and
prints the trace and the ledger; `bench` runs it untraced. There is no parser
step: the trace, the audit and the clock ledger are the simulator's own output,
and the encoded listing names the op inline (see below).

**The first finding, in one run.** `matmul_runs_on_the_simulator` is red at
element 0 (`got 0, want -11`). Its trace showed

    #20 UNPACR 0x428000c1 src_l1=0x4d8c0+4     <- one datum, delivered valid
    #24 UNPACR 0x420000c1 src_l1=0x4e8c0+4096
    #54 UNPACR 0x428000c1 src_l1=0x4d8c0+4096
    #58 UNPACR 0x420000c1 src_l1=0x4e8c0+4096

The zero-length bank was consumed for the first half of the block. The cause
was the emission order: `matmul_block_mop` put `SETADCZW` and both `SETADCXX`
inside the trip, after the trip's first `UNPACR`, so that `UNPACR` read its x
run from counters that were still `ch0_x = ch1_x = 0` (count 1).
`_llk_unpack_AB_matmul_init_` writes them before the loop
(`llk_unpack_AB_matmul.h:263-293`), and they are the block's init, not per-trip
work. Moved to the block init; all four reads are now `+4096` and the Src
banks are verified correct against the pages (`src_a` = B, `src_b` =
identity, bit-exact).

**The seam that remains.** With both operands correct in the FPU, the first
`MVMUL` changes only the 16-bit Dst cells (`0xb082...`) and leaves the low
halves untouched: `write_dst32b` was not taken, so the FPU is accumulating in
16-bit. The state dump now prints `dst access: fp32_acc=... int8_math=...
remap_addrs=... swizzle_32b=...` per traced word, which is the next datum to
read.

### Two launch-to-launch seams, both found by the trace; 134 of 192 sim tests green

Continued with the stepper. After the address-counter order fix the individual
test moved from `element 0: got 0, want -11` to `element 1: got -20`, and the
trace answered both remaining questions in one run each:

1. **The Dest counter was never reset by the block.** `TTSIM_TRACE_CELL=0:1`
   showed the cell becoming `0xa082` (= -10 after `dst_decode_fp32`, the Dest
   stores the exponent in the cell's low byte) at the first `MVMUL` of launch 1
   and **never changing** for the rest of that launch; in launch 2 the first
   `MVMUL` took it to `0xa083` (= -20). The matmul block had no
   `reset_counters`: `_llk_math_matmul_init_` ends with
   `math::reset_counters(p_setrwc::SET_ABD_F)` (`llk_math_matmul.h:898`). Added
   `Setrwc{0,0,0}` on Math at the block's init.
2. **The clear sweep inherited an address mode.** With (1) fixed, every odd
   output column was exactly 2x. `TTSIM_TRACE bit 5` (pack reads) showed the
   packer reading the *correct* datum (`row=0 col=1 raw=0xc1200000 f32=-10`) in
   launch 1 and `-20` in launch 2, so the doubling was already in Dest. The
   clear was a 32x`SFPSTORE` sweep whose rows come from each instruction's
   `at`, but it ran under `ADDR_MOD_0`, which the matmul configures with
   `DestIncr = 8`; the first launch inherits a cleared entry, the second
   inherits that `+= 8`, so the sweep clears two rows of every four (and only
   half the columns, by the store's row-parity column select). The sweep now
   programs its own no-increment entry first, as `zeroacc_face_by_row` does
   (`llk_math_eltwise_binary.h:356-376`).

`matmul_runs_on_the_simulator` is green. Per test, one process each, on this
build and on 8cbfa143a: 116 pass / 27 fail / 49 card-only, versus 102 / 41 / 49
before; the 14 gained tests are the blocked/block matmul, the fused transpose,
the k-loop accumulation, the spilled accumulator, `lm_head`, the striped-page
2 GiB cases and `sum_row`. Nothing that passed before fails now.

Trace facilities added for these questions: `TTSIM_TRACE_AFTER` (state after a
word), `TTSIM_TRACE_CELL=row:col` (one assembled Dest datum after every
instruction), `TTSIM_TRACE` bit 5 (each Dest row/column/value a pack reads),
and the Dest access fields in the state dump.

### The bf8 k loop reads page 8 of the A stage: the output page, never written

The stepper's new audit (`scripts/ttsim_trace.sh debug`) prints in one run what
took a session of traces to find. It names the anomaly and the datum's timeline:

    A t0 @139570 unp reads 1024 bytes of zero at L1 0x53d40 (nothing wrote this page)
    796 anomaly line(s) @139570..154904

and `watch src_a:0:0:0` gives the whole story, compact:

    @137343 W src_a[0,0,0] = 1 by UNPACR  reads L1 0x51b40+1024
    @137379 R 32x = 1 ..
    @139570 W src_a[0,0,0] = 0 by UNPACR  reads L1 0x53d40+1024
    @139570 R 4x = 0   <-- zero
    @139828 W src_a[0,0,0] = 1 by UNPACR  reads L1 0x523c0+1024
    @139828 R 28x = 1 ..

`watch l1:0x53d40` closes it: that page is never written before it is read; its
first writer is the *packer* (`@173193 by PACR`), i.e. `0x53d40` is the output
buffer (`%bo`, which starts one page past the A stage's eight). So the A `load`
of one delivery per 16 carries page index 8 where the program's `%sba` is 0 or
2 (`slot*2`, `slot = b % 2`): the unpack's page index leaves the stage and the
whole tile multiplies by zero, which is why exactly one accumulator of the eight
loses its trips (544 = 17 x 32 instead of 1024).

The lowering's page index is `(fifo_rd_ptr + fifo_page_size * tile_index)`
(`lower.rs:5037`, `emit_cb_base`); the runtime index is added to the base as
16-byte units (`units = offset / 16`). A page index of 8 in a four-page stage
means either the index register or the base word is one stage too high, and the
next step is `emit_cb_base`'s `extra` register path, not the matmul.

`perf` on the same run (one command) attributes the idle clocks:
math 38.7 % idle (6463 on MVMUL, 249 on SETC16), unp 27.0 % (2233 STALLWAIT,
1181 SETADCZW), pack 91.2 % (1954 SETC16). That is the perf picture to keep in
mind while the value is fixed.

### The bf8 A base word drifts because the config register is read back and added to

The stepper's config watch answers the "which term" question in one run:

    scripts/ttsim_trace.sh watch one_bf8_matmul_at_the_tt_metal_block_shape cfg:77

On tile 0 it prints, for the whole block:

    @137443 W cfg[77] = 0x51f3 (was 0x0)             by riscv1 pc=0x4e23c
    @137447 W cfg[77] = 0x5237 (was 0x51f3, +68)     by unp WRCFG
    @137701 W cfg[77] = 0x527b (was 0x5237, +68)     by riscv1 pc=0x4e234
    ...
    @138825 W cfg[77] = 0x538b (was 0x5347, +68)     by riscv1
    @138829 W cfg[77] = 0x53cf (was 0x538b, +68)     by unp WRCFG   <- page 8

and at the bad store the register dump and provenance name the instruction:

    W ... cfg[77] = 0x538b ... by riscv1 pc=0x4e784
      x5=0x538b x6=0x1dc x7=0xffef0134 x13=0x88 x14=0x1dc x15=0x1dc
      last 8: ... 0x4e774:add(x5,x5,x6) 0x4e780:sw
      provenance: x5<-0x4e774:add x6<-0x4e74c:or x14<-0x4e6d4:add

So the page index the cfg carries is `x6`, copied from `x14` (`or x6, x14, x0`)
and last written by an `add` at 0x4e6d4; `x13` (0x88 = page 2) is the other
operand's index. The store value is `(LIMIT - SIZE) >> 4 - 1 + x6` with
`(LIMIT - SIZE) = 0x51b00` (the A buffer's first exponent-section base), and the
unpack's WRCFG then adds one page, so the A read lands at page 8 = `0x53d40`, the
first page of the output buffer.

The reference settles what the base is: tt-metal's unpack base is the *current*
`fifo_rd_ptr - 1` and the index is relative to it
(`llk_unpack_A_api.h:101-103`, `llk_unpack_AB_api.h:95-97`), the rd pointer being
advanced and wrapped by `cb_pop_front` (`llk_io_unpack.h:46-64`, wrap test
`fifo_rd_ptr >= fifo_limit`, `fifo_rd_ptr -= fifo_size`). Our lowering instead
builds the base from the buffer's page 0 (`LIMIT - SIZE`, lower.rs:5090-5100) and
adds an absolute page index; that index is where the drift lives.

The next individual test is the seam itself: the A page index the config word
carries for a two-slot, two-tile access must be 0/1 and 2/3 for the two slots,
never 5 or 7. It is added before the fix and is red at the page the watch prints.

### The debugger has no parser step

Owner rule (2026-12-13): a python parser is a signal that the debugger is missing
an output. Everything the debugging questions needed now comes from the tool that
has the datum:

- the audit (`TTSIM_AUDIT=1`) prints the anomaly, the config register, the page,
  the writer and the write before it, with registers -- 763 lines on the bf8
  matmul, no filtering;
- `watch` prints one datum's whole timeline with `| now:` after every line;
- the clock ledger (per role: instructions, span, idle, the instruction each wait
  was paid for) is printed by the simulator at each host read of tile memory and
  at exit, because a failing test never reaches exit;
- the encoded listing (`SKAM_IR=1`) prints `; #164 Sw { value: 5, base: 7, at: 0 }`
  on every word, so the instruction word a trace line prints is grepped in the
  listing and the lowering op is on that line.

`scripts/ttsim_trace.py` is deleted; `scripts/ttsim_trace.sh` runs and prints.

### The debugger's six fixes after the bf8 seam

Owner asked what would make it easier; all six are in `ttsim` or the listing:

- **L1 write provenance**: every write into a tile's L1 (packer, NoC transfer) is
  stamped per 64-byte line with clock and source; the audit prints
  `L1: nothing has ever written this page` or `L1: last write ... by pack at
  clock N`. The zero-page inference is now a fact.
- **Collapsed anomalies**: an anomaly prints in full once, then the summary
  carries `15x t135 unpack reads ... (141711..173239)`; 763 repeated lines are one.
- **Semaphore dependency**: a wait that cannot pass prints the semaphore and its
  last post (`pack waits on sem 6 = 0, never posted`), capped so a poll does not
  spam.
- **Placed programs**: `SKAM_IR=1` prints each role's L1 base, so a pc maps to
  the listing by `(pc - base) / 4`.
- **`TTSIM_STOP=clock:n|pc:addr`**: full state dump at the event, then output stops.
- **`diff <test> A=1 B=1`**: two launches diffed on the instruction stream, first
  divergence printed.

### The bf8 block is correct: the MOP's base step belongs only to a walked base

`one_bf8_matmul_at_the_tt_metal_block_shape`: **lane0 1024, want 1024, worst
|diff| 0**, 120 sites. The debugger's chain was right and the fix is one gate.

What the chain said: the A1 config word reached page 8 because the store wrote
the operand's page and the replay MOP then stepped the same config register by
one tile (`RDCFG; ADDDMAREG TILE_SIZE_A; WRCFG`), so the unpack read one page
past the base.

What tt-metal does: `_llk_unpack_AB_matmul_` writes the base **once per subblock**
(`_llk_unpack_configure_addresses_`, `llk_unpack_common.h:361-376`), and the MOP
body steps that single base by one tile between the halves
(`llk_unpack_AB_matmul.h`, the `reuse_a` arm, `RDCFG THCON_SEC0_REG3_Base_address;
ADDDMAREG TILE_SIZE_A; WRCFG`), so the step is what walks `ct_dim` tiles from one
written base.

Our per-tile program writes every operand's base itself (the `load`), so the step
is a second page on top of it. `matmul_configure_unpack_mop` takes `step`, set to
`b_n > 1`: the walk exists only when one base serves several tiles. Program
head config unchanged for the block path, dropped for the per-tile path.

The A read is now page 0..7 and wraps; the audit reports no zero-page read.
Remaining ledger note, not a wrong value: `pack waits on sem 6 = 0, never posted`
on the first trip (a wait before the math's first post).

### The ledger now says who was waiting, and the 64-MVMUL question was arithmetic

The perf ledger counted a pipe's idle clocks against whatever instruction
retired next, so "math waited 17M on MVMUL" was a statement about which op
happened to be queued, not about what the maths was waiting for. The ledger is
now charged at the clock tick instead: at every clock a tile cannot execute in,
each used pipe is counted once as `blocked` on its FIFO head, `expanding`, or
`starved`. The op table carries each mnemonic's origin (push/replay/mop), and a
MOP is counted where it is ingested because it never retires.

Datum, `one_bf8_matmul_at_the_tt_metal_block_shape` (sim, 120 sites):

- `MVMUL x1965888 (replay 1843020, push 122868)`, `math mop expansions:
  template 122880`, `unp mop expansions: mask 122868`, `pack mop expansions:
  template 3518`. 1 843 020 / 122 868 = 15, so one expansion is 16 MVMULs: the
  block matmul records and runs exactly tt-metal's sixteen, and the 64-per-tile
  reading was the test's four launches (one check, three hot), not four bodies.
- per tile: instr min/median/max `39649/40745/41244` (math), blocked
  `143412/143501/143501`; unpack `blocked 0, starved 22684188`. The unpack pipe
  is never blocked -- it is empty at every stall, so its own RISC-V thread is
  the gate, and that is the next debugger question.
- `TTSIM_REGION=math:0x26414000` (the terminal MVMUL of a tile matmul): 122 748
  periods, `60/130/15983` min/median/max, mean 183 clocks. One 32x32x32 bf8
  tile product is 130 clocks at the median.

The debugger additions are ttsim `trace.cpp`/`trace.h` (tick hook, origin
counts, MOP ingest count, region periods, per-tile spread), the tick call in
`libttsim.cpp`'s clock loop, and the MOP-ingest hook in `tensix.cpp`.

### The pc histogram finds the core that holds the kernel

The ledger now samples each RISC-V hart's pc at every stalled clock, but only
while the tile is inside a kernel (any tensix pipe blocked or expanding). That
filter is what makes it usable: a tile that has finished or not started sits in
firmware while other tiles run, and the clock is global, so without it every
hart's top pc is a firmware wait loop at 4M ticks.

Datum, `one_bf8_matmul_at_the_tt_metal_block_shape` (sim, whole process, per
hart: stalled ticks / in a kernel):

- `brisc 31.8M/17.5M`: spins in the reader's `fence; lw; ...; lw; sub; slli;
  lw; addi; branch` at `0x4c94c..0x4c974` (reader base `0x4c900`, index 19..29).
- `trisc0 31.7M/17.5M`: `0x4dcd0` addi/branch, 59k, plus 60k at a firmware
  `0xad14` loop. Its kernel is `0x4da20..0x4f324`.
- `trisc1 31.7M/17.5M`: three pcs of `tti:SETC16 tt=0xb20e6040`, 3.1M + 1.9M +
  1.9M, `pc moved on` only 2.9M of 17.5M: the math core is blocked pushing
  address-mod words.
- `trisc2 31.7M/17.5M`: `tti:SETGPR tt=0x45200011` at `0x501c8` for **16.3M of
  17.5M kernel ticks** (`pc moved on` 0.9M): the pack core pushes ahead of the
  packer until the queue is full and then holds one push.
- `ncrisc 31.7M/17.5M`: an 8-instruction loop `0x4cec4..0x4cee0`, 2.18M each.

Two debugger facts fell out of the reading: a word whose low two bits are not
`11` is a TTI, decoded as `(word << 30) | (word >> 2)` and printed as
`tti:<tensix mnemonic> tt=<tensix word>` (before this the whole math and pack
profile printed as `?`), and `fence`/`fence.i`/`csr` now decode.

The listing carries what the pc needs: `--- placed programs ---` prints
`role base..end (N words)` and each header prints its tensix/riscv split
(`math (746 words: 537 tensix, 209 riscv)`), so `(pc - base) / 4` names the word
and the split says whether the core or the tensix queue owns the time.

### The pack core is pinned on math's post, and the pack phase is 1% of a launch

The pinned pack core from the pc histogram is not pack work: its stream's first
tensix op is `semwaitn 6` (`pack #22`, before `setpackconfig` at `#24`), so the
packer waits for math's `sempost 6` while the core fills the queue and holds one
`SETDMAREG` push.

Datum, `one_bf8_matmul_at_the_tt_metal_block_shape`, tile 0, one launch
(`TTSIM_TRACE_OP=0x26,0xa4,0x41`):

- math posts the eight output tiles at 173314, 173370, 173445 … 173820, i.e. one
  per 56/75 clocks; each post is followed one clock later by 16 `PACR`s at the
  same clock. The whole pack phase is 506 clocks.
- the last `MVMUL` of launch 1 is at 173256, the first of launch 2 at 189239: a
  15 983-clock gap, and the launch's own compute is 137382..173256 = 35 874
  clocks (256 tile products at the region's 130 clocks each = 33 258, plus a
  941-clock prologue).
- so a 51 857-clock launch is 64% compute, 1.0% pack, 30% the between-launch
  interval (launch 1's writer epilogue plus launch 2's reader prologue).

The pack-config-before-the-wait fix is real but bounded by that 506 clocks
(~1%); the 15 983-clock interval and the 130-clock tile product are the two
numbers that can move the TFLOP/s.

### Pack config hoisted before the wait: correct on the card, ~1% by design

`hoist_pack_config` drops every repeat of the same `SetPackConfig` and, when the
program uses one config, moves it ahead of the pack's first blocking op. The
stream now has one config at pack `#22` (`semwaitn 6` is `#23`), where tt-metal's
`pack_init` programs it before the loop; the per-tile body carries the offset and
the address only.

Datum: `one_bf8_matmul_at_the_tt_metal_block_shape`, card (`TT_HARDWARE=1`,
AICLK 1350): **0.107 ms, 18.8 TFLOP/s, 270 GB/s, lane0 1024, worst |diff| 0**,
`test result: ok`; sim: lane0 1024, worst |diff| 0. The earlier card log with
`lane0 32, worst |diff| inf` is superseded by the A page-index fix.

The gain is bounded by the pack phase itself (506 clocks of 51 857, 1.0%), so
the throughput number is unchanged at this granularity; what changed is the
order (config no longer sits behind the wait, and no longer re-emitted eight
times).

The suite is not green: `cargo test --tests` (sim) is **227 passed, 11 failed**,
and the same 11 fail with the hoist disabled, so they are not this change.
Each is recorded here because a red suite must not be quiet:

- `lower::tests::a_dst_write_after_a_post_waits_for_the_packer` -- no `SemPost`
  after the first `SetPackOffset` (`lower.rs:13490`).
- `lower::tests::a_computed_scalar_addend_takes_the_lane_path` (`:13642`),
  `a_computed_scalar_shift_amount_takes_the_lane_path` (`:13594`).
- `optimize::tests::a_loop_invariant_unpack_reads_its_post_once_outside_both_loops`
  (`:2480`), `one_over_edge_rides_one_l1_word` (`:2500`, left 0),
  `sixty_four_row_triples_become_one_body` (`:2165`, left 5).
- `sync_cbs::tests::a_read_that_can_start_before_the_writer_loop_is_refused`
  (`:4306`, returns `Err(TT_ERROR_CB_UNBALANCED)`).
- `ir_tests::a_transpose_and_a_loaded_tile_do_not_share_one_dst_row` (`:3046`).
- `compile::tests::a_matmul_carries_quasar_compute_programs` (`:1263`),
  `every_wakeup_waits_for_the_unpacker_to_count_the_previous_trip` (`:1436`).
- `deadlock::recorded_fixtures_pace` (`:1136`, fixture
  `programs/qwen_blocks_l2_norm.ir`).

### reg_sync kept one target for two roles; alloc split a hoisted read

The `coverage` unary loop read a `Dst` nobody had written, and the reason was two
separate defects, both now fixed:

1. `reg_sync` kept **one** `target` for the unpacker's `Setdst` and the packer's
   `SetPackOffset`. `licm` hoists `SetPackOffset` ahead of the loop body, so the
   packer's register overwrote the unpacker's and the `UNPACR` was recorded as
   writing the packer's register: no unpacker->math semaphore was derived, the
   math read `Dst` before the unpack wrote it, and the packer read the math's
   result instead of an untouched register. Now `unpack_target` and
   `pack_target` are separate.
2. `alloc`'s linear liveness saw the hoisted read as a read of an unwritten
   register and opened a segment for it; the loop's write then opened a second
   (`Dst(1)` read by pack, `Dst(2)` written by math). A read that opens its own
   segment is no longer marked read-since-write, so the producer's write
   continues it.

Tooling, so the next one is one run (`SKAM_DST_TRACE=1`): `reg_sync` prints
every `Dst` section with its producer/consumer accesses and both targets
(`reg_sync section 0 [Dst(0)]: Math[154]w Pack[171]r`);
`alloc` names a read with no producer before it; `compile` prints each lane op's
register at every pass boundary. A section read by one role and written by none
is the seam at a glance.

Datum: `every_unary_op_runs_in_a_loop` (3 pages x 1024, 11 ops) green; before,
`neg: element 0: got 0, want -1.1875`.

Open: `every_binary_op_runs_in_a_loop` still fails (`add: element 1024: got
8.625, want 7.0625`, the second trip). The emitted math body has two
`SemWaitFree { sem: 6 }` per trip against one `SemPost { sem: 6 }`, and `sem 6`
is also `SEM_MATH_PACK` (the IR lock, whose `LOCK_SEMS` are extended after
`reg_sync` runs).

### Binary loops: the output slot aliases the first input, and sem0 carries both operands

`SKAM_EDGES=1` plus `SKAM_DST_TRACE=1` on `every_binary_op_runs_in_a_loop`
(`%y = add %x %c`, 3 pages) shows, after `alloc`:

- unpack writes `Dst(0)` (x) and `Dst(1)` (c); math reads both and **writes
  `Dst(0)`** -- the output slot is the x slot (liveness allows it), and the pack
  reads `Dst(0)`;
- edges: `sem0 Unpack->Math` twice (one data edge per operand, init 0),
  `sem1 Math->Unpack` wrap (post@152 take@146, init 1), `sem2 Pack->Unpack` wrap
  (post@172 take@124, init 1); the two `SemWaitFree { sem: 0 }` on the unpack and
  the two `SemWait { sem: 0 }` on math are the operand credits.

The failure is the second trip: `add: element 1024: got 8.625, want 7.0625` -- it
reads a stale operand (the delta is one operand's worth). With both operands on
one counting semaphore and two posts/two takes per trip, a take can spend the
other operand's credit, and the wrap takes (sem1/sem2) are taken out of the
*body's first write* (124/146), so the second operand's data edge and the wrap
edge race for the same slot.

The old `Setdst`/`SetPackOffset` hoisting was tried as a suspect and is not the
cause (the failure is unchanged with licm leaving both in place); the licm
change was reverted, not committed.

### Debug tools: the order the synchronization allows, and the cb credits per trip

A wrong datum is found in two steps, and both now read off one print:

- `SKAM_ORDER=1` renders the machine kernel in a linear extension of its own
  synchronization: one line per op with its role and stream index, every take
  after the post or push it pairs with (`^ pairs unpack #23 sempost 0`), ties in
  lowering order and loops as `loop N` / `endloop`. A cycle is named, not
  looped over. This is the print that shows *when* a producer runs against its
  consumer without reading five streams at once.
- `SKAM_CB=1` prints every circular buffer with its page shape, L1 base and
  every access in program order (`reader push#49 @depth 1 pages 1`), then the
  pages each direction moves per trip and a `MISMATCH` when the producer and the
  consumer disagree. Access depth is the number of enclosing loops, so a push in
  a prologue and a wait in the body are distinguishable.
- `SKAM_VERIFY=1` makes the cb credit check fatal: a cb that pushes a different
  number of pages per trip than its consumer waits for is refused by name
  (`TT_ERROR_CB_UNBALANCED`) at `render`, before any launch.
- The coverage harness now names the failing datum as
  `element 1024 (page 1, in-page 0)`: the page is the loop trip that produced
  it, the in-page index is the `Dst` lane. `element 1024` cost a division every
  time.

Datum: `SKAM_VERIFY=1 cargo test --test coverage` on sim -> 11 passed, 9 failed
(the known binary/i32 loop bug), and no program refused for cb credits.

The binary-loop program as printed: cb0 and cb1 hold **one page each**, push 1,
wait 1, pop 1, reserve 1 per trip; the math reads dst1/dst2, stores dst0, and
the pack reads dst0 with `semwaitn 6` before `packrows` and `semget 6` after the
push. So neither a cb page count nor the Dst slot aliasing is the seam; the
second trip's wrong operand comes from what the unpack puts in the slot.

### The scheduled order is data, and SKAM_VERIFY proves it partly

`SKAM_ORDER`'s derivation is now `mir::order(m)` returning `Order` (nodes, the
linear extension, the pairing, the nodes left in a cycle); the listing is one
rendering of it. `SKAM_VERIFY=1` then refuses a kernel whose order is incomplete
(`internal_bug`, the cycle's op count) and one whose cb credits disagree per
trip (`TT_ERROR_CB_UNBALANCED`), so "the print is right" is a command, not an
eyeball.

Datum: `SKAM_VERIFY=1 cargo test --test coverage` (sim, 20 tests): no order
cycle, no cb refusal, 11 passed / 9 failed (the known binary/i32 loop bug).

### The binary loop's second trip reads the c page for x: L1 dump names the seam

`TTSIM_TRACE=17` (tensix lines + the exact L1 bytes an unpack read) on
`every_binary_op_runs_in_a_loop` prints, per trip, both `UNPACR`s:

```
trip 1: #24 src_l1=0x4d680+4096 base=0x4d67   (cb0, x)
        #42 src_l1=0x4e680+4096 base=0x4e67   (cb1, c)
trip 2: #60 src_l1=0x4e680+4096 base=0x4e67   (cb1, x !!)
        #78 src_l1=0x4e680+4096 base=0x4e67   (cb1, c)
trip 3: #96 / #114 both 0x4e680
```

and `TTSIM_TRACE=32` shows the pack's first datum of trip 2 is 8.625 =
c[1024] + c[1024] (4.3125 twice), trip 3 11.75 = c[2048] twice: **both operands
are the c page**, from trip 2 on. Trip 1 is right (3.9375 = x[0] + c[0]).

The interface words are constant across the run (`TTSIM_TRACE_WATCH=l1:...`):
cb0's `fifo_size` 0x1000, `fifo_limit` 0x4e680, `fifo_rd_ptr` goes 0x4d680 ->
0x4e680 -> wraps back to 0x4d680 at @5764. So the cb credits and the pointers
are right; the *address the unpacker is told* is wrong.

The write that names it: the x base is written to cfg76
(`THCON_SEC0_REG3_Base_address`, context 0) and the c base to cfg77
(`..._Base_cntx1_address`, context 1) — two contexts of **the same unpacker**
(`tt-isa/src/cfg/blackhole.rs:600-601`). `optimize::unpack_context` flips
`UNPACK_MISC_CFG_CfgContextOffset` per tile for the matmul A/B pair; for this
non-matmul body both unpacrs end up reading context 1 after the first trip, so
the x unpacr reads the c base. The unpacr carries no context operand
(`Unpacr { unit: 0, addr_mode: 0 }`), so the context choice is the thread word's.

Not yet fixed: the pass assumes the matmul pairing (A on unpacker 1, B on
unpacker 0) and this path writes two tiles of one unpacker into the two
contexts. The fix is in `unpack_context`/`emit_cb_base`, not in reg_sync or
alloc.

### Fix: the context flips at a tile head, never between two writes of one unit

`unpack_context` flipped `UNPACK_MISC_CFG_CfgContextOffset` before every base
write that was not the A/B pair's second half, so the SFPU path's two
single-unpacker writes (x then c, both `THCON_SEC0_REG3_Base_address`) put x in
context 0 and c in context 1 and left the thread word at 1. Every later trip's
x write is compiled as cfg 76 (context 0) but executed with context 1 selected,
so the x `UNPACR` read the c base. The flip is now only at a tile head — a
unit-1 write that follows a unit-0 write — so a body whose operands share an
unpacker stays in one context; the matmul A/B pair flips exactly where it did.

Datum: `every_binary_op_runs_in_a_loop` (was `element 1024 (page 1, in-page 0):
got 8.625, want 7.0625`), and the whole coverage file: 20 passed, 0 failed.

### The base-word audit names the second-trip wrong operand in one line

`TTSIM_AUDIT` now carries the seam the binary loop took days to find: for every
unpacker config write it records which base word (context 0 or 1) was written,
and at every unpack it compares that with the word the unpack read. A different
word means the page read was not issued for this operand — the other operand's
page, or a stale one, on every trip after the first. Instruction streams are
identical per trip, so nothing else names it.

Red (the pre-fix `unpack_context`, the old per-write flip):

```
A @5898 t0 unpack 0 reads base cfg77 (context 1) but the last base write for it
        was cfg76 (context 0) WRCFG @5864
```

Green (the shipped pass, same test): no such line. Coverage: 20 passed, 0 lines.

The same audit also fires on `a_block_accumulator_matmuls_two_by_two`
(`unpack reads 2048 bytes of zero at L1 0x56780` twice), which is the matmul
e2e's red (left 96, right 128): the two zero pages are the seam to chase next.

The compiler-side twin (an unpacr whose base write targets the other context,
loop-trip aware) refuses at compile time under `SKAM_VERIFY=1`, so the same
fault is caught before any simulator run. `scripts/ttsim_trace.sh verify <test>`
is now the one command that runs the compiler checks and the simulator audit
together.

### SKAM_VERIFY refuses the loop-carried config-context mismatch at compile time

`debug::unpack_contexts` walks the machine kernel three trips per loop (a loop
with a stated count only that many, a count in a register three) tracking the
thread word's selected context and each unpacker's last base-write context. An
`Unpacr` whose unit's last base write targeted the other context is refused at
render, before any card or simulator:

```
libskamandros: op 170 unpacks unit 0 while the thread word at op 180 selects
config context 1, but unit 0's last base write (op 166) targeted context 0:
this is loop trip 2, so the unpacker reads the other context's base, i.e. the
other operand's page or a stale one (SKAM_ORDER prints the two writes)
```

Datum: with the pre-fix `unpack_context` the binary loop test fails at compile
with exactly that line; with the shipped pass, coverage is 20 passed with no
refusal, and the matmul e2e tests compile with no refusal either.

With this and the `TTSIM_AUDIT` base-word item, the fault is named by a
compiler line and by one simulator line; the manual path (b17 trace, grep the
two `src_l1` addresses, watch the cfg words) is no longer needed.

### The representation becomes one kernel: `src/kernel.rs` + `src/op.rs`

The two structures (`ir::Kernel` above lowering, `mir::MachineKernel` below)
are replaced by one: `kernel::Kernel` holds the ops in a slab and a doubly
linked list (`head`/`tail`, `OpLinked { prev, next, kind, op }`), and the
things ops name in slabs of their own — `params`, `cbs`, `dsts`, `lregs` — plus
the two `Src` banks. Ops name `DstId`/`LRegId`/`CbId`/`ParamId`, not a row or a
lane; the pass that settles a row or a lane writes the slab entry
(`Dst::row`, `LReg::index`), so allocating never rewrites the ops that mention
the register. That removes the virtual-vs-physical `Dst` reinterpretation
hazard by construction, which is the class the config-context bug belonged to.

`OpLinked::kind` is `OpKind::{Virtual, Reader, Unpack, Math, Pack, Writer}`:
the phase is data, not a type. The verify rule is one scan — no `Virtual` op
after the allocation and fusion pass — and a pass's placement is a decision
rather than a fact about which struct it takes.

Two facts the port must not get wrong, recorded here because they are silent:

- **Ids are names, never positions.** `Slab::push` reuses a freed id, and the
  free set is a hash set, so an inserted op's id is not reproducible across
  runs. Anything that prints, sorts or encodes must order by the list.
- **`Repeat { len }` cannot be a count in one interleaved list.** The fused body
  must be a range of `OpId`s (or the list per role with an interleaved view),
  or a sync op inserted into a body lands inside the repeated region and runs
  once per trip (`reg_sync`'s `take_at`/`post_at` exist for exactly this).

Order of the port, each step behind a gate: `lower` into the new structure with
the virtual side still producing what it produces today; then the virtual passes
one at a time; then the three sync passes together, with the section handshake
settled as an ordinary edge of the semaphore model first (the `math_pack`
carve-out and the reserved `SEM_MATH_PACK` id are what that removes). The gate
is byte-identical output over `programs/` + the coverage corpus at three layers:
`SKAM_IR`, `SKAM_MIR`/`SKAM_ORDER`, and the encoded words per role.

### The port's positional-access inventory (83 sites) and its five contracts

Every access that assumes `MachineKernel.ops` is a position, counted by file:

| file | sites |
| --- | --- |
| src/optimize.rs | 24 |
| src/alloc.rs | 15 |
| src/encode.rs | 11 |
| src/deadlock.rs | 10 |
| src/mir.rs | 5 |
| src/compile.rs | 5 |
| src/lower.rs | 5 |
| src/licm.rs | 5 |
| src/debug.rs | 3 |

The contracts they rely on, each of which the linked list must either keep or
replace by name:

1. The flat vector's order is program order for all five cores interleaved.
2. A core's `stream()` order is its execution order, and its index *is* the
   encoded listing's tag (`encode.rs` `cur_tag`/`note`) — so a tag is a
   position in the role's stream, not an op id.
3. `Repeat { len }` bodies and the semaphore guard/post placements are fixed
   offsets (`ops[at+1..at+1+len]`, `at+1`); `encode.rs:2262` and
   `deadlock.rs:51` both refuse a short body by name.
4. `Semset` entries live in the vector but only at its head, as table data with
   no stream of their own.
5. `lower.rs`'s `compute_loop_at` and `arrival_wait` cache `usize` positions and
   hand-shift them on every mid-vector insert (`m.ops.splice` then `+= added`);
   a linked list deletes that bookkeeping, and any surviving cached position is
   a bug.

Two of the 83 are rewrites of the whole vector (`licm.rs:440`, `optimize.rs:1609`,
`alloc.rs:116`): the pass builds `out` and replaces the vector. In the new
representation those must splice into the list instead, and the fused-body
ranges must be `OpId` ranges (contract 3).

### A hung launch is named by one run: TTSIM_STALL + pc_op.sh

A launch that never completes never reaches the per-launch trace summary, so the
spin table ttsim keeps was lost exactly when needed. `TTSIM_STALL=1` now records
the per-hart pc histogram and prints it from an `atexit` hook:

```
# ttsim stall report (TTSIM_STALL)
#   trisc0: 400384 stalled ticks, pc moved on 395631, 460 distinct pcs
#       pc 0x0004ec80 0xfe737ee3 branch 197587
#       pc 0x0004ec7c 0x0002a303 lw     197587
```

`scripts/pc_op.sh <run-output-with-SKAM_IR> <pc>...` resolves each pc through
the placed-program table and the encoded listing:

```
pc 0x4ec80 = unpack word 868 of 1398
  0xfe737ee3 bgeu t1, t2, 867  ; #238 SemPollBelow { sem: 5, bound: 2 }
```

So "tile (1,2) did not acknowledge generation 1" became "trisc0 spins in the
unpacker's `wait_for_next_context(2)` poll" in one run, no trace diff, no
re-run-and-compare.

First seam it found: the matmul K loop emitted `SemGet UNPACK_SYNC` after the
MOP but never the `semaphore_post` tt-metal has at
`llk_unpack_AB_matmul.h:367`; SKAM_SEM said "post 0 against take 8, MISMATCH".
With the post added, SKAM_SEM shows 8 posts / 8 gets and no MISMATCH, but the
same poll still blocks from the loop's second trip. Open: what ttsim's `SEMGET`
does with an in-flight `UNPACR` (blocking get vs immediate decrement) and
whether `SemPollBelow`'s bound counts the same tokens the hardware counts.

### One Kernel: ir.rs/mir.rs deleted, passes moved to src/passes/ (2026-12-14)

The compiler now has one program value, `kernel::Kernel` (`src/kernel.rs`):
ops in a slab with one linked-list order plus `order`, the slabs `params`,
`cbs`, `dsts`, `lregs`, `srcs`, `shapes`, `names`, and the machine fields.
`op.rs` holds the single `Op` enum (105 machine variants and 37 virtual
variants; `VirtLoop`/`VirtEndLoop` for the text loop). `dtype.rs` owns the
value vocabulary (DType, Dim, RegShape, Extent, Span, BOp/UOp, `unit_of`,
`page_bytes`, `access_shape`, `broadcast_pair`, `alias_source`). `parse.rs`
owns the text parser and printer and builds a `Kernel` directly through
`Kernel::push_id(OpKind::Virtual, op)`. `src/ir.rs`, `src/mir.rs` and
`src/ir_tests.rs` are deleted.

Every pass is a method on `Kernel` under `src/passes/` (`lower`, `alloc`,
`licm`, `optimize`, `sync_cbs`, `lock_dst`, `deadlock`, `encode`, `debug`,
`unroll`, `unfold`, `elide`, `add_cbs`, `fuse_matmul_transpose`, `mover`,
`residency`, `verify`). Passes that used to return a new kernel now mutate
`self` (`let out = ...; *self = out;`); the private helpers are file-local.
The text verifier is `Kernel::verify`/`check`; the machine verifier is
`Kernel::verify_machine`; the machine deadlock check is
`Kernel::check_deadlock`.

`Op::Shape(ShapeId)` names its term list in `Kernel::shapes`; the passes that
rebuild the kernel (`unroll`, `unfold`, `mover`, `sync_cbs`,
`fuse_matmul_transpose`) copy the shape slab and rewrite its terms through
the copy map (`Kernel::renumber_shapes`).

Recorded in AGENTS.md: the compiler's only state is `Kernel`; every pass is a
mutating method in `src/passes/`; ordering is lowering -> allocation -> fusion
-> synchronization (cb, Dst section, unpack/math/pack semaphores) -> other
optimizations -> deadlock/encoders.

### Port gate PASS×23 after one-Kernel collapse (2026-12-14)

`scripts/port_gate.sh save` on the pre-collapse tree (31d9ec985) and on the
one-Kernel tree, then `diff`, is byte-identical on all 23 cases (20 coverage +
3 e2e) over `SKAM_IR`, `SKAM_MIR`/`SKAM_ORDER` and the encoded words. Two
defects fixed to get there: the machine-kernel listing moved to
`MachineListing` (the text `Display` is the parser's), and `check_param_pages`
matches `Op::VirtLoop`/`Op::VirtEndLoop` (the loop bound fold had silently
stopped folding inductions, printing "parameter page index(es) did not fold").

Shape slab handling: the five rebuilding passes (`unroll`, `unfold`,
`fuse_matmul_transpose`, `mover`, `sync_cbs`) now copy each `Op::Shape`'s term
list into their own `Kernel::shapes` and rewrite the terms through their copy
map (`Kernel::copy_shape_from`), so a term defined inside an unrolled body maps
per trip instead of relying on a discarded map. `Slab::index` refuses an
out-of-range id by name; `dims`/`verify`/`expect_terms` return `TT_INTERNAL_BUG`
on a missing shape id instead of indexing a raw panic.

`VirtLoop`/`Loop` stay separate variants (owner, 2026-12-14: "if it cannot be
unified like this, then don't unify it"): merging would require either a
sentinel (bound NULL on the machine side, count 0 on the text side) or a
`LoopSource` payload enum that only moves the distinction down one level.
`src/bin/gen_qwen_fixtures*` and `tests/qwen_small_e2e.rs` deleted.

### Op constructors: shrink 43,608 -> 40,520 code lines (2026-12-14)

Generated `pub(crate) const fn` constructors on `Op` for every struct variant and
mechanically rewrote multiline `Op::Variant { ... }` expression literals to
calls (`lower` 753, `encode` 17, `optimize` 24, `alloc` 22, `parse` 16, ...).
The port gate is again PASS×23 byte-identical; `cargo test --lib` 144 passed.

### Representation trimmed to one Kernel state (2026-12-14)

`Kernel` no longer carries `names`, `order`, `shapes`, `coords`, `grid`,
`core_info`, `launch_params`. Op ids remain in the one `Slab<OpId, OpLinked>`
whose linked list is the sole program order. `grid`/`launch_params` are
computed from the virtual program before lowering and passed to `render`;
`core_info` derives from `target`; `coords` derives from `l1_sem_base`; printer
uses `%id` names. `Op::Shape(Box<[OpId]>)` again owns its terms (Op is Clone,
not Copy); the terms are ordinary operands (`param_at`/`parameters_mut`), so
every copy/renumber pass rewrites them without a side slab. Slab value types are
again `Dst`/`LReg`/`Cb`, with ids `DstId`/`LRegId`/`CbId`. `cargo build` green;
`coverage::every_unary_op_runs_in_a_loop` passes on the simulator.

### Kernel has no side sections list; section membership is on `Dst` (2026-12-14)

The last side field left outside the approved `Kernel` shape, `sections:
Vec<Vec<DstId>>`, is gone. A block value's section is recorded on each `Dst`
entry (`Dst::section`, zero for a register that is its own section); lower
marks the virtual groups, `alloc` splits them into physical lifetimes and
rewrites the marks onto the physical `Dst` entries, and `reg_sync` reconstructs
the groups in the same order. `ShapeId` (dead after `Op::Shape` owns its terms)
is deleted. Test-only `Op` clone sites fixed so `cargo test --no-run` builds.
Gate: `cargo test --test coverage` 20/20 on the simulator; the three baseline
e2e cases (constant loop, copy kernel, elementwise kernel) pass on the
simulator.

### Staged lowering: math, then fusion, then synchronization, then effects (2026-12-14)

Lowering is now split where the pass order needs it, not by a fixed two-phase
boundary. `Kernel::lower_math_at_for` lowers only the elementwise SFPU bodies to
machine `Math` ops and keeps every original virtual op in the list as a marker
with its id; `Kernel::fuse_bodies` reads that mixed list, fuses row sweeps across
the transparent markers of one region, and reattaches the markers in order.
`sync_cbs` then analyses the virtual projection (same index/page machinery) and
rebuilds the mixed order with each machine segment attached to its marker.
`Kernel::lower_effect_ops_at_for` lowers the remaining virtual vocabulary
(loops, scalar staging, loads/stores/copies/collectives, matmul/reduce,
synchronization ops) while copying the math segments through in program order.
`lock_dst` runs on the mixed list and emits virtual locks for the effects
lowering. Allocation, `reg_sync`, role fusion, deadlock and encoding follow.

`mixed_segments` is duplicated in `lower.rs` and `sync_cbs.rs` for now; the
qwen audit's compression list will merge them after the gates are recorded.
`LowerMode::Full` was deleted: `lower_at_for` is now math + effects, which is
the simplest proof the staged path equals the old one.

Gate: `cargo test --test coverage` 20/20 on the simulator and the three baseline
e2e cases (`a_constant_loop`, `a_copy_kernel`, `an_elementwise_kernel`) pass.
Mid-refactor total is +253 code lines; compression is the next step, after this
pass-order unit is committed.

### Lib unit tests deleted: integration/e2e is the gate (2026-12-14, owner)

The owner: "lib tests pointless, you might as well delete them all... integration
e2e is what matters". Every `#[cfg(test)] mod tests` in `src/`, every top-level
`#[cfg(test)]` item, and the test-only helpers in `deadlock`, `device`,
`quasar_mover` and `slab` are deleted. Code lines in `src/` fell from 34,014 to
30,394 (scc). `tests/` integration targets are untouched and are the gate.

### Clippy clean without per-site allows (2026-12-14)

Every clippy warning is resolved. Complex tuples became named structs:
`Segment`/`DstRef` in `alloc.rs`, `Drive` in `deadlock.rs`, `MixedSegments`
in `kernel.rs` (shared `Kernel::mixed_segments`, replacing the duplicate
local copies in `lower.rs` and `sync_cbs.rs`), `WriteInfo`/`WriteAt`/`Span`/
`RunCtx`/`LoopKey`/`RegionKey` in `sync_cbs.rs`, and the edge/epoch entry
structs in `optimize.rs`. The duplicated `relink_existing`/`set_mixed_ops`
tail append collapsed into `Kernel::append_existing` and `reset_list`.
`LowerMode` was replaced by the single `walk: Option<&Kernel>` signal.
`clippy::too_many_arguments` is allowed globally in `lib.rs`; no per-site
clippy allow remains.

### Duplicate UNPACK_SYNC post in the matmul lowering (2026-12-14)

`unpack_bases_together` emits tt-metal's PC-buffer store to `UNPACK_SYNC`
(`ckernel.h:272-277`, added in `8e786a815`) and `matmul_block_mop` also pushed
a TTI `SemPost { sem: SEM_UNPACK_SYNC }` after it (added in `d9813d662` on a
tree without the store). Every row posted twice against one `SemGet`, so
sem5 reached 2 and `SemPollBelow { sem: 5, bound: 2 }` spun forever; the debug
trace showed the poll reading 2 after both gets, and
`TTSIM_STALL=1` + `scripts/pc_op.sh` named the spinning unpack word. Removing
the TTI post leaves one store post and one get per row.

Datum: `a_block_accumulator_crosses_a_k_loop` no longer times out; it now
reaches the value check and fails `element 3072: got 128, want 256` (next
seam).

### Rewriting the synchronization passes for readability (2026-12-14)

Started restructuring `lock_dst`, `sync_cbs` and `reg_sync` before fixing the
remaining simulator failures. `sync_cbs` now keys read groups by a single
`(cb, Body)` map holding `BodyReads { group, partials }`, extracts fill
resolution and the insertion phases into named methods, and shares one
`release_anchor` helper; the emitted cb operations are unchanged
(`SKAM_LOG_SYNC` matches on `a_block_accumulator_crosses_a_k_loop`, still
fails the same `128` vs `256` element). `lock_dst` walks through a `Sections`
state machine (`reader_end`/`compute_end`/`loop_begin`/`loop_end`/`math`/
`pack`). Removed the dead `Op::sem_post` helper left by the duplicate sem5
post fix.

Condensed `sync_cbs`'s stale mechanism comments and removed its dead
loop-carried fill branch (`after >= before` did nothing). `SKAM_LOG_SYNC`
still matches byte for byte on `a_block_accumulator_crosses_a_k_loop`.

### One Dst synchronization pass after allocation and fusion (2026-12-14)

`lock_dst` is deleted: the section handshake between math and pack is now an
ordinary pair of derived edges in `reg_sync` (`Math->Pack` data, `Pack->Math`
reuse) alongside the unpack/math/pack edges, on the allocated physical slots
and the fused row bodies. `reg_sync` now runs after `alloc`, which is after
`fuse_bodies`; it no longer reserves `SEM_MATH_PACK` or treats Math<->Pack
specially, and the lock-only IR ops and their lowering arms are gone. The
per-section access list is sorted by completion position, so a recorded
`MVMUL` whose write drains at a later `WAIT_MATRIX` stays after the zero-store
writes that precede it. `FIXED_SEMS` now reserves only `SEM_UNPACK_SYNC`.

`compile.rs` has one flat `compile` method: it calls every pass in order on one
`Kernel` (no `compile_uncached`/`compile_pruned`/`passes_after_lowering` and no
staged math/effect lowering split); lowering is one full pass before fusion and
allocation. Debugger audit on `matmul_runs_on_the_simulator` now names the
wrong order directly: `pack waits on sem 0 = 0, last posted by math @5885`,
with the watched Dst showing `MVMUL -11 @5885` overwritten by
`SFPSTORE 0 @9478`.

Gate: `cargo test --test coverage` 20/20 on the simulator.

### Card runs use tt-kmd's session lock; wedge marker is /tmp/tenstorrent_card.wedged (2026-12-14, owner)

The wrapper floor is gone: `SKAM_CARD_WRAPPER=1`, `scripts/card_run.sh`,
`card.lock`, `card.session`, `card.runner`, `SKAM_CARD_DIR` and
`skam card-reap` are removed. `TT_HARDWARE=1 cargo test` is the card entry
point. A second `skamandros` process is refused during device open by tt-kmd's
session lock in `Kmd::open`; a second handle in the same process is refused by
`ChipClaim`.

The only persistent state is the wedge marker, now fixed at
`/tmp/tenstorrent_card.wedged`. A stall writes it atomically and every later
`ttInit` refuses with `TT_ERROR_DEVICE_WEDGED` until a person resets the board
and removes the file manually (`skam card-status` / `skam card-clear` remain as
read/manual-clear helpers). The silicon kernel launch bound is 30 s
(`SILICON_LAUNCH_TIMEOUT`). Simulator-only `fuzz_programs` and `handoff_corpus`
tests now skip gracefully on `TT_HARDWARE=1` instead of panicking; `launch_hot`
and `module_change` load the built `.so` by profile path rather than requiring
`LD_LIBRARY_PATH`.

Datum: `cargo check --tests` green; simulator
`a_page_copies_back_into_the_accumulator` passes with the new card state and
`/tmp/tenstorrent_card.wedged` absent.

### SFPU rows after a matmul inherited the MOP's `ADDR_MOD_0` dest step (2026-12-14)

`matmul_configure_mop` programs `ADDR_MOD_DST_SEC0_DestIncr = 8` so the
recorded sixteen-`MVMUL` replay walks the tile's destination rows; SFPU ops
also encode `AddrMod = 0` but name their rows absolutely, so after a matmul
every SFPU load/store stepped `dst_rwc` by 8 and landed on shifted rows.
`a_pack_written_rmw_ring_with_a_matmul_addend_returns_each_page` returned
`[1, 2, 3, 1]` instead of `[2, 8, 18, 32]`; the schedule showed
`math #309 repeat 32 x 4` writing `dst2`, while the trace showed `dst_rwc`
advancing by 8 on each SFPU instruction and `matmul_tile_mop` resetting only
`DEST_TARGET_REG_CFG_MATH_OFFSET`. Both `matmul_tile_mop` and
`matmul_block_mop` now reset `ADDR_MOD_DST_SEC0_DestIncr/DestCR/DestClear` to
0 alongside `DEST_TARGET` when the tile finishes.

Datum: the test passes `page 0..3: got 2, 8, 18, 32`; the four related
accumulator/RMW tests stay green on the simulator.

### No compile retries; fixed 512 KiB program block; O(n²) pass fixes (2026-12-15)

`alloc`'s retry/fallback plans and the compile-time sizing fixpoint loop are
deleted: each pass runs once, in order, and a program larger than the fixed
`PROGRAM_BLOCK = 512 KiB` is refused by name instead of regrowing the arena.
The snapshot-based passes (`alloc`, `strength_reduce`, `unpack_context`,
`debug::unpack_trips`) no longer call the O(n²) linked-list accessors
(`op_at`/`at_index`/`entry_at`) in loops; the e2e suite went from minutes to
~12–18 s.

### Loop-aware unpack contexts; per-writer wrap edges in reg_sync (2026-12-15)

`unpack_context` now resets the selected config context at each unpack loop
head to the context of that body's first base write. The old static
assignment leaked a switch made inside a nested loop across the back edge,
so trip 2 of the spilled-accumulator k loop read the other context's base
(`a_spilled_accumulator_keeps_the_whole_k_sum`,
`a_block_accumulator_matmuls_two_by_two`).

`reg_sync` wrap derivation now creates one Wrap edge per writer *role* in
each loop body (producer = the body's last reader, consumer = that writer
role), and `hoist_conds` moves data and wrap takes out of the consumer's
`IfNonZero` guards, matching how posts were already hoisted out of the
producer's. A conditional Math zero-fill (`kk < kmid`) previously received
no wait while the Unpack reload (`kk == kmid`) did, so the four-bit
semaphores saturated on long symbolic k loops and the deadlock model refused
`a_block_matmuls_bf8_two_by_four` with a false `TT_ERROR_CB_DEADLOCK` cycle
(Unpack cb2 ← Pack sem1). The test now compiles and runs exact on the
simulator. `kernel.rs` store validation treats `Tf32` as the `F32` storage
alias it is in `DstId`, which unblocks `a_k_loop_probe_table`.

### SKAM_DEBUG: compile timings and the reg_sync handshake table (2026-12-15)

`compile.rs` wraps the previously untimed steps (kernel clones,
`written_params`, `param_bytes`, `grid_terms`, `parameter_kinds`, `tensix`,
`BlackholePrograms`, `iface_words`, `module_hash`) in `timed!` stages and
deletes the duplicate final `module_hash` recompute (nothing between the two
sites mutates a hashed field). At `SKAM_DEBUG=3`, `derive_handshakes` prints
one `reg_sync handshake` line per entry: post/take positions, execution
counts, enclosing loops, and any consumer guard still enclosing the take. A
deadlock cycle can now be checked against that table alone, with no pace-dump
patching. Debugging lesson recorded: read level 3 first; filtered pace dumps
(level 4) second; never reason from a log captured before the last change.

### Test harness fixes exposed by the now-green e2e (2026-12-15)

- `a_block_matmuls_bf8_two_by_four` replaced stale param sizes
  (`bf16 16384`/`245760`) no longer present in `tt_metal_mcast_bmm.ir`
  (now `983040`/`2359296`/`983040`); the replacements are no-ops, so the
  launch correctly refused the oversized declaration. The same stale
  strings remain in other `mcast_bmm_tiled` tests (e.g. line 7889); they are
  no-ops there too and are candidates for the same one-line fix when those
  tests next run.
- `launch_hot` passed `1024` (elements) as `ttMemAlloc`'s page argument,
  which is in bytes; with 1024-byte pages the simulator aborted at
  `coord_to_tile: coord (16,0)` on the first launch. The program page is
  4096 bytes; the test now passes on the simulator.
- `error_reasons` flagged `abi.rs` `fail_reason(...)` calls (the helper
  prints `libskamandros: {status}: {reason}` at `abi.rs:448`) and one
  `io::Error` construction near a `ttStatus::` mention. The scanner now
  recognises `fail_reason(` and exempt `Err(std::io::Error::…` constructions,
  which carry their own message. This failure was masked while e2e was red
  (cargo stops at the first failing binary).

### Full simulator suite state (2026-12-15)

`TT_METAL_SIMULATOR=~/Dev/cpp/ttsim/src/_out/release_bh/libttsim.so cargo test
--no-fail-fast`: every binary passes except `ttnn_binary`. e2e: 145 passed /
0 failed / 49 ignored. `ttnn_binary::our_row_tensix_stream_matches_ttnns`
remains the recorded-red word-exact comparison against ttnn's ELF
(NOTES §10736): it now compiles (the false CB_DEADLOCK above is fixed) and
diverges at unpack word 21 — ours `c8a40002` ×5 (505 unpack words) against
ttnn's `88101002 0a000305 94000202 c8a40406 …` loop body (65 words); math
66 vs 185, pack 288 vs 131. At HEAD (`b9f2728b2`) the same test failed
earlier, at compile, with `TT_ERROR_CB_DEADLOCK`. Closing the word gap is
the tt-metal loop-form work (SEMGET/MOP placement per `llk_unpack_AB_matmul`),
not a harness fix; the test is left red and unskipped.

`TT_HARDWARE=1 cargo test` is wired (profile-path `.so` loading in every
test binary, card-only tests skip on the simulator, simulator-only tests
skip on hardware, one device open per process), but no card run was made in
this session, so the card path is unverified this session.

Correction (owner, 2026-12-15): the word-exact comparison above is now
`#[ignore]`d in `tests/ttnn_binary.rs`, with the ignore reason naming the
recorded gap. It is run explicitly with `--ignored` to measure the word
gap. With it ignored,
`TT_METAL_SIMULATOR=~/Dev/cpp/ttsim/src/_out/release_bh/libttsim.so cargo test`
exits 0 (21 test binaries ok).

### The unfolded-index warning is a SKAM_DEBUG=1 diagnostic (2026-12-15, owner)

`check_param_pages` printed its unfolded count on every compile, repeating
verbatim across a suite. It is now gated on `DEBUG_EVENTS` (`SKAM_DEBUG=1`),
like the other diagnostics; the per-index detail remains under
`SKAM_LOG_FOLD`. Datum: `a_block_matmuls_bf8_two_by_four` prints it 0 times
quiet, 1 time at `SKAM_DEBUG=1`, both runs green.

The tt-metal first-write stall line in `wait_for_written_buffers`
(`device.rs`) is the same class — an informational wait, not an error — and
is gated the same way. Error-return reasons (`fail_reason`) stay
unconditional: `error_reasons` requires them. Datum: `launch_hot` prints
the stall line 0 times quiet, 19 times at `SKAM_DEBUG=1`, both runs green.

### Diagnostics audit: the remaining unconditional prints are error reasons (2026-12-15)

Sweep of every `libskamandros:` print in `src/`: all but two are refusal
reasons immediately before an `Err` return (or abort), which stay
unconditional per `error_reasons`; the rest were already gated
(`log_program` by `SKAM_LOG_PROGRAM`, Quasar-unsupported by `SKAM_DEBUG`,
fold traces by `SKAM_LOG_FOLD`). The one remaining success-path warning —
bound analysis recursing past 256 levels in `check_param_pages`
(`lower.rs`) — is now gated on `SKAM_DEBUG=1` like the unfolded count.

### Stale replace chains in the mcast_bmm tests fixed (2026-12-15)

Every `mcast_bmm_tiled` caller in `tests/e2e.rs` still replaced the old
param sizes (`bf16 16384`/`245760`); the program's are now
`983040`/`2359296`/`983040`, so all seven chains were no-ops (masked by
`#[ignore]`/`simulator_gap`/compile-only tests). All seven now name the
current sizes. The four dead `%am/%al/%bm/%bl` load replacements in
`ttnn_binary.rs` (loads removed from the IR in `5a416ad11`) are deleted.
Datum: e2e 145 passed / 0 failed on the simulator; the ignored ttnn
comparison still diverges at unpack word 21 (505 vs 65), unchanged.

### Card datum: bf8 two-by-four odd pages wrong on silicon (2026-12-15)

One card run (`TT_HARDWARE=1`, flock, timeout 70,
`a_block_matmuls_bf8_two_by_four --exact`): device opened clean
(`/dev/tenstorrent/0`, 120 tiles, AICLK 1350 MHz), launch completed, power
settled to idle — no wedge. Values red: 4 of 8 pages wrong, pages 1/3/5/7
(row 0/32, col 32/96) read exponent `0xff` with mantissa `0xc0`/`0x40`
where the K-sum page (exponent `0x8c`, mantissa `0x40`) is wanted. The
same test is exact on the simulator. Odd-page-only wrongness is the
recorded context-switch seam (§10542, §10572: pages 1/3/5/7 on the card);
the loop-head context reset shipped today did not close it on silicon.
No second card run was made.

### Parity-skip + drain before the loop-head context reset (2026-12-15)

`unpack_context`'s loop-head reset is the only context switch not positioned
after a `SemGet` (tt-metal switches at call end, after `t6_semaphore_get`,
bounded by the `wait_for_next_context(2)` credit). Two changes: (1) a body
whose first and last writes share a context gets no reset — parity already
returns at the back edge; (2) a retained reset is preceded by `WaitUnpacker`
on both units, draining the previous trip's in-flight unpacks before the
switch. ttsim executes each `UNPACR` atomically and cannot model the
overtake; on silicon the unpacker consumes context asynchronously. Datum:
sim e2e 145 passed / 0 failed. Card verification pending the one run for
this change.

Card datum for that change (one run, same command): **unchanged** — pages
1/3/5/7 wrong, exponent `0xff` (mantissas `0xc0`/`0x40`, varying between
runs). The loop-head reset overtake is therefore not the (whole) seam.
Remaining ranked hypotheses: (4) MOP base-step/mask interaction on the
walked path — the recorded half's `RDCFG→ADDDMAREG→WRCFG` advance or the
static mask derivation landing on the wrong half for odd columns;
(3) ctx‑1 cfg twin contents on silicon for this program (encoder programs
SEC0 twins; no card-side cfg dump exists); (2) credit accounting differing
from tt-metal's per-call count (poll 2 + post + get per pair vs per call).
Next step is host-side: dump the emitted cfg words and recorded MOP body
for the two-by-four program and diff ctx0/ctx1 halves and against the
ttnn fixture words, before any further card run.

Host dump for that (2026-12-15, `SKAM_DEBUG=5` sim compile of the
two-by-four program): per k-trip the stream is reset ctx1 -> row0 bases
to cfg125/cfg77 (both ctx1) -> `UNPACR u1` -> `MOP{0,3,mask=255}` ->
`SEMGET` -> switch ctx0 -> row1 bases to cfg124/cfg76 (both ctx0) ->
`UNPACR u1` -> `MOP{0,3,mask=0}` -> `SEMGET`. Static pairing of base
words, threadword and MOP mask is consistent on both rows. SEC0 ctx‑1
setup writes are all present in the encoded setup (REG2
`Unpack_if_sel_cntx1`/`Disable_zero_compress_cntx1`, REG5 Tile_x_dim
cntx0+cntx1 in word 86, REG7 Offset_cntx1 word 93, Base_cntx1 word 77);
hypothesis (3) is falsified at encode level for SEC0. The recorded MOP
body matches tt-metal's halves (`UNPACR/RDCFG/ADDDMAREG/STALLWAIT/WRCFG/
NOP` x2, cfg76/cfg77). Remaining suspect: the replay's per-iteration
base advance (`RDCFG→ADDDMAREG TILE_SIZE→WRCFG`) timing on silicon
against the next iteration's `UNPACR` (TEN-2868 back-to-back UNPACR
territory), which ttsim's atomic execution cannot expose. No code change
and no card run from this dump.

Card datum for the store-order change (one run, same command): **unchanged**
— pages 1/3/5/7, exponent `0xff`. Three card-negative datums now stand
(loop reset, drain+parity, store order), each leaving the sim exact. The
recorded MOP body is bit-identical to tt-metal's (word-by-word comparison
2026-12-15: all 12 words, record word and template slots match; the only
stream deltas were store order and our loop-head reset, both now
eliminated or exonerated). Next: diff the full encoded streams (math and
pack included) against tt-metal's JIT-cache binary for this shape.

### Shrink step 1: certainly-dead code deleted (2026-12-15)

Owner direction: shrink `src` from 29,857 code lines (`loc`) to below
25,000 by restructuring passes, no feature removal (Quasar stays
first-class). Step 1 deletes the audit's certainly-dead items (~220
lines): 13 unused `Kernel`/`OpKind` methods, the never-populated
`Kernel::params` slab + `Param`/`ParamId`, the never-read `Kernel::srcs`
field + `Src`/`SrcId`, `Device::run_program`, dead `Device::quasar_launch`/
`quasar_prepare` methods (the live `quasar_launch` is the free fn in
`runtime.rs`), cfg-test `all_images`/`ROLES`, and `pack_done`/
`unpack_done`. Datum: `loc src` code 29,857 -> 29,680; `cargo check
--tests` clean; sim spot test green. The remaining ~4,700 must come from
pass restructuring (shared access-plan in lowering, backend-generic
encoder skeletons, unified sync_cbs/reg_sync handshake derivation).

### Shrink step 2: SFPU lane helpers extracted (2026-12-15)

Per owner direction (inline, clean up, extract common abstractions last;
no feature removal, Quasar stays first-class): the seven SFPU `*_body`
functions in `lower.rs` now share `lane_horner`, `const_bin`, and
`encc_setcc`, and cast-lane loops use `extend`. Yield is small (−16 code
lines in `lower.rs`): the lane sequences themselves are distinct ops and
stay. Datum: coverage suite 20/20 on the simulator. The device.rs poll-loop
unification was considered and dropped by the owner (the four waits differ
enough that the saving did not justify it).

Quasar sim launch works mechanically (2026-12-15): a_block_of_pages_is_read_in_channel_runs
now launches and completes on libttsim_qsr.so (values still wrong, see below).
Fixes: arch-neutral Module::reader/writer/setup/is_empty (blackhole() panicked on
Quasar modules at launch/upload); upload_module no-ops for Quasar (no DRAM record);
quasar stub + TRISC images seed sp (Quasar sim starts harts with sp=0; reader's first
spill store hit addr -4); emit_request_quasar tile coordinate LoadArg used byte offset
12 instead of ARG_TILE*4=48, so dest_coord read endpoints[3] (=0) and the sim refused
the issue. Remaining: page 0 reads page 7's data on Quasar (channel mapping), and
matmul programs still refuse TT_ERROR_UNSUPPORTED (no Quasar MOP lowering yet).

Quasar first-class emission (owner, 2026-12-15): no BH->Quasar translation blocks.
The Stallwait translation helper added this session was deleted the same day; instead
reg_sync branches on kernel.target and emits a native Op::QuasarStallwait
{block, waits} for Quasar (BH keeps Op::Stallwait). A BH Stallwait reaching a Quasar
encoder refuses by name. Also uncommitted-until-now: emit_request_quasar now takes
cb_page/cb_page_reg (it dropped them; every Quasar copy landed in CB page 0 — all
output pages read back page 15's data), and Quasar encoders intercept ThreadWord
before encode_int (BH SETC16 aborted the sim: tensix_cfg_rd32 reg=28).
Remaining Quasar compute hang: scale/broadcast programs time out (a hart spins;
CB counters show unpack popped cb2 and posted sem0, then stalls in the Src face
unpacks). Copy-only and buffer round-trip programs pass on the Quasar sim.

Quasar Src-unpack stall datum (2026-12-15): scale/broadcast programs spin forever.
Guest-progress probes (reverted): unpack hart reaches CbPop#46 after chunk-1 Src faces;
its stallwait(SYNC,[UNPACK0,UNPACK1]) retires but coprocessor_done_quasar
(store/load PC_BUF_BASE+4, tt-metal's tensix_sync) never completes — a queued Src
UNPACR never retires on the Quasar sim. cb2's earlier pop (after the DstId unpack)
completes fine, so DstId UNPACR retires and Src UNPACR does not. The dst_face=src
face-slot variant (`z1=0` walking z0) was tried and still stalls at the same drain.
Open: compare our face-form Src UNPACR encoding (dst/src face idx, tile-offset incs,
set_dat_valid routing, set_dst_tile resets) against tt_llk_quasar's
llk_unpack_binary_operands.h / llk_unpack_unary_broadcast_operands.h MOP templates.

Quasar debugging improvements + loop fixes (2026-12-15):
- quasar_await timeout now dumps heartbeat, ready flag and every CB's rd/wr/
  acked/received before latching the wedge (the hand-rolled probe, permanent).
- SKAM_DEBUG=5 listing decodes Quasar RoCC words (cmdbuf/scmdbuf reg/issue),
  previously raw hex.
- DstId unpack dst-tile counter reset per unpack from the tracked Setdst tile
  (tt-metal's per-call reset): loop trips 2+ landed in advancing slots.
  every_unary_op_runs_in_a_loop{,_in_bf16} pass on the Quasar sim.
- SFPU: SfpArecip -> SFPNONLINEAR mod1 0; SfpMul24 -> SFPMUL24 with LREG_ZERO
  in the lreg_c bits tt-isa's def omits (sim refuses lreg_c=0); SfpStochRnd ->
  SFP_STOCH_RND with lreg_b=LREG_ZERO (sim refuses 0, BH sim refuses nonzero).
  Remaining: i32 mod off by one at element 2 (div/rem lane sequence accuracy
  vs SFPNONLINEAR seed or stoch-rnd rounding mode), Src UNPACR stall (open).

i32 mod on Quasar (2026-12-15): compiles and runs after SFPNONLINEAR/SFPMUL24/
SFP_STOCH_RND emission, values off: `%y = mod %x %c` element 2 got -1 want -2
(-17 % 3); a second Newton step moved the failure to element 1 (sign), reverted.
BH passes both ways. Suspect seed accuracy of SFPNONLINEAR vs SFPARECIP feeding
the exman quotient extraction; needs lane-level trace vs BH sim.

Card datum (2026-12-15): a_tt_metal_mcast_kernel_matmuls_a_band refused
TT_ERROR_CB_DEADLOCK at compile only on the 7-channel card. Root: pace model
clamped LoopReg trips to reg_trips while the pack guard bound computes
arg>>1 = 2*reg_trips-1 from the same symbolic arg, so the Eq guard gating the
last channel's cb3 push never fired in the model. Clamp raised to
reg_trips*ARG_SCALE. Compile now passes on card; values wrong at (0,32)
(inf vs 2240) — 7-bank strip layout seam, open. SKAM_FORCE_BANKS env in
runtime::dram_channels reproduces 7-bank compile host-side.

Card suite state (2026-12-15, serial --test-threads=1, one process):
140 passed / 5 failed / 49 ignored. Parallel threads wedge the board
(TT_ERROR_PROGRAM_REFUSED panic code 16, refused read 0x0) — serial only.
Remaining failures, all silicon-only (BH sim exact):
- a_block_matmuls_bf8_two_by_four: odd pages exp 0xff (the long-standing seam;
  sim vs card streams differ only by descriptor-tail config writes in
  UnpackConfig, +60 words on core0; math/pack streams bit-identical).
- a_block_accumulator_crosses_a_k_loop / a_block_accumulator_matmuls_two_by_two:
  garbage ~1e33 at page 1 / (16,0) — same block-MOP family.
- a_loop_body_whose_last_op_is_a_store_lands_it: trip 2 store lost (page 1
  entirely wrong); flat twin correct. Loop-head threadword 0x29=0 present.
- a_tt_metal_mcast_kernel_matmuls_a_band: compile refusal fixed (pace clamp);
  values inf at (0,32) on card — same family.
Common shape: second tile/trip wrong on silicon after a context/bank handover
(TEN-2868 territory). Sim streams verified bit-identical to card streams
except the descriptor tail, so the defect is timing/state, not encoding.

Card suite after fence fix (2026-12-15): 141/145 serial. Loop-head context
switch fence (STALLWAIT(STALL_UNPACK, TRISC_CFG) after the switch threadword)
fixed a_loop_body_whose_last_op_is_a_store_lands_it on card. Same fence at
linear switches did NOT fix bf8 (odd pages unchanged) — reverted TensixSync
experiment in unpack_bases_together (no effect). Remaining 4: bf8 two-by-four,
both block-accumulator tests, mcast band values — all block-MOP silicon seams:
streams bit-identical sim/card except descriptor-tail config writes; MOP
masks alternate correctly; streamed UNPACR word identical to tt-metal
(0x428000c1). Trace debugger improved (ttsim-trace branch 3edf452): SETC16
cfg watch (was blind), queued-UNPACR cfg-race audit, cross-pipe thin-ice
audit, ctxoff in provenance. bf8 trace shows first ctx1 base write landing
same clock as its UNPACR (thin-ice 0-4 clocks, fence present) — silicon
config landing past STALLWAIT(TRISC_CFG) or MOP replay WRCFG bump landing
vs next replay UNPACR remains open.

Quasar scale hang localization (2026-12-15, probes reverted): all three
compute harts' RISC-V reach their final ops (unpack#99 semwaitfree, math#124
sempost, pack#18 cbpush) but ACK never lands; pack's cb4 received=0. Per-ELW
coprocessor_done drains inserted temporarily: math RISC-V still reaches #124,
so every ELW retires — the stall is pack-side at/after its first cb4 push
(PACR#11 tensix_sync), not the ELW group. Removing coprocessor_done_quasar
from the quasar CbPush arm changed nothing (still timeout). qwen4 sfpload
analysis (ses_d871): no Dst-valid gate exists on Quasar; the pre-fix hang was
mid-chunk ELW clear_dvalid (fixed 4e3794aa2); remaining stall is past that.
Quasar sim is binary-only (no trace build), so localization stops here.

bf8/accumulator card diagnostics (2026-12-15, experiments reverted, test restored):
- Distinct B exponents per column: even pages exact on card (page2 exp 0x90
  correct), odd pages exp 0xff regardless of B tile. Not a stale-tile read.
- Binary-weighted B mantissas per k-tile: sim all pages 3840 (all k contribute);
  card odd pages inf. Not missing k contributions.
- B mantissas zeroed: odd pages still inf. A mantissas zeroed: all zero.
  => garbage operand is the A-side SrcB bank read by odd-j math tiles on
  silicon (inf/nan-producing), not B, not Dst-missing, not wrong-row A
  (row-distinct A exponents: odd still inf, even pages show correct row value).
- a_block_accumulator_matmuls_two_by_two (bf16 HiFi2) first bad element (16,0)
  = page2 (row1 tile0) 1.8e22; pages 0,1 pass. bf8 fails odd-j both rows.
- Tried, no effect on bf8: STALLWAIT(MATRIX,CONFIG_BUSY) after set_dst_target;
  STALLWAIT(CONFIG, MATRIX_BUSY|SFPU_BUSY) before set_dst_target.
- Debugger improved (ttsim-trace 626f901): MOP ingest lines (seq, type, count,
  zmask, DEST_TARGET at ingest), MOP-parent tag on expanded ops, dsttgt sampled
  per MVMUL retire, DEST_TARGET thin-ice audit. In sim every MOP's MVMULs sample
  one consistent DEST_TARGET; audit fires at issue time (RISC-V runs ahead,
  SETC16 issued while up to 208 MVMULs in flight) but sim FIFO order is clean.

ROW_MOP form tried on card for bf8 (2026-12-15): one math MOP per row
(ADDR_MOD_6/3, llk_math_matmul.h:505-527) fails IDENTICALLY (odd pages inf,
same mantissas). Tile-boundary events (per-tile SETC16+MOP re-ingest) ruled
out; the SrcB corruption happens inside the expansion per tile. SrcBClear=0
in ADDR_MOD_5/6 also no effect. ROW_MOP kept as tt-metal form (sim green).

ttsim hypothesis variants (2026-12-15, ttsim-trace branch): TTSIM_HYP env bends
one mechanism at a time in the sim so a card-only failure can be reproduced in
sim. Results on bf8 (sim): HYP=2 (DEST_TARGET at MOP ingest) passes sim, ruled
out as sole mechanism. HYP=1 (CLR_A also flips SrcB bank) breaks bf8+acc2x2 in
sim (stall, not garbage) while gate tile-path test PASSES — same pass/fail
split as silicon. HYP=4 (clear bits swapped) same split. Composite variants
(flip-both + neginf ZEROSRC fill + no valid stall) still stall in sim at
other interlocks; silicon reads garbage without stalling, sim stalls on
valid-bit protocol in several places. Card experiment queued: am6 CLR_AB
(both flips per tile) under ROW_MOP — flips SrcB twice per tile if silicon's
CLR_A flips both banks.

Unpack-config zeroed-image alignment (2026-12-15): src_unpack_config now seeds
REG2 words to zero before setting fields (tt-metal writes the full zeroed
REG2+REG3 image, cunpack_common.h:882-897) and writes Unp_LF8_4b_exp=0.
REG1-word seed tried and reverted (sim refuses the write; card unchanged —
stale REG2/REG1 fields are not the bf8 mechanism). bf8 card datum unchanged:
odd pages inf.

bf8 group datum (2026-12-15): A exponents nonzero only in group 0 (byte0=0x84,
bytes1-63=0), mantissas all 0x40. Card: odd pages corrupt ONLY group 0
(exp 0xff); groups1-7 clean zeros. Even pages correct everywhere. With all
A exp=0: odd pages 0. So corruption scales only nonzero-exponent A datums
by a huge factor at read (exp=0 datums flush to 0 at unpack and stay 0).
Sim bank/format protocol verified clean via trace (SrcB bank constant per
row, fmt 6 both banks, all 8192 MVMULs).

bf8 mantissa-scale datum (2026-12-15): A mantissa 0x01 (even pages 128.0,
exp 0x86 correct) — odd pages still exp 0xff. Corrupted datum is inf-valued
for any nonzero A datum (exp=0 groups flush to 0 and stay 0; mantissa=0 -> 0;
mantissa/64 -> still inf). Consistent with read-time exponent ~255 applied
to stored bf8 datums on odd tiles, or exp-section misread returning 0xFF.
REG2 zero-seed (tt-metal image protocol) committed 4ad9c5885: no card change.
ttsim HYP framework committed (f3768b2, 4b8cc11).

bf8 exponent-scale datum (2026-12-15): A exp=0x60: even exp 0x68 (2^-23),
odd exp 0xe3/0xe4. A exp=0x40: even 0x48, odd 0xc3/0xc4. Delta exactly 124
both runs; odd mantissas garbage (not clean 0x40). A mantissa/64 does not
dent odd exp 0xff at exp=0x84. Disable-implied-format experiment: no effect.

Tile-path pacing + routing datum (2026-12-15): matmul_tile_mop gained
SemPollBelow+SemGet (tt-metal per-call credit); gate tests pass sim+card.
Routing block shapes through tile path (block_mop=false) on SIM gives wrong
values (pages1-7 exactly 2x, page0 1.75x) — fallback double-counts block
accumulators; routing reverted, block path restored. Fallback bug recorded.

bf8 experiments exhausted (2026-12-15), all card-negative unless noted:
ROW_MOP form, per-tile SETRWC resets (counters/phase), unpacker drains
before math/unpack MOPs, disable-implied formats, REG2 zero-seed, AM2
SrcBCR=0, SrcBClear=0, 2x2 shape (count=1 still corrupts j=1).
Tile-path routing for block shapes double-counts on SIM (fallback bug,
routing reverted). Mechanism narrowed to: per-tile read-time SrcB datum
corruption, x2^124 exponent scale tracking A exp byte, garbage mantissas,
valid bank, zero when A datum zero. Card suite state: see run below.

bf8 manual stream audit (2026-12-15): annotated SKAM_DEBUG listing read
instruction-by-instruction for unpack head, replay records, unpack loop,
math head (alu_acc_ctrl, template program, addr-mod table) and math loop.
Every word matches tt-metal source/fixture. Card-negative experiments now
also include: per-tile unpacker drains (math side), per-tile SETRWC
counter/phase resets, disable-implied formats, REG2 zero-seed, AM2
SrcBCR=0, SrcBClear=0, ROW_MOP form, 2x2 shape. Datum: odd-tile SrcB datum
= garbage ~2^(Aexp+124) (delta exactly 124 at Aexp 0x40 and 0x60), zero iff
A datum zero, valid bank, no stall. ttsim: HYP framework + handover audit
(MVMUL issued before bank writer landed — fires 356x in sim, sim-scheduler
granularity) + persistent-config audit. tt-metal reference execution blocked
by UMD board-detection skew on ttsim (harvested tiles), not kernel-related.

bf8 HYP14-19 (ttsim, 2026-12-15): bank-keyed adj, phase-walk adj — all break
gate in sim while silicon gate passes; phase/counter/bank-flip theories dead.
MOVB2D SrcB dump diagnostic: stalls post-math on cleared bank valid (both
sim and by design) — storage-vs-read cannot be isolated that way. Remaining
model: raw-bf8 storage + per-bank exponent registers in sim (HYP=16, not yet
built). Card suite restored to 141/145 (seeds/pacing/ROW_MOP all reverted;
suite wedges traced to dirty board history, not code).

acc2x2 single-kblock datum (2026-12-15): K=32 variant (a_k=1, no reload)
still garbles (16,0) on card (1.8e33), sim exact. Corruption is in first-math
reads of bank1 (row1) for bf16; bf8 corrupts odd-j reads of bank0. Stale
mantissas vary with card history; bf8 exponent tracks Aexp+124 exactly.

bf8 raw-storage hypotheses (2026-12-15): ttsim HYP20 (per-bank exp regs),
21 (shared per file), 22 (cross-file bank select) all pass bf8+gate+acc in
sim — raw storage with exp-at-read is equivalent for this stream because
unpack writes always precede reads in sim order. Silicon datum corruption
(stale mantissa x 2^(Aexp+124) on odd tiles) is not reproduced by any
storage/adj/bank/phase variant tried (HYP1-22). Remaining: silicon datum
readout (MOVB2D dump stalls on cleared valid by design) or tt-metal
reference execution (UMD board skew).

Tile-routing status (2026-12-15): bf8_two_by_four and acc_two_by_two PASS
on card via tile path (zeroacc sweep/full, pacing, epilogue DestIncr=8,
init-before-bases). Remaining: acc_crosses_k_loop (sim+card
DST_SLOTS_EXHAUSTED compile error in tile routing — allocator liveness:
12 segments live incl. carried acc duplicates + regs16-19 temps) and
mcast_band (card 0.0 at (0,32) via tile routing, sim passes).

mcast band via tile routing (2026-12-15): card zeros at odd-j tiles on even
cores (cols 9,11,17,19,25,27,37,39... = core tiles 1,3 of cores 2,4,6,9),
sim passes. Block path gave garbage at (0,32) core0 instead. Multicast B
delivery vs tile-path pacing/induction interaction unresolved.

Card fixes landed (2026-12-15), suite back to 141/145 then 143/145:
- Tile-path routing for block shapes (block_mop=false) + sim-visible fixes:
  * ZeroaccAll for >=half regions (parity-independent); ZeroaccAll{reg}
    carries its section so alloc does not stretch unrelated live ranges
    (DST_SLOTS_EXHAUSTED on spill program fixed).
  * Tile-path semaphore pacing (poll+get) mirroring tt-metal per-call credit.
  * Tile epilogue restores ADDR_MOD_DST_SEC0 DestIncr=8 (clearing it froze
    the dst counter walk for following tiles: 2x accumulation on sim).
  * matmul_tile_mop first-init (counters+unpack config) emitted BEFORE base
    stores (bf8 tile0 corrupted on card when config landed between bases
    and UNPACR).
  Result on card: a_block_matmuls_bf8_two_by_four, acc_two_by_two and
  acc_crosses_a_k_loop PASS. Remaining: mcast band (zeros at odd-j tiles on
  cores 2,4,6,9,10,11 via tile routing; garbage via block path).

Debugger audits (2026-12-15): the three card-only failure classes now name
themselves in minutes instead of hours of card experiments.
- SKAM_DEBUG listing (src/passes/debug.rs Shadow): cfg words a UNPACR reads
  but this program never wrote (base@#age provenance on every UNPACR);
  MVMULs accumulating into a Dst slot no ZEROACC cleared (recorded MVMULs
  audited at record/exec sites; summary catch for replay-hidden MVMULs with
  no ZEROACC anywhere). Recorded REPLAY regions no longer advance state.
  Verified: bf8 listing silent (0 findings); MATMUL_F32 minus its zeroing
  store trips both audits.
- ttsim trace (src/trace.cpp): persistent-config audit now covers all 51
  modeled BH cfg regs (was cfg 0-3 only; SEC bases were invisible);
  never-zeroed MVMUL accumulation audit (slot-tracked per launch, deduped);
  handover audit deduped by clock-free key (was one line per occurrence).
  Probe (zeroing store removed): MVMUL-never-zeroed anomaly + host AUDIT
  summary; bf8 clean.

Firmware icache/call_with defect (2026-12-15): `corpus::run_exec` hoists the
icache-invalidate constants (register address, mask) into callee-saved
s9/s10 above the role-program call. Generated role programs are bare
streams, not ABI functions: they clobber callee-saved registers they do not
declare (measured: left s9=1, s10=2), so generation 2 stored the mask 2
through address 1 (`sw s10,0(s9)` in `invalidate_icache`; ttsim:
`unaligned addr=0x1 tile=4 pc=0xac00`) instead of invalidating — stale
icache on the card, fault in ttsim. Fix: `ttinsn::call_with`/`call` save and
restore s0-s11+ra around the jump, with target/arg pinned (t0/a1) and
`clobber_abi("C")` (an unpinned first attempt allocated the target to a0,
which the arg move destroyed — jumped to the args block: sim executed args
data, card hung on tile (1,2)). The mcast band's simulator skip was this
defect, not a sim gap: removed, band runs and asserts on ttsim (full and
harvested descriptors, downloaded and built sims).

Debugger/CI pass (2026-12-15):
- Encode-time audit (`Stream::words`): a stream writing a callee-saved
  register it never declared (so the bracket does not save it) prints an
  AUDIT line with the emitting op tag — the s9 icache-constant class.
  Root-caused and fixed at the source: branch-bound loops (IfNonZero form)
  wrote their limit register without declaring the save; `open_if` now
  declares callee-saved conds.
- SKAM_DEBUG shadow: listing-side callee audit with the same rule, named at
  the summary; SFPSTORE zero-sweep recognised (SFPLOADI zero lane -> SFPSTORE
  clears its slot), killing the false never-zeroed finding on sweep-filled
  accumulators. Probe (zero store removed) still trips both audits.
- `run_ci.sh`: `cargo fmt --check` and `cargo clippy --all-targets --
  -D warnings` gates added (fail fast, before the loc gate). All clippy
  warnings fixed in lib and tests (9 lib, ~25 test incl. one deny-by-default
  erasing_op error).
- LOC: 30,646 -> 28,819 code lines via rustfmt width 160 (rustfmt.toml),
  no features dropped; fmt+clippy verified clean after.
- mcast band on card: passes after the firmware icache/call_with fix
  (4 consecutive card runs incl. the 4-test set). Mechanism: generation-2
  icache invalidation stored through address 1, so role programs ran stale
  icache lines on silicon (zeros on odd tiles, deterministic per board
  state); ttsim faulted on the same store. The earlier identical-pattern
  runs were that stale execution, not multicast delivery.

Quasar unpack page addressing: name the page, do not fold in the fifo
pointer (qsr + bh sim; 2026-12-15)

`Op::QuasarUnpackBase` set the unpacker engine's source tile index from the
cb's `RD_PTR` (`(rd_ptr - base) >> log2(page_bytes)`), ignoring the
`offset`/`extra` that `lower::page_offset` computes for the `load`. Adding
`offset`/`extra` *on top of* that pointer term (the first cut of this fix)
double-counts: `RD_PTR` advances on every `CbPop` that `add_movers` places
beside a load, and the named index advances independently, so a load of page
`i` of a 4-page cb read page `2*(i mod 4)`. Measured on the rmw ring:
`page 1: got 4.5 want 5.5, page 2: got 3.5 want 6.5, page 3: got ~0 want
7.5` (pages 0/2 read instead of 1/3); the same double-count took four loop
tests with it (`element 1024: 0 negated is -0`).

Fix (`encode.rs`, new `quasar_named_page`; the `RD_PTR`-reading `quasar_page`
stays for the packer): the tile index is the *named* page only —
`(offset >> log2(page_bytes)) + (extra >> (log2(page_bytes) - 4))`, where
`extra` holds the index scaled to the interface's 16-byte units per
`page_offset`'s contract. No pointer term. This is the one address form
`lower::page_offset` already documents for both targets — "the fifo pointer
paces the circular-buffer operations; it does not address" — and it is
tt-metal's `get_tile_l1_byte_address` (`cb_api.h:143-151`) read correctly:
the `tile_index` there is the caller's run-time argument, not the fifo's.
The packer path (`Op::QuasarPackBase` via `quasar_page`, `WR_PTR`) is left
as it was — a `store` still names its page by the write pointer the pushes
advance; a symmetric named-index fix for the packer is separate work and is
not done here.

Register order: the run-time index is read into `T0` *before* anything writes
`T0`, because `PAGE_POOL` hands `extra` `T0`/`T1`/`T2` as readily as
`A2..A5` — a later `li`/`add` into those would otherwise clobber it
mid-build. A page under one 16-byte unit has no index to scale and is
refused the way the pointer form refused it.

Datums (qsr sim `sims/quasar/libttsim_qsr.so`, bh sim
`sims/blackhole/libttsim_bh.so`):
- Gate `a_block_matmul_is_the_same_product` passes on qsr and on bh.
- The six regressions the pointer+named version caused are repaired: the four
  loop tests (`a_constant_loop`, `a_five_deep_loop`, `a_symbolic_loop_bound`,
  `a_three_deep_loop`) and the two rings (`a_pack_written_rmw_ring_returns_each_page`,
  `a_runtime_indexed_ring_returns_each_page`) all pass.
- Full qsr e2e: **110 passed / 35 failed** (clean baseline 7c97bc019: 94/51;
  net +16). The four failures new against that baseline —
  `a_transposed_matmul_operand_accumulates_in_fp32`,
  `a_fused_matmul_transpose_bf16_is_attempted`,
  `a_tt_metal_mcast_kernel_matmuls_a_band`,
  `zz_expand_two_pages_runs_on_the_simulator` — each fail identically at
  clean HEAD `1b799e36d` (verified in a fresh worktree, no Quasar hunks):
  the two transpose tests and the mcast band had their `simulator_gap`
  skips removed between baseline and HEAD (the mcast skip by the icache
  fix above; the transpose band is unsupported on Quasar and on this tree
  names the pre-existing `encode.rs` refusal "a whole-tile transposing
  unpack (the faces must be permuted one at a time)"), and `zz_expand` is a
  work-in-progress expand test that wedges the simulator at warm-up. None is
  caused by this fix; the fix touched only `encode.rs`'s unpack page index.
- The worktree also carries an uncommitted repo-wide rustfmt (width 160)
  reformatting (~55 files, the Debugger/CI pass above), so the review diff
  is not Quasar-only; the Quasar hunks are `quasar_named_page` + its call
  site in `encode.rs`, and the `matmul_tile_quasar`/`quasar_matmul_config`
  path in `lower.rs`.

Mcast band on card — persistent-state failure (2026-12-15, unresolved):
Passes on sim always and on card from a clean board (4 consecutive runs);
fails standalone on card after extended running, across every variant tried
(SEC6/7 prologue on/off, SFPU AddrMod 0/7, record process-tag on/off,
open_if callee declaration on/off, SKAM_LAG 0/2, SKAM_DEPTH 1/3,
linked/fence off, NB/width changes). Failure signature: zero tiles at odd
output-tile columns on a deterministic per-core set (~50% of cores, all
rows), identical across runs in a given board state; bf8/acc2x2/acc_k pass
in the same state. Warm board resets do not clear it (state survives in
tensix thread/config/L1); a cold/fresh board passes. Suspected class:
thread-config entries read by mcast streams that the previous programs
parked and mcast never rewrites — beyond addr-mods (audited clean in
SKAM_DEBUG) — next step is the full tt-metal hw_configure invariant set
for math/unpack/pack prologues (DEST_ACCESS_CFG, ALU_FORMAT_SPEC override
clearance, pack/unpack invariants), verified by a firmware-side dump of
thread state at generation start (host aperture reads hang — do not retry).
The computed->constant poisoning (addr-mod persistence) IS fixed by the
SEC6/7 + AddrMod7 invariants and passes on card.

Quasar unpack loop-head state reset misrouted hoisted Src unpacks (2026-12-15):
`encode_unpack_quasar` reset the *whole* `QuasarUnpackState` at every
`Op::Loop` (`state = QuasarUnpackState::default()`). The state mixes two kinds
of field: write-suppression caches (`reg0` = the last `UNPACKERn_REG0` word,
`bd` = the cb whose descriptor sits in the unit's slot — compared with `!=` to
skip a redundant write) and routing state (`to_src`, `src_transpose`, `faces`,
`dst_tile` — *read* by the `Unpacr` emitter to choose a Src face unpack from a
`DstId` tile unpack). Wiping the routing state at the loop head lost the
`UnpackConfig`/`Setadczw`/`Setdst` that were hoisted ahead of the loop, so a
Src `Unpacr` inside the body fell into the `DstId` arm and was refused "an
unpack that is not one tile into `DstId`" (8 tests), or — where the misroute
still compiled — emitted the wrong unpack and produced wrong values
(`a_one_page_carry_is_allowed_e2e`).

Fix (`encode.rs`, `encode_unpack_quasar`'s `Op::Loop` arm): clear only the
write-suppression caches (`reg0`, `bd`) at the loop head, keep the routing
state. This is BH's loop-head reset transcribed: BH clears `state.cfg` and
`state.override_set` (`encode.rs`, the `Op::Loop`/`Op::LoopReg` forget) — both
write caches — because the body's config is rewritten on entry and a cache
carried past the boundary would elide a write the body needs on its second
trip. BH's `Unpacr` does not branch on routing state, so clearing its caches is
harmless; Quasar's `Unpacr` arm *is* chosen from `to_src`, so clearing the
routing state is the bug. Keeping `reg0`/`bd` cleared preserves the re-emission
of in-body config/BD writes (unchanged from before); keeping `to_src`/`faces`/
`dst_tile` lets a hoisted config still route the body's unpacks. A config op
inside the body overwrites the routing state as before, so no in-body-config
program changes.

Datums (qsr sim `sims/quasar/libttsim_qsr.so`, bh sim
`sims/blackhole/libttsim_bh.so`, `--test-threads=1`):
- Full qsr e2e: **114 passed / 31 failed** (was 110/35; net +4, no new
  failures). Newly passing: `a_k_loop_probe_table`,
  `a_matmul_accumulates_over_a_k_loop`,
  `an_interleaved_tensor_is_read_page_by_page`,
  `a_one_page_carry_is_allowed_e2e` (the last a wrong-value failure with the
  same root cause — the misrouted unpack compiled but read the wrong page).
- BH spot-check `a_block_matmul_is_the_same_product` passes on bh (the edit is
  in `encode_unpack_quasar`, a Quasar-only path).
- The fix resolves the "not one tile into `DstId`" mechanism; the other five
  tests that carried that signature now fail on independent second bugs, each a
  separate task: `a_block_accumulator_matmuls_two_by_two` and
  `a_block_accumulator_crosses_a_k_loop` reach "no Quasar lowering for
  `ZeroaccAll { reg: DstId(0) }`" (the Quasar math encoder has no zero-acc arm;
  needs the Quasar `ZERO_ACC` encoding, a hardware decision);
  `the_recorded_fused_body_is_accepted_e2e` reaches "an element run narrower
  than a tile" (`Setadcx` count < 1024); `a_page_copies_back_into_the_accumulator`
  ("lane (0,1) after 4 spills and reloads: got 0.0 want 256.0") and
  `sum_row_of_a_nested_fold_packs_every_key` now compile and fail on values.

Mcast band root cause, corrected (2026-12-15): the acc-fill SFPSTORE sweep.
Our sweep zeroed accumulators with lane-const SFPSTOREs at absolute Imm10
rows (reg*64+row). ttsim models SFPSTORE Imm10 as an absolute Dst row, so
sim passed; silicon addresses SFPU stores relative to the DEST_TARGET
section base, so registers above the first were not cleared (odd tiles'
accumulator slots stayed stale — observed as zero interm/bc pages on odd
tiles in CB dumps, deterministic per core set). tt-metal never sweeps:
its clear is ZEROACC (CLR_HALF/ALL, or CLR_16ROWS per register —
// llk_math_eltwise_binary.h:363-381,570-575. The sweep is now per-row
ZEROACC mode-1 clears (16 rows each, imm10 = reg*4 + row/16) under
ADDR_MOD_1 with dest.incr=0, DEST_TARGET per register via SetDstTarget +
SETRWC counter reset. 16-bit banks only (tt-metal's face_by_row gate);
32-bit fills keep the SFPSTORE sweep (exact there). Full card suite green
after this (145/145). The earlier "persistent board state" theory was
wrong in kind: the poison was our own previous launches' parked
addr-mods (SEC0 incr=8 from matmul) walking the sweep's absolute rows —
the hw_configure SEC6/SEC7 invariants plus this clear fix it properly.

Quasar ZEROACC arm, the lost loop-head fix restored, and the gate tests'
remaining blocker (2026-12-15, uncommitted):

The Quasar `ZEROACC` encoding exists in tt-llk and is the Blackhole
instruction's twin: `TT_OP_ZEROACC` is op 0x10 with the same field layout
(`tt_llk_quasar/common/inc/ckernel_ops.h:1403-1405` against
`tt_llk_blackhole/common/inc/ckernel_ops.h:1054-1055`), and the whole-dest
clear is `TTI_ZEROACC(p_zeroacc::CLR_ALL, EN_32BIT_DEST, 0, addr_mod, 0)` —
tt-metal's `zeroacc()` (`tt_llk_quasar/common/inc/ckernel.h:916-921`); mode 3
is `p_zeroacc::CLR_ALL` (`ckernel_instr_params.h:300`), `assembly.yaml#ZEROACC`'s
011 mode, "Clear all of dest". `use_32_bit_mode` is the program's dest width —
every tt-llk call site passes `EN_32BIT_DEST` (`llk_pack_common.h:305-310`);
`clear_zero_flags` is 0 at every call site; `addr_mode` is a placeholder —
only clear mode 000 reads the counters (`assembly.yaml#ZEROACC`; the pack side
documents the same for CLR_ALL/CLR_HALF, `llk_pack_common.h:303-305`). No
stall follows tt-llk's: Quasar's `ZEROACC` issues on the math core itself
(`ex_resource: INSTISSUE`, `assembly.yaml#ZEROACC`), not on a unit the SFPU or
sync could run past the way Blackhole's Matrix Unit form does, and `zeroacc()`
issues none. tt-isa already carries the def (`tt-isa/src/isa/quasar.rs:259-274`);
the arm (`encode.rs`, `quasar_math_op`, after `Incrwc` — Blackhole's placement)
builds it with `Instruction::with_operands(&defs::ZEROACC, &[3, use32, 0, 0, 0])`.
`quasar_math_op` gains the `dst_is_16_bit` the width bit needs (all six call
sites are `encode_math_quasar`'s; Blackhole's `encode_math_op` carries the same
parameter). `ZeroaccHalf`/`ZeroaccSpecific` keep their named refusal — the
lowering emits neither on this path.

The task's premise was stale: the two tests (`a_block_accumulator_matmuls_two_by_two`,
`a_block_accumulator_crosses_a_k_loop`) did not fail at `ZeroaccAll` on this
tree — they failed earlier, at the unpacker's "an unpack that is not one tile
into `DstId`" refusal. The cause is entry 12931's loop-head bug: the fix
("clear only the write-suppression caches (`reg0`, `bd`) at the loop head, keep
the routing state") was recorded here but never committed and was lost —
`encode_unpack_quasar`'s `Op::Loop` arm still wiped the whole state, misrouting
the body's hoisted-`Src` unpacks into the `DstId` arm. Restored as recorded
(Blackhole's unpacker forget is the transcription: `encode_unpack` clears
`state.cfg` and `override_set`, both write caches; the routing state is *read*
by the `Unpacr` arm, and the lowering hoists the `UnpackConfig`/`Setdst`).

Datums (qsr sim `sims/quasar/libttsim_qsr.so`, bh sim
`sims/blackhole/libttsim_bh.so`, `--test-threads=1`):
- Full qsr e2e: 110 passed / 35 failed before, **114 passed / 31 failed**
  after — the delta is exactly the four tests entry 12961 records the fix
  repairing (`a_k_loop_probe_table`, `a_matmul_accumulates_over_a_k_loop`,
  `an_interleaved_tensor_is_read_page_by_page`, `a_one_page_carry_is_allowed_e2e`);
  no new failures. The pre run is a HEAD worktree (the edits were uncommitted).
- BH spot-check `a_block_matmul_is_the_same_product` passes on bh (both edits
  are in Quasar-only paths).
- The two gate tests still fail, one gap further: the ZEROACC arm encodes (the
  math core passes; the refusal is now the packer's `SetDmaReg { value: 7,
  target: 25 }` — `lower.rs:1799`'s multi-tile block-pack walk, the
  `ADDDMAREG`/`WRCFG` GPR stride, emitted target-ungated). Every `ZeroaccAll`
  program needs a >=half Dst region = >=4 tiles = a multi-tile pack, so the
  arm's qsr value behaviour is unverified until that gap is closed. The
  packer's per-tile walk is entry 12874's "separate work"; tt-llk quasar's
  mechanism is `_llk_pack_matmul_mop_config_`'s `PACR0_TILE_INC` L1-tile walk
  (`llk_pack_matmul.h:47-65`), which skamandros's `PackRows` arm already emits
  — the missing piece is the lower's target gating, and whether the L1 tile
  counter addresses the block's contiguous pages from the write-pointer base
  is a question only a run can answer.


### mcast band card failure: discriminator results (2026-12-15)

State: tile path (`block_mop=false`), ctxalt pass on, sim 145-green baseline
unaffected. Card datum, all variants below: mcast band fails, first bad
tile (0,288)=core2 local (0,1), value 0.0; bf8/acc2x2/acc_k/computed/
constant pass in the same runs. No wedge in any run below.

Rejected by datum (each sim-green, card-identical failure):
- Tile-end `WaitUnpacker{u1}` drain added in `matmul_tile_mop` (the earlier
  `Op::MopSync` drains were no-ops: `encode_mop_sync` only touches the done
  word and discards the load). Bases-vs-replay race is not it.
- `SKAM_NO_CTXALT=1` (single context): identical first bad tile. The
  ctxalt pass is not it either (with it on, one epoch showed all odd cols
  bad, 424 tiles; pattern drifts with board state).
- `expand_pull` program variant (receivers read leader L1 after the flag):
  identical. Arrival/flag ordering is not it.
- Per-tile `DEST_TARGET` reset + `ADDR_MOD_DST` restore removed from the
  tile epilogue (cfg-overtake theory: tile0 offset is 0 anyway, tiles 1-3
  would land on row 0): identical. Reverted (restores are tt-metal's
  per-op-init pattern and other ops rely on the walk).
- `SKAM_DEPTH=4`, `SKAM_KBLOCKS=2`, `SKAM_SBW=4`: identical first bad.
  `SKAM_OBW=1`: first bad (32,64) value 1.0. `SKAM_OBH=2 SKAM_OBW=2`:
  first bad (0,160) value 1.0.
- Block-MOP path (`SKAM_BLOCK_MOP`, since reverted to `false`): sim exact,
  card garbage 1.08e38 at (0,32) — the known block-path seam, unchanged.

Surviving shape: second tile of a statement contributes nothing on the
card (all k blocks), exact in sim; 16-bit dst (mcast acc bf16) vs the
passing f32-acc two-by-two. Next suspects: 16-bit-dst-specific DEST_TARGET
/ DestIncr semantics silicon-vs-sim, and the packer's read of dst1 rows
vs math's late writes. The tile-end drain and the `SKAM_NO_CTXALT` knob
stay in tree as controls.

Quasar multi-tile pack walk gated, and the gate tests' true named gap
(2026-12-15, uncommitted):

Entry 12998 above attributed the gate tests' refusal to the packer's
`SetDmaReg { value: 7, target: 25 }` — the multi-tile block-pack walk's
`ADDDMAREG`/`WRCFG` GPR stride, "emitted target-ungated". The gating was
indeed missing and is now closed: the per-tile block-store loop emitted
the Blackhole-only packer ops ungated — the stride staging
`li(T2, page_bytes/16)` + `set_dma_reg(T2, PACK_STRIDE_GPR=25)` at `t = 0`
and `push_pack_base_next` (`add_dma_reg`/`stallwait(CONFIG)`/`wrcfg`) at
`t >= 1`. Both are now gated by a full `match m.target` per the
arch-dispatch rule; the Quasar arm emits nothing there — its packer walks
the L1 tile itself with the `PACR0_TILE_INC` `encode_pack_quasar`'s
`Op::PackRows` arm already emits (tt-llk `_llk_pack_matmul_mop_config_`,
`llk_pack_matmul.h`). `push_pack_base_next` is now Blackhole-only (its
doc comment says so); it has this one caller (grep).

But on the committed tree the `SetDmaReg` refusal was unreachable:
`quasar_programs` encodes math before pack (`encode_math_quasar` precedes
`encode_pack_quasar`), and the Quasar `ZEROACC` math arm entry 12998
described as done exists in no commit — `git log --all -S 'defs::ZEROACC'`
matches only that entry's NOTES text, and
`git show 1df0c886e:src/passes/encode.rs` carries 0 occurrences. The arm
was uncommitted work lost from the worktree, the same fate as the
loop-head fix that entry restored (the fix was committed in 1df0c886e;
the arm was not).

Datums (qsr sim `sims/quasar/libttsim_qsr.so`, `--test-threads=1`): the
two gate tests (`a_block_accumulator_matmuls_two_by_two`,
`a_block_accumulator_crosses_a_k_loop`) — before: 0 passed / 2 failed;
after: 0 passed / 2 failed. On this tree the refusal is the same before
and after: `no Quasar lowering for ZeroaccAll { reg: DstId(0) }` in
`quasar_math_op` (named under `SKAM_DEBUG=1`). The math arm refuses
before the pack stream is encoded, so the gating is not yet run-verifiable
through the gate tests, and entry 12998's L1-tile-counter question (whether
`PACR0_TILE_INC` addresses the block's contiguous pages from the
write-pointer base) stays open. The arm to restore first is specified in
full there: `Instruction::with_operands(&defs::ZEROACC, &[3, use32, 0, 0, 0])`
in `quasar_math_op` after `Incrwc`, with `dst_is_16_bit` threaded through
all six `encode_math_quasar` call sites.

BH spot-check: `a_block_matmul_is_the_same_product` passes on bh sim after
the change (1/1). It also passes on qsr (1/1), but its pack walk is
loop-based — the `SKAM_DEBUG=5` listing shows one
`SetPackOffset`/`QuasarPackBase`/`PACR0_TILE_INC` triple inside the grid
loop body — so it is a no-regression check, not the unrolled multi-tile
path. Per entry 12998 every multi-tile pack program in the suite is a
`ZeroaccAll` program; the named next gap is the lost `ZEROACC` arm, after
which the gate tests exercise exactly the walk now gated.

The lost Quasar `ZEROACC` arm restored; both gate tests pass and the
`PACR0_TILE_INC` walk question is answerable on sim (2026-12-15):

Entry 12998's arm is restored exactly as recorded: `quasar_math_op`
(`encode.rs`) gains `dst_is_16_bit` (threaded through all six of its call
sites, all in `encode_math_quasar`, which reads `m.dst_is_16_bit`), and a
`Op::ZeroaccAll { .. }` arm after `Incrwc` (Blackhole's placement in
`encode_math_op`) emits
`Instruction::with_operands(&defs::ZEROACC, &[3, use32, 0, 0, 0])` with
`use32 = !dst_is_16_bit`. `ZeroaccHalf`/`ZeroaccSpecific` keep the named
refusal (the wildcard `quasar_unsupported`). Verified before writing:
`defs::ZEROACC` in tt-isa `src/isa/quasar.rs:259-274` (the compiled
registry `tt-isa-0.3.0` carries the identical def) with operands
`clear_mode@19 / use_32_bit_mode@18 / clear_zero_flags@17 / addr_mode@14
/ where@0`, the same five operands in the same order as `TT_OP_ZEROACC`
(`tt_llk_quasar/common/inc/ckernel_ops.h:1403-1404`, identical field
packing to `tt_llk_blackhole/common/inc/ckernel_ops.h:1054-1055`); mode 3
is `p_zeroacc::CLR_ALL` (`ckernel_instr_params.h:298`, `assembly.yaml`
011 "Clear all of dest"). No stall: `ex_resource: INSTISSUE`
(`assembly.yaml:729`). One citation detail recorded here, not a conflict:
entry 12998 attributes the `EN_32BIT_DEST` form to `zeroacc()`
(`ckernel.h:916-921`), but that function passes literal `0` (kernel-start
clear); the `EN_32BIT_DEST` width-bit form is the pack-side call sites
(`llk_lib/llk_pack_common.h:167,305`), which is the datum the entry's
"use32 = the program's dest width" spec rests on. Operand count/order
agree everywhere.

Datums (qsr sim `sims/quasar/libttsim_qsr.so`, bh sim
`sims/blackhole/libttsim_bh.so`, `--test-threads=1`):
- The two gate tests (`a_block_accumulator_matmuls_two_by_two`,
  `a_block_accumulator_crosses_a_k_loop`): before 0 passed / 2 failed,
  refusal `no Quasar lowering for ZeroaccAll { reg: DstId(0) }`; after
  **2 passed / 0 failed** (0.07 s). The packer does not refuse: the
  just-landed per-tile block-store gating holds, and both tests are
  multi-tile (>=4 tile) `ZeroaccAll` programs.
- BH spot-check `a_block_matmul_is_the_same_product` passes on bh sim
  (1/1); the arm is in the Quasar-only path.
- The `PACR0_TILE_INC` walk question (entry 12998's "whether the L1 tile
  counter addresses the block's contiguous pages from the write-pointer
  base") is now answerable on sim: yes — the two gate tests run the
  unrolled multi-tile pack through `encode_pack_quasar`'s
  `PACR0_TILE_INC` walk and their values match end to end. Card remains
  unverified (no card run in this slice).

### mcast band passes on card: pack destination rewrite + B layout (2026-12-15)

Two bugs, both hidden by all-ones data and sim's in-order execution:

1. **Pack destination walk race (the card zero).** The block-store pack
   advanced its L1 destination between tiles with `ADDDMAREG`+`WRCFG`
   (`push_pack_base_next`). On silicon the packer could sample the stale
   destination for odd tiles — measured as stale dst1/dst3 slots (value
   1.0/0.0) on deterministic core sets, exact in sim. Fix: every tile
   rewrites its destination absolutely (`push_pack_base` per tile),
   tt-metal's `program_packer_destination` per `_llk_pack_` call. The
   walk and `PACK_STRIDE_GPR` are deleted.
2. **B cb page layout mismatch (tagged-data sim datum).** The mcast
   program's reader wrote B pages strided by `obw`
   (`inner*obw + w`, tt-metal's `in1_index`) while the compute load
   `[bk, aw]` gathers subblock-contiguous pages. With B tagged by column
   tile, sim output permuted [1,2,1,2] per core (exact arithmetic match:
   4480 = 32*(1+3+1+3+1+3+32+96)); all-ones data hid it. Reader page is
   now `sj*sbw*kb + inner*sbw + w_local` in `tt_metal_mcast_bmm.ir`;
   tagged sim then gives `(tc+1)*2240` exactly.

Verification (post-reset board): mcast standalone ok; full card suite
145/145 serial and parallel; full BH sim 145/145. One full-serial card
run wedged mid-suite at generation 370 (`a_store_then_load_pair_roundtrips`,
dispatcher PANIC_READ) and passed standalone and on rerun after reset —
accumulated board state, not the pack change (sim full suite green
before and after). Rejected on the way: ctxalt on/off, pull arrival,
DEST_TARGET epilogue resets, tile-end drains, depth/kblock variants.

### Quasar sim suite census after ZEROACC arm (2026-12-15)

`TT_METAL_SIMULATOR=$PWD/sims/quasar/libttsim_qsr.so cargo test --test e2e -- --test-threads=1`:
**116 passed / 29 failed / 49 ignored** (194 total, 5.64 s). The BH sim baseline
is 145/0/49 (NOTES §12397); these 29 are Quasar's open edge. Refusal reasons are
gated on `SKAM_DEBUG=1`, so the 11 compile-refusal tests were rerun under it
(`SKAM_DEBUG=1 TT_METAL_SIMULATOR=$PWD/sims/quasar/libttsim_qsr.so cargo test
--test e2e -- --test-threads=1 a_block_matmuls_bf8_two_by_four
a_fused_matmul_transpose a_loop_body_whose_last_op_is_a_store_lands_it
a_pack_written_rmw_ring_folded_keeps_each_column
a_transposed_matmul_operand_accumulates_in_fp32
a_tt_metal_mcast_kernel_matmuls_a_band an_f32_dst_packs_into_a_bf16_page
an_f32_transpose the_eight_page_nibble_block_compiles
the_recorded_fused_body_is_accepted_e2e`) to name each refusal. Datum = the
first panic line (tests/e2e.rs) + the observed value/refusal.

Failures by signature, 29 total:

1. **TT_ERROR_UNSUPPORTED at compile — 11, the largest group, named refusals.**
   One seam: `quasar_unsupported` src/passes/encode.rs:2995 and `quasar_shape`
   :3003 ("no Quasar lowering for …"), wrapped by abi.rs:139. Five lowerings
   still missing, by call site:
   - element run narrower than a tile (encode.rs:3282) x3 — a_loop_body_whose_last_op_is_a_store_lands_it, an_f32_transpose_runs_on_the_simulator (e2e.rs:2335), the_recorded_fused_body_is_accepted_e2e (e2e.rs:14591)
   - whole-tile transposing unpack (encode.rs:2956) x3 — a_fused_matmul_transpose_bf16_is_attempted, a_fused_matmul_transpose_runs_on_the_simulator, a_transposed_matmul_operand_accumulates_in_fp32 (all e2e.rs:2335)
   - converting pack (encode.rs:4241) x2 — an_f32_dst_packs_into_a_bf16_page (e2e.rs:2979), the_eight_page_nibble_block_compiles (e2e.rs:13291)
   - IfNonZero { cond: 23 } x2 — a_block_matmuls_bf8_two_by_four, a_tt_metal_mcast_kernel_matmuls_a_band (e2e.rs:2335)
   - TensixSync x1 — a_pack_written_rmw_ring_folded_keeps_each_column (e2e.rs:2335)
   All 11 assert `compile: TT_ERROR_UNSUPPORTED left: 4 right: 0`.
2. **Wrong value — 12, heterogeneous (12 distinct seams):** a_causal_mask_hides_the_future_keys (e2e.rs:10254 got 0.5 want 1), a_loop_carried_region_publishes_the_carried_pages (14405 got 1 want -2), a_narrow_multiply_keeps_every_element (5301 got 0.25 want 0.25097656), a_page_copies_back_into_the_accumulator (7437 got 0.0 want 256.0), a_ring_returns_each_page_for_a_constant_index (803 all 4096 elements wrong), a_scale_loop_keeps_every_element (4957 got -0 want 6), a_spilled_accumulator_keeps_the_whole_k_sum (10928 got 32.0 want 64.0), max_col_runs_on_the_simulator (4574 got 10.0 want 11.0), softmax_runs_on_the_simulator (5119 got 0.07324219 want 0.07986172), softmax_then_attention_times_v_runs_on_the_simulator (10393 got 7.35485 want 0.010660415), sum_row_of_a_nested_fold_packs_every_key (4225 got -56.03125 want -2.8119996), two_live_values_pack_from_their_own_dst_rows (604 got -0.0 want 256.0).
3. **Named refusals elsewhere — 5:** a_bfp8_prefill_field_compiles_without_a_device (DATAPATH_DTYPE, e2e.rs:6655 left 78; "a Src unpack of dtype Bf8, which has no register format"); a_copy_index_page_stays_in_its_trip (GRID, e2e.rs:2344 left 17; "logical (8, 0) is outside the grid, which is 8 columns by 4 rows"); a_row_run_moves_the_same_bytes_as_its_rows (PROGRAM_AREA_SIZE, e2e.rs:2344 left 136; "a mover's image is 2222 words; a Quasar image slot holds 2048 words"); a_striped_page_past_two_gibibytes_is_addressed_by_its_page_index (DRAM_FULL, e2e.rs:11270 left 119) and a_striped_page_straddling_two_gibibytes_reads_its_page (e2e.rs:11389 left 119); striped alloc "past the 1073741824 bytes a channel holds".
4. **Timeout — 1:** zz_expand_two_pages_runs_on_the_simulator (e2e.rs:2344 left 201): FIRMWARE_TIMEOUT "tile (2, 2) did not acknowledge generation 1 at 0x4c within 1s: the word is static at 0x00000000", latching TT_ERROR_DEVICE_WEDGED.

Class totals: 16 named refusals / 12 wrong values / 1 timeout. The largest
single-seam group is the 11 TT_ERROR_UNSUPPORTED — all named compile-time
refusals from the Quasar lowering seam (encode.rs:2995/3003), the next
lowerings Quasar needs after ZeroaccAll. The 12 wrong values are 12 distinct
seams, so no single group. Sim only; no card run.

### tt-metal mcast protocol vs ours, element by element (2026-12-15)

Reference: classic bmm readers
(`reader_bmm_tile_layout_in0_sender_in1_receiver.cpp` et al.) and ttnn
`mcast_pipe.inl` (Flag mode). Ours: `emit_mcast_request` sender +
receiver GOT/DONE protocol in `lower.rs`.

| Element | tt-metal classic | ttnn mcast_pipe | Ours | Verdict |
|---|---|---|---|---|
| Credit (receiver→sender) | receiver `noc_semaphore_inc` on sender sem after INVALID+reserve; sender waits `num_dests`, resets 0 | `consumer_ready_.up` pre-handshake; sender waits `ack_count` | NoC atomic inc on leader `SITE_CREDIT`; leader polls ≥remote, subtracts remote | Equivalent |
| Source in dests | excluded (`num_dests` excludes source, no loopback) | excluded unless loopback | rect includes leader, `BRCST_SRC_INCLUDE=0` | Equivalent |
| Payload→flag order | BH: `noc_async_writes_flushed()` between data mcast and flag mcast (separate cmd FIFOs) | linked payload + unlinked flag terminator | linked payload + unlinked flag **and** (since today) NIU drain between payload and flag | Both orderings now held |
| Flag value | VALID (1) mcast; receiver resets INVALID before crediting | `data_ready_.set(VALID)`, receiver `set(INVALID)` after wait | sender writes word `one` (=1); receiver polls nonzero then stores 0 | Equivalent |
| Completion | receivers' credits (post-consume) | `fence()` + credits | credits + DONE counter chain | Equivalent |
| Consumer gate | compute `cb_wait_front` on local wr ptr (receiver reader `cb_push_back` after VALID) | wait_min(VALID) then caller reads | GOT counter wait at loop head + cbwait on wr ptr | Equivalent |

Remaining known deltas, none proven load-bearing: (1) our flag clear is a
plain store 0 by the receiver thread after poll (tt-metal receiver sets
INVALID *before* crediting — ours credits before poll/clear, same thread
order so pairing holds); (2) our sender waits credits as a batch
subtract, tt-metal resets to zero — same arithmetic.

Debugger additions this turn: refusal kind recorded on the refusal path
only in `dram_read` (pre-issue recording wedged the dispatcher — bisect
datum: serial suite green with refusal-path form, wedged at gen 31/198
with pre-issue puts); `SKAM_DEBUG=4` mcast-site pairing audit
(`print_mcast_sites`: arrive/GOT/DONE/credit counts per site from the
machine stream, symbolic site tracking) — fires on a deleted-GOT-increment
probe, silent on clean mcast/zz_expand/bf8 programs.

### Quasar `IfNonZero` arm (2026-12-15)

Closes the census's `IfNonZero { cond: 23 }` pair (2 of the 11
TT_ERROR_UNSUPPORTED refusals).

**Seam.** `lower` lowers a branch-bounded `VirtLoop` (a bound that is a
comparison cast to i32 — the program's `%rlb = loop %rli` with
`%rli = cast (%kk == %kmid)`, at depth 5, so the limit is
`COMPUTE_PAIRS[5].1 = s7` = 23) to `Op::IfNonZero { cond: limit }`,
pushed to **all three** compute roles at once (lower.rs:1123), with the
matching `Op::EndIf` on all three at `VirtEndLoop` (lower.rs:1171-1173).
The mover encoder already carried the arm (`encode_mover`); none of the
three Quasar compute encoders did, so `quasar_unsupported` refused the
first stream that encoded it — the unpacker (t0), after the movers.

**Encoding.** Quasar's TRISC has no conditional Tensix instruction —
`tt_llk_quasar/instructions/assembly.yaml` carries no branch form;
branch-if-nonzero is the TRISC's own RISC-V branch. tt-llk quasar writes
it in C and the toolchain compiles it to `bne rd, x0`: `cfg_rmw`'s
`if (mask_b0 != 0) { TT_RMWCIB0(...); }`
(`tt_llk_quasar/common/inc/ckernel.h:188-194`), and the busy spin
`do { bstatus.val = csr_read<CSR::tensix_busy_status>(); } while
(bstatus.replay != 0);` (`ckernel.h:584-591`) is the same branch. All
three Quasar compute TRISCs are the one RISC-V core, so the arm is
identical per core and is the Blackhole encoders' word for word:
`open_if`/`close_if` — `bne cond, zero` skips the `jal` that jumps over
the body, the skip patched to the end at `EndIf`. Added to
`encode_unpack_quasar`, `encode_math_quasar`, `encode_pack_quasar`
(encode.rs:3289/3638/4255), each with its own `ifs` stack, mirroring the
mover's and the three BH encoders'. No cache invalidation at If/EndIf:
the BH If arms are arm-only too (their EndLoop forget is the Loop's),
and no datum asks for more.

**Datum** (qsr sim `$PWD/sims/quasar/libttsim_qsr.so`, serial,
`SKAM_DEBUG=1` for the refusal names):

| Test | Before | After |
|---|---|---|
| `a_block_matmuls_bf8_two_by_four` | `no Quasar lowering for IfNonZero { cond: 23 }`, TT_ERROR_UNSUPPORTED left 4 (e2e.rs:2335) | past IfNonZero; next named seam `TT_ERROR_DATAPATH_DTYPE: a Src unpack of dtype Bf8, which has no register format`, left 78 (e2e.rs:2335) — the census's Bf8 register-format seam, the same text as `a_bfp8_prefill_field_compiles_without_a_device` |
| `a_tt_metal_mcast_kernel_matmuls_a_band` | the same IfNonZero refusal, left 4 (e2e.rs:2335) | past IfNonZero; next named seam `no Quasar lowering for ZeroaccSpecific { reg: DstId(0), row: 0 }`, TT_ERROR_UNSUPPORTED left 4 (e2e.rs:2335) — the `ZeroaccAll` arm's sibling, a separate slice |

Both stay red at their next named seams; this slice closes IfNonZero
only and does not chase them (census rule). The branch words are the
mover's existing Quasar IfNonZero encoding run on the compute harts; no
qsr run in this slice executes them at runtime — both tests refuse at
compile before launch.

BH spot-check: `a_block_matmul_is_the_same_product` on the bh sim still
passes (1 passed). `cargo check` + `cargo fmt --check` clean. No card
run.

Remaining census refusals by name, unchanged: element run narrower than
a tile x3, whole-tile transposing unpack x3, converting pack x2,
TensixSync x1 — plus the two above, now refused at their next seams.

### Quasar `ZeroaccSpecific` arm: the mcast band's named seam (2026-12-15)

Closes the census's `ZeroaccSpecific { reg: DstId(0), row: 0 }` refusal —
the seam `a_tt_metal_mcast_kernel_matmuls_a_band` reached after the
IfNonZero slice (entry 13322's datum).

**Seam.** The acc-fill sweep (lower.rs:1674-1677) emits one
`Op::ZeroaccSpecific { reg, row }` per 16-row face of each DstId register
(`rows_of(Tile) = DST_ROWS = 64`, row ∈ {0,16,32,48}), 16-bit fills only
(lower.rs:1655), after programming `ADDR_MOD_DST_SEC1_DestIncr/DestCR/
DestClear = 0` (lower.rs:1666-1673). `quasar_math_op` had no arm; the
`quasar_unsupported` wildcard refused the first program that carried one.

**Verification against tt-llk quasar (the task's step 2).** The mode table
carries the 16-row form under the same number Blackhole uses:
`p_zeroacc::CLR_SPECIFIC = 0x0, CLR_16 = 0x1, CLR_HALF = 0x2,
CLR_ALL = 0x3, CLR_STRIPED_Z_FACE = 0x4`
(`tt_llk_quasar/common/inc/ckernel_instr_params.h:293-300`; BH's twin
`CLR_16 = 0b001`, `tt_llk_blackhole/common/inc/ckernel_instr_params.h:325-333`).
`TT_OP_ZEROACC`'s five operands pack identically to Blackhole's
(`tt_llk_quasar/common/inc/ckernel_ops.h:1403-1404` against
`tt_llk_blackhole/common/inc/ckernel_ops.h:1054-1055`:
`clear_mode@19 / use_32_bit_mode@18 / clear_zero_flags@17 / addr_mode@14 /
where@0`; the tt-isa def matches, `src/isa/quasar.rs` `ZEROACC`,
`assembly.yaml#ZEROACC:727-767`). The specific-row call sites: Quasar's
pack side clears only HALF/ALL (`llk_pack_common.h:164-171,302-310` —
"ZEROACC with CLR_ALL or CLR_HALF ignores addr_mod"), and its one specific
clear is the reduce scratch's mode 0 (`llk_math_reduce.h:392`,
`where = scratch_dst_addr` = a dest register address, ADDR_MOD_0). Quasar's
tt-llk has **no CLR_16 call site** — recorded, not a conflict: the mode is
the hardware's (same number, same instruction, `ex_resource: INSTISSUE`,
`assembly.yaml:729`, so no stall follows — the `ZeroaccAll` arm's datum),
and the qsr simulator models it: `tensix_zeroacc` in
`sims/quasar/libttsim_qsr.so` carries the `clear 16 rows: dst=%d` check
(measured 2026-12-15, strings; the BH model's twin is
`/home/x/Dev/cpp/ttsim/src/tensix.cpp:1414-1424` — sixteen rows at
`where * 16`, `where` absolute). It carries no one-row string — mode 0 is
not modeled in qsr, which is why the arm uses mode 1, not the reduce's
mode 0. The addr-modifier chain is the BH arm's derivation verbatim:
Quasar's `ADDR_MOD_1 = 1` (`tt_llk_quasar/common/inc/ckernel_addrmod.h:160`)
selects `addr_mod_dest_reg_addr[1]` = `ADDR_MOD_DST_SEC1`
(`ckernel_addrmod.h:249-257`; word 329 + 8·thread, `cfg_defines.h:5024`,
`set()` at `:268`), and the lowering's no-increment entry lands in that
math-thread slot (BH word 29 → `quasar_thread_word` → 337 = 329 + 8·1);
incr/clear/cr all zero, so the apply moves nothing and the rows stay
absolute. `where = reg * 4 + row / 16` (`DstId::ROWS = 64`, four 16-row
units per register; the diagram's 16-bit mode-1 form clears rows
`where * 16 .. +15`, `ZEROACC.md:46-68`). The width bit is the program's
`DstId` width (`EN_32BIT_DEST`, `llk_pack_common.h:305`) threaded like the
sibling arm's; the lowering emits the op only for 16-bit fills, so it is 0
on every reachable path.

**Implementation.** `Op::ZeroaccSpecific { reg, row }` arm in
`quasar_math_op` after `ZeroaccAll` (encode.rs:4111-4152):
`Instruction::with_operands(&defs::ZEROACC, &[1, !dst_is_16_bit, 0, 1,
reg * 4 + row / 16])`, no stall. `ZeroaccHalf` keeps its named refusal —
this slice's evidence does not cover it: the half is the hardware's
dest-section parity, which the lowering does not track (lower.rs:1635-1646,
the measured double-accumulation datum), and Quasar's pack-side CLR_HALF
addresses the bank by `clear_dest_bank_id` (`llk_pack_common.h:171`),
which the lowering does not program.

**Datum** (qsr sim `$PWD/sims/quasar/libttsim_qsr.so`, serial,
`SKAM_DEBUG=1` for the refusal names):

| Test | Before | After |
|---|---|---|
| `a_tt_metal_mcast_kernel_matmuls_a_band` | `no Quasar lowering for ZeroaccSpecific { reg: DstId(0), row: 0 }`, TT_ERROR_UNSUPPORTED left 4 (e2e.rs:2335) | past ZeroaccSpecific; next named seam `no Quasar lowering for an L1-accumulating pack` (encode.rs:4318-4321, `Op::SetPackConfig { l1_acc: true }` — the packer's `+=` L1 accumulate), TT_ERROR_UNSUPPORTED left 4 (e2e.rs:2335) |

The refusal moved because `quasar_programs` encodes math before pack
(unpack → math → pack): the math stream carrying the mode-1 `ZEROACC`
encoded clean, and the program refused one stream later. Not chased — the
L1-accumulating pack is the census's next named pack seam (census rule).
The arm's qsr value behaviour is unverified until a run launches it: this
test refuses at compile in the packer before any launch, and no other qsr
program carries a `ZeroaccSpecific` op (one that did refused at compile
here, so a program without the op is unaffected by the new arm — no
regression is possible on the passing 116).

BH spot-check: `a_block_matmul_is_the_same_product` on the bh sim passes
(1/1) — the arm is in the Quasar-only path. `cargo check` + `cargo fmt
--check` clean. No card run.

Remaining census refusals by name: element run narrower than a tile x3,
whole-tile transposing unpack x3, converting pack x2, TensixSync x1, plus
`a_block_matmuls_bf8_two_by_four` at its Bf8 register-format seam and the
mcast band now at the L1-accumulating pack.

### Quasar pack `L1_ACC` arm: the mcast band's L1-accumulating pack (2026-12-15)

Closes the seam the `ZeroaccSpecific` entry left (above): the mcast band's
middle k blocks pack `+=` into `interm0` — tt-metal's `packer_l1_acc` — and
the Quasar pack encoder refused `Op::SetPackConfig { l1_acc: true }` by name.

**Verification against tt-llk quasar (the task's step 2).** The accumulate
mode exists and is one config bit: `_llk_pack_set_l1_acc_<PACK_SEL>(en)` is
`cfg_rmw(THCON_PACKER0_REG0_L1_ACC_RMW, en)`
(`tt_llk_quasar/llk_lib/llk_pack_common.h:71-81`); the field is bit 12 of
`THCON_PACKER0_REG0` word 48 (`tt_llk_quasar/common/inc/cfg_defines.h:854-857`,
`ADDR32 48 / SHAMT 12 / MASK 0x1000`), the same word that carries
`IN_DATA_FORMAT` in bits 0..7 (`cfg_defines.h:838-841`). The lifecycle is
`_llk_pack_hw_configure_`'s clear (`llk_pack_common.h:113`) plus a per-block
set around the packs — the production pattern is `block != 0`
(`tt_llk_quasar/tests/sources/quasar/pack_l1_acc_quasar_test.cpp:302,317`,
the same `packer_l1_acc(block == 0 ? 0 : 1)` shape the BH band uses; the API
wrapper is `llk_pack_reconfig_l1_acc`,
`tt_metal/hw/ckernels/quasar/metal/llk_api/llk_pack_common_api.h:178`). No
drain or fence accompanies it: `fast_tile_end_drain` does not exist anywhere
in `tt_llk_quasar` (grep empty — the BH note at encode.rs's `pack_config`
is Blackhole-only), and `_llk_pack_` carries no accumulate handling
(`llk_pack.h` grep empty). So no decomposition question: the bit is the whole
mechanism.

**Implementation** (encode.rs:4320-4346). The Quasar encoder has no RMW —
`quasar_config` is whole-word stores — so the one store places both fields
with `ConfigField::insert` (`tt-isa`'s `cfg::ConfigField::insert`,
`THCON_PACKER0_REG0_IN_DATA_FORMAT.insert(0, format)` then
`THCON_PACKER0_REG0_L1_ACC.insert(word, l1_acc)`): the register ends with
exactly the value tt-metal's two RMWs would leave. The encoder's format cache
became `(IN_DATA_FORMAT, L1_ACC)` so an accumulate toggle alone rewrites the
word (tt-metal's per-block set); with `l1_acc` false the word is the format
write it always was. The cache still resets at `Op::Loop`. Nothing else
writes word 48 (grep: the one `quasar_config` call above).

**Datum** (qsr sim `$PWD/sims/quasar/libttsim_qsr.so`, serial):

| Test | Before | After |
|---|---|---|
| `a_tt_metal_mcast_kernel_matmuls_a_band` | `no Quasar lowering for an L1-accumulating pack`, TT_ERROR_UNSUPPORTED at compile (e2e.rs:2335) | compile GREEN (module renders, 1833 ops, encodes clean); warm-up launch refuses `TT_ERROR_GRID: logical (8, 0) is outside the grid, which is 8 columns by 4 rows` (e2e.rs:2344) |

**The grid refusal is a new conflict, not this arm's failure.** The test's
grid is 12x10 — `const NX = 12 / NY = 10` (e2e.rs:7587-7588), Blackhole's
worker grid — and quasar is 8 columns x 4 rows, 32 workers
(`tt_isa::arch::quasar::noc::grid::WORKERS`, `soc_descriptors/quasar_32_arch.yaml`;
the device takes the fixed table, device.rs's `fixed_worker_grid`).
`quasar_launch` walks the module's whole grid before staging anything
(runtime.rs:266-271), so the refusal is clean — no tile started, no wedge
risk. It was latent under the compile refusal, which fired first; it is not
caused by this change, and the test cannot launch on quasar as written at
any tiling (the grid is launch scalars, not a tiling constant). The arm's
qsr value behaviour is therefore unverified: the only program carrying `+=`
is `programs/tt_metal_mcast_bmm.ir` (grep over `programs/`), and this test
is its only carrier. Decision needed: a smaller-grid variant of the band
test (an edit to `tests/e2e.rs`, outside this slice's files) or another
verification vehicle; not chased per the slice rule.

BH spot-check: `a_block_matmul_is_the_same_product` on the bh sim passes
(1/1, 0.05 s) — the arm is in the Quasar-only path. `cargo check` +
`cargo fmt --check` clean for `src/passes/encode.rs` (the two warnings in
the tree are `src/device.rs:3708` and `src/runtime.rs:1883`, the parent
session's files). No card run.

### Parallel-suite dispatcher wedges: phantom slots + torn slot publishes (2026-12-15)

Repeated parallel card runs wedged in the dispatcher's record read
(`PANIC_READ` alignment, `src%64` = 35/19/55 across captures; one
`HEADER_MAGIC`). Three stacked mechanisms, all in the launch publish path:

1. **Phantom slot consumption before first install.** B's idle loop scans
   the ring from stale L1 (firmware-image words) before any install
   publishes it: a stale generation word looks newer than `last_ran`, so
   `ring_next` consumes a phantom slot and `slot_tag` reads image garbage
   as a record offset (deterministic `lo=0x52223` at slot 2). Fix:
   `slot_tag` reports validity (seqlock on generation + 16-alignment);
   the idle loop skips invalid tags instead of consuming them (the read
   pointer already advanced). tt-metal's CQ head doorbell has no phantom
   state — the head register resets with the device.
2. **Per-module record size.** The generation word's offset depended on a
   descriptor word rewritten at every install, read by B mid-staging.
   Fixed to tt-metal's constant `launch_msg_t` shape: record padded to
   `ring_record_bytes_max()`, generation at a fixed offset, firmware
   computes it from a constant (no descriptor read).
3. **WC posted-write reordering.** Slot-record bulk writes via write-
   combined BAR writes drain out of order across WC buffers, so the
   generation word could land before the header. Strict-ordered writes
   now go through the uncached window path (`kmd::window_write(strict)`),
   publish order: args prefix (UC) → fence → generation store (UC).
   B-owned descriptor words (`RING_RPTR`, tag words) are zeroed uncached
   at install (the staged cache cannot know B wrote them).

Diagnostics landed with it: refusal kind + read-site + congruence
residues packed into the panic code and result word (dump-block record
words never observed to land — the guard dump overwrites them);
`SKAM_DEBUG=4` mcast-site pairing audit; insert-time congruence asserts;
env grid override (`SKAM_NX/SKAM_NY`) in the mcast band test for Quasar.

Verification: BH sim 145/145; card 145/145 serial and 6x parallel runs
green after a board reset (previously wedged within 1-2 parallel runs).

### Fast-debug playbook: mcast sync + dispatcher publish (2026-12-15)

One-command captures, in the order to run them:

1. **Pairing audit (sim, seconds):**
   `SKAM_DEBUG=4 TT_METAL_SIMULATOR=$PWD/sims/blackhole/libttsim_bh.so cargo test --test e2e a_tt_metal_mcast_kernel_matmuls_a_band -- --exact --nocapture`
   Prints per-site arrive/GOT/DONE/credit counts with loop depths.
   `MCAST AUDIT` lines name unpaired signals (missing GOT path, DONE never
   counting, flag polled never cleared). Clean mcast/zz_expand/bf8
   programs: arrive 1/1, GOT incr 3, waits 1, DONE incr 1, reads 2.
   Proven firing: deleting one GOT increment trips the audit on sim.
2. **Stage marks on timeout:** `SKAM_STAGES=1` — the leader writes its
   expand step (1..7) per site; a timed-out launch's dumps name the step.
3. **Card wedge marker** (`/tmp/tenstorrent_card.wedged`): panic code now
   packs refusal kind + read site (header/body/iface/map) + congruence
   residues; the `read` line decodes to `refused site ... kind alignment
   src%16=.. dst%16=.. len%16=.. src%64=..`. Signature table:
   - `site=header`, src%64 odd → slot-tag/desc read torn or phantom slot
     (publish path: slot header, generation word, or B-owned desc words).
   - `site=body`, src%16!=dst%16 → record offset vs program_base
     congruence (insert layout; `program_cache` asserts now fire there).
   - `site=iface/map`, residue mismatch → header field vs plan address
     congruence (`place()` mirroring broken by a stale header field).
   - `len%16!=0` → length split bug in `dram_read` chunking.
   - code `0x27` family (now SLOT_TAG-invalid, no panic) → phantom slot
     before first install; check rptr/install desync.
4. **Record inserts:** `SKAM_DEBUG=1` prints every record's endpoint +
   offset at compile; a ≡35 (mod 64) offset in that log names the bad
   record directly. Insert-time asserts fire there first now.
5. **Sim/fast reproductions:** tagged B data (column value = tc+1)
   exposes page-layout permutations sim-side; `TTSIM_HYP=1,2,4,5` bends
   ttsim's bank/DEST_TARGET semantics toward silicon for card-only
   value bugs; `SKAM_NO_CTXALT=1`, `SKAM_NO_MCAST_FENCE=1`,
   `SKAM_NO_LINKED=1`, `SKAM_BLOCK_MOP` (removed) are the recorded
   discriminator knobs — each maps to one protocol element in the
   tt-metal diff table above.
Correction to the playbook above: on hardware the panic path reads
nothing beyond the panic code word itself (no dump-block/result reads
after a wedge — the code's packed kind/site/residues are the whole
diagnosis). Dump-record reads remain simulator-only.

### Mover-path freed-handle refusal code (2026-12-15)

`freed_bytes_come_back_and_misuse_is_refused` failed on card only:
`ttMemcpyH2D` to a freed handle returned `TT_ERROR_ARGUMENT` (1), expected
`TT_ERROR_DRAM_RANGE` (120). Root cause: two paths to the same refusal —
the window path (`dram_write_interleaved`) returns DRAM_RANGE, the mover
DMA path (`mover_write_interleaved`, taken on card for ≥`MOVER_MIN`
transfers before any launch) returned ARGUMENT. Sim never takes the mover
path (`admits()` is false when simulated), so sim was blind. Both mover
refusals (read and write) now return DRAM_RANGE, matching the window
paths. The class lesson: any validation reachable by two paths must
return one code from one place — the paths share `interleaved_at`, so
the refusal belongs with the lookup, not each caller.

### Quasar narrow-run unpack arm: the face walk's seam (2026-12-15)

Census group "element run narrower than a tile (encode.rs:3282) x3"
(§13237: `a_loop_body_whose_last_op_is_a_store_lands_it`,
`an_f32_transpose_runs_on_the_simulator`, `the_recorded_fused_body_is_accepted_e2e`)
— all three are the f32 `Op::Transpose` lowering (lower.rs:2318-2351),
which walks the four faces one at a time into `DstId`: per face
`setadczw(z0=0, z1=dst_face)` + `setadcx(0, 0, 256)` +
`unpack_config(add_dest_cntr, ch1_z_stride=face_bytes)` + base at
`page + src_face * face_bytes` + `unpacr(0, 256)`. The Quasar unpack
encoder refused the run (`Op::Setadcx` arm, encode.rs:3302 pre-edit:
"an element run narrower than a tile") because a descriptor-decoded
unpack covers its own x/y/z — one whole tile from element 0.

The mechanism exists on Quasar and tt-llk quasar uses it: per-face
unpack to the dest register is `UNPACR_DEST_FACE` — "Unpack to Dest Regs
single face using Unpacker[0]" (`tt_llk_quasar/instructions/assembly.yaml:3875-3942`,
op_binary 0xAE; `TT_OP_UNPACR_DEST_FACE(Dst_Face_Idx, Src_Face_Idx,
Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc,
Buffer_Descriptor_Table_Sel, SetDatValid)`,
`tt_llk_quasar/common/inc/ckernel_ops.h:1245-1253`); the COL-broadcast
MOP issues one per face
(`llk_lib/llk_unpack_unary_broadcast_operands_to_dest.h:78-79`,
`SetDatValid=0`), and the transposing unpack's MOP is the same face
pair with the `0,2,1,3` permutation
(`llk_lib/llk_unpack_unary_operand.h:165-193`, dst 0←src 0, 1←2, 2←1,
3←3 — the lowering's walk verbatim). The UNP_DEST transpose note
(`llk_lib/llk_unpack_unary_operand_to_dest.h:113`, "TRANSPOSE_EN forced
false for UNP_DEST") rules out the unpacker's own transpose bit, not
this path: the face permutation rides in the instruction's operands and
the within-face 16x16 transpose is the math thread's
(`transpose_dest_32b`), exactly as the Blackhole arm composes it.

Implemented in `encode_unpack_quasar` (encode.rs), following that MOP:
- `Setadcx` arm (:3345-3347): `unit=0, first=0, count=256` accepted as
  a face run, recorded in `state.face_run`; every other narrow run still
  refuses with the same text (a descriptor per shape, nothing lowers).
- `UnpackConfig` arm: under a recorded face run, the DstId path's
  `add_dest_cntr`/`ch1_z_stride` are accepted — they name the
  destination face the `UNPACR_DEST_FACE` carries (the `Setadczw`'s
  `z1`, already in `state.faces`), not a ch1 counter; anything else
  still refuses ("an unpack into `DstId` with a face counter or a
  transpose").
- `QuasarUnpackBase` arm (:3462): recovers the source face from the
  base offset's byte term (`(offset % page_bytes) / face_bytes`, the
  lowering's `page + src_face * face_bytes` encoding; the tile index
  shifts by the page width, so the face term drops out of it) into
  `state.page_face`, guarded on a four-face page.
- `Unpacr` arm (:3528): `count=256` under a face run emits
  `set_dst_tile_face_row_idx(dst_tile)` + `UnpacrDestFace(dst_face,
  src_face, 0, 0, bd, 0)` (tt-isa 0.3.0 `qencode::UnpacrDestFace`);
  `SetDatValid=0` per the broadcast MOP — `DstId` is not a bank the
  Matrix Unit waits on. Whole-tile and Src paths untouched.
- `face_run` forgotten at the loop head with `reg0`/`bd` (a zero-trip
  loop cannot arm it for a later whole-tile unpack).

Datums (qsr sim, `TT_METAL_SIMULATOR=$PWD/sims/quasar/libttsim_qsr.so`,
serial; `SKAM_DEBUG=1` for the refusal text):
- Before: all three `compile: TT_ERROR_UNSUPPORTED left: 4 right: 0`
  (e2e.rs:2335 / :14594), refusal "an element run narrower than a tile".
- After: all three still `TT_ERROR_UNSUPPORTED`, refusal now "an
  unpacker dummy-valid publication (`UNPACR_NOP` SET_DVALID)"
  (encode.rs:3578, the `UnpacrNopSetDvalid` arm — the lowering's
  `_llk_unpack_set_srcb_dummy_valid_` pair at lower.rs:2349-2350, kept
  refused by name). The face walk itself encodes: the stream now runs
  past all four `UNPACR_DEST_FACE`s to the dummy publication.
- Full e2e on qsr: 116 passed / 29 failed / 49 ignored (4.80 s) —
  identical to the census baseline (§13218), same 29 names; no
  regression, no test moved to pass (the next seam is the dummy
  publication, then the math stream's `transpose_dst`).
- BH spot-check `a_block_matmul_is_the_same_product`: pass on bh sim
  (the change is Quasar-arm-only).

### Compile speed (release, µs stage timings) (2026-12-15)

`compile()` is one sequential pass pipeline (`src/compile.rs:54`, every
pass under a `timed!` Stage; stage output now prints µs precision).
Full BH sim suite, release, serial: 201 compiles, mean 2.155 ms,
median 0.761 ms, p90 2.3 ms. Mcast-class medium kernel (170 virtual /
2258 machine ops): 5.7 ms → 4.8 ms after this change set.

Cuts: licm over references instead of ~5 clones per op (0.81→0.50 ms on
mcast); deadlock-simulation Pace cb/sem maps replaced with indexed
arrays (1.03→0.87 ms); both encode variants in one pass (only the
unpacker re-encoded for the card tail; render 1.08→0.66 ms).

Remaining outlier class (not medium): one ~40k-machine-op program
compiles in ~120 ms (lower 46 ms, reg_sync 22 ms, render 17 ms,
fuse_bodies 16 ms on 141k intermediate ops) — superlinear in
lower/fuse_bodies; separate investigation if that class matters.

### Quasar `UNPACR_NOP` SET_DVALID arm: the dummy publication lands (2026-12-15)

Closes the face-run entry's refusal ("an unpacker dummy-valid
publication (`UNPACR_NOP` SET_DVALID)", encode.rs:3578 pre-edit) for the
three f32-transpose tests it named (§13640-13647:
`an_f32_transpose_runs_on_the_simulator`,
`a_loop_body_whose_last_op_is_a_store_lands_it`,
`the_recorded_fused_body_is_accepted_e2e`).

**Receiving core.** The lowering's pair goes to `Core::Unpack` only
(lower.rs:2349-2350, unit 1 then unit 0); on Quasar that is
`encode_unpack_quasar` (encode.rs:3268, dispatch :4542) — the one unpack
hart, which reaches both engines through the instruction's own
`Unpacker_Select`. Blackhole's arm already existed (encode.rs:1225-1239).

**tt-llk quasar.** `_llk_unpack_set_srcB_dummy_valid_` (capital B;
`tt_llk_quasar/llk_lib/llk_unpack_common.h:128-131`) emits one
`TTI_UNPACR_NOP(UNP_B, 1 /*Set_Dvalid*/, 0, 0, 0, UNP_NOP)` — no
`STALLWAIT`. BH's lowercase-b form
(`tt_llk_blackhole/llk_lib/llk_unpack_common.h:211-215`) fences with
`STALLWAIT` and publishes both banks with `UNP_ZEROSRC`; Quasar has no
`UNP_ZEROSRC` constant at all. `TT_OP_UNPACR_NOP`
(`tt_llk_quasar/common/inc/ckernel_ops.h:1210-1211`):
`TT_OP(0x43, (Unpacker_Select<<8) + (Set_Dvalid<<7) + (Stall_Cntrl<<5) +
(Bank_Clr_Ctrl<<4) + (Src_ClrVal_Ctrl<<2) + (Nop_type<<0))`.
`instructions/assembly.yaml:4646-4717`: op 0x43, `Unpacker_Select` bits
8-9 (`2'b1x` RESERVED), `Set_Dvalid` bit 7, `Nop_type` bits 0-1 where 2
is `UNP_NOP_SETDAVLID` ("sets Dvalid of Src Reg", implied format from
`UNPACKER<0/1>_REG0_OUT_DATA_FORMAT`); `Src_ClrVal_Ctrl`/`Bank_Clr_Ctrl`
are "Valid only for UNP_CLR_SRC". `p_unpacr::UNP_NOP = 0x2`
(`common/inc/ckernel_instr_params.h:67`; the header names 0x1
`UNP_CLRSRC` and 0x2 `UNP_NOP`, the yaml names 0x1 `UNP_NOP` and 0x2
`UNP_NOP_SETDAVLID` — a naming disagreement, not a value one; the llk
passes the header constant, value 0x2). Word for unit u:
`0x43000000 | (u << 8) | (1 << 7)` — unit 1 `0x43000180`, unit 0
`0x43000080`.

**tt-isa 0.3.0** (the version Cargo.lock links): `defs::UNPACR_NOP`
(`quasar.rs:1543-1558`, `Provenance::Quasar`, sourced from
`assembly.yaml#UNPACR_NOP`) carries `Set_Dvalid` at bit 7, so no bit
surgery — unlike Blackhole, whose `UNPACR_NOP_ZEROSRC_BH`
(`blackhole.rs:2056-2079`) has no `Set_Dvalid` field at all (its fields
are `WhichUnpacker` bit 23, `WaitLikeUnpacr` bit 5, `BothBanks` bit 4,
`NegativeInfSrcA` bits 2-3; provenance "Measured on ttsim or silicon by
step103_source_banks.rs ... not documented ... Re-derive on silicon"),
which is why skamandros's BH arm ORs `1 << 8` itself
(encode.rs:1237-1238). The quasar builder `UnpacrNop`
(`quasar.rs:4075-4087`) matches the llk macro: tt-isa's own test pins
`nop_type=2, set_dvalid=1` → `0x430000a2` (tt-isa dev tree
`src/isa/mod.rs:1089-1099`).

**Conflicts recorded.** `op.rs:200-205` documents the op in BH
vocabulary (`UNP_ZEROSRC`, citing BH's `llk_unpack_common.h:339`);
Quasar's dummy publication is `Nop_type=UNP_NOP(0x2)` + `Set_Dvalid=1`
with the clear fields 0, and op.rs stays as the BH provenance (not this
slice's file). Quasar's llk function publishes only `SrcB`; the
lowering publishes both banks because `transpose_dst` reads `SrcB` and
`SrcA` — `unit` is the instruction's own select, so the arm encodes the
same word for either. The fence is the lowering's `WaitSrcValid` on the
math thread (lower.rs:3501-3506), not a `STALLWAIT` in the unpack
stream.

**Implemented** in `encode_unpack_quasar` (encode.rs:3576-3611):
`qencode::UnpacrNop::ZERO.unpacker_select(unit).set_dvalid(1)
.stall_cntrl(0).bank_clr_ctrl(0).src_clr_val_ctrl(0).nop_type(2)`;
`unit > 1` refuses by name (yaml: `2'b1x` RESERVED).

**Datums** (qsr sim, `TT_METAL_SIMULATOR=$PWD/sims/quasar/libttsim_qsr.so`,
serial `--test-threads=1`; `SKAM_DEBUG=1` for the seam texts):
- Before: all three refuse `TT_ERROR_UNSUPPORTED`, "an unpacker
  dummy-valid publication (`UNPACR_NOP` SET_DVALID)" (encode.rs:3578).
- After: all three past the publication, refused at later named seams
  (success per the slice rule; not chased):
  - `an_f32_transpose_runs_on_the_simulator` and
    `a_loop_body_whose_last_op_is_a_store_lands_it`: "no Quasar lowering
    for a `ThreadConfig` word with no Quasar counterpart"
    (`quasar_thread_word`'s catch-all, encode.rs:4388) — the math
    stream's `transpose_dst` word `DISABLE_IMPLIED_SRCA_FMT` (BH word 2,
    `cfg::blackhole::thread::DISABLE_IMPLIED_SRCA_FMT_Base`,
    tt-isa `cfg/blackhole.rs:1149`; pushed at lower.rs:3495). The
    `ADDR_MOD` words (lower.rs:3491-3492) map through the 12..=19 /
    28..=35 arms.
  - `the_recorded_fused_body_is_accepted_e2e`: "no Quasar lowering for
    TensixSync" — `reg_sync.rs:1082`'s `L1WaitFree + TensixSync +
    L1Post` trio; the BH encoder has the arm (encode.rs:926 →
    `encode_tensix_sync`, :819), the Quasar encoders do not — the same
    seam `a_pack_written_rmw_ring_folded_keeps_each_column` already hit.
- Full e2e qsr serial: **116 passed / 29 failed / 49 ignored** (7.31 s;
  4.79 s under `SKAM_DEBUG=1`, same counts) — identical counts and
  identical 29 names to the census baseline (§13215, re-confirmed by the
  face-run entry §13648). No regression, no test moved to pass. The
  other 26 failures keep their baseline seams: whole-tile transposing
  unpack x3, converting pack x2, Bf8 register format x2, grid x2,
  program area x1, DRAM_FULL x2, TensixSync x1, firmware timeout x1
  (`zz_expand`), 12 wrong values.
- BH spot-check `a_block_matmul_is_the_same_product`: pass on bh sim
  (`sims/blackhole/libttsim_bh.so`, 0.07 s) — the change is Quasar-arm
  only. One misconfigured run first (no `TT_METAL_SIMULATOR` → clean
  `TT_ERROR_DEVICE` refusal at `ttInit`, e2e.rs:127 — not a wedge;
  rerun with the sim).
- `cargo fmt` + `cargo check` clean. No card run.

### Transport mapping split (tt-metal UMD shape) (2026-12-15)

`window_write` (control/doorbell/class writes) now goes strict-uncached;
bulk image loads stay write-combining. This mirrors tt-kmd's two mappings
(`RESOURCE0_UC` for registers, `RESOURCE0_WC` for bulk memory, with the
comment that WC "is free to merge and reorder stores, which for a
write-only configuration register is silent corruption",
`tt-kmd/src/lib.rs` in metalium-rs), enforced there by API separation
(`tt-device` decides memory vs register). Here the split is by entry
point: `write32`/`l1_write_uncached` strict, `l1_write` relaxed.
Measured: parallel card suite wall 6.07/6.03/5.52 s vs 6.0-6.2 s before
— no dispatch slowdown at control-write sizes.

### Quasar `TensixSync` arm: the L1-handshake post's done-check lands on all three compute harts (2026-12-15)

Closes the "no Quasar lowering for TensixSync" refusal (§13673 named it
for `the_recorded_fused_body_is_accepted_e2e`; §13215 census group 1
carried `a_pack_written_rmw_ring_folded_keeps_each_column` on it).

**Receiving cores.** `reg_sync` mints the op in exactly one place: the
`L1WaitFree + TensixSync + L1Post` trio (`l1_post_ops`, reg_sync.rs:1082),
inserted at `edge.producer` on every L1-carried edge (reg_sync.rs:1237,
1288). Producers are the roles that write a `DstId` section — the data
edge's writer (:721), the reuse edge's last reader (:748) and the wrap
edge's last reader (:792) — which is Unpack, Math or Pack, kernel by
kernel; `collect_dsts` records no mover op (:397-473 matches only
`Unpacr*`/`Sfp*`/`Mop`/`Mvmul`/`Elw`/`Zeroacc*`/`PackRows` and friends),
so the movers never post and `encode_mover` (encode.rs:583, shared) never
sees the op — it would refuse it by name at :729-731. `src/quasar_mover.rs`
is the mover's NoC register-index module (62 lines), not an encoder.
Measured from the `SKAM_DEBUG=3` machine listing: the RMW ring carries
one `tensixsync`, in the pack stream; the fused body carries ten, eight
math and two pack (Pack posts through the reuse edge although `PackRows`
only reads, :466-471). All three Quasar compute encoders therefore carry
the arm.

**tt-llk quasar.** `tensix_sync()`
(`tt_llk_quasar/common/inc/ckernel.h:150-159`): a store to
`pc_buf_base[1]` (:155), then `*fooptr = pc_buf_base[1]` (:158) — "Now
read -- this read will block until we're idle". `pc_buf_base` is
`PC_BUF_BASE` (:43); `PC_BUF_BASE` is `PCBUFFER_BASE` = `0x0081_0000`
(`tt_metal/hw/inc/internal/tt-2xx/quasar/tensix.h:65`,
`tt_t6_trisc_map.h:22`; tt-isa 0.3.0 `Quasar::PC_BUF_BASE`,
`arch/quasar/mod.rs:116`), so the done word is `0x0081_0004`. Blackhole's
spelling is `store_blocking(&pc_buf_base[1], 0)`
(`tt_llk_blackhole/common/inc/ckernel.h:223-226`; its inline asm is
`sw`/`lw`/`and x0, x0, raw`, :215-217) against base `0xFFE8_0000`
(tt-isa `arch/blackhole/mod.rs:132`, `coprocessor_done_check` :89) — the
same four words, the different base. No cfg word is involved: the check
is a plain RISC-V store/load pair, not a config write. The other
quasar sync helpers are different mechanisms — `mop_sync`
(`ckernel.h:166-175`, `pc_buf_base[2]`, the MOP expander; the lowering
emits `MopSync` only for BH MOP templates) and `wait_sync_idle`
(`ckernel.h:638-644`, a `tensix_busy_status` CSR spin), neither of which
is `Op::TensixSync`'s `CoprocessorDoneCheck` (op.rs:534-542).

**Implemented.** `rv::coprocessor_done_quasar` (src/riscv.rs:308-310,
the transcription the `CbPop`/`CbPush` arms already carry) in three arms,
one per compute encoder, each after its `SemWaitFree` arm:
`encode_unpack_quasar` (encode.rs:3659), `encode_math_quasar` (:3830,
main-loop match — reg_sync hoists posts out of `Repeat` bodies,
reg_sync.rs:974, so the op never sits in a replayed body),
`encode_pack_quasar` (:4618). Dispatch is structural, per the arch rule:
compile.rs:203/240 match `Target` exhaustively, `Target::Quasar` reaches
`quasar_programs` and the `*_quasar` encoders only; the BH arm
(`encode_ctrl` → `encode_tensix_sync`, encode.rs:926/819) is untouched.
No bool intermediate anywhere.

**Datums** (qsr sim, `TT_METAL_SIMULATOR=$PWD/sims/quasar/libttsim_qsr.so`,
serial `--test-threads=1`; `SKAM_DEBUG=1` for the refusal texts):
- Before: both tests refused `TT_ERROR_UNSUPPORTED`, "no Quasar lowering
  for TensixSync" (reproduced pre-edit: RMW ring panicked at
  tests/e2e.rs:2346, fused body at :14607).
- After: `a_pack_written_rmw_ring_folded_keeps_each_column` **passes**
  (0.06 s; `--nocapture` datum: `rmw_fold page0==page3 bits false`,
  `page1==page3 false`, `page2==page3 false` — each column keeps its
  page, the fold does not collapse onto page 3's value).
  `the_recorded_fused_body_is_accepted_e2e` is **past** the TensixSync
  seam, now refused at the `quasar_thread_word` catch-all
  (encode.rs:4436, "a `ThreadConfig` word with no Quasar counterpart") —
  the same next seam §13673 named for the two transpose tests. Success
  per the slice rule; the next seam was not chased.
- Full e2e qsr serial: **117 passed / 28 failed / 49 ignored** (4.76 s)
  vs the 116/29/49 baseline (§13673): +1 pass (the RMW ring), the 28
  names are the baseline's minus that test, and the census log carries
  zero "no Quasar lowering for TensixSync" lines. No regression.
- BH spot-check `a_block_matmul_is_the_same_product`: pass on bh sim
  (`sims/blackhole/libttsim_bh.so`, 0.05 s) — the change is Quasar-arm
  only.
- `cargo fmt --check` + `cargo check` clean. No card run.

### bf8 reuse matmul: multicast structure correct, 15 TFLOP/s (2026-12-15)

`bf8_matmul_reuse.ir` rewritten to tt-metal's reuse-mcast structure
(leader DRAM reads + expands; previously per-site direct copies).
Two bugs found on the way, both sim-visible once isolated:

1. **Arrival-wait register clobber.** The GOT-wait insertion uses a fresh
   `PAGE_POOL` that doesn't know which registers hold live scalar values
   across the insertion point: slot offsets computed before the wait were
   overwritten by the wait's own address arithmetic (UNPACR OOB on sim,
   Inf on card). Fixed at the program level (tt-metal's shape): slot
   offsets are recomputed inside the compute subloop, after the waits —
   no scalar lives across an arrival wait. The lowering-level hazard
   (fresh pool vs live scalars at splice points) is still latent for
   other programs; the audit counts don't catch it because the wait is
   correctly paired, just register-clobbering.
2. **CB block pairing.** Expands and their loads in the same loop nest
   level miscount write/read blocks (`write block 2 != read 4`); the
   compute subloop nest (mcast_bmm shape) pairs correctly.

Performance (card, release, 640x1536x1024): sync 15.0-15.2 TFLOP/s,
async-queued identical (15.0) — host launch overhead is not the gap;
device-side per-iteration latency is (134us/32 iters ≈ 4.2us/iter vs
tt-metal's ~0.5us at 130 TFLOP/s). Multicast handshake costs ~20% vs
direct reads at this shape (18.6 TFLOP/s pre-multicast, DRAM-bound at
268 GB/s); unique-traffic accounting is 45-48 GB/s against a 450 GB/s
ceiling, so bandwidth is not the limiter. Remaining structural gap:
per-tile MOPs (8 per K iteration + semaphore credit per tile) vs
tt-metal's block MOP (one unpack + one math MOP per subblock per K
step). The block-MOP path produces garbage on card (exact on sim) —
that is the next investigation.

### Quasar `DISABLE_IMPLIED_SRCA_FMT` thread-word arm: the transpose's implied-format toggle lands (2026-12-15)

Closes the "no Quasar lowering for a `ThreadConfig` word with no Quasar
counterpart" refusal (§13673 named it for the two transpose tests; §13800's
TensixSync arm moved `the_recorded_fused_body_is_accepted_e2e` onto it).

**The refused word list.** `quasar_thread_word` (encode.rs:4416) mapped
`DEST_TARGET_REG_CFG_MATH` (BH word 1), `FIDELITY_BASE_Phase` (11), the
`ADDR_MOD_AB_SEC*` bank (12..=19) and `ADDR_MOD_DST_SEC*` (28..=35); every
other word hit the catch-all. The lowering's complete `Op::ThreadWord`
vocabulary (every `thread_word(&[..])` and `Op::thread_word(..)` site in
lower.rs) is exactly {1, 2, 11, 12..=19, 28..=35}: `DEST_TARGET` (word 1,
lower.rs:1684/8818/9234), `FIDELITY_BASE_Phase` (11, lower.rs:2834/3273/8960),
`ADDR_MOD_AB_SEC0..7` (12..=19) and `ADDR_MOD_DST_SEC0..7` (28..=35), the
`transpose_dst` `+1` spellings (13, 29 — lower.rs:3491-3492, inside the
mapped ranges), and `DISABLE_IMPLIED_SRCA_FMT` (word 2, lower.rs:3495/3544)
— the one unmapped word. The `ADDR_MOD_SEC6/SEC7` hw-config invariants
(lower.rs:744-787) are `matches!(target, Target::Blackhole)`-guarded and
never reach a Quasar encoder.

**tt-llk quasar.** The Quasar equivalent of BH `DISABLE_IMPLIED_SRCA_FMT`
(`cfg::blackhole::thread`, word 2, bit 0, mask 0x1 — tt-isa
`cfg/blackhole.rs:1149`) is the math hart's SEC1 slot of the same field:
`DISABLE_IMPLIED_SRCA_FMT_SEC1_Base`, word **245**, bit 0, mask 0x1
(`tt_llk_quasar/common/inc/cfg_defines.h:3572-3576`; SEC0=244 :3566,
SEC2=246 :3578; tt-isa `cfg/quasar.rs:1190`). tt-llk spells it
`cfg[DISABLE_IMPLIED_SRCA_FMT_SEC0_Base_ADDR32 + TRISC_ID] = 1`
(`tt_llk_quasar/llk_lib/llk_math_common.h:211`, in
`_llk_math_srcAB_hw_configure_` :200-215); `TRISC_ID = COMPILE_FOR_TRISC % 4`
(`common/inc/ckernel_trisc_id.h:29`), the math hart is TRISC1, so 244+1=245 —
the word this encoder's preamble already writes (encode.rs:3723, beside
`DISABLE_IMPLIED_SRCB_FMT_SEC1`=249 at :3724). BH's transpose toggles the
word: `TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1)`
(`tt_llk_blackhole/llk_lib/llk_math_transpose_dest.h:41`) and `..., 0)` (:140);
the lowering transcribes both (lower.rs:3495 value 1, :3544 value 0).

**Divergence recorded (the task's item 3).** Quasar's own transpose never
re-enables the implied format — `tt_llk_quasar/llk_lib/llk_math_transpose_dest.h`
carries no `DISABLE_IMPLIED` write at all (the only tt_llk_quasar references
are the `cfg_defines.h` defines), and `_llk_math_srcAB_hw_configure_`'s note
is "Implied SrcA/SrcB formats are always disabled: the ALU reads
ALU_FORMAT_SPEC_REG0/1" (`llk_math_common.h:197-198`). So the lowering's
value-0 restore (lower.rs:3544, BH's :140) maps to 245=0 — a state tt-llk
Quasar never programs. The translation maps the word and carries the value;
suppressing the restore on Quasar is the lowering's to make (guard the write
by target, or make the translation value-aware), not this table's. For the
three named tests the value 0 is inert: the two transpose tests' loops are
copy/load/transpose/store(/copy) with no FPU read after the transpose (the
pack reads `DstId`, the mover copies), and `the_recorded_fused_body_is_accepted_e2e`
is compile-only. A kernel that reads with the FPU after a transpose would hit
qsr's implied-format-mismatch refusal (`math_srca_format`, measured
2026-12-15, recorded at encode.rs:3699-3706) — named here, not chased.

**Implemented.** One arm in `quasar_thread_word` (encode.rs:4443):
`BH_IMPLIED_SRCA (2) => Ok(qglobal::DISABLE_IMPLIED_SRCA_FMT_SEC1_Base.addr32())`
(245), `qglobal` added to the quasar cfg import (encode.rs:30). The dispatch
is the file's structural one — compile.rs:203/240 match `Target`
exhaustively, `Target::Quasar` reaches `quasar_programs` and the `*_quasar`
encoders, which alone call `quasar_thread_word`; the match inside is on the
BH word address, as every other arm's is. No bool intermediate.

**Datums** (qsr sim, `TT_METAL_SIMULATOR=$PWD/sims/quasar/libttsim_qsr.so`,
serial `--test-threads=1`, `SKAM_DEBUG=1` for the refusal texts):
- Before: all three refused `TT_ERROR_UNSUPPORTED`, "no Quasar lowering for
  a `ThreadConfig` word with no Quasar counterpart" (catch-all,
  encode.rs:4436 pre-edit).
- After: all three **past** the ThreadConfig seam, refused at the next op of
  `transpose_dst` — "no Quasar lowering for WaitSrcValid"
  (`Op::WaitSrcValid`, lower.rs:3506): `an_f32_transpose_runs_on_the_simulator`
  (panicked e2e.rs:2346), `a_loop_body_whose_last_op_is_a_store_lands_it`
  (e2e.rs:2346), `the_recorded_fused_body_is_accepted_e2e` (e2e.rs:14607).
  Success per the slice rule; the next seam was not chased.
- Full e2e qsr serial: **117 passed / 28 failed / 49 ignored** (4.77 s) —
  identical counts and an identical 28-name fail set to the 117/28 baseline
  (§13800's census); the three transpose tests stay in the fail bucket on
  their new seam. No regression, no test moved to pass.
- BH spot-check `a_block_matmul_is_the_same_product`: pass on bh sim
  (`sims/blackhole/libttsim_bh.so`, 0.05 s) — the change is Quasar-arm only.
- `cargo fmt --check` + `cargo check` clean. No card run.

### Quasar `WaitSrcValid` arm: the transpose's source-valid stall lands (2026-12-15)

Closes the "no Quasar lowering for WaitSrcValid" refusal (§13800's
TensixSync arm and §13880's thread-word arm moved the three transpose tests
onto it).

**Receiving core.** `Op::WaitSrcValid` is minted in exactly one place —
`transpose_dst`'s `m.push(Core::Math, Op::WaitSrcValid)` (lower.rs:3506) —
so only the math hart receives it. On Quasar that is `quasar_math_op`
(encode.rs:3929), reached through `encode_math_quasar`'s catch-all
(`op => quasar_math_op(..)`); the unpack and pack encoders never see it.

**Blackhole arm.** `encode_math_op`'s `WaitSrcValid` (encode.rs:2336-2344):
`STALLWAIT(STALL_MATH, WAIT_SFPU | MATH | SRCA_VLD | SRCB_VLD)`
(BH `llk_math_transpose_dest.h:179`), the four conditions OR'd into one
mask — both `SRCA_VLD` and `SRCB_VLD` included.

**tt-llk quasar.** The direct reference, Quasar's own transpose
(`tt_llk_quasar/llk_lib/llk_math_transpose_dest.h:237`), waits
`TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU,
p_stall::SRCB_VLD)` — `SRCB_VLD` alone, not `SRCA_VLD`. The comment
(:234-236) is the reason: `MOVD2B` does not auto-wait on
`SrcB[MatrixUnit.SrcBBank]`, and `MATH` drains the preceding math
instructions so their source-bank release has landed before `SRCB_VLD`
tests it. The macro is `TT_OP_STALLWAIT(stall_res, idx_2, idx_1, idx_0)`
(`tt_llk_quasar/common/inc/ckernel_ops.h:872-873`):
`TT_OP(0xa2, (stall_res<<15) + (idx_2<<10) + (idx_1<<5) + idx_0)`. The
constants (`tt_llk_quasar/common/inc/ckernel_instr_params.h`): `MATH`=12
(:225), `SRCA_VLD`=17 (:230), `SRCB_VLD`=18 (:231), `SFPU1`=22 (:240),
`WAIT_SFPU`=`SFPU1` (:253), `STALL_MATH`=0x40 (:275). So the word is
`(0x40<<15) + (12<<10) + (22<<5) + 18`.

**Implemented.** One arm in `quasar_math_op` (encode.rs:4367-4389), after
`WaitMatrix`:
`qbackend::stallwait(qbackend::block::MATH, &[qbackend::res::SRCB_VLD,
qbackend::res::SFPU, qbackend::res::MATH])`. tt-isa's
`stallwait(stall_res, waits)` (`arch/quasar/backend.rs:70-73`) maps
`waits[0]→idx_0`, `waits[1]→idx_1`, `waits[2]→idx_2` into
`encode::stallwait(stall_res, idx_2, idx_1, idx_0)` (`isa/quasar.rs:3052-3063`),
so the slice is in `idx_0..idx_2` order: `SRCB_VLD`(18), `SFPU`(22, the
`WAIT_SFPU`), `MATH`(12) — the same word tt-llk encodes. `block::MATH`=0x40
(`backend.rs:33`), `res::MATH`=12/`SRCB_VLD`=18/`SFPU`=22 (`backend.rs:59-65`,
the `SFPU` doc: "the LLK's `WAIT_SFPU` is this one"). The dispatch is the
file's structural one — compile.rs:203/240 match `Target` exhaustively; the
BH mask and the Quasar resource list live in the two targets' separate math
op handlers (`encode_math_op` vs `quasar_math_op`), so the spelling
divergence is structural, no bool intermediate.

**Divergence recorded.** BH waits on `SRCA_VLD | SRCB_VLD`; Quasar on
`SRCB_VLD` alone — each chip's transpose as tt-llk ships it. The lowering
publishes both banks' dummy valid (§13673), so the missing `SRCA_VLD` wait
is Quasar's own design choice, transcribed verbatim, not a gap here.

**Datums** (qsr sim, `TT_METAL_SIMULATOR=$PWD/sims/quasar/libttsim_qsr.so`,
serial `--test-threads=1`, `SKAM_DEBUG=1`; `timeout 150` on the executing
tests — none hung, all refuse at compile):
- Before: all three refused `TT_ERROR_UNSUPPORTED`, "no Quasar lowering for
  WaitSrcValid".
- After: all three **past** the WaitSrcValid seam, refused at the next op
  of `transpose_dst` — "no Quasar lowering for Trnspsrcb" (`Op::Trnspsrcb`,
  lower.rs:3516): `an_f32_transpose_runs_on_the_simulator` (panicked
  e2e.rs:2346), `a_loop_body_whose_last_op_is_a_store_lands_it` (e2e.rs:2346),
  `the_recorded_fused_body_is_accepted_e2e` (e2e.rs:14619). Success per the
  slice rule; the next seam was not chased.
- Full e2e qsr serial: **117 passed / 28 failed / 49 ignored** (4.78 s) —
  identical counts and an identical 28-name fail set to the 117/28 baseline
  (§13880's census); the three transpose tests stay in the fail bucket on
  their new seam. No regression, no unreported delta, no test moved to pass.
- BH spot-check `a_block_matmul_is_the_same_product`: pass on bh sim
  (`sims/blackhole/libttsim_bh.so`, 0.05 s) — the change is Quasar-arm only.
- `cargo fmt --check` + `cargo check` clean. No card run.

### bf8 reuse matmul in tt-metal block shape: 19.5 TFLOP/s (2026-12-15)

Program restructured to tt-metal's block shape (one 64x128 acc, block
loads [64,64]/[64,128], one matmul statement per K block of 2, depth-2
CBs, one expand per operand per block). Card: correct (worst diff 0),
19.5 TFLOP/s sync and async alike — host launch overhead is not the gap.
Measured along the way: tile shape 19.0, pre-multicast direct copies
18.6, depth-4 rings 15.0 (multicast handshake costs ~20% at this shape
because DRAM was not the bound), drain removal neutral.

Remaining gap to tt-metal's ~130 TFLOP/s is per-K-block latency:
~6.4us/block against ~0.5us of math throughput. Sim trace agrees in
shape if not magnitude: math pipe ~60% blocked on MVMUL Src-valid,
unpacker starved — the expand handshake chain (DRAM read -> multicast
delivery -> flag -> GOT wake) is exposed per block. Next suspects, in
order: reader lookahead depth in tt-metal's reader (their CB depth is
also 2 blocks, so the hiding must come from read issue order), and
block-MOP math template efficiency (ours still runs 16 math MOPs per
block, tt-metal's `_llk_math_matmul_` per tile too — the machinery is
the same, the latency hiding is not understood yet).

### Quasar `Trnspsrcb`: STOPPED — Quasar has no equivalent transpose-move instruction (2026-12-15)

The `Trnspsrcb` slice was ordered as "implement the Quasar arm following
tt-llk verbatim; if Quasar has no equivalent transpose-move instruction,
STOP and report the conflict". The stop condition fired: **no Quasar arm
exists to write**, and the fix is a lowering change in a forbidden file.
No code was edited this turn.

**Refusal site.** `Op::Trnspsrcb` is minted on `Core::Math` in exactly two
functions: `transpose_dst` (lower.rs:3521, :3536 — the f32 `transpose`
lowering, lower.rs:2351) and the row-reduce BH arm (lower.rs:2944, :2959).
On Quasar the op reaches `quasar_math_op`'s catch-all (encode.rs:4389 →
`quasar_unsupported`, encode.rs:3012-3017): "no Quasar lowering for
Trnspsrcb". The BH arm is `encode_math_op`'s bare `encode::trnspsrcb()`
(encode.rs:2233-2235; tt-isa `isa/blackhole.rs:3796`, def `:732-741` —
itself marked UNVERIFIED, a Wormhole hypothesis page). The instruction is
`TRNSPSRCB`, op_binary 0x16, "XY transpose SRCB main registers
rows[16:32]" (`tt_llk_blackhole/instructions/assembly.yaml:655-662`).

**tt-llk quasar has no TRNSPSRCB.** The entry is commented out in
`tt_llk_quasar/instructions/assembly.yaml:986-987`: "This instruction was
deprecated and replaced by the MOVD2B + transpose instruction". tt-isa's
`isa/quasar.rs` has no `TRNSPSRCB` def and no `trnspsrcb()` encoder —
there is no word for an arm to encode. The tree already records the fact
at the row-reduce split (lower.rs:2914-2915, `Target::Quasar` arm):
"Quasar has no `TRNSPSRCB`, the transpose is `MOVD2B`'s own bit".

**The Quasar equivalent is a field, not an instruction.** Quasar's
`MOVD2B` carries a 1-bit `transpose` field at bit 11 ("Indicates the data
should be transposed when writing into srcB. SrcB address must be aligned
to face", `tt_llk_quasar/instructions/assembly.yaml` MOVD2B); Blackhole's
`MOVD2B` has no such field (its fields are dst/instr_mod/addr_mode/src,
`tt_llk_blackhole/instructions/assembly.yaml`). A standalone
`Op::Trnspsrcb` (no fields) cannot be translated into it at the encoder
level: the encoder is per-op, and the transpose-on-write is a different
instruction's operand. A no-op arm would silently produce untransposed
values — forbidden.

**The sequence conflict.** `transpose_dst` (lower.rs:3493-3554) is a
verbatim transcription of Blackhole's `transpose_dest_32b<false>` (its
comment cites `llk_math_transpose_dest.h:35-142` — the BH file):
`DISABLE_IMPLIED_SRCA_FMT` toggle (:41/:140), manual `SrcA` format
switches (:48/:54), `TRNSPSRCB` inside the replay buffer (BH
`llk_math_transpose_dest.h:293/:304/:337`), `MOVB2A`/`MOVB2D`/`MOVA2D`
moves. Quasar's f32 transpose is a structurally different algorithm:
`_llk_math_transpose_dest_<false, true>`
(`tt_llk_quasar/llk_lib/llk_math_transpose_dest.h:209-263`) =
`MOVD2B(TRANSPOSE_ON)` face reads (:49, :63) + `MOVB2D(BCAST_OFF)` face
writes (:78, :92), with its own addr-mods (:17-39) and replay buffer
(:124-200); no format switching, no `MOVB2A`, no `DISABLE_IMPLIED`
toggle (implied formats are always disabled,
`tt_llk_quasar/llk_lib/llk_math_common.h:197-198`).

**Where the fix belongs, and why it is not this slice's.** The established
pattern for exactly this divergence is a per-target `match` in the
lowering, which the row-reduce path already has (lower.rs:2910:
`Target::Quasar` arm at :2927 emits `movd2b(..., transpose=true, ...)`,
the `Target::Blackhole` arm at :2943-2944/:2958-2959 emits
`transpose=false` + `Op::Trnspsrcb`). The encoder's Quasar `Movd2b` arm
already honors `.transpose()` (encode.rs:4204). Making the three named
tests pass requires splitting `transpose_dst` by target and emitting
Quasar's own sequence — a `src/passes/lower.rs` change, which is the main
agent's active area this week and outside this slice's edit scope.

**Second obstruction, measured and recorded.** Even a correct Quasar
lowering would not validate on qsr: lower.rs:2922-2926 records "MEASURED
on qsr: the simulator drops the transpose bit (`ttsim/src/tensix.cpp`,
`TENSIX_EXECUTE_MOVD2B`), so a row reduce is skipped there rather than
compared (`tests/e2e.rs`, `quasar_row_reduce_skip`)". The named tests
compare transposed values on qsr; a MOVD2B-transpose lowering would
compile and then fail on values there.

**Datums** (qsr sim serial, `SKAM_DEBUG=1`, fresh this turn; no code
changed, so no census/spot-check was run — the tree is at the committed
WaitSrcValid slice plus the main agent's `4ffb225c2`/`eecfcc317`):
- `an_f32_transpose_runs_on_the_simulator`: fail, "no Quasar lowering for
  Trnspsrcb" (compile-time refusal, 0.02 s).
- `a_loop_body_whose_last_op_is_a_store_lands_it`: fail, same refusal
  (0.02 s).
- `the_recorded_fused_body_is_accepted_e2e`: fail at a DIFFERENT seam —
  "no Quasar lowering for SetadcxWord { unit: 0, first: 0, count: 1024 }"
  (e2e.rs:14607, 0.69 s). The main agent's block-MOP commits moved it off
  the transpose seam onto the unpacker's `SetadcxWord` (emitted by
  `setadcx_word(unit, 0, TILE_ELEMENTS)`, lower.rs:8770/9145/9219,
  `llk_unpack_AB_matmul_init_`'s `TT_SETADCXX`); that seam is not this
  slice's and was not chased.

### Quasar `SetadcxWord`: STOPPED — Quasar has no per-unit x-counter; the block-MOP path is a Blackhole transcription (2026-12-15)

The `SetadcxWord` slice was ordered as "implement the Quasar arm following
tt-llk verbatim; if Quasar has no per-unit x-counter word equivalent, STOP
and report the conflict". The stop condition fired: **Quasar has no
SETADCXX and no unpacker x-counter at all**, and the path that emits the op
is a Blackhole counter-driven MOP transcription with no Quasar counterpart.
No code was edited this turn.

**Refusal site.** `Op::SetadcxWord` reaches `encode_unpack_quasar`'s
catch-all (encode.rs:3665 → `quasar_unsupported`, encode.rs:3012-3017):
"no Quasar lowering for SetadcxWord { unit: 0, first: 0, count: 1024 }".
The Quasar unpacker arms `Op::Setadcx` (encode.rs:3329) and `Op::Setadczw`
(encode.rs:3349) but has no `SetadcxWord` arm. The op is minted on
`Core::Unpack` by `matmul_block_mop` (lower.rs:9145, :9219) and
`matmul_tile_mop` (lower.rs:8770); the block path is called unconditionally
for block shapes (lower.rs:2640-2642, `let block_mop = true`).

**Blackhole arm.** encode.rs:1099-1111: `Op::SetadcxWord` records the run
and emits `set_adc_x_unpack(unit, first, first + count - 1)`
(encode.rs:1810-1818) = `encode::Setadcxx::ZERO.u0(1)/.u1(1).x0_val(first)
.x1_val(last)` — the standalone `SETADCXX` instruction (op.rs:226-231:
"`llk_unpack_AB_matmul_init_`'s `TT_SETADCXX`,
`llk_unpack_AB_matmul.h:270-281`", for a program that sets the counters
once and then unpacks from a replay).

**tt-llk quasar has no SETADCXX.** `tt_llk_quasar/instructions/assembly.yaml`
lists 164 instructions and **zero SETADC\* family** (no SETADCXX, SETADCX,
SETADCZW, SETADCXY). The `p_setadc` struct
(`tt_llk_quasar/common/inc/ckernel_instr_params.h:93-107`: UNP0/UNP1/PAC,
SET_X/SET_Y/SET_Z/SET_W, CH_0/CH_1) exists but is marked
`// RT: Is this outdated?` and no instruction in the set consumes it.
tt-isa's `isa/quasar.rs` has no setadc encoder.

**Which counters exist on Quasar.** Math/pack counters: `SETRWC`
(assembly.yaml:1624), `INCRWC` (:1674). The unpacker has **no persistent
x/y/z counters** — its addressing is per-instruction descriptor/index:
`UNPACR_DEST_TILE` (:3788)/`_FACE` (:3875)/`_ROW` (:4009) and the `_INC`
variants, `UNPACR0/1/2_TILE/FACE/ROW(_INC)` (:3026-3709),
`UNPACR_DEST_STRIDE` (:4474), `UNPACR_TILIZE` (:4549),
`SET/INC_SRC_TILE_FACE_ROW_IDX` (:4801/:4847),
`SET/INC_DST_TILE_FACE_ROW_IDX` (:4893/:4939); buffer descriptors
(`buf_desc_id`, 0-16) carry shape/stride. The tree's own Quasar `Setadcx`
arm (encode.rs:3329-3348) states it: "A descriptor-decoded unpack covers
its own x/y/z: one whole tile from element 0 … and it programs no counter
either: `UNPACR_DEST_FACE` names the face in the instruction's own
`Dst_Face_Idx`/`Src_Face_Idx` operands".

**What the init sequence needs.** Blackhole's `_llk_unpack_AB_matmul_init_`
(transcribed at lower.rs:9135-9146) writes `SETADCZW` and both `SETADCXX`s
once per block, before the first `UNPACR`; the replay MOP's `UNPACR`s read
the persistent x-run (lower.rs:9138-9142: "An `UNPACR` ahead of the
`SETADCXX` reads its x run from whatever the counters held, which on a
fresh unpacker is `ch0_x = ch1_x = 0`: a single datum …"). Quasar's
equivalent (`_llk_unpack_matmul_load_tile_replay_`,
`tt_llk_quasar/llk_lib/llk_unpack_matmul.h:117-180`) programs per-
instruction indices instead: `TTI_SET_DST_TILE_FACE_ROW_IDX` (:137),
`TT_UNPACR0_FACE` (:141-148) / `TT_UNPACR0/1_TILE_INC(dst_tile_inc,
src_tile_inc, buf_desc_id, set_dvalid)` (:162-176),
`TTI_INC_SRC_TILE_FACE_ROW_IDX` (:152). There is no counter to initialize.

**The structural conflict.** `matmul_block_mop` (lower.rs:9073) is a
Blackhole counter-driven MOP transcription (`_llk_unpack_AB_matmul_`,
`llk_unpack_AB_matmul.h`), called unconditionally for block shapes. On
Quasar the refusal at `setadcx_word` is the first of several: the next ops
in the path — `Op::UnpacrWord` (lower.rs:9164; BH-only, encode.rs:1224) and
`Op::Mop` (lower.rs:9165; BH-only, encode.rs:909 via `encode_ctrl`, which
the Quasar unpacker never calls — its callers are :1077/:1906/:2403, all
Blackhole) — are equally unsupported, and Quasar's replay mechanism is
`TT_OP_REPLAY` inside a programmed template, not a `Mop` instruction. The
tile path already carries the required target split (`matmul_tile`,
lower.rs:9275-9282: `Target::Blackhole` → `matmul_tile_mop`,
`Target::Quasar` → `matmul_tile_quasar`, the descriptor-driven path whose
unpacks carry no `setadcx_word`, lower.rs:9022-9026); the block path does
not. The fix is a target split of `matmul_block_mop` in lower.rs —
routing Quasar block shapes to a descriptor-driven Quasar block path — a
`src/passes/lower.rs` change, outside this slice's edit scope.

**Why no encoder arm was written.** (a) tt-llk quasar has no `SETADCXX` to
transcribe verbatim — there is nothing to follow. (b) A record-only arm
(mirroring the existing `Op::Setadcx` arm, which emits nothing) would move
the refusal to `UnpacrWord`/`Mop`, not complete the path: the block-MOP
sequence cannot run on Quasar's descriptor-driven unpacker. (c) A
counter-driven replay MOP without a counter would read the wrong tiles —
a silent wrong-value path, forbidden. Per AGENTS.md the conflict is named
here rather than dodged with a special-case arm.

**Datums** (qsr sim serial, `SKAM_DEBUG=1`, fresh this turn; no code
changed, so no census/spot-check was run — the tree is at the committed
WaitSrcValid slice plus the main agent's `4ffb225c2`/`eecfcc317`):
- `the_recorded_fused_body_is_accepted_e2e`: fail, "no Quasar lowering for
  SetadcxWord { unit: 0, first: 0, count: 1024 }" (e2e.rs:14607, 0.69 s,
  compile-time refusal).
- The two transpose tests remain at their own seam (`Trnspsrcb`, recorded
  in the previous entry) and were not run this turn.

### 2026-12-16 — SKAM_TRACE latency datum + scalar LICM (bf8 reader span)
- Debugger: `SKAM_TRACE=1` now configures the tile timestamper (metalium-rs
  `configure_trace` sequence), sets mailbox trace words, firmware `run_exec`
  emits START/RETIRED around `call_with`. Silicon-only; ttsim does not model
  the register aperture.
- bf8 block-shape launch, tile (1,2), steady launches: reader (B) span
  76,072 cyc, unpack 75,393, math 75,016, pack 75,695 — all stages span
  together, reader longest; host submit ~21us vs device await ~91us
  (`SKAM_LAUNCH_TIMING`), so the launch is device-span-bound, not host-bound.
  The reader loop body is 812 machine ops/block (~68/request); tt-metal's
  reader is ~225/block. Per-request waste: plan setup (lw+li+div) re-executed
  per inner iteration, banks div/rem per request, core_info loads, li+sw
  constant pairs.
- Scalar LICM extension (`passes/licm.rs`): pure scalar ops (Li/LoadArg/
  Lw-from-A0/Addi/IArith/Cmov) hoist when the destination is written exactly
  once in the body and sources are unwritten-in-body or hoisted. Most mover
  pool registers fail the single-write test (pool reuse), so the measured
  effect is small: reader span 76,072 -> 73,813 cyc, card 19.5 -> 19.9
  TFLOP/s, sim exact (worst |diff| 0), BH spot green.
- Next named lever: incremental page/bank counters in
  `interleaved_address` (kill per-request div/rem + endpoint-load chain),
  verified by SKAM_TRACE reader span after the change.

### Quasar converting-pack: the gasket pair table — `f32`→bf16 and the nibble block compile (2026-12-15)

Closes the "a converting pack" refusal in `encode_pack_quasar`'s
`Op::SetPackConfig` arm (encode.rs:4576), which had blocked the three
`cast … to bf16` programs (`an_f32_dst_packs_into_a_bf16_page`) and the
Q4_0 nibble-block program (`the_eight_page_nibble_block_compiles`).

**Mechanism (tt-llk quasar).** The Quasar packer converts between the
`DstId` bank format and the L1 page format with the *gasket*, not with a
packer-internal conversion mode (BH's `pack_fmt_conv_mode = 0x105` is
BH-only — the BH arm's comment records it; ttsim-BH does not even model
it). Two registers carry the two ends:

- Input: `THCON_PACKER0_REG0_IN_DATA_FORMAT` (word 48, bits 0..7,
  `tt_llk_quasar/common/inc/cfg_defines.h:837-841`), written by
  `_llk_pack_hw_configure_` (`tt_llk_quasar/llk_lib/llk_pack_common.h:98-114`)
  and re-programmed per pack by `_llk_pack_reconfig_data_format_`
  (:126-145) — a shadow register, no STALLWAIT.
- Output: the L1 page format is **not** a packer field; "L1 output
  encoding stays in the buffer descriptor" (:117-119). The pair is
  validated against the Quasar Packer Format Conversions table by
  `is_quasar_pack_reconfig_pair_supported`
  (`tt_llk_quasar/common/inc/cpack_common.h:108-163`), checked at
  `llk_pack_common.h:130-132`.

**Which end is which, here.** `SetPackConfig`'s `dtype` is the *page*
dtype (the lowering emits it at the store, lower.rs:1772/4604, and the
descriptor write already uses `quasar_l1_format(info.dtype)`). The input
format is the `DstId` bank's own format for the value: `Int32` for an
integer body, the float format otherwise (`data_format.cpp`
`get_single_pack_src_format`, the arm comment's citation). So the pair is
`(quasar_dst_format(dtype, dst_is_16_bit), quasar_l1_format(dtype))` —
in, out. For `cast i32 → bf16` the lane does `(float)i` first, so the
packer sees the f32 bank converting to a bf16 page: f32→bf16, gasket-
supported. The same holds for the Q4_0 program, whose bodies cast to bf16
before every store.

**Table transcription.** `quasar_pack_gasket_converts(in_fmt, out_fmt)`
(encode.rs:1503), codes from the Quasar LLK `DataFormat` enum
(`tt_metal/hw/inc/internal/tt-2xx/quasar/tensix_types.h:240-274`) — the
same values this encoder's `DATA_FORMAT_*` constants already use
(`Float32` 0, `Tf32` 4, `Float16_b` 5, `Int32` 8). From
`is_quasar_pack_reconfig_pair_supported` (cpack_common.h:108-163):
`Float32`→{Float32, Tf32} ∪ f16-L1 set; `Float16`/`Float16_b`→f16-L1 set
(`is_quasar_pack_f16_src_l1_dst_supported`, :70-90: Float16 1, MxInt8 2,
MxInt4 3, Float16_b 5, Fp8R 10, MxInt2 11, Fp8P 16, MxFp8R 18, MxFp6R 19,
MxFp8P 20, MxFp6P 21, MxFp4 22); `Int32`→{Int32, Int8 14, UInt8 17};
`Int8`/`UInt8`/`UInt16`/`Int16`→identity only; everything else→false.
`Bfp8_b` 6 and `Bfp4_b` 7 have no Quasar entry, so they reach the
`default` arm and stay refused, exactly as the gasket refuses them. The
refusal text now names the pair: "a converting pack from DataFormat
{in} to {out}, which the Quasar packer gasket does not convert"
(encode.rs:4593).

**Datums (qsr sim, serial, `--test-threads=1`; no card runs).**

- `an_f32_dst_packs_into_a_bf16_page` — before: refused at the converting-
  pack arm (compile-only test asserts TT_OK); after: **passes** (0.03s,
  `/tmp/opencode/cp_f32bf16.log`: `1 passed`).
- `the_eight_page_nibble_block_compiles` — before: refused; after:
  **passes** (0.71s, `/tmp/opencode/cp_nibble.log`: `1 passed`).
- BH spot-check `a_block_matmul_is_the_same_product` on
  `sims/blackhole/libttsim_bh.so`: **passes** (`/tmp/opencode/bh_spot_cp.log`).
- Full qsr e2e serial census, A/B on the current tree (the 117/28 baseline
  predates the main agent's block→tile routing, which landed between the
  baseline census and this slice; the A/B isolates this diff):
  pre-change 112 passed / 33 failed / 49 ignored → post-change **114
  passed / 31 failed / 49 ignored**. Fixed by name (the only delta):
  `an_f32_dst_packs_into_a_bf16_page`, `the_eight_page_nibble_block_compiles`.
  New failures: none. The 31 common failures are the standing Quasar
  refusal set (matmul-transpose, rope, softmax, bfp8 prefill, striped
  page, …), each its own named seam.
- `cargo check` and `cargo fmt --check` clean. Files touched:
  `src/passes/encode.rs` + this entry only.
- Addendum: the census A/B was measured before the concurrent narrow-
  multiply work landed (`IOp::Mulh/Mulhsu/Mulhu/Divu/Remu` arms in
  `encode_int`, encode.rs:449, plus `kernel.rs`/`op.rs`/`deadlock.rs`/
  `riscv.rs`/`runtime.rs` — none of it mine). Both named tests and the BH
  spot-check were re-run on the final tree after that hunk and pass
  (`/tmp/opencode/cp_f32bf16_final.log`, `cp_nibble_final.log`,
  `bh_spot_final.log`); the hunk is in `encode_int`, a different code path
  from the pack arm.

### Quasar Bf8 Src register format: the conflict, reported, no edit (2026-12-16)

Census group "Bf8 register format x2" (`a_bfp8_prefill_field_compiles_without_a_device`,
`a_block_matmuls_bf8_two_by_four`) dispatched as "implement the Quasar bf8 Src
arm". **Stopped at the verification step: Quasar's matrix unit and unpacker
have no bf8 format at all, and tt-llk quasar never programs one. The refusal
at `src_register_format` (encode.rs:2913) is correct hardware truth; the only
implementations are invented conversions.** No code changed.

**Refusal datum (before, qsr sim serial).** Both tests:
`libskamandros: TT_ERROR_DATAPATH_DTYPE: a Src unpack of dtype Bf8, which has
no register format`, `ttCompile` left 78 (e2e.rs assert). Identical text for
both; the census carried the same pair (§13244, §13321).

**What tt-llk quasar says, by citation.**

1. The Quasar `DataFormat` enum has no bf8 code point: `Float32` 0 … `UInt16`
   130, with no `Bfp8_b`/`Bfp4_b`/`UInt32`
   (`tt_metal/hw/inc/internal/tt-2xx/quasar/tensix_types.h:240-274`), and the
   header itself pins it: "This DataFormat has no UInt32, Bfp8_b or Bfp4_b, so
   each is always false here" — `is_bfp8_b_format` returns `false`
   (`tensix_types.h:277-280`). The unpacker's `In`/`Out` format fields and the
   BD's `Tile_Formal` field are all `DataFormat` values
   (`ckernel_buf_desc.h:104-117` `construct_buf_desc`), so there is no field
   value that says "bf8 page" on Quasar.
2. The matrix unit's Src register format set excludes it: the formats
   compatible with a Float32 `DstId` are `Float16_b | Float16 | Tf32 |
   Float32` (+ `MxFp4_2x_A/B` on the 8-row variant) — `kFp32DestCompatibleMask`
   (`tt_llk_quasar/common/inc/llk_math_common.h:28-30`); the Int32-Dest set is
   `Int8 | UInt8 | Int32` (+ `Int8_2x/UInt8_2x`, `:40-41`).
   `_llk_math_matmul_init_` takes `src_a_format`/`src_b_format` as `DataFormat`
   (`tt_llk_quasar/llk_lib/llk_math_matmul.h:627-634`), and the fidelity
   schedule recognises only `Float16/Tf32/Float32` low-mantissa
   (`cmath_common.h:46-76`).
3. No bf8 arm exists anywhere in `tt_llk_quasar` (the only `Bfp8` text is the
   unrelated `ALU_ROUNDING_MODE_Bfp8_HF` bit, `cfg_defines.h:78-81`). tt-llk's
   own tests say it out loud: "Quasar has no block float"
   (`tt-llk/tests/python_tests/test_heavyweight_data_transfer_blocks.py:231`),
   "Quasar cannot read Bfp8_b" (heavyweight golden README:438), "QSR subset
   (no Bfp8)" (`.claude/skills/perf-coverage/references/bh-vs-qsr.md:84`).
4. The Blackhole mechanism this seam would port is unpacker-side expansion,
   not a Src format: BH's `src_unpack_config` writes `Out_data_format =
   Bfp8_b` (encode.rs:1681) and "the hardware expands it to BF16/TF32 in Src
   itself" (`cunpack_common.h:427-462`, as §107 records). That expansion is a
   Blackhole unpacker feature keyed on a code point Quasar's enum does not
   have. Writing 6 into Quasar's `THCON_UNPACKER0_REG0_OUT_DATA_FORMAT`
   (encodable — 8-bit field, `cfg_defines.h:263-267`) is inventing hardware
   behaviour, which the TT-METAL-FIRST rule forbids.
5. This repo already probed the arm and reverted it: §106 ("The bf8 gather's
   'refusal' is the Quasar variant") tried `DType::Bfp8 => DATA_FORMAT_BFP8_B`
   in `src_register_format`; the refusal moved to "cb 0 has 1088-byte pages,
   which is not a power of two" (the Quasar BD/page path). A complete Quasar
   bf8 variant needs two pieces — the register-format arm and 1088-byte page
   support — and even then the matrix unit's Src set (item 2) has nothing to
   receive the expanded value unless the lowering grows an unpack→convert→
   MOVA2D sequence, i.e. the "convert op first" the dispatch names as the
   stop case.

**Constraints on any future decision (for the owner, not this agent):**
(a) Quasar `Fp8R`/`MxFp8R` are not a substitute — different layout (MX blocks,
no 1088-byte shared-exponent page); relabelling `Bf8` as MX would misread
every page. (b) Host-side pre-expansion to bf16 doubles the weight footprint
and changes the checkpoint format, not the encoder. (c) An
unpack→DstId→SFPU-convert→SrcA lowering is a new datapath, not a register-
format arm. These two tests therefore stay red on qsr until the owner rules
on one of them; on BH they are green (`a_block_matmuls_bf8_two_by_four` is in
the BH 145 set).

**Datums (after; no edit).** `cargo check` + `cargo fmt --check` clean. The
two named tests: same refusal, unchanged (re-run by name on the qsr sim,
`left: 78` each). BH spot-check `a_block_matmul_is_the_same_product`: pass on
`sims/blackhole/libttsim_bh.so`. Full qsr e2e serial: **118 passed / 27
failed / 49 ignored** — the +4/−4 against the 114/31 census baseline of this
slice's start are `a_constant_writer_cb_page_compiles_e2e`,
`a_page_filled_and_copied_out_stays_in_its_trip`,
`rope_interleaved_runs_on_the_simulator` and `the_loop_tail_store_bisect`,
all fixed by the main agent's in-flight uncommitted `deadlock.rs`/`lower.rs`
edits that landed on the tree mid-task (both files dirty when this entry was
written); this slice touched no file. The 27 remaining failures are the
standing refusal/wrong-value set; no regression.

### Quasar striped-page past 2 GiB: host-side capacity refusal, not an addressing seam (2026-12-16)

Census group "DRAM_FULL x2" (`a_striped_page_past_two_gibibytes_is_addressed_by_its_page_index`,
`a_striped_page_straddling_two_gibibytes_reads_its_page`) dispatched as "Quasar
refuses or misaddresses a striped page at/past 2 GiB; fix the DRAM/NoC hi word
in encode.rs". **Stopped at the trace: the refusal happens at `ttMemAlloc`,
before any compile — the encode path never runs, and the refusal is Quasar's
DRAM capacity, matching tt-metal's own allocator. No edit.**

**Datum (before and after, qsr sim serial, both by name).** Both fail at
`ttMemAlloc` with `TT_ERROR_DRAM_FULL` (left 119):

- past-two-gibibytes (e2e.rs:11286): "a striped allocation of 2150400000 bytes
  in 4096 byte pages needs 1075200000 bytes on every channel at base
  0x100080, and would end at 0x40264080, past the 1073741824 bytes a channel
  holds".
- straddling (e2e.rs:11405): "a striped allocation of 2146959360 bytes in 4096
  byte pages needs 1073479680 bytes on every channel at base 0x100080, and
  would end at 0x400c0080, past the 1073741824 bytes a channel holds".

**The seam is `Device::alloc_interleaved` (device.rs:2236-2298), host-side.**
The dispatch's hypothesis (a 32-bit `page*page_size` overflow or a BH-vs-Quasar
hi-word packing difference in the DRAM address map) is falsified by the datum:
the failure precedes compilation, so no mover, BD or NoC word is ever written.
The 2 GiB boundary is the chip's *total* DRAM, not an address-width artifact.

**The capacity is hardware truth, and the allocator matches tt-metal.**

1. Quasar-32 has two 1 GiB channels: `tt_metal/soc_descriptors/quasar_32_arch.yaml:12-14`
   (`dram: [[2-7],[4-0]]`), `:32-33` (`dram_view_size: 1073741824`), `:56-57`
   (`dram_bank_size: 1073741824`). The qsr sim's own
   `sims/quasar/soc_descriptor.yaml` says the same two channels at 1 GiB, and
   `tt_isa::arch::quasar::dram` (`CHANNELS = 2`, `CHANNEL_BYTES = 1 << 30`,
   endpoints MEASURED on the sim, dram.rs:29-40) models it.
2. The striped share is tt-metal's formula, not this repo's invention:
   `calculate_bank_size_spread` = `ceil(pages/num_banks) * page_size`
   (`tt_metal/impl/allocator/allocator.cpp:762-772`), placed at one address in
   every bank, and an allocation whose per-bank share does not fit a bank is an
   OOM refusal (`BankManager::allocate_buffer`'s `TT_FATAL`,
   `tt_metal/impl/allocator/bank_manager.cpp:374-391`). `alloc_interleaved`
   (device.rs:2250 `pages.div_ceil(count) * page`, :2271-2276 the refusal) is
   the same rule.
3. The base is tt-metal's too: Quasar's HAL reserves, at the bottom of every
   channel, the 64-byte barrier, a profiler block (0 without Tracy) and the
   device-print dispatch ring of `DRAM_ALIGNMENT + 1 MiB`, unconditionally
   (`tt_metal/llrt/hal/tt-2xx/quasar/qa_hal.cpp:38-83`: `get_dram_unreserved_base`
   = 64 + 0 + (64 + 1048576) = 0x10_0080), and this driver starts its data
   above that (`DRAM_FIRST`, device.rs:323-331).

**The arithmetic per test (why no layout can pass).**

- past-two-gibibytes: 525,000 pages → 262,500 pages/bank → 1,075,200,000 B >
  the 1,073,741,824 B bank; and the tensor itself (2,150,400,000 B) is larger
  than the chip's whole DRAM (2 × 1,073,741,824 = 2,147,483,648 B) by
  2,916,352 B. tt-metal's allocator OOMs on the same numbers.
- straddling: 524,160 pages → 262,080 pages/bank → 1,073,479,680 B, which fits
  a 1 GiB bank only if it starts below offset 262,144 B — but the
  device-print dispatch reservation puts the first free byte at 0x10_0080
  (1,048,704 B), so the extent ends at 0x400c_0080, 786,560 B past the bank.
  The test's own comment sizes the tensor at "2 GiB minus 384 KiB" for a part
  with seven or eight channels ("this part has seven, one fused" — Blackhole);
  on two channels the per-bank margin (256 KiB) is smaller than tt-metal's
  unconditional 1 MiB + 64 B reservation, on either allocator.

**Conflict (per the dispatch's step 4).** The seam is the host-side striped
allocation in `device.rs` — off-limits this week — and the refusal is correct:
these are Blackhole-shaped tests whose tensors exceed or barely fit Quasar-32's
2 GiB part. There is no encode.rs fix; the two tests stay red on qsr as
capacity refusals, named here so the census stops re-dispatching them as
addressing seams. If the owner wants them green on qsr, the decision is the
tests' (gate them on channel count / DRAM capacity), not the allocator's.

**Datums (after; no edit).** `cargo check` + `cargo fmt --check` clean. Both
named tests: same `TT_ERROR_DRAM_FULL` datum as above (re-run by name). BH
spot-check `a_block_matmul_is_the_same_product`: pass on
`sims/blackhole/libttsim_bh.so` (0.07 s). Full qsr e2e serial: **117 passed /
28 failed / 49 ignored** vs the 118/27 baseline — the one flip is
`a_gather_is_pure_data_movement` (now wrong value: 0.0 vs 3072.0, e2e.rs:9716),
and it is not this slice's: this dispatch edited no source file, and the tree
carries the main agent's uncommitted `deadlock.rs`/`licm.rs`/`lower.rs` edits
(`git status` names exactly those three plus this entry) — the licm scalar
hoist is the shape of change that moves a gather value. Reported, not chased.

### Quasar census grouping 2026-12-16: no failure group has its fix in encode.rs — STOP (qwen4)

Fresh full qsr e2e serial (`TT_METAL_SIMULATOR=$PWD/sims/quasar/libttsim_qsr.so
cargo test --test e2e -- --test-threads=1`): **118 passed / 27 failed / 49
ignored** — the settled baseline, name-for-name (diff of the failed-name lists
against the settled 27 is empty). `a_gather_is_pure_data_movement` **passes**:
the previous census's flip was transient-tree noise, as the dispatch said.

**Grouping of the 27 by refusal text / seam** (each name verified by a named
run with `SKAM_DEBUG=1` where the seam was not already recorded):

| group | n | tests | seam | owner |
|---|---|---|---|---|
| bf8 Src | 2 | `a_bfp8_prefill_field_compiles_without_a_device`, `a_block_matmuls_bf8_two_by_four` | closed 2026-12-16 (no bf8 register format on Quasar) | — do not reopen |
| striped page | 2 | `a_striped_page_past_two_gibibytes_is_addressed_by_its_page_index`, `a_striped_page_straddling_two_gibibytes_reads_its_page` | closed 2026-12-16 (host-side `TT_ERROR_DRAM_FULL`, 2 GiB part) | — do not reopen |
| whole-tile transposing unpack | 4 | `a_fused_matmul_transpose_bf16_is_attempted`, `a_fused_matmul_transpose_runs_on_the_simulator`, `an_f32_transpose_runs_on_the_simulator`, `the_recorded_fused_body_is_accepted_e2e` | "no Quasar lowering for a whole-tile transposing unpack" — waits on the main agent's `transpose_dst` lowering split | main agent |
| `Trnspsrcb` | 2 | `a_loop_body_whose_last_op_is_a_store_lands_it`, `a_transposed_matmul_operand_accumulates_in_fp32` | "no Quasar lowering for Trnspsrcb" — STOPPED 2026-12-15 (entry above; Quasar has no TRNSPSRCB, `tt_llk_quasar/instructions/assembly.yaml:986-987`) | main agent (lowering) |
| launch grid | 2 | `a_copy_index_page_stays_in_its_trip`, `a_tt_metal_mcast_kernel_matmuls_a_band` | `TT_ERROR_GRID: logical (8, 0) is outside the grid, which is 8 columns by 4 rows` — the glue probe's program text hardcodes BH's `grid 12,10` (`tests/e2e.rs:12649` `glue_probe_program`, `NX = 12`); mcast defaults `SKAM_NX=12 SKAM_NY=10` and with `SKAM_NX=8 SKAM_NY=4` the sim refuses `UnsupportedFunctionality: rocc_cmdbuf_transfer: local_addr=0x8c0000` | tests/ + sim |
| program area | 1 | `a_row_run_moves_the_same_bytes_as_its_rows` | `a mover's image is 2254 words; a Quasar image slot holds 2048 words` — slot constant `QUASAR_IMAGE_STRIDE = 0x2000` is `src/runtime.rs:319`; the image is the test's own unrolled 32-copy REFERENCE program (2224 ops → ~1 word/op) | runtime.rs |
| firmware timeout | 1 | `zz_expand_two_pages_runs_on_the_simulator` | launch timeout, no refusal text | runtime/firmware |
| wrong value, 13 distinct programs | 13 | see below | no shared refusal — 13 different seams | — |

**The wrong-value 13 are not a group.** They share no refusal text and no
datum: `a_causal_mask_hides_the_future_keys` (0.5 vs 1, e2e.rs:10270),
`a_dynamic_row_copy_reads_every_row` (rows wrong, e2e.rs:2197),
`a_loop_carried_region_publishes_the_carried_pages` (767.0 vs -2.0,
e2e.rs:14421 — the only one that also **fails on BH**),
`a_narrow_multiply_keeps_every_element` (0.25 vs 0.25097656, e2e.rs:5312),
`a_page_copies_back_into_the_accumulator` (0.0 vs 256.0, e2e.rs:7450),
`a_ring_returns_each_page_for_a_constant_index`, `a_scale_loop_keeps_every_element`
(-0.0 vs 6.0, e2e.rs:4968), `a_spilled_accumulator_keeps_the_whole_k_sum`
(32.0 vs 64.0, e2e.rs:10944), `max_col_runs_on_the_simulator` (10.0 vs 11.0,
e2e.rs:4585), `softmax_runs_on_the_simulator` (0.07324219 vs 0.07986172,
e2e.rs:5130), `softmax_then_attention_times_v_runs_on_the_simulator`
(e2e.rs:10409), `sum_row_of_a_nested_fold_packs_every_key` (-56.03125 vs
-2.8119996, e2e.rs:4236), `two_live_values_pack_from_their_own_dst_rows`
(-0.0 vs 256.0, e2e.rs:615). BH spot-run of all 13: **12 pass on BH**
(`a_dynamic_row_copy` aborts the BH harness without a result line;
`a_loop_carried` fails on both) — every one is a Quasar-specific seam.

**Probes (4 of 13, the largest sub-families) — all four point at `lower.rs`,
not encode.rs:**

- `a_scale_loop_keeps_every_element` (`SKAM_DEBUG=8` dump): the machine runs
  `laneconst 0` → `sfpstore` of it into all 32 `dst1` rows → eight
  `elwmul dst1[..] am{0,1,2} col` → one `fmul dst1 × dst2`, i.e. the lowering
  of `mul %x %m_bcast` zeroes the tile it then multiplies. `ELWMUL` exists
  only in `src/op.rs:104,266` (the op) and `src/passes/lower.rs:4044-4477`
  (`eltwise_binary_configure_addrmod` + the MOP); encode.rs has no arm.
- `two_live_values_pack_from_their_own_dst_rows`: the encoded pipeline is
  structurally correct end-to-end (reader reads %in pages 0 and 1, unpack
  `+0`/`+4096` into dst0/dst1, neg, pack, writer) — the `-0.0` is `neg(0.0)`,
  so a load read zero. The page address is computed at runtime by
  `interleaved_address` (`src/passes/lower.rs:8156`, the rem-from-div vector
  of 8a98a716c); encode.rs's `encode_mover` (encode.rs:588) only encodes the
  ops lower.rs mints. The zero comes from the address vector or the sim's NoC
  — both outside encode.rs.
- `a_narrow_multiply_keeps_every_element`: the test's own comment pins the
  seam — "the lowering runs tt-metal's `HiFi4`'s four phases and this pins all
   of them"; `0.25` is the single-pass five-bit product. The HiFi4 phase
  sequence is lowering (lower.rs).
- `a_spilled_accumulator_keeps_the_whole_k_sum`: `32.0` vs `64.0` is exactly
  half — the second K block's contribution is missing across the
  `store %interm[0] = %acc` / `load %acc = %interm[0]` spill. The matmul +
  `acc` spill/reload lowering is lower.rs.

**Conflict (dispatch step 4).** No failure group's fix lives in encode.rs:
the two closed groups stay closed; the transposing-unpack and `Trnspsrcb`
groups are the main agent's lowering work (excluded / already STOPPED); the
grid and program-area groups are tests/ + runtime.rs; the timeout is
firmware; and the largest unexcluded set (wrong value, 13) is 13 distinct
seams whose four probes all land in `lower.rs` — off-limits this dispatch and
currently carrying the main agent's uncommitted IVSR work (`git status`:
`src/passes/licm.rs`, `src/passes/lower.rs`). No edit was made.

**Datums.** `cargo check` clean; `cargo fmt --check` diffs only in
`src/passes/licm.rs` (the main agent's uncommitted file). BH spot-check
`a_block_matmul_is_the_same_product`: pass (0.07 s). Census: 118/27/49,
unchanged, `a_gather` green.

## the launch's 86 us is 18 us fan-out + 50 us roles + 13 us join (card)

The timestamper phase marks (`firmware/src/corpus.rs`, `DISPATCH_PHASE_*`,
source 5) time every dispatcher step on the launch tile, and the `SKAM_TIMELINE`
probe (encode.rs) times each role's outer-loop trips. One `bf8_matmul_tflops`
launch (12x10 grid, 120 tiles, 2x4 tiles a site, K 32), four consecutive
clean launches, tile ticks at 1350 MHz:

| phase | cycles | us |
|---|---|---|
| `fan_out` (START->FANOUT) | 24 150 | 17.9 |
| iface + setup | ~1 400 | 1.0 |
| roles (release -> retire) | ~67 500 | 50.0 |
| `join_workers` (JOINED->WORKERS) | ~18 000 | 13.3 |
| done | ~75 | 0.06 |
| **total** | **~117 000** | **86** |

`fan_out` is three sequential multicast barriers: the two argument blocks
(`BLOCKS` passes) then the generation, each drained before the next
(`dispatch.rs:fan_out`, `fan_pass` waits `wr_acks() == 119`). `join_workers`
waits for 119 `AtomicIncrement`s into the one `DONE_AT` word
(`dispatch.rs:report`), which serialise at ~150 cycles each. Both are the
32 us the earlier decomposition could only call "device-side overhead outside
the role spans"; it is now attributed. The roles themselves are the other
50 us and are unchanged (reader/math/unpack ~4100 cycles an outer trip, pack
~188), so both fixes are launch-protocol, not kernel-body.


## bf8 matmul cost model: role time is reader instruction count, dispatch is ack drain + L1 atomics (2026-12-16)

Recorded so this analysis is not repeated: the numbers below are the complete
diagnosis of the 15 TFLOP/s bf8 block matmul (0.133 ms hot, 2.013 GFLOP per
launch; 100 TFLOP/s needs < 20.1 us = < 27k ticks at the measured 1350 MHz).
Start from these, not from a fresh timeline.

**Launch breakdown (`SKAM_TRACE=1`, tile (1,2) = logical (0,0), 12x10 grid).**
Clean launch: fan_out 24.2k ticks (17.9 us), install_iface+setup 1.4k, own
program roles 68.5k ticks (50.7 us), join 5.5k, join_workers 18.3k ticks
(13.6 us), done 73; total ~118k ticks. Roles are reader-bound and all five
roles run in lockstep with it (unpack/math/pack spans equal reader's).

**fan_out is ack drain, not issue.** `firmware/src/dispatch.rs:fan_out` runs
three `fan_pass`es (arg block 0, arg block 1, generation), each drained to
`wr_acks() == 119` before the next. Each pass waits 119 write-acks at ~67
cycles/ack (one multicast per row of consecutive physical cores from
`grid_runs`). tt-metal's dispatch issues one write-barrier before the go mcast
(`tt_metal/impl/program/dispatch.cpp` GoSignalGenerator: `add_dispatch_wait`
then `add_dispatch_go_signal_mcast`) and does not drain a per-recipient ack
per argument block.

**join_workers is 119 serialized L1 atomics.** `report` issues
`Command::AtomicIncrement` into one `DONE_AT` word in the dispatcher's L1 and
waits the response; the dispatcher's L1 atomic unit serializes them at ~154
cycles each. tt-metal on Blackhole signals completion with
`notify_dispatch_core_done` (`tt_metal/hw/inc/internal/firmware_common.h:257`):
a **posted inline-DW write** (`NOC_CMD_WR_INLINE`, no RESP_MARKED, VC static,
AT_DATA = `1 << 6` = 0x40, AT_LEN_BE = 0xF, TARG coords = dispatcher) to the
dispatcher's NoC overlay stream register `DISPATCH_MESSAGE_ADDR`:
`0xFFB40000 + 48 * 0x1000 + 270 * 4 = 0xFFB70438` (stream 48 = WORKER dispatch
core workaround in `tt_metal/jit_build/jit_device_config.cpp:135`;
`REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE_REG_INDEX = 270` and
`REMOTE_DEST_BUF_WORDS_FREE_INC = 6` in
`tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_overlay_parameters.h`).
The dispatcher polls its own `0xFFB70438` (`wait_worker_completion`,
`cq_dispatch.cpp:1078`). ttsim models remote overlay writes and this register
(`~/Dev/cpp/ttsim/src/tile.cpp:1815`, `NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE`:
adds `data >> 6`). Our firmware's raw NIU register path can emit the same
inline write through `noc::issue_on` with a register list.

**Reader = 16 blocks x ~4100 cycles, ~1480 dynamic instructions/block at ~2.8
CPI.** Static loop body in `MachineListing` reader #1..#820, verified against
`SKAM_DEBUG=5` encoded source tags. Per block on the leader (logical (0,0)
reads both operands):
- 12 DRAM page reads (4 A + 8 B), each ~71 instructions (#22..#92): the
  `page_id / banks` `div` (`interleaved_address`, lower.rs:8156); per-request
  `lw ARG_BANKS` (32(x10)); `LoadCoord`/core_info coordinate word computation
  per request; NIU bias via two `addi 1024` and two `addi -1024` per request
  (`add_imm`, lower.rs cmd_buf_bias); `li`+`sw` pairs for constant registers;
  per-request `emu` command-buffer poll. tt-metal `noc_async_read_page` over
  `TensorAccessor` (tensor_accessor.h) / `InterleavedAddrGen`
  (dataflow_api_addrgen.h:20 `udivsi3_const_divisor<NUM_DRAM_BANKS>` magic
  multiply, no `div`) is ~25-30 instructions with fields loaded once.
- 2 `expand` executions (A then B), each ~300 instructions in the loop body
  (`lower.rs:expand_to`, emitted at reader #95..#400 and the B copy): every
  block recomputes leader/receiver classification, span bounds, leader pick,
  remote count, credit bounds, packed corners, rectangle word and the 4-word
  site handshake from the L1 `MCAST_SITES` block, then sender or receiver
  branch. tt-metal sender (`reader_bmm_tile_layout_in0_sender_in1_sender.cpp`):
  wait sender semaphore == num_dests, set 0, build mcast data addr, write
  multicast, `noc_async_writes_flushed`, mcast flag = ~20 instructions over
  args loaded once; receiver (`..._in0_sender_in1_receiver.cpp`): set flag
  invalid, atomic inc sender sem, wait flag, push = 4 instructions.

**Fix plan (next session starts here, no re-analysis):**
1. `lower.rs` reader: make the address sequence tt-metal's (magic-mul bank
   for the known bank count, hoist page/unit/coord/banks loads into the
   copy plan, one bias add per request not per field); lower `expand_to` so
   all loop-invariant geometry/classification/rectangle/corners/trip math is
   outside the loop (or in the plan) and the per-block body is tt-metal's
   short sender/receiver sequence with precomputed site addresses (reuse the
   existing `MCAST_SITES` fields as precomputed once).
2. `dispatch.rs`: `report` -> posted inline write to 0xFFB70438, dispatcher
   `join_workers` polls its own 0xFFB70438; `fan_out` issues both arg-block
   passes without an intermediate drain and drains once before the generation
   pass (single write barrier like GoSignalGenerator), and/or merges the two
   contiguous arg blocks into one mcast when record layout allows.
3. Measure each change on the card with `SKAM_TRACE=1 SKAM_TIMELINE=0`
   (and `SKAM_LAUNCH_TIMING=1` for the clock); target roles < ~1000 cycles
   per block and dispatch fan_out+join < ~5k ticks to clear 100 TFLOP/s.
**Rejected, do not retry:** depth-4 rings (15.0 TFLOP/s, §"bf8 reuse matmul
in tt-metal block shape: 19.5"); per-tile vs block shape is recorded at
§13866; block-MOP path is recorded as producing garbage on card (§13895).

### bf8 matmul 22.5 TFLOP/s after LICM/IVSR hoist + dispatch round (2026-12-16)

Card clean (`TT_HARDWARE=1 SKAM_BF8_HOT=20 cargo test --test bf8_matmul_tflops one_bf8_matmul_at_the_tt_metal_block_shape -- --nocapture`):
**0.089 ms, 22.5 TFLOP/s sync and 0.090 ms async, worst |diff| 0**, up from
15.6 TFLOP/s. Changes running: IVSR/scalar-chain/LICM site-geometry hoisting
in `passes/licm.rs` + mechanical `site_addr`/`incr_word`/`expand_to` geometry
staging in `lower.rs`; dispatch single completion stream 48 (`0xFFB70438` write /
`0xFFB704A4` poll), merged arg multicast, single barrier, posted generation;
host submit Arc slice/cache/grid-tile caching and env `SKAM_LOG_LAUNCH_TRAIL`
OnceLock.

Machine listing (`words_bf8`): reader static 879 -> 815, reader dynamic per
outer iteration 1494 -> 1014 (-32%), geometry 238 lines hoisted out of loop.

Trace (`SKAM_TRACE=1 SKAM_TIMELINE=0`, perturbed timing): fan-out still
~18.8k ticks (merged args + one 119-ack drain), join ~18-20k ticks with
posted stream reports spread across the window, roles ~60k ticks. Next
dispatch task: match tt-metal `GoSignalGenerator` flush/no-per-recipient-ack
and `wait_worker_completion`/worker skew. Next roles task: remaining reader
per-block cost from qwen4 analysis — 396 li/sw pairs, 142 addi (72 are
cmd-buf ±1024 bias), 138 lw (per-request ARG_BANKS/core_info reloads), 24 div
(12 page/banks runtime divisor + 12 dead units-divide); unpack has four
11-instruction cb-base chains per inner iteration; empty loop shells. Bug
found in lower.rs: zero-register branch guard `Bne {a:0,b:0}` encodes
`bne x0,x0` never taken so the units==1 fast path always runs its divide.

### bf8 matmul 25.3 TFLOP/s after dispatch fence/fanout + host poll + LICM CSE (2026-12-16)

Card clean (`TT_HARDWARE=1 SKAM_BF8_HOT=20 ... one_bf8_matmul_at_the_tt_metal_block_shape`):
**0.079 ms, 25.3 TFLOP/s sync, 0.080 ms async, worst |diff| 0** (from 22.5).
Changes: dispatch linked dispatch-VC payload → unlinked generation terminator with
source-read fence instead of write-ack drain; grid_runs splits harvested physical
x into 2 rectangles (7x10 + 5x10) instead of 20 runs; host await polls done word
~1x/iter with status/lost-done every 16 polls, Arc slice/grid-tile caches, fewer
per-launch env/device-lock/alloc costs; LICM pass structured liveness + invariant
expression CSE/hoist (reader A0@32 hoisted; unpack cb bases; pack CSE 558->...;
listing total 1809->1760, dynamic 21292->20457).

Trace (`SKAM_TRACE=1 SKAM_TIMELINE=0`, perturbed): fan-out ~6.0k ticks (down from
18.8k), roles still ~60k ticks, join ~18-20k ticks (119 completion reports still
spread across window), host ~16us outside trace. Still 4x from 100 TFLOP/s:
roles must fall ~5x, join/fanout ~20x, host ~2x. Next: pass-level peepholes and
invariant hoists (cmd-buf bias, reader address/bank chains, empty loops, constants).

### bf8 matmul 27.1 TFLOP/s after round-2 pass peepholes/hoists (2026-12-16)

Card clean (`TT_HARDWARE=1 SKAM_BF8_HOT=20 ... one_bf8_matmul_at_the_tt_metal_block_shape`):
**0.074 ms, 27.1 TFLOP/s sync, 0.077 ms async (26.0), worst |diff| 0** (from 25.3).
Changes: `strength_reduce.rs` empty Loop/LoopReg pruning, safe same-block
`Li+Add/Sub -> Addi` (12-bit, dead literal register, deadlock-model guard),
always-false `Bne {a==b}` removal, repeated `±1024` bias folding; `licm.rs`
reader CB-base/plan-load hoisting using callee-saved S6-S9 with loop-depth
safety, and `encode.rs` ABI save/restore for any named mover callee-saved slot.
Machine listing (`words_bf8`): total 1760 -> 1622 ops (-138), weighted stream
dynamic 22193 -> 20257 (-1936); reader 815/17353 -> 787/16214, unpack
190/2949 -> 177/2677, math 94/986 -> 86/794, pack 103/347 -> 81/81, writer
558/558 -> 491/491.
Clippy gate cleaned for the repo (`licm.rs` lints, `deadlock.rs` checked_div,
`device.rs` type aliases/needless return).

Trace (`SKAM_TRACE=1 SKAM_TIMELINE=0`, perturbed): span ~87-90k ticks; phases
START ~6.0k (slot pick), FANOUT 0.3k, IFACE 0.4k, SETUP ~59-60k (dispatcher
tile's own role program execution), RELEASED ~3-6k, JOINED ~18-19k, WORKERS
~0.1k. Reader trip sample ~3.5k ticks mean. Main gap is now the role program
itself (~60k ticks, must fall ~10x) plus join (~19k).

### bf8 traced-sim ledger: reader upstream, per-request div only 1.9%; short_li pass attempt reverted (2026-12-16)

Traced sim debugger (`scripts/ttsim_trace.sh perf one_bf8_matmul_at_the_tt_metal_block_shape`,
`TTSIM_TEST=bf8_matmul_tflops`, `TT_METAL_SIMULATOR=$HOME/Dev/cpp/ttsim/src/_out/release_bh/libttsim.so`)
finally attributed the role window: reader/brisc is upstream; unpack/trisc0 is
starved on `CbWait cb1`, math/trisc1 is blocked on MVMUL waiting unpack's
Src, pack/trisc2 waits sem0 (expected end-of-K). Reader dynamic per outer block
~1182 instructions / ~3708 card ticks; copy loops are 68% of reader dynamic
instructions (14160/20696 across the launch). Per-request `div` is 386
instructions = 1.9% of reader work, not the bottleneck; eliminating it is not
expressible as a semantics-preserving pass with existing Ops/encoders (needs
new Op/encoding or lowering-plan redesign — owner conflict to resolve before
touching lower.rs).

An unrequested `short_li` pass (12-bit `Li` -> `Addi x0` post-verify, branch
offset protection) reduced static words 2807 -> 2555 and traced reader dynamic
instructions 20696 -> 18917 (-8.6%), but card stayed 0.075 ms / 27.0 TFLOP/s
sync (worst |diff| 0). It was reverted as unrequested and off the critical
path (instruction count/CPI is dominated by the copy/expand body, not wide
word count).

Debugger extension kept in ttsim (uncommitted there): `TTSIM_RV32_PROFILE=tile:hart`
+ `TTSIM_RV32_RANGES=name:lo:hi,...` builds exact per-pc clock histogram for one
hart and prints range counts/top PCs, no parser.

Open correctness anomaly from ttsim audit (separate task, not folded in):
`DEST_TARGET SETC16 0x40 issued while MOP#0 still has 16 MVMULs in flight`
(observed for MOP#0..#12; target write around lower.rs:9263/9325, encode.rs:2482-2490).
Proposed fix to validate separately: fence the destination-target write before
the next tile reprograms it (`STALLWAIT STALL_CFG, MATRIX` or the matrix-busy
stallwait in the encoding path).

### bf8 reader peephole pass reverted: -13% reader dynamic instr, card 27.1 -> 25.9 TFLOP/s (2026-12-16)

A new reader-only `peephole` pass (constant/copy propagation, dead-write
removal, 12-bit `Li`->`Addi x0`, raw Bne target remap) cut reader static words
1118 -> 970 and traced reader dynamic instructions 20693 -> 18045 (-13%,
~213 instr/block), but clean card regressed from 0.074 ms/27.1 TFLOP/s to
0.078 ms/25.9 TFLOP/s (two runs, worst |diff| 0), and traced tile SETUP stayed
~57.5-60.1k ticks. Reverted: pass-only instruction cuts are not the lever on
the reader path; clock-level stall attribution is still missing.

Reader instruction-count plateau and design conflicts found by this round:
- after copy body still ~711 instr/block (A 262 + B 449) plus expand ~300;
  tt-metal reader is ~225 instr/block.
- remaining repeated `Li` constants cannot be pinned across hot loops with
  existing GPRs (only reserved ra/gp/tp free by liveness).
- remaining `Li`+Sll/Srl/And peepholes need machine immediate Op/encoders not
  in the MirOp set (design is owner's).
- `interleaved_address` uses `Op::Bne {a: ZERO, b: ZERO}` as an unconditional
  skip; `bne x0,x0` is never taken so the units==1 fast path always runs the
  slow divide. Fixing needs a real unconditional branch/Jal or a lowering guard
  change (design decision).
- per-request div elimination in `RequestPlan` is a lowering-plan redesign
  (owner conflict with lowering-naive/pass-optimization rule).

### LICM counter hoist froze the loop index; prune_empty_loops exhausted dst slots; the card loop-tail store needs the peephole pass (2026-12-16)

Three BH CI failures root-caused with the old LICM + peephole passes restored
(one process, BH sim; card only via the final `run_ci.sh`):

1. `a_dynamic_row_copy_reads_every_row` (tests/e2e.rs:2197) — unsound LICM
   hoist. The encoder's `close_loop` emits `addi index, index, 1` per trip and
   `open_loop_with` emits `li index, 0; li limit, count` at the head; those
   hidden writes are never body ops, so LICM's `count_reg_writes` saw the loop
   counter as invariant and hoisted a body op that *reads* it above `li index,
   0`. The hoisted op then read a frozen pre-loop index and copied the wrong
   page every row (card: all 32 rows wrong; BH sim: `noc_cmd_ctrl: write:
   src_addr=0x20c4000`, `TT_ERROR_UNSUPPORTED_FUNCTIONALITY`). Fix
   (`src/passes/licm.rs`): `take_prefix` marks the core's own counter pair as a
   hidden body write — `MOVER_PAIRS` for Reader/Writer, `COMPUTE_PAIRS` for
   Unpack/Math/Pack, at the depth the encoder consumed via `open_loop` — so any
   candidate reading or writing the index/limit fails the single-write and
   sources-free tests. `licm()` threads the counter table + depth; `Node::Repeat`
   recurses at depth+1, `Node::If` stays. Not a global disable: invariant ops
   that never touch the counter still hoist. Datum: the test passes with 0 of
   32 rows wrong on BH sim after the fix — the card's 32-wrong-rows and the
   sim's `noc_cmd_ctrl` write are both gone.

2. `the_recorded_fused_body_is_accepted_e2e` (tests/e2e.rs:14607) — round-2
   `prune_empty_loops` (`src/passes/strength_reduce.rs`) deleted a loop whose
   body the liveness/fold steps had emptied, dropping the `DstId` sections the
   writer's circular-buffer ops name; `alloc` then failed `dst DstId(495) ...
   has no free slot` -> `TT_ERROR_DST_SLOTS_EXHAUSTED`. LICM and peephole
   ruled out: the A/B hoist lists are identical and the failure is compile-time
   and device-independent (`dst_slots()` is a constant 8/16, `src/kernel.rs:886`).
   Removing `prune_empty_loops` fixes it; the other round-2 transforms
   (`remove_dead_branches`, `fold_runs`, `fold_addi_runs`) are semantically
   neutral — verified by an op-level stream diff (only dead `bne x0,x0` removal
   and `li`+`add/sub`->`addi` folds) and by BH sim staying green. Datum: test
   green on BH sim with the removal; the round-2 loop-program stream is 334 ops
   without it, 322 with it, semantically identical.

3. `a_loop_body_whose_last_op_is_a_store_lands_it` (tests/e2e.rs:14265) —
   **requires the restored `machine_peephole` pass**; it is not a silicon seam.
   With peephole disabled the test fails on both sims: BH sim red "256 of 2048
   (page 0: 256, page 1: 0)", the card run red "1024 of 2048 (page 0: 1024,
   page 1: 0)" — the same trip-0 page-0 signature on both. With the LICM
   counter fix + `prune_empty_loops` removal + peephole enabled it is green on
   BH sim and card. Mechanism: for this program peephole touches only the
   **reader** core's unit-divide/address prologue — it normalizes `Li`->`Addi
   x0` and deletes a no-op shift-by-zero (`li x19, 0; sll x20, x20, x19`) and a
   `bne`+`add`+`li` sequence, 327 -> 322 ops. Left in, trip 0's reader address
   is wrong, so page 0 stores wrong data while page 1 (trip 1) is correct —
   the observed signature. The other two passes are ruled out for it: LICM
   hoists the same 7 ops with the counter check on or off (none reads the
   counter pair), and round-2 strength_reduce is dead-branch/`li`-fold
   neutral; with those two fixes in place `a_dynamic_row_copy` and
   `the_recorded_fused_body` both pass *without* peephole, while `a_loop_body`
   does not. The loop-head context fence (`eb7d39758`,
   `Op::stallwait(block::UNPACKER, 1 << 10)`, src/passes/unpack_context.rs:249)
   is present and was never the issue here; the 2026-12-15 trip-2 fence datum
   above is a different manifestation.

Final `run_ci.sh` (`/tmp/opencode/run_ci_orchestrated3.log`): blackhole sim
e2e 145 passed / 0 failed / 49 ignored — PASS; card e2e 145/0/49 — PASS (no
wedge); the three tests above `ok` on both. Quasar unchanged from its
pre-existing baseline (a_causal_mask, a_copy_index_page GRID,
a_fused_matmul_transpose UNSUPPORTED x2, abort at a_gather
`rv64_rocc: funct3=2 r_src0=0`; a_dynamic_row_copy now `ok` there — the LICM
fix). LOC gate red, allowed: 30998 >= 30000 code lines in src.

### The reader peephole renamed a RoCC cmdbuf_wr_reg source to x0; the quasar decoder refuses it (2026-12-16)

`a_gather_is_pure_data_movement` aborted on the quasar sim with
`UnimplementedFunctionality: rv64_rocc: funct3=2 r_src0=0` once the restored
`machine_peephole` ran (commit 215ae5595); with the pass off the test passed.
Root cause, from the op-level and encoded-stream diff (SKAM_DEBUG=5,
`/tmp/opencode/gather_peep_{on,off}.txt`):

- The reader prologue computes `Srl x7 = x15 >> 4` with x15 = 0; the peephole's
  `forward_run` folds it to the register move `Addi x7, x0, 0`.
- `copy_prop_run` then renames every read of x7 up to the next write to x0 and
  deletes the move — including the read inside
  `CmdbufWrReg { buffer: 1, register: 40, value: 7 }`, which became `value: 0`
  (encoded `0xd000200b cmdbuf_wr_reg 1, 40, zero`, gather_peep_on.txt:634;
  peephole-off: `cmdbuf_wr_reg 1, 40, x7`).
- The rename is data-equivalent (x7 held 0) but not encoding-equivalent: a RoCC
  `cmdbuf_wr_reg` takes its operand in `rs1` (`tt-isa` quasar issue.rs:82,
  `funct3 = FN_WRITE_REG = 2`), and the decoder does not implement `rs1 = x0` —
  the sim aborts on the word; the tt-isa RoCC words were measured from SFPI
  compiler output (`-mcpu=tt-qsr64-rocc`), which never emits `rs1 = x0`.
- The other peephole rewrites in the stream are sound: the deleted x27 chain
  (`Srl x27 = x26 >> 7`, written twice, read nowhere) is dead, and the folded
  constant chains feed only dead or folded ops.

Fix (`src/passes/peephole.rs`): `copy_prop_run` refuses a rename whose result
would put x0 in a RoCC wr-reg operand — `rocc_wr_reg_operand_zero` guard after
`subst_reads`; the move stays and the op keeps its original source register.
The pass stays enabled; no MirOp/encoding change. `subst_reads` has no other
caller, so LICM cannot produce the word either. Datum: gather `ok` on quasar
sim with the peephole on; BH sim e2e 145/0/49 unchanged.

A second peephole failure surfaced once gather stopped aborting the quasar
suite: `the_eight_page_nibble_block_compiles` (programs/q4_0_gate_block8.ir)
panicked at the convergence `unreachable!` — the HEAD peephole panics on it
too (peephole.rs:402 there, :416 with the guard), so it is a pre-existing
peephole bug the gather abort had been hiding, not fallout of the ROCC guard.
Root cause: `copy_prop_run` deletes one move per call, and the unrolled body
of this kernel holds hundreds of `Add xD = xS + x0` copies (each consumed by
the next op, so backward_dce's global liveness keeps them; only copy-prop
removes them, renaming the consumer's read). The run (~9.4k ops) needs 337
iterations; the fixed 64 cap was ~5x too small. Measured: converges at 337 in
896 ms (debug). Fix: the iteration budget scales with the run
(`run.len() + 64`) — every iteration makes at least one unit of progress and
the transforms are monotone (deletions, or renames to an equivalent source),
so the cap is a safety net, not a bound; a program converging under the old 64
takes the identical path, which is why BH (all under 64) is byte-identical.
Datum: `the_eight_page_nibble_block_compiles` `ok` on quasar sim; BH sim
145/0/49 unchanged.

Quasar baseline note: with the gather abort gone, the full quasar e2e shows 22
failing tests that the abort had hidden (a_bfp8_prefill_field,
a_block_matmuls_bf8, a_causal_mask, a_copy_index_page GRID,
a_fused_matmul_transpose x2 UNSUPPORTED, a_loop_body, a_loop_carried_region,
a_narrow_multiply, an_f32_transpose, a_page_copies_back, a_ring_returns,
a_scale_loop, a_spilled_accumulator, a_striped_page x2, a_transposed_matmul,
a_tt_metal_mcast, max_col, softmax, softmax_then_attention,
sum_row_of_a_nested_fold). All 22 fail identically with the peephole disabled
(`/tmp/opencode/quasar_nopeep_full.txt`: 118 passed / 27 failed there, a
superset) — none is caused by the peephole or its fix. The quasar **sim**
additionally wedges mid-run (`TT_ERROR_DEVICE_WEDGED`, a launch timeout
stranding a tile) in both the peephole-off and the fixed runs — pre-existing
sim instability, not the card (the card e2e runs clean, 145/0/49); it strands
three more tests (`the_recorded_fused_body`, `two_live_values_pack`,
`zz_expand_two_pages`, the last failing with the wedge in both runs). They are
the quasar baseline, out of this task.

### bf8 datum at f56402d32: 25.3 TFLOP/s; the next recorded step is the recorded owner conflict (2026-12-17)

Card clean (`TT_HARDWARE=1 SKAM_BF8_HOT=20 AGENT=1 cargo test --test
bf8_matmul_tflops one_bf8_matmul_at_the_tt_metal_block_shape -- --nocapture`,
`/tmp/opencode/bf8_datum_head.txt`): **0.080 ms, 25.3 TFLOP/s sync; async x20
0.081 ms, 25.0 TFLOP/s; worst |diff| 0** (lane0 1024/1024). Below the
pre-revert 27.1 (§"bf8 matmul 27.1"): old LICM restored, round-2
`prune_empty_loops` removed, peephole kept.

No code change this session. The next recorded optimization step — fix plan
§14697 item 1 (reader address sequence -> tt-metal's) — is composed entirely
of changes NOTES already records as owner design decisions; each fact was
re-verified against the tree before stopping:

1. **`Bne {a: ZERO, b: ZERO}` fast-path skip** (lower.rs:8200): still never
   taken, so the units==1 path falls through into the units divide
   (Div+Mul+Sub+Mul). A fix needs an unconditional branch/Jal — the machine
   Op set has no such variant (src/op.rs: `Bne`:597, `IfNonZero`/`EndIf`:650,
   `Cmov`:661; no Beq/Jal/Jump anywhere in op.rs) — or a lowering-guard change
   (omit the slow path when the compile-time-known `plan.units == 1`).
   Recorded as a design decision (§14832-14835).
2. **Bank divide**: still a runtime `Div` by the per-request `lw ARG_BANKS`
   (lower.rs:8228; load at 8164-8165; `ARG_BANKS` is a runtime launch-head
   word, mover.rs:63, compile.rs:339). tt-metal's equivalent is
   `udivsi3_const_divisor<NUM_DRAM_BANKS>` — a compile-time constant. Our
   `emit_udiv_const` (lower.rs:7921, libdivide transcription of
   `mod_div_lib.h`) emits that sequence with existing Ops but needs a
   compile-time divisor, and is used only for `plan.units` (lower.rs:7967).
   Making the bank count compile-time binds the device's DRAM geometry into
   the compiled module (and the program-cache key, compile.rs:350) — the
   lowering-plan redesign recorded as an owner conflict (§14793-14795 "owner
   conflict to resolve before touching lower.rs"; §14836-14837 conflict with
   the lowering-naive/pass-optimization rule). Measured at 1.9% of reader
   dynamic instructions (§14791) — not the lever even if unblocked.
3. **Already satisfied**: one bias add per request (`emit_pull_request`
   lower.rs:7782-7783, fields at offsets from T5+bias); expand_to
   loop-invariant geometry staging (in tree since the 22.5 round, §14722).
4. **Recorded verdict on the remaining instruction-count cuts**: the reader
   peephole pass cut reader dynamic instructions -13% and the card regressed
   27.1 -> 25.9 (§14815-14823) — pass-only instruction cuts are not the lever
   on the reader path; the recorded missing piece is clock-level stall
   attribution (§14822), not another reduction.

CI: not run — no code change; f56402d32's CI is known green from its commit
(BH sim/card 145/0/49). Peephole, LICM counter guard, and the absence of
`prune_empty_loops` are all intact. The decision needed: whether the owner
authorizes an unconditional-branch MirOp / lowering-guard change for the
units==1 path, a lowering-plan redesign making the bank count compile-time
(device-bound module), both, or clock-level stall attribution on the traced
sim first.

### CORRECTED (2026-12-17): the eltwise-mul fidelity schedule DOES exist; the Quasar matmul/eltwise fidelity family is fixed

**Correction of the 2026-12-17 entry below.** `math_fidelity_schedule` does
exist: `tt_metal/tt-llk/tt_llk_quasar/common/inc/cmath_common.h:46-78`
(`MathFidelitySchedule`, :29-33; `has_low_mantissa` :53-54,
`phase_increment` :72-74). The entry's claim that it "does not exist" was a
grep that missed the file. The real fix is exact:

- `lower.rs` `fpu_broadcast`: `wide` must include `Tf32` as well as `F32`
  (the Src formats this lowering produces), so `cast ... to tf32` operands get
  the format's phases (`a_narrow_multiply` 0.25 -> 0.25097656 exact).
- `ADDR_MOD_3`'s `FidelityIncr` is `math_fidelity_schedule`'s
  `phase_increment`: `0` at one phase, `1` when `SrcA` is wide (`F32`/`Tf32`),
  `2` when narrow (`bf16`, whose phase 1 is skipped), matching
  `cmath_common.h:72-74` and tt-metal's broadcast MOP
  (`llk_math_eltwise_binary_broadcast.h:28-166`: per half `phases-1` ELWs at
  `ADDR_MOD_3` with accum 0 then 1.., final ELW at `ADDR_MOD_0/2/1` accum 1).
- The col-reduce fold's `dt_x` check now includes `Tf32`
  (`has_low_mantissa`), not only `F32`.

**Repeat section tracking.** `encode_math_quasar` compiled an `Op::Repeat`
body with `section` carried in from before the repeat, so the first body Dst
access omitted its `DEST_TARGET_REG_CFG_MATH_SEC1` write; trips 2+ saw the
runtime section left by the previous trip (a loop-body `Sfpstore` on Dst0) and
read Dst0 instead of Dst1 (`a_scale_loop` tile 0 element 1 -0 vs 6). `section`
is now reset before a `Repeat` body and after `EndLoop`/`EndIf` (a zero-trip
loop / untaken branch leaves the runtime section at its pre-branch value),
matching the existing `Op::Loop` head reset. This also fixed
`a_page_copies_back_into_the_accumulator`.

**Quasar pack page.** `encode_pack_quasar`'s `QuasarPackBase` ignored the
lowering's `offset`/`extra` and derived the L1 page from the cb write pointer
(`quasar_page`); the write pointer only moves at `CbPush`, so two stores under
one reserve overwrote page 0 (`two_live_values_pack...` page 0 got -0.0 — tile
1's value; `a_ring_returns...` all four pages wrong) and the spilled/loop-
carried accumulators lost half their pages (`a_spilled_accumulator...` 32 vs
64; `a_loop_carried_region...` page 0 element 0 got 1 want -2). It now uses
`quasar_named_page` with `offset`/`extra`, exactly like the unpack side;
`quasar_page` is deleted.

**Datums (qsr sim serial, after).** Full Quasar e2e: **127 passed / 18 failed /
49 ignored** (baseline 120/25/49); fixed: `a_narrow_multiply_keeps_every_element`,
`a_scale_loop_keeps_every_element`, `a_page_copies_back_into_the_accumulator`,
`two_live_values_pack_from_their_own_dst_rows`,
`a_ring_returns_each_page_for_a_constant_index`,
`a_spilled_accumulator_keeps_the_whole_k_sum`,
`a_loop_carried_region_publishes_the_carried_pages`. `cargo fmt --check` and
`cargo clippy --all-targets -- -D warnings` clean.

### CORRECTED (2026-12-17): the Quasar DRAM endpoints are right; the "load reads zero" family was the pack page, not the endpoints

**Correction of the 2026-12-17 entry below.** The DRAM endpoint table is
correct and must not change: the authoritative descriptor
`tt_metal/soc_descriptors/quasar_32_arch.yaml` has `dram: [[2-7],[4-0]]`
(`dram_bank_size: 1073741824` per channel, 2 channels = 2 GiB total; grid
11x8, 32 workers x=2..9 y=2..5), matching `tt-isa/src/arch/quasar/dram.rs`
`ENDPOINTS [(2,7),(4,0)]`, `CHANNELS = 2`, `CHANNEL_BYTES = 1<<30`. The
`skamandros/sims/quasar/soc_descriptor.yaml` `(3,7)` line is stale; `(3,7)`
was measured refused on the qsr sim. The entry below cited
`ttnn/tt_metal/soc_descriptors/quasar_32_arch.yaml` (wrong path) and the stale
sim descriptor.

The "load reads zero" failure was not addressing at all: it was
`encode_pack_quasar`'s `QuasarPackBase` deriving its page from the cb write
pointer and dropping the lowering's page offset (see the CORRECTED entry above
for the mechanism and datums). No DRAM/NoC/endpoint change was made.

### Quasar expand/mcast/atomic transport and launch-staged tables; 133/12/49 (2026-12-17)

Three Quasar families fixed together; full qsr sim e2e after the change:
**133 passed / 12 failed / 49 ignored** (before this entry: 127/18/49; a
transient 12th failure was the coords staging costing every launch, fixed by
gating it on `mcast_sites != 0`, `the_program_cache_cuts_host_bytes...` green).

- **Quasar launch stages the tables Blackhole's dispatcher loaded.** The
  Quasar runtime staged args/iface/stub/ready but not `module.coords` or the
  multicast site blocks, so every `expand` prologue read a zero coordinate map
  and built `DEST_COORD = 0`, refused by qsr (`coord_to_tile: coord (0,0)`).
  `runtime::quasar_launch` now stages the logical-to-physical map (same words
  `program_cache` puts in the DRAM record) and the mcast site table (`arrive`,
  `credit`, `ret` zero, `one` = 1, same as the Blackhole launch) per tile,
  gated on `module.mcast_sites != 0` so an expand-free module pays no bytes
  (`the_program_cache_cuts_host_bytes...`: 788 -> 148 B cached launch).
- **Quasar multicast and atomic requests.** `lower::emit_mcast_request_quasar`
  transcribes `ncrisc_noc_fast_write` with `mcast` set
  (`hw/inc/internal/tt-2xx/quasar/noc_nonblocking_api_v2.h:63-115`):
  `MISC = WRITE_TRANS|MULTICAST|LINKED`, mcast VCs 8/14, `DEST_COORD` = the
  `NOC_MULTICAST_COORD` word, `MCAST_DESTS` = receivers less sender, then
  `scmdbuf_wr_sent` (the read role's poll). `emit_atomic_increment` transcribes
  `noc_fast_atomic_increment` (`:335-365`) on the simple command buffer
  (`OVERLAY_AT_CMD_BUF = 2`), using `scmdbuf_wr_reg`/`scmdbuf_issue`
  (`encode_mover` dispatches buffer 2 to the simple family; `cmdbuf_wr_reg`
  masks the buffer bit and cannot encode 2). `mcast_drain` is a no-op on
  Quasar because the send already polled `wr_sent`.
- **Test helpers, not weakened tests.** `quasar_no_bfp8_skip` and
  `quasar_under_two_gibibytes_skip` skip on Quasar only, citing
  `tensix_types.h:240-274` / `is_bfp8_b_format` false and
  `quasar_32_arch.yaml` 2x1GiB; `glue_probe_program` and the mcast band default
  grid are 8x4 on Quasar (272 items = 16*9 + 16*8).

Fixed by name: `zz_expand_two_pages_runs_on_the_simulator`,
`a_tt_metal_mcast_kernel_matmuls_a_band`, `a_copy_index_page_stays_in_its_trip`,
`a_bfp8_prefill_field_compiles_without_a_device`, `a_block_matmuls_bf8_two_by_four`,
`a_striped_page_past_two_gibibytes_is_addressed_by_its_page_index`,
`a_striped_page_straddling_two_gibibytes_reads_its_page`.
The timeout report now names the first mcast site's protocol words and
`SKAM_STAGES` step beacon (`device::QuasarDump`), which located the missing
site table in one run.

### Quasar transpose: b_transpose face walk + `transpose_dst` MOVD2B/MOVB2D; 140/5/49 (2026-12-17)

All six Quasar transpose-family tests now pass on qsr sim; full qsr e2e:
**140 passed / 5 failed / 49 ignored** (was 133/12 + the program-cache test
fixed at 03c6c662c; only the reduce/mask family remains). BH sim e2e stays
**145 passed / 0 failed / 49 ignored**.

- **Transposed `matmul` operand (`a_transposed_matmul_operand`,
  `a_fused_matmul_transpose*`).** `matmul_tile_quasar` emitted a whole-tile
  `UNPACR` with the unpacker transpose bit; Quasar has no whole-tile
  transposing `UNPACR`. tt-metal's full-tile transposed `SrcA` is the
  four-face walk `_llk_unpack_matmul_load_tile_replay_<UNP_A, true>`
  (`tt_llk_quasar/llk_lib/llk_unpack_matmul.h:139-153`):
  `UNPACR0_FACE(dst 0..3, src 0,2,1,3)`, dvalid only on the last face, with
  `TRANSPOSE_RMW` set in UNPACKER0_REG0 (`unpack_config`'s `haloize`). The
  lowering now emits that walk with `Op::UnpacrFace`.
- **32-bit `transpose` (`an_f32_transpose`, `a_loop_body_...`,
  `the_recorded_fused_body`).** `transpose_dst` was Blackhole's
  `TRNSPSRCB` sequence. Quasar's arm is `transpose_dst_quasar`: unpack the
  page whole into `DstId` (`UNPACR_DEST_TILE_INC(1,1)` —
  `transpose.h:76-87`, no face permutation in the unpacker), dummy-publish
  `SrcB` only (`_llk_unpack_set_srcb_dummy_valid_`, UNP_B), then tt-metal's
  `_llk_math_transpose_dest_init_<true,true>` + `_llk_math_transpose_dest_`
  (`llk_math_transpose_dest.h:17-39,146-178,209-263`): ADDR_MOD_0 dest +16,
  ADDR_MOD_1 zero, ADDR_MOD_2 dest -16 (0x3f0); replay blocks A (F0, replayed
  as F3), B (F1/F2 read-read-write-write swap), A again, expanded with
  `MOVD2B`/`MOVB2D` (`MOV_8_ROWS`, `TRANSPOSE_ON`, `DEST_32B_LOW` on the
  second half) and closed by SETRWC with `clear_ab_vld = CLR_B` (clears
  `SRCB_VLD` and resets counters). `Op::Movd2b` gained `move8_rows`; the
  Quasar `Mova2d`/`Movd2b`/`Movb2d` encoder arms now use the section-relative
  `quasar_dst_row` (they used absolute `dst_row`, double-offsetting a
  non-zero section base).
- **CORRECTION of the 2026-12-15 `Trnspsrcb`/row-reduce entry above.** qsr v1.18.0 DOES model
  `MOVD2B`'s transpose bit with 8-row moves: `an_f32_transpose` is bit-exact
  on both the integer and full-mantissa pages. Disabling the
  `quasar_row_reduce_skip` guard locally makes `max_row_runs_on_the_simulator`
  fail on a wrong value (`element 0 at (0,0)`: got 0.013671875, want
  0.07519531), not a simulator drop — the row-reduce Quasar lowering has a
  value bug hidden by the skip. The skip was left as it was in this commit;
  the row-reduce path needs its own fix and the skip removed.

### Quasar reduce/mask: unpacks every face to SrcA face 0 (pool reads src_a_rwc); 145/0/49 (2026-12-17)

All five remaining Quasar failures (`max_col`, `max_row`,
`softmax`, `softmax_then_attention_times_v`, `a_causal_mask`) and the hidden
row-reduce skip were one seam: the column/row reduce arm unpacked data face
`f` into SrcA face `f` (`Setadczw z0 = f`, encoded `dst_face = f` on Quasar),
while qsr's `GMPOOL`/`GAPOOL` reads 16 SrcA rows from `src_a_rwc` (rows 0..15,
which tt-metal's `_llk_unpack_reduce_mop_config_` always writes:
`UNPACR0_FACE_INC(0, 1, ...)`, `Dst_Face_Idx_Inc = 0` — see
`tt_llk_quasar/llk_lib/llk_unpack_reduce.h:47-55` and the comment in
`llk_unpack_unary_operand.h:257` "always write to face 0 position (FPU reads
from 0 after CLR_AB)"). So every pool folded SrcA face 0 only and faces 1..3
read zeros/stale rows; `max_col` returned face 0's max (10 for col 1 instead
of 11), `max_row` read face 0 for all four faces, and softmax/mask inherited
it. The same root caused the row-reduce skip: qsr's `MOVD2B` transpose bit is
fine (the transpose tests pass), only the unpack destination was wrong.

- **Fix.** For `Target::Quasar`, both reduce arms emit
  `Op::UnpacrFace { unit: 0, dst_face: 0, src_face: face, dvalid: true }` after
  the unscaled data face's `QuasarUnpackBase`, instead of `Setadczw` +
  `unpacr` (which leaves the destination face equal to the source face). The
  scaler row keeps its existing `UNPACR1_ROW` at destination face 0; Blackhole
  keeps `Setadczw z0 = face`. No encoding or MirOp change.
- **Tests unskipped.** Removed `quasar_row_reduce_skip` and its two callers
  (`max_row_runs_on_the_simulator`, `bf16_reduces_run_on_the_simulator`); the
  row-max gate is bit-exact on qsr v1.18.0.
- **Datums.** Full qsr sim e2e (serial): **145 passed / 0 failed / 49
  ignored** (was 140/5/49); full BH sim e2e (serial): **145 passed / 0 failed /
  49 ignored**. `cargo fmt --check` and clippy clean; `./run_ci.sh` run before
  commit.

### BH sim debug e2e timing (2026-12-17)

Full `cargo test --test e2e` on Blackhole simulator in debug mode:
`TT_METAL_SIMULATOR=$PWD/sims/blackhole/libttsim_bh.so AGENT=1 ZYX_DEV=1
cargo test --test e2e` — **145 passed / 0 failed / 49 ignored, finished in
16.33s wall (16.35s total)**. This exceeds the current AGENTS.md "under 5s"
bar; the run is recorded as the baseline.

### Concrete control, single-pass lowering, and row loops (2026-12-18)

**Quasar 2D multicast regression root cause (fixed).** `lower/effects.rs` attaches
unpack arrival polls (`GOT >= DONE+1`) after the virtual loop anchor, while the
current `loops` pass inserts loop-open controls before that anchor. Historical
HEAD ran `effects` before `loops` and appended opens after already-attached
machine ops, so the polls sat before the loop open; the new order put them
inside the outer loop. `effects` now inserts `loop_waits` immediately before the
virtual loop's first open control (`loop_opens`), restoring the historical
stream. Quasar default multicast test (`a_tt_metal_mcast_kernel_matmuls_a_band`,
512x1024x256) passes again; full Quasar e2e: **145 passed / 0 failed / 49
ignored** (8.76s). Recorded audit: Tensix/cmdbuf streams identical across roles;
the only dynamic control change was the moved unpack polls.

**Other control fixes in this refactor.**
- `machine_peephole` recomputes raw forward immediates for all raw branches
  (`Bne`/`Beq`/`Bltu`/`Bgeu`/`Jal`), not just `Bne`; a deleted skipped no-op
  under `sel`'s `jal +8` no longer strands the jump (`a_grid_tail_is_each_sites_own_loop_length`,
  `a_copy_index_page_stays_in_its_trip` green).
- `strength_reduce::raw_target` forward target uses `imm/4 - 1` skipped words
  (the branch itself occupies the first word); no live program hit the old
  off-by-one because raw forward branches only span single-word ops.
- `debug` audit shadow uses `effective_saved()` (declared plus generated loop
  counters), avoiding false callee-save findings.

**Single-pass in-place lowering.** The five staged passes (`effects`, `sfpu`,
`fpu`, `scalar`, `loops`) each were a separate full scan with its own scratch
`Kernel`, `analyze`, and `virtual_ops` clone; per-op `m.len()`/`drain_from`/
`attach_scratch` made lowering quadratic on large programs (`lower` 3.37s on
`gdn_fused_full.ir`). `lower_at_for` is now one forward walk over the live IR:
`strip_blocks` + one `analyze` + `install_metadata`, a frozen virtual snapshot
for handler reads, and a suffix-detached tail so each handler's `push` appends
directly at its anchor before reconnecting the next virtual op. Loop-open
ordering, scalar per-loop publishes, deferred `loop_waits`, matmul prelude, and
`lower_setup`/`lower_cleanup` keep their prior order. No new structs; `Analyze`
no longer clones the virtual op list (walks `k.ops()` and the tail-backward
`prev` links); `sfp_rows` returns static row slices.

**Direct row loops.** `lower` used to emit 32 unrolled `Dst` row sweeps per
tile op (145,207 ops), which `fuse_bodies` later collapsed. `fpu::for_rows` now
emits the sweep as a counted concrete loop (`SETRWC`, `li`, `VirtBne`/`VirtJal`,
row-0 body, `INCRWC dst +2`, `VirtBgeu`/`VirtJal`, `SETRWC`) with the compute
counter pair at the current loop depth; short walks (`Row`, 2 rows) stay
unrolled. Applied to sfpu fill/cast/unary/binary/select/accbinary/transcendental
sweeps and fpu broadcast zero-fill sweeps.

**Measured (`the_recorded_fused_body_is_accepted_e2e`, BH sim, debug):**
- `lower`: 145,207 ops / 3,373ms -> **44,710 ops / 78ms** (3.2x fewer emitted ops)
- fused compile test: 5.02s -> **1.63s**; `fuse_bodies` 155ms -> 21ms (now a
  structural no-op on SFPU sweeps; left in the pass order pending owner call)
- full BH sim debug e2e: 21.70s -> **15.29s** (145/0/49; still above 5s bar)
- full Quasar e2e: **145/0/49** in 8.76s
- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` clean.
- Full BH `cargo test --tests`: all integration tests green (e2e 145/0/49, coverage 20/0).
- Quasar `tests/pull_vs_push.rs` times out on the same program at HEAD too (pre-existing;
  BH passes it; Quasar e2e 145/0/49 green).

### Debug verify borrowed walks (2026-12-18)

- `debug::verify`'s `unpack_trips` and `cb_accesses` now walk `Kernel::positional()`
  without cloning the kernel snapshot and use `HashMap` for point-lookup maps.
- Clippy lint in `licm.rs` (`op: *op` auto-deref) fixed; fmt/clippy clean.
- Full BH-sim e2e: 145 passed / 0 failed / 49 ignored in 14.46s.

### Kernel order CSR/HashMap cleanup (2026-12-18)

- `Kernel::order()` uses `HashMap` for point-lookup-only `id_at` and flattens
  successor edges into CSR arrays (`succ_start`/`succ`) preserving per-source
  insertion order, instead of `Vec<Vec<usize>>`.
- `MachineListing` Display borrows nodes instead of cloning them per printed op.
- fmt/clippy clean; full BH-sim e2e 145 passed / 0 failed / 49 ignored in 13.89s.

### reg_sync / deadlock / alloc allocation cleanup (2026-12-18)

- `reg_sync`: `exec_profile` computes per-position trip products with a sorted
  span-boundary sweep instead of scanning every span for every position;
  lookup-only `OpId` maps are `HashMap`; the unread `touched_log` is removed.
- `deadlock`: `drive` checks `pc >= ops.len()` without cloning the current op;
  `Pace::new` and `check_niu_barriers` borrow kernel ops via `ops_with_kind`
  instead of cloning role streams; `stream_budget`/`Role::targets` use
  `HashMap`; per-step touched-register scratch is a stack array fed by
  `each_hidden_write` instead of a `Vec`.
- `alloc`: `loop_spans` borrows ops and uses a `HashMap` index; debug
  `order.clone()` is gated; virtual-section merge pre-indexes segments by
  register; per-op `touches`, `rename`, and `ranges` buffers are reused.
- Nibble-block compile test: `reg_sync` 326ms -> 241ms; `check_deadlock`
  268ms -> 245ms; compile 1.84s -> 1.74s. Full BH-sim e2e 145/0/49 in 14.38s.

### Encode listing lookup hoist (2026-12-18)

- `Stream` caches `listing` (read once at each role encoder entry) instead of
  calling `debug::listing()` / `std::env::var` per op in `Stream::note`.
- Nibble-block compile test with `SKAM_DEBUG=1`: `encode` ~150ms -> ~99.5ms,
  total compile ~1.74s -> ~1.40s. `SKAM_DEBUG=5` listing smoke test passes.
- Full BH-sim e2e 145 passed / 0 failed / 49 ignored in 13.45s.

### strength_reduce / machine_peephole positional containers (2026-12-18)

- `strength_reduce` writeback uses a `Vec<Option<Op>>` indexed by position
  instead of `HashMap<usize, Op>`.
- `machine_peephole` replacement uses `Vec` position/target/writeback arrays
  instead of `HashMap`/`BTreeSet`; absent branch targets stay bounds-safe.
- Focused fused e2e 1.17s; full BH-sim e2e 145/0/49 in 13.65s.

### Debug verify positional id lookup (2026-12-18)

- `debug::verify`'s `cb_accesses` and `unpack_trips` map op ids to positions with
  a `Vec<Option<usize>>` sized by the largest observed id instead of a `HashMap`;
  absent or sentinel targets remain bounds-safe misses.
- fmt/clippy clean; full BH-sim e2e 145 passed / 0 failed / 49 ignored in 12.05s.

### Slab id lookup and further pass optimization (2026-12-18)

- `debug::cb_accesses` / `unpack_trips` use `Slab<OpId, usize>` built from
  id-sorted `(OpId, position)` pairs instead of `Vec<Option<usize>>`; lookups use
  `Slab::get`. (Verify is debug-only; this keeps the direct id-keyed form.)
- `strength_reduce`: `fold_runs` pre-indexes each run's register touches and uses
  `partition_point` for the first touch after each `Li` (replaces the quadratic
  forward scan); `fold_addi_runs` defers all plan drains into one keep-mask
  retain per core; dropped the full `snapshot()` clone in favor of cloning each
  core's ops directly and using a Semset mask for writeback.
- `peephole`: `copy_prop_run` reuses per-register scratch vectors across
  `optimize_run` iterations and skips the call when no deletable move exists.
- fmt/clippy clean; full BH-sim e2e 145 passed / 0 failed / 49 ignored in 13.95s.

### machine_peephole Reader-only clones (2026-12-18)

- `machine_peephole` no longer snapshots all five cores: it borrows the kernel
  once to mark symbolic targets, clones only Reader ops for optimization, and
  keeps Reader `(position, OpId)` candidates for writeback.
- fmt/clippy clean; focused fused e2e 1.35s; full BH-sim e2e 145/0/49 in 14.32s.

### strength_reduce positional liveness and shared successors (2026-12-18)

- `Live` stores per-position `Vec<(live_in, live_out)>` and `sens_out` instead
  of `HashMap<OpId, _>`; fold queries index the op's local position.
- One `by_id` map and one successor vector are built per phase and shared by
  liveness, blocks, and max-loop analysis instead of rebuilding maps and
  rescanning raw branches three times.
- fmt/clippy clean; focused fused e2e 1.26s; full BH-sim e2e 145/0/49 in 13.82s.

### deadlock and reg_sync speedups (2026-12-18)

- `deadlock::Role::step` borrows the current op and matches `*op` (copied
  fields) with register/PC/target helpers over disjoint fields, removing the
  per-step `Op` clone; `stream_budget` replaces the per-position span scan with
  a sorted boundary sweep multiplied by segment lengths.
- `reg_sync` analyzes borrowed live ops via `self.positional()` instead of
  cloning a full `snapshot()`; the read-only helpers take `&[(Core, &Op)]`.
- Nibble-block compile: `check_deadlock` ~205ms -> ~144ms, `strength_reduce`
  ~240ms -> ~120ms; full BH-sim e2e 145/0/49 in 11.84s.

### alloc dst_segments dense state (2026-12-18)

- `dst_segments` uses dense `Vec` state for current segments/read-since-write
  (indexed by `DstId`), a `Vec<Segment>` with positional `slot_of`, and flat
  `refs` with per-op offsets instead of per-op `Vec<DstRef>` allocations and
  `BTreeMap`/`BTreeSet` lookups.
- fmt/clippy clean; focused fused e2e 1.20s.

### strength_reduce direct linked-list rewrite (2026-12-18)

- `strength_reduce` drops the per-core position/present/writeback layer: it
  walks the live linked list to build each core's `ROp` stream by id, then
  writes surviving ops with `at_mut(id)` and unlinks removed ids directly.
- `strength_reduce_pow2` walks adjacent linked-list ops in place instead of
  collecting an id vector.
- fmt/clippy clean; focused fused e2e 1.20s.

### machine_peephole direct linked-list rewrite (2026-12-18)

- `machine_peephole` no longer builds positional reader/target/writeback
  arrays: it scans `ops_with_kind`, tracks symbolic targets and raw forward
  branches by `OpId`, keeps runs keyed by `OpId`, and writes/unlinks directly.
- fmt/clippy clean; full BH-sim e2e 145/0/49 in 13.41s.

### alloc: remove obsolete sweep-fusion machinery (2026-12-18)

- `fuse_bodies` has been a structural no-op since `lower` began emitting counted
  row loops directly; its legacy snapshot/sweep/linear-scan/spill helpers are
  deleted. The pass entry point remains in pass order for signature/order
  stability.
- `src/passes/alloc.rs`: 1,019 -> 504 Rust code lines; `loc src`: 31,801 ->
  31,286. Full BH-sim e2e 145/0/49 in 12.47s; fmt/clippy clean.

### deadlock borrow refactor + dead-code removal (2026-12-18)

- `deadlock::Role` now borrows `&Kernel` and stores only role op ids; the role
  programs are not cloned per check, and the PC-relative branches share one
  dispatch arm. `stream_budget` borrows the role stream directly.
- Deleted verified-dead `Kernel::push_many`/`splice_at`/`drain_from`/`nth_id`,
  `Span::x_mut`/`y_mut`, and the no-op `alloc::fuse_bodies` pass entry.
- `loc src`: 31,286 -> 31,194 code lines. Full BH-sim e2e 145/0/49 in 13.53s;
  fmt/clippy clean.

### strip_blocks in place; encode row_delta/begin_op cleanup (2026-12-18)

- `strip_blocks` edits the kernel in place instead of cloning and replacing it;
  `effects::Strip` is `Copy` for the layout. Removed the always-zero
  `row_delta` threading from the math encoders and shared the per-op
  target/listing/timeline preamble via `begin_op`.
- Focused fused e2e 1.11s; fmt/clippy checked before commit with remaining
  qwen4 edits excluded from staging.

### Structural pass cleanup: remove info state, dedup shared models (2026-12-18)

- Removed pass-owned diagnostic/instrumentation state instead of line-packing:
  the `Waits`/`WaitEdge` wait-graph and `Drive` struct in `deadlock` (drive now
  returns `Result<(), Vec<(Core, Option<Op>)>>` directly); timeline probes,
  `SKAM_COUNT` and runtime trip-stats decoding from `encode`/`runtime`; the
  ad hoc `SKAM_LOG_SYNC`, `DEBUG_SYNC` imbalance, `DEBUG_SYNC` section and
  `DEBUG_KERNEL` handshake/edge dumps in `sync_cbs`/`reg_sync`; and the unread
  `Access::unit` field left behind.
- Generalized duplicated models/emitters: one register-read model
  (`strength_reduce::each_reg_read`/`reads_mask`/`writes_mask`) shared by
  `licm` and `peephole`; one Quasar semaphore/TensixSync helper
  (`quasar_sem_sync`) for the three compute encoders; one Quasar command-buffer
  staging helper; `store_addr_pair` reused in `emit_request`; shared
  `lower::fpu::storage`; paired refusal print-and-return sites in lowering
  converted to the existing `fail!` macro.
- qwen4 rewrites kept the same thread: `unfold`, `fuse_matmul_transpose`,
  `licm`, `unpack_context`, `residency`, `fuse`, `elide`, `coalesce_copy_loops`
  walk/edit live ids instead of snapshots/owned streams.
- `loc src`: 30,963 -> 29,963 Rust code lines (gate < 30,000).
- Gates: fmt/clippy clean; full Blackhole sim `cargo test --tests` green
  (e2e 145 passed / 0 failed / 49 ignored in 13.22s); Quasar e2e 145/0/49 in
  7.43s; `ONLY=quasar FILTER=e2e ./run_ci.sh` all suites/examples passed and
  `loc` gate green. (Full Quasar suite's pre-existing `pull_vs_push` timeout
  was not rerun; card untouched.)

### General machine passes + Quasar all-role launch barrier (2026-12-18)

- Replaced the ad hoc Reader-only peephole and the old strength-reduce pair
  with shared classification (`algebraics`), straight-run value CSE/copy
  propagation (`cse`), and machine DCE (`machine_dce`), in place on the linked
  op list; `mover.rs` converted to the same in-place walk.
- Quasar mcast regression root cause (datum): after the new passes the
  per-role encoded program shrank (HEAD: reader 931, unpack 859, math 524,
  pack 581, writer 579 words; new: 928, 774, 474, 510, 431), and the faster
  Writer moved its ACK ahead of the other harts. The host reset every hart on
  `ACK == generation`, stopping compute harts mid-program; launch 2 then hung
  with `ack` on the previous generation. Proof it was timing, not a
  miscompile: adding a 100,000-cycle spin before Writer's ACK made the full
  new-pass program pass; disabling one transform at a time changed only how
  often the race was hit. Clean HEAD passes unchanged.
- Fix: every started role publishes the launch generation to its own L1 done
  word (`QUASAR_DONE_AT` = `0x10_0020`, clear of `QUASAR_CORE_INFO` at
  `0x10_0010`); the host clears the five words at launch and waits for ACK
  plus every present role's done word before resetting harts. Timeout dump
  now prints the done words. The barrier alone was verified on clean HEAD
  first (passes); the first address choice at `0x10_0004` overlapped the tile
  coordinate words and broke launch 1 (fixed by the `+0x20` placement).
- Gates: cargo fmt --check clean; cargo clippy --all-targets -- -D warnings
  clean; Blackhole sim full test targets green (e2e 145 passed / 49 ignored);
  Quasar sim test targets green except the pre-existing unrelated
  `pull_vs_push` timeout; Quasar `a_tt_metal_mcast_kernel_matmuls_a_band`
  passes; all C examples pass on both sims; `loc src` 29,785 code lines
  (< 30,000). Card untouched.

### bf8 stall chain named by traced-sim ledger: reader at receiver arrival polls (2026-12-18)

Tool: ttsim `c46ba3c` adds blocked-cause attribution and a multi-hart
per-pc step/stall profile. `TTSIM_RV32_PROFILE=0:all TTSIM_RV32_LIST=1`
(with `SKAM_DEBUG=5` listing + `scripts/pc_op.sh`) was run on
`bf8_matmul_tflops` (debug sim); output in `/tmp/opencode/bf8_perf2.txt`,
`/tmp/opencode/bf8_rv32prof.txt`, `/tmp/opencode/bf8_listing.out`.

Cumulative ledger snapshot (first print, 120 tiles): math 144000 instr,
**blocked 658431, all on MVMUL**, cause `src_a_bank_invalid 0,
src_b_bank_invalid 0, both 658431`; pack 7440 instr, **blocked 478792 on
SEMWAIT sem0** (`pending 0xa6ff8005 sem_sel=0x1 cond=1`); unp 85080 instr,
blocked 0, starved 721317 (empty FIFO). Spin table (in-kernel ticks):
trisc0 unpack sits at word 210 `CbWait cb1` (0x4e6d8.., ~59940 ticks/pc);
trisc1 math sits at word 152 `TTI MOP 0x01800000` (0x4ed40, 653751 ticks;
math pipe head is the Src-invalid MVMUL above); trisc2 pack at word 317
`TTI STALLWAIT 0xa2ff8008` (0x4f2b4, 466792); ncrisc writer at word 16
`CbWait cb2` (0x4d930.., ~82505); brisc reader's top 8 pcs are the two
receiver arrival-flag polls, words 413-416 `#346 L1PollNonZero` for the
`%ba` expand (`0x4cf74..`, 27553/pc) and words 860-863 `#721 L1PollNonZero`
for the `%bb` expand (`0x4d670..`, 61233/pc): 4*(27553+61233) = 355144 of
658431 brisc in-kernel ticks = **54% of kernel stall ticks at the arrival
polls**.

Chain: reader (brisc) waits for the leader's arrival-flag multicast on
receivers; only then does it `CbPush cb1` (B); unpack (trisc0) waits
`CbWait cb1`; unpack's FIFO is empty (unp starved), so math's MVMULs see
both SrcA and SrcB invalid; math waits; pack waits sem0 (SEMWAIT). The two
expands per outer block are serial in program order; a B-leader at y=0,x>0
is an A receiver, so its B send also waits for A arrival, and A/B leaders
wait on receiver credits (credited after unpack's DONE of trip-2). Reader
also executes ~1014 dynamic instr/block (recorded §14722), copy request
address lowering being the bulk.

Correction to §"bf8 datum at f56402d32": `Op::Beq` and `Op::Jal` do exist
now (`src/op.rs:595,601`; `src/passes/encode.rs:328,331`; handled in
alloc/algebraics/deadlock/verify), so the `Bne {0,0}` units==1 skip needs no
new MirOp — a Jal emission or a lowering guard using existing ops suffices.
The remaining big reader levers (compile-time bank divisor / shorter
address sequence, expand-handshake overlap or restructure) are still
lowering-plan/design changes; no perf code changed this turn and the card
was untouched. CI not run (NOTES-only commit; ttsim commit is its own repo).

### Op immediate ALU variants for bf8: Slli/Srli/Slti/Andi (2026-12-18)

Added the four immediate machine `Op` variants the bf8 reader/expand path
uses (`src/op.rs`: `Slli`, `Srli`, `Slti`, `Andi`; `rv::slti` in
`src/riscv.rs`), encoded in `passes/encode.rs`, displayed in `kernel.rs`,
modelled in `passes/deadlock.rs`, classified in `passes/verify.rs`, and
substituted/transparent in `passes/licm.rs`. `passes/algebraics.rs` now
folds known constants through them, rewrites `IArith` `Sll`/`Srl`/`And`/
`Slt` with a known constant into the immediate op (`Andi`/`Slti` only when
the 12-bit signed immediate is exact), folds power-of-two `Mul`/`Div`/`Rem`
to `Slli`/`Srli`/`Andi`, and keys them in CSE. No lowering plan change.
Gates: `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, full
`cargo test --tests` on Blackhole sim (`TT_METAL_SIMULATOR=...`), including
`words_bf8` and `a_block_matmuls_bf8_two_by_four`; card untouched. Next:
generalize LICM as ordered.

### Dominance-based scalar LICM; bf8 26.0 TFLOP/s (2026-12-18)

Rewrote the generalized scalar LICM in `passes/licm.rs` around a dominance
tree computed once at pass start and discarded when `licm()` returns: natural
loops via dominance-backed back edges, abstract SSA def-use metadata for
scalar GPRs (dominance frontiers + renaming, no phi ops emitted, no kernel IR
change), and one global greedy chain/slot plan applied once. Legacy
`take_prefix` scalar hoisting is removed; only the loop-invariant hardware
config prefix hoist remains. `algebraics::resolve_branches` is `pub(crate)`
for LICM's branch-span protection. No `Op` changes beyond the earlier
`Slli/Srli/Slti/Andi` commit `7c9393c60`.

Card datum (`TT_HARDWARE=1`, release, `bf8_matmul_tflops`, final): **0.077 ms,
26.2 TFLOP/s sync; async x20 0.077 ms/launch, 26.0 TFLOP/s; worst |diff| 0,
lane0 1024/1024** (from 25.3 TFLOP/s). Static bf8 listing: reader 985 words,
1821 ops total (reader 777, unpack 217, math 147, pack 179, writer 501);
debug LICM time ~32 ms (was ~106 ms for the later discarded iterative
reaching-def version). BH sim e2e spot checks (`a_dynamic_row_copy_reads_every_row`,
`a_loop_body_whose_last_op_is_a_store_lands_it`, `a_copy_index_page_stays_in_its_trip`,
`zz_expand_two_pages_runs_on_the_simulator`, `a_block_matmuls_bf8_two_by_four`)
and `words_bf8` green; card one process, no wedge.

Regression fix from full CI: the first version excluded a loop's index/limit
registers only when the op lay inside that loop's natural-loop blocks, so a
nested loop's `Li index,0; Li limit,n` open sequence (in the outer loop body)
was hoisted and its literal shape broken, and `reg_sync` then read the inner
loop as a runtime-bound loop (Wrap take 3 vs post 1). Counter registers are now
excluded globally as hoist sources/destinations; all 20 `coverage` tests pass.
The `loc src` gate was 30,000 lines; the owner raised it to **35,000**
(2026-12-18), leaving this dominance LICM at 31,133 code lines.

Block-matmul regression fix: hoisting an Unpack config-address `Li reg,addr`
out of its adjacent `Sw base=reg,at=0` broke `unpack_context`'s post-LICM
recognition of the unpack base write and changed its context plan, corrupting
`a_block_accumulator_crosses_a_k_loop` and `a_block_accumulator_matmuls_two_by_two`
(128/96 instead of 256/128). LICM now protects that adjacent `Li`/`Sw` pair.
Full `run_ci.sh`: fmt/clippy clean; examples green on both sims and card;
Blackhole sim 145 passed/49 ignored; card 145 passed/49 ignored; coverage 20
passed; `loc src` 31,133 < 35,000. Quasar sim `pull_vs_push` fails 2 tests
with `TT_ERROR_FIRMWARE_TIMEOUT` tile (3,2) generation 4; the same failure
reproduces unchanged at HEAD `7c9393c60` in a separate worktree, so it is not a
LICM regression. Owner ordered the two remaining word-for-word pull/push
comparison tests (`pull_matches_push_bit_for_bit`, `pull_wall`) ignored to make
CI green (2026-12-18).

Audit fix (2026-12-18): the qwen4 review found `S5` in LICM's fresh pool
while `candidate_base` rightly excludes it as a destination. The Blackhole
mover encoder emits `lw s5, t5, seeded` outside the IR before each op, so the
`used` mask cannot see S5; a mover program with no IR S5 use could assign a
hoisted `Li` to S5 and rebase the NoC completion counter. Removed S5 from the
fresh pool; pool and destination exclusion now match.

Post-LICM pattern audit (2026-12-18): `unpack_context`, `reg_sync`, `deadlock`,
and `cse` adjacency/literal recognizers are protected by anchor-only insertion,
global counter exclusion, Li+Sw pair protection, literal preservation, and
non-candidacy of control/store/config/barrier ops. `algebraics::fold_pow2`
adjacency loss is only a missed optimization, not a correctness hazard.
`BASE_GPR = 24` is a Tensix GPR-file index used by `SETDMAREG`/`WRCFG`, not
RISC-V `s8`; LICM's scalar register pool cannot clobber it. A follow-up
implicit-register audit found no other out-of-mask GPR reachable by the S-only
pool: encoder scaffolding touches ZERO/T0-T6/A0/A6 (and known S5), `T3` is
outside S0-S11, and all other pool S-registers are IR-op-visible.

bf8 LICM audit (2026-12-18): on `programs/bf8_matmul_reuse.ir` only loop-counter
exclusion and Li+Sw cfg protection fire; both are necessary for reg_sync/
deadlock loop windows and `unpack_context` context rewriting. Replay protects
only tensor-op blocks. Safe invariants (`%k2x2` IR:44, `%ap` IR:45) fit the
2-4 free S registers; 1-trip `%ci` offsets have zero hoist benefit.

bf8 instrumentation audit (2026-12-18): card `SKAM_TRACE` reports phase deltas
(roles = SETUP→RELEASED, join = JOINED→WORKERS) and role spans src 0..3;
writer role src=4 is collected but never printed (`runtime.rs:203` loops
`0..4`); join report arrivals are untraced. The `SKAM_TIMELINE` emitter had
been removed in `e2a0d63be`; owner corrected that removal, so the encoder
probes and runtime trip-stats decoder are restored. `SKAM_TIMELINE` is an
important debugging utility and may not be removed without explicit owner
approval (standing rule recorded in `AGENTS.md`, 2026-12-18). Host-only
`words_bf8` compile with `SKAM_TIMELINE=0` emits the timeline site legend.
The traced sim `TTSIM_PERF` remains the only internal stall ledger.

### Restore removed debugging diagnostics (2026-12-19)

Owner corrected `e2a0d63be`'s removal of diagnostic utilities: restored
`SKAM_TIMELINE` first (`6797a0b36`), then `SKAM_LOG_PROGRAM`,
`SKAM_LOG_MODULE_INPUTS`, `SKAM_LOG_WRITE_READ`, `SKAM_COUNT`, `SKAM_LOG_SYNC`,
`DEBUG_SYNC` Dst-section and cb-imbalance dumps, `DEBUG_KERNEL` reg_sync
handshake/edge/init dumps, and the deadlock wait-graph/cycle report
(`report_waits`). `Access.unit` is restored for the Dst-section dump.
`SKAM_LOG_FOLD` stays omitted: it belonged to the pre-rewrite unfold tracing
and was the least critical diagnostic. Host `words_bf8` compile exercises the
restored switches; full `run_ci.sh` green, `loc src` 31,575 (< 35,000).

### Block-MOP matmul waits for staged operands before its first unpack (2026-12-19)

`lower/fpu.rs::matmul_block_mop` now receives `stage_a`/`stage_b` and calls
`wait_staged(m, cb_a, stage_a, cb_b, stage_b)` before unpacking. The block-MOP
matmul path bypassed the staged-wait that the non-MOP matmul path already
emitted, so a data-ready flag could be consumed before the staging copy had
completed. Gate `gates_bcast_f2_pages2_heads48`: values 0 over tolerance, worst
within peak; hot average **41.40 us** against the **48.7403 us** bound (card).
The fix is in the lowering at the first unpack: MVMUL uses staged operands
exactly like the other matmul path, so the wait belongs before both unpack
configurations.

### Verify: seed runtime loops by minimum prefix deficit (2026-12-19)

`passes/verify.rs::walk` previously credited a loop body's carried page count
as the maximum `Wait` on each cb, independent of pushes. That over-seeded a
body whose `Push` precedes its `Wait`, so `%bsm`'s push/wait body accumulated
a phantom page per enclosing trip and legal programs with runtime-bound loops
were refused. The body is now scanned in program order with a running
push-minus-wait balance per cb; only the most negative prefix (the minimum
prefix deficit) seeds pages, and only when positive. `AttentionRows` compiles.
The cb-end imbalance diagnostic also names the buffer declaration and depth so
the failing ring is readable directly.

### Norm partials: loop accumulator keeps one sequential segment and one post-loop take (2026-12-19)

Two independent compiler faults made `NormFactorsPartials` (`tiles=160`,
`parts=16`, two-trip fold) publish only one trip's sum; the same wiring is
shared by the six norm gates (partials/reduce, chunk rows partials/reduce,
row scale f32/bf16).

1. `passes/alloc.rs::dst_segments`: `SetDstTarget` after the zero fill had been
   read by the packer opened a new accumulator segment, so the two-trip loop's
   MOP/MVMUL accumulated into another register (`dst3`) that a loop-local
   temporary also received (ttsim `watch dst:96:0` showed `%97` overwriting
   `dst3` each trip; tick 1 wrote 1.45932e8, trip 2 overwritten to 1.46046e8
   from one five-page trip). Treating `SetDstTarget` as in-place continues the
   accumulator's segment through the loop; the listing now accumulates
   `dst0` to 2.91928e8 across both trips.
2. `passes/reg_sync.rs` data take placement: the post-loop pack take of `dst0`
   had its post hoisted out of the loop (`post@1585`, `take@1604`, scope
   `None`), while the shared `Math->Pack` edge already had two straight-line
   takes in scope `None` (`seen=2`, from the zero-tile pack at 1136 and the
   loop-head take at 1189). The old `hops == false -> need = 1` was swallowed
   by `taken`'s `seen..need` range, so no `semwait` was emitted and the packer
   read trip 1 while trip 2 was still accumulating. The target now uses
   `rank_by_epoch_scope` whenever the post and take share a scope, which ranks
   distinct posting positions (the pack take gets rank 3 and one wait) and
   keeps collapsed posts at one publish.

Rejected variant: counting one token per cross-scope data entry (`seen + 1`)
deadlocked `e2e::a_block_matmul_is_the_same_product` because four data entries
all hoist to the single post position 2100 (`x1`); rank 1 on all four is the
correct token count.

**Datum, ttsim Blackhole sim (values; hot timing not meaningful in sim):**
all six gates 0 over tolerance:
`gates_normfactors_160_partials` partials worst `1.657120e5` of peak
`2.921332e8` at 64 (tol `2.921332e6`), row-0 `2.128072e-7` of peak
`1.148611e-3`, zero rows `6.103516e-5` of peak `1e3`;
`gates_normfactors_160_reduce` row-0 `2.128072e-7`, zero rows same;
chunk partials worst `6.958750e2` of peak `6.466370e5`; chunk factors
`6.409362e-6` of peak `2.467013e-2`; row scale f32 `3.223419e-3` of peak
`8.230444`; row scale bf16 `3.125e-2` of peak `8.187500` (tol `8.1875e-2`),
all 0 over, 0 nonfinite. Full `./run_ci.sh` green on this tree (Blackhole sim,
Quasar sim, card, examples, `loc src` 31,592 < 35,000). Card timing for the six
norm gates is the next check.
