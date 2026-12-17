// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Machine IR to Tensix instructions.
//!
//! One [`Op`] is one or two instructions: a lane-register load is one
//! `SFPLOAD`, a circular-buffer operation is `SEMWAIT`+`SEMGET` or a drain wait + `SEMPOST`, and a
//! [`Op::Repeat`] is a RISC-V loop around its body with one `INCRWC`
//! stepping `DstId` two rows per trip (tt-metal's runtime counter step,
//! `llk_math_eltwise_binary.h:297`).
//!
//! The unpacker and packer configuration is emitted here, whole, per unit: the
//! `ThreadConfig` entries, the `Config` words, the address counters and the
//! `UNPACR`/`PACR` itself. Nothing above this module names a descriptor, a
//! stride or a `DstId` address.

use crate::dtype::DType;
use crate::kernel::{Bcast, BinarySfpOp, CbId, Core, DstId, ElwOp, IOp, Kernel, Op, PackMask, Target, UnarySfpOp};
use crate::riscv::{self as rv, Asm, reg};
use crate::status::ttStatus;
use tt_isa::arch::Arch;
use tt_isa::arch::blackhole::Blackhole;
use tt_isa::arch::blackhole::backend::{self, Before, ConfigWords, ThreadConfigEntry, block, cond, wait_for_packer, wait_for_unpacker0};
use tt_isa::arch::blackhole::noc::niu::Niu;
use tt_isa::arch::blackhole::sync::{self, Semaphore};
use tt_isa::arch::quasar::issue;
use tt_isa::arch::quasar::mailbox as quasar_mailbox;
use tt_isa::arch::quasar::{Quasar, backend as qbackend, sfpu as qsfpu};
use tt_isa::cfg::blackhole::{alu, global, pack0, thcon, thread, unpack0, unpack1};
use tt_isa::cfg::quasar::{alu as qalu, global as qglobal, thcon as qthcon};
use tt_isa::isa::Instruction;
use tt_isa::isa::blackhole::{defs, encode};
use tt_isa::isa::quasar::encode as qencode;

/// The GPR the configuration program stages each word through.
pub const SCRATCH_GPR: u32 = 8;
/// `fence iorw, iorw`: the L0-data-cache invalidation every L1 poll needs
/// (`MemoryOrdering.md`, "L0 data cache"; tt-metal spells it
/// `invalidate_l1_cache`, `tt-1xx/cache.h:12-15`).
const FENCE: u32 = 0x0ff0_000f;
/// Bytes in one row of FP32 `DstId`: the packer's input `Ystride` per row.
pub const DST_ROW_BYTES: u32 = 16 * 4;

/// One entry of a role program: a Tensix instruction (emitted as `.ttinsn`) or
/// a RISC-V instruction (emitted as itself).
///
/// A role is RISC-V code with the Tensix words inline, so a program that has to
/// read a cb pointer or run a CB sync mixes the two in one stream.
#[derive(Debug, Clone, Copy)]
pub enum Elem {
    Tensix(Instruction),
    Riscv(u32),
}

/// A role's program under construction.
#[derive(Debug, Clone)]
pub struct Stream {
    pub(crate) elems: Vec<Elem>,
    /// The machine-kernel op each word came from, so a wrong word in a trace is
    /// read back as the op (and the lowering step) that emitted it. `u32::MAX`
    /// is scaffolding: the ABI bracket and a word no op covers.
    pub(crate) tags: Vec<u32>,
    /// The op being emitted now; every word appended takes it as its tag.
    cur_tag: u32,
    /// Each op's own rendering, by tag, when the listing is asked for: the
    /// encoded line then names the lowering step it came from without a
    /// separate MIR listing to look it up in.
    pub(crate) op_text: Vec<String>,
    /// The callee-saved registers this program uses: the loop counters from the
    /// third level on, and the mover's request temporaries. The executor calls
    /// a program as a function and keeps its own frame in that bank, so a
    /// program that uses any of them saves and restores them around its body,
    /// exactly as a compiled callee would.
    pub(crate) saved: Vec<u8>,
    /// Which role this stream is, for the `SKAM_TIMELINE` probe's source
    /// (`0` = no probes). Sites are numbered in emission order, so a dump's
    /// site number is read back against the compiler's legend line.
    probe_role: u8,
    /// Timeline sites emitted so far in this stream.
    probe_sites: u32,
    /// The stream is already the final rendered word sequence (from the
    /// word-lowering pass), so `rendered` must not add a second ABI bracket.
    complete: bool,
}

impl Default for Stream {
    fn default() -> Self {
        Stream {
            elems: Vec::new(),
            tags: Vec::new(),
            cur_tag: u32::MAX,
            op_text: Vec::new(),
            saved: Vec::new(),
            probe_role: 0,
            probe_sites: 0,
            complete: false,
        }
    }
}

impl Stream {
    /// Build a complete stream from already-rendered elements (the word pass).
    pub(super) fn from_elems(elems: Vec<Elem>) -> Stream {
        let n = elems.len();
        Stream { elems, tags: vec![u32::MAX; n], cur_tag: u32::MAX, op_text: Vec::new(), saved: Vec::new(), probe_role: 0, probe_sites: 0, complete: true }
    }

    /// Take the callee-saved pair from the third loop level on, so [`words`]
    /// brackets the program with the save and the restore.
    fn save_if_callee(&mut self, pair: (u8, u8), depth: usize) {
        if depth >= 2 {
            self.keep_callee(&[pair.0, pair.1]);
        }
    }

    /// Declare callee-saved registers the program's temporaries use, so the
    /// bracket saves and restores them.
    fn keep_callee(&mut self, regs: &[u8]) {
        for reg in regs {
            if !self.saved.contains(reg) {
                self.saved.push(*reg);
            }
        }
    }

    fn push(&mut self, instruction: Instruction) {
        self.elems.push(Elem::Tensix(instruction));
        self.tags.push(self.cur_tag);
    }

    fn extend(&mut self, instructions: impl IntoIterator<Item = Instruction>) {
        for instruction in instructions {
            self.push(instruction);
        }
    }

    /// Append one already-encoded RISC-V word.
    fn rv(&mut self, word: u32) {
        self.elems.push(Elem::Riscv(word));
        self.tags.push(self.cur_tag);
    }

    /// Remember what the op at `index` is, for the listing. Only read when
    /// `SKAM_DEBUG=5` asks, so a production launch pays a branch.
    fn note(&mut self, index: usize, op: &Op) {
        if !crate::passes::debug::listing() {
            return;
        }
        if self.op_text.len() <= index {
            self.op_text.push(format!("{op:?}"));
        }
    }

    /// The op the rendered word at `at` came from, if any. The rendered stream
    /// is the callee save, the ops, the restore and the return, so the ops
    /// start after the save.
    pub(crate) fn source(&self, at: usize) -> Option<u32> {
        let save = crate::riscv::callee_save(&self.saved).len();
        self.tags.get(at.checked_sub(save)?).copied().filter(|tag| *tag != u32::MAX)
    }

    /// Append an assembled RISC-V sequence.
    fn asm(&mut self, build: impl FnOnce(&mut Asm) -> Result<(), ttStatus>) -> Result<(), ttStatus> {
        let mut a = Asm::default();
        build(&mut a)?;
        for word in a.finish().map_err(|_| ttStatus::TT_ERROR_MOVER_PROGRAM)? {
            self.rv(word);
        }
        Ok(())
    }

    /// Words appended so far. One elem is one RISC-V word, Tensix or not, so a
    /// branch distance is a difference of these.
    fn len(&self) -> usize {
        self.elems.len()
    }

    /// Replace an already-appended word. Used to close a branch whose target
    /// is only known later (a loop's forward skip).
    fn patch(&mut self, at: usize, word: u32) {
        self.elems[at] = Elem::Riscv(word);
    }

    /// `li rd, value`: the same two words [`Asm::li`] emits.
    fn li(&mut self, rd: u8, value: u32) {
        let imm = value as i32;
        let hi = (imm.wrapping_add(0x800) >> 12) as u32;
        let lo = imm - (hi as i32) * 4096;
        self.rv(rv::lui(rd, hi & 0xf_ffff));
        self.rv(rv::addi(rd, rd, lo));
    }

    /// The program as the core executes it: the ABI bracket a third loop level
    /// needs, the ops, the closing restore and `ret`. One list, so the debug
    /// listing and the encoded words can never show different programs.
    pub(crate) fn rendered(&self) -> Vec<Elem> {
        if self.complete {
            return self.elems.clone();
        }
        let mut out = Vec::with_capacity(self.elems.len() + 8);
        // The save goes in front and the restore at the end, where every
        // forward skip already lands: branches were patched with relative
        // distances, so shifting the whole body stays correct.
        out.extend(crate::riscv::callee_save(&self.saved).into_iter().map(Elem::Riscv));
        out.extend_from_slice(&self.elems);
        out.extend(crate::riscv::callee_restore(&self.saved).into_iter().map(Elem::Riscv));
        out.push(Elem::Riscv(crate::riscv::ret()));
        out
    }

    /// The Tensix instructions in this program, in execution order, with the
    /// RISC-V around them dropped.
    fn tensix_words(&self) -> Vec<u32> {
        self.elems
            .iter()
            .filter_map(|elem| match elem {
                Elem::Tensix(instruction) => instruction.ttinsn_word(),
                Elem::Riscv(_) => None,
            })
            .collect()
    }

    /// Audit: a callee-saved register this program writes but never declared
    /// (so `rendered` does not save it) is clobbered for the firmware executor
    /// that called it as a function — the s9/s10 icache-constant loss that
    /// took a sim fault plus a card wedge to name. Report once per register
    /// at encode time; the listing's `#op` tag on the first write is the
    /// emitter to fix.
    fn audit_callee_saved(&self) {
        let mut reported: Vec<u8> = Vec::new();
        for (at, elem) in self.elems.iter().enumerate() {
            let Elem::Riscv(word) = elem else { continue };
            let opcode = word & 0x7f;
            if !matches!(opcode, 0x37 | 0x17 | 0x13 | 0x03 | 0x33 | 0x6f | 0x67) {
                continue;
            }
            let rd = ((word >> 7) & 31) as u8;
            let callee_saved = matches!(rd, 8 | 9 | 18..=27);
            if callee_saved && !self.saved.contains(&rd) && !reported.contains(&rd) {
                reported.push(rd);
                let tag = self.tags.get(at).copied().filter(|t| *t != u32::MAX);
                eprintln!(
                    "AUDIT encode: stream writes callee-saved x{rd} at word {at} (op {:?}) without saving it — the executor's frame loses that register across the call",
                    tag
                );
            }
        }
    }

    /// The encoded words, ending in `ret`. An empty program stays empty: it is
    /// not started, and a lone `ret` would make it look non-empty.
    fn words(&self) -> Result<Vec<u32>, ttStatus> {
        if !self.complete {
            self.audit_callee_saved();
        }
        if self.elems.is_empty() {
            return Ok(Vec::new());
        }
        self.rendered()
            .into_iter()
            .map(|elem| match elem {
                Elem::Tensix(i) => i.ttinsn_word().ok_or_else(|| {
                    let _ = i;
                    ttStatus::TT_ERROR_INSTRUCTION_NOT_INLINE
                }),
                Elem::Riscv(w) => Ok(w),
            })
            .collect()
    }
}

/// One open [`Op::Loop`]: the register that counts up from zero, the register
/// holding the limit, the word the zero-trip skip is patched into, and the word
/// the body starts at.
struct OpenLoop {
    index: u8,
    limit: u8,
    top: usize,
    skip: usize,
}

/// A loop's `(index, limit)` pair per nesting level, shared with the lowering so
/// the two can never disagree: the compute roles count in `t4`/`t5`, then
/// `a7`/`a1`, then `s0`/`s1`; the movers in `a1`/`a2`, `a3`/`a4`, `s0`/`s1`
/// (their `t5` is the NIU base).
use crate::lower::{COMPUTE_PAIRS, MOVER_PAIRS};

/// Open a loop: `reg = count; if reg == 0 goto end; top:`.
///
/// The skip's target is the end, which is not known until [`close_loop`], so
/// that one word is patched there. One caller-saved register per nesting level:
/// `T4` then `T5`. A deeper loop is a concrete future item, not a guess at a
/// register.
fn open_loop(out: &mut Stream, loops: &mut Vec<OpenLoop>, count: u32) -> Result<(), ttStatus> {
    open_loop_with(out, loops, count, &COMPUTE_PAIRS)
}

/// [`open_loop`] with an explicit counter set: the movers keep `t5` for their
/// NIU base, so their counters are `a1..a4`.
fn open_loop_with(out: &mut Stream, loops: &mut Vec<OpenLoop>, count: u32, pairs: &[(u8, u8)]) -> Result<(), ttStatus> {
    let depth = loops.len();
    let (index, limit) = *pairs.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
    out.save_if_callee((index, limit), depth);
    out.li(index, 0);
    out.li(limit, count);
    loop_head(out, loops, index, limit)
}

/// The loop-body nesting depth the `SKAM_TIMELINE` probe marks, if the
/// debugger asked for one. Unset means no probes; a value is the depth (0 is
/// the outermost loop of each role's program).
///
/// Probes are silicon-only: a store to the timestamper's command register is
/// an address `ttsim` does not model, and an unmodelled store is fatal there,
/// so [`Kernel::encode_both`] emits them only in the card variant. Each probe
/// is a timestamper event carrying its source (the role) and a site number (a
/// loop of the program), so a dump reads as a per-iteration timeline: the
/// deltas say which role is late and by how much, and the role spans alone
/// cannot (they say only that every role ran the whole kernel).
fn timeline_depth() -> Option<u32> {
    static ON: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SKAM_TIMELINE").ok().map(|v| v.trim().parse().unwrap_or(0)))
}

/// The timestamper's command register (`DebugTimestamper.md`): a store of
/// `token << 3` appends one 128-bit event stamped with the tile clock.
const TIMESTAMP_CMD: u32 = 0xFFB1_21FC;
/// The event number a timeline probe writes. Distinct from the firmware's
/// START/PUSHED/RETIRED (1..3), WOKE/ACKED (4..5), the mover's list events
/// (16..22) and the dispatcher's phase marks (source 5, 1..8).
pub(crate) const TIMELINE_EVENT: u32 = 32;
/// The synthetic source field a timeline probe carries, one per role. They sit
/// above the firmware's sources (threads 0..3, mover 3, dispatcher 5) so a dump
/// reads them apart from the launch's own events.
const TIMELINE_ROLE_READER: u8 = 6;
const TIMELINE_ROLE_UNPACK: u8 = 7;
const TIMELINE_ROLE_MATH: u8 = 8;
const TIMELINE_ROLE_PACK: u8 = 9;
const TIMELINE_ROLE_WRITER: u8 = 10;

/// Emit one timeline probe at the tail of the loop body that is closing: the
/// event names `role` and the site, the timestamper stamps the cycle. The two
/// registers it uses are saved and restored on the stack, so the probe holds
/// whatever the body left live (a debug tool never trades correctness for a
/// register guess).
fn timeline_probe(out: &mut Stream, loops: &[OpenLoop]) {
    let Some(depth) = timeline_depth() else {
        return;
    };
    if out.probe_role == 0 || loops.len() != depth as usize + 1 {
        return;
    }
    let role = out.probe_role;
    let site = out.probe_sites;
    out.probe_sites += 1;
    let token = tt_isa::arch::blackhole::mailbox::trace::token_with(u32::from(role), TIMELINE_EVENT, site);
    // The legend: a dump prints site numbers, and this line is what names one.
    eprintln!("[timeline] site {site}: {} loop at depth {depth} (token {token:#x})", timeline_role_name(role));
    out.rv(rv::addi(reg::SP, reg::SP, -16));
    out.rv(rv::sw(reg::A1, reg::SP, 0));
    out.rv(rv::sw(reg::A2, reg::SP, 4));
    out.li(reg::A1, TIMESTAMP_CMD);
    out.li(reg::A2, token << 3);
    out.rv(rv::sw(reg::A2, reg::A1, 0));
    out.rv(rv::lw(reg::A1, reg::SP, 0));
    out.rv(rv::lw(reg::A2, reg::SP, 4));
    out.rv(rv::addi(reg::SP, reg::SP, 16));
}

fn timeline_role_name(role: u8) -> &'static str {
    match role {
        6 => "reader",
        7 => "unpack",
        8 => "math",
        9 => "pack",
        10 => "writer",
        other => {
            let _ = other;
            "unknown"
        }
    }
}

/// Close a loop: `index = index + 1; if index < limit goto top; end:`, and the
/// zero-trip skip of [`open_loop`] patched to the end.
fn close_loop(out: &mut Stream, loops: &mut Vec<OpenLoop>) -> Result<(), ttStatus> {
    let loop_ = loops.pop().ok_or(ttStatus::TT_ERROR_ENDLOOP_MACHINE)?;
    out.rv(rv::addi(loop_.index, loop_.index, 1));
    let here = out.len();
    // Long edges: `bgeu` skips the `jal` back to `top` once the index reaches
    // the limit. The zero-trip skip's `jal` (the word after its `bne`) targets
    // the end.
    out.rv(rv::bgeu(loop_.index, loop_.limit, 8));
    out.rv(rv::jal(reg::ZERO, 0));
    let after = out.len();
    let back = ((loop_.top as i32) - (here as i32 + 1)) * 4;
    out.patch(here + 1, rv::jal(reg::ZERO, back));
    let forward = ((after as i32) - (loop_.skip as i32 + 1)) * 4;
    out.patch(loop_.skip + 1, rv::jal(reg::ZERO, forward));
    Ok(())
}

/// Open a loop whose limit is already in `reg` (a dynamic bound). Same shape as
/// [`open_loop`]; the limit arrives in a register instead of an immediate.
fn open_loop_reg(out: &mut Stream, loops: &mut Vec<OpenLoop>, reg: u8, pairs: &[(u8, u8)]) -> Result<(), ttStatus> {
    let depth = loops.len();
    let (index, limit) = *pairs.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
    out.save_if_callee((index, limit), depth);
    if reg != limit {
        out.rv(rv::addi(limit, reg, 0));
    }
    out.li(index, 0);
    loop_head(out, loops, index, limit)
}

/// The loop head both openers share: the zero-trip skip (whose `jal` is
/// patched at [`close_loop`]) and the recorded top. Both edges are long
/// branches: a body is not bounded by the +-4 KiB a B-type branch reaches
/// (`exp2`'s lane sequence is several KiB), so a conditional skips over a
/// `jal` that carries the displacement.
fn loop_head(out: &mut Stream, loops: &mut Vec<OpenLoop>, index: u8, limit: u8) -> Result<(), ttStatus> {
    let skip = out.len();
    out.rv(rv::bne(limit, reg::ZERO, 8));
    out.rv(rv::jal(reg::ZERO, 0));
    let top = out.len();
    loops.push(OpenLoop { index, limit, top, skip });
    Ok(())
}

/// Open a conditional body: `bne` skips the `jal` that jumps over the body,
/// so the body may be long. The skip's target is patched at [`close_if`].
fn open_if(out: &mut Stream, ifs: &mut Vec<usize>, cond: u8) -> Result<(), ttStatus> {
    // A branch-bound loop's limit register is callee-saved from depth 2 up,
    // and the IfNonZero form never passes through the Loop/LoopReg openers
    // that declare the save — declare it here, where the cond is consumed.
    if matches!(cond, 8 | 9 | 18..=27) {
        out.keep_callee(&[cond]);
    }
    out.rv(rv::bne(cond, reg::ZERO, 8));
    ifs.push(out.len());
    out.rv(rv::jal(reg::ZERO, 0));
    Ok(())
}

/// Close a conditional body: the skip's `jal` patched to here.
fn close_if(out: &mut Stream, ifs: &mut Vec<usize>) -> Result<(), ttStatus> {
    let at = ifs.pop().ok_or_else(|| crate::status::internal_bug("encode: an endif has no if"))?;
    let forward = ((out.len() as i32) - (at as i32)) * 4;
    out.patch(at, rv::jal(reg::ZERO, forward));
    Ok(())
}

/// Report a refusal the way every encoder does: the status's name and the
/// datum on stderr, then the error.
fn refuse(status: ttStatus, args: std::fmt::Arguments<'_>) -> ttStatus {
    eprintln!("libskamandros: {status}: {args}");
    status
}

/// Encode one integer-scratch op. Returns `false` when `op` is not one, so a
/// role encoder can fall through to its own instruction set.
///
/// These are the ops `lower` emits before a [`Op::LoopReg`] to compute a
/// bound that is not a literal: a launch argument (a scalar parameter's value),
/// this core's coordinate, or arithmetic over them. They are ordinary RISC-V,
/// the way a C kernel computes its loop bound.
///
/// `pairs` is the calling role's counter pairs: the counters a `LoopReg` opens
/// with are the role's own, so a mover's loop never lands in `t5` (its NIU
/// base) and a compute role's never lands in `a1`/`a2` unless it is the second
/// level.
fn encode_int(op: &Op, out: &mut Stream, loops: &mut Vec<OpenLoop>, pairs: &[(u8, u8)], core_info: u32) -> Result<bool, ttStatus> {
    match op.clone() {
        Op::Li { reg, value } => out.li(reg, value),
        Op::LoadArg { reg, arg } => out.rv(rv::lw(reg, reg::A0, arg)),
        Op::Lw { reg, base, at } => out.rv(rv::lw(reg, base, at)),
        // A register arithmetic step over a loaded word. tt-metal's blocking
        // store consumes its reload this way (`ckernel.h:213`):
        // `and x0, x0, raw` — any op that reads the load holds the pipeline.
        Op::Addi { d, s, imm } => out.rv(rv::addi(d, s, imm)),
        // A full fence: the `MOP_CFG` words must be visible to the expander
        // before the `MOP` that reads them reaches it (`tt-firmware`'s
        // `load_mop_config` is the nine stores and then its `publish()`).
        Op::Fence => out.rv(FENCE),
        // A word store. Plain RISC-V, so every role encodes it the same way;
        // the unpacker and packer programs used to refuse it only because no
        // program had asked them to store.
        Op::Sw { value, base, at } => out.rv(rv::sw(value, base, at)),
        // `SETC16`: one whole `ThreadConfig` word. Plain for every role, like
        // the store above; the unpacker's `CfgContextOffset` switch is one.
        Op::ThreadWord { addr, value } => out.push(backend::set_thread_entry(addr, value).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?),
        // A kernel semaphore written by the NoC: tt-metal's
        // `noc_semaphore_wait` / `noc_semaphore_wait_min`, whose every poll
        // invalidates the L0 data cache first (`dataflow_api.h:2114-2154`).
        // Plain RISC-V like the store above, so shared for the same reason:
        // an expand's arrival flag is polled by whatever core consumes the
        // page, which is not always the reader.
        Op::L1PollNonZero { base, reg } => {
            let top = out.len();
            out.rv(0x0ff0_000f);
            out.rv(rv::lw(reg, base, 0));
            // `reg = (reg == 0)`; loop while it is 1.
            out.rv(rv::sltiu(reg, reg, 1));
            let here = out.len();
            out.rv(rv::bne(reg, reg::ZERO, ((top as i32) - (here as i32)) * 4));
        }
        Op::L1PollBelow { base, reg, bound } => {
            let top = out.len();
            out.rv(0x0ff0_000f);
            out.rv(rv::lw(reg, base, 0));
            let here = out.len();
            out.rv(rv::bltu(reg, bound, ((top as i32) - (here as i32)) * 4));
        }
        Op::L1Post { at } => {
            // The address is a compile-time L1 word (`plan_cbs`), so no
            // register has to carry it across the program: load it here, set
            // the flag. The `TensixSync` immediately before this op is what
            // orders the engine work the flag announces.
            out.li(reg::T0, at);
            out.li(reg::T1, 1);
            out.rv(rv::sw(reg::T1, reg::T0, 0));
        }
        Op::L1WaitFree { at } => {
            // Wait until the consumer has taken the flag. Every poll flushes
            // the L0 data cache (`invalidate_l1_cache` is `fence` on
            // Blackhole): the word is written by another thread.
            out.li(reg::T0, at);
            let top = out.len();
            out.rv(FENCE);
            out.rv(rv::lw(reg::T1, reg::T0, 0));
            let here = out.len();
            out.rv(rv::bne(reg::T1, reg::ZERO, ((top as i32) - (here as i32)) * 4));
        }
        Op::L1Wait { at } => {
            // Wait for the producer's post, then take it (clear the flag),
            // exactly where `SEMWAIT`+`SEMGET` sat: before the consumer's next
            // access.
            out.li(reg::T0, at);
            let top = out.len();
            out.rv(FENCE);
            out.rv(rv::lw(reg::T1, reg::T0, 0));
            out.rv(rv::sltiu(reg::T1, reg::T1, 1));
            let here = out.len();
            out.rv(rv::bne(reg::T1, reg::ZERO, ((top as i32) - (here as i32)) * 4));
            out.li(reg::T1, 0);
            out.rv(rv::sw(reg::T1, reg::T0, 0));
        }
        Op::LoadCoord { reg, axis } => {
            out.li(reg, core_info + u32::from(axis) * 4);
            out.rv(rv::lw(reg, reg, 0));
        }
        Op::IArith { op, d, a, b } => match op {
            IOp::Add => out.rv(rv::add(d, a, b)),
            IOp::Sub => out.rv(rv::sub(d, a, b)),
            IOp::Mul => out.rv(rv::mul(d, a, b)),
            IOp::Mulh => out.rv(rv::mulh(d, a, b)),
            IOp::Mulhsu => out.rv(rv::mulhsu(d, a, b)),
            IOp::Mulhu => out.rv(rv::mulhu(d, a, b)),
            IOp::Div => out.rv(rv::div(d, a, b)),
            IOp::Divu => out.rv(rv::divu(d, a, b)),
            IOp::Rem => out.rv(rv::rem(d, a, b)),
            IOp::Remu => out.rv(rv::remu(d, a, b)),
            IOp::And => out.rv(rv::and(d, a, b)),
            IOp::Or => out.rv(rv::or(d, a, b)),
            IOp::Xor => out.rv(rv::xor(d, a, b)),
            IOp::Sll => out.rv(rv::sll(d, a, b)),
            IOp::Srl => out.rv(rv::srl(d, a, b)),
            IOp::Max => out.rv(rv::max(d, a, b)),
            IOp::Min => out.rv(rv::min(d, a, b)),
            IOp::Slt => out.rv(rv::slt(d, a, b)),
            // `eq`/`ne` are two words: the difference, then "is it zero" /
            // "is it not zero". A bool scalar is `1`/`0`, so no widening step.
            IOp::Eq => {
                out.rv(rv::xor(d, a, b));
                out.rv(rv::sltiu(d, d, 1));
            }
            IOp::Ne => {
                out.rv(rv::xor(d, a, b));
                out.rv(rv::sltu(d, reg::ZERO, d));
            }
        },
        Op::Cmov { cond, a, b, d } => {
            // `d` may alias either arm (`eval` passes `d == a`), so neither arm
            // may be written before it is read: branch over both.
            out.rv(rv::bne(cond, reg::ZERO, 12));
            out.rv(rv::addi(d, b, 0));
            out.rv(rv::jal(reg::ZERO, 8));
            out.rv(rv::addi(d, a, 0));
        }
        Op::LoopReg { reg } => open_loop_reg(out, loops, reg, pairs)?,
        _ => return Ok(false),
    }
    Ok(true)
}

/// The absolute `DstId` row an access names: the register's base plus the offset
/// inside it, plus a repeat's iteration offset.
fn dst_row(reg: DstId, at: u32, row_delta: u32) -> u32 {
    u32::from(reg) * DstId::ROWS + at + row_delta
}

/// One instruction stream per compute core.
#[derive(Debug, Clone, Default)]
pub struct Words {
    reader: Stream,
    t0: Stream,
    t1: Stream,
    t2: Stream,
    writer: Stream,
}

impl Words {
    /// The five encoded programs, in [`crate::kernel::Core`] order, for a debug
    /// listing: each keeps the tag that says whether a word is a Tensix
    /// instruction or RISC-V, which the raw words lose.
    pub(crate) fn programs(&self) -> [(&'static str, &Stream); 5] {
        [
            ("reader", &self.reader),
            ("unpack", &self.t0),
            ("math", &self.t1),
            ("pack", &self.t2),
            ("writer", &self.writer),
        ]
    }

    /// The five encoded programs, in [`crate::kernel::Core`] order.
    pub fn words(&self) -> Result<[Vec<u32>; 5], ttStatus> {
        Ok([self.reader.words()?, self.t0.words()?, self.t1.words()?, self.t2.words()?, self.writer.words()?])
    }

    /// The Tensix instructions of the five roles, in [`crate::kernel::Core`]
    /// order, with the surrounding RISC-V dropped.
    ///
    /// This is the stream another compiler's binary is compared against: the
    /// RISC-V scaffolding differs by calling convention and by which CRT is
    /// linked, while the Tensix instructions are the kernel.
    pub fn tensix(&self) -> [Vec<u32>; 5] {
        [
            self.reader.tensix_words(),
            self.t0.tensix_words(),
            self.t1.tensix_words(),
            self.t2.tensix_words(),
            self.writer.tensix_words(),
        ]
    }
}

/// Encode all five programs.
///
/// `tail` decides whether the unpacker's tile-descriptor words 2 and 3 are
/// written. They are zero for a tile this compiler stages (no blobs, no
/// explicit `W` dimension), and `ttsim` refuses a write of the all-zero tail,
/// so the card's variant is emitted separately ([`crate::module::Module::silicon_cores`]).
pub(crate) fn encode_both_high(m: &Kernel) -> Result<(Words, Words), ttStatus> {
    let mut sim = Words::default();
    encode_mover(m, Core::Reader, false, &mut sim.reader)?;
    encode_mover(m, Core::Writer, true, &mut sim.writer)?;
    let unpack_ops: Vec<Op> = m.stream(Core::Unpack).collect();
    encode_unpack(&unpack_ops, &mut sim.t0, m.dst_is_16_bit, m.core_info(), false)?;
    encode_math(&m.stream(Core::Math).collect::<Vec<_>>(), &mut sim.t1, m.dst_is_16_bit, m.core_info())?;
    encode_pack(&m.stream(Core::Pack).collect::<Vec<_>>(), &mut sim.t2, m.dst_is_16_bit, m.core_info())?;
    let mut card = Words { reader: sim.reader.clone(), writer: sim.writer.clone(), t0: Stream::default(), t1: sim.t1.clone(), t2: sim.t2.clone() };
    encode_unpack(&unpack_ops, &mut card.t0, m.dst_is_16_bit, m.core_info(), true)?;
    Ok((sim, card))
}

fn encode_of(m: &Kernel, tail: bool) -> Result<Words, ttStatus> {
    let mut out = Words::default();
    encode_mover(m, Core::Reader, false, &mut out.reader)?;
    encode_mover(m, Core::Writer, true, &mut out.writer)?;
    encode_unpack(&m.stream(Core::Unpack).collect::<Vec<_>>(), &mut out.t0, m.dst_is_16_bit, m.core_info(), tail)?;
    encode_math(&m.stream(Core::Math).collect::<Vec<_>>(), &mut out.t1, m.dst_is_16_bit, m.core_info())?;
    encode_pack(&m.stream(Core::Pack).collect::<Vec<_>>(), &mut out.t2, m.dst_is_16_bit, m.core_info())?;
    Ok(out)
}

/// One mover's program: its prologue, then the ops lower emitted for it.
///
/// The prologue is tt-metal's: `t5` = this NIU's base, `t3` = this tile's NOC
/// high word, `a6` = the CB interface table. The reader runs on RISCV B and the
/// writer on RISCV NC, and the two data movers use opposite NoCs
/// (`brisc_noc_id = 1 - ncrisc's`).
fn encode_mover(m: &Kernel, core: Core, outbound: bool, out: &mut Stream) -> Result<(), ttStatus> {
    let ops: Vec<Op> = m.stream(core).collect();
    if ops.is_empty() {
        return Ok(());
    }
    out.probe_role = if matches!(core, Core::Reader) {
        TIMELINE_ROLE_READER
    } else {
        TIMELINE_ROLE_WRITER
    };
    // The mover's request temporaries come from the callee-saved bank too (a
    // request that resolves its page through the launch's channel table needs
    // more registers than the caller-saved set has), so its run is bracketed.
    out.keep_callee(&[reg::S2, reg::S3, reg::S4]);
    // The copy's read plan (`RequestPlan`): page size and units per page in
    // `s10`/`s11`, held across the copy's requests.
    out.keep_callee(&[reg::S10, reg::S11]);
    match m.target {
        Target::Blackhole => {
            // Both movers keep a software count in `s5`: the reader its reads
            // (`noc_reads_num_issued`), the writer the acknowledgements its writes
            // expect (`noc_nonposted_writes_acked`).
            out.keep_callee(&[reg::S5]);
        }
        Target::Quasar => {}
    }
    let niu = if outbound { Niu::Noc1 } else { Niu::Noc0 };
    out.asm(|a| {
        match m.target {
            Target::Blackhole => {
                // `t5` is the initiator's register block, `t3` this tile's own NoC
                // word; a Quasar mover has neither, so it only reads its cb table.
                a.li(reg::T5, niu.base() as u32);
                a.word(rv::lw(reg::T3, reg::A0, crate::passes::mover::ARG_TILE as i32 * 4));
                // `s5` starts where this NIU's own completion counter stands: for
                // the reader `RD_RESP_RECEIVED` (tt-metal's
                // `noc_reads_num_issued`), for the writer `WR_ACK_RECEIVED`
                // (`noc_nonposted_writes_acked`), both seeded by
                // `noc_local_state_init`.
                let seeded = if outbound {
                    tt_isa::arch::blackhole::noc::niu::WR_ACK_RECEIVED
                } else {
                    tt_isa::arch::blackhole::noc::niu::RD_RESP_RECEIVED
                };
                a.word(rv::lw(reg::S5, reg::T5, seeded as i32));
            }
            Target::Quasar => {}
        }
        a.word(rv::lw(reg::A6, reg::A0, crate::passes::mover::ARG_IFACE as i32 * 4));
        Ok(())
    })?;
    // The fence-free control for the `NOC_CMD_CTRL` readback: `SKAM_NO_FENCE`
    // makes the two counter barriers encode exactly as they did before
    // `b2c559f`, so one test binary can run the same program with and without
    // the fence. Test-only: unset in every production launch.
    let fence = std::env::var_os("SKAM_NO_FENCE").is_none();
    let mut loops = Vec::new();
    // Each open `IfNonZero`'s unconditional skip word (`jal` to the end).
    let mut ifs: Vec<usize> = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        out.cur_tag = index as u32;
        out.note(index, op);
        if encode_int(op, out, &mut loops, &MOVER_PAIRS, m.core_info())? {
            continue;
        }
        match op.clone() {
            Op::Loop { count } => open_loop_with(out, &mut loops, count, &MOVER_PAIRS)?,
            Op::EndLoop => {
                timeline_probe(out, &loops);
                close_loop(out, &mut loops)?;
            }
            // A conditional body, opened the way a loop is ([`open_if`]).
            Op::IfNonZero { cond } => open_if(out, &mut ifs, cond)?,
            Op::EndIf => close_if(out, &mut ifs)?,
            // `bne a, b, imm`: the back edge of a spin (a `Lw` then this).
            // One instruction, so it is the hardware's, not a macro op; the
            // L1 polls' `fence`/`lw`/`bne` triples live in `encode_int`.
            Op::Bne { a, b, imm } => out.rv(rv::bne(a, b, imm)),
            // tt-metal's `ncrisc_noc_reads_flushed`: every read issued has
            // answered. The counter is cumulative from reset and `issued` was
            // seeded from it when the program started, so the comparison holds
            // whatever a previous launch left behind.
            Op::NiuReadsFlushed { received, issued } => {
                // `Counters.md:42-43`: after writing `NOC_CMD_CTRL`, read it
                // back before the first counter read, or the counter read may
                // be ordered before the issue and see a stale value.
                // `SKAM_NO_FENCE` is the control that omits it (see `fence`).
                if fence {
                    out.rv(rv::lw(reg::T4, reg::T5, tt_isa::arch::blackhole::noc::niu::initiator::CMD_CTRL as i32));
                }
                let top = out.len();
                out.rv(rv::lw(reg::T4, reg::T5, received));
                let here = out.len();
                out.rv(rv::bne(reg::T4, issued, ((top as i32) - (here as i32)) * 4));
            }
            // The writer's barrier: the ack count first (tt-metal's
            // `ncrisc_noc_nonposted_writes_flushed`), then this NIU's per-ID
            // level (the counter `firmware/src/lib.rs::drain` uses for the same
            // NC writes). A level is zero before its issue as well as after its
            // ack, so it is only trusted after it has been seen non-zero. Either
            // closing releases the page; `SKAM_NO_FENCE` omits the `CMD_CTRL`
            // read-back.
            Op::NiuWritesFlushed { acked, issued, outstanding } => {
                if fence {
                    out.rv(rv::lw(reg::T4, reg::T5, tt_isa::arch::blackhole::noc::niu::initiator::CMD_CTRL as i32));
                }
                let top = out.len();
                out.rv(rv::lw(reg::T4, reg::T5, acked));
                out.rv(rv::bne(reg::T4, issued, 8));
                let skip = out.len();
                out.rv(rv::jal(reg::ZERO, 0));
                out.rv(rv::lw(reg::T4, reg::T5, outstanding));
                out.rv(rv::andi(reg::T4, reg::T4, 0xFF));
                let seen = out.len();
                out.rv(rv::beq(reg::T4, reg::ZERO, ((top as i32) - (seen as i32)) * 4));
                let wait = out.len();
                out.rv(rv::lw(reg::T4, reg::T5, outstanding));
                out.rv(rv::andi(reg::T4, reg::T4, 0xFF));
                let here = out.len();
                out.rv(rv::bne(reg::T4, reg::ZERO, ((wait as i32) - (here as i32)) * 4));
                let done = out.len();
                out.patch(skip, rv::jal(reg::ZERO, ((done as i32) - (skip as i32)) * 4));
            }
            Op::Increment { reg } => out.rv(rv::addi(reg, reg, 1)),
            Op::Addi { d, s, imm } => out.rv(rv::addi(d, s, imm)),
            // A Quasar mover's NoC: the command buffer is written through RoCC
            // instructions, and the completion test is the overlay's own counter.
            // Buffer 2 is the simple command buffer (`OVERLAY_AT_CMD_BUF`): the
            // one atomics and inline transfers use, programmed through the
            // `scmdbuf_*` instruction family rather than a `cmdbuf_*` index
            // (`noc_cmd_buf_common.h` `noc_cmd_buf_wr_reg`, which dispatches
            // buffer 2 to `scmdbuf_wr_reg`).
            Op::CmdbufWrReg { buffer, register, value } => out.rv(if buffer == crate::quasar_mover::SIMPLE_BUFFER {
                issue::scmdbuf_wr_reg(register, value)
            } else {
                issue::cmdbuf_wr_reg(buffer, register, value)
            }),
            Op::CmdbufIssue { buffer } => out.rv(if buffer == crate::quasar_mover::SIMPLE_BUFFER {
                issue::scmdbuf_issue()
            } else {
                issue::cmdbuf_issue(buffer)
            }),
            Op::RoccPoll { write, reg } => {
                let top = out.len();
                out.rv(if write { issue::scmdbuf_wr_sent(reg) } else { issue::scmdbuf_tr_ack(reg) });
                let here = out.len();
                out.rv(rv::bne(reg, reg::ZERO, ((top as i32) - (here as i32)) * 4));
            }
            // The cb operations are ordinary ops of the machine kernel: the
            // lowering puts each one on the core that performs it. (The L1
            // polls live in `encode_int` for the same reason.)
            Op::CbReserve { cb, n } => out.asm(|a| {
                rv::cb::reserve_back(a, reg::A6, u32::from(cb.0), n, [reg::T0, reg::T1, reg::T2])?;
                Ok(())
            })?,
            Op::CbPush { cb, n } => out.asm(|a| {
                rv::cb::push_back(a, reg::A6, u32::from(cb.0), n, [reg::T0, reg::T1, reg::T2, reg::T6])?;
                Ok(())
            })?,
            Op::CbWait { cb, n } => out.asm(|a| {
                rv::cb::wait_front(a, reg::A6, u32::from(cb.0), n, [reg::T0, reg::T1, reg::T2])?;
                Ok(())
            })?,
            Op::CbPop { cb, n } => out.asm(|a| {
                rv::cb::pop_front(a, reg::A6, u32::from(cb.0), n, [reg::T0, reg::T1, reg::T2, reg::T6])?;
                Ok(())
            })?,
            other => {
                return Err(refuse(ttStatus::TT_ERROR_MOVER_PROGRAM, format_args!("the mover program has no encoding for {other:?}")));
            }
        }
    }
    if !loops.is_empty() {
        return Err(refuse(ttStatus::TT_ERROR_ENDLOOP_MACHINE, format_args!("the mover program ends with {} loop(s) still open", loops.len())));
    }
    if !ifs.is_empty() {
        return Err(crate::status::internal_bug("encode: a mover program ends inside an if"));
    }
    // The mover's callee-saved request slots may also carry hoisted loop
    // invariants. Declare any of them the body names so the ABI bracket saves
    // and restores them like the pre-existing request temporaries.
    let used_slots: Vec<u8> = [
        reg::S0,
        reg::S1,
        reg::S2,
        reg::S3,
        reg::S4,
        reg::S5,
        reg::S6,
        reg::S7,
        reg::S8,
        reg::S9,
        reg::S10,
        reg::S11,
    ]
    .into_iter()
    .filter(|r| {
        out.elems.iter().any(|e| match e {
            Elem::Riscv(w) => {
                let r = u32::from(*r);
                ((w >> 7) & 31) == r || ((w >> 15) & 31) == r || ((w >> 20) & 31) == r
            }
            _ => false,
        })
    })
    .collect();
    out.keep_callee(&used_slots);
    Ok(())
}

/// The setup program thread 0 pushes before the three roles are released: the
/// `SEMINIT`s for the semaphores the compute programs hand off through.
///
/// tt-metal does exactly this from the core that runs first: BRISC's
/// `device_setup` (`tt_llk_*/tests/helpers/include/boot.h`) calls
/// `t6_semaphore_init(sem, 0, 1)` for each semaphore and only then releases the
/// three TRISCs. Initialising from one core *before* the others start is what
/// makes it race-free; a `SEMINIT` issued by a role itself could reset a value
/// another role has already posted. The table is the machine IR's `Semset` ops,
/// which `reg_sync` derives with the semaphores: an edge that paces a loop starts with
/// one token per circular-buffer operation the body performs, every other edge at zero.
pub fn setup(sems: &[(u8, u8)], l1_sem_base: u32, l1_sem_init: &[u8]) -> Result<Vec<u32>, ttStatus> {
    let mut out: Vec<u32> = semaphore_init(sems)?
        .into_iter()
        .map(|i| {
            i.ttinsn_word().ok_or_else(|| {
                let _ = i;
                ttStatus::TT_ERROR_INSTRUCTION_NOT_INLINE
            })
        })
        .collect::<Result<_, _>>()?;
    // The L1 l1_semaphore's words are a run's own state, not a semaphore the Sync
    // Unit resets: seed them here, on the one hart that runs before the roles
    // are released, so the next launch starts from the same values this one
    // did.
    if !l1_sem_init.is_empty() {
        let mut a = Asm::default();
        for (i, value) in l1_sem_init.iter().enumerate() {
            a.li(reg::T0, l1_sem_base + 4 * u32::try_from(i).unwrap_or(0));
            a.li(reg::T1, u32::from(*value));
            a.word(rv::sw(reg::T1, reg::T0, 0));
        }
        out.extend(a.finish().map_err(|_| ttStatus::TT_ERROR_ENCODE)?);
    }
    // A program is RISC-V code ending in `ret` ("Role programs are
    // RISC-V code"); the setup run is called by T0's executor like any other.
    out.push(crate::riscv::ret());
    Ok(out)
}

/// `CoprocessorDoneCheck`: the RISC-side `tensix_sync`
/// (`ckernel.h:224-227`). A store to `PC_BUF_BASE + 4` (its value is
/// discarded), a load of the same word, and an ALU op that consumes the load.
/// The load's result is unspecified; the wait is the point: it holds this RISC
/// until the Tensix coprocessor has finished every instruction this thread
/// pushed (`BabyRISCV/ManualTTSync.md`, "`CoprocessorDoneCheck`"). A RISC store
/// cannot be ordered after the engine by a `STALLWAIT`, which only keeps later
/// Tensix instructions out (`cpack_common.h:615-618`).
/// `MOPExpanderDoneCheck`: the RISC-side `mop_sync` (`ckernel.h:238-241`).
/// The same store, reload and consuming op as [`encode_tensix_sync`], against
/// `pc_buf_base[2]`: the store blocks until this thread's MOP expander has no
/// `MOP` queued or in expansion, which is what lets the nine `MOP_CFG` words
/// that follow change (`BabyRISCV/ManualTTSync.md`;
/// `ckernel_template::program` opens with it, `ckernel_template.h:393`).
/// The done check's four words: a store to `done` (its value is discarded), a
/// load of the same word, and an ALU op that consumes the load. `tensix_sync`
/// and `mop_sync` are the same sequence against different `pc_buf_base`
/// addresses.
fn done_check(out: &mut Stream, done: u32) -> Result<(), ttStatus> {
    out.li(reg::T0, done);
    out.rv(rv::sw(reg::ZERO, reg::T0, 0));
    out.rv(rv::lw(reg::T1, reg::T0, 0));
    out.rv(rv::andi(reg::T1, reg::T1, 0));
    Ok(())
}

fn encode_mop_sync(out: &mut Stream) -> Result<(), ttStatus> {
    let done = match <Blackhole as Arch>::SPECIALS {
        tt_isa::arch::Specials::Blackhole(s) => s.mop_expander_done_check,
        tt_isa::arch::Specials::Quasar => {
            return Err(crate::status::internal_bug("encode: a MOP sync reached a Quasar machine kernel"));
        }
    };
    done_check(out, done as u32)
}

fn encode_tensix_sync(out: &mut Stream) -> Result<(), ttStatus> {
    let done = match <Blackhole as Arch>::SPECIALS {
        tt_isa::arch::Specials::Blackhole(s) => s.coprocessor_done_check,
        tt_isa::arch::Specials::Quasar => {
            return Err(crate::status::internal_bug("encode: a Tensix sync reached a Quasar machine kernel"));
        }
    };
    done_check(out, done as u32)
}

/// `SEMINIT` each semaphore in the machine IR's table. The `Max` is the Sync
/// Unit's for every edge: back-pressure comes from the `SemWaitFree` before each
/// post, not from a per-edge maximum.
fn semaphore_init(sems: &[(u8, u8)]) -> Result<Vec<Instruction>, ttStatus> {
    let mut out = Vec::new();
    for &(index, value) in sems {
        let sem = semaphore(index)?;
        let max = sync::MAX_VALUE;
        out.push(sync::init(sem, value, max).map_err(|_| {
            let _ = (index, value);
            ttStatus::TT_ERROR_SEMINIT
        })?);
    }
    Ok(out)
}

/// Announce, through `sem`, that every pipeline the condition mask selects has
/// drained: a `STALLWAIT` that holds every unit of this thread, then the
/// `SEMPOST`. tt-isa's `sync::post_after` is this for one unit; a role whose
/// producers are several (`SFPU` and `MATRIX`, unpacker 0 and 1) needs the
/// combined mask.
fn post_after_drained(drained: u32, sem: Semaphore) -> Result<[Instruction; 2], ttStatus> {
    Ok([
        backend::stallwait(Before::EVERYTHING.mask(), drained).map_err(|e| crate::status::internal_bug(format_args!("encode: stallwait: {e}")))?,
        sync::post(sem),
    ])
}

fn semaphore(index: u8) -> Result<Semaphore, ttStatus> {
    Semaphore::new(index).ok_or_else(|| {
        let _ = index;
        ttStatus::TT_ERROR_SEMAPHORE
    })
}

/// The RISC-V address of semaphore `index`'s `SemaphoreAccess` word: a load
/// reads its value, a store of an even value posts it and of an odd one gets
/// it (`tt-isa/src/tensix.rs`, "RISCV access to semaphores").
fn semaphore_access(index: u8) -> u64 {
    let base = match <Blackhole as Arch>::SPECIALS {
        tt_isa::arch::Specials::Blackhole(s) => s.semaphore_access,
        tt_isa::arch::Specials::Quasar => {
            unreachable!("a Quasar machine kernel has no Blackhole semaphore-access word")
        }
    };
    base + 4 * u64::from(index)
}

// ---------------------------------------------------------------------------
// The unpack core (T0)
// ---------------------------------------------------------------------------

/// The semaphore ops every Blackhole compute role encodes identically. Returns
/// `false` when `op` is not one, so a role encoder can fall through.
fn encode_sem(op: &Op, out: &mut Stream) -> Result<bool, ttStatus> {
    match op.clone() {
        Op::SemWait { sem, .. } => {
            out.extend(sync::take(semaphore(sem)?, Before::EVERYTHING));
        }
        Op::SemWaitNoGet { sem, .. } => {
            out.push(sync::wait_nonzero(semaphore(sem)?, Before::EVERYTHING));
        }
        Op::SemGet { sem } => {
            out.push(sync::get(semaphore(sem)?));
        }
        Op::SemWaitFree { sem } => {
            out.push(sync::wait_below_max(semaphore(sem)?, Before::EVERYTHING));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// The control ops the unpacker and the packer encode identically: the config
/// and MOP words, the engine drains and the syncs. Returns `false` when `op`
/// is not one, so a role encoder can fall through.
fn encode_ctrl(op: &Op, out: &mut Stream) -> Result<bool, ttStatus> {
    match op.clone() {
        Op::Wrcfg { input, cfg } => out.push(backend::write_word(u32::from(input), cfg).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?),
        Op::Stallwait { block, cond } => out.push(backend::stallwait(block, cond).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?),
        Op::Mop { template, count, mask_lo } => {
            out.push(backend::mop(u32::from(template), u32::from(count), u32::from(mask_lo)).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?)
        }
        Op::MopCfg { mask_hi } => out.push(backend::mop_cfg(u32::from(mask_hi)).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?),
        Op::RdCfg { gpr, cfg } => out.push(encode::rdcfg(u32::from(gpr), u32::from(cfg)).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?),
        Op::AddDmaReg { d, a, b } => out.push(encode::adddmareg(u32::from(d), u32::from(a), u32::from(b)).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?),
        Op::Replay { index, count, exec, load } => {
            out.push(encode::replay(u32::from(index), u32::from(count), u32::from(exec), u32::from(load)).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?)
        }
        Op::WaitUnpacker { unit } => {
            out.push(wait_for_unpacker0(Before::EVERYTHING).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?);
            if unit == 1 {
                out.push(tt_isa::arch::blackhole::backend::wait_for_unpacker1(Before::EVERYTHING).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?);
            }
        }
        Op::WaitPacker => out.push(wait_for_packer(Before::EVERYTHING).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?),
        Op::Nop => out.push(backend::nop()),
        Op::TensixSync => encode_tensix_sync(out)?,
        Op::MopSync => encode_mop_sync(out)?,
        _ => return Ok(false),
    }
    Ok(true)
}

/// `SETDMAREG`: stage a 32-bit GPR value into the `Config` bank's `NewValue`
/// half-register pair (`ResultHalfReg` is `target * 2 + high`), the word built
/// in registers and pushed through the instruction FIFO (`PushTensixInstruction`).
fn set_dma_reg(out: &mut Stream, value: u8, target: u8, high: bool) -> Result<(), ttStatus> {
    out.asm(|a| {
        if high {
            a.word(rv::srli(reg::T1, value, 16));
            a.word(rv::slli(reg::T1, reg::T1, 8));
        } else {
            a.word(rv::slli(reg::T1, value, 16));
            a.word(rv::srli(reg::T1, reg::T1, 16));
            a.word(rv::slli(reg::T1, reg::T1, 8));
        }
        a.li(reg::T2, SETDMAREG);
        a.word(rv::or(reg::T1, reg::T1, reg::T2));
        a.word(rv::ori(reg::T1, reg::T1, (u32::from(target) * 2) as i32 + i32::from(high as u8)));
        a.li(reg::T2, INSTRN_BUF);
        a.word(rv::sw(reg::T1, reg::T2, 0));
        Ok(())
    })
}

/// `ZEROSRC`'s word: the `-inf` pattern selector, the bank write mode and the
/// two clear bits, as the ISA field builder takes them.
fn zerosrc(zero_val: u32, write_mode: u32, bank_mask: u32, clear_src_b: u32, clear_src_a: u32) -> Result<Instruction, tt_isa::isa::EncodeError> {
    encode::Zerosrc::ZERO
        .negative_inf_src_a(zero_val)
        .single_bank_matrix_unit(write_mode)
        .both_banks(bank_mask)
        .clear_src_b(clear_src_b)
        .clear_src_a(clear_src_a)
        .encode()
}

/// What one unpacker's `Config` bank currently holds, so a repeated
/// [`Op::UnpackConfig`] costs nothing. A `Src` config depends only on the
/// format and the haloize transpose; a `DstId` config also carries the run, the
/// row it lands in, and the `ch1` face step, because the unpacker bakes all
/// three into that bank.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UnpackCfg {
    Src {
        dtype: DType,
        haloize: bool,
        add_dest_cntr: bool,
        ch1_z_stride: u32,
    },
    DstId {
        dtype: DType,
        elements: u32,
        row: u32,
        dst_is_16_bit: bool,
        add_dest_cntr: bool,
        ch1_z_stride: u32,
    },
}

/// What the next `UNPACR` is going to read and where it lands. The `SET*`
/// machine ops before it set these; [`Op::UnpackConfig`] writes the bank and
/// the descriptor, and the transfer reads them.
#[derive(Default)]
struct UnpackState {
    /// The `DstId` row an unpack with `to_src` clear lands in.
    dst_row: u32,
    /// Per unpacker (0 = `SrcA`, 1 = `SrcB`): the face `SETADCZW` chose and the
    /// element run `SETADCX` chose.
    face: [u32; 2],
    x0: [u32; 2],
    x1: [u32; 2],
    /// Per unpacker: the `Config` bank in effect.
    cfg: [Option<UnpackCfg>; 2],
    /// The `SRCA_SET_SetOvrdWithAddr` word as last written. It is its own
    /// runtime state, not part of an unpacker's config bank: a `DstId` unpack
    /// clears it, so a `Src` unpack that reuses a cached config still has to
    /// set it again. The prologue wrote it to zero (`thread_config`).
    override_set: Option<bool>,
}

fn encode_unpack(ops: &[Op], out: &mut Stream, dst_is_16_bit: bool, core_info: u32, tail: bool) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    out.probe_role = TIMELINE_ROLE_UNPACK;
    // The kernel startup zeroes both `Src` banks before the first unpack:
    // tt-metal's decoded trisc0 begins with `ttzerosrc 0,0,1,3`
    // (`compute_kernel_hw_startup`/`tile_regs_acquire`). It is the unpack
    // bank's first Tensix word in the reference, so it is emitted first here.
    out.push(zerosrc(0, 0, 1, 1, 1).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?);
    // tt-metal's unpacker startup, word for word from the decoded `trisc0`
    // (`/tmp/opencode/gt-row-sim/...trisc0.txt`, words 1..=6): both unpackers'
    // `XY` and `ZW` walkers, the ADC mutex pair, and cfg5/cfg41. The words are
    // shape-independent constants of `_llk_unpack_hw_configure_`, so they are
    // emitted as the reference encodes them.
    for (word, def) in [
        (0x4580_002du32, &tt_isa::isa::blackhole::defs::SETADCXY),
        (0x5180_003d, &tt_isa::isa::blackhole::defs::SETADCZW),
        (0x8000_0002, &tt_isa::isa::blackhole::defs::ATGETM),
        (0x8400_0002, &tt_isa::isa::blackhole::defs::ATRELM),
        (0xc814_0012, &tt_isa::isa::blackhole::defs::SETC16),
        (0xc8a4_0002, &tt_isa::isa::blackhole::defs::SETC16),
        (0x5180_003du32, &tt_isa::isa::blackhole::defs::SETADCZW),
    ] {
        out.push(tt_isa::isa::Instruction::new(word.rotate_right(2), def));
    }
    // No `ThreadConfig` entry and no `ALU_ACC_CTRL`: the reference's unpacker
    // writes neither here (`cfg5 = 4` above is its unpack-misc word); the ALU
    // accumulator setting is the math thread's.
    // Every role is called with `a0` = the launch arguments; word 2 is the CB
    // interface table (`tt-metal`'s `ARG_IFACE`).
    out.rv(rv::lw(reg::A6, reg::A0, crate::passes::mover::ARG_IFACE as i32 * 4));
    // A program whose every unpack config is a `Src` config never needs the
    // `SRCA_SET` toggle rewritten: the startup above sets it (`SETC16 5,4`,
    // the reference's word 5) and nothing clears it. tt-metal's
    // `_llk_unpack_hw_configure_` writes it once for exactly this reason, and
    // the reference stream has no later `SETC16` for it.
    let any_dst = ops.iter().any(|op| matches!(*op, Op::UnpackConfig { to_src: false, .. }));
    let mut state = UnpackState { override_set: Some(true), ..UnpackState::default() };
    let mut loops = Vec::new();
    let mut ifs: Vec<usize> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        out.cur_tag = i as u32;
        out.note(i, op);
        // The unpacker's config bank is runtime state and the cache below is
        // straight-line: at a loop head the previous execution is the loop's
        // own tail, not the instruction before it in the stream, so every
        // config in the body is rewritten on entry. A body that ends with a
        // `Src` unpack and starts with a `DstId` one is how this went wrong: the
        // second iteration's first `DstId` write was elided and
        // `SRCA_SET_SetOvrdWithAddr` stayed *set* under an unpack to `DstId`,
        // which ttsim refuses (`unpack_to_dst: SRCA_SET_SetOvrdWithAddr=1`)
        // and which the card reads as the wrong L1 address. The toggle is the
        // same runtime state, so it is forgotten with the bank.
        //
        // This sits before `encode_int` because that is what consumes
        // `LoopReg`: with the forget only in the `Loop` arm, every
        // run-time-bounded loop kept the stale bank and toggle, so a fold
        // whose body starts with a `DstId` unpack drifted from its second trip
        // on while the same body under a literal bound was exact.
        if matches!(*op, Op::Loop { .. } | Op::LoopReg { .. }) {
            state.cfg = [None, None];
            state.override_set = None;
        }
        if encode_int(op, out, &mut loops, &COMPUTE_PAIRS, core_info)? {
            continue;
        }
        if encode_sem(op, out)? || encode_ctrl(op, out)? {
            continue;
        }
        match op.clone() {
            Op::Loop { count } => open_loop(out, &mut loops, count)?,
            // A conditional body is a RISC-V `bne` over a `jal` that jumps
            // the body, exactly as the mover's encoder writes it.
            Op::IfNonZero { cond } => open_if(out, &mut ifs, cond)?,
            Op::EndIf => close_if(out, &mut ifs)?,
            Op::EndLoop => {
                // The loop may run zero times, so nothing its body configured
                // is in effect after it: the bank, the `Src` override and the
                // base address are all forgotten. A zero-trip loop whose body
                // configured `SrcB` and a peeled tail that reads `SrcB` right
                // after it is how this went wrong -- the tail's `UnpackConfig`
                // was elided and ttsim refused the `UNPACR` with
                // `is_uncompressed=0`.
                state.cfg = [None, None];
                state.override_set = None;
                timeline_probe(out, &loops);
                close_loop(out, &mut loops)?;
            }
            Op::Setdst { reg } => state.dst_row = u32::from(reg) * DstId::ROWS,
            Op::Setadcx { unit, first, count } | Op::SetadcxWord { unit, first, count } => {
                let word = matches!(*op, Op::SetadcxWord { .. });
                let kind = if word { "SetadcxWord" } else { "Setadcx" };
                if count == 0 {
                    return Err(refuse(ttStatus::TT_ERROR_UNPACK_ZERO_RANGE, format_args!("{kind} on unit {unit} has count 0")));
                }
                let u = usize::from(unit);
                state.x0[u] = first;
                state.x1[u] = first + count - 1;
                if word {
                    out.push(set_adc_x_unpack(unit, first, first + count - 1)?);
                }
            }
            Op::Setadczw { u0, u1, z0, z1, w0, w1 } => {
                let mut entry = encode::Setadczw::ZERO;
                if u0 {
                    entry = entry.u0(1);
                }
                if u1 {
                    entry = entry.u1(1);
                }
                if let Some(face) = z0 {
                    entry = entry.z0(1).z0_val(face);
                    if u0 {
                        state.face[0] = face;
                    }
                    if u1 {
                        state.face[1] = face;
                    }
                }
                if let Some(face) = z1 {
                    entry = entry.z1(1).z1_val(face);
                }
                if let Some(face) = w0 {
                    entry = entry.w0(1).w0_val(face);
                }
                if let Some(face) = w1 {
                    entry = entry.w1(1).w1_val(face);
                }
                out.push(entry.encode().map_err(|_| ttStatus::TT_ERROR_SETADCZW)?);
            }
            Op::UnpackConfig { unit, to_src, dtype, haloize, add_dest_cntr, ch1_z_stride } => {
                let u = usize::from(unit);
                let cfg = if to_src {
                    UnpackCfg::Src { dtype, haloize, add_dest_cntr, ch1_z_stride }
                } else {
                    // A `DstId` config bakes the page's element count and landing
                    // row into the descriptor, so both come from the `SETADCX`
                    // and `SETDST` in effect.
                    let elements =
                        state.x1[u].checked_sub(state.x0[u]).and_then(|span| span.checked_add(1)).filter(|elements| *elements != 0).ok_or_else(|| {
                            let _ = (unit, u);
                            ttStatus::TT_ERROR_UNPACK_ZERO_ELEMENTS
                        })?;
                    UnpackCfg::DstId { dtype, elements, row: state.dst_row, dst_is_16_bit, add_dest_cntr, ch1_z_stride }
                };
                // `SRCA_SET_SetOvrdWithAddr`: the Src path wants it set, the DstId
                // path clear, and the unpacker reads it at execution time, so a
                // role that does both toggles it here. ttsim refuses either
                // combination otherwise. The toggle is written whenever it is
                // not already what this config wants, even when the config
                // bank itself is cached: a `DstId` unpack between two `Src`
                // unpacks clears it, and the second `Src` unpack would
                // otherwise read a page through an override it never enabled.
                let toggled = any_dst && state.override_set != Some(to_src);
                if toggled {
                    // `SRCA_SET_SetOvrdWithAddr` is a `ThreadConfig` word and
                    // the hardware only takes it as `SETC16` (ttsim refuses a
                    // config-window store of word 5: `tensix_cfg_wr32: reg=5`).
                    out.push(thread_entry(thread::SRCA_SET_SetOvrdWithAddr, u16::from(to_src))?);
                    state.override_set = Some(to_src);
                }
                if state.cfg[u] == Some(cfg) {
                    // The toggle is a config-unit write and the unpacker reads
                    // it when the `UNPACR` executes, so it must land before the
                    // next unpack. When the bank is rewritten below, the stall
                    // after its program commits both writes; with a cached bank
                    // (`continue`) nothing else would, and the next `DstId`
                    // unpack then reads the page through the *previous*
                    // override: ttsim refuses it as
                    // `tensix_unpacr: unpack_to_dst: SRCA_SET_SetOvrdWithAddr=1`,
                    // and the card reads a stale L1 address (the per-trip drift
                    // of a fold whose `Src`-staged operand is followed by a
                    // `DstId` page read).
                    if toggled {
                        out.push(stallwait(block::UNPACKER | block::CONFIG, cond::CONFIG_BUSY)?);
                    }
                    continue;
                }
                let mut words = ConfigWords::new();
                match cfg {
                    UnpackCfg::Src { dtype, haloize, add_dest_cntr, ch1_z_stride } => {
                        src_unpack_config(&mut words, unit, dtype, haloize, add_dest_cntr, ch1_z_stride, tail)?
                    }
                    UnpackCfg::DstId { elements, row, add_dest_cntr, ch1_z_stride, .. } => {
                        unpack_config(&mut words, elements, row, dtype, dst_is_16_bit, add_dest_cntr, ch1_z_stride, tail)?
                    }
                }
                // Write the bank through `SETDMAREG`/`WRCFG`, the same
                // encoded configuration program the math and pack roles use.
                // A RISC-V store straight into the `Config` window is not
                // ordered against an `UNPACR` already queued in the Tensix
                // fifo: changing from a `Src` to a `DstId` config while the
                // previous `UNPACR` is still in flight overwrites its word
                // before it reads it (`unpack_to_dst` sees the next config).
                // The pushed `WRCFG` words sit in the same fifo as the
                // `UNPACR`s, so they land in program order.
                out.extend(config_program(&words)?);
                state.cfg[u] = Some(cfg);
                continue;
            }
            Op::SetDmaReg { value, target, high } => set_dma_reg(out, value, target, high)?,
            Op::Unpacr { unit, count, flip, addr_mode } => {
                if count == 0 {
                    return Err(refuse(ttStatus::TT_ERROR_UNPACK_ZERO_ELEMENTS, format_args!("Unpacr on unit {unit} has count 0")));
                }
                let u = usize::from(unit);
                state.x0[u] = 0;
                state.x1[u] = count - 1;
                out.push(set_adc_x_unpack(unit, state.x0[u], state.x1[u])?);
                // Always named: the address counters outlive the program, so a
                // face a previous kernel left behind would be read again.
                out.push(set_adc_z_unpack(unit, state.face[u])?);
                out.push(unpack_instruction(unit, flip, addr_mode)?);
            }
            Op::UnpacrWord { unit, flip, addr_mode } => out.push(unpack_instruction(unit, flip, addr_mode)?),
            Op::UnpacrNopSetDvalid { unit } => {
                if unit > 1 {
                    return Err(refuse(ttStatus::TT_ERROR_UNPACR, format_args!("UnpacrNopSetDvalid names unpacker {unit}, which is not 0 or 1")));
                }
                // tt-metal's `_llk_unpack_set_srcb_dummy_valid_`:
                // `TTI_UNPACR_NOP(unit, 0, 0, SET_DVALID, 0, 1, 0, 0, UNP_ZEROSRC)`.
                // tt-isa's `UNPACR_NOP_ZEROSRC_BH` carries the zero source and
                // `Stall_Clr_Cntrl` (its `WaitLikeUnpacr`), but not the
                // `Set_Dvalid` bit, which the measured SETDVALID profile sets
                // together with a clearing mode ttsim refuses. The word here is
                // the one tt-metal emits, and `tensix_decode_unpacr_nop` accepts
                // it (`unpack_pop=1`, `src_clr_val_ctrl=0`).
                let nop = encode::unpacr_nop_zerosrc(u32::from(unit), 1, 0, 0).map_err(|_| ttStatus::TT_ERROR_UNPACR)?;
                out.push(Instruction::new(nop.word() | (1 << 8), nop.def()));
            }
            Op::UnpacrFace { .. } => {
                // `UNPACR_FACE` is a Quasar instruction: Blackhole's `UNPACR`
                // has no face operands, so there is no word to emit here. The
                // lowering only emits it on the Quasar target; reaching this
                // arm is an internal bug, named.
                return Err(crate::status::internal_bug("encode: UnpacrFace reached the Blackhole unpacker program; `UNPACR_FACE` is Quasar-only"));
            }
            Op::CbWait { cb, n } => {
                // A circular-buffer operation can move a cb's pointer; the base words no longer
                // name the pages they were computed from.
                out.asm(|a| rv::cb::wait_front(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2]))?;
            }
            Op::CbPop { cb, n } => {
                // The page is only free once both unpackers have read it.
                out.push(wait_for_unpacker0(Before::EVERYTHING).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?);
                // A page the Matrix Unit read is released only once its own
                // unpacker has drained too.
                out.push(tt_isa::arch::blackhole::backend::wait_for_unpacker1(Before::EVERYTHING).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?);
                out.asm(|a| {
                    // `pop_front` is RISC-V `lw`/`sh`, which a pushed
                    // `STALLWAIT` does not hold back: without the coprocessor
                    // drain the page is acked while the `UNPACR` may still be
                    // reading it, and the producer refills it under the
                    // unpacker. The packer's push drains the same way.
                    rv::coprocessor_done(a);
                    rv::cb::pop_front(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2, reg::T6])
                })?;
            }
            Op::CbReserve { cb, n } => {
                // A circular-buffer operation can move a cb's pointer; the base words no longer
                // name the pages they were computed from. The unpacker is the
                // producer here: it evaluates a computed scalar itself and
                // publishes one page per trip (`stage_computed_scalar`).
                out.asm(|a| rv::cb::reserve_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2]))?;
            }
            Op::CbPush { cb, n } => {
                // The count this push publishes says the page is *readable*.
                // `PACR` only enqueues it: the packer retires it later, so the
                // push has to wait for the pipeline to drain first, exactly as
                // `SemPost` does below ("the data a post announces must have
                // *finished*, not merely been issued"). Without the drain a
                // consumer's `cb_wait_front` can pass on the count and its
                // `UNPACR` read the page before the packer wrote it, which is
                // a value that moves between runs.
                out.push(wait_for_packer(Before::EVERYTHING).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?);
                out.asm(|a| rv::cb::push_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2, reg::T6]))?;
            }
            Op::SemPost { sem } => {
                // The data a post announces must have *finished*, not merely
                // been issued: `SEMPOST` can run as soon as the Sync Unit sees
                // it, so the pipelines that write this role's operands drain
                // first (tt-isa's `post_after`; tt-metal's
                // `tile_regs_commit`'s `STALLWAIT(PACK, MATH)`). Both unpackers
                // write `Src` here, so both drain.
                out.extend(post_after_drained(cond::UNPACKER0_BUSY | cond::UNPACKER1_BUSY, semaphore(sem)?)?);
            }
            Op::SemPostBare { sem } => {
                // tt-metal's `semaphore_post` is a RISC store, not `SEMPOST`:
                // `pc_buf_base[PC_BUF_SEMAPHORE_BASE + sem] = 0`, "LSB clear →
                // SEMPOST: increment (cap at 15)" (`ckernel.h:268-277`). The
                // store is what makes the credit visible to the RISC spin
                // immediately, before the `UNPACR` it belongs to has executed.
                out.li(reg::T0, semaphore_access(sem) as u32);
                out.rv(rv::sw(reg::ZERO, reg::T0, 0));
            }
            Op::SemPollBelow { sem, bound } => {
                // tt-metal's `wait_for_next_context`: a RISC spin
                // `while (semaphore_read(sem) >= bound) {}`
                // (`cunpack_common.h:163-168`). `semaphore_read` is a plain
                // load of the semaphore's `SemaphoreAccess` word
                // (`tt-isa/src/tensix.rs`, "RISCV access to semaphores"); the
                // loop only touches `T0`, `T1` and `T2`.
                out.li(reg::T0, semaphore_access(sem) as u32);
                out.li(reg::T2, u32::from(bound));
                let top = out.len();
                out.rv(rv::lw(reg::T1, reg::T0, 0));
                let here = out.len();
                out.rv(rv::bgeu(reg::T1, reg::T2, ((top as i32) - (here as i32)) * 4));
            }
            other => {
                return Err(refuse(ttStatus::TT_ERROR_UNPACK_OP, format_args!("the unpacker program has no encoding for {other:?}")));
            }
        }
    }
    if !loops.is_empty() {
        return Err(refuse(ttStatus::TT_ERROR_ENDLOOP_MACHINE, format_args!("the unpacker program ends with {} loop(s) still open", loops.len())));
    }
    Ok(())
}

/// The Tensix GPR the cb base is staged through before its `WRCFG`. GPR *n*
/// is 16-bit halves `2n` and `2n + 1` (`SETDMAREG_Immediate.md`).
pub(crate) const BASE_GPR: u32 = 24;
/// `SETDMAREG`'s opcode, fixed bits and field positions (`SETDMAREG_Immediate`):
/// `(0x45 << 24) | (NewValue << 8) | ResultHalfReg`.
const SETDMAREG: u32 = 0x4500_0000;

/// The matrix thread's `DstId` base, `DEST_TARGET_REG_CFG_MATH_Offset`
/// (`THREAD_CFG1_REG_UNION`, bits 0..12; tt-metal's
/// `DEST_TARGET_REG_CFG_MATH_Offset_ADDR32`).
const DEST_TARGET_REG_CFG_MATH_OFFSET: u16 = 1;
/// `INSTRN_BUF_BASE`: the store target that pushes a Tensix instruction. RISC-V
/// T0/T1/T2 all push their own thread through this address
/// (`PushTensixInstruction.md`); a `.ttinsn` is the same store.
const INSTRN_BUF: u32 = Blackhole::INSTRN_BUF_BASE as u32;

/// `ALU_ACC_CTRL`: the `DstId` width the whole program is built for, written
/// before any unit runs. `Fp32_enabled` is the 32-bit bank; a bf16 kernel clears
/// it. The packer writes the same value with its own config, but the SFPU and
/// the Matrix Unit read it long before the first pack — and it outlives the
/// program, so every role sets it rather than inheriting it from whatever ran
/// before.
fn alu_acc_ctrl(out: &mut Stream, dst_is_16_bit: bool) -> Result<(), ttStatus> {
    let set = config_set;
    let mut words = ConfigWords::new();
    set(&mut words, alu::ALU_ACC_CTRL_Fp32_enabled, u32::from(!dst_is_16_bit))?;
    // `MVMUL.md`: the "keep SrcB denormals" mode must not be used.
    set(&mut words, alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0)?;
    // `_llk_math_hw_configure_`'s remaining invariants (`llk_math_common.h:33-76`):
    // no int8 math, SFPU width follows the destination, no Src format
    // overrides (base/implied formats rule until an unpacker programs them),
    // and DEST_ACCESS at its reset defaults (no absolute-tile ZEROACC, no
    // remap/swizzle). Config persists across launches, so a previous
    // program's parked bits must not survive into this one.
    set(&mut words, alu::ALU_ACC_CTRL_INT8_math_enabled, 0)?;
    set(&mut words, alu::ALU_ACC_CTRL_SFPU_Fp32_enabled, u32::from(!dst_is_16_bit))?;
    set(&mut words, alu::ALU_FORMAT_SPEC_REG_SrcA_override, 0)?;
    set(&mut words, alu::ALU_FORMAT_SPEC_REG_SrcA_val, 0)?;
    set(&mut words, alu::ALU_FORMAT_SPEC_REG_SrcB_override, 0)?;
    set(&mut words, alu::ALU_FORMAT_SPEC_REG_SrcB_val, 0)?;
    set(&mut words, global::DEST_ACCESS_CFG_zeroacc_absolute_tile_mode, 0)?;
    set(&mut words, global::DEST_ACCESS_CFG_remap_addrs, 0)?;
    set(&mut words, global::DEST_ACCESS_CFG_swizzle_32b, 0)?;
    out.extend(config_program(&words)?);
    Ok(())
}

/// `SETC16.md`: the first `ThreadConfig` writes any thread must make. Emitted
/// once per role program, before anything reads the configuration bank.
fn thread_config(out: &mut Stream) -> Result<(), ttStatus> {
    for (field, value) in [
        (thread::CFG_STATE_ID_StateID, 0),
        (thread::SRCA_SET_SetOvrdWithAddr, 0),
        (thread::UNPACK_MISC_CFG_CfgContextOffset_0, 0),
    ] {
        out.push(thread_entry(field, value)?);
    }
    Ok(())
}

fn thread_entry(field: tt_isa::cfg::ThreadConfigField, value: u16) -> Result<Instruction, ttStatus> {
    let entry = match ThreadConfigEntry::zeroed(field.addr32()).set(field, value) {
        Ok(entry) => entry,
        Err(_) => {
            return Err(crate::status::internal_bug(format_args!("encode: thread config value {value} does not fit {field:?}")));
        }
    };
    match entry.encode() {
        Ok(instruction) => Ok(instruction),
        Err(e) => Err(crate::status::internal_bug(format_args!("encode: a thread entry is not encodable: {e}"))),
    }
}

/// Place one `Config` word, reporting a value that does not fit its field.
fn config_set(words: &mut ConfigWords, field: tt_isa::cfg::ConfigField, value: u32) -> Result<(), ttStatus> {
    words.set(field, value).map(|_| ()).map_err(|e| crate::status::internal_bug(format_args!("encode: {e}")))
}

/// Stage one tile-descriptor word into the `Config` bank.
fn config_seed(words: &mut ConfigWords, at: u16, value: u32) -> Result<(), ttStatus> {
    words.seed(at, value).map(|_| ()).map_err(|e| crate::status::internal_bug(format_args!("encode: {e}")))
}

/// The instructions that write `words` into `Config`, sized to fit.
fn config_program(words: &ConfigWords) -> Result<Vec<Instruction>, ttStatus> {
    let mut buf = vec![tt_isa::arch::blackhole::sfpu::nop(); words.program_len()];
    let n = match words.program(SCRATCH_GPR, &mut buf) {
        Ok(n) => n,
        Err(e) => {
            return Err(crate::status::internal_bug(format_args!("encode: the config program does not fit its buffer: {e}")));
        }
    };
    buf.truncate(n);
    Ok(buf)
}

fn stallwait(block_mask: u32, condition: u32) -> Result<Instruction, ttStatus> {
    backend::stallwait(block_mask, condition).map_err(|e| {
        let _ = e;
        ttStatus::TT_ERROR_STALLWAIT
    })
}

/// The `SFPLOAD`/`SFPSTORE` lane format of one element: the conversion the lane
/// makes on the way in or out.
fn lane_format(dtype: DType) -> u32 {
    match dtype {
        DType::F32 | DType::Tf32 => tt_isa::arch::blackhole::sfpu::mod0_fmt::FP32,
        DType::I32 | DType::Bool => tt_isa::arch::blackhole::sfpu::mod0_fmt::INT32,
        DType::Bf16 => tt_isa::arch::blackhole::sfpu::mod0_fmt::BF16,
        DType::Bf8 | DType::Bf4 => {
            todo!("a packed element has no lane format: only the unpacker expands it")
        }
    }
}

/// The L1 format of one buffer element: a bf16 element is two bytes in L1, every
/// other element is carried as 32 opaque bits.
fn l1_format(dtype: DType) -> u32 {
    match dtype {
        DType::Bf16 => DATA_FORMAT_BF16,
        DType::Bf8 => DATA_FORMAT_BFP8_B,
        DType::Bf4 => DATA_FORMAT_BFP4_B,
        _ => DATA_FORMAT_FP32,
    }
}

/// The L1 format of a Quasar element.
///
/// An `i32` body keeps the hardware's integer format on Quasar: the packer's
/// `In_data_format` for an `Int32` buffer is `Int32`
/// (`data_format.cpp:277-279`, the `fp32_dest_acc_en` arm for a Quasar integer
/// format) and the unpacker's destination format is the source format
/// (`data_format.cpp:207-208`, `int_fpu_en`). The float formats are not
/// interchangeable with it: `MEASURED` on qsr, an `i32` tile carried through
/// `Float32` comes back with every NaN payload cleared (the `0x7F80_0001` and
/// `0xFFFF_FFFF` of the `bitor` test become the canonical `0x7FC0_0000` and
/// `0xFFC0_0000`), while the `Int32` descriptor round-trips the same bits.
fn quasar_l1_format(dtype: DType) -> u32 {
    match dtype {
        DType::I32 => DATA_FORMAT_INT32,
        _ => l1_format(dtype),
    }
}

/// The `DstId` bank's format for a value of `dtype`.
///
/// `_llk_math_srcAB_hw_configure_` turns the integer `DstId` on when the source
/// formats are Int32-compatible and the bank is 32-bit
/// (`llk_math_common.h:141-142`), and the packer then reads the bank in that
/// format (`data_format.cpp:277-279`).
fn quasar_dst_format(dtype: DType, dst_is_16_bit: bool) -> u32 {
    match dtype {
        DType::I32 => DATA_FORMAT_INT32,
        _ => dst_format(dst_is_16_bit),
    }
}

/// Whether the Quasar packer gasket converts `in_fmt` — the `DstId` bank format
/// the packer reads, programmed as `THCON_PACKER0_REG0_IN_DATA_FORMAT` — into
/// `out_fmt`, the L1 page format the buffer descriptor carries at pack time.
///
/// tt-llk quasar's `is_quasar_pack_reconfig_pair_supported`
/// (`tt_llk_quasar/common/inc/cpack_common.h:108-163`), the Quasar Packer
/// Format Conversions table (gasket outside TDMA): the input is programmed via
/// THCON and "the L1 output encoding stays in the buffer descriptor"
/// (`tt_llk_quasar/llk_lib/llk_pack_common.h:117-119`, the pair check at
/// :130-132). The codes are the Quasar LLK `DataFormat` enum
/// (`tt_metal/hw/inc/internal/tt-2xx/quasar/tensix_types.h:240-274`). This
/// encoder's `DATA_FORMAT_*` codes are the same values for the formats it
/// produces — `Float32` 0, `Tf32` 4, `Float16_b` 5, `Int32` 8 — and `Bfp8_b`/
/// `Bfp4_b` (6/7) have no Quasar entry, so they reach the `default` arm and are
/// refused, exactly as the gasket refuses them.
fn quasar_pack_gasket_converts(in_fmt: u32, out_fmt: u32) -> bool {
    // `is_quasar_pack_f16_src_l1_dst_supported` (cpack_common.h:70-90): the L1
    // outputs a Float16/Float16_b input converts to — Float16 1, MxInt8 2,
    // MxInt4 3, Float16_b 5, Fp8R 10, MxInt2 11, Fp8P 16, MxFp8R 18, MxFp6R 19,
    // MxFp8P 20, MxFp6P 21, MxFp4 22.
    let f16_l1 = matches!(out_fmt, 1 | 2 | 3 | 5 | 10 | 11 | 16 | 18 | 19 | 20 | 21 | 22);
    match in_fmt {
        // `Float32` 0 (`is_quasar_pack_f32_src_l1_dst_supported`, :93-96):
        // Float32, Tf32, or the f16 L1 set.
        DATA_FORMAT_FP32 => out_fmt == DATA_FORMAT_FP32 || out_fmt == DATA_FORMAT_TF32 || f16_l1,
        // `Float16` 1 / `Float16_b` 5: the f16 L1 set.
        1 | DATA_FORMAT_BF16 => f16_l1,
        // `Int32` 8: Int32, Int8 14, UInt8 17.
        DATA_FORMAT_INT32 => matches!(out_fmt, DATA_FORMAT_INT32 | 14 | 17),
        // `Int8` 14, `UInt8` 17, `UInt16` 130, `Int16` 9: identity only.
        9 | 14 | 17 | 130 => out_fmt == in_fmt,
        // Every other input — including `Bfp8_b` 6 and `Bfp4_b` 7, which have no
        // Quasar entry — the gasket converts nothing.
        _ => false,
    }
}

/// The `DstId` format of the whole kernel: the 16-bit bank is a bf16 element
/// (`DST_ACCUM_MODE`'s 16-bit half), the 32-bit bank is an opaque 32-bit one.
/// The unpacker's `Out_data_format`, the packer's `In_data_format` and the
/// packer's 16-bit read path all follow it.
fn dst_format(dst_is_16_bit: bool) -> u32 {
    if dst_is_16_bit { DATA_FORMAT_BF16 } else { DATA_FORMAT_FP32 }
}

/// The 4-bit `InDataFormat`/`OutDataFormat` codes, tt-metal's `DataFormat`:
/// `Float32` 0, `Float16` 1, `Tf32` 4, `BFloat16` 5, `Int32` 8.
///
/// `MEASURED` on ttsim rather than transcribed
/// (`metalium-rs/docs/learnings/ttsim-divergence.md` rows G and H): exactly
/// `(0, 0)`, `(0, 4)` and `(8, 8)` run to `DstId` out of the 256 pairs, and the
/// `Src` path separates 1 from 5 by the mantissa cut. The measurement agrees
/// with tt-metal's enum, which was not consulted to find it.
const DATA_FORMAT_FP32: u32 = 0;
const DATA_FORMAT_TF32: u32 = 4;
const DATA_FORMAT_BF16: u32 = 5;
/// `Bfp8_b`, tt-metal's 8-bit-exponent block float (`DataFormat::Bfp8_b = 6`).
/// The unpacker's `InDataFormat`/`OutDataFormat` are both this code point
/// (identity); the register it writes is `BF16`, or `TF32` when the `DstId` bank
/// is 32-bit (`tt_llk_blackhole/common/inc/cunpack_common.h`, the `Bfp8_b`
/// format-conversion arm: "ISA config: identity (InDataFormat ==
/// OutDataFormat). The actual register content is TF32 (when
/// fp32_dest_acc_en, SrcA/SrcB) or BF16 (otherwise)").
const DATA_FORMAT_BFP8_B: u32 = 6;
/// `DataFormat::Bfp4_b`: 4-bit sign-magnitude nibbles, no exponent section
/// (`bf4_repack_analysis.md`.6; tt-metal's `tile.cpp:141` sizes the rich
/// page `tile_hw/2 + 64`, the card form here is the 512-byte block with the
/// forced shared exponent 129 and descriptor bit 5 `NoBFPExpSection`).
const DATA_FORMAT_BFP4_B: u32 = 7;
const DATA_FORMAT_INT32: u32 = 8;

/// The unpacker's tile descriptor, tt-metal's `unpack_tile_descriptor_t`
/// (`tt_llk_wormhole_b0/common/inc/cunpack_common.h:22-53`): four words.
///
/// ```text
/// word 0  in_data_format:4  uncompressed:1  reserved:3  blobs_per_xy_plane:4
///         reserved:4  x_dim:16
/// word 1  y_dim:16  z_dim:16
/// word 2  w_dim:16  blobs_y_start_lo:16
/// word 3  blobs_y_start_hi:16  digest_type:8  digest_size:8
/// ```
///
/// A tile this compiler stages is uncompressed and carries no blobs, so only
/// the dims and the format are ever set.
fn tile_descriptor(in_data_format: u32, x_dim: u16, y_dim: u16, z_dim: u16) -> [u32; 4] {
    [
        in_data_format | (1 << 4) | (u32::from(x_dim) << 16),
        u32::from(y_dim) | (u32::from(z_dim) << 16),
        0,
        0,
    ]
}

/// The unpacker's `Config` for one unit: base, destination, X dimension, FP32
/// in and out. The base is `base/16 - 1` because L1 holds the element block with
/// no 16-byte tile header, while the unpacker adds one unconditionally.
fn unpack_config(
    words: &mut ConfigWords,
    elements: u32,
    dst_row: u32,
    dtype: DType,
    dst_is_16_bit: bool,
    add_dest_cntr: bool,
    ch1_z_stride: u32,
    tail: bool,
) -> Result<(), ttStatus> {
    if dtype.is_packed() {
        return Err(refuse(
            ttStatus::TT_ERROR_DATAPATH_DTYPE,
            format_args!("a {} page has no unpack-to-DstId arm; it is a Src operand the Matrix Unit reads", dtype.name()),
        ));
    }
    // `In_data_format` is the L1 element's own format; the `DstId` side is the
    // kernel's one width. The lane's format (`SFPLOAD`/`SFPSTORE`) is the third
    // choice and lives in the ops.
    let fmt = l1_format(dtype);
    let dst = dst_format(dst_is_16_bit);
    // tt-metal writes the unpacker config as a zeroed image
    // (`_llk_unpack_hw_configure_`, `cunpack_common.h:882-897`): seed the REG2
    // word so every field this path does not set (tileize, upsample, shift
    // contexts, force-shared-exp) reads zero on silicon too, where `Config`
    // survived the previous kernel. ttsim starts from zero and hid this.
    config_set(words, thcon::THCON_SEC0_REG7_Offset_address, 0)?;
    config_set(words, thcon::THCON_SEC0_REG7_Offset_cntx1_address, 0)?;
    config_set(words, thcon::THCON_SEC0_REG5_Tile_x_dim_cntx0, elements)?;
    config_set(words, thcon::THCON_SEC0_REG5_Tile_x_dim_cntx1, elements)?;
    config_set(words, thcon::THCON_SEC0_REG2_Out_data_format, dst)?;
    config_set(words, thcon::THCON_SEC0_REG2_Ovrd_data_format, 0)?;
    config_set(words, thcon::THCON_SEC0_REG2_Unpack_if_sel_cntx0, 1)?;
    config_set(words, thcon::THCON_SEC0_REG2_Unpack_if_sel_cntx1, 1)?;
    config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx0, 1)?;
    config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx1, 1)?;
    config_set(words, thcon::THCON_SEC0_REG2_Haloize_mode, 0)?;
    config_set(words, thcon::THCON_SEC0_REG2_Tileize_mode, 0)?;
    config_set(words, thcon::THCON_SEC0_REG2_Throttle_mode, 0)?;
    config_set(words, thcon::THCON_SEC0_REG2_Upsample_rate, 0)?;
    config_set(words, thcon::THCON_SEC0_REG2_Upsample_and_interleave, 0)?;
    config_set(words, thcon::THCON_SEC0_REG2_Shift_amount_cntx0, 0)?;
    config_set(words, thcon::THCON_SEC0_REG2_Force_shared_exp, 0)?;
    config_set(words, thcon::THCON_SEC0_REG5_Dest_cntx0_address, dst_address(dst_row))?;
    config_set(words, thcon::THCON_SEC0_REG5_Dest_cntx1_address, dst_address(dst_row))?;
    config_set(words, unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 0)?;
    // The `ch1` counter walks the DstId face: tt-metal's face-transposed
    // unpack-to-`DstId` MOP steps it once per `UNPACR` (`llk_unpack_A.h:118,132-140`),
    // and the base is the tile's own `Dest_cntx` row.
    config_set(words, unpack1::UNP0_ADDR_CTRL_ZW_REG_1_Zstride, ch1_z_stride)?;
    config_set(words, unpack0::UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr, u32::from(add_dest_cntr))?;
    let descriptor = tile_descriptor(fmt, elements as u16, 1, 0);
    // Words 0 and 1 always; 2 and 3 only when they carry something — or when
    // `tail` says the card is the target, which needs the whole four-word
    // descriptor written because `Config` survives the program that wrote it.
    // ttsim refuses a write of the all-zero tail, which is why the two
    // variants exist.
    for (i, word) in descriptor.iter().enumerate() {
        if i < 2 || *word != 0 || tail {
            config_seed(words, thcon::THCON_SEC0_REG0_TileDescriptor.addr32() + i as u16, *word)?;
        }
    }
    Ok(())
}

/// Configure unpacker `unit` to move a 32x32 tile's four 16x16 faces from L1
/// into `SrcA` (`unit` 0) or `SrcB` (`unit` 1), as the Matrix Unit reads them.
///
/// The `Src` side is not `DstId`: `Unpack_if_sel_cntx0` clear, no `SETADCX` run,
/// and the descriptor names four Z planes of one 16x16 face each. What comes
/// out of the unpacker is `TF32` for a `tf32` operand and `BF16` for a bf16
/// one; the Matrix Unit learns it from the implied format the handover sets,
/// not from `ALU_FORMAT_SPEC`.
///
/// There is no `f32` `Src` register: an `f32` operand must be named `tf32` in
/// the program, which `Kernel::check` enforces. One that reaches here anyway
/// is refused, not silently written as the `tf32` register.
fn src_unpack_config(
    words: &mut ConfigWords,
    unit: u8,
    dtype: DType,
    haloize: bool,
    add_dest_cntr: bool,
    ch1_z_stride: u32,
    tail: bool,
) -> Result<(), ttStatus> {
    let out = match dtype {
        DType::Bf16 => DATA_FORMAT_BF16,
        DType::Tf32 => DATA_FORMAT_TF32,
        // Identity: `Bfp8_b` in L1 and in the out-format field. The hardware
        // expands it to `BF16`/`TF32` in `Src` itself, which is why no SFPU
        // step is needed between the unpack and the Matrix Unit.
        DType::Bf8 => DATA_FORMAT_BFP8_B,
        DType::Bf4 => DATA_FORMAT_BFP4_B,
        _ => {
            let _ = dtype;
            return Err(refuse(ttStatus::TT_ERROR_DATAPATH_DTYPE, format_args!("a Src unpack of dtype {dtype:?}, which has no Src register format")));
        }
    };
    let haloize = u32::from(haloize);
    let add_dest_cntr = u32::from(add_dest_cntr);
    // `_llk_unpack_hw_configure_`'s tile descriptor
    // (`cunpack_common.h:855-879`): `in_data_format` is the L1 element's own
    // format, `uncompressed` is set, `x_dim` is 0 for unpacker 0 (its per
    // context `Tile_x_dim` below overrides it) and
    // `unpB_face_r_dim * FACE_C_DIM` for unpacker 1, `y_dim` is 1 and `z_dim`
    // the tile's four faces. The face pair is `16 x 16`, so the unpacker-1
    // width is 256; a descriptor that names the face row (16) and a `y_dim`
    // of 16 is not what the hardware walks, and the whole-tile `UNPACR` reads
    // by it.
    let face_dim = 16u32 * 16;
    let x_dim = if unit == 0 { 0 } else { face_dim };
    let mut descriptor = tile_descriptor(l1_format(dtype), x_dim as u16, 1, 4);
    if dtype == DType::Bf4 {
        descriptor[0] |= 1 << 5;
    }
    let span = match unit {
        0 => {
            // Zeroed REG2 image first, as in `unpack_config` above.
            config_set(words, thcon::THCON_SEC0_REG7_Offset_address, 0)?;
            config_set(words, thcon::THCON_SEC0_REG7_Offset_cntx1_address, 0)?;
            // The canonical word packs the face size into both halves
            // (`cunpack_common.h:916-919`: `face_dim | (face_dim << 16)`), the
            // per-context fields of the `Config` word here being those halves.
            config_set(words, thcon::THCON_SEC0_REG5_Tile_x_dim_cntx0, face_dim)?;
            config_set(words, thcon::THCON_SEC0_REG5_Tile_x_dim_cntx1, face_dim)?;
            config_set(words, thcon::THCON_SEC0_REG2_Out_data_format, out)?;
            // `config.f.throttle_mode = 2` (`cunpack_common.h:889`): the
            // unpacker's own throttle, always 2 in the reference.
            config_set(words, thcon::THCON_SEC0_REG2_Throttle_mode, 2)?;
            config_set(words, thcon::THCON_SEC0_REG2_Unpack_if_sel_cntx0, 0)?;
            config_set(words, thcon::THCON_SEC0_REG2_Unpack_if_sel_cntx1, 0)?;
            // `uncompress_cntx0_3 = 0xf`, `uncompress_cntx4_7 = 0xf`
            // (`cunpack_common.h:892-893`): all eight contexts read the page
            // uncompressed. Two bits are not enough -- the whole-tile walk
            // reads past the contexts the mask leaves enabled.
            for field in [
                thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx0,
                thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx1,
                thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx2,
                thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx3,
                thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx4,
                thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx5,
                thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx6,
                thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx7,
            ] {
                config_set(words, field, 1)?;
            }
            config_set(words, thcon::THCON_SEC0_REG2_Haloize_mode, haloize)?;
            if dtype == DType::Bf4 {
                config_set(words, thcon::THCON_SEC0_REG2_Force_shared_exp, 1)?;
                config_set(words, unpack0::UNP0_FORCED_SHARED_EXP_shared_exp, 129)?;
            }
            config_set(words, thcon::THCON_SEC0_REG5_Dest_cntx0_address, 64)?;
            config_set(words, thcon::THCON_SEC0_REG5_Dest_cntx1_address, 64)?;
            config_set(words, unpack0::UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr, add_dest_cntr)?;
            config_set(words, unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 0)?;
            config_set(words, unpack1::UNP0_ADDR_CTRL_ZW_REG_1_Zstride, ch1_z_stride)?;
            thcon::THCON_SEC0_REG0_TileDescriptor
        }
        _ => {
            // Unpacker 1 takes far fewer fields: no `Dest_cntx` term, no
            // `Tile_x_dim_cntx` (the descriptor carries the width), and its
            // `Offset_address` cannot be written (reset zero).
            // Zeroed REG2 image first, as above: fields this arm does not set
            // (Unpack_if_sel per context, tileize, upsample, shift, force-
            // shared-exp) must read zero, not the previous kernel's values.
            config_set(words, thcon::THCON_SEC1_REG2_Out_data_format, out)?;
            config_set(words, thcon::THCON_SEC1_REG2_Throttle_mode, 2)?;
            for field in [
                thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx0,
                thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx1,
                thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx2,
                thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx3,
                thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx4,
                thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx5,
                thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx6,
                thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx7,
            ] {
                config_set(words, field, 1)?;
            }
            config_set(words, thcon::THCON_SEC1_REG2_Haloize_mode, haloize)?;
            if dtype == DType::Bf4 {
                config_set(words, thcon::THCON_SEC1_REG2_Force_shared_exp, 1)?;
                config_set(words, unpack1::UNP1_FORCED_SHARED_EXP_shared_exp, 129)?;
            }
            if add_dest_cntr != 0 {
                config_set(words, unpack1::UNP1_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr, add_dest_cntr)?;
            }
            config_set(words, unpack1::UNP1_ADDR_CTRL_ZW_REG_1_Zstride, ch1_z_stride)?;
            thcon::THCON_SEC1_REG0_TileDescriptor
        }
    };
    // As `unpack_config`: the card needs words 2 and 3 written even when they
    // are zero, because `Config` outlives the program; ttsim refuses that write.
    for (i, word) in descriptor.iter().enumerate() {
        if *word != 0 || tail {
            config_seed(words, span.addr32() + i as u16, *word)?;
        }
    }
    Ok(())
}

/// `SETRWC`'s word, for a MOP end op.
pub(crate) fn setrwc_word(src_a: u32, src_b: u32, dst: u32, flip_src_a: bool, flip_src_b: bool) -> Result<u32, ttStatus> {
    encode::Setrwc::ZERO
        .src_a(1)
        .src_a_val(src_a)
        .src_b(1)
        .src_b_val(src_b)
        .dst(1)
        .dst_val(dst)
        .fidelity(1)
        .flip_src_a(u32::from(flip_src_a))
        .flip_src_b(u32::from(flip_src_b))
        .dst_cr(0)
        .encode()
        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)
        .map(|i| i.word())
}

/// The nine words `ckernel_template::program` stores at `TENSIX_MOP_CFG_BASE`
/// (`ckernel_template.h:352-364`): outer loop, inner loop, start op, the two
/// end ops, the two loop ops, and the two last-inner/last-outer ops. The
/// destination-independent template has a single outer iteration, the fidelity
/// passes as its inner count, and the replay buffer as both loop ops.
pub(crate) const fn mop_template_words(inner: u32, end0: u32, replay: u32) -> [u32; 9] {
    // `ckernel_template`'s single-loop constructor (`ckernel_template.h:277-288`):
    // `loop_op0` is the loop op and `loop_op1` is a `NOP`, which is what keeps
    // the inner count `inner` — a non-`NOP` `loop_op1` is the *alternating*
    // form, where the expander doubles the count. Both last-op slots hold the
    // loop op, so a one-iteration outer loop ends on the same replay.
    [1, inner, NOP_WORD, end0, NOP_WORD, replay, NOP_WORD, replay, replay]
}

/// Template 0's nine `MOP_CFG` words, as `ckernel_unpack_template::program()`
/// writes them (`ckernel_template.h:389-403`): word 0 is left alone (the `MOP`
/// instruction carries the count), word 1 is `unpackB | halo << 1`, then the
/// `B`, `A0`..`A3`, `skipA` and `skipB` slots. The `B` and `A1`..`A3` slots are
/// literal zero when the template does not use them — the expander never
/// fetches a slot whose enable bit is clear.
pub(crate) const fn unpack_template_words(a0: u32, skip_a: u32) -> [u32; 9] {
    [0, 0, 0, a0, 0, 0, 0, skip_a, 0]
}

/// `REPLAY`'s word: record the instructions that follow into the buffer at
/// `index` (`load`), or execute that range (`exec`).
pub(crate) fn replay_word(index: u32, count: u32, exec: bool, load: bool) -> Result<u32, ttStatus> {
    encode::replay(index, count, u32::from(exec), u32::from(load)).map(|i| i.word()).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)
}

/// A `NOP`'s word, for the template slots that do nothing: `TT_OP_NOP`
/// (`0x02`, `ckernel_ops.h:376`; `defs::NOP` in tt-isa) with its reserved
/// bits clear. `0x0030_0000` is *not* a `NOP` — its opcode is `0x00`, which
/// the frontend cannot decode, so a start slot holding it wedges the tile.
pub(crate) const NOP_WORD: u32 = 0x0200_0000;

/// The `REG5_Dest_cntx0_address` that lands an unpack's first element in `DstId`
/// row `row`: `DstId` row is `OutAddr / 16 - 4`.
pub const fn dst_address(row: u32) -> u32 {
    (row + 4) * 16
}

fn set_adc_x_unpack(unit: u8, first: u32, last: u32) -> Result<Instruction, ttStatus> {
    let base = encode::Setadcxx::ZERO;
    let base = match unit {
        0 => base.u0(1),
        1 => base.u1(1),
        _ => return Err(refuse(ttStatus::TT_ERROR_SETADCXX, format_args!("Setadcx names unpacker {unit}, which is not 0 or 1"))),
    };
    base.x0_val(first).x1_val(last).encode().map_err(|_| ttStatus::TT_ERROR_SETADCXX)
}

fn set_adc_z_unpack(unit: u8, face: u32) -> Result<Instruction, ttStatus> {
    let base = encode::Setadczw::ZERO;
    let base = match unit {
        0 => base.u0(1),
        1 => base.u1(1),
        _ => {
            return Err(refuse(ttStatus::TT_ERROR_SETADCZW, format_args!("Setadczw names unpacker {unit}, which is not 0 or 1")));
        }
    };
    base.z0(1).z0_val(face).encode().map_err(|_| ttStatus::TT_ERROR_SETADCZW)
}

/// `UNPACR` into `DstId` (unit 0, no `flip`) or into `SrcA`/`SrcB` (`flip` hands
/// the bank to the Matrix Unit).
fn unpack_instruction(unit: u8, flip: bool, addr_mode: u8) -> Result<Instruction, ttStatus> {
    // Bit 0 is undocumented and ttsim refuses the instruction without it.
    let base = encode::UnpacrRegular::ZERO
        .which_unpacker(u32::from(unit))
        .multi_context_mode(1)
        .flip_src(u32::from(flip))
        .ch0_z_inc(u32::from(addr_mode & 3))
        .ch0_y_inc(u32::from((addr_mode >> 2) & 3))
        .ch1_z_inc(u32::from((addr_mode >> 4) & 3))
        .ch1_y_inc(u32::from((addr_mode >> 6) & 3))
        .encode()
        .map_err(|e| {
            let _ = e;
            ttStatus::TT_ERROR_UNPACR
        })?;
    Ok(Instruction::new(base.word() | 1, &defs::UNPACR_Regular))
}

// ---------------------------------------------------------------------------
/// A [`Op::Repeat`] body the loop replay can walk: an `Sfpload`/`Sfpstore`
/// whose two-row step the trip `INCRWC` provides, or a lane op with no row.
/// This is exactly the set the two producers mint (`alloc::parse_sweeps`
/// rows run `Sfpload` to `Sfpstore`, `fuse::triple` is load/op/store):
/// an FPU op names its `DstId` row absolutely, and a semaphore or a nested loop
/// would break the counter bracket, so anything else is refused rather than
/// replayed wrong. tt-metal steps those rows through `addr_mod`
/// auto-increment instead (`llk_math_eltwise_unary_sfpu.h`); this compiler's
/// sequences use slot 0 with no increment, so the counter is the only step.
fn repeat_body_op(op: &Op) -> Result<(), ttStatus> {
    match op.clone() {
        Op::Sfpload { .. }
        | Op::Sfpstore { .. }
        | Op::LaneConst { .. }
        | Op::UnarySfp { .. }
        | Op::BinarySfp { .. }
        | Op::SfpMov { .. }
        | Op::SfpAbs { .. }
        | Op::SfpCast { .. }
        | Op::SfpExexp { .. }
        | Op::SfpExman { .. }
        | Op::SfpIadd { .. }
        | Op::SfpShft { .. }
        | Op::SfpSetcc { .. }
        | Op::SfpEncc { .. }
        | Op::SfpArecip { .. }
        | Op::SfpMul24 { .. }
        | Op::SfpMad { .. }
        | Op::SfpStochRnd { .. }
        | Op::SfpGt { .. }
        | Op::SfpLe { .. } => Ok(()),
        op => {
            eprintln!("libskamandros: {op:?}: a repeat body holds no rows but this op");
            Err(ttStatus::TT_ERROR_MATH_REPEAT_BODY)
        }
    }
}

fn encode_math(ops: &[Op], out: &mut Stream, dst_is_16_bit: bool, core_info: u32) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    out.probe_role = TIMELINE_ROLE_MATH;
    alu_acc_ctrl(out, dst_is_16_bit)?;
    let mut at = 0usize;
    let mut loops = Vec::new();
    let mut ifs: Vec<usize> = Vec::new();
    while at < ops.len() {
        out.cur_tag = at as u32;
        out.note(at, &ops[at]);
        if encode_int(&ops[at], out, &mut loops, &COMPUTE_PAIRS, core_info)? {
            at += 1;
            continue;
        }
        if encode_sem(&ops[at], out)? || encode_ctrl(&ops[at], out)? {
            at += 1;
            continue;
        }
        match ops[at].clone() {
            Op::Repeat { len, count } => {
                let body = ops.get(at + 1..at + 1 + len as usize).ok_or_else(|| {
                    let _ = at;
                    ttStatus::TT_ERROR_MATH_REPEAT_BODY
                })?;
                // Loop replay with per-iteration row stepping. tt-metal
                // steps rows across loop replays through the shared `DstId`
                // counter: the effective row is counter + baked offset, and a
                // runtime `INCRWC` moves the counter between replays
                // (`TTI_INCRWC(p_setrwc::CR_D, ...)` between face MOP runs,
                // `llk_math_eltwise_binary.h:149-152,297`). Mirror it: a
                // `Setrwc` bracket, a RISC-V loop around the base-row body,
                // one `INCRWC` stepping `DstId` two rows per trip. The entry
                // counter is whatever the previous op left, and the trip
                // stepping must not leak into the baked rows that follow
                // (slot 0's `DestIncr` stays 0). Saves ~31 body copies per
                // repeat (the fused linear-attention frame is 92% unrolled
                // repeat bodies).
                encode_math_op(&Op::setrwc(0, 0, 0, false, false, false), 0, dst_is_16_bit, out)?;
                open_loop(out, &mut loops, u32::from(count))?;
                for op in body {
                    repeat_body_op(op)?;
                    encode_math_op(op, 0, dst_is_16_bit, out)?;
                }
                encode_math_op(&Op::incrwc(0, 0, 2), 0, dst_is_16_bit, out)?;
                close_loop(out, &mut loops)?;
                encode_math_op(&Op::setrwc(0, 0, 0, false, false, false), 0, dst_is_16_bit, out)?;
                at += 1 + len as usize;
                continue;
            }
            Op::Loop { count } => {
                open_loop(out, &mut loops, count)?;
                at += 1;
                continue;
            }
            Op::IfNonZero { cond } => open_if(out, &mut ifs, cond)?,
            Op::EndIf => close_if(out, &mut ifs)?,
            Op::EndLoop => {
                timeline_probe(out, &loops);
                close_loop(out, &mut loops)?;
                at += 1;
                continue;
            }
            op => encode_math_op(&op, 0, dst_is_16_bit, out)?,
        }
        at += 1;
    }
    if !loops.is_empty() {
        return Err(refuse(ttStatus::TT_ERROR_ENDLOOP_MACHINE, format_args!("the math program ends with {} loop(s) still open", loops.len())));
    }
    Ok(())
}

/// One math op at `row_delta` (always zero now: repeats loop with a runtime
/// `INCRWC` step instead of unrolling, so nothing steps rows at encode time
/// anymore).
fn encode_math_op(op: &Op, row_delta: u32, dst_is_16_bit: bool, out: &mut Stream) -> Result<(), ttStatus> {
    fn bad(e: impl std::fmt::Display, op: &Op) -> ttStatus {
        let _ = (e, op);
        ttStatus::TT_ERROR_ENCODE
    }
    let bad_isa = |e: tt_isa::isa::EncodeError| bad(e, op);
    match op.clone() {
        Op::Sfpload { lreg, reg, at, dtype } => {
            // AddrMod 7: tt-metal's SFPU absolute-row entry, zero-advance by
            // the hw-configure invariant the lowering programs at kernel start.
            out.push(encode::sfpload(u32::from(lreg), lane_format(dtype), 7, dst_row(reg, at, row_delta)).map_err(bad_isa)?);
        }
        Op::Sfpstore { lreg, reg, at, dtype } => {
            out.push(encode::sfpstore(u32::from(lreg), lane_format(dtype), 7, dst_row(reg, at, row_delta)).map_err(bad_isa)?);
        }
        Op::LaneConst { lreg, bits } => {
            let halves = tt_isa::arch::blackhole::sfpu::load_f32(u32::from(lreg), bits).map_err(|e| bad(e, op))?;
            for i in halves {
                out.push(i);
            }
        }
        Op::UnarySfp { op: UnarySfpOp::Neg, a, d } => {
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 1).map_err(bad_isa)?);
        }
        Op::UnarySfp { op: UnarySfpOp::Abs, a, d } => {
            out.push(encode::sfpabs(u32::from(a), u32::from(d), 1).map_err(bad_isa)?);
        }
        Op::BinarySfp { op: BinarySfpOp::Add, a, b, d } => {
            out.push(tt_isa::arch::blackhole::sfpu::add(u32::from(a), u32::from(b), u32::from(d)).map_err(|e| bad(e, op))?);
        }
        Op::BinarySfp { op: BinarySfpOp::Sub, a, b, d } => {
            out.push(tt_isa::arch::blackhole::sfpu::sub(u32::from(a), u32::from(b), u32::from(d)).map_err(|e| bad(e, op))?);
        }
        Op::BinarySfp { op: BinarySfpOp::Mul, a, b, d } => {
            out.push(tt_isa::arch::blackhole::sfpu::mul(u32::from(a), u32::from(b), u32::from(d)).map_err(|e| bad(e, op))?);
        }
        Op::BinarySfp { op: BinarySfpOp::BitAnd, a, b, d } => {
            out.push(encode::sfpand(u32::from(b), u32::from(a), u32::from(d), 1).map_err(bad_isa)?);
        }
        Op::BinarySfp { op: BinarySfpOp::BitOr, a, b, d } => {
            out.push(encode::sfpor(u32::from(b), u32::from(a), u32::from(d), 1).map_err(bad_isa)?);
        }
        Op::BinarySfp { op: BinarySfpOp::BitXor, a, b, d } => {
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpxor(u32::from(b), u32::from(d)).map_err(bad_isa)?);
        }
        Op::UnarySfp { op: UnarySfpOp::BitNot, a, d } => {
            out.push(encode::sfpnot(u32::from(a), u32::from(d)).map_err(bad_isa)?);
        }
        Op::BinarySfp { op: BinarySfpOp::Shl, a, b, d } => {
            // `SFPSHFT` shifts its destination in place, so the value is moved
            // in first and the amount's lane is the `VC` operand.
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpshft(0, u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
        }
        Op::BinarySfp { op: BinarySfpOp::Shr, a, b, d } => {
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
            // A negative amount is the logical right shift; `SFPIADD`'s
            // two's-complement form negates the amount in its own lane
            // (`VC - VD`, with `VC` the integer zero), the same step zyx's
            // `tt_sfp_integer` takes.
            out.push(encode::sfpiadd(0, tt_isa::arch::blackhole::sfpu::LREG_ZERO, u32::from(b), 6).map_err(bad_isa)?);
            out.push(encode::sfpshft(0, u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
        }
        Op::BinarySfp { op: BinarySfpOp::IAdd, a, b, d } => {
            // `SFPIADD` adds into its destination, so one operand is moved in:
            // `VC + VD`. Modifier 4 is `CC_NONE`: the lane flags are not this
            // instruction's business.
            out.push(encode::sfpmov(u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpiadd(0, u32::from(a), u32::from(d), 4).map_err(bad_isa)?);
        }
        Op::BinarySfp { op: BinarySfpOp::ISub, a, b, d } => {
            // `VC - VD` in two's complement, with the flags left alone (6 is
            // `ARG_2SCOMP_LREG_DST | CC_NONE`).
            out.push(encode::sfpmov(u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpiadd(0, u32::from(a), u32::from(d), 6).map_err(bad_isa)?);
        }
        Op::BinarySfp { op: BinarySfpOp::Setexp, a, b, d } => {
            // The exponent comes from the destination lane's low eight bits, so
            // it is moved in first; the sign and mantissa then come from `a`.
            out.push(encode::sfpmov(u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpsetexp(0, u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
        }
        Op::SfpGt { mod1, vc, vd, .. } => {
            out.push(encode::sfpgt(u32::from(vc), u32::from(vd), mod1).map_err(bad_isa)?);
        }
        Op::SfpLe { mod1, vc, vd, .. } => {
            out.push(encode::sfple(u32::from(vc), u32::from(vd), mod1).map_err(bad_isa)?);
        }
        Op::SfpMov { a, d } => {
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
        }
        Op::SfpAbs { mod1, a, d } => {
            out.push(encode::sfpabs(u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        Op::SfpCast { mod1, a, d } => {
            out.push(encode::sfpcast(u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        Op::SfpExexp { mod1, a, d } => {
            out.push(encode::sfpexexp(u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        Op::SfpExman { mod1, a, d } => {
            out.push(encode::sfpexman(u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        Op::SfpIadd { imm, a, d, mod1 } => {
            out.push(encode::sfpiadd(imm, u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        Op::SfpShft { mod1, amount, a, d } => {
            // `SFPSHFT` shifts its destination in place, so the value moves in
            // first and the amount's lane is `VC`.
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpshft(0, u32::from(amount), u32::from(d), mod1).map_err(bad_isa)?);
        }
        Op::SfpSetcc { mod1, a } => {
            // `VD` is only the backdoor-load gate, not a destination.
            out.push(encode::sfpsetcc(0, u32::from(a), 0, mod1).map_err(bad_isa)?);
        }
        Op::SfpEncc { first, second, mod1 } => {
            out.push(encode::sfpencc(first, second, mod1).map_err(bad_isa)?);
        }
        Op::SfpArecip { mod1, a, d } => {
            // `VC` is the value; `VB` is only read by the conditional mode, so
            // it is left zero. The simulator refuses a non-zero `VB` in the
            // unconditional mode (`tensix_sfparecip: imm12_math=4`), which is
            // what made the first `mod` attempt abort.
            out.push(encode::sfparecip(0, u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        Op::SfpMul24 { upper, a, b, d } => {
            // `VC` must be the constant zero for the multiply to be a plain
            // 24x24 product (`SFPMUL24.md`: the other modes are noncontractual).
            out.push(
                encode::Sfpmul24::ZERO
                    .va(u32::from(a))
                    .vb(u32::from(b))
                    .vc(tt_isa::arch::blackhole::sfpu::LREG_ZERO)
                    .vd(u32::from(d))
                    .mod1(u32::from(upper))
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        Op::SfpMad { mod1, a, b, c, d } => {
            out.push(tt_isa::arch::blackhole::sfpu::mad(u32::from(a), u32::from(b), u32::from(c), u32::from(d), mod1).map_err(|e| bad(e, op))?);
        }
        Op::SfpStochRnd { mod1, a, d } => {
            // `VC` is the value. `VB` is the stalling work-around the page
            // describes (repeat `VC`), but the simulator refuses anything but
            // zero there, and it is not read for the result.
            out.push(encode::Sfpstochrnd::ZERO.rounding_mode(0).vb(0).vc(u32::from(a)).vd(u32::from(d)).mod1(mod1).encode().map_err(bad_isa)?);
        }
        Op::Mvmul {
            reg,
            at,
            addr_mod,
            flip_a,
            flip_b,
            // Not an ISA field: the transposed operand is the unpacker's
            // `Haloize_mode` plus the face order (`UnpackConfig`), so `MVMUL`'s
            // word is the same for both forms.
            b_transpose: _,
            src_banks: _,
        } => {
            out.push(
                encode::Mvmul::ZERO
                    .dst_row(dst_row(reg, at, row_delta))
                    .addr_mod(addr_mod)
                    .flip_src_a(u32::from(flip_a))
                    .flip_src_b(u32::from(flip_b))
                    .broadcast_src_b_row(0)
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        Op::Elw { op, bcast, addr_mod, clear: _, accum, reg, at, src_banks: _ } => {
            // The two broadcast bits are the instruction's: a row broadcast
            // reads `SrcB`'s row 0, a column broadcast its column 0, and both
            // together are the one-element scalar broadcast.
            let row = dst_row(reg, at, row_delta);
            let (brow, col) = match bcast {
                Bcast::None => (0, 0),
                Bcast::Row => (1, 0),
                Bcast::Col => (0, 1),
                Bcast::Scalar => (1, 1),
            };
            let encoded = match op {
                ElwOp::Add => {
                    encode::Elwadd::ZERO.add_dst(u32::from(accum)).broadcast_src_b_row(brow).broadcast_src_b_col0(col).addr_mod(addr_mod).dst_row(row).encode()
                }
                ElwOp::Sub => {
                    encode::Elwsub::ZERO.add_dst(u32::from(accum)).broadcast_src_b_row(brow).broadcast_src_b_col0(col).addr_mod(addr_mod).dst_row(row).encode()
                }
                ElwOp::Mul => encode::Elwmul::ZERO.broadcast_src_b_row(brow).broadcast_src_b_col0(col).addr_mod(addr_mod).dst_row(row).encode(),
            };
            out.push(encoded.map_err(bad_isa)?);
        }
        Op::Gapool { flip_src_b, flip_src_a, addr_mod, reg, at, src_banks: _ } => {
            out.push(encode::gapool(u32::from(flip_src_b), u32::from(flip_src_a), addr_mod, dst_row(reg, at, row_delta)).map_err(bad_isa)?);
        }
        Op::Gmpool { flip_src_b, flip_src_a, addr_mod, arg_max, reg, at, src_banks: _ } => {
            out.push(
                encode::Gmpool::ZERO
                    .flip_src_b(u32::from(flip_src_b))
                    .flip_src_a(u32::from(flip_src_a))
                    .addr_mod(addr_mod)
                    .arg_max(arg_max)
                    .dst_row(dst_row(reg, at, row_delta))
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        Op::Movd2b {
            use_dst32b_lo,
            src_row,
            addr_mod,
            // Blackhole's move is one row or four; eight is Quasar's.
            move8_rows: _,
            move4_rows,
            // Blackhole transposes with `TRNSPSRCB`, not on the move.
            transpose: _,
            reg,
            at,
        } => {
            out.push(
                encode::Movd2B::ZERO
                    .use_dst32b_lo(u32::from(use_dst32b_lo))
                    .src_row(src_row)
                    .addr_mod(addr_mod)
                    .move4_rows(u32::from(move4_rows))
                    .dst_row(dst_row(reg, at, row_delta))
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        Op::Movb2d {
            use_dst32b_lo,
            src_row,
            addr_mod,
            // Blackhole's move is one row or four; eight is Quasar's.
            move8_rows: _,
            move4_rows,
            reg,
            at,
        } => {
            out.push(
                encode::Movb2D::ZERO
                    .use_dst32b_lo(u32::from(use_dst32b_lo))
                    .src_row(src_row)
                    .addr_mod(addr_mod)
                    .move4_rows(u32::from(move4_rows))
                    .dst_row(dst_row(reg, at, row_delta))
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        Op::Movb2a { src_a_row, addr_mod, move4_rows, src_b_row } => {
            out.push(encode::movb2_a(src_a_row, addr_mod, u32::from(move4_rows), src_b_row).map_err(bad_isa)?);
        }
        Op::Mova2d { use_dst32b_lo, src_row, addr_mod, move8_rows, reg, at } => {
            out.push(
                encode::Mova2D::ZERO
                    .use_dst32b_lo(u32::from(use_dst32b_lo))
                    .src_row(src_row)
                    .addr_mod(addr_mod)
                    .move8_rows(u32::from(move8_rows))
                    .dst_row(dst_row(reg, at, row_delta))
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        Op::Trnspsrcb => {
            out.push(encode::trnspsrcb().map_err(bad_isa)?);
        }
        Op::Zerosrc { zero_val, write_mode, bank_mask, clear_src_b, clear_src_a } => {
            out.push(
                zerosrc(u32::from(zero_val), u32::from(write_mode), u32::from(bank_mask), u32::from(clear_src_b), u32::from(clear_src_a)).map_err(bad_isa)?,
            );
        }
        Op::AluAccCtrl { fp32, zero_flag_src } => {
            // The `DstId` width the moves address and the denormal policy of the
            // `Src` reads: tt-metal clears `Fp32_enabled` around the high-half
            // `MOVD2B`/`MOVB2D` transposes on Blackhole (issue #449), and keeps
            // source denormals so the low-half bits survive the moves.
            let mut words = ConfigWords::new();
            config_set(&mut words, alu::ALU_ACC_CTRL_Fp32_enabled, u32::from(fp32))?;
            config_set(&mut words, alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, u32::from(zero_flag_src))?;
            out.extend(config_program(&words)?);
            // The `WRCFG` is a configuration-unit write; nothing on this thread
            // may read the word until it lands. `WRCFG.md`'s own separation is
            // one `NOP` (in `config_program`), which is not a fence: the
            // downstream `MOVD2B`/`MOVB2A` of the transpose read the previous
            // flag for their first face. The config-unit wait `reset_config`
            // uses is the full one.
            out.push(stallwait(Before::EVERYTHING.mask(), cond::CONFIG_BUSY)?);
        }
        Op::SrcAFormat { format } => {
            // The moves take `SrcA`'s format while
            // `DISABLE_IMPLIED_SRCA_FMT` is set; the override pair is the
            // field the format switch writes.
            let mut words = ConfigWords::new();
            config_set(&mut words, alu::ALU_FORMAT_SPEC_REG_SrcA_override, 1)?;
            config_set(&mut words, alu::ALU_FORMAT_SPEC_REG_SrcA_val, format)?;
            out.extend(config_program(&words)?);
            out.push(stallwait(Before::EVERYTHING.mask(), cond::CONFIG_BUSY)?);
        }
        Op::Setrwc { src_a, src_b, dst, flip_src_a, flip_src_b, dst_cr } => {
            out.push(
                encode::Setrwc::ZERO
                    .src_a(1)
                    .src_a_val(src_a)
                    .src_b(1)
                    .src_b_val(src_b)
                    .dst(1)
                    .dst_val(dst)
                    .fidelity(1)
                    .flip_src_a(u32::from(flip_src_a))
                    .flip_src_b(u32::from(flip_src_b))
                    .dst_cr(u32::from(dst_cr))
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        Op::Incrwc { src_a, src_b, dst } => {
            out.push(encode::Incrwc::ZERO.dst_cr(0).src_b_cr(0).src_a_cr(0).dst_inc(dst).src_b_inc(src_b).src_a_inc(src_a).encode().map_err(bad_isa)?);
        }
        Op::ZeroaccSpecific { reg, row } => {
            // `TTI_ZEROACC(p_zeroacc::CLR_16ROWS, 0, 0, ADDR_MOD_1, where)`:
            // sixteen consecutive rows at `where * 16` (the eltwise binary
            // kernel's normal dest clear, `llk_math_eltwise_binary.h:570-575`
            // — the per-row CLR_SPECIFIC fallback is 16-bit-bank-boundary
            // only, and mode 4 (32b one-row) is not modelled by ttsim).
            // `where` packs four registers per unit: imm10 = reg*4 + row/16.
            out.push(encode::zeroacc(1, 0, 1, u32::from(reg) * 4 + row / 16).map_err(|e| bad(e, op))?);
            out.push(backend::stallwait(block::SFPU | block::SYNC, cond::MATRIX_BUSY).map_err(|e| bad(e, op))?);
        }
        Op::ZeroaccAll { .. } | Op::ZeroaccHalf { .. } => {
            // `TTI_ZEROACC(p_zeroacc::CLR_ALL | CLR_HALF,
            // is_fp32_dest_acc_en, 0, ADDR_MOD_1, where)`
            // (`_llk_math_clear_dest_section_`, `llk_math_common.h:129-136`;
            // `_llk_pack_dest_section_done_`, `llk_pack_common.h:61-72`).
            // `CLR_ALL` is mode 3 and `CLR_HALF` mode 2 (`ZEROACC.md`);
            // `use_32_bit_mode` is the program's `DstId` mode and `addr_mod` is
            // not read by either mode. The stall below the clear is tt-metal's
            // own (`llk_math_common.h:135`): the SFPU and the sync unit must
            // not run past it.
            let slots = if dst_is_16_bit { 16 } else { 8 };
            let (mode, where_) = match op.clone() {
                // `dest_offset_id % 2`: the half the region's base sits in.
                Op::ZeroaccHalf { reg } => (2u32, u32::from(reg) / (slots / 2)),
                _ => (3u32, 0u32),
            };
            out.push(encode::zeroacc(mode, u32::from(!dst_is_16_bit), 1, where_).map_err(|e| bad(e, op))?);
            out.push(backend::stallwait(block::SFPU | block::SYNC, cond::MATRIX_BUSY).map_err(|e| bad(e, op))?);
        }
        Op::ThreadWord { addr, value } => {
            // A whole `ThreadConfig` word: `SETC16` carries the composed value
            // and `0` leaves every other field of the entry clear.
            out.push(backend::set_thread_entry(addr, value).map_err(|e| bad(e, op))?);
        }
        Op::SetDstTarget { reg } => {
            // `set_dst_write_addr<DstTileShape::Tile32x32,
            // UnpackDestination::SrcRegs>` (`cmath_common.h:263-284`): the
            // tile's register shifted by the tile size, written with
            // `TT_SETC16` to `DEST_TARGET_REG_CFG_MATH_Offset`
            // (`cmath_common.h:282`).
            out.push(backend::set_thread_entry(DEST_TARGET_REG_CFG_MATH_OFFSET, (u32::from(reg) * DstId::ROWS) as u16).map_err(|e| bad(e, op))?);
        }
        Op::Stallwait { block, cond } => {
            out.push(backend::stallwait(block, cond).map_err(|e| bad(e, op))?);
        }
        Op::WaitMatrix => {
            out.push(backend::wait_for_matrix(Before::EVERYTHING).map_err(|e| bad(e, op))?);
        }
        Op::WaitSrcValid => {
            // `TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU |
            // p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD)`
            // (`llk_math_transpose_dest.h:179`; the constants are
            // `ckernel_instr_params.h:283,288,289,293`). `MATRIX_BUSY`,
            // `SFPU_BUSY` and the two `_VLD` conditions share the SHJ
            // conditions ttsim models as 0x80/0x100.
            out.push(stallwait(block::MATRIX, cond::MATRIX_BUSY | cond::SFPU_BUSY | 0x80 | 0x100)?);
        }
        Op::SemPost { sem } => {
            // Both the SFPU and the Matrix Unit (the FPU's `ELW`s and the
            // matmul/pool ops) write `DstId`, so both pipelines drain before the
            // section is announced; a post waiting on the SFPU alone lets an
            // `ELW`'s result be packed while it is still in flight.
            out.extend(post_after_drained(cond::SFPU_BUSY | cond::MATRIX_BUSY, semaphore(sem)?)?);
        }
        other => return Err(refuse(ttStatus::TT_ERROR_NOT_MATH, format_args!("the math core has no encoding for {other:?}"))),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The pack core (T2)
// ---------------------------------------------------------------------------

fn encode_pack(ops: &[Op], out: &mut Stream, dst_is_16_bit: bool, core_info: u32) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    out.probe_role = TIMELINE_ROLE_PACK;
    // The `ThreadConfig` entries come first, as at the start of every tt-metal
    // kernel: `CFG_STATE_ID` decides which `Config` bank later writes land in, so
    // no config store may race with them.
    thread_config(out)?;
    // `a0` = the launch arguments; word 2 is the CB interface table.
    out.rv(rv::lw(reg::A6, reg::A0, crate::passes::mover::ARG_IFACE as i32 * 4));
    // `_llk_pack_hw_configure_` + `_llk_pack_init_` run once before the compute
    // kernel's loop: the address mods, the counters and the 4x4 `PACR` MOP
    // template are programmed at the start, and the per-tile body is then the
    // four instructions of `_llk_pack_` (`llk_pack.h:470-610`).
    pack_init(out)?;
    // What the packer's `Config` bank and its `DstId` offset already hold, so a
    // pack that wants the same values again writes nothing. Both caches are
    // dropped at a loop head, where the previous execution is the loop's own
    // tail rather than the instruction before it (the unpacker's
    // `UnpackState.cfg` keeps the same rule).
    let mut last_config: Option<(DType, PackMask)> = None;
    // The accumulate bit of the current bank: a change of it alone is one word.
    let mut last_acc: Option<bool> = None;
    // The bank base in rows (the `Config` field) and the selected tile (the
    // packer's `W` counter), cached separately: the base changes never after
    // the packer's init (`at` is 0), the tile once per pack.
    let mut last_base: Option<u32> = None;
    let mut last_offset: Option<DstId> = None;
    let mut loops = Vec::new();
    let mut ifs: Vec<usize> = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        out.cur_tag = index as u32;
        out.note(index, op);
        let before = if std::env::var_os("SKAM_COUNT").is_some() { Some(out.len()) } else { None };
        if encode_int(op, out, &mut loops, &COMPUTE_PAIRS, core_info)? {
            if let Some(before) = before {
                let name = format!("{op:?}");
                let name = name.split([' ', '{']).next().unwrap_or("?");
                eprintln!("PACKOP {name} {}", out.len() - before);
            }
            continue;
        }
        if encode_sem(op, out)? || encode_ctrl(op, out)? {
            // encoded by the shared semaphore/control helpers
        } else {
            match op.clone() {
                Op::Loop { count } => {
                    // The bank's format fields are what the first pack of the body
                    // writes anyway; only the accumulate bit may differ from the
                    // tail the loop came from, and that is the one-word reconfig.
                    last_acc = None;
                    last_offset = None;
                    open_loop(out, &mut loops, count)?;
                }
                Op::IfNonZero { cond } => open_if(out, &mut ifs, cond)?,
                Op::EndIf => close_if(out, &mut ifs)?,
                Op::EndLoop => {
                    timeline_probe(out, &loops);
                    close_loop(out, &mut loops)?;
                }
                Op::SemPost { sem } => {
                    out.extend(sync::post_after(sync::Unit::Packer, semaphore(sem)?));
                }
                Op::CbReserve { cb, n } => {
                    out.asm(|a| rv::cb::reserve_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2]))?;
                }
                Op::CbPush { cb, n } => {
                    // The page is only visible to the writer once the pack has
                    // written it: the `STALLWAIT` holds back later pushed work, and
                    // the coprocessor check holds this core's store back until the
                    // packer has retired and its L1 writes have landed.
                    out.push(wait_for_packer(Before::EVERYTHING).map_err(|e| crate::status::internal_bug(format_args!("encode: packer wait: {e}")))?);
                    out.asm(|a| {
                        rv::coprocessor_done(a);
                        Ok(())
                    })?;
                    out.asm(|a| rv::cb::push_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2, reg::T6]))?;
                }
                Op::SetDmaReg { value, target, high } => set_dma_reg(out, value, target, high)?,
                Op::SetPackConfig { dtype, mask, l1_acc } => {
                    // A bf16 page out of a 32-bit `DstId` is the packer's own early
                    // conversion (`pack_fmt_conv_mode = 0x105`, tt-metal's
                    // `is_packer_to_L1_early_conversion_supported`: `Float32` ->
                    // `Float16_b`). `pack_config` already writes the two formats and
                    // `Read_32b_data`, so the mode is the one the hardware takes;
                    // `ttsim` refuses to model it (`TENSIX_EXECUTE_PACR`'s accepted
                    // list has no `0x105`), so a launch would abort there. The
                    // compiler still emits it: the silicon path exists and only the
                    // simulator cannot run it.
                    if last_config == Some((dtype, mask)) {
                        // Only the accumulate bit differs: that is one config word,
                        // tt-metal's `_llk_pack_reconfig_l1_acc_`
                        // (`packer_l1_acc(block == 0 ? 0 : 1)`), not the whole
                        // 22-field packer bank (`pack_reconfig_data_format`).
                        if last_acc != Some(l1_acc) {
                            let mut words = ConfigWords::new();
                            config_set(&mut words, thcon::THCON_SEC0_REG1_Pack_L1_Acc, u32::from(l1_acc))?;
                            out.extend(config_program(&words)?);
                            out.push(stallwait(block::PACKER | block::CONFIG, cond::CONFIG_BUSY)?);
                            last_acc = Some(l1_acc);
                        }
                        continue;
                    }
                    let mut words = ConfigWords::new();
                    pack_config(&mut words, dtype, dst_is_16_bit, mask, l1_acc)?;
                    out.extend(config_program(&words)?);
                    out.push(stallwait(block::PACKER | block::CONFIG, cond::CONFIG_BUSY)?);
                    last_config = Some((dtype, mask));
                    last_acc = Some(l1_acc);
                }
                Op::SetPackOffset { reg, at } => {
                    // Two different halves of tt-metal's tile select. The bank
                    // base -- 0 in `SyncFull`, `DEST_REGISTER_HALF_SIZE` in
                    // `SyncHalf` -- is `DEST_TARGET_REG_CFG_PACK_SEC0_Offset`,
                    // written once by `_llk_init_packer_dest_offset_registers_`
                    // (`llk_pack_common.h:107-117`). The tile within the bank is
                    // the packer's CH0 `W` counter:
                    // `TT_SETADC(PAC, CH_0, SET_W, tile_index)`, one word per tile
                    // (`_llk_pack_` -> `set_dst_write_addr`,
                    // `llk_pack_common.h:153-158`, `llk_pack.h:600`).
                    //
                    // `at` is the base in rows (always 0 for the packer); a change
                    // of it is a `Config` write, a change of `reg` is one `SETADC`.
                    if Some(at) != last_base {
                        let mut words = ConfigWords::new();
                        config_set(&mut words, global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, at)?;
                        out.extend(config_program(&words)?);
                        out.push(stallwait(block::PACKER | block::CONFIG, cond::CONFIG_BUSY)?);
                        last_base = Some(at);
                    }
                    if last_offset == Some(reg) {
                        continue;
                    }
                    out.push(encode::Setadc::ZERO.pk(1).channel(0).xyzw(3).new_value(u32::from(reg)).encode().map_err(|_| ttStatus::TT_ERROR_PACK_OP)?);
                    last_offset = Some(reg);
                }
                Op::PackRows { rows, last } => {
                    if rows == 0 {
                        let status = ttStatus::TT_ERROR_PACK_ZERO_ROWS;
                        eprintln!("libskamandros: {status}: PackRows names 0 rows (last = {last})");
                        return Err(status);
                    }
                    pack_rows(out, rows, last)?;
                }
                other => {
                    let _ = other;
                    let status = ttStatus::TT_ERROR_PACK_OP;
                    eprintln!("libskamandros: {status}: the packer program has no encoding for {other:?}");
                    return Err(status);
                }
            }
        }
        if let Some(before) = before {
            let name = format!("{op:?}");
            let name = name.split([' ', '{']).next().unwrap_or("?");
            eprintln!("PACKOP {name} {}", out.len() - before);
        }
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!("libskamandros: {status}: the packer program ends with {} loop(s) still open", loops.len());
        return Err(status);
    }
    Ok(())
}

/// The packer's `Config` for one unit: read `DstId` as 32-bit, write FP32 to the
/// cb's page. The output address is in 16-byte units and the generator always
/// adds the one 16-byte tile header unit it never writes; the base store takes
/// the same `- 1`.
///
/// The `DstId` row is *not* written here: `DEST_TARGET_REG_CFG_PACK_SEC0_Offset`
/// is [`Op::SetPackOffset`], so a pack changes one word of the bank rather
/// than all of it, and the fields below (formats, strides, the edge mask) are
/// only rewritten when a pack's dtype or mask differs from the last one.
/// (`DstId` addresses are 16-word rows, and tt-metal's own values for that field —
/// 0 and `DEST_REGISTER_HALF_SIZE`, 512 — are row counts. tt-metal splits the
/// same job: the field holds the half base, and `set_dst_write_addr(tile_index)`
/// puts the tile within it in the packer's `W` address counter
/// (`TT_SETADC(PAC, CH_0, SET_W, tile_index)`). The simulator does not model
/// that counter — a `SETADC` there leaves the pack reading row 0 — so the row is
/// written in that field, which is also what zyx did.)
fn pack_config(words: &mut ConfigWords, dtype: DType, dst_is_16_bit: bool, mask: PackMask, l1_acc: bool) -> Result<(), ttStatus> {
    if dtype.is_packed() && dtype != DType::Bf8 {
        let status = ttStatus::TT_ERROR_DATAPATH_DTYPE;
        eprintln!("libskamandros: {status}: the packer writes no {} page", dtype.name());
        return Err(status);
    }
    // `Out_data_format` is the L1 element's own format; `In_data_format` is the
    // kernel's `DstId` width. In 16-bit mode the packer reads a 16-bit `DstId` (two
    // bytes per element, so half the row stride) and its conversion is the
    // identity; in 32-bit mode it reads a 32-bit one and converts, which is how
    // a bf16 buffer is written out of an f32 `DstId`.
    let out = l1_format(dtype);
    let in_ = dst_format(dst_is_16_bit);
    let narrow = dst_is_16_bit;
    config_set(words, thcon::THCON_SEC0_REG1_In_data_format, in_)?;
    config_set(words, thcon::THCON_SEC0_REG1_Out_data_format, out)?;
    config_set(words, thcon::THCON_SEC0_REG1_Source_interface_selection, 0)?;
    config_set(words, thcon::THCON_SEC0_REG1_Disable_zero_compress, 1)?;
    config_set(words, thcon::THCON_SEC0_REG1_Add_l1_dest_addr_offset, 0)?;
    config_set(words, thcon::THCON_SEC0_REG1_Enable_out_fifo, 0)?;
    // A `Bfp8_b` output writes a shared-exponent section before the mantissas:
    // four faces of 16 exponents is 64 bytes (`set_packer_config`'s
    // `exp_section_size = num_faces`, `cpack_common.h:435-439`), and the page
    // is 1088 bytes instead of 2048. Every other format writes no section.
    config_set(words, thcon::THCON_SEC0_REG1_Exp_section_size, if dtype == DType::Bf8 { 4 } else { 0 })?;
    config_set(words, thcon::THCON_SEC0_REG1_Row_start_section_size, 0)?;
    config_set(words, thcon::THCON_SEC0_REG1_Downsample_rate, 0)?;
    config_set(words, thcon::THCON_SEC0_REG1_Downsample_mask, 0)?;
    config_set(words, thcon::THCON_SEC0_REG1_Exp_threshold_en, 0)?;
    // `Pack_L1_Acc`: the pack adds into the destination page's existing
    // content (an L1 bank atomic) instead of overwriting it -- tt-metal's
    // `packer_l1_acc` (`_llk_pack_reconfig_l1_acc_`, `llk_pack_common.h:225`).
    // tt-metal also sets `PACK_GLOBAL_CFG_CTL_pack_disable_fast_tile_end_drain`
    // with it; that is a throughput bit for the accumulating writes, and
    // `ttsim` aborts on any access to that register, so it is not written here
    // (correctness does not depend on it).
    config_set(words, thcon::THCON_SEC0_REG1_Pack_L1_Acc, u32::from(l1_acc))?;
    config_set(words, thcon::THCON_SEC0_REG1_pack_start_intf_pos, 0)?;
    config_set(words, pack0::PCK0_ADDR_BASE_REG_1_Base, 0)?;
    config_set(words, pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride, 0)?;
    config_set(words, pack0::PCK0_ADDR_CTRL_ZW_REG_1_Zstride, 0)?;
    config_set(words, pack0::PCK0_ADDR_CTRL_XY_REG_0_Xstride, 0)?;
    // `set_packer_strides` (`cpack_common.h:328-333`): `y_stride` is one face
    // row (`FACE_C_DIM` datums), `z_stride` one face (`FACE_R_DIM` rows) and
    // `w_stride` the whole tile. The pack MOP steps Y by four rows per `PACR`
    // and Z once per face, so the Z stride is what carries the grid from one
    // face to the next.
    let y_stride = if narrow { DST_ROW_BYTES / 2 } else { DST_ROW_BYTES };
    config_set(words, pack0::PCK0_ADDR_CTRL_XY_REG_0_Ystride, y_stride)?;
    config_set(words, pack0::PCK0_ADDR_CTRL_ZW_REG_0_Zstride, 16 * y_stride)?;
    config_set(words, pack0::PCK0_ADDR_CTRL_ZW_REG_0_Wstride, 4 * 16 * y_stride)?;
    config_set(words, pack0::PCK_DEST_RD_CTRL_Read_32b_data, u32::from(!narrow))?;
    config_set(words, pack0::PCK_DEST_RD_CTRL_Read_unsigned, 0)?;
    config_set(words, pack0::PCK_DEST_RD_CTRL_Read_int8, 0)?;
    config_set(words, pack0::PCK_DEST_RD_CTRL_Round_10b_mant, 0)?;
    // The early conversion's result, `IntermediateFormat` in
    // `Packers/FormatConversion.md`'s configuration table. tt-metal writes it
    // from the `DstId` format itself (`set_packer_config`'s
    // `ALU_FORMAT_SPEC_REG2_Dstacc`, `cpack_common.h:586`): a 32-bit `DstId`
    // keeps FP32 through the early stage and the late conversion truncates it
    // to BF16, while a 16-bit bf16 `DstId` is the identity. Leaving the field
    // unwritten makes the pack's conversion depend on whatever the previous
    // program left in the bank: with BF16 there, the same `Read_32b_data` pack
    // takes the *rounding* early conversion instead.
    config_set(words, alu::ALU_FORMAT_SPEC_REG2_Dstacc, in_)?;
    config_set(words, pack0::PACK_COUNTERS_SEC0_pack_reads_per_xy_plane, 16)?;
    config_set(words, pack0::PCK_EDGE_MODE_mode, 0)?;
    config_set(
        words,
        pack0::PCK_EDGE_OFFSET_SEC0_mask,
        match mask {
            PackMask::None => 0xFFFF,
            PackMask::Col | PackMask::Row => 0x0000,
        },
    )?;
    config_set(
        words,
        pack0::PCK_EDGE_OFFSET_SEC1_mask,
        match mask {
            PackMask::None => 0xFFFF,
            PackMask::Col => 0xFFFF,
            // tt-metal's `REDUCE_ROW`: only element 0 of the row survives.
            PackMask::Row => 0x0001,
        },
    )?;
    config_set(
        words,
        pack0::PCK_EDGE_TILE_ROW_SET_SELECT_select,
        match mask {
            PackMask::None => 0,
            // Each packer's two-bit field is the mapping register it
            // reads: packers 0 and 1 both use `TILE_ROW_SET_MAPPING_1`.
            PackMask::Col => 0b0101,
            // `REDUCE_ROW` gives every packer mapping 1.
            PackMask::Row => 0b0101_0101,
        },
    )?;
    config_set(
        words,
        pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_0,
        match mask {
            PackMask::None => 0,
            // tt-metal's Default tiled `REDUCE_COL` mask keeps only the first
            // row (`llk_pack_common.h`, mapping `0x1`): the row's second half
            // comes from the remapped `DstId` row (groups 16, 32, ... read DstId
            // rows 16, 32, ...), never from `DstId` row 1. Keeping row 1 leaked
            // pool scratch into output row 1 on the card (a `sum_col` gate
            // read 3727.8 / run-varying residue at element 16 instead of 0,
            // while solo factor runs stayed exact). The 1x32-row mapping
            // `0x5` is the Untilize mode, not this Default pack.
            PackMask::Col => 1,
            // Every one of a face's sixteen rows selects the `SEC1`
            // mask, i.e. keeps column 0.
            PackMask::Row => 1,
        },
    )?;
    config_set(words, alu::ALU_ACC_CTRL_Fp32_enabled, u32::from(!narrow))?;
    if mask == PackMask::Row {
        for field in [
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_1,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_2,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_3,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_4,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_5,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_6,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_7,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_8,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_9,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_10,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_11,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_12,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_13,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_14,
            pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_15,
        ] {
            config_set(words, field, 1)?;
        }
    }
    Ok(())
}

/// Pack `rows` rows of `DstId` from the offset [`Op::SetPackOffset`] set, to
/// the page the base write named.
///
/// The address generators' setup and the MOP template are `pack_init` in
/// `encode_pack`'s head, like every other invariant `Config` word; the run
/// itself is tt-metal's `MOP(1, 0, 0)` plus the `PAC` Z reset.
fn pack_rows(out: &mut Stream, rows: u32, last: bool) -> Result<(), ttStatus> {
    // tt-metal packs a whole tile with one `MOP` run over a 4x4 `PACR` grid:
    // `_llk_pack_` emits the DstId tile select, the packer destination, the
    // `MOP(1, 0, 0)` and the PAC z-counter reset, and nothing else
    // (`llk_pack.h:591-610`). The address mods, the counters and the template
    // are `pack_init` at the stream's head.
    if rows == crate::kernel::DstId::ROWS {
        out.push(backend::mop(1, 0, 0).map_err(|_| ttStatus::TT_ERROR_PACK_OP)?);
        out.push(encode::Setadczw::ZERO.pk(1).z0(1).z0_val(0).z1(1).z1_val(0).encode().map_err(|_| ttStatus::TT_ERROR_SETADCZW)?);
        return Ok(());
    }
    // A short run walks the same grid for as many four-row groups as it has,
    // with the template's own terminal address mod (slot 1 clears Y and Z) on
    // the last group.
    let groups = rows.div_ceil(4);
    for group in 0..groups {
        let remaining = rows - 4 * group;
        let mask = if remaining >= 4 { 0b1111 } else { (1 << remaining) - 1 };
        let is_last = group + 1 == groups;
        out.push(
            encode::Pacr::ZERO
                .read_intf_sel(mask)
                .addr_mod(u32::from(is_last))
                .last(u32::from(last && is_last))
                .encode()
                .map_err(|_| ttStatus::TT_ERROR_PACR)?,
        );
    }
    Ok(())
}

/// The packer's `_llk_pack_init_`: address mods 0/1/2, the counters and the
/// 4x4 `PACR` MOP template.
///
/// `_llk_pack_configure_addrmod_`, `PackMode::Default` (`llk_pack.h:56-75`):
/// slot 0 advances the source Y by four (two DstId rows), slot 1 clears Y and Z
/// (the outer loop's last `PACR`), slot 2 clears Y and steps Z (each face's
/// last `PACR`). `_llk_pack_mop_config_` (`llk_pack.h:100-160`) builds the
/// template from them with `MOP_OUTER_LOOP = num_faces * num_tiles = 4` and
/// `MOP_INNER_LOOP = face_r_dim >> 2 = 4`; `_llk_pack_init_` closes with the X
/// counter at one row (`SETADCXX(PAC, FACE_C_DIM - 1, 0)`, `llk_pack.h:410-418`).
/// The counter reset is `_llk_pack_hw_configure_`'s: the template returns Y and
/// Z to zero at the tile's end, and the first tile needs them zero to start.
fn pack_init(out: &mut Stream) -> Result<(), ttStatus> {
    use tt_isa::cfg::ThreadConfigField;
    use tt_isa::cfg::blackhole::thread as t;
    let slot = |fields: &[(ThreadConfigField, u16)]| -> Result<Instruction, ttStatus> {
        let mut entry = ThreadConfigEntry::zeroed(fields[0].0.addr32());
        for (field, value) in fields {
            entry = entry
                .set(*field, *value)
                .map_err(|_| crate::status::internal_bug(format_args!("encode: pack address mod {field:?} = {value} does not fit")))?;
        }
        entry.encode().map_err(|_| ttStatus::TT_ERROR_PACK_OP)
    };
    // tt-metal's three words, field for field: slot 0 steps the source *and*
    // the packer's destination by four (`0x104`), slot 1 clears both Ys and the
    // source Z (`0x2820`), slot 2 clears the source Y and steps the destination
    // Y and the source Z (`0x1120`) -- decoded from the compiled packer's
    // `ttsetc16 37/38/39` words (`/tmp/opencode/gt-row-sim/...trisc2.txt:8198`).
    out.push(slot(&[(t::ADDR_MOD_PACK_SEC0_YsrcIncr, 4), (t::ADDR_MOD_PACK_SEC0_YdstIncr, 4)])?);
    out.push(slot(&[
        (t::ADDR_MOD_PACK_SEC1_YsrcClear, 1),
        (t::ADDR_MOD_PACK_SEC1_YdstClear, 1),
        (t::ADDR_MOD_PACK_SEC1_ZsrcClear, 1),
    ])?);
    out.push(slot(&[
        (t::ADDR_MOD_PACK_SEC2_YsrcClear, 1),
        (t::ADDR_MOD_PACK_SEC2_YdstIncr, 4),
        (t::ADDR_MOD_PACK_SEC2_ZsrcIncr, 1),
    ])?);
    out.push(encode::Setadcxx::ZERO.pk(1).x0_val(0).x1_val(15).encode().map_err(|_| ttStatus::TT_ERROR_SETADCXX_PACK)?);
    out.push(encode::Setadcxy::ZERO.pk(1).y0(1).y0_val(0).encode().map_err(|_| ttStatus::TT_ERROR_SETADCXY_PACK)?);
    out.push(encode::Setadczw::ZERO.pk(1).z0(1).z0_val(0).z1(1).z1_val(0).w0(1).w0_val(0).w1(1).w1_val(0).encode().map_err(|_| ttStatus::TT_ERROR_SETADCZW)?);
    let pacr = |addr_mod: u32, last: u32| -> Result<u32, ttStatus> {
        encode::Pacr::ZERO.addr_mod(addr_mod).last(last).encode().map(|i| i.word()).map_err(|_| ttStatus::TT_ERROR_PACR)
    };
    let words = [4, 4, NOP_WORD, NOP_WORD, NOP_WORD, pacr(0, 0)?, NOP_WORD, pacr(1, 1)?, pacr(2, 0)?];
    encode_mop_sync(out)?;
    out.li(reg::T4, 0xFFB8_0000);
    for (i, word) in words.iter().enumerate() {
        out.li(reg::T5, *word);
        out.rv(rv::sw(reg::T5, reg::T4, 4 * i as i32));
    }
    out.rv(FENCE);
    Ok(())
}

// ---------------------------------------------------------------------------
// Quasar's datapath
// ---------------------------------------------------------------------------
//
// Quasar's unpacker and packer are buffer-descriptor driven. Where Blackhole
// bakes a page's shape into the unit's `Config` bank (`SETADCX`/`SETADCZW`, the
// `THCON_SEC*_REG*` descriptor) and reads from a base address, Quasar keeps a
// table of 32 descriptors in the `Config` array and the transfer names one:
//
//   * word 0 holds the L1 base in 16-byte units and the L1 data format,
//   * word 1 the X dimension, word 2 the Y and Z dimensions,
//   * the unpack TRISC owns ids 0..16 and the pack TRISC 16..24
//     (`llk_bfd_alloc.h`),
//   * `UNPACR_DEST_TILE_INC`/`PACR0_TILE_INC` name the id and the tile-count
//     increments.
//
// So the shape is written once, and what changes per page is a *tile index* into
// the descriptor, set by `SET_SRC`/`SET_DST_TILE_FACE_ROW_IDX` and consumed by
// the next transfer. tt-metal spells the page the same way
// (`_llk_unpack_unary_operand_to_dest_tile_` and `_llk_pack_` both take an
// `l1_tile_idx`), which is why this encoder never rewrites the descriptor's base
// while the engine may still be reading it.

/// `CFG_REGS_BASE`: the `Config` array in each hart's local map
/// (`tt_t6_trisc_map.h:31`).
///
/// A Quasar TRISC writes `Config` with a plain store — tt-metal's
/// `bd_table[i] = ...` (`ckernel_buf_desc.h:132-153`) and
/// `cfg[ctrl_regs[...]] = ...` (`ckernel.h:774-800`) are both word stores — and
/// the hardware keeps such a store ordered against the Tensix instructions that
/// read the same word: `TENSIX_TRISC_SYNC[n]`'s `DISABLETRACKGLOBALCFG` resets to
/// zero, i.e. tracking is on, and `ckernel.h:270-288` says so
/// (`t6_debug_map.h:874-886`). Blackhole has no such tracking, which is why its
/// page pointer has to be pushed as `SETDMAREG`+`WRCFG` (`lower::emit_cb_base`).
const QUASAR_CFG: u32 = Quasar::TENSIX_CFG_BASE as u32;
/// `IBUFFER_BASE`: the store target that pushes a Tensix instruction
/// (`tt_t6_trisc_map.h:21`), as `lower::emit_cb_base` uses it.
const QUASAR_INSTRN_BUF: u32 = Quasar::INSTRN_BUF_BASE as u32;
/// `BUFFER_DESCRIPTOR_TABLE_REG0_L1_BASE_ADDR_ADDR32`: the table's first word;
/// one descriptor is four words of which three are written
/// (`cfg_defines.h:1469-1490`, `ckernel_buf_desc.h:195-201`).
const QUASAR_BD: u32 = 108;
/// The unpack TRISC's descriptor partition, `[0, 16)` (`llk_bfd_alloc.h`).
const QUASAR_UNPACK_BD: u32 = 0;
/// The pack TRISC's, `[16, 24)`.
const QUASAR_PACK_BD: u32 = 16;
/// A 32x32 tile's descriptor: `x=16, y=16, z=4` is the only shape the table
/// calls a tile, and a face is 16 elements by 16 rows (`llk_bfd_alloc.h:62-90`).
const QUASAR_BD_X: u32 = 16;
const QUASAR_BD_Y: u32 = 16;
const QUASAR_BD_Z: u32 = 4;
/// `Tile_Face_Row_Sel`'s `TILE_SEL`: set only the tile counter.
const QUASAR_TILE_SEL: u32 = 0;
/// `EngineSel` of unpacker 0 and packer 0 (`p_unpacr::UNP_A`, `p_pacr::PACK0`).
///
/// `UNP_DEST` is driven off `UNP_A`'s counters, not its own
/// (`llk_unpack_unary_operand_to_dest.h:143-160`), so both the L1 index and the
/// `DstId` index of an unpack-to-`DstId` are `UNP_A`'s.
const QUASAR_ENGINE_UNP_A: u32 = 0;
const QUASAR_ENGINE_UNP_B: u32 = 1;
const QUASAR_ENGINE_PACK0: u32 = 3;
/// Elements in one `DstId` tile: `UNPACR_DEST_TILE_INC` moves exactly one tile.
const QUASAR_TILE_ELEMENTS: u32 = 32 * 32;
/// Elements in one face: a 32x32 tile is four 16x16 faces, and a `Src` unpack
/// may move one at a time (`UNPACR{0,1}_FACE`).
const QUASAR_FACE_ELEMENTS: u32 = 16 * 16;
/// Elements in one face row: the `UNPACR{0,1}_ROW` run, and the scaler the
/// AB-reduce math reads (`llk_unpack_reduce.h`'s per-face scaler unpack).
const QUASAR_ROW_ELEMENTS: u32 = 16;
/// The address-modifier slot the SFPU's `Src`/`DstId` accesses name: `ADDR_MOD_7`,
/// which `_sfpu_configure_addrmod_` (`ckernel_sfpu.h:32-45`) leaves with every
/// counter increment at zero.
const QUASAR_SFPU_ADDR_MOD: u32 = 7;
/// The `EngineSel` of unpacker `unit`: `UNP_A` is 0 and `UNP_B` is 1
/// (`SET_SRC_TILE_FACE_ROW_IDX`'s table, `assembly.yaml`).
fn quasar_engine(unit: u8) -> Result<u32, ttStatus> {
    match unit {
        0 => Ok(QUASAR_ENGINE_UNP_A),
        1 => Ok(QUASAR_ENGINE_UNP_B),
        _ => Err(quasar_shape("an unpacker other than 0 or 1")),
    }
}

/// The buffer-descriptor id unpacker `unit` owns: the unpack TRISC's partition
/// is `[0, 16)`, one id per engine (`llk_bfd_alloc.h`).
fn quasar_unpack_bd(unit: u8) -> u32 {
    u32::from(unit)
}

/// The register-file format a `Src` unpack writes: `Tf32` for a 32-bit operand
/// and `Float16_b` for a 16-bit one.
///
/// This is `unpack_dst_format` (`jit_build/genfiles.cpp:1074-1079`): with
/// `fp32_dest_acc_en` and every buffer `Float32` the conditional format is
/// `Tf32` (4), and a bf16 buffer unpacks as itself (5). It is *not* the `DstId`
/// format: a 32-bit accumulator is `Float32` (0).
fn src_register_format(dtype: DType) -> Result<u32, ttStatus> {
    match dtype {
        DType::Bf16 => Ok(DATA_FORMAT_BF16),
        DType::Tf32 => Ok(DATA_FORMAT_TF32),
        _ => {
            let _ = dtype;
            let status = ttStatus::TT_ERROR_DATAPATH_DTYPE;
            eprintln!("libskamandros: {status}: a Src unpack of dtype {dtype:?}, which has no register format");
            Err(status)
        }
    }
}

/// One `Src` unpack: a face at a time, or a whole tile in one instruction.
///
/// tt-metal's `_llk_unpack_unary_operand_mop_config_` issues one
/// `UNPACR0_TILE_INC(0, 1, buf_desc_id, 1)` per tile (`llk_unpack_unary_operand.h:97-118`),
/// while the per-face sequences — the matmul operand walk and the transposing
/// unpack — name the source and destination face explicitly with
/// `UNPACR0_FACE`/`UNPACR1_FACE`. Both are the same hardware path; only the
/// counters they use differ, and `set_dat_valid` is the bank handover the
/// Matrix Unit waits for.
fn quasar_unpack_src(
    out: &mut Stream,
    unit: u8,
    count: u32,
    set_dvalid: bool,
    (src_face, dst_face): (u32, u32),
    transpose: bool,
    have_bd: bool,
) -> Result<(), ttStatus> {
    if !have_bd {
        return Err(quasar_shape("a `Src` unpack with no descriptor"));
    }
    let bd = quasar_unpack_bd(unit);
    let dvalid = u32::from(set_dvalid);
    match count {
        QUASAR_FACE_ELEMENTS => {
            let i = match unit {
                0 => qencode::Unpacr0Face::ZERO
                    .dst_face_idx(dst_face)
                    .src_face_idx(src_face)
                    .dst_tile_offset_idx_inc(0)
                    .src_tile_offset_idx_inc(0)
                    .buffer_descriptor_table_sel(bd)
                    .set_dat_valid(dvalid)
                    .encode(),
                _ => qencode::Unpacr1Face::ZERO
                    .dst_face_idx(dst_face)
                    .src_face_idx(src_face)
                    .dst_tile_offset_idx_inc(0)
                    .src_tile_offset_idx_inc(0)
                    .buffer_descriptor_table_sel(bd)
                    .set_dat_valid(dvalid)
                    .encode(),
            };
            out.push(i.map_err(quasar_unusable)?);
        }
        // One row of a face. The reduce's scaler is exactly this: tt-metal's
        // `_llk_unpack_reduce_mop_config_` hands the scaler face to the
        // AB-reduce math one face at a time, and the row form is the one
        // `_llk_unpack_unary_broadcast_operands_mop_config_` uses for a scalar
        // broadcast (`UNPACR1_ROW(0, 0, 0, 0, 0, 0, buf_desc_id, 1)`).
        //
        // The destination is the reader's own row 0, not the source face's:
        // `src_face` names the L1 face the row comes from, and a reader that
        // takes one row per face hands the `Src` bank back between faces
        // (tt-metal's reduce clears both banks after every face), so each face's
        // row lands where that reader addresses it — row 0.
        QUASAR_ROW_ELEMENTS => {
            let i = match unit {
                0 => qencode::Unpacr0Row::ZERO
                    .dst_row_idx(0)
                    .src_row_idx(0)
                    .dst_face_idx(0)
                    .src_face_idx(src_face)
                    .dst_tile_offset_idx_inc(0)
                    .src_tile_offset_idx_inc(0)
                    .buffer_descriptor_table_sel(bd)
                    .set_dat_valid(dvalid)
                    .encode(),
                _ => qencode::Unpacr1Row::ZERO
                    .dst_row_idx(0)
                    .src_row_idx(0)
                    .dst_face_idx(0)
                    .src_face_idx(src_face)
                    .dst_tile_offset_idx_inc(0)
                    .src_tile_offset_idx_inc(0)
                    .buffer_descriptor_table_sel(bd)
                    .set_dat_valid(dvalid)
                    .encode(),
            };
            out.push(i.map_err(quasar_unusable)?);
        }
        QUASAR_TILE_ELEMENTS if !transpose => {
            let i = match unit {
                0 => qencode::unpacr0_tile_inc(0, 1, bd, dvalid),
                _ => qencode::unpacr1_tile_inc(0, 1, bd, dvalid),
            };
            out.push(i.map_err(quasar_unusable)?);
        }
        QUASAR_TILE_ELEMENTS => {
            return Err(quasar_shape("a whole-tile transposing unpack (the faces must be permuted one at a time)"));
        }
        _ => {
            return Err(quasar_shape("a `Src` run that is neither a face nor a tile"));
        }
    }
    Ok(())
}

/// The stall resource classes one compute hart's own instructions belong to.
///
/// Every mask names [`qbackend::block::SYNC`] as well: a `SEMGET` that follows a
/// `SEMWAIT` must be held until the wait clears, and the get is itself a Sync Unit
/// instruction (`SyncUnit.md`'s rule, which qsr enforces — it refuses a `SEMGET`
/// whose thread's `SEMWAIT` "block mask lacks B1"). tt-metal reaches the same
/// place from the other side, with `t6_semaphore_get<kIdle..>` putting a
/// `STALLWAIT(STALL_SYNC, ..)` in front of the get.
fn quasar_block(core: Core) -> u32 {
    let own = match core {
        Core::Unpack => qbackend::block::UNPACK,
        Core::Pack => qbackend::block::PACK,
        _ => qbackend::block::MATH | qbackend::block::SFPU,
    };
    own | qbackend::block::SYNC
}

/// The units a hart drains before it posts or takes a semaphore: tt-metal's
/// per-thread `hw::t6_semaphore_*` idle list
/// (`hw/inc/api/compute/experimental/semaphore_compute_impl.h:113-137`).
fn quasar_idle(core: Core) -> &'static [u32] {
    match core {
        Core::Unpack => &[qbackend::res::UNPACK0, qbackend::res::UNPACK1],
        Core::Pack => &[qbackend::res::PACK0],
        _ => &[qbackend::res::MATH, qbackend::res::SFPU],
    }
}

/// Refuse a Quasar lowering, naming the op under `SKAM_DEBUG`: the next slice
/// starts from the first thing a kernel needs that this backend does not have.
fn quasar_unsupported(op: &Op) -> ttStatus {
    if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_EVENTS) {
        eprintln!("libskamandros: no Quasar lowering for {op:?}");
    }
    ttStatus::TT_ERROR_UNSUPPORTED
}

/// Refuse a shape this backend cannot express yet, naming it under `SKAM_DEBUG`.
fn quasar_shape(what: &str) -> ttStatus {
    if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_EVENTS) {
        eprintln!("libskamandros: no Quasar lowering for {what}");
    }
    ttStatus::TT_ERROR_UNSUPPORTED
}

fn quasar_unusable(e: impl std::fmt::Display) -> ttStatus {
    let _ = e;
    ttStatus::TT_ERROR_ENCODE
}

fn quasar_semaphore(index: u8) -> Result<qbackend::Semaphore, ttStatus> {
    qbackend::Semaphore::new(index).ok_or(ttStatus::TT_ERROR_SEMAPHORE)
}

/// Write `Config` words with plain stores. See [`QUASAR_CFG`].
fn quasar_config(out: &mut Stream, words: &[(u16, u32)]) -> Result<(), ttStatus> {
    out.asm(|a| {
        for &(addr32, value) in words {
            a.li(reg::T0, QUASAR_CFG + 4 * u32::from(addr32));
            a.li(reg::T1, value);
            a.word(rv::sw(reg::T1, reg::T0, 0));
        }
        Ok(())
    })
}

fn quasar_config_fields(out: &mut Stream, words: &ConfigWords) -> Result<(), ttStatus> {
    quasar_config(out, words.words())
}

/// One buffer descriptor, as `construct_buf_desc` builds it
/// (`ckernel_buf_desc.h:132-153`): the L1 base in 16-byte units plus the data
/// format in word 0, the X dimension in word 1, and Y and Z in word 2.
fn quasar_bd(out: &mut Stream, id: u32, base: u32, format: u32) -> Result<(), ttStatus> {
    let word0 = (base >> 4) | (format << 20);
    let at = QUASAR_BD + 4 * id;
    quasar_config(
        out,
        &[
            (at as u16, word0),
            ((at + 1) as u16, QUASAR_BD_X << 20),
            ((at + 2) as u16, QUASAR_BD_Y | (QUASAR_BD_Z << 8)),
        ],
    )
}

/// Push `SET_SRC_TILE_FACE_ROW_IDX` naming the page a `load` carries, as the
/// engine's source tile index: `offset`'s pages plus `extra`'s run-time page
/// index, with **no fifo-pointer term**.
///
/// This is the one address form `lower::page_offset` documents for both
/// targets — "the fifo pointer paces the circular-buffer operations; it does
/// not address" — so the tile index is `base + index * unit_bytes` with the
/// index the lowering computed. tt-metal's `get_tile_l1_byte_address` is
/// `fifo_rd_ptr + fifo_page_size * tile_index` (`cb_api.h:143-151`), but the
/// `tile_index` there is the caller's run-time argument, not the fifo's: the
/// read pointer only advances when a `CbPop` retires a page, which a matmul's
/// k-step or a ring's named index does not wait for, so folding it in here
/// double-counts every page the pointer has already moved past (measured: the
/// rmw ring read page `2*(i mod 4)` instead of `i`). `extra` holds the index
/// scaled to the interface's 16-byte units (`page_offset`'s contract), so it
/// shifts by the pages' bit width less four.
fn quasar_named_page(out: &mut Stream, opcode_base: u32, cb: CbId, info: &crate::kernel::Cb, offset: u32, extra: Option<u8>) -> Result<(), ttStatus> {
    if !info.page_bytes.is_power_of_two() {
        let status = ttStatus::TT_ERROR_UNSUPPORTED;
        eprintln!("libskamandros: {status}: cb {} has {}-byte pages, which is not a power of two", u32::from(cb), info.page_bytes);
        return Err(status);
    }
    let shift = info.page_bytes.trailing_zeros();
    out.asm(|a| {
        // Read the run-time index into `T0` before anything writes `T0`: the
        // pool hands `extra` `T0`/`T1`/`T2` as readily as `A2`..`A5`, so a
        // later `li`/`add` would otherwise clobber it mid-build. A page under
        // one 16-byte unit has no index to scale (and no page to name).
        let mut indexed = false;
        if let Some(extra) = extra {
            if shift >= 4 {
                a.word(rv::srli(reg::T0, extra, shift - 4));
                indexed = true;
            }
        }
        if offset != 0 {
            if indexed {
                a.li(reg::T1, offset >> shift);
                a.word(rv::add(reg::T0, reg::T0, reg::T1));
            } else {
                a.li(reg::T0, offset >> shift);
            }
        } else if !indexed {
            a.li(reg::T0, 0);
        }
        a.li(reg::T1, opcode_base);
        a.word(rv::or(reg::T1, reg::T1, reg::T0));
        a.li(reg::T2, QUASAR_INSTRN_BUF);
        a.word(rv::sw(reg::T1, reg::T2, 0));
        Ok(())
    })
}

/// The instruction word of a `SET_*_TILE_FACE_ROW_IDX` with every field but the
/// counter placed.
const fn set_src_tile_word(engine: u32) -> u32 {
    (0x06 << 24) | (QUASAR_TILE_SEL << 21) | (engine << 18)
}

const fn set_dst_tile_word(engine: u32) -> u32 {
    (0x0d << 24) | (QUASAR_TILE_SEL << 21) | (engine << 18)
}

/// `SEMINIT` the machine IR's semaphores, then publish the flag that releases
/// the other two compute harts.
///
/// One hart seeds them all, exactly as Blackhole's thread-0 setup program does,
/// because a `SEMINIT` from a consumer could reset a value a producer has
/// already posted. The other two spin on [`crate::runtime::QUASAR_READY_AT`]
/// rather than on a semaphore: a semaphore nobody has seeded has a maximum of
/// zero, so a post could never raise it.
fn quasar_seed(out: &mut Stream, m: &Kernel) -> Result<(), ttStatus> {
    let idle = quasar_idle(Core::Unpack);
    for &(index, value) in &m.sems {
        let sem = quasar_semaphore(index)?;
        let max = qbackend::MAX_VALUE;
        out.extend(qbackend::init_after(sem, value, max, idle).map_err(quasar_unusable)?);
    }
    // The ready flag carries the launch's generation, not a bare `1`: `Config`
    // and L1 outlive a launch, and a hart that started before the host had
    // cleared the previous launch's flag would read it as its own. The host
    // increments `GENERATION` before it releases the harts, so a stale value can
    // never match.
    out.asm(|a| {
        a.li(reg::T0, crate::runtime::QUASAR_READY_AT);
        a.li(reg::T2, quasar_mailbox::GENERATION as u32);
        a.word(rv::lw(reg::T1, reg::T2, 0));
        a.word(rv::sw(reg::T1, reg::T0, 0));
        Ok(())
    })
}

/// Wait for the unpack hart to publish the seeded semaphores.
///
/// The flag is this launch's generation ([`quasar_seed`]), so a value left by
/// the launch before it does not release this hart early — which would leave it
/// latched on a semaphore the previous launch had already driven to its bound,
/// before the seed reset it.
fn quasar_await_ready(out: &mut Stream) -> Result<(), ttStatus> {
    out.asm(|a| {
        a.li(reg::T0, crate::runtime::QUASAR_READY_AT);
        a.li(reg::T2, quasar_mailbox::GENERATION as u32);
        a.word(rv::lw(reg::T3, reg::T2, 0));
        let top = a.fresh_label();
        a.label(top.clone());
        a.word(rv::lw(reg::T1, reg::T0, 0));
        a.bne_label(reg::T1, reg::T3, top);
        Ok(())
    })
}

/// What the unpack hart's `Config` bank and counters hold, so a repeated
/// configuration costs nothing. It is dropped at a loop head, where the
/// previous execution is the loop's own tail rather than the instruction
/// before it.
#[derive(Clone, Copy, Default)]
struct QuasarUnpackState {
    /// Per unit: the whole `UNPACKERn_REG0` word last written. It carries both
    /// the register-file format (bits 0..8) and `TRANSPOSE` (bit 8), and a
    /// Quasar TRISC writes `Config` a word at a time, so the two fields are
    /// composed rather than written separately.
    reg0: [Option<u32>; 2],
    /// Per unit: the cb whose descriptor is in that unit's table slot.
    bd: [Option<(CbId, u32)>; 2],
    /// Per unit: `(source, destination)` face the last `SETADCZW` named.
    faces: [(u32, u32); 2],
    /// Per unit: whether the last `UnpackConfig` sent its page to `Src` rather
    /// than `DstId`.
    to_src: [bool; 2],
    /// Per unit: whether that `Src` unpack transposes each face.
    src_transpose: [bool; 2],
    /// The `DstId` tile the last `Setdst` named (unit 0's destination): the
    /// tile counter a `DstId` unpack advances, reset to this before each one
    /// so a loop's trips land in the same slot (tt-metal's per-call
    /// `SET_DST_TILE_FACE_ROW_IDX` reset in `_llk_unpack_binary_operands_`).
    dst_tile: u32,
    /// Per unit: whether the last `Setadcx` named a single-face run — the
    /// transpose's walk — which `UNPACR_DEST_FACE` carries in the
    /// instruction's face operands instead of an address counter. Consumed
    /// by the next `Unpacr`; forgotten at a loop head with `reg0`/`bd`.
    face_run: [bool; 2],
    /// Per unit: the face within the page the last `QuasarUnpackBase`'s
    /// offset names. The transpose lowering encodes the source face in the
    /// base's byte term (`page + src_face * face_bytes`, the walk's own
    /// comment at its head); Quasar moves that face in the instruction's
    /// `Src_Face_Idx` operand, so the base arm recovers it here.
    page_face: [u32; 2],
}

/// The unpack hart's program.
///
/// A page reaches either `DstId` (`UNP_DEST`, one whole tile per
/// `UNPACR_DEST_TILE_INC`) or `SrcA`/`SrcB` (`UNP_A`/`UNP_B`, one
/// `UNPACR{0,1}_FACE` per face so the Matrix Unit can take a face at a time).
/// The `DstId` path is ordered by the semaphore sections; the `Src` path hands the
/// bank over with the instruction's `SetDatValid`, which is what the Matrix
/// Unit's reads wait for.
/// A `ThreadWord` on a Quasar stream, translated before `encode_int` sees it:
/// `encode_int` would emit Blackhole's `SETC16` bank encoding, which the
/// Quasar simulator refuses (`tensix_cfg_rd32: reg=28`). The translation is
/// the math hart's (`quasar_thread_word`); lowering emits ThreadWords only
/// on the math stream, so the unpack/pack arms refuse by name instead.
fn quasar_thread_word_op(op: &Op, out: &mut Stream) -> Result<bool, ttStatus> {
    if let Op::ThreadWord { addr, value } = op {
        let at = quasar_thread_word(*addr)?;
        quasar_config(out, &[(at, u32::from(*value))])?;
        return Ok(true);
    }
    Ok(false)
}

fn encode_unpack_quasar(m: &Kernel, ops: &[Op], out: &mut Stream) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    // `a0` = the launch arguments; word 2 is the CB interface table.
    out.rv(rv::lw(reg::A6, reg::A0, crate::passes::mover::ARG_IFACE as i32 * 4));
    quasar_seed(out, m)?;
    let idle = quasar_idle(Core::Unpack);
    let block = quasar_block(Core::Unpack);
    let mut state = QuasarUnpackState::default();
    let mut loops = Vec::new();
    // Each open `IfNonZero`'s unconditional skip word (`jal` to the end).
    let mut ifs: Vec<usize> = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        out.cur_tag = index as u32;
        out.note(index, op);
        if quasar_thread_word_op(op, out)? {
            continue;
        }
        if encode_int(op, out, &mut loops, &COMPUTE_PAIRS, m.core_info())? {
            continue;
        }
        match op.clone() {
            Op::Loop { count } => {
                // Forget only the write-suppression caches at the loop head
                // (BH's `encode_unpack` forget is the same shape): `reg0`/`bd`
                // must be rewritten inside the body, but the routing state
                // (`to_src`, faces, dst tile) set ahead of the loop must
                // survive — wiping it sent Src unpacks down the DstId arm.
                state.reg0 = [None, None];
                state.bd = [None, None];
                // A face run named ahead of the loop is not the body's: the
                // body's own `Setadcx` records it, and a zero-trip loop must
                // not leave the old one armed for a later whole-tile unpack.
                state.face_run = [false, false];
                open_loop(out, &mut loops, count)?;
            }
            // A conditional body: the branch the Quasar TRISC itself takes
            // for `if (x != 0)`. tt-llk quasar writes it in C and the
            // RISC-V toolchain compiles it to `bne rd, x0` — `cfg_rmw`'s
            // `if (mask_b0 != 0) { TT_RMWCIB0(...); }`
            // (`tt_llk_quasar/common/inc/ckernel.h:188-194`), and the busy
            // spin `do { bstatus.val = csr_read<...>(); } while
            // (bstatus.replay != 0);` (`ckernel.h:584-591`) is the same
            // branch. There is no conditional Tensix instruction —
            // `tt_llk_quasar/instructions/assembly.yaml` carries no branch
            // form — and all three Quasar compute TRISCs are the one RISC-V
            // core, so this arm is the Blackhole unpacker's word for word:
            // a `bne` over the `jal` that jumps the body ([`open_if`]), the
            // skip patched to the end at [`close_if`]. The lowering emits
            // the pair on all three roles at once, so the math and pack
            // encoders carry the same arm and every hart's stream runs the
            // same If/EndIf structure.
            Op::IfNonZero { cond } => open_if(out, &mut ifs, cond)?,
            Op::EndIf => close_if(out, &mut ifs)?,
            Op::EndLoop => close_loop(out, &mut loops)?,
            Op::Setdst { reg } => {
                // The `DstId` tile an unpack-to-`DstId` lands in.
                state.dst_tile = u32::from(reg);
                out.push(qencode::set_dst_tile_face_row_idx(QUASAR_TILE_SEL, QUASAR_ENGINE_UNP_A, u32::from(reg)).map_err(quasar_unusable)?);
            }
            Op::Setadcx { unit, first, count } => {
                // A descriptor-decoded unpack covers its own x/y/z: one whole
                // tile from element 0. The one narrower run Quasar can express
                // is a single face — the transpose's walk — and it programs no
                // counter either: `UNPACR_DEST_FACE` names the face in the
                // instruction's own `Dst_Face_Idx`/`Src_Face_Idx` operands
                // (`TT_OP_UNPACR_DEST_FACE`,
                // `tt_llk_quasar/common/inc/ckernel_ops.h:1245-1253`; the
                // COL-broadcast MOP issues one per face,
                // `llk_lib/llk_unpack_unary_broadcast_operands_to_dest.h:78-79`,
                // and the transposing unpack's MOP is the same face pair with
                // the permutation `0,2,1,3`,
                // `llk_lib/llk_unpack_unary_operand.h:165-193`). Record the run
                // for the next `UnpackConfig`/`Unpacr`; any other narrow run
                // would need a descriptor per shape, which nothing lowers yet.
                if unit != 0 || first != 0 || (count != QUASAR_TILE_ELEMENTS && count != QUASAR_FACE_ELEMENTS) {
                    return Err(quasar_shape("an element run narrower than a tile"));
                }
                state.face_run[usize::from(unit)] = count == QUASAR_FACE_ELEMENTS;
            }
            Op::Setadczw { u0, u1, z0, z1, .. } => {
                // The face the next unpack reads, and the face it is written
                // to. On `Src` these are the `UNPACR{0,1}_FACE` operands, so
                // they are remembered rather than written to a counter; a
                // Blackhole bank bakes them into `SETADCZW`, which Quasar's
                // descriptor does not have.
                //
                // The op's fields are not a (src, dst) pair: `z0`/`z1` are
                // the two unpackers' Z counters (the BH encoder records
                // `z0` for whichever units are enabled, and the lowering
                // writes unit 1's face into either field at its two sites).
                // So the source face is `z0.or(z1)`. The destination slot
                // walks with the source face (the separated unpack/math
                // streams write every face before the math reads any, unlike
                // tt-metal's interleaved MOP, whose `Dst_Face_Idx=0` relies
                // on consumption between faces), except the transpose arm,
                // which pins `z0 = 0` (the source face rides in the base
                // offset) and permutes through `z1`.
                for unit in [0usize, 1] {
                    if (unit == 0 && !u0) || (unit == 1 && !u1) {
                        continue;
                    }
                    let src = z0.or(z1).unwrap_or(state.faces[unit].0);
                    let dst = if unit == 1 {
                        src
                    } else {
                        match z0 {
                            Some(0) | None => z1.unwrap_or(src),
                            _ => src,
                        }
                    };
                    state.faces[unit] = (src, dst);
                }
            }
            Op::UnpackConfig { unit, to_src, dtype, haloize, add_dest_cntr, ch1_z_stride } => {
                let u = usize::from(unit);
                state.to_src[u] = to_src;
                state.src_transpose[u] = to_src && haloize;
                // The address-mod fields a Blackhole unpacker bakes into its
                // bank describe the face a tile's destination starts at. On
                // Quasar that face is the `UNPACR_FACE` operand, so the two
                // fields are carried by `SETADCZW` and nothing is written here;
                // a `DstId` unpack has no face counter to steer at all —
                // except under a recorded face run, where the transpose walk's
                // `add_dest_cntr`/`ch1_z_stride` name the destination face the
                // `UNPACR_DEST_FACE` instruction carries (`Dst_Face_Idx` —
                // the `Setadczw`'s `z1`, already recorded in `faces`), not a
                // counter the unpacker walks. Anything else with a face counter
                // is still a shape this backend cannot express.
                if !to_src && (haloize || add_dest_cntr || ch1_z_stride != 0) {
                    let face_routing = state.face_run[u] && !haloize && add_dest_cntr && ch1_z_stride != 0;
                    if !face_routing {
                        return Err(quasar_shape("an unpack into `DstId` with a face counter or a transpose"));
                    }
                }
                // `_llk_unpack_hw_configure_` (`llk_unpack_common.h:34-54`):
                // `UNP_A` and `UNP_DEST` share unpacker 0's `REG0`, `UNP_B` has
                // its own. A `Src` unpack writes the *register file's* format —
                // tf32 for a 32-bit operand, bf16 for a 16-bit one
                // (`genfiles.cpp:1074-1079`: `unpack_conditional_dst_format` is
                // `Tf32` when every buffer is f32 and dest accumulation is on) —
                // while a `DstId` unpack writes the accumulator's own format, which
                // is what the packer reads back. `TRANSPOSE` shares that word
                // (`_llk_unpack_unary_operand_init_`): only a transposing `Src`
                // unpack sets it.
                let (field, format) = if to_src {
                    let field = if u == 0 {
                        qthcon::THCON_UNPACKER0_REG0_OUT_DATA_FORMAT
                    } else {
                        qthcon::THCON_UNPACKER1_REG0_OUT_DATA_FORMAT
                    };
                    (field, src_register_format(dtype)?)
                } else {
                    (qthcon::THCON_UNPACKER0_REG0_OUT_DATA_FORMAT, quasar_dst_format(dtype, m.dst_is_16_bit))
                };
                let transpose = if to_src && haloize {
                    qthcon::THCON_UNPACKER0_REG0_TRANSPOSE.mask()
                } else {
                    0
                };
                let word = format | transpose;
                if state.reg0[u] != Some(word) {
                    quasar_config(out, &[(field.addr32(), word)])?;
                    state.reg0[u] = Some(word);
                }
            }
            Op::QuasarUnpackBase { cb, unit, offset, extra } => {
                if unit > 1 {
                    return Err(quasar_shape("an unpacker other than 0 or 1"));
                }
                let u = usize::from(unit);
                let info = &m.cbs[cb];
                let format = quasar_l1_format(info.dtype);
                if state.bd[u] != Some((cb, format)) {
                    quasar_bd(out, quasar_unpack_bd(unit), info.base, format)?;
                    state.bd[u] = Some((cb, format));
                }
                // The page a `load` names is the engine's source tile index:
                // `offset`'s pages plus `extra`'s run-time index, with no
                // fifo-pointer term (the read pointer only paces the
                // circular-buffer ops; folding it in double-counts the pages
                // it has moved past — `quasar_named_page`).
                quasar_named_page(out, set_src_tile_word(quasar_engine(unit)?), cb, info, offset, extra)?;
                // The face the offset names inside the page: the transpose
                // walk encodes the source face in the base's byte term
                // (`page + src_face * face_bytes`), and `quasar_named_page`
                // shifts by the page width, so the face term drops out of the
                // tile index. Quasar carries that face in `UNPACR_DEST_FACE`'s
                // `Src_Face_Idx` operand, so recover it here. A page that does
                // not hold exactly four faces has no face term to recover; the
                // face run's own guard refuses it at the unpack.
                let face_bytes = info.dtype.bytes() * 256;
                if info.page_bytes == 4 * face_bytes {
                    state.page_face[u] = (offset % info.page_bytes) / face_bytes;
                }
                if state.to_src[u] {
                    out.push(qencode::set_dst_tile_face_row_idx(QUASAR_TILE_SEL, quasar_engine(unit)?, 0).map_err(quasar_unusable)?);
                }
            }
            Op::Unpacr {
                unit,
                count,
                flip,
                // Quasar names the faces in a buffer descriptor; the
                // Blackhole-only address-counter step has no field there.
                addr_mode: _,
            } => {
                if unit > 1 {
                    return Err(quasar_shape("an unpacker other than 0 or 1"));
                }
                let u = usize::from(unit);
                if state.to_src[u] {
                    // SetDatValid publishes the bank to the math consumer,
                    // which clears it by reading. tt-metal's binary-operands
                    // MOP sets it only on the run's last face (the end op);
                    // setting it on every face stalls the third face on the
                    // first bank the consumer has not drained, and setting it
                    // on none starves the consumer forever (both measured on
                    // the Quasar sim). A run is the face unpacks of this unit
                    // separated only by their counter/config/base setup.
                    let dvalid = if count != QUASAR_FACE_ELEMENTS {
                        true
                    } else {
                        let mut to_src = state.to_src[u];
                        let mut last = true;
                        for next in &ops[index + 1..] {
                            match next {
                                Op::UnpackConfig { unit: u2, to_src: t, .. } if *u2 == unit => to_src = *t,
                                Op::Setadczw { .. } | Op::QuasarUnpackBase { .. } | Op::Setadcx { .. } => {}
                                Op::Unpacr { unit: u2, .. } if *u2 == unit && to_src => {
                                    last = false;
                                    break;
                                }
                                _ => break,
                            }
                        }
                        last
                    };
                    quasar_unpack_src(out, unit, count, dvalid, state.faces[u], state.src_transpose[u], state.bd[u].is_some())?;
                } else if count == QUASAR_FACE_ELEMENTS && state.face_run[u] && !flip {
                    // One face into `DstId` — the transpose's walk. The
                    // COL-broadcast MOP issues one
                    // `TT_OP_UNPACR_DEST_FACE(Dst_Face_Idx, Src_Face_Idx, 0, 0,
                    // buf_desc_id, 0 /*SetDatValid*/)` per face
                    // (`llk_lib/llk_unpack_unary_broadcast_operands_to_dest.h:78-79`),
                    // and the transposing unpack's MOP is the same instruction
                    // with the `0,2,1,3` face permutation
                    // (`llk_lib/llk_unpack_unary_operand.h:165-193`); the
                    // faces are the instruction's own operands. The
                    // destination is the `Setadczw`'s `z1` (`faces`), the
                    // source the face the base offset names (`page_face`),
                    // and the tile-offset increments stay 0 — the faces are
                    // inside one tile. The `DstId` tile counter goes back to
                    // the `Setdst` tile as the whole-tile arm does, so a
                    // loop's trips land in the same slot. `SetDatValid` is
                    // the broadcast MOP's 0: `DstId` is not a bank the Matrix
                    // Unit waits on.
                    out.push(qencode::set_dst_tile_face_row_idx(QUASAR_TILE_SEL, QUASAR_ENGINE_UNP_A, state.dst_tile).map_err(quasar_unusable)?);
                    out.push(
                        qencode::UnpacrDestFace::ZERO
                            .dst_face_idx(state.faces[u].1)
                            .src_face_idx(state.page_face[u])
                            .dst_tile_offset_idx_inc(0)
                            .src_tile_offset_idx_inc(0)
                            .buffer_descriptor_table_sel(quasar_unpack_bd(unit))
                            .set_dat_valid(0)
                            .encode()
                            .map_err(quasar_unusable)?,
                    );
                    state.face_run[u] = false;
                } else {
                    if unit != 0 || flip || count != QUASAR_TILE_ELEMENTS {
                        return Err(quasar_shape("an unpack that is not one tile into `DstId`"));
                    }
                    // `_llk_unpack_unary_operand_to_dest_`: the L1 tile counter
                    // is set from the page (`quasar_named_page` above) and the `DstId`
                    // tile counter is reset to the `Setdst` tile here, so a
                    // loop's trips land in the same slot; the instruction then
                    // advances both counters by one.
                    out.push(qencode::set_dst_tile_face_row_idx(QUASAR_TILE_SEL, QUASAR_ENGINE_UNP_A, state.dst_tile).map_err(quasar_unusable)?);
                    out.push(qencode::unpacr_dest_tile_inc(1, 1, QUASAR_UNPACK_BD, 0).map_err(quasar_unusable)?);
                }
            }
            Op::UnpacrFace { unit, dst_face, src_face, dvalid } => {
                // tt-metal's binary-broadcast MOP
                // (`llk_unpack_binary_broadcast_operands.h:120`): one
                // `TT_UNPACR1_FACE(0 /*Dst Face Idx*/, srcb_face_index(face),
                // 0, 0, buf_desc_id, 1 /*Set Dvalid*/)` per face. The faces
                // are the instruction's own operands — this op carries them,
                // so neither the `SETADCZW` face walk nor the run's end
                // decides them here — and `SetDatValid` publishes the bank on
                // every post, the handover the ELW's per-face `CLR_SRCB_VLD`
                // spends (`set_last_inner_loop_instr`,
                // `llk_math_eltwise_binary_broadcast.h:91-97`).
                if unit > 1 {
                    return Err(quasar_shape("an unpacker other than 0 or 1"));
                }
                quasar_unpack_src(
                    out,
                    unit,
                    QUASAR_FACE_ELEMENTS,
                    dvalid,
                    (u32::from(src_face), u32::from(dst_face)),
                    false,
                    state.bd[usize::from(unit)].is_some(),
                )?;
            }
            Op::UnpacrNopSetDvalid { unit } => {
                if unit > 1 {
                    return Err(quasar_shape("an unpacker dummy-valid publication naming an unpacker other than 0 or 1"));
                }
                // tt-metal's `_llk_unpack_set_srcB_dummy_valid_`
                // (`tt_llk_quasar/llk_lib/llk_unpack_common.h:128-131`):
                // `TTI_UNPACR_NOP(UNP_B, 1 /*Set_Dvalid*/, 0, 0, 0, UNP_NOP)`.
                // `TT_OP_UNPACR_NOP` (`tt_llk_quasar/common/inc/ckernel_ops.h:1210-1211`)
                // packs `(Unpacker_Select << 8) + (Set_Dvalid << 7) +
                // (Stall_Cntrl << 5) + (Bank_Clr_Ctrl << 4) +
                // (Src_ClrVal_Ctrl << 2) + (Nop_type << 0)` under op 0x43
                // (`instructions/assembly.yaml:4646`: `Unpacker_Select` bits
                // 8-9 — `2'b1x` is RESERVED — `Set_Dvalid` bit 7, `Nop_type`
                // bits 0-1, where 2 is the set-Dvalid NOP whose implied format
                // is `UNPACKER<0/1>_REG0_OUT_DATA_FORMAT`). `UNP_NOP` is 0x2
                // (`common/inc/ckernel_instr_params.h:67`; the params header
                // and the yaml disagree on the name, not the value). Quasar's
                // form has no `UNP_ZEROSRC` — that is Blackhole's — so the
                // clear fields, which the yaml marks valid only for
                // `UNP_CLR_SRC`, stay 0, and there is no `STALLWAIT` in front:
                // the lowering's `WaitSrcValid` on the math thread is the
                // fence (`transpose_dst`, lower.rs:3501-3506). The lowering
                // publishes both banks (unit 1 then unit 0, lower.rs:2349-2350)
                // because `transpose_dst` reads `SrcB` and `SrcA`; `unit` is
                // the instruction's own `Unpacker_Select`.
                out.push(
                    qencode::UnpacrNop::ZERO
                        .unpacker_select(u32::from(unit))
                        .set_dvalid(1)
                        .stall_cntrl(0)
                        .bank_clr_ctrl(0)
                        .src_clr_val_ctrl(0)
                        .nop_type(2)
                        .encode()
                        .map_err(quasar_unusable)?,
                );
            }
            Op::CbWait { cb, n } => {
                out.asm(|a| rv::cb::wait_front(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2]))?;
            }
            Op::CbPop { cb, n } => {
                out.push(qbackend::stallwait(qbackend::block::SYNC, idle).map_err(quasar_unusable)?);
                out.asm(|a| {
                    // The cb's pop is a store, which a pushed `STALLWAIT` does
                    // not hold back: `tensix_sync` retires this hart's queued
                    // instructions before the page is handed back.
                    rv::coprocessor_done_quasar(a);
                    rv::cb::pop_front(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2, reg::T6])
                })?;
            }
            Op::SemPost { sem } => {
                out.extend(qbackend::post_after(quasar_semaphore(sem)?, idle));
            }
            Op::SemWait { sem, .. } => {
                out.extend(qbackend::take_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_ZERO, block, idle));
            }
            Op::SemWaitNoGet { sem, .. } => {
                out.extend(qbackend::wait_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_ZERO, block, idle));
            }
            Op::SemGet { sem } => {
                out.extend(qbackend::get_after(quasar_semaphore(sem)?, idle));
            }
            Op::SemWaitFree { sem } => {
                out.extend(qbackend::wait_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_MAX, block, idle));
            }
            // `Op::TensixSync`: the producer's done-check, placed by reg_sync
            // between `L1WaitFree` and `L1Post` on every L1-carried edge
            // (reg_sync.rs:1082), so the engine work the flag announces is
            // retired before the flag is set. A RISC store cannot be ordered
            // after the engine by a pushed `STALLWAIT` (op.rs:534-541), which
            // is why the check exists. Quasar's spelling is `tensix_sync()`:
            // a store to `pc_buf_base[1]` and the read-back that "will block
            // until we're idle" (`tt_llk_quasar/common/inc/ckernel.h:150-159`);
            // `pc_buf_base` is `PC_BUF_BASE` (`ckernel.h:43`), `PCBUFFER_BASE`
            // 0x0081_0000 on Quasar (`tt_metal/hw/inc/internal/tt-2xx/quasar/
            // tensix.h:65`, `tt_t6_trisc_map.h:22`; tt-isa's `Quasar::PC_BUF_BASE`,
            // `arch/quasar/mod.rs:116`), so the done word is 0x0081_0004. No
            // cfg word is involved — a plain RISC-V store/load pair, the same
            // four words as Blackhole's `done_check` (encode.rs:801, from
            // `store_blocking(&pc_buf_base[1], 0)`,
            // `tt_llk_blackhole/common/inc/ckernel.h:223-226`) against its own
            // base. [`rv::coprocessor_done_quasar`] is this transcription,
            // already carried by the `CbPop` arm above and `CbPush` below.
            Op::TensixSync => {
                out.asm(|a| {
                    rv::coprocessor_done_quasar(a);
                    Ok(())
                })?;
            }
            other => return Err(quasar_unsupported(&other)),
        }
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!("libskamandros: {status}: the Quasar unpack program ends with {} loop(s) still open", loops.len());
        return Err(status);
    }
    if !ifs.is_empty() {
        return Err(crate::status::internal_bug("encode: a Quasar unpack program ends inside an if"));
    }
    Ok(())
}

/// The math hart's program.
///
/// The SFPU reads and writes `DstId` at an address relative to the section base
/// `DEST_TARGET_REG_CFG_MATH_SEC1_Offset` holds — one section per `DstId` register,
/// 64 address units apart (`_set_dst_write_addr_`, `cmath_common.h:236-249`,
/// `64 = tile_index << get_dest_tile_size_log2(Tile32x32)`). Within a section the
/// SFPU's own counter steps by two per row pair, which is exactly the `at` the
/// lowering names, so the address the loop below emits is Blackhole's.
fn encode_math_quasar(m: &Kernel, ops: &[Op], out: &mut Stream) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    quasar_await_ready(out)?;
    // `_configure_alu_formats_` (`llk_math_common.h:80-115`) writes both width
    // bits: `Fp32_enabled` for the FPU and `SFPU_Fp32_enabled` for the SFPU's own
    // view of `DstId`. `MEASURED`: qsr refuses an SFPU `DstId` access with the second
    // bit clear (`sfpu_dest_mode: SFPU_Fp32_enabled=0`).
    let mut words = ConfigWords::new();
    config_set(&mut words, qalu::ALU_ACC_CTRL_Fp32_enabled, u32::from(!m.dst_is_16_bit))?;
    config_set(&mut words, qalu::ALU_ACC_CTRL_SFPU_Fp32_enabled, u32::from(!m.dst_is_16_bit))?;
    // `_llk_math_srcAB_hw_configure_` (`llk_math_common.h:136-144`): implied
    // SrcA/SrcB formats are disabled (this hart's SEC1 words) and the ALU
    // format spec carries both sources' register formats with overrides —
    // otherwise the simulator refuses an FPU read whose implied format
    // (from the address modifier, Tf32 for an f32 operand) disagrees with
    // the configured zero (`math_srca_format`, measured 2026-12-15). The
    // register format follows the destination width, the same mapping the
    // unpacker writes into `OUT_DATA_FORMAT` (`src_register_format`).
    {
        use tt_isa::cfg::quasar::global;
        let src_fmt = if m.dst_is_16_bit { DATA_FORMAT_BF16 } else { DATA_FORMAT_TF32 };
        config_set(&mut words, qalu::ALU_FORMAT_SPEC_REG_SrcA_val, src_fmt)?;
        config_set(&mut words, qalu::ALU_FORMAT_SPEC_REG_SrcA_override, 1)?;
        config_set(&mut words, qalu::ALU_FORMAT_SPEC_REG_SrcB_val, src_fmt)?;
        config_set(&mut words, qalu::ALU_FORMAT_SPEC_REG_SrcB_override, 1)?;
        config_set(&mut words, qalu::ALU_FORMAT_SPEC_REG0_SrcA, src_fmt)?;
        config_set(&mut words, qalu::ALU_FORMAT_SPEC_REG1_SrcB, src_fmt)?;
        // The implied-disable words (245/249, this hart's SEC1 slots) sit
        // past `ConfigWords`' Blackhole-sized table; tt-metal writes them
        // whole (`cfg[DISABLE_IMPLIED_SRCA_FMT_SEC0_Base + TRISC_ID] = 1`).
        quasar_config_fields(out, &words)?;
        quasar_config(
            out,
            &[
                (global::DISABLE_IMPLIED_SRCA_FMT_SEC1_Base.addr32(), 1),
                (global::DISABLE_IMPLIED_SRCB_FMT_SEC1_Base.addr32(), 1),
            ],
        )?;
        words = ConfigWords::new();
    }
    // `ALU_ACC_CTRL_Zero_Flag_disabled_src` (word 3) is *not* written: it resets
    // to zero, which is the value the comment above requires, and qsr refuses any
    // store to that word from a TRISC (`tensix_cfg_wr32: reg=3`,
    // `UnimplementedFunctionality`) — a simulator gap, so a program that writes
    // the same zero back would be untestable here for no gain.
    quasar_config_fields(out, &words)?;
    // `_sfpu_configure_addrmod_` (`ckernel_sfpu.h:32-45`): the SFPU's own
    // address modifier, `ADDR_MOD_7`, leaves every counter where it is — chosen
    // there precisely so it does not conflict with the A2D/matmul slots 0 and
    // 1. Every `Src`/`DstId` access names it, and it is written here rather than
    // trusted: the FPU's matmul leaves slot 0 stepping `DstId` by a row group,
    // and a `Config` word outlives the launch that wrote it.
    for field in [thread::ADDR_MOD_AB_SEC7_SrcAIncr, thread::ADDR_MOD_DST_SEC7_DestIncr] {
        quasar_config(out, &[(quasar_thread_word(field.addr32())?, 0)])?;
    }
    let idle = quasar_idle(Core::Math);
    let block = quasar_block(Core::Math);
    let mut section: Option<DstId> = None;
    let mut at = 0usize;
    let mut loops = Vec::new();
    // Each open `IfNonZero`'s unconditional skip word (`jal` to the end).
    let mut ifs: Vec<usize> = Vec::new();
    while at < ops.len() {
        out.cur_tag = at as u32;
        out.note(at, &ops[at]);
        if quasar_thread_word_op(&ops[at], out)? {
            at += 1;
            continue;
        }
        if encode_int(&ops[at], out, &mut loops, &COMPUTE_PAIRS, m.core_info())? {
            at += 1;
            continue;
        }
        match ops[at].clone() {
            Op::Repeat { len, count } => {
                let body = ops.get(at + 1..at + 1 + len as usize).ok_or({
                    let _ = at;
                    ttStatus::TT_ERROR_MATH_REPEAT_BODY
                })?;
                // Loop replay, same contract as the Blackhole arm above:
                // the body once at its base rows, a RISC-V loop around it,
                // one `INCRWC` stepping `DstId` two rows per trip, `Setrwc`
                // zeroes containing the counter on both sides.
                quasar_math_op(&Op::setrwc(0, 0, 0, false, false, false), 0, m.dst_is_16_bit, &mut section, out)?;
                open_loop(out, &mut loops, u32::from(count))?;
                // The body is compiled once but runs `count` times, so the runtime
                // Dst section at the body's start is whatever the previous trip left
                // (e.g. an `Sfpstore`'s section), not the pre-repeat value carried in
                // `section`. Reset so the first body access emits its
                // `DEST_TARGET_REG_CFG_MATH_SEC1` write *inside* the loop; otherwise
                // that write is skipped and trips 2+ read/write the wrong section.
                // The `Op::Loop` arm does the same at its head.
                section = None;
                for op in body {
                    repeat_body_op(op)?;
                    quasar_math_op(op, 0, m.dst_is_16_bit, &mut section, out)?;
                }
                quasar_math_op(&Op::incrwc(0, 0, 2), 0, m.dst_is_16_bit, &mut section, out)?;
                close_loop(out, &mut loops)?;
                quasar_math_op(&Op::setrwc(0, 0, 0, false, false, false), 0, m.dst_is_16_bit, &mut section, out)?;
                at += 1 + len as usize;
                continue;
            }
            Op::Loop { count } => {
                section = None;
                open_loop(out, &mut loops, count)?;
            }
            // The same RISC-V branch arm the unpacker carries: a `bne` over
            // the `jal` that jumps the body ([`open_if`]/[`close_if`]), the
            // TRISC's own branch for `if (x != 0)` — tt-llk quasar's
            // `cfg_rmw` `if (mask_b0 != 0)`
            // (`tt_llk_quasar/common/inc/ckernel.h:188-194`); no conditional
            // Tensix instruction exists (`instructions/assembly.yaml`).
            Op::IfNonZero { cond } => open_if(out, &mut ifs, cond)?,
            Op::EndIf => {
                close_if(out, &mut ifs)?;
                // An untaken branch leaves the runtime Dst section at its pre-If
                // value while compile-time tracking holds the body's last section;
                // the two disagree, so reset and force the next access to write.
                // The body's own first access needs no reset: an `If` runs at most
                // once and its runtime section at entry is the straight-line pre-If
                // value the tracker already holds.
                section = None;
            }
            Op::EndLoop => {
                close_loop(out, &mut loops)?;
                // A loop leaves the runtime section at its last trip's (or, for a
                // zero-trip loop, the pre-loop value), not the compile-time one;
                // reset so code after the loop writes before its next Dst access.
                section = None;
            }
            Op::SemPost { sem } => {
                out.extend(qbackend::post_after(quasar_semaphore(sem)?, idle));
            }
            Op::SemWait { sem, .. } => {
                out.extend(qbackend::take_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_ZERO, block, idle));
            }
            Op::SemWaitNoGet { sem, .. } => {
                out.extend(qbackend::wait_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_ZERO, block, idle));
            }
            Op::SemGet { sem } => {
                out.extend(qbackend::get_after(quasar_semaphore(sem)?, idle));
            }
            Op::SemWaitFree { sem } => {
                out.extend(qbackend::wait_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_MAX, block, idle));
            }
            // `Op::TensixSync`: the producer's done-check, placed by reg_sync
            // between `L1WaitFree` and `L1Post` on every L1-carried edge
            // (reg_sync.rs:1082), so the engine work the flag announces is
            // retired before the flag is set. A RISC store cannot be ordered
            // after the engine by a pushed `STALLWAIT` (op.rs:534-541), which
            // is why the check exists. Quasar's spelling is `tensix_sync()`:
            // a store to `pc_buf_base[1]` and the read-back that "will block
            // until we're idle" (`tt_llk_quasar/common/inc/ckernel.h:150-159`);
            // `pc_buf_base` is `PC_BUF_BASE` (`ckernel.h:43`), `PCBUFFER_BASE`
            // 0x0081_0000 on Quasar (`tt_metal/hw/inc/internal/tt-2xx/quasar/
            // tensix.h:65`, `tt_t6_trisc_map.h:22`; tt-isa's `Quasar::PC_BUF_BASE`,
            // `arch/quasar/mod.rs:116`), so the done word is 0x0081_0004. No
            // cfg word is involved — a plain RISC-V store/load pair, the same
            // four words as Blackhole's `done_check` (encode.rs:801, from
            // `store_blocking(&pc_buf_base[1], 0)`,
            // `tt_llk_blackhole/common/inc/ckernel.h:223-226`) against its own
            // base. [`rv::coprocessor_done_quasar`] is this transcription,
            // the one the `CbPop`/`CbPush` arms carry.
            Op::TensixSync => {
                out.asm(|a| {
                    rv::coprocessor_done_quasar(a);
                    Ok(())
                })?;
            }
            Op::Elw { bcast, .. } => {
                // tt-metal's quasar broadcast MOP
                // (`llk_math_eltwise_binary_broadcast.h:91-97`): a ROW/COL
                // broadcast's last inner-loop ELW clears `SrcB`'s dvalid
                // (`set_last_inner_loop_instr`, `CLR_SRCB_VLD`) and the last
                // face's ELW clears both banks (`set_last_outer_loop_instr`,
                // `CLR_SRCAB_VLD`). The lowering's per-face `clear` values
                // are exactly those, so a broadcast op emits them as written.
                // A `Bcast::None` chunk is not that MOP: clearing mid-chunk
                // leaves the next ELW waiting on a valid that never comes
                // again (measured: broadcast/scale timeout), so only the
                // chunk's last ELW keeps its clear — the next Setrwc or
                // semaphore op ends the chunk.
                let mut op = ops[at].clone();
                let clear = bcast != Bcast::None
                    || !ops[at + 1..]
                        .iter()
                        .take_while(|o| !matches!(o, Op::Setrwc { .. } | Op::SemPost { .. } | Op::SemWaitFree { .. } | Op::SemWait { .. }))
                        .any(|o| matches!(o, Op::Elw { .. }));
                if !clear {
                    if let Op::Elw { clear, .. } = &mut op {
                        *clear = 0;
                    }
                }
                quasar_math_op(&op, 0, m.dst_is_16_bit, &mut section, out)?;
            }
            op => quasar_math_op(&op, 0, m.dst_is_16_bit, &mut section, out)?,
        }
        at += 1;
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!("libskamandros: {status}: the Quasar math program ends with {} loop(s) still open", loops.len());
        return Err(status);
    }
    if !ifs.is_empty() {
        return Err(crate::status::internal_bug("encode: a Quasar math program ends inside an if"));
    }
    Ok(())
}

/// Point the math hart's SFPU at `reg`'s section, when it is not there already.
fn quasar_section(out: &mut Stream, section: &mut Option<DstId>, reg: DstId) -> Result<(), ttStatus> {
    if *section == Some(reg) {
        return Ok(());
    }
    quasar_config(out, &[(qalu::DEST_TARGET_REG_CFG_MATH_SEC1_Offset.addr32(), u32::from(reg) * DstId::ROWS)])?;
    *section = Some(reg);
    Ok(())
}

/// The `DstId` row an FPU instruction names.
///
/// A Quasar FPU read or write is `dest_section_base + dest_counter + operand`
/// (`move_d2a_fixed_face`, `cmath_common.h:294-297`: "MOVD2A src is relative to
/// dest_section_base + dest_counter"), and the section base is the tile
/// (`_set_dst_write_addr_by_rows_`). So the operand is the row *within* the
/// tile and the base names the tile — the same split the SFPU arms use. `at`
/// is only absolute on Blackhole, where the counter is the whole address.
fn quasar_dst_row(out: &mut Stream, section: &mut Option<DstId>, reg: DstId, at: u32, row_delta: u32) -> Result<u32, ttStatus> {
    quasar_section(out, section, reg)?;
    Ok(at + row_delta)
}

/// `SFPGT`/`SFPLE`'s value-writing form on Quasar, built from the flag form.
///
/// `vd` ends up `-1` where `vd <op> vc` holds and `0` elsewhere — the bits
/// Blackhole's `SET_VD` modifier writes. The four instructions that are not the
/// comparison itself come from `p_sfpu`: `LCONST_neg1`, `LCONST_0`, and the
/// `SFPCOMPC` that flips the lane flags (`ckernel_instr_params.h:378-388`,
/// `assembly.yaml#SFPCOMPC`).
fn quasar_compare_value(out: &mut Stream, greater: bool, fp32: bool, mod1: u32, vc: crate::kernel::LRegId, vd: crate::kernel::LRegId) -> Result<(), ttStatus> {
    // The flag-setting form: `SET_CC` (bit 0) and nothing else, which is what
    // the lowering's other comparisons use (`SFPSET_CC`).
    let _ = mod1;
    let set_cc = 1;
    let mask_on = qencode::sfpencc(3, 10).map_err(quasar_unusable)?;
    let compare = if greater {
        qencode::sfpgt(u32::from(fp32), u32::from(vc), u32::from(vd), set_cc)
    } else {
        qencode::sfple(u32::from(fp32), u32::from(vc), u32::from(vd), set_cc)
    }
    .map_err(quasar_unusable)?;
    let fill = qencode::sfpmov(qsfpu::LREG_NEG_ONE, u32::from(vd), 0).map_err(quasar_unusable)?;
    let complement = tt_isa::isa::Instruction::with_operands(&tt_isa::isa::quasar::defs::SFPCOMPC, &[]).map_err(quasar_unusable)?;
    let clear = qencode::sfpmov(qsfpu::LREG_ZERO, u32::from(vd), 0).map_err(quasar_unusable)?;
    let mask_off = qencode::sfpencc(2, 10).map_err(quasar_unusable)?;
    for instruction in [mask_on, compare, fill, complement, clear, mask_off] {
        out.push(instruction);
    }
    Ok(())
}

fn quasar_math_op(op: &Op, row_delta: u32, dst_is_16_bit: bool, section: &mut Option<DstId>, out: &mut Stream) -> Result<(), ttStatus> {
    match op.clone() {
        Op::SetDstTarget { reg } => {
            // The section mechanism: writes the Sec1 dest-target word, the
            // same register every row-naming op here routes through.
            quasar_section(out, section, reg)?;
        }
        Op::Sfpload { lreg, reg, at, dtype } => {
            quasar_section(out, section, reg)?;
            out.push(
                qencode::Sfpload::ZERO
                    .lreg_ind(u32::from(lreg))
                    .instr_mod0(lane_format(dtype))
                    .sfpu_addr_mode(QUASAR_SFPU_ADDR_MOD)
                    .done(0)
                    .dest_reg_addr(at + row_delta)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        Op::Sfpstore { lreg, reg, at, dtype } => {
            quasar_section(out, section, reg)?;
            out.push(
                qencode::Sfpstore::ZERO
                    .lreg_ind(u32::from(lreg))
                    .instr_mod0(lane_format(dtype))
                    .sfpu_addr_mode(QUASAR_SFPU_ADDR_MOD)
                    .done(0)
                    .dest_reg_addr(at + row_delta)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        Op::UnarySfp { op: UnarySfpOp::Neg, a, d } => out.push(qencode::sfpmov(u32::from(a), u32::from(d), 1).map_err(quasar_unusable)?),
        Op::UnarySfp { op: UnarySfpOp::Abs, a, d } => out.push(qencode::sfpabs(u32::from(a), u32::from(d), 1).map_err(quasar_unusable)?),
        Op::UnarySfp { op: UnarySfpOp::BitNot, a, d } => out.push(qencode::sfpnot(u32::from(a), u32::from(d)).map_err(quasar_unusable)?),
        Op::LaneConst { lreg, bits } => {
            for i in tt_isa::arch::quasar::sfpu::load_f32(u32::from(lreg), bits).map_err(quasar_unusable)? {
                out.push(i);
            }
        }
        // The lane-register set. tt-metal builds its SFPU elementwise ops from
        // these, and `SFPMAD` covers add, subtract and multiply too (with `VC`
        // the constant one, or zero for the product), so these sequences follow
        // Blackhole's encoder instruction for instruction.
        Op::BinarySfp { op: BinarySfpOp::Add, a, b, d } => out.push(qsfpu::add(u32::from(a), u32::from(b), u32::from(d)).map_err(quasar_unusable)?),
        Op::BinarySfp { op: BinarySfpOp::Sub, a, b, d } => out.push(qsfpu::sub(u32::from(a), u32::from(b), u32::from(d)).map_err(quasar_unusable)?),
        Op::BinarySfp { op: BinarySfpOp::Mul, a, b, d } => out.push(qsfpu::mul(u32::from(a), u32::from(b), u32::from(d)).map_err(quasar_unusable)?),
        Op::BinarySfp { op: BinarySfpOp::BitAnd, a, b, d } => {
            // Quasar's `SFPAND` is the in-place form `VD = VD & VC`: move the
            // first operand in, then and the second into it.
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpand(u32::from(b), u32::from(d)).map_err(quasar_unusable)?);
        }
        Op::BinarySfp { op: BinarySfpOp::BitOr, a, b, d } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpor(u32::from(b), u32::from(d)).map_err(quasar_unusable)?);
        }
        Op::BinarySfp { op: BinarySfpOp::BitXor, a, b, d } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpxor(u32::from(b), u32::from(d)).map_err(quasar_unusable)?);
        }
        Op::BinarySfp { op: BinarySfpOp::Shl, a, b, d } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpshft(0, u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
        }
        Op::BinarySfp { op: BinarySfpOp::Shr, a, b, d } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            // A negative amount is the logical right shift; `SFPIADD`'s
            // two's-complement form negates the amount in its own lane.
            out.push(qencode::sfpiadd(0, qsfpu::LREG_ZERO, u32::from(b), 6).map_err(quasar_unusable)?);
            out.push(qencode::sfpshft(0, u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
        }
        Op::BinarySfp { op: BinarySfpOp::IAdd, a, b, d } => {
            out.push(qencode::sfpmov(u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpiadd(0, u32::from(a), u32::from(d), 4).map_err(quasar_unusable)?);
        }
        Op::BinarySfp { op: BinarySfpOp::ISub, a, b, d } => {
            // `VC - VD` in two's complement, with the flags left alone (6 is
            // `ARG_2SCOMP_LREG_DST | CC_NONE`). The subtrahend moves in first:
            // the instruction's own register is the minuend.
            out.push(qencode::sfpmov(u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpiadd(0, u32::from(a), u32::from(d), 6).map_err(quasar_unusable)?);
        }
        Op::BinarySfp { op: BinarySfpOp::Setexp, a, b, d } => {
            out.push(qencode::sfpmov(u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpsetexp(0, u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
        }
        Op::SfpMov { a, d } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
        }
        Op::SfpAbs { mod1, a, d } => {
            out.push(qencode::sfpabs(u32::from(a), u32::from(d), mod1).map_err(quasar_unusable)?);
        }
        Op::SfpCast { mod1, a, d } => {
            out.push(qencode::sfpcast(u32::from(a), u32::from(d), quasar_cast_mode(mod1)).map_err(quasar_unusable)?);
        }
        // Blackhole's value-writing comparison form, `SFPGT`/`SFPLE` with
        // `SET_VD` (modifier bit 3). Quasar's simulator has no encoding for it
        // (`tensix_sfpgt: instr_mod1=8`), so the same answer is built from the
        // flag form: the comparison sets the lane flags, the constant `-1` lane
        // fills the lanes it holds, `SFPCOMPC` takes the complement, and the
        // constant zero lane fills the rest. Every lane is written exactly once
        // and both writes follow the comparison, so no operand scratch is
        // needed — which matters, because the lowering's `SFPGT` destination is
        // one of the comparison's operands.
        Op::SfpGt { mod1: mod1 @ 8..=15, fp32, vc, vd } => {
            quasar_compare_value(out, true, fp32, mod1, vc, vd)?;
        }
        Op::SfpLe { mod1: mod1 @ 8..=15, fp32, vc, vd } => {
            quasar_compare_value(out, false, fp32, mod1, vc, vd)?;
        }
        Op::SfpGt { mod1, fp32, vc, vd } => {
            // Quasar's `SFPGT` names the `imm12_math` operand Blackhole's does
            // not, and its low bit selects the comparison mode: fp32 or
            // two's-complement `int32` (`assembly.yaml#SFPGT`).
            out.push(qencode::sfpgt(u32::from(fp32), u32::from(vc), u32::from(vd), mod1).map_err(quasar_unusable)?);
        }
        Op::SfpLe { mod1, fp32, vc, vd } => {
            out.push(qencode::sfple(u32::from(fp32), u32::from(vc), u32::from(vd), mod1).map_err(quasar_unusable)?);
        }
        Op::SfpExexp { mod1, a, d } => {
            out.push(qencode::sfpexexp(u32::from(a), u32::from(d), mod1).map_err(quasar_unusable)?);
        }
        Op::SfpExman { mod1, a, d } => {
            out.push(qencode::sfpexman(u32::from(a), u32::from(d), mod1).map_err(quasar_unusable)?);
        }
        Op::SfpIadd { imm, a, d, mod1 } => {
            out.push(qencode::sfpiadd(imm, u32::from(a), u32::from(d), mod1).map_err(quasar_unusable)?);
        }
        Op::SfpShft { mod1, amount, a, d } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpshft(0, u32::from(amount), u32::from(d), mod1).map_err(quasar_unusable)?);
        }
        Op::SfpSetcc { mod1, a } => {
            out.push(qencode::sfpsetcc(0, u32::from(a), mod1).map_err(quasar_unusable)?);
        }
        Op::SfpEncc { first, second, mod1 } => {
            // Quasar's `SFPENCC` names one 12-bit `imm12_math` where Blackhole
            // names a 2-bit `Imm2` and a `VD`; the lowering's `second` is the
            // zero `VD`, so the same bits are written.
            if second != 0 {
                return Err(quasar_unsupported(op));
            }
            out.push(qencode::sfpencc(first, mod1).map_err(quasar_unusable)?);
        }
        Op::SfpArecip { mod1, a, d } => {
            // Quasar spells the approximate reciprocal as `SFPNONLINEAR`
            // (`assembly.yaml`: mod1 0 = recip, 1 = recip-neg, 2 = relu,
            // 3 = sqrt, 4 = exp, 5 = tanh); the lowering emits only the
            // unconditional mode 0, the others refuse by name.
            if mod1 != 0 {
                return Err(quasar_unsupported(op));
            }
            out.push(qencode::sfpnonlinear(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
        }
        Op::SfpMul24 { upper, a, b, d } => {
            // Quasar's `SFPMUL24` (`assembly.yaml`): mod1 bit 0 selects the
            // high half, bits 2/3 the indirect-register forms the lowering
            // never emits, so the BH op's `upper` is the whole modifier.
            // tt-isa's Quasar `SFPMUL24` def carries no `lreg_c` field, but
            // the simulator decodes bits 8..11 as one and refuses anything
            // but the zero register there (`tensix_sfpmul24: lreg_c=0`,
            // measured 2026-12-15) — the plain-multiply mode's `VC = LREG_ZERO`
            // requirement, same as Blackhole's. Set the field the def omits.
            let w = qencode::sfpmul24(u32::from(a), u32::from(b), u32::from(d), u32::from(upper)).map_err(quasar_unusable)?;
            out.push(tt_isa::isa::Instruction::new(w.word() | (qsfpu::LREG_ZERO << 8), w.def()));
        }
        Op::SfpStochRnd { mod1, a, d } => {
            // The same conversion-mode modifier on both chips (`SFP_STOCH_RND`
            // in Quasar's `assembly.yaml`). The descale source is the zero
            // register here: the Quasar simulator refuses `lreg_b=0`
            // (`tensix_sfp_stoch_rnd`, measured 2026-12-15) where Blackhole's
            // refuses the non-zero form.
            out.push(
                qencode::SfpStochRnd::ZERO
                    .rnd_mode(0)
                    .imm8_math(0)
                    .lreg_b(qsfpu::LREG_ZERO)
                    .lreg_c(u32::from(a))
                    .lreg_dest(u32::from(d))
                    .instr_mod1(mod1)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        Op::SfpMad { mod1, a, b, c, d } => {
            out.push(
                qencode::Sfpmad::ZERO
                    .lreg_a(u32::from(a))
                    .lreg_b(u32::from(b))
                    .lreg_c(u32::from(c))
                    .lreg_dest(u32::from(d))
                    .instr_mod1(mod1)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        // The Matrix Unit. `MVMUL` carries the destination row, the
        // address-modifier index, the `instr_mod19` code and the two
        // `clear_dvalid` bits, and the lowering's fields map across one for
        // one. `instr_mod19` is 0 — a full four-row-band write. The *walk* is
        // Quasar's, and lives in the lowering's Quasar arm (`quasar_matmul`):
        // one `MVMUL` writes eight `DstId` rows and does not step `DstId` by
        // itself, so the tile's rows are laid out by address modifiers 0..5
        // rather than by the `at` the MIR carries.
        Op::Mvmul { reg, at, addr_mod, flip_a, flip_b, b_transpose: _, src_banks: _ } => {
            let clear = u32::from(flip_a) | (u32::from(flip_b) << 1);
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            out.push(qencode::mvmul(clear, 0, addr_mod, row).map_err(quasar_unusable)?);
        }
        Op::Elw { op, bcast, addr_mod, clear, accum, reg, at, src_banks: _ } => {
            // `instr_mod19` is the broadcast code, the same four values as
            // Blackhole's two broadcast bits (`ELW_ARGS`, `assembly.yaml`):
            // 0 none, 1 `SrcB` column 0, 2 `SrcB` row 0, 3 both.
            let code = match bcast {
                Bcast::None => 0,
                Bcast::Row => 2,
                Bcast::Col => 1,
                Bcast::Scalar => 3,
            };
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            let encoded = match op {
                ElwOp::Add => qencode::Elwadd::ZERO.clear_dvalid(clear).dest_accum_en(u32::from(accum)).instr_mod19(code).addr_mode(addr_mod).dst(row).encode(),
                ElwOp::Sub => qencode::Elwsub::ZERO.clear_dvalid(clear).dest_accum_en(u32::from(accum)).instr_mod19(code).addr_mode(addr_mod).dst(row).encode(),
                ElwOp::Mul => qencode::Elwmul::ZERO.clear_dvalid(clear).dest_accum_en(u32::from(accum)).instr_mod19(code).addr_mode(addr_mod).dst(row).encode(),
            };
            out.push(encoded.map_err(quasar_unusable)?);
        }
        Op::Gapool { flip_src_b, flip_src_a, addr_mod, reg, at, src_banks: _ } => {
            let clear = u32::from(flip_src_a) | (u32::from(flip_src_b) << 1);
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            out.push(
                qencode::Gapool::ZERO
                    .clear_dvalid(clear)
                    // 1 is the 16x16 pool the reducer uses; Blackhole's encoding
                    // fixes the same bit (`isa::blackhole::defs::GAPOOL`'s
                    // constant field at bit 19).
                    .instr_mod19(1)
                    .pool_addr_mode(addr_mod)
                    .rsvd(0)
                    .dst(row)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        Op::Gmpool { flip_src_b, flip_src_a, addr_mod, arg_max, reg, at, src_banks: _ } => {
            // Quasar's `GMPOOL` has no argument-index field: bit 14 is reserved
            // and must be zero, where Blackhole carries `ArgMax` there.
            if arg_max != 0 {
                return Err(quasar_shape("an arg-max pool"));
            }
            let clear = u32::from(flip_src_a) | (u32::from(flip_src_b) << 1);
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            out.push(qencode::Gmpool::ZERO.clear_dvalid(clear).instr_mod19(1).pool_addr_mode(addr_mod).rsvd(0).dst(row).encode().map_err(quasar_unusable)?);
        }
        Op::Mova2d { use_dst32b_lo, src_row, addr_mod, move8_rows, reg, at } => {
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            out.push(
                qencode::Mova2D::ZERO
                    .dest_32b_lo(u32::from(use_dst32b_lo))
                    .src(src_row)
                    .addr_mode(addr_mod)
                    .instr_mod(quasar_move(MoveKind::EightOrNone, move8_rows))
                    .dst(row)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        Op::Movd2b { use_dst32b_lo, src_row, addr_mod, move8_rows, move4_rows, transpose, reg, at } => {
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            out.push(
                qencode::Movd2B::ZERO
                    .dest_32b_lo(u32::from(use_dst32b_lo))
                    .src(src_row)
                    .addr_mode(addr_mod)
                    .instr_mod(if move8_rows { 2 } else { quasar_move(MoveKind::FourOrNone, move4_rows) })
                    .transpose(u32::from(transpose))
                    .dst(row)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        Op::Movb2d { use_dst32b_lo, src_row, addr_mod, move8_rows, move4_rows, reg, at } => {
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            out.push(
                qencode::Movb2D::ZERO
                    .dest_32b_lo(u32::from(use_dst32b_lo))
                    .src(src_row)
                    .addr_mode(addr_mod)
                    .transfer_sz(if move8_rows { 2 } else { quasar_move(MoveKind::FourOrNone, move4_rows) })
                    .bcast_datum0(0)
                    .dst(row)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        Op::Movb2a { src_a_row, addr_mod, move4_rows, src_b_row } => {
            out.push(qencode::movb2_a(src_a_row, addr_mod, quasar_move(MoveKind::FourOrNone, move4_rows), src_b_row).map_err(quasar_unusable)?);
        }
        Op::Zerosrc { zero_val, write_mode, bank_mask, clear_src_b, clear_src_a } => {
            let src_mask = u32::from(clear_src_a) | (u32::from(clear_src_b) << 1);
            out.push(
                qencode::Zerosrc::ZERO
                    // The three format bits only qualify the `-inf` pattern; an
                    // fp32 `-inf` is the 8-bit-exponent form, which is what
                    // `zero_val` names here.
                    .packed_fmt(0)
                    .int_fmt(0)
                    .exp_bias(u32::from(zero_val))
                    .zero_val(u32::from(zero_val))
                    .write_mode(u32::from(write_mode))
                    .bank_mask(u32::from(bank_mask))
                    .src_mask(src_mask)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        Op::Setrwc { src_a, src_b, dst, flip_src_a, flip_src_b, dst_cr } => {
            // Quasar's `SETRWC` writes one `rwc_val` to *every* counter its
            // mask names (`SETRWC_ARGS`, `assembly.yaml`), where Blackhole's
            // carries a separate value per counter. The MIR's three values are
            // always equal (a reset), and anything else has no encoding here.
            if src_a != src_b || src_b != dst {
                let _ = (src_a, src_b, dst);
                return Err(quasar_shape("a `SETRWC` with per-counter values"));
            }
            // `bit_mask` names the counters: `SrcA`, `SrcB`, `DstId` and the
            // fidelity counter — tt-metal's `p_setrwc::SET_ABD_F`, which is
            // what `_reset_counters_` and every Blackhole `SETRWC` here set.
            // `clear_ab_vld` is the pair of data-valid clears, `rwc_cr` names
            // the Dest carriage return.
            out.push(
                qencode::setrwc(u32::from(flip_src_a) | (u32::from(flip_src_b) << 1), if dst_cr { 0b0100 } else { 0 }, src_a, 0b1111)
                    .map_err(quasar_unusable)?,
            );
        }
        Op::Incrwc { src_a, src_b, dst } => {
            out.push(qencode::incrwc(0, src_a, src_b, dst).map_err(quasar_unusable)?);
        }
        Op::ZeroaccAll { .. } => {
            // Quasar's clear-all-dest, the Blackhole instruction's twin: op
            // 0x10 with the same field layout and the same five operands in
            // the same order (`TT_OP_ZEROACC`,
            // `tt_llk_quasar/common/inc/ckernel_ops.h:1403-1404` against
            // `tt_llk_blackhole/common/inc/ckernel_ops.h:1054-1055`). Mode 3
            // is `p_zeroacc::CLR_ALL`
            // (`tt_llk_quasar/common/inc/ckernel_instr_params.h:298`), the
            // `assembly.yaml#ZEROACC` 011 "Clear all of dest"; `zeroacc()`
            // (`tt_llk_quasar/common/inc/ckernel.h:916-921`) issues the same
            // clear at kernel start. The width bit is the program's `DstId`
            // width: the pack side passes `EN_32BIT_DEST`
            // (`tt_llk_quasar/llk_lib/llk_pack_common.h:305`).
            // `clear_zero_flags`, `addr_mode` and `where` are 0 at every call
            // site: only clear mode 000 reads the counters, and CLR_ALL
            // ignores the addr mode (`llk_pack_common.h:302`). No stall
            // follows — unlike Blackhole's Matrix Unit form, Quasar's
            // `ZEROACC` issues on the math core itself
            // (`assembly.yaml#ZEROACC`'s `ex_resource: INSTISSUE`,
            // `assembly.yaml:729`) and `zeroacc()` issues none.
            out.push(Instruction::with_operands(&tt_isa::isa::quasar::defs::ZEROACC, &[3, u32::from(!dst_is_16_bit), 0, 0, 0]).map_err(quasar_unusable)?);
        }
        Op::ZeroaccSpecific { reg, row } => {
            // The per-row sibling of `ZeroaccAll` above: clear the 16-row
            // face at `row` of `DstId` register `reg`. Quasar's mode table
            // carries the same 16-row mode under the same number:
            // `p_zeroacc::CLR_16 = 0x1`
            // (`tt_llk_quasar/common/inc/ckernel_instr_params.h:293-300`),
            // and `TT_OP_ZEROACC`'s five operands pack identically to
            // Blackhole's (`tt_llk_quasar/common/inc/ckernel_ops.h:1403-1404`
            // against `tt_llk_blackhole/common/inc/ckernel_ops.h:1054-1055`;
            // `clear_mode@19 / use_32_bit_mode@18 / clear_zero_flags@17 /
            // addr_mode@14 / where@0`, `assembly.yaml#ZEROACC`). Mode 1's
            // functional model is the diagram's 16-bit form — sixteen rows
            // at `where * 16` (`ZEROACC.md`'s `ZEROACC_MODE_16_ROWS`) — so
            // `where = reg * 4 + row / 16`: `DstId::ROWS` is 64, four
            // 16-row units per register, the derivation Blackhole's arm
            // (`encode_math_op`'s `ZeroaccSpecific`) makes. Quasar's tt-llk
            // has no CLR_16 call site of its own — the pack side clears only
            // HALF/ALL (`llk_pack_common.h:164-171`) and its one specific
            // clear is the reduce scratch's mode 0 (`llk_math_reduce.h:392`)
            // — the mode is the hardware's, and the qsr simulator models it
            // (`tensix_zeroacc`'s `clear 16 rows: dst=%d` check, measured
            // 2026-12-15; it carries no one-row form).
            // `addr_mode` is the modifier the lowering programs
            // no-increment before the sweep: Quasar's `ADDR_MOD_1 = 1`
            // (`tt_llk_quasar/common/inc/ckernel_addrmod.h:160`) selects
            // `addr_mod_dest_reg_addr[1]` = `ADDR_MOD_DST_SEC1`
            // (`ckernel_addrmod.h:249-257`, word 329 + 8 * thread,
            // `cfg_defines.h:5024`), the math thread's slot is the one
            // `quasar_thread_word` maps Blackhole word 29 to, and with
            // DestIncr/DestCR/DestClear all zero (`lower.rs:1666-1673`) the
            // apply moves nothing — the rows stay absolute.
            // `clear_zero_flags` is 0 at every tt-llk call site; the width
            // bit is the program's `DstId` width (`EN_32BIT_DEST`,
            // `llk_pack_common.h:305`), and the lowering emits this op only
            // for 16-bit fills (`lower.rs:1655`), so the bit is 0 on every
            // path that reaches it. No stall follows — `ex_resource:
            // INSTISSUE` (`assembly.yaml:729`), as for `ZeroaccAll` above.
            out.push(
                Instruction::with_operands(&tt_isa::isa::quasar::defs::ZEROACC, &[1, u32::from(!dst_is_16_bit), 0, 1, u32::from(reg) * 4 + row / 16])
                    .map_err(quasar_unusable)?,
            );
        }
        Op::AluAccCtrl { fp32, zero_flag_src } => {
            // `_configure_alu_formats_` (`llk_math_common.h:81-116`) writes the
            // whole ALU block at once, the zero flags included; Quasar's word 3
            // is not modeled. `MEASURED`: qsr refuses a TRISC store to it
            // (`tensix_cfg_wr32: reg=3`), so only the width word is written,
            // which is the field these sequences switch around a `MOVD2B`/
            // `MOVB2D` pair. The deviation is the simulator's, not a choice:
            // word 3 is where tt-metal's own block write lands too.
            let _ = zero_flag_src;
            quasar_config(out, &[(qalu::ALU_ACC_CTRL_Fp32_enabled.addr32(), u32::from(fp32))])?;
        }
        Op::SrcAFormat { format } => {
            // `ALU_FORMAT_SPEC_REG_SrcA_override`/`_val`: the override is what
            // makes the manual switch take effect (word 0 on both chips).
            quasar_config(
                out,
                &[
                    (qalu::ALU_FORMAT_SPEC_REG_SrcA_override.addr32(), 1),
                    (qalu::ALU_FORMAT_SPEC_REG_SrcA_val.addr32(), format),
                ],
            )?;
        }
        Op::ThreadWord { addr, value } => {
            let at = quasar_thread_word(addr)?;
            quasar_config(out, &[(at, u32::from(value))])?;
        }
        Op::QuasarStallwait { block, waits } => {
            out.push(qbackend::stallwait(block, &waits).map_err(quasar_unusable)?);
        }
        Op::WaitMatrix => {
            // `STALLWAIT(STALL_SFPU, 0, 0, MATH)`, exactly what
            // `_llk_math_sfpu_start_` issues before the SFPU touches rows the
            // Matrix Unit has just written (`ckernel_sfpu.h:49-56`). The class
            // mask is held back until the unit drains; a semaphore circular-buffer operation
            // after this one adds its own `STALLWAIT(STALL_SYNC, MATH)`.
            out.push(qbackend::stallwait(qbackend::block::SFPU, &[qbackend::res::MATH]).map_err(quasar_unusable)?);
        }
        Op::WaitSrcValid => {
            // Quasar's transpose wait, `TTI_STALLWAIT(p_stall::STALL_MATH,
            // p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD)`
            // (`tt_llk_quasar/llk_lib/llk_math_transpose_dest.h:237`) — the
            // direct counterpart of the Blackhole arm's four-condition mask
            // (`encode_math_op`'s `WaitSrcValid`). The macro is
            // `TT_OP_STALLWAIT(stall_res, idx_2, idx_1, idx_0)`
            // (`tt_llk_quasar/common/inc/ckernel_ops.h:872-873`:
            // `(stall_res<<15) + (idx_2<<10) + (idx_1<<5) + idx_0`, op 0xa2),
            // so `MATH` (12) rides `idx_2`, `WAIT_SFPU` (= `SFPU1`, 22)
            // `idx_1` and `SRCB_VLD` (18) `idx_0`; tt-isa's
            // `stallwait(block, &[w0, w1, w2])` takes them in `idx_0..idx_2`
            // order (`arch/quasar/backend.rs:70-73`). Quasar waits on
            // `SRCB_VLD` alone — not `SRCA_VLD` as Blackhole does: `MOVD2B`
            // does not auto-wait on `SrcB[MatrixUnit.SrcBBank]`, and `MATH`
            // drains the preceding math instructions so their source-bank
            // release has landed before `SRCB_VLD` tests it
            // (`llk_math_transpose_dest.h:234-236`).
            out.push(
                qbackend::stallwait(qbackend::block::MATH, &[qbackend::res::SRCB_VLD, qbackend::res::SFPU, qbackend::res::MATH]).map_err(quasar_unusable)?,
            );
        }
        other => return Err(quasar_unsupported(&other)),
    }
    Ok(())
}

/// How many rows a `MOV*` moves, as Quasar's `instr_mod`/`transfer_sz` codes
/// (0 single row, 1 four rows, 2 eight rows; `assembly.yaml`'s `MOVD_REG`).
enum MoveKind {
    /// `MOVA2D`: eight rows when the bit is set, otherwise one.
    EightOrNone,
    /// `MOVD2A`/`MOVD2B`/`MOVB2D`: four rows when the bit is set, otherwise one.
    FourOrNone,
}

fn quasar_move(kind: MoveKind, wide: bool) -> u32 {
    match (kind, wide) {
        (MoveKind::EightOrNone, false) | (MoveKind::FourOrNone, false) => 0,
        (MoveKind::EightOrNone, true) => 2,
        (MoveKind::FourOrNone, true) => 1,
    }
}

/// The Quasar `instr_mod1` for a cast the lowering spells in Blackhole's
/// numbering.
///
/// `SFPCAST`'s table is the same on both chips for the rounding modes (`0`
/// int32 to fp32 nearest-even, `1` stochastic) and, `MEASURED` on qsr, carries
/// the sign-magnitude pair the other way round: Blackhole's `3` (two's
/// complement to sign-magnitude, `InstrModCast::INT32_2S_COMP_TO_INT_SIGN_MAGN`
/// is `2` in the enum but the hardware takes `3`, which is what
/// `lower.rs`'s integer widen uses and what the Blackhole simulator accepts)
/// is Quasar's `2`.
fn quasar_cast_mode(mod1: u32) -> u32 {
    match mod1 {
        3 => 2,
        other => other,
    }
}

/// The Quasar `Config` word a Blackhole `SETC16` `ThreadConfig` address names,
/// on the math hart.
///
/// The bit layouts are the same on both chips (both tables are generated from
/// the same field definitions), but the words are not: Blackhole gives the
/// address modifiers words 12..=19 and 28..=35 in a per-thread bank, while
/// Quasar lays 64 `ADDR_MOD_AB_SEC*`/`ADDR_MOD_DST_SEC*` words out from 264 and
/// 328 and gives thread `n` the eight slots at `8n` (`addr_mod_t::set`,
/// `ckernel_addrmod.h:258-266`: `addr_mod_src_reg_addr[i] + NUM_MATH_ADDR_MODS *
/// thread_id`). The math hart is TRISC1.
fn quasar_thread_word(addr: u16) -> Result<u16, ttStatus> {
    /// The math hart's thread id (`ckernel_trisc_id.h`: 0 unpacks, 1 does the
    /// math, 2 packs).
    const MATH: u16 = 1;
    /// `ADDR_MOD_AB_SEC0`, `ADDR_MOD_DST_SEC0` and one thread's eight slots.
    const AB0: u16 = 264;
    const DST0: u16 = 328;
    const SLOTS: u16 = 8;
    /// `FIDELITY_BASE_Phase` (`cfg::blackhole::thread`) and Quasar's per-thread
    /// `FIDELITY_BASE_SEC*`.
    const BH_FIDELITY: u16 = 11;
    const QS_FIDELITY: u16 = 260;
    /// `DISABLE_IMPLIED_SRCA_FMT` (`cfg::blackhole::thread`, word 2), the word
    /// the lowering's `transpose_dst` toggles around its manual `SrcA` format
    /// switches.
    const BH_IMPLIED_SRCA: u16 = 2;
    match addr {
        // `DEST_TARGET_REG_CFG_MATH` (word 1): the dest section base the
        // matmul epilogue resets to zero; Quasar's Sec1 word is the same
        // register (`DEST_TARGET_REG_CFG_MATH_SEC1_Offset`).
        1 => Ok(qalu::DEST_TARGET_REG_CFG_MATH_SEC1_Offset.addr32()),
        BH_FIDELITY => Ok(QS_FIDELITY + MATH),
        // `DISABLE_IMPLIED_SRCA_FMT`: the math hart's implied SrcA-format
        // disable. Quasar's equivalent is the SEC1 slot of the same field —
        // `DISABLE_IMPLIED_SRCA_FMT_SEC1_Base`, word 245, bit 0
        // (`tt_llk_quasar/common/inc/cfg_defines.h:3572-3576`; tt-isa
        // `cfg/quasar.rs:1190`) — which tt-llk spells
        // `cfg[DISABLE_IMPLIED_SRCA_FMT_SEC0_Base_ADDR32 + TRISC_ID] = 1`
        // (`llk_math_common.h:211`, TRISC1 for the math hart; this encoder's
        // preamble already writes the word). The lowering writes 1 to disable
        // the implied format and 0 to restore it (BH's
        // `llk_math_transpose_dest.h:41,140`); Quasar's own transpose never
        // re-enables it — "Implied SrcA/SrcB formats are always disabled"
        // (`llk_math_common.h:197-198`) — so the value 0 restores a state
        // tt-llk Quasar does not program. The translation maps the word and
        // carries the value; suppressing the restore is the lowering's to
        // make (lower.rs), not this table's.
        BH_IMPLIED_SRCA => Ok(qglobal::DISABLE_IMPLIED_SRCA_FMT_SEC1_Base.addr32()),
        12..=19 => Ok(AB0 + SLOTS * MATH + (addr - 12)),
        28..=35 => Ok(DST0 + SLOTS * MATH + (addr - 28)),
        _ => Err(quasar_shape("a `ThreadConfig` word with no Quasar counterpart")),
    }
}

/// The pack hart's program: one `PACR0_TILE_INC` per tile out of `DstId`
/// (`_llk_pack_mop_config_`, `llk_pack.h:27-40`).
fn encode_pack_quasar(m: &Kernel, ops: &[Op], out: &mut Stream) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    out.rv(rv::lw(reg::A6, reg::A0, crate::passes::mover::ARG_IFACE as i32 * 4));
    quasar_await_ready(out)?;
    let idle = quasar_idle(Core::Pack);
    // `(IN_DATA_FORMAT, L1_ACC)` of `THCON_PACKER0_REG0` as last written; both
    // live in the one word, so both are cached together.
    let mut in_format: Option<(u32, bool)> = None;
    // `None` means "not written yet", not "the pass-through mask": the packer's
    // `Config` outlives the program that wrote it, so a launch that inherits an
    // edge mask from the one before it must write the pass-through values
    // before it packs anything (`_llk_pack_reduce_mask_clear_`).
    let mut pack_mask: Option<PackMask> = None;
    let mut bd: Option<(CbId, u32)> = None;
    let mut loops = Vec::new();
    // Each open `IfNonZero`'s unconditional skip word (`jal` to the end).
    let mut ifs: Vec<usize> = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        out.cur_tag = index as u32;
        out.note(index, op);
        if quasar_thread_word_op(op, out)? {
            continue;
        }
        if encode_int(op, out, &mut loops, &COMPUTE_PAIRS, m.core_info())? {
            continue;
        }
        match op.clone() {
            Op::Loop { count } => {
                in_format = None;
                bd = None;
                open_loop(out, &mut loops, count)?;
            }
            // The same RISC-V branch arm the unpacker carries: a `bne` over
            // the `jal` that jumps the body ([`open_if`]/[`close_if`]), the
            // TRISC's own branch for `if (x != 0)` — tt-llk quasar's
            // `cfg_rmw` `if (mask_b0 != 0)`
            // (`tt_llk_quasar/common/inc/ckernel.h:188-194`); no conditional
            // Tensix instruction exists (`instructions/assembly.yaml`).
            Op::IfNonZero { cond } => open_if(out, &mut ifs, cond)?,
            Op::EndIf => close_if(out, &mut ifs)?,
            Op::EndLoop => close_loop(out, &mut loops)?,
            Op::CbReserve { cb, n } => {
                out.asm(|a| rv::cb::reserve_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2]))?;
            }
            Op::QuasarPackBase { cb, offset, extra } => {
                let info = &m.cbs[cb];
                let format = quasar_l1_format(info.dtype);
                if bd != Some((cb, format)) {
                    quasar_bd(out, QUASAR_PACK_BD, info.base, format)?;
                    bd = Some((cb, format));
                }
                // The lowering's page (`offset` plus a run-time page `extra`),
                // exactly as the unpack side names its source page. The write
                // pointer only moves at `CbPush`, so a block of two stores under
                // one reserve (or an indexed store to a page other than the
                // pointer's) must carry its own page in the tile counter:
                // deriving it from the write pointer wrote both tiles to page 0
                // (measured: `two_live_values_pack...` page 0 held tile 1's
                // value `-0.0`, `a_ring_returns...` all four pages wrong).
                quasar_named_page(out, set_dst_tile_word(QUASAR_ENGINE_PACK0), cb, info, offset, extra)?;
            }
            Op::SetPackConfig { dtype, mask, l1_acc } => {
                // The packer's input is the math `DstId` in the bank's own format
                // for the value's dtype — `Int32` for an integer body, the float
                // format otherwise (`data_format.cpp` `get_single_pack_src_format`)
                // — and its L1 output format is the buffer descriptor's
                // (`llk_pack_common.h:117-119`). A pack whose two formats differ
                // is the packer gasket's own conversion: tt-llk quasar programs
                // the input here and lets the descriptor's format convert it,
                // validating the pair against the Quasar Packer Format
                // Conversions table (`is_quasar_pack_reconfig_pair_supported`,
                // `cpack_common.h:108-163`, checked at
                // `llk_pack_common.h:130-132`). The pairs that table does not
                // convert stay refused by name.
                let format = quasar_dst_format(dtype, m.dst_is_16_bit);
                let out_format = quasar_l1_format(dtype);
                if !quasar_pack_gasket_converts(format, out_format) {
                    return Err(quasar_shape(&format!(
                        "a converting pack from DataFormat {format} to {out_format}, which the Quasar packer gasket does not convert"
                    )));
                }
                if in_format != Some((format, l1_acc)) {
                    // `THCON_PACKER0_REG0` holds the input format in bits 0..7 and
                    // `L1_ACC` at bit 12 (`cfg_defines.h:838-857`). tt-metal's
                    // accumulate is that one bit, RMW'd by
                    // `_llk_pack_set_l1_acc_` (`llk_pack_common.h:71-81`), which
                    // `_llk_pack_hw_configure_` clears and each accumulating
                    // caller sets per block — `packer_l1_acc(block != 0)`
                    // (`pack_l1_acc_quasar_test.cpp:302`, the matmul band's own
                    // pattern). This encoder writes whole words, so the one store
                    // places both fields: with `l1_acc` false it is the format
                    // write it always was.
                    let word = qthcon::THCON_PACKER0_REG0_IN_DATA_FORMAT.insert(0, format);
                    let word = qthcon::THCON_PACKER0_REG0_L1_ACC.insert(word, u32::from(l1_acc));
                    quasar_config(out, &[(qthcon::THCON_PACKER0_REG0_IN_DATA_FORMAT.addr32(), word)])?;
                    in_format = Some((format, l1_acc));
                }
                // `_llk_pack_reduce_mask_config_`/`_llk_pack_reduce_mask_clear_`
                // (`llk_pack_common.h:176-239`): a reduce packs a partial tile by
                // masking elements to zero. Mask0 covers every element of a row and
                // mask1 the elements that survive, selected per face-row by the
                // two-bit-per-row fields in words 56..59.
                if pack_mask != Some(mask) {
                    // Words 52 and 54 also hold the pack strides; the pack path
                    // writes whole words, so the zeros of the untouched fields
                    // are part of the value written here.
                    let (mask0, mask1) = match mask {
                        // `EDGE_MASK_ROW_ELEMENTS_NONE`: the pass-through mask
                        // `_llk_pack_reduce_mask_clear_` writes.
                        PackMask::None => (0x0000, 0x0000),
                        PackMask::Col => (0xFFFF, 0x0000),
                        // `EDGE_MASK_ROW_ELEMENTS_EXCEPT_0`: column 0 survives.
                        PackMask::Row => (0xFFFF, 0xFFFE),
                    };
                    let select = match mask {
                        PackMask::None => 0,
                        // `EDGE_MASK_FACE_ROW0_MASK_1`: row 0 of every face.
                        PackMask::Col => 0x0000_0001,
                        // `EDGE_MASK_FACE_ALL_ROWS_MASK_1`: every row.
                        PackMask::Row => 0x5555_5555,
                    };
                    quasar_config(
                        out,
                        &[
                            (52, mask0 | (mask1 << 16)),
                            // `EDGE_MASK_MODE_ZERO`: masked elements pack as
                            // zero (`cpack_common.h:55`). The rest of the word
                            // is the untilize strides, which stay 0.
                            (54, 0),
                            (56, select),
                            (57, select),
                            (58, select),
                            (59, select),
                        ],
                    )?;
                    pack_mask = Some(mask);
                }
            }
            Op::SetPackOffset { reg, at } => {
                // The `DstId` tile the packer reads; a partial tile is not lowered.
                if at != 0 {
                    return Err(quasar_shape("a pack that starts inside a tile"));
                }
                out.push(qencode::set_src_tile_face_row_idx(QUASAR_TILE_SEL, QUASAR_ENGINE_PACK0, u32::from(reg)).map_err(quasar_unusable)?);
            }
            Op::PackRows { rows, .. } => {
                if rows != DstId::ROWS {
                    return Err(quasar_shape("a pack shorter than a tile"));
                }
                out.push(qencode::pacr0_tile_inc(1, 0, QUASAR_PACK_BD, 0).map_err(quasar_unusable)?);
            }
            Op::CbPush { cb, n } => {
                out.push(qbackend::stallwait(qbackend::block::SYNC, idle).map_err(quasar_unusable)?);
                out.asm(|a| {
                    rv::coprocessor_done_quasar(a);
                    rv::cb::push_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2, reg::T6])
                })?;
            }
            Op::SemPost { sem } => {
                out.extend(qbackend::post_after(quasar_semaphore(sem)?, idle));
            }
            Op::SemWait { sem, .. } => {
                out.extend(qbackend::take_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_ZERO, quasar_block(Core::Pack), idle));
            }
            Op::SemWaitNoGet { sem, .. } => {
                out.extend(qbackend::wait_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_ZERO, quasar_block(Core::Pack), idle));
            }
            Op::SemGet { sem } => {
                out.extend(qbackend::get_after(quasar_semaphore(sem)?, idle));
            }
            Op::SemWaitFree { sem } => {
                out.extend(qbackend::wait_after(quasar_semaphore(sem)?, qbackend::cond::STALL_ON_MAX, quasar_block(Core::Pack), idle));
            }
            // `Op::TensixSync`: the producer's done-check, placed by reg_sync
            // between `L1WaitFree` and `L1Post` on every L1-carried edge
            // (reg_sync.rs:1082), so the engine work the flag announces is
            // retired before the flag is set. A RISC store cannot be ordered
            // after the engine by a pushed `STALLWAIT` (op.rs:534-541), which
            // is why the check exists. Quasar's spelling is `tensix_sync()`:
            // a store to `pc_buf_base[1]` and the read-back that "will block
            // until we're idle" (`tt_llk_quasar/common/inc/ckernel.h:150-159`);
            // `pc_buf_base` is `PC_BUF_BASE` (`ckernel.h:43`), `PCBUFFER_BASE`
            // 0x0081_0000 on Quasar (`tt_metal/hw/inc/internal/tt-2xx/quasar/
            // tensix.h:65`, `tt_t6_trisc_map.h:22`; tt-isa's `Quasar::PC_BUF_BASE`,
            // `arch/quasar/mod.rs:116`), so the done word is 0x0081_0004. No
            // cfg word is involved — a plain RISC-V store/load pair, the same
            // four words as Blackhole's `done_check` (encode.rs:801, from
            // `store_blocking(&pc_buf_base[1], 0)`,
            // `tt_llk_blackhole/common/inc/ckernel.h:223-226`) against its own
            // base. [`rv::coprocessor_done_quasar`] is this transcription,
            // the one the `CbPop`/`CbPush` arms carry.
            Op::TensixSync => {
                out.asm(|a| {
                    rv::coprocessor_done_quasar(a);
                    Ok(())
                })?;
            }
            other => return Err(quasar_unsupported(&other)),
        }
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!("libskamandros: {status}: the Quasar pack program ends with {} loop(s) still open", loops.len());
        return Err(status);
    }
    if !ifs.is_empty() {
        return Err(crate::status::internal_bug("encode: a Quasar pack program ends inside an if"));
    }
    Ok(())
}

/// Every program a Quasar launch stages: the two movers and the three compute
/// harts.
fn quasar_words_high(m: &Kernel) -> Result<Words, ttStatus> {
    let mut out = Words::default();
    encode_mover(m, Core::Reader, false, &mut out.reader)?;
    encode_mover(m, Core::Writer, true, &mut out.writer)?;
    let unpack: Vec<Op> = m.stream(Core::Unpack).collect();
    let math: Vec<Op> = m.stream(Core::Math).collect();
    let pack: Vec<Op> = m.stream(Core::Pack).collect();
    encode_unpack_quasar(m, &unpack, &mut out.t0)?;
    encode_math_quasar(m, &math, &mut out.t1)?;
    encode_pack_quasar(m, &pack, &mut out.t2)?;
    Ok(out)
}

/// Convert one role stream of encoded word ops into a final word stream.
fn stream_of_encoded(m: &Kernel, core: Core, variant: u8, allow_zero: bool) -> Stream {
    let elems: Vec<Elem> = m
        .stream(core)
        .filter_map(|op| match op {
            Op::TensixInsn { insn, variant: v } if (allow_zero && v == 0) || v == variant => Some(Elem::Tensix(insn)),
            Op::RiscvWord { word, variant: v } if (allow_zero && v == 0) || v == variant => Some(Elem::Riscv(word)),
            _ => None,
        })
        .collect();
    Stream::from_elems(elems)
}

/// Build the five final streams from the word ops a prior `lower_encode_ops`
/// pass left in the kernel.
pub(crate) fn words_of_encoded(m: &Kernel, tail: bool) -> Result<Words, ttStatus> {
    if !has_encoded_ops(m) {
        return encode_of(m, tail);
    }
    let unpack_variant = if tail { 2 } else { 1 };
    Ok(Words {
        reader: stream_of_encoded(m, Core::Reader, 0, true),
        t0: stream_of_encoded(m, Core::Unpack, unpack_variant, false),
        t1: stream_of_encoded(m, Core::Math, 0, true),
        t2: stream_of_encoded(m, Core::Pack, 0, true),
        writer: stream_of_encoded(m, Core::Writer, 0, true),
    })
}

pub(crate) fn words_both_of_encoded(m: &Kernel) -> Result<(Words, Words), ttStatus> {
    if !has_encoded_ops(m) {
        return encode_both_high(m);
    }
    let sim = Words {
        reader: stream_of_encoded(m, Core::Reader, 0, true),
        t0: stream_of_encoded(m, Core::Unpack, 1, false),
        t1: stream_of_encoded(m, Core::Math, 0, true),
        t2: stream_of_encoded(m, Core::Pack, 0, true),
        writer: stream_of_encoded(m, Core::Writer, 0, true),
    };
    let card = Words {
        reader: stream_of_encoded(m, Core::Reader, 0, true),
        t0: stream_of_encoded(m, Core::Unpack, 2, false),
        t1: stream_of_encoded(m, Core::Math, 0, true),
        t2: stream_of_encoded(m, Core::Pack, 0, true),
        writer: stream_of_encoded(m, Core::Writer, 0, true),
    };
    Ok((sim, card))
}

fn has_encoded_ops(m: &Kernel) -> bool {
    m.ops_with_kind().any(|(_, _, op)| matches!(op, Op::TensixInsn { .. } | Op::RiscvWord { .. }))
}

fn elem_op(elem: &Elem, variant: u8) -> Op {
    match elem {
        Elem::Tensix(insn) => Op::TensixInsn { insn: *insn, variant },
        Elem::Riscv(word) => Op::RiscvWord { word: *word, variant },
    }
}

fn push_elems(out: &mut Vec<(Core, Op)>, core: Core, elems: Vec<Elem>, variant: u8) {
    for elem in elems {
        let op = elem_op(&elem, variant);
        out.push((core, op));
    }
}

/// The word-lowering pass: encode the five role streams completely and replace
/// the machine ops with the explicit instruction ops `encode.rs` turns into
/// words. The simulator/card unpacker variants are tagged 1/2.
impl Kernel {
    pub(crate) fn lower_encode_ops(&mut self) -> Result<(), ttStatus> {
        let snapshot = self.clone();
        let mut out: Vec<(Core, Op)> = Vec::new();
        match snapshot.target {
            Target::Blackhole => {
                let (sim, card) = encode_both_high(&snapshot)?;
                push_elems(&mut out, Core::Reader, sim.reader.rendered(), 0);
                push_elems(&mut out, Core::Unpack, sim.t0.rendered(), 1);
                push_elems(&mut out, Core::Unpack, card.t0.rendered(), 2);
                push_elems(&mut out, Core::Math, sim.t1.rendered(), 0);
                push_elems(&mut out, Core::Pack, sim.t2.rendered(), 0);
                push_elems(&mut out, Core::Writer, sim.writer.rendered(), 0);
            }
            Target::Quasar => {
                let words = quasar_words_high(&snapshot)?;
                push_elems(&mut out, Core::Reader, words.reader.rendered(), 0);
                push_elems(&mut out, Core::Unpack, words.t0.rendered(), 0);
                push_elems(&mut out, Core::Math, words.t1.rendered(), 0);
                push_elems(&mut out, Core::Pack, words.t2.rendered(), 0);
                push_elems(&mut out, Core::Writer, words.writer.rendered(), 0);
            }
        }
        self.set_ops(out);
        Ok(())
    }
}

pub(crate) fn words_both_from_encoded(m: &Kernel) -> Result<(Words, Words), ttStatus> {
    words_both_of_encoded(m)
}

pub(crate) fn quasar_words_from_encoded(m: &Kernel) -> Result<Words, ttStatus> {
    if !has_encoded_ops(m) {
        quasar_words_high(m)
    } else {
        Ok(Words {
            reader: stream_of_encoded(m, Core::Reader, 0, true),
            t0: stream_of_encoded(m, Core::Unpack, 0, true),
            t1: stream_of_encoded(m, Core::Math, 0, true),
            t2: stream_of_encoded(m, Core::Pack, 0, true),
            writer: stream_of_encoded(m, Core::Writer, 0, true),
        })
    }
}
