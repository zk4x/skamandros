// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Machine IR to Tensix instructions.
//!
//! One [`MirOp`] is one or two instructions: a lane-register load is one
//! `SFPLOAD`, a circular-buffer operation is `SEMWAIT`+`SEMGET` or a drain wait + `SEMPOST`, and a
//! [`MirOp::Repeat`] is a RISC-V loop around its body with one `INCRWC`
//! stepping `Dst` two rows per trip (tt-metal's runtime counter step,
//! `llk_math_eltwise_binary.h:297`).
//!
//! The unpacker and packer configuration is emitted here, whole, per unit: the
//! `ThreadConfig` entries, the `Config` words, the address counters and the
//! `UNPACR`/`PACR` itself. Nothing above this module names a descriptor, a
//! stride or a `Dst` address.

use crate::ir::DType;
use crate::mir::{
    Bcast, BinarySfpOp, Cb, Core, Dst, ElwOp, IOp, MachineKernel, MirOp, PackMask, Target,
    UnarySfpOp,
};
use crate::riscv::{self as rv, Asm, reg};
use crate::status::ttStatus;
use tt_isa::arch::Arch;
use tt_isa::arch::blackhole::Blackhole;
use tt_isa::arch::blackhole::backend::{
    self, Before, ConfigWords, ThreadConfigEntry, block, cond, wait_for_packer, wait_for_unpacker0,
};
use tt_isa::arch::blackhole::noc::niu::Niu;
use tt_isa::arch::blackhole::sync::{self, Semaphore};
use tt_isa::arch::quasar::issue;
use tt_isa::arch::quasar::mailbox as quasar_mailbox;
use tt_isa::arch::quasar::{Quasar, backend as qbackend, sfpu as qsfpu};
use tt_isa::cfg::blackhole::{alu, global, pack0, thcon, thread, unpack0, unpack1};
use tt_isa::cfg::quasar::{alu as qalu, thcon as qthcon};
use tt_isa::isa::Instruction;
use tt_isa::isa::blackhole::{defs, encode};
use tt_isa::isa::quasar::encode as qencode;

/// The GPR the configuration program stages each word through.
pub const SCRATCH_GPR: u32 = 8;
/// `fence iorw, iorw`: the L0-data-cache invalidation every L1 poll needs
/// (`MemoryOrdering.md`, "L0 data cache"; tt-metal spells it
/// `invalidate_l1_cache`, `tt-1xx/cache.h:12-15`).
const FENCE: u32 = 0x0ff0_000f;
/// Bytes in one row of FP32 `Dst`: the packer's input `Ystride` per row.
pub const DST_ROW_BYTES: u32 = 16 * 4;
/// The `AddrMod` entry that steps the packer's input Y by four rows.
pub const PACK_ADDR_MOD_NEXT_GROUP: u32 = 1;

/// One entry of a role program: a Tensix instruction (emitted as `.ttinsn`) or
/// a RISC-V instruction (emitted as itself).
///
/// A role is RISC-V code with the Tensix words inline, so a program that has to
/// read a cb pointer or run a CB sync mixes the two in one stream.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Elem {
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
    saved: Vec<u8>,
}

impl Default for Stream {
    fn default() -> Self {
        Stream {
            elems: Vec::new(),
            tags: Vec::new(),
            cur_tag: u32::MAX,
            op_text: Vec::new(),
            saved: Vec::new(),
        }
    }
}

impl Stream {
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
    /// `SKAM_IR` asks, so a production launch pays a branch.
    fn note(&mut self, index: usize, op: &MirOp) {
        if !crate::debug::listing() {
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
        self.tags
            .get(at.checked_sub(save)?)
            .copied()
            .filter(|tag| *tag != u32::MAX)
    }

    /// Append an assembled RISC-V sequence.
    fn asm(
        &mut self,
        build: impl FnOnce(&mut Asm) -> Result<(), ttStatus>,
    ) -> Result<(), ttStatus> {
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
        let mut out = Vec::with_capacity(self.elems.len() + 8);
        // The save goes in front and the restore at the end, where every
        // forward skip already lands: branches were patched with relative
        // distances, so shifting the whole body stays correct.
        out.extend(
            crate::riscv::callee_save(&self.saved)
                .into_iter()
                .map(Elem::Riscv),
        );
        out.extend_from_slice(&self.elems);
        out.extend(
            crate::riscv::callee_restore(&self.saved)
                .into_iter()
                .map(Elem::Riscv),
        );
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

    /// The encoded words, ending in `ret`. An empty program stays empty: it is
    /// not started, and a lone `ret` would make it look non-empty.
    fn words(&self) -> Result<Vec<u32>, ttStatus> {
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

/// One open [`MirOp::Loop`]: the register that counts up from zero, the register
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
fn open_loop_with(
    out: &mut Stream,
    loops: &mut Vec<OpenLoop>,
    count: u32,
    pairs: &[(u8, u8)],
) -> Result<(), ttStatus> {
    let depth = loops.len();
    let (index, limit) = *pairs.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
    out.save_if_callee((index, limit), depth);
    out.li(index, 0);
    out.li(limit, count);
    let skip = out.len();
    // Both edges are long branches: a body is not bounded by the +-4 KiB a
    // B-type branch reaches (`exp2`'s lane sequence is several KiB), so a
    // conditional skips over a `jal` that carries the displacement.
    out.rv(rv::bne(limit, reg::ZERO, 8));
    out.rv(rv::jal(reg::ZERO, 0));
    let top = out.len();
    loops.push(OpenLoop {
        index,
        limit,
        top,
        skip,
    });
    Ok(())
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
fn open_loop_reg(
    out: &mut Stream,
    loops: &mut Vec<OpenLoop>,
    reg: u8,
    pairs: &[(u8, u8)],
) -> Result<(), ttStatus> {
    let depth = loops.len();
    let (index, limit) = *pairs.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
    out.save_if_callee((index, limit), depth);
    if reg != limit {
        out.rv(rv::addi(limit, reg, 0));
    }
    out.li(index, 0);
    let skip = out.len();
    out.rv(rv::bne(limit, reg::ZERO, 8));
    out.rv(rv::jal(reg::ZERO, 0));
    let top = out.len();
    loops.push(OpenLoop {
        index,
        limit,
        top,
        skip,
    });
    Ok(())
}

/// Encode one integer-scratch op. Returns `false` when `op` is not one, so a
/// role encoder can fall through to its own instruction set.
///
/// These are the ops `lower` emits before a [`MirOp::LoopReg`] to compute a
/// bound that is not a literal: a launch argument (a scalar parameter's value),
/// this core's coordinate, or arithmetic over them. They are ordinary RISC-V,
/// the way a C kernel computes its loop bound.
///
/// `pairs` is the calling role's counter pairs: the counters a `LoopReg` opens
/// with are the role's own, so a mover's loop never lands in `t5` (its NIU
/// base) and a compute role's never lands in `a1`/`a2` unless it is the second
/// level.
fn encode_int(
    op: &MirOp,
    out: &mut Stream,
    loops: &mut Vec<OpenLoop>,
    pairs: &[(u8, u8)],
    core_info: u32,
) -> Result<bool, ttStatus> {
    match *op {
        MirOp::Li { reg, value } => out.li(reg, value),
        MirOp::LoadArg { reg, arg } => out.rv(rv::lw(reg, reg::A0, arg)),
        MirOp::Lw { reg, base, at } => out.rv(rv::lw(reg, base, at)),
        // A register arithmetic step over a loaded word. tt-metal's blocking
        // store consumes its reload this way (`ckernel.h:213`):
        // `and x0, x0, raw` — any op that reads the load holds the pipeline.
        MirOp::Addi { d, s, imm } => out.rv(rv::addi(d, s, imm)),
        // A full fence: the `MOP_CFG` words must be visible to the expander
        // before the `MOP` that reads them reaches it (`tt-firmware`'s
        // `load_mop_config` is the nine stores and then its `publish()`).
        MirOp::Fence => out.rv(FENCE),
        // A word store. Plain RISC-V, so every role encodes it the same way;
        // the unpacker and packer programs used to refuse it only because no
        // program had asked them to store.
        MirOp::Sw { value, base, at } => out.rv(rv::sw(value, base, at)),
        // `SETC16`: one whole `ThreadConfig` word. Plain for every role, like
        // the store above; the unpacker's `CfgContextOffset` switch is one.
        MirOp::ThreadWord { addr, value } => out.push(
            backend::set_thread_entry(addr, value).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
        ),
        // A kernel semaphore written by the NoC: tt-metal's
        // `noc_semaphore_wait` / `noc_semaphore_wait_min`, whose every poll
        // invalidates the L0 data cache first (`dataflow_api.h:2114-2154`).
        // Plain RISC-V like the store above, so shared for the same reason:
        // an expand's arrival flag is polled by whatever core consumes the
        // page, which is not always the reader.
        MirOp::L1PollNonZero { base, reg } => {
            let top = out.len();
            out.rv(0x0ff0_000f);
            out.rv(rv::lw(reg, base, 0));
            // `reg = (reg == 0)`; loop while it is 1.
            out.rv(rv::sltiu(reg, reg, 1));
            let here = out.len();
            out.rv(rv::bne(reg, reg::ZERO, ((top as i32) - (here as i32)) * 4));
        }
        MirOp::L1PollBelow { base, reg, bound } => {
            let top = out.len();
            out.rv(0x0ff0_000f);
            out.rv(rv::lw(reg, base, 0));
            let here = out.len();
            out.rv(rv::bltu(reg, bound, ((top as i32) - (here as i32)) * 4));
        }
        MirOp::L1Post { at } => {
            // The address is a compile-time L1 word (`plan_cbs`), so no
            // register has to carry it across the program: load it here, set
            // the flag. The `TensixSync` immediately before this op is what
            // orders the engine work the flag announces.
            out.li(reg::T0, at);
            out.li(reg::T1, 1);
            out.rv(rv::sw(reg::T1, reg::T0, 0));
        }
        MirOp::L1WaitFree { at } => {
            // Wait until the consumer has taken the flag. Every poll flushes
            // the L0 data cache (`invalidate_l1_cache` is `fence` on
            // Blackhole): the word is written by another thread.
            out.li(reg::T0, at);
            let top = out.len();
            out.rv(FENCE);
            out.rv(rv::lw(reg::T1, reg::T0, 0));
            let here = out.len();
            out.rv(rv::bne(
                reg::T1,
                reg::ZERO,
                ((top as i32) - (here as i32)) * 4,
            ));
        }
        MirOp::L1Wait { at } => {
            // Wait for the producer's post, then take it (clear the flag),
            // exactly where `SEMWAIT`+`SEMGET` sat: before the consumer's next
            // access.
            out.li(reg::T0, at);
            let top = out.len();
            out.rv(FENCE);
            out.rv(rv::lw(reg::T1, reg::T0, 0));
            out.rv(rv::sltiu(reg::T1, reg::T1, 1));
            let here = out.len();
            out.rv(rv::bne(
                reg::T1,
                reg::ZERO,
                ((top as i32) - (here as i32)) * 4,
            ));
            out.li(reg::T1, 0);
            out.rv(rv::sw(reg::T1, reg::T0, 0));
        }
        MirOp::LoadCoord { reg, axis } => {
            out.li(reg, core_info + u32::from(axis) * 4);
            out.rv(rv::lw(reg, reg, 0));
        }
        MirOp::IArith { op, d, a, b } => match op {
            IOp::Add => out.rv(rv::add(d, a, b)),
            IOp::Sub => out.rv(rv::sub(d, a, b)),
            IOp::Mul => out.rv(rv::mul(d, a, b)),
            IOp::Div => out.rv(rv::div(d, a, b)),
            IOp::Rem => out.rv(rv::rem(d, a, b)),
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
        MirOp::Cmov { cond, a, b, d } => {
            // `d` may alias either arm (`eval` passes `d == a`), so neither arm
            // may be written before it is read: branch over both.
            out.rv(rv::bne(cond, reg::ZERO, 12));
            out.rv(rv::addi(d, b, 0));
            out.rv(rv::jal(reg::ZERO, 8));
            out.rv(rv::addi(d, a, 0));
        }
        MirOp::LoopReg { reg } => open_loop_reg(out, loops, reg, pairs)?,
        _ => return Ok(false),
    }
    Ok(true)
}

/// The absolute `Dst` row an access names: the register's base plus the offset
/// inside it, plus a repeat's iteration offset.
fn dst_row(reg: Dst, at: u32, row_delta: u32) -> u32 {
    u32::from(reg) * Dst::ROWS + at + row_delta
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
    /// The five encoded programs, in [`crate::mir::Core`] order, for a debug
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

    /// The five encoded programs, in [`crate::mir::Core`] order.
    pub fn words(&self) -> Result<[Vec<u32>; 5], ttStatus> {
        Ok([
            self.reader.words()?,
            self.t0.words()?,
            self.t1.words()?,
            self.t2.words()?,
            self.writer.words()?,
        ])
    }

    /// The Tensix instructions of the five roles, in [`crate::mir::Core`]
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
pub fn encode(m: &MachineKernel, tail: bool) -> Result<Words, ttStatus> {
    let mut out = Words::default();
    encode_mover(m, Core::Reader, false, &mut out.reader)?;
    encode_mover(m, Core::Writer, true, &mut out.writer)?;
    encode_unpack(
        &m.stream(Core::Unpack).collect::<Vec<_>>(),
        &mut out.t0,
        m.dst_is_16_bit,
        m.core_info,
        tail,
    )?;
    encode_math(
        &m.stream(Core::Math).collect::<Vec<_>>(),
        &mut out.t1,
        m.dst_is_16_bit,
        m.core_info,
    )?;
    encode_pack(
        &m.stream(Core::Pack).collect::<Vec<_>>(),
        &mut out.t2,
        m.dst_is_16_bit,
        m.core_info,
    )?;
    Ok(out)
}

/// One mover's program: its prologue, then the ops lower emitted for it.
///
/// The prologue is tt-metal's: `t5` = this NIU's base, `t3` = this tile's NOC
/// high word, `a6` = the CB interface table. The reader runs on RISCV B and the
/// writer on RISCV NC, and the two data movers use opposite NoCs
/// (`brisc_noc_id = 1 - ncrisc's`).
fn encode_mover(
    m: &MachineKernel,
    core: Core,
    outbound: bool,
    out: &mut Stream,
) -> Result<(), ttStatus> {
    let ops: Vec<MirOp> = m.stream(core).collect();
    if ops.is_empty() {
        return Ok(());
    }
    // The mover's request temporaries come from the callee-saved bank too (a
    // request that resolves its page through the launch's channel table needs
    // more registers than the caller-saved set has), so its run is bracketed.
    out.keep_callee(&[reg::S2, reg::S3, reg::S4]);
    // The copy's read plan (`RequestPlan`): page size and units per page in
    // `s10`/`s11`, held across the copy's requests.
    out.keep_callee(&[reg::S10, reg::S11]);
    if m.target == Target::Blackhole {
        // Both movers keep a software count in `s5`: the reader its reads
        // (`noc_reads_num_issued`), the writer the acknowledgements its writes
        // expect (`noc_nonposted_writes_acked`).
        out.keep_callee(&[reg::S5]);
    }
    let niu = if outbound { Niu::Noc1 } else { Niu::Noc0 };
    out.asm(|a| {
        if m.target == Target::Blackhole {
            // `t5` is the initiator's register block, `t3` this tile's own NoC
            // word; a Quasar mover has neither, so it only reads its cb table.
            a.li(reg::T5, niu.base() as u32);
            a.word(rv::lw(reg::T3, reg::A0, crate::mover::ARG_TILE as i32 * 4));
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
        a.word(rv::lw(reg::A6, reg::A0, crate::mover::ARG_IFACE as i32 * 4));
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
        if encode_int(op, out, &mut loops, &MOVER_PAIRS, m.core_info)? {
            continue;
        }
        match *op {
            MirOp::Loop { count } => open_loop_with(out, &mut loops, count, &MOVER_PAIRS)?,
            MirOp::EndLoop => close_loop(out, &mut loops)?,
            // A conditional body, opened the way a loop is: `bne` skips the
            // `jal` that jumps over the body, so the body may be long.
            MirOp::IfNonZero { cond } => {
                out.rv(rv::bne(cond, reg::ZERO, 8));
                ifs.push(out.len());
                out.rv(rv::jal(reg::ZERO, 0));
            }
            MirOp::EndIf => {
                let at = ifs
                    .pop()
                    .ok_or_else(|| crate::status::internal_bug("encode: an endif has no if"))?;
                let forward = ((out.len() as i32) - (at as i32)) * 4;
                out.patch(at, rv::jal(reg::ZERO, forward));
            }
            // `bne a, b, imm`: the back edge of a spin (a `Lw` then this).
            // One instruction, so it is the hardware's, not a macro op; the
            // L1 polls' `fence`/`lw`/`bne` triples live in `encode_int`.
            MirOp::Bne { a, b, imm } => out.rv(rv::bne(a, b, imm)),
            // tt-metal's `ncrisc_noc_reads_flushed`: every read issued has
            // answered. The counter is cumulative from reset and `issued` was
            // seeded from it when the program started, so the comparison holds
            // whatever a previous launch left behind.
            MirOp::NiuReadsFlushed { received, issued } => {
                // `Counters.md:42-43`: after writing `NOC_CMD_CTRL`, read it
                // back before the first counter read, or the counter read may
                // be ordered before the issue and see a stale value.
                // `SKAM_NO_FENCE` is the control that omits it (see `fence`).
                if fence {
                    out.rv(rv::lw(
                        reg::T4,
                        reg::T5,
                        tt_isa::arch::blackhole::noc::niu::initiator::CMD_CTRL as i32,
                    ));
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
            MirOp::NiuWritesFlushed {
                acked,
                issued,
                outstanding,
            } => {
                if fence {
                    out.rv(rv::lw(
                        reg::T4,
                        reg::T5,
                        tt_isa::arch::blackhole::noc::niu::initiator::CMD_CTRL as i32,
                    ));
                }
                let top = out.len();
                out.rv(rv::lw(reg::T4, reg::T5, acked));
                out.rv(rv::bne(reg::T4, issued, 8));
                let skip = out.len();
                out.rv(rv::jal(reg::ZERO, 0));
                out.rv(rv::lw(reg::T4, reg::T5, outstanding));
                out.rv(rv::andi(reg::T4, reg::T4, 0xFF));
                let seen = out.len();
                out.rv(rv::beq(
                    reg::T4,
                    reg::ZERO,
                    ((top as i32) - (seen as i32)) * 4,
                ));
                let wait = out.len();
                out.rv(rv::lw(reg::T4, reg::T5, outstanding));
                out.rv(rv::andi(reg::T4, reg::T4, 0xFF));
                let here = out.len();
                out.rv(rv::bne(
                    reg::T4,
                    reg::ZERO,
                    ((wait as i32) - (here as i32)) * 4,
                ));
                let done = out.len();
                out.patch(
                    skip,
                    rv::jal(reg::ZERO, ((done as i32) - (skip as i32)) * 4),
                );
            }
            MirOp::Increment { reg } => out.rv(rv::addi(reg, reg, 1)),
            MirOp::Addi { d, s, imm } => out.rv(rv::addi(d, s, imm)),
            // A Quasar mover's NoC: the command buffer is written through RoCC
            // instructions, and the completion test is the overlay's own counter.
            MirOp::CmdbufWrReg {
                buffer,
                register,
                value,
            } => out.rv(issue::cmdbuf_wr_reg(buffer, register, value)),
            MirOp::CmdbufIssue { buffer } => out.rv(issue::cmdbuf_issue(buffer)),
            MirOp::RoccPoll { write, reg } => {
                let top = out.len();
                out.rv(if write {
                    issue::scmdbuf_wr_sent(reg)
                } else {
                    issue::scmdbuf_tr_ack(reg)
                });
                let here = out.len();
                out.rv(rv::bne(reg, reg::ZERO, ((top as i32) - (here as i32)) * 4));
            }
            // The cb operations are ordinary ops of the machine kernel: the
            // lowering puts each one on the core that performs it. (The L1
            // polls live in `encode_int` for the same reason.)
            MirOp::CbReserve { cb, n } => out.asm(|a| {
                rv::cb::reserve_back(a, reg::A6, u32::from(cb.0), n, [reg::T0, reg::T1, reg::T2])?;
                Ok(())
            })?,
            MirOp::CbPush { cb, n } => out.asm(|a| {
                rv::cb::push_back(
                    a,
                    reg::A6,
                    u32::from(cb.0),
                    n,
                    [reg::T0, reg::T1, reg::T2, reg::T6],
                )?;
                Ok(())
            })?,
            MirOp::CbWait { cb, n } => out.asm(|a| {
                rv::cb::wait_front(a, reg::A6, u32::from(cb.0), n, [reg::T0, reg::T1, reg::T2])?;
                Ok(())
            })?,
            MirOp::CbPop { cb, n } => out.asm(|a| {
                rv::cb::pop_front(
                    a,
                    reg::A6,
                    u32::from(cb.0),
                    n,
                    [reg::T0, reg::T1, reg::T2, reg::T6],
                )?;
                Ok(())
            })?,
            other => {
                let _ = other;
                let status = ttStatus::TT_ERROR_MOVER_PROGRAM;
                eprintln!(
                    "libskamandros: {status}: the mover program has no encoding for {other:?}"
                );
                return Err(status);
            }
        }
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!(
            "libskamandros: {status}: the mover program ends with {} loop(s) still open",
            loops.len()
        );
        return Err(status);
    }
    if !ifs.is_empty() {
        return Err(crate::status::internal_bug(
            "encode: a mover program ends inside an if",
        ));
    }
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
pub fn setup(
    sems: &[(u8, u8)],
    l1_sem_base: u32,
    l1_sem_init: &[u8],
) -> Result<Vec<u32>, ttStatus> {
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
fn encode_mop_sync(out: &mut Stream) -> Result<(), ttStatus> {
    let done = match <Blackhole as Arch>::SPECIALS {
        tt_isa::arch::Specials::Blackhole(s) => s.mop_expander_done_check,
        tt_isa::arch::Specials::Quasar => {
            return Err(crate::status::internal_bug(
                "encode: a MOP sync reached a Quasar machine kernel",
            ));
        }
    };
    out.li(reg::T0, done as u32);
    out.rv(rv::sw(reg::ZERO, reg::T0, 0));
    out.rv(rv::lw(reg::T1, reg::T0, 0));
    out.rv(rv::andi(reg::T1, reg::T1, 0));
    Ok(())
}

fn encode_tensix_sync(out: &mut Stream) -> Result<(), ttStatus> {
    let done = match <Blackhole as Arch>::SPECIALS {
        tt_isa::arch::Specials::Blackhole(s) => s.coprocessor_done_check,
        tt_isa::arch::Specials::Quasar => {
            return Err(crate::status::internal_bug(
                "encode: a Tensix sync reached a Quasar machine kernel",
            ));
        }
    };
    out.li(reg::T0, done as u32);
    out.rv(rv::sw(reg::ZERO, reg::T0, 0));
    out.rv(rv::lw(reg::T1, reg::T0, 0));
    out.rv(rv::andi(reg::T1, reg::T1, 0));
    Ok(())
}

/// `SEMINIT` each semaphore in the machine IR's table. The `Max` is the Sync
/// Unit's for every edge: back-pressure comes from the `SemWaitFree` before each
/// post, not from a per-edge maximum.
fn semaphore_init(sems: &[(u8, u8)]) -> Result<Vec<Instruction>, ttStatus> {
    let mut out = Vec::new();
    for &(index, value) in sems {
        let sem = semaphore(index)?;
        // The `Dst` lock is a one-token semaphore: `MathLock` waits until it is
        // below its maximum, and the packer's release is the get that takes it
        // back to zero. Every other semaphore is only a counter.
        // The `Dst` lock is a one-token semaphore: `MathLock` waits until it is
        // below its maximum, and the packer's release is the get that takes it
        // back to zero. Every other semaphore is only a counter.
        let max = if index == crate::lower::SEM_MATH_PACK {
            1
        } else {
            sync::MAX_VALUE
        };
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
        backend::stallwait(Before::EVERYTHING.mask(), drained)
            .map_err(|e| crate::status::internal_bug(format_args!("encode: stallwait: {e}")))?,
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

/// What one unpacker's `Config` bank currently holds, so a repeated
/// [`MirOp::UnpackConfig`] costs nothing. A `Src` config depends only on the
/// format and the haloize transpose; a `Dst` config also carries the run, the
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
    Dst {
        dtype: DType,
        elements: u32,
        row: u32,
        dst_is_16_bit: bool,
        add_dest_cntr: bool,
        ch1_z_stride: u32,
    },
}

/// What the next `UNPACR` is going to read and where it lands. The `SET*`
/// machine ops before it set these; [`MirOp::UnpackConfig`] writes the bank and
/// the descriptor, and the transfer reads them.
#[derive(Default)]
struct UnpackState {
    /// The `Dst` row an unpack with `to_src` clear lands in.
    dst_row: u32,
    /// Per unpacker (0 = `SrcA`, 1 = `SrcB`): the face `SETADCZW` chose and the
    /// element run `SETADCX` chose.
    face: [u32; 2],
    x0: [u32; 2],
    x1: [u32; 2],
    /// Per unpacker: the `Config` bank in effect.
    cfg: [Option<UnpackCfg>; 2],
    /// The `SRCA_SET_SetOvrdWithAddr` word as last written. It is its own
    /// runtime state, not part of an unpacker's config bank: a `Dst` unpack
    /// clears it, so a `Src` unpack that reuses a cached config still has to
    /// set it again. The prologue wrote it to zero (`thread_config`).
    override_set: Option<bool>,
}

fn encode_unpack(
    ops: &[MirOp],
    out: &mut Stream,
    dst_is_16_bit: bool,
    core_info: u32,
    tail: bool,
) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    // The kernel startup zeroes both `Src` banks before the first unpack:
    // tt-metal's decoded trisc0 begins with `ttzerosrc 0,0,1,3`
    // (`compute_kernel_hw_startup`/`tile_regs_acquire`). It is the unpack
    // bank's first Tensix word in the reference, so it is emitted first here.
    out.push(
        tt_isa::isa::blackhole::encode::Zerosrc::ZERO
            .negative_inf_src_a(0)
            .single_bank_matrix_unit(0)
            .both_banks(1)
            .clear_src_b(1)
            .clear_src_a(1)
            .encode()
            .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
    );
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
    out.rv(rv::lw(reg::A6, reg::A0, crate::mover::ARG_IFACE as i32 * 4));
    // A program whose every unpack config is a `Src` config never needs the
    // `SRCA_SET` toggle rewritten: the startup above sets it (`SETC16 5,4`,
    // the reference's word 5) and nothing clears it. tt-metal's
    // `_llk_unpack_hw_configure_` writes it once for exactly this reason, and
    // the reference stream has no later `SETC16` for it.
    let any_dst = ops
        .iter()
        .any(|op| matches!(*op, MirOp::UnpackConfig { to_src: false, .. }));
    // The `Src` toggle a `Loop`'s body leaves when it exits, by op position:
    // the `to_src` of the last `UnpackConfig` anywhere in the body, `None` if
    // it holds none. At the head the toggle is whatever it was before the loop
    // (the first iteration), so it is never forgotten; after `EndLoop` it is
    // the body's last write. A body that starts with `Dst` under a set toggle
    // still writes it -- the comparison is against the real value, not a
    // wildcard, so no needed write is elided.
    let mut loop_exit_toggle: Vec<Option<bool>> = vec![None; ops.len()];
    {
        let mut open: Vec<(usize, Option<bool>)> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            match *op {
                MirOp::Loop { .. } | MirOp::LoopReg { .. } => open.push((i, None)),
                MirOp::EndLoop => {
                    if let Some((at, last)) = open.pop() {
                        loop_exit_toggle[at] = last;
                    }
                }
                MirOp::UnpackConfig { to_src, .. } => {
                    for entry in open.iter_mut() {
                        entry.1 = Some(to_src);
                    }
                }
                _ => {}
            }
        }
    }
    let mut state = UnpackState {
        override_set: Some(true),
        ..UnpackState::default()
    };
    let mut loops = Vec::new();
    let mut ifs: Vec<usize> = Vec::new();
    let mut ifs: Vec<usize> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        out.cur_tag = i as u32;
        out.note(i, op);
        // The unpacker's config bank is runtime state and the cache below is
        // straight-line: at a loop head the previous execution is the loop's
        // own tail, not the instruction before it in the stream, so every
        // config in the body is rewritten on entry. A body that ends with a
        // `Src` unpack and starts with a `Dst` one is how this went wrong: the
        // second iteration's first `Dst` write was elided and
        // `SRCA_SET_SetOvrdWithAddr` stayed *set* under an unpack to `Dst`,
        // which ttsim refuses (`unpack_to_dst: SRCA_SET_SetOvrdWithAddr=1`)
        // and which the card reads as the wrong L1 address. The toggle is the
        // same runtime state, so it is forgotten with the bank.
        //
        // This sits before `encode_int` because that is what consumes
        // `LoopReg`: with the forget only in the `Loop` arm, every
        // run-time-bounded loop kept the stale bank and toggle, so a fold
        // whose body starts with a `Dst` unpack drifted from its second trip
        // on while the same body under a literal bound was exact.
        if matches!(*op, MirOp::Loop { .. } | MirOp::LoopReg { .. }) {
            state.cfg = [None, None];
        }
        if encode_int(op, out, &mut loops, &COMPUTE_PAIRS, core_info)? {
            continue;
        }
        match *op {
            MirOp::Loop { count } => open_loop(out, &mut loops, count)?,
            MirOp::IfNonZero { cond } => {
                // A conditional body is a RISC-V `bne` over a `jal` that jumps
                // the body, exactly as the mover's encoder writes it.
                out.rv(rv::bne(cond, reg::ZERO, 8));
                ifs.push(out.len());
                out.rv(rv::jal(reg::ZERO, 0));
            }
            MirOp::EndIf => {
                let at = ifs
                    .pop()
                    .ok_or_else(|| crate::status::internal_bug("encode: an endif has no if"))?;
                let forward = ((out.len() as i32) - (at as i32)) * 4;
                out.patch(at, rv::jal(reg::ZERO, forward));
            }
            MirOp::EndLoop => {
                // The loop may run zero times, so nothing its body configured
                // is in effect after it: the bank, the `Src` override and the
                // base address are all forgotten. A zero-trip loop whose body
                // configured `SrcB` and a peeled tail that reads `SrcB` right
                // after it is how this went wrong -- the tail's `UnpackConfig`
                // was elided and ttsim refused the `UNPACR` with
                // `is_uncompressed=0`.
                state.cfg = [None, None];
                if let Some(last) = loop_exit_toggle[i] {
                    state.override_set = Some(last);
                }
                close_loop(out, &mut loops)?;
            }
            MirOp::Setdst { reg } => state.dst_row = u32::from(reg) * Dst::ROWS,
            MirOp::Setadcx { unit, first, count } => {
                if count == 0 {
                    let status = ttStatus::TT_ERROR_UNPACK_ZERO_RANGE;
                    eprintln!("libskamandros: {status}: Setadcx on unit {unit} has count 0");
                    return Err(status);
                }
                let u = usize::from(unit);
                state.x0[u] = first;
                state.x1[u] = first + count - 1;
            }
            MirOp::SetadcxWord { unit, first, count } => {
                let u = usize::from(unit);
                if count == 0 {
                    let status = ttStatus::TT_ERROR_UNPACK_ZERO_RANGE;
                    eprintln!("libskamandros: {status}: SetadcxWord on unit {unit} has count 0");
                    return Err(status);
                }
                state.x0[u] = first;
                state.x1[u] = first + count - 1;
                out.push(set_adc_x_unpack(unit, first, first + count - 1)?);
            }
            MirOp::Setadczw {
                u0,
                u1,
                z0,
                z1,
                w0,
                w1,
            } => {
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
            MirOp::UnpackConfig {
                unit,
                to_src,
                dtype,
                haloize,
                add_dest_cntr,
                ch1_z_stride,
            } => {
                let u = usize::from(unit);
                let cfg = if to_src {
                    UnpackCfg::Src {
                        dtype,
                        haloize,
                        add_dest_cntr,
                        ch1_z_stride,
                    }
                } else {
                    // A `Dst` config bakes the page's element count and landing
                    // row into the descriptor, so both come from the `SETADCX`
                    // and `SETDST` in effect.
                    let elements = state.x1[u]
                        .checked_sub(state.x0[u])
                        .and_then(|span| span.checked_add(1))
                        .filter(|elements| *elements != 0)
                        .ok_or_else(|| {
                            let _ = (unit, u);
                            ttStatus::TT_ERROR_UNPACK_ZERO_ELEMENTS
                        })?;
                    UnpackCfg::Dst {
                        dtype,
                        elements,
                        row: state.dst_row,
                        dst_is_16_bit,
                        add_dest_cntr,
                        ch1_z_stride,
                    }
                };
                // `SRCA_SET_SetOvrdWithAddr`: the Src path wants it set, the Dst
                // path clear, and the unpacker reads it at execution time, so a
                // role that does both toggles it here. ttsim refuses either
                // combination otherwise. The toggle is written whenever it is
                // not already what this config wants, even when the config
                // bank itself is cached: a `Dst` unpack between two `Src`
                // unpacks clears it, and the second `Src` unpack would
                // otherwise read a page through an override it never enabled.
                let toggled = any_dst && state.override_set != Some(to_src);
                if toggled {
                    // `SRCA_SET_SetOvrdWithAddr` is a `ThreadConfig` word and
                    // the hardware only takes it as `SETC16` (ttsim refuses a
                    // config-window store of word 5: `tensix_cfg_wr32: reg=5`).
                    out.push(thread_entry(
                        thread::SRCA_SET_SetOvrdWithAddr,
                        u16::from(to_src),
                    )?);
                    state.override_set = Some(to_src);
                }
                if state.cfg[u] == Some(cfg) {
                    // The toggle is a config-unit write and the unpacker reads
                    // it when the `UNPACR` executes, so it must land before the
                    // next unpack. When the bank is rewritten below, the stall
                    // after its program commits both writes; with a cached bank
                    // (`continue`) nothing else would, and the next `Dst`
                    // unpack then reads the page through the *previous*
                    // override: ttsim refuses it as
                    // `tensix_unpacr: unpack_to_dst: SRCA_SET_SetOvrdWithAddr=1`,
                    // and the card reads a stale L1 address (the per-trip drift
                    // of a fold whose `Src`-staged operand is followed by a
                    // `Dst` page read).
                    if toggled {
                        out.push(stallwait(
                            block::UNPACKER | block::CONFIG,
                            cond::CONFIG_BUSY,
                        )?);
                    }
                    continue;
                }
                let mut words = ConfigWords::new();
                match cfg {
                    UnpackCfg::Src {
                        dtype,
                        haloize,
                        add_dest_cntr,
                        ch1_z_stride,
                    } => src_unpack_config(
                        &mut words,
                        unit,
                        dtype,
                        haloize,
                        add_dest_cntr,
                        ch1_z_stride,
                        tail,
                    )?,
                    UnpackCfg::Dst {
                        elements,
                        row,
                        add_dest_cntr,
                        ch1_z_stride,
                        ..
                    } => unpack_config(
                        &mut words,
                        elements,
                        row,
                        dtype,
                        dst_is_16_bit,
                        add_dest_cntr,
                        ch1_z_stride,
                        tail,
                    )?,
                }
                // The bank is written the way tt-metal's
                // `_llk_unpack_hw_configure_` writes it: a scalar store into
                // the `Config` window through the cfg pointer
                // (`llk_unpack_common.h`, `cfg[THCON_...]=...`). The reference
                // trisc0 stream carries no `SETDMAREG`/`WRCFG` words for it.
                for &(addr32, value) in words.words() {
                    let addr = <tt_isa::arch::blackhole::Blackhole as tt_isa::arch::Arch>::TENSIX_CFG_BASE
                        + 4 * u64::from(addr32);
                    out.li(reg::T1, addr as u32);
                    out.li(reg::T2, value);
                    out.rv(rv::sw(reg::T2, reg::T1, 0));
                }
                // The store lands before the next `UNPACR` through the
                // `STALLWAIT(STALL_UNPACK, TRISC_CFG)` the caller emits just
                // before it (`unpack_bases_together`), which is the whole wait
                // tt-metal takes for a cfg-pointer write; the reference stream
                // has no config-busy stall of its own here.
                state.cfg[u] = Some(cfg);
                continue;
            }
            MirOp::SetDmaReg {
                value,
                target,
                high,
            } => {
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
                    a.word(rv::ori(
                        reg::T1,
                        reg::T1,
                        (u32::from(target) * 2) as i32 + i32::from(high as u8),
                    ));
                    a.li(reg::T2, INSTRN_BUF);
                    a.word(rv::sw(reg::T1, reg::T2, 0));
                    Ok(())
                })?;
            }
            MirOp::Wrcfg { input, cfg } => {
                out.push(
                    backend::write_word(u32::from(input), cfg)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
            }
            MirOp::Stallwait { block, cond } => {
                out.push(
                    backend::stallwait(block, cond).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
            }
            MirOp::Mop {
                template,
                count,
                mask_lo,
            } => out.push(
                backend::mop(u32::from(template), u32::from(count), u32::from(mask_lo))
                    .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::MopCfg { mask_hi } => out.push(
                backend::mop_cfg(u32::from(mask_hi)).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::RdCfg { gpr, cfg } => out.push(
                encode::rdcfg(u32::from(gpr), u32::from(cfg))
                    .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::AddDmaReg { d, a, b } => out.push(
                encode::adddmareg(u32::from(d), u32::from(a), u32::from(b))
                    .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::Replay {
                index,
                count,
                exec,
                load,
            } => out.push(
                encode::replay(
                    u32::from(index),
                    u32::from(count),
                    u32::from(exec),
                    u32::from(load),
                )
                .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::WaitUnpacker { unit } => {
                out.push(
                    wait_for_unpacker0(Before::EVERYTHING)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
                if unit == 1 {
                    out.push(
                        tt_isa::arch::blackhole::backend::wait_for_unpacker1(Before::EVERYTHING)
                            .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                    );
                }
            }
            MirOp::WaitPacker => {
                out.push(
                    wait_for_packer(Before::EVERYTHING)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
            }
            MirOp::Nop => out.push(backend::nop()),
            MirOp::Unpacr {
                unit,
                count,
                flip,
                addr_mode,
            } => {
                if count == 0 {
                    let status = ttStatus::TT_ERROR_UNPACK_ZERO_ELEMENTS;
                    eprintln!("libskamandros: {status}: Unpacr on unit {unit} has count 0");
                    return Err(status);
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
            MirOp::UnpacrWord {
                unit,
                flip,
                addr_mode,
            } => out.push(unpack_instruction(unit, flip, addr_mode)?),
            MirOp::UnpacrNopSetDvalid { unit } => {
                if unit > 1 {
                    let status = ttStatus::TT_ERROR_UNPACR;
                    eprintln!(
                        "libskamandros: {status}: UnpacrNopSetDvalid names unpacker {unit}, which is not 0 or 1"
                    );
                    return Err(status);
                }
                // tt-metal's `_llk_unpack_set_srcb_dummy_valid_`:
                // `TTI_UNPACR_NOP(unit, 0, 0, SET_DVALID, 0, 1, 0, 0, UNP_ZEROSRC)`.
                // tt-isa's `UNPACR_NOP_ZEROSRC_BH` carries the zero source and
                // `Stall_Clr_Cntrl` (its `WaitLikeUnpacr`), but not the
                // `Set_Dvalid` bit, which the measured SETDVALID profile sets
                // together with a clearing mode ttsim refuses. The word here is
                // the one tt-metal emits, and `tensix_decode_unpacr_nop` accepts
                // it (`unpack_pop=1`, `src_clr_val_ctrl=0`).
                let nop = encode::unpacr_nop_zerosrc(u32::from(unit), 1, 0, 0)
                    .map_err(|_| ttStatus::TT_ERROR_UNPACR)?;
                out.push(Instruction::new(nop.word() | (1 << 8), nop.def()));
            }
            MirOp::CbWait { cb, n } => {
                // A circular-buffer operation can move a cb's pointer; the base words no longer
                // name the pages they were computed from.
                out.asm(|a| {
                    rv::cb::wait_front(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2])
                })?;
            }
            MirOp::CbPop { cb, n } => {
                // The page is only free once both unpackers have read it.
                out.push(
                    wait_for_unpacker0(Before::EVERYTHING)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
                // A page the Matrix Unit read is released only once its own
                // unpacker has drained too.
                out.push(
                    tt_isa::arch::blackhole::backend::wait_for_unpacker1(Before::EVERYTHING)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
                out.asm(|a| {
                    // `pop_front` is RISC-V `lw`/`sh`, which a pushed
                    // `STALLWAIT` does not hold back: without the coprocessor
                    // drain the page is acked while the `UNPACR` may still be
                    // reading it, and the producer refills it under the
                    // unpacker. The packer's push drains the same way.
                    rv::coprocessor_done(a);
                    rv::cb::pop_front(
                        a,
                        reg::A6,
                        u32::from(cb),
                        n,
                        [reg::T0, reg::T1, reg::T2, reg::T6],
                    )
                })?;
            }
            MirOp::CbReserve { cb, n } => {
                // A circular-buffer operation can move a cb's pointer; the base words no longer
                // name the pages they were computed from. The unpacker is the
                // producer here: it evaluates a computed scalar itself and
                // publishes one page per trip (`stage_computed_scalar`).
                out.asm(|a| {
                    rv::cb::reserve_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2])
                })?;
            }
            MirOp::CbPush { cb, n } => {
                // The count this push publishes says the page is *readable*.
                // `PACR` only enqueues it: the packer retires it later, so the
                // push has to wait for the pipeline to drain first, exactly as
                // `SemPost` does below ("the data a post announces must have
                // *finished*, not merely been issued"). Without the drain a
                // consumer's `cb_wait_front` can pass on the count and its
                // `UNPACR` read the page before the packer wrote it, which is
                // a value that moves between runs.
                out.push(
                    wait_for_packer(Before::EVERYTHING)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
                out.asm(|a| {
                    rv::cb::push_back(
                        a,
                        reg::A6,
                        u32::from(cb),
                        n,
                        [reg::T0, reg::T1, reg::T2, reg::T6],
                    )
                })?;
            }
            MirOp::SemPost { sem } => {
                // The data a post announces must have *finished*, not merely
                // been issued: `SEMPOST` can run as soon as the Sync Unit sees
                // it, so the pipelines that write this role's operands drain
                // first (tt-isa's `post_after`; tt-metal's
                // `tile_regs_commit`'s `STALLWAIT(PACK, MATH)`). Both unpackers
                // write `Src` here, so both drain.
                out.extend(post_after_drained(
                    cond::UNPACKER0_BUSY | cond::UNPACKER1_BUSY,
                    semaphore(sem)?,
                )?);
            }
            MirOp::SemPostBare { sem } => {
                // tt-metal's `semaphore_post` is a RISC store, not `SEMPOST`:
                // `pc_buf_base[PC_BUF_SEMAPHORE_BASE + sem] = 0`, "LSB clear →
                // SEMPOST: increment (cap at 15)" (`ckernel.h:268-277`). The
                // store is what makes the credit visible to the RISC spin
                // immediately, before the `UNPACR` it belongs to has executed.
                out.li(reg::T0, semaphore_access(sem) as u32);
                out.rv(rv::sw(reg::ZERO, reg::T0, 0));
            }
            MirOp::SemPollBelow { sem, bound } => {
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
            MirOp::SemWait { sem, .. } => {
                out.extend(sync::take(semaphore(sem)?, Before::EVERYTHING));
            }
            MirOp::SemWaitNoGet { sem, .. } => {
                out.push(sync::wait_nonzero(semaphore(sem)?, Before::EVERYTHING));
            }
            MirOp::SemGet { sem } => out.push(sync::get(semaphore(sem)?)),
            MirOp::SemWaitFree { sem } => {
                out.push(sync::wait_below_max(semaphore(sem)?, Before::EVERYTHING));
            }
            MirOp::TensixSync => encode_tensix_sync(out)?,
            MirOp::MopSync => encode_mop_sync(out)?,
            other => {
                let _ = other;
                let status = ttStatus::TT_ERROR_UNPACK_OP;
                eprintln!(
                    "libskamandros: {status}: the unpacker program has no encoding for {other:?}"
                );
                return Err(status);
            }
        }
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!(
            "libskamandros: {status}: the unpacker program ends with {} loop(s) still open",
            loops.len()
        );
        return Err(status);
    }
    Ok(())
}

/// The Tensix GPR the cb base is staged through before its `WRCFG`. GPR *n*
/// is 16-bit halves `2n` and `2n + 1` (`SETDMAREG_Immediate.md`).
pub(crate) const BASE_GPR: u32 = 24;
/// `SETDMAREG`'s opcode, fixed bits and field positions (`SETDMAREG_Immediate`):
/// `(0x45 << 24) | (NewValue << 8) | ResultHalfReg`.
const SETDMAREG: u32 = 0x4500_0000;

/// The matrix thread's `Dst` base, `DEST_TARGET_REG_CFG_MATH_Offset`
/// (`THREAD_CFG1_REG_UNION`, bits 0..12; tt-metal's
/// `DEST_TARGET_REG_CFG_MATH_Offset_ADDR32`).
const DEST_TARGET_REG_CFG_MATH_OFFSET: u16 = 1;
/// `INSTRN_BUF_BASE`: the store target that pushes a Tensix instruction. RISC-V
/// T0/T1/T2 all push their own thread through this address
/// (`PushTensixInstruction.md`); a `.ttinsn` is the same store.
const INSTRN_BUF: u32 = Blackhole::INSTRN_BUF_BASE as u32;

/// `ALU_ACC_CTRL`: the `Dst` width the whole program is built for, written
/// before any unit runs. `Fp32_enabled` is the 32-bit bank; a bf16 kernel clears
/// it. The packer writes the same value with its own config, but the SFPU and
/// the Matrix Unit read it long before the first pack — and it outlives the
/// program, so every role sets it rather than inheriting it from whatever ran
/// before.
fn alu_acc_ctrl(out: &mut Stream, dst_is_16_bit: bool) -> Result<(), ttStatus> {
    let set = config_set;
    let mut words = ConfigWords::new();
    set(
        &mut words,
        alu::ALU_ACC_CTRL_Fp32_enabled,
        u32::from(!dst_is_16_bit),
    )?;
    // `MVMUL.md`: the "keep SrcB denormals" mode must not be used.
    set(&mut words, alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0)?;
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

fn thread_entry(
    field: tt_isa::cfg::ThreadConfigField,
    value: u16,
) -> Result<Instruction, ttStatus> {
    let entry = match ThreadConfigEntry::zeroed(field.addr32()).set(field, value) {
        Ok(entry) => entry,
        Err(_) => {
            return Err(crate::status::internal_bug(format_args!(
                "encode: thread config value {value} does not fit {field:?}"
            )));
        }
    };
    match entry.encode() {
        Ok(instruction) => Ok(instruction),
        Err(e) => Err(crate::status::internal_bug(format_args!(
            "encode: a thread entry is not encodable: {e}"
        ))),
    }
}

/// Place one `Config` word, reporting a value that does not fit its field.
fn config_set(
    words: &mut ConfigWords,
    field: tt_isa::cfg::ConfigField,
    value: u32,
) -> Result<(), ttStatus> {
    words
        .set(field, value)
        .map(|_| ())
        .map_err(|e| crate::status::internal_bug(format_args!("encode: {e}")))
}

/// Stage one tile-descriptor word into the `Config` bank.
fn config_seed(words: &mut ConfigWords, at: u16, value: u32) -> Result<(), ttStatus> {
    words
        .seed(at, value)
        .map(|_| ())
        .map_err(|e| crate::status::internal_bug(format_args!("encode: {e}")))
}

/// The instructions that write `words` into `Config`, sized to fit.
fn config_program(words: &ConfigWords) -> Result<Vec<Instruction>, ttStatus> {
    let mut buf = vec![tt_isa::arch::blackhole::sfpu::nop(); words.program_len()];
    let n = match words.program(SCRATCH_GPR, &mut buf) {
        Ok(n) => n,
        Err(e) => {
            return Err(crate::status::internal_bug(format_args!(
                "encode: the config program does not fit its buffer: {e}"
            )));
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

/// The `Dst` bank's format for a value of `dtype`.
///
/// `_llk_math_srcAB_hw_configure_` turns the integer `Dst` on when the source
/// formats are Int32-compatible and the bank is 32-bit
/// (`llk_math_common.h:141-142`), and the packer then reads the bank in that
/// format (`data_format.cpp:277-279`).
fn quasar_dst_format(dtype: DType, dst_is_16_bit: bool) -> u32 {
    match dtype {
        DType::I32 => DATA_FORMAT_INT32,
        _ => dst_format(dst_is_16_bit),
    }
}

/// The `Dst` format of the whole kernel: the 16-bit bank is a bf16 element
/// (`DST_ACCUM_MODE`'s 16-bit half), the 32-bit bank is an opaque 32-bit one.
/// The unpacker's `Out_data_format`, the packer's `In_data_format` and the
/// packer's 16-bit read path all follow it.
fn dst_format(dst_is_16_bit: bool) -> u32 {
    if dst_is_16_bit {
        DATA_FORMAT_BF16
    } else {
        DATA_FORMAT_FP32
    }
}

/// The 4-bit `InDataFormat`/`OutDataFormat` codes, tt-metal's `DataFormat`:
/// `Float32` 0, `Float16` 1, `Tf32` 4, `BFloat16` 5, `Int32` 8.
///
/// `MEASURED` on ttsim rather than transcribed
/// (`metalium-rs/docs/learnings/ttsim-divergence.md` rows G and H): exactly
/// `(0, 0)`, `(0, 4)` and `(8, 8)` run to `Dst` out of the 256 pairs, and the
/// `Src` path separates 1 from 5 by the mantissa cut. The measurement agrees
/// with tt-metal's enum, which was not consulted to find it.
const DATA_FORMAT_FP32: u32 = 0;
const DATA_FORMAT_TF32: u32 = 4;
const DATA_FORMAT_BF16: u32 = 5;
/// `Bfp8_b`, tt-metal's 8-bit-exponent block float (`DataFormat::Bfp8_b = 6`).
/// The unpacker's `InDataFormat`/`OutDataFormat` are both this code point
/// (identity); the register it writes is `BF16`, or `TF32` when the `Dst` bank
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
        let status = ttStatus::TT_ERROR_DATAPATH_DTYPE;
        eprintln!(
            "libskamandros: {status}: a {} page has no unpack-to-Dst arm; it is a Src operand the Matrix Unit reads",
            dtype.name()
        );
        return Err(status);
    }
    // `In_data_format` is the L1 element's own format; the `Dst` side is the
    // kernel's one width. The lane's format (`SFPLOAD`/`SFPSTORE`) is the third
    // choice and lives in the ops.
    let fmt = l1_format(dtype);
    let dst = dst_format(dst_is_16_bit);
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
    config_set(
        words,
        thcon::THCON_SEC0_REG5_Dest_cntx0_address,
        dst_address(dst_row),
    )?;
    config_set(
        words,
        thcon::THCON_SEC0_REG5_Dest_cntx1_address,
        dst_address(dst_row),
    )?;
    config_set(words, unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 0)?;
    // The `ch1` counter walks the Dst face: tt-metal's face-transposed
    // unpack-to-`Dst` MOP steps it once per `UNPACR` (`llk_unpack_A.h:118,132-140`),
    // and the base is the tile's own `Dest_cntx` row.
    config_set(
        words,
        unpack1::UNP0_ADDR_CTRL_ZW_REG_1_Zstride,
        ch1_z_stride,
    )?;
    config_set(
        words,
        unpack0::UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr,
        u32::from(add_dest_cntr),
    )?;
    let descriptor = tile_descriptor(fmt, elements as u16, 1, 0);
    // Words 0 and 1 always; 2 and 3 only when they carry something — or when
    // `tail` says the card is the target, which needs the whole four-word
    // descriptor written because `Config` survives the program that wrote it.
    // ttsim refuses a write of the all-zero tail, which is why the two
    // variants exist.
    for (i, word) in descriptor.iter().enumerate() {
        if i < 2 || *word != 0 || tail {
            config_seed(
                words,
                thcon::THCON_SEC0_REG0_TileDescriptor.addr32() + i as u16,
                *word,
            )?;
        }
    }
    Ok(())
}

/// Configure unpacker `unit` to move a 32x32 tile's four 16x16 faces from L1
/// into `SrcA` (`unit` 0) or `SrcB` (`unit` 1), as the Matrix Unit reads them.
///
/// The `Src` side is not `Dst`: `Unpack_if_sel_cntx0` clear, no `SETADCX` run,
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
            let status = ttStatus::TT_ERROR_DATAPATH_DTYPE;
            eprintln!(
                "libskamandros: {status}: a Src unpack of dtype {dtype:?}, which has no Src register format"
            );
            return Err(status);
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
            config_set(words, thcon::THCON_SEC0_REG7_Offset_address, 0)?;
            config_set(words, thcon::THCON_SEC0_REG7_Offset_cntx1_address, 0)?;
            // The canonical word packs the face size into both halves
            // (`cunpack_common.h:916-919`: `face_dim | (face_dim << 16)`), the
            // per-context fields of the `Config` word here being those halves.
            config_set(
                words,
                thcon::THCON_SEC0_REG5_Tile_x_dim_cntx0,
                face_dim,
            )?;
            config_set(
                words,
                thcon::THCON_SEC0_REG5_Tile_x_dim_cntx1,
                face_dim,
            )?;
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
            config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx0, 1)?;
            config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx1, 1)?;
            config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx2, 1)?;
            config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx3, 1)?;
            config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx4, 1)?;
            config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx5, 1)?;
            config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx6, 1)?;
            config_set(words, thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx7, 1)?;
            config_set(words, thcon::THCON_SEC0_REG2_Haloize_mode, haloize)?;
            if dtype == DType::Bf4 {
                config_set(words, thcon::THCON_SEC0_REG2_Force_shared_exp, 1)?;
                config_set(words, unpack0::UNP0_FORCED_SHARED_EXP_shared_exp, 129)?;
            }
            config_set(words, thcon::THCON_SEC0_REG5_Dest_cntx0_address, 64)?;
            config_set(words, thcon::THCON_SEC0_REG5_Dest_cntx1_address, 64)?;
            config_set(
                words,
                unpack0::UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr,
                add_dest_cntr,
            )?;
            config_set(words, unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 0)?;
            config_set(
                words,
                unpack1::UNP0_ADDR_CTRL_ZW_REG_1_Zstride,
                ch1_z_stride,
            )?;
            thcon::THCON_SEC0_REG0_TileDescriptor
        }
        _ => {
            // Unpacker 1 takes far fewer fields: no `Dest_cntx` term, no
            // `Tile_x_dim_cntx` (the descriptor carries the width), and its
            // `Offset_address` cannot be written (reset zero).
            config_set(words, thcon::THCON_SEC1_REG2_Out_data_format, out)?;
            config_set(words, thcon::THCON_SEC1_REG2_Throttle_mode, 2)?;
            config_set(words, thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx0, 1)?;
            config_set(words, thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx1, 1)?;
            config_set(words, thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx2, 1)?;
            config_set(words, thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx3, 1)?;
            config_set(words, thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx4, 1)?;
            config_set(words, thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx5, 1)?;
            config_set(words, thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx6, 1)?;
            config_set(words, thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx7, 1)?;
            config_set(words, thcon::THCON_SEC1_REG2_Haloize_mode, haloize)?;
            if dtype == DType::Bf4 {
                config_set(words, thcon::THCON_SEC1_REG2_Force_shared_exp, 1)?;
                config_set(words, unpack1::UNP1_FORCED_SHARED_EXP_shared_exp, 129)?;
            }
            if add_dest_cntr != 0 {
                config_set(
                    words,
                    unpack1::UNP1_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr,
                    add_dest_cntr,
                )?;
            }
            config_set(
                words,
                unpack1::UNP1_ADDR_CTRL_ZW_REG_1_Zstride,
                ch1_z_stride,
            )?;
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
pub(crate) fn setrwc_word(
    src_a: u32,
    src_b: u32,
    dst: u32,
    flip_src_a: bool,
    flip_src_b: bool,
) -> Result<u32, ttStatus> {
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

/// `MOP`'s word, for a template that runs the replay buffer (`tt-metal`'s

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
    encode::replay(index, count, u32::from(exec), u32::from(load))
        .map(|i| i.word())
        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)
}

/// A `NOP`'s word, for the template slots that do nothing: `TT_OP_NOP`
/// (`0x02`, `ckernel_ops.h:376`; `defs::NOP` in tt-isa) with its reserved
/// bits clear. `0x0030_0000` is *not* a `NOP` — its opcode is `0x00`, which
/// the frontend cannot decode, so a start slot holding it wedges the tile.
pub(crate) const NOP_WORD: u32 = 0x0200_0000;

/// The `REG5_Dest_cntx0_address` that lands an unpack's first element in `Dst`
/// row `row`: `Dst` row is `OutAddr / 16 - 4`.
pub const fn dst_address(row: u32) -> u32 {
    (row + 4) * 16
}

fn set_adc_x_unpack(unit: u8, first: u32, last: u32) -> Result<Instruction, ttStatus> {
    let base = encode::Setadcxx::ZERO;
    let base = match unit {
        0 => base.u0(1),
        1 => base.u1(1),
        _ => {
            let _ = unit;
            let status = ttStatus::TT_ERROR_SETADCXX;
            eprintln!(
                "libskamandros: {status}: Setadcx names unpacker {unit}, which is not 0 or 1"
            );
            return Err(status);
        }
    };
    base.x0_val(first).x1_val(last).encode().map_err(|e| {
        let _ = e;
        ttStatus::TT_ERROR_SETADCXX
    })
}

fn set_adc_z_unpack(unit: u8, face: u32) -> Result<Instruction, ttStatus> {
    let base = encode::Setadczw::ZERO;
    let base = match unit {
        0 => base.u0(1),
        1 => base.u1(1),
        _ => {
            let _ = unit;
            let status = ttStatus::TT_ERROR_SETADCZW;
            eprintln!(
                "libskamandros: {status}: Setadczw names unpacker {unit}, which is not 0 or 1"
            );
            return Err(status);
        }
    };
    base.z0(1).z0_val(face).encode().map_err(|e| {
        let _ = e;
        ttStatus::TT_ERROR_SETADCZW
    })
}

/// `UNPACR` into `Dst` (unit 0, no `flip`) or into `SrcA`/`SrcB` (`flip` hands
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
/// A [`MirOp::Repeat`] body the loop replay can walk: an `Sfpload`/`Sfpstore`
/// whose two-row step the trip `INCRWC` provides, or a lane op with no row.
/// This is exactly the set the two producers mint (`alloc::parse_sweeps`
/// rows run `Sfpload` to `Sfpstore`, `optimize::triple` is load/op/store):
/// an FPU op names its `Dst` row absolutely, and a semaphore or a nested loop
/// would break the counter bracket, so anything else is refused rather than
/// replayed wrong. tt-metal steps those rows through `addr_mod`
/// auto-increment instead (`llk_math_eltwise_unary_sfpu.h`); this compiler's
/// sequences use slot 0 with no increment, so the counter is the only step.
fn repeat_body_op(op: &MirOp) -> Result<(), ttStatus> {
    match *op {
        MirOp::Sfpload { .. }
        | MirOp::Sfpstore { .. }
        | MirOp::LaneConst { .. }
        | MirOp::UnarySfp { .. }
        | MirOp::BinarySfp { .. }
        | MirOp::SfpMov { .. }
        | MirOp::SfpAbs { .. }
        | MirOp::SfpCast { .. }
        | MirOp::SfpExexp { .. }
        | MirOp::SfpExman { .. }
        | MirOp::SfpIadd { .. }
        | MirOp::SfpShft { .. }
        | MirOp::SfpSetcc { .. }
        | MirOp::SfpEncc { .. }
        | MirOp::SfpArecip { .. }
        | MirOp::SfpMul24 { .. }
        | MirOp::SfpMad { .. }
        | MirOp::SfpStochRnd { .. }
        | MirOp::SfpGt { .. }
        | MirOp::SfpLe { .. } => Ok(()),
        op => {
            eprintln!("libskamandros: {op:?}: a repeat body holds no rows but this op");
            Err(ttStatus::TT_ERROR_MATH_REPEAT_BODY)
        }
    }
}

fn encode_math(
    ops: &[MirOp],
    out: &mut Stream,
    dst_is_16_bit: bool,
    core_info: u32,
) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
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
        match ops[at] {
            MirOp::Repeat { len, count } => {
                let body = ops.get(at + 1..at + 1 + len as usize).ok_or_else(|| {
                    let _ = at;
                    ttStatus::TT_ERROR_MATH_REPEAT_BODY
                })?;
                // Loop replay with per-iteration row stepping. tt-metal
                // steps rows across loop replays through the shared `Dst`
                // counter: the effective row is counter + baked offset, and a
                // runtime `INCRWC` moves the counter between replays
                // (`TTI_INCRWC(p_setrwc::CR_D, ...)` between face MOP runs,
                // `llk_math_eltwise_binary.h:149-152,297`). Mirror it: a
                // `Setrwc` bracket, a RISC-V loop around the base-row body,
                // one `INCRWC` stepping `Dst` two rows per trip. The entry
                // counter is whatever the previous op left, and the trip
                // stepping must not leak into the baked rows that follow
                // (slot 0's `DestIncr` stays 0). Saves ~31 body copies per
                // repeat (the fused linear-attention frame is 92% unrolled
                // repeat bodies).
                encode_math_op(
                    &MirOp::Setrwc {
                        src_a: 0,
                        src_b: 0,
                        dst: 0,
                        flip_src_a: false,
                        flip_src_b: false,
                        dst_cr: false,
                    },
                    0,
                    dst_is_16_bit,
                    out,
                )?;
                open_loop(out, &mut loops, u32::from(count))?;
                for op in body {
                    repeat_body_op(op)?;
                    encode_math_op(op, 0, dst_is_16_bit, out)?;
                }
                encode_math_op(
                    &MirOp::Incrwc {
                        src_a: 0,
                        src_b: 0,
                        dst: 2,
                    },
                    0,
                    dst_is_16_bit,
                    out,
                )?;
                close_loop(out, &mut loops)?;
                encode_math_op(
                    &MirOp::Setrwc {
                        src_a: 0,
                        src_b: 0,
                        dst: 0,
                        flip_src_a: false,
                        flip_src_b: false,
                        dst_cr: false,
                    },
                    0,
                    dst_is_16_bit,
                    out,
                )?;
                at += 1 + len as usize;
                continue;
            }
            MirOp::Loop { count } => {
                open_loop(out, &mut loops, count)?;
                at += 1;
                continue;
            }
            MirOp::IfNonZero { cond } => {
                // A conditional body is a RISC-V `bne` over a `jal` that jumps
                // the body, exactly as the mover's encoder writes it.
                out.rv(rv::bne(cond, reg::ZERO, 8));
                ifs.push(out.len());
                out.rv(rv::jal(reg::ZERO, 0));
            }
            MirOp::EndIf => {
                let at = ifs
                    .pop()
                    .ok_or_else(|| crate::status::internal_bug("encode: an endif has no if"))?;
                let forward = ((out.len() as i32) - (at as i32)) * 4;
                out.patch(at, rv::jal(reg::ZERO, forward));
            }
            MirOp::EndLoop => {
                close_loop(out, &mut loops)?;
                at += 1;
                continue;
            }
            op => encode_math_op(&op, 0, dst_is_16_bit, out)?,
        }
        at += 1;
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!(
            "libskamandros: {status}: the math program ends with {} loop(s) still open",
            loops.len()
        );
        return Err(status);
    }
    Ok(())
}

/// One math op at `row_delta` (always zero now: repeats loop with a runtime
/// `INCRWC` step instead of unrolling, so nothing steps rows at encode time
/// anymore).
fn encode_math_op(
    op: &MirOp,
    row_delta: u32,
    dst_is_16_bit: bool,
    out: &mut Stream,
) -> Result<(), ttStatus> {
    fn bad(e: impl std::fmt::Display, op: &MirOp) -> ttStatus {
        let _ = (e, op);
        ttStatus::TT_ERROR_ENCODE
    }
    let bad_isa = |e: tt_isa::isa::EncodeError| bad(e, op);
    match *op {
        MirOp::Sfpload {
            lreg,
            reg,
            at,
            dtype,
        } => {
            let i = encode::sfpload(
                u32::from(lreg),
                lane_format(dtype),
                0,
                dst_row(reg, at, row_delta),
            )
            .map_err(bad_isa)?;
            out.push(i);
        }
        MirOp::Sfpstore {
            lreg,
            reg,
            at,
            dtype,
        } => {
            let i = encode::sfpstore(
                u32::from(lreg),
                lane_format(dtype),
                0,
                dst_row(reg, at, row_delta),
            )
            .map_err(bad_isa)?;
            out.push(i);
        }
        MirOp::LaneConst { lreg, bits } => {
            let halves = tt_isa::arch::blackhole::sfpu::load_f32(u32::from(lreg), bits)
                .map_err(|e| bad(e, op))?;
            for i in halves {
                out.push(i);
            }
        }
        MirOp::UnarySfp {
            op: UnarySfpOp::Neg,
            a,
            d,
        } => {
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 1).map_err(bad_isa)?);
        }
        MirOp::UnarySfp {
            op: UnarySfpOp::Abs,
            a,
            d,
        } => {
            out.push(encode::sfpabs(u32::from(a), u32::from(d), 1).map_err(bad_isa)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a,
            b,
            d,
        } => {
            out.push(
                tt_isa::arch::blackhole::sfpu::add(u32::from(a), u32::from(b), u32::from(d))
                    .map_err(|e| bad(e, op))?,
            );
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Sub,
            a,
            b,
            d,
        } => {
            out.push(
                tt_isa::arch::blackhole::sfpu::sub(u32::from(a), u32::from(b), u32::from(d))
                    .map_err(|e| bad(e, op))?,
            );
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a,
            b,
            d,
        } => {
            out.push(
                tt_isa::arch::blackhole::sfpu::mul(u32::from(a), u32::from(b), u32::from(d))
                    .map_err(|e| bad(e, op))?,
            );
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a,
            b,
            d,
        } => {
            out.push(encode::sfpand(u32::from(b), u32::from(a), u32::from(d), 1).map_err(bad_isa)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::BitOr,
            a,
            b,
            d,
        } => {
            out.push(encode::sfpor(u32::from(b), u32::from(a), u32::from(d), 1).map_err(bad_isa)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::BitXor,
            a,
            b,
            d,
        } => {
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpxor(u32::from(b), u32::from(d)).map_err(bad_isa)?);
        }
        MirOp::UnarySfp {
            op: UnarySfpOp::BitNot,
            a,
            d,
        } => {
            out.push(encode::sfpnot(u32::from(a), u32::from(d)).map_err(bad_isa)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Shl,
            a,
            b,
            d,
        } => {
            // `SFPSHFT` shifts its destination in place, so the value is moved
            // in first and the amount's lane is the `VC` operand.
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpshft(0, u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Shr,
            a,
            b,
            d,
        } => {
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
            // A negative amount is the logical right shift; `SFPIADD`'s
            // two's-complement form negates the amount in its own lane
            // (`VC - VD`, with `VC` the integer zero), the same step zyx's
            // `tt_sfp_integer` takes.
            out.push(
                encode::sfpiadd(0, tt_isa::arch::blackhole::sfpu::LREG_ZERO, u32::from(b), 6)
                    .map_err(bad_isa)?,
            );
            out.push(encode::sfpshft(0, u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::IAdd,
            a,
            b,
            d,
        } => {
            // `SFPIADD` adds into its destination, so one operand is moved in:
            // `VC + VD`. Modifier 4 is `CC_NONE`: the lane flags are not this
            // instruction's business.
            out.push(encode::sfpmov(u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpiadd(0, u32::from(a), u32::from(d), 4).map_err(bad_isa)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::ISub,
            a,
            b,
            d,
        } => {
            // `VC - VD` in two's complement, with the flags left alone (6 is
            // `ARG_2SCOMP_LREG_DST | CC_NONE`).
            out.push(encode::sfpmov(u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpiadd(0, u32::from(a), u32::from(d), 6).map_err(bad_isa)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Setexp,
            a,
            b,
            d,
        } => {
            // The exponent comes from the destination lane's low eight bits, so
            // it is moved in first; the sign and mantissa then come from `a`.
            out.push(encode::sfpmov(u32::from(b), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpsetexp(0, u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
        }
        MirOp::SfpGt { mod1, vc, vd, .. } => {
            out.push(encode::sfpgt(u32::from(vc), u32::from(vd), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpLe { mod1, vc, vd, .. } => {
            out.push(encode::sfple(u32::from(vc), u32::from(vd), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpMov { a, d } => {
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
        }
        MirOp::SfpAbs { mod1, a, d } => {
            out.push(encode::sfpabs(u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpCast { mod1, a, d } => {
            out.push(encode::sfpcast(u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpExexp { mod1, a, d } => {
            out.push(encode::sfpexexp(u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpExman { mod1, a, d } => {
            out.push(encode::sfpexman(u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpIadd { imm, a, d, mod1 } => {
            out.push(encode::sfpiadd(imm, u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpShft { mod1, amount, a, d } => {
            // `SFPSHFT` shifts its destination in place, so the value moves in
            // first and the amount's lane is `VC`.
            out.push(encode::sfpmov(u32::from(a), u32::from(d), 0).map_err(bad_isa)?);
            out.push(encode::sfpshft(0, u32::from(amount), u32::from(d), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpSetcc { mod1, a } => {
            // `VD` is only the backdoor-load gate, not a destination.
            out.push(encode::sfpsetcc(0, u32::from(a), 0, mod1).map_err(bad_isa)?);
        }
        MirOp::SfpEncc {
            first,
            second,
            mod1,
        } => {
            out.push(encode::sfpencc(first, second, mod1).map_err(bad_isa)?);
        }
        MirOp::SfpArecip { mod1, a, d } => {
            // `VC` is the value; `VB` is only read by the conditional mode, so
            // it is left zero. The simulator refuses a non-zero `VB` in the
            // unconditional mode (`tensix_sfparecip: imm12_math=4`), which is
            // what made the first `mod` attempt abort.
            out.push(encode::sfparecip(0, u32::from(a), u32::from(d), mod1).map_err(bad_isa)?);
        }
        MirOp::SfpMul24 { upper, a, b, d } => {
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
        MirOp::SfpMad { mod1, a, b, c, d } => {
            out.push(
                tt_isa::arch::blackhole::sfpu::mad(
                    u32::from(a),
                    u32::from(b),
                    u32::from(c),
                    u32::from(d),
                    mod1,
                )
                .map_err(|e| bad(e, op))?,
            );
        }
        MirOp::SfpStochRnd { mod1, a, d } => {
            // `VC` is the value. `VB` is the stalling work-around the page
            // describes (repeat `VC`), but the simulator refuses anything but
            // zero there, and it is not read for the result.
            out.push(
                encode::Sfpstochrnd::ZERO
                    .rounding_mode(0)
                    .vb(0)
                    .vc(u32::from(a))
                    .vd(u32::from(d))
                    .mod1(mod1)
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        MirOp::Mvmul {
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
            let i = encode::Mvmul::ZERO
                .dst_row(dst_row(reg, at, row_delta))
                .addr_mod(addr_mod)
                .flip_src_a(u32::from(flip_a))
                .flip_src_b(u32::from(flip_b))
                .broadcast_src_b_row(0)
                .encode()
                .map_err(bad_isa)?;
            out.push(i);
        }
        MirOp::Elw {
            op,
            bcast,
            addr_mod,
            clear: _,
            accum,
            reg,
            at,
            src_banks: _,
        } => {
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
                ElwOp::Add => encode::Elwadd::ZERO
                    .add_dst(u32::from(accum))
                    .broadcast_src_b_row(brow)
                    .broadcast_src_b_col0(col)
                    .addr_mod(addr_mod)
                    .dst_row(row)
                    .encode(),
                ElwOp::Sub => encode::Elwsub::ZERO
                    .add_dst(u32::from(accum))
                    .broadcast_src_b_row(brow)
                    .broadcast_src_b_col0(col)
                    .addr_mod(addr_mod)
                    .dst_row(row)
                    .encode(),
                ElwOp::Mul => encode::Elwmul::ZERO
                    .broadcast_src_b_row(brow)
                    .broadcast_src_b_col0(col)
                    .addr_mod(addr_mod)
                    .dst_row(row)
                    .encode(),
            };
            out.push(encoded.map_err(bad_isa)?);
        }
        MirOp::Gapool {
            flip_src_b,
            flip_src_a,
            addr_mod,
            reg,
            at,
            src_banks: _,
        } => {
            out.push(
                encode::gapool(
                    u32::from(flip_src_b),
                    u32::from(flip_src_a),
                    addr_mod,
                    dst_row(reg, at, row_delta),
                )
                .map_err(bad_isa)?,
            );
        }
        MirOp::Gmpool {
            flip_src_b,
            flip_src_a,
            addr_mod,
            arg_max,
            reg,
            at,
            src_banks: _,
        } => {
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
        MirOp::Movd2b {
            use_dst32b_lo,
            src_row,
            addr_mod,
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
        MirOp::Movb2d {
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
        MirOp::Movb2a {
            src_a_row,
            addr_mod,
            move4_rows,
            src_b_row,
        } => {
            out.push(
                encode::movb2_a(src_a_row, addr_mod, u32::from(move4_rows), src_b_row)
                    .map_err(bad_isa)?,
            );
        }
        MirOp::Mova2d {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move8_rows,
            reg,
            at,
        } => {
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
        MirOp::Trnspsrcb => {
            out.push(encode::trnspsrcb().map_err(bad_isa)?);
        }
        MirOp::Zerosrc {
            zero_val,
            write_mode,
            bank_mask,
            clear_src_b,
            clear_src_a,
        } => {
            out.push(
                encode::Zerosrc::ZERO
                    .negative_inf_src_a(u32::from(zero_val))
                    .single_bank_matrix_unit(u32::from(write_mode))
                    .both_banks(u32::from(bank_mask))
                    .clear_src_b(u32::from(clear_src_b))
                    .clear_src_a(u32::from(clear_src_a))
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        MirOp::AluAccCtrl {
            fp32,
            zero_flag_src,
        } => {
            // The `Dst` width the moves address and the denormal policy of the
            // `Src` reads: tt-metal clears `Fp32_enabled` around the high-half
            // `MOVD2B`/`MOVB2D` transposes on Blackhole (issue #449), and keeps
            // source denormals so the low-half bits survive the moves.
            let mut words = ConfigWords::new();
            config_set(&mut words, alu::ALU_ACC_CTRL_Fp32_enabled, u32::from(fp32))?;
            config_set(
                &mut words,
                alu::ALU_ACC_CTRL_Zero_Flag_disabled_src,
                u32::from(zero_flag_src),
            )?;
            out.extend(config_program(&words)?);
            // The `WRCFG` is a configuration-unit write; nothing on this thread
            // may read the word until it lands. `WRCFG.md`'s own separation is
            // one `NOP` (in `config_program`), which is not a fence: the
            // downstream `MOVD2B`/`MOVB2A` of the transpose read the previous
            // flag for their first face. The config-unit wait `reset_config`
            // uses is the full one.
            out.push(stallwait(Before::EVERYTHING.mask(), cond::CONFIG_BUSY)?);
        }
        MirOp::SrcAFormat { format } => {
            // The moves take `SrcA`'s format while
            // `DISABLE_IMPLIED_SRCA_FMT` is set; the override pair is the
            // field the format switch writes.
            let mut words = ConfigWords::new();
            config_set(&mut words, alu::ALU_FORMAT_SPEC_REG_SrcA_override, 1)?;
            config_set(&mut words, alu::ALU_FORMAT_SPEC_REG_SrcA_val, format)?;
            out.extend(config_program(&words)?);
            out.push(stallwait(Before::EVERYTHING.mask(), cond::CONFIG_BUSY)?);
        }
        MirOp::Setrwc {
            src_a,
            src_b,
            dst,
            flip_src_a,
            flip_src_b,
            dst_cr,
        } => {
            let i = encode::Setrwc::ZERO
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
                .map_err(bad_isa)?;
            out.push(i);
        }
        MirOp::Incrwc { src_a, src_b, dst } => {
            out.push(
                encode::Incrwc::ZERO
                    .dst_cr(0)
                    .src_b_cr(0)
                    .src_a_cr(0)
                    .dst_inc(dst)
                    .src_b_inc(src_b)
                    .src_a_inc(src_a)
                    .encode()
                    .map_err(bad_isa)?,
            );
        }
        MirOp::ZeroaccAll | MirOp::ZeroaccHalf { .. } => {
            // `TTI_ZEROACC(p_zeroacc::CLR_ALL | CLR_HALF,
            // is_fp32_dest_acc_en, 0, ADDR_MOD_1, where)`
            // (`_llk_math_clear_dest_section_`, `llk_math_common.h:129-136`;
            // `_llk_pack_dest_section_done_`, `llk_pack_common.h:61-72`).
            // `CLR_ALL` is mode 3 and `CLR_HALF` mode 2 (`ZEROACC.md`);
            // `use_32_bit_mode` is the program's `Dst` mode and `addr_mod` is
            // not read by either mode. The stall below the clear is tt-metal's
            // own (`llk_math_common.h:135`): the SFPU and the sync unit must
            // not run past it.
            let slots = if dst_is_16_bit { 16 } else { 8 };
            let (mode, where_) = match *op {
                // `dest_offset_id % 2`: the half the region's base sits in.
                MirOp::ZeroaccHalf { reg } => (2u32, u32::from(reg) / (slots / 2)),
                _ => (3u32, 0u32),
            };
            out.push(
                encode::zeroacc(mode, u32::from(!dst_is_16_bit), 1, where_)
                    .map_err(|e| bad(e, op))?,
            );
            out.push(backend::stallwait(block::SFPU | block::SYNC, cond::MATRIX_BUSY).map_err(|e| bad(e, op))?);
        }
        MirOp::ThreadWord { addr, value } => {
            // A whole `ThreadConfig` word: `SETC16` carries the composed value
            // and `0` leaves every other field of the entry clear.
            out.push(backend::set_thread_entry(addr, value).map_err(|e| bad(e, op))?);
        }
        MirOp::SetDstTarget { reg } => {
            // `set_dst_write_addr<DstTileShape::Tile32x32,
            // UnpackDestination::SrcRegs>` (`cmath_common.h:263-284`): the
            // tile's register shifted by the tile size, written with
            // `TT_SETC16` to `DEST_TARGET_REG_CFG_MATH_Offset`
            // (`cmath_common.h:282`).
            out.push(
                backend::set_thread_entry(
                    DEST_TARGET_REG_CFG_MATH_OFFSET,
                    (u32::from(reg) * Dst::ROWS) as u16,
                )
                .map_err(|e| bad(e, op))?,
            );
        }
        MirOp::WaitMatrix => {
            out.push(backend::wait_for_matrix(Before::EVERYTHING).map_err(|e| bad(e, op))?);
        }
        MirOp::WaitSrcValid => {
            // `TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU |
            // p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD)`
            // (`llk_math_transpose_dest.h:179`; the constants are
            // `ckernel_instr_params.h:283,288,289,293`). `MATRIX_BUSY`,
            // `SFPU_BUSY` and the two `_VLD` conditions share the SHJ
            // conditions ttsim models as 0x80/0x100.
            out.push(stallwait(
                block::MATRIX,
                cond::MATRIX_BUSY | cond::SFPU_BUSY | 0x80 | 0x100,
            )?);
        }
        MirOp::SemWaitFree { sem } => {
            out.push(sync::wait_below_max(semaphore(sem)?, Before::EVERYTHING));
        }
        MirOp::TensixSync => encode_tensix_sync(out)?,
        MirOp::MopSync => encode_mop_sync(out)?,
        MirOp::SemPost { sem } => {
            // Both the SFPU and the Matrix Unit (the FPU's `ELW`s and the
            // matmul/pool ops) write `Dst`, so both pipelines drain before the
            // section is announced; a post waiting on the SFPU alone lets an
            // `ELW`'s result be packed while it is still in flight.
            out.extend(post_after_drained(
                cond::SFPU_BUSY | cond::MATRIX_BUSY,
                semaphore(sem)?,
            )?);
        }
        MirOp::SemWait { sem, .. } => {
            let s = semaphore(sem)?;
            out.extend(sync::take(s, Before::EVERYTHING));
        }
        MirOp::SemWaitNoGet { sem, .. } => {
            out.push(sync::wait_nonzero(semaphore(sem)?, Before::EVERYTHING));
        }
        MirOp::SemGet { sem } => out.push(sync::get(semaphore(sem)?)),
        MirOp::Mop {
            template,
            count,
            mask_lo,
        } => out.push(
            backend::mop(u32::from(template), u32::from(count), u32::from(mask_lo))
                .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
        ),
        MirOp::Replay {
            index,
            count,
            exec,
            load,
        } => out.push(
            encode::replay(
                u32::from(index),
                u32::from(count),
                u32::from(exec),
                u32::from(load),
            )
            .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
        ),
        other => {
            let _ = other;
            let status = ttStatus::TT_ERROR_NOT_MATH;
            eprintln!("libskamandros: {status}: the math core has no encoding for {other:?}");
            return Err(status);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The pack core (T2)
// ---------------------------------------------------------------------------

fn encode_pack(
    ops: &[MirOp],
    out: &mut Stream,
    dst_is_16_bit: bool,
    core_info: u32,
) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    // The `ThreadConfig` entries come first, as at the start of every tt-metal
    // kernel: `CFG_STATE_ID` decides which `Config` bank later writes land in, so
    // no config store may race with them.
    thread_config(out)?;
    // `a0` = the launch arguments; word 2 is the CB interface table.
    out.rv(rv::lw(reg::A6, reg::A0, crate::mover::ARG_IFACE as i32 * 4));
    // `_llk_pack_hw_configure_` + `_llk_pack_init_` run once before the compute
    // kernel's loop: the address mods, the counters and the 4x4 `PACR` MOP
    // template are programmed at the start, and the per-tile body is then the
    // four instructions of `_llk_pack_` (`llk_pack.h:470-610`).
    pack_init(out)?;
    // What the packer's `Config` bank and its `Dst` offset already hold, so a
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
    let mut last_offset: Option<Dst> = None;
    let mut loops = Vec::new();
    let mut ifs: Vec<usize> = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        out.cur_tag = index as u32;
        out.note(index, op);
        let before = if std::env::var_os("SKAM_COUNT").is_some() {
            Some(out.len())
        } else {
            None
        };
        if encode_int(op, out, &mut loops, &COMPUTE_PAIRS, core_info)? {
            if let Some(before) = before {
                let name = format!("{op:?}");
                let name = name.split([' ', '{']).next().unwrap_or("?");
                eprintln!("PACKOP {name} {}", out.len() - before);
            }
            continue;
        }
        match *op {
            MirOp::Loop { count } => {
                // The bank's format fields are what the first pack of the body
                // writes anyway; only the accumulate bit may differ from the
                // tail the loop came from, and that is the one-word reconfig.
                last_acc = None;
                last_offset = None;
                open_loop(out, &mut loops, count)?;
            }
            MirOp::IfNonZero { cond } => {
                // A conditional body is a RISC-V `bne` over a `jal` that jumps
                // the body, exactly as the mover's encoder writes it.
                out.rv(rv::bne(cond, reg::ZERO, 8));
                ifs.push(out.len());
                out.rv(rv::jal(reg::ZERO, 0));
            }
            MirOp::EndIf => {
                let at = ifs
                    .pop()
                    .ok_or_else(|| crate::status::internal_bug("encode: an endif has no if"))?;
                let forward = ((out.len() as i32) - (at as i32)) * 4;
                out.patch(at, rv::jal(reg::ZERO, forward));
            }
            MirOp::EndLoop => close_loop(out, &mut loops)?,
            MirOp::SemWait { sem, .. } => {
                out.extend(sync::take(semaphore(sem)?, Before::EVERYTHING));
            }
            MirOp::SemWaitNoGet { sem, .. } => {
                out.push(sync::wait_nonzero(semaphore(sem)?, Before::EVERYTHING));
            }
            MirOp::SemGet { sem } => out.push(sync::get(semaphore(sem)?)),
            MirOp::SemPost { sem } => {
                out.extend(sync::post_after(sync::Unit::Packer, semaphore(sem)?));
            }
            MirOp::SemWaitFree { sem } => {
                out.push(sync::wait_below_max(semaphore(sem)?, Before::EVERYTHING));
            }
            MirOp::TensixSync => encode_tensix_sync(out)?,
            MirOp::MopSync => encode_mop_sync(out)?,
            MirOp::CbReserve { cb, n } => {
                out.asm(|a| {
                    rv::cb::reserve_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2])
                })?;
            }
            MirOp::CbPush { cb, n } => {
                // The page is only visible to the writer once the pack has
                // written it: the `STALLWAIT` holds back later pushed work, and
                // the coprocessor check holds this core's store back until the
                // packer has retired and its L1 writes have landed.
                out.push(wait_for_packer(Before::EVERYTHING).map_err(|e| {
                    crate::status::internal_bug(format_args!("encode: packer wait: {e}"))
                })?);
                out.asm(|a| {
                    rv::coprocessor_done(a);
                    Ok(())
                })?;
                out.asm(|a| {
                    rv::cb::push_back(
                        a,
                        reg::A6,
                        u32::from(cb),
                        n,
                        [reg::T0, reg::T1, reg::T2, reg::T6],
                    )
                })?;
            }
            MirOp::SetDmaReg {
                value,
                target,
                high,
            } => {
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
                    a.word(rv::ori(
                        reg::T1,
                        reg::T1,
                        (u32::from(target) * 2) as i32 + i32::from(high as u8),
                    ));
                    a.li(reg::T2, INSTRN_BUF);
                    a.word(rv::sw(reg::T1, reg::T2, 0));
                    Ok(())
                })?;
            }
            MirOp::Wrcfg { input, cfg } => {
                out.push(
                    backend::write_word(u32::from(input), cfg)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
            }
            MirOp::Stallwait { block, cond } => {
                out.push(
                    backend::stallwait(block, cond).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
            }
            MirOp::Mop {
                template,
                count,
                mask_lo,
            } => out.push(
                backend::mop(u32::from(template), u32::from(count), u32::from(mask_lo))
                    .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::MopCfg { mask_hi } => out.push(
                backend::mop_cfg(u32::from(mask_hi)).map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::RdCfg { gpr, cfg } => out.push(
                encode::rdcfg(u32::from(gpr), u32::from(cfg))
                    .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::AddDmaReg { d, a, b } => out.push(
                encode::adddmareg(u32::from(d), u32::from(a), u32::from(b))
                    .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::Replay {
                index,
                count,
                exec,
                load,
            } => out.push(
                encode::replay(
                    u32::from(index),
                    u32::from(count),
                    u32::from(exec),
                    u32::from(load),
                )
                .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
            ),
            MirOp::WaitUnpacker { unit } => {
                out.push(
                    wait_for_unpacker0(Before::EVERYTHING)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
                if unit == 1 {
                    out.push(
                        tt_isa::arch::blackhole::backend::wait_for_unpacker1(Before::EVERYTHING)
                            .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                    );
                }
            }
            MirOp::WaitPacker => {
                out.push(
                    wait_for_packer(Before::EVERYTHING)
                        .map_err(|_| ttStatus::TT_ERROR_STALLWAIT)?,
                );
            }
            MirOp::Nop => out.push(backend::nop()),
            MirOp::SetPackConfig {
                dtype,
                mask,
                l1_acc,
            } => {
                // A bf16 page out of a 32-bit `Dst` is the packer's own early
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
                        config_set(
                            &mut words,
                            thcon::THCON_SEC0_REG1_Pack_L1_Acc,
                            u32::from(l1_acc),
                        )?;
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
            MirOp::SetPackOffset { reg, at } => {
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
                    config_set(
                        &mut words,
                        global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset,
                        at,
                    )?;
                    out.extend(config_program(&words)?);
                    out.push(stallwait(block::PACKER | block::CONFIG, cond::CONFIG_BUSY)?);
                    last_base = Some(at);
                }
                if last_offset == Some(reg) {
                    continue;
                }
                out.push(
                    encode::Setadc::ZERO
                        .pk(1)
                        .channel(0)
                        .xyzw(3)
                        .new_value(u32::from(reg))
                        .encode()
                        .map_err(|_| ttStatus::TT_ERROR_PACK_OP)?,
                );
                last_offset = Some(reg);
            }
            MirOp::PackRows { rows, last } => {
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
                eprintln!(
                    "libskamandros: {status}: the packer program has no encoding for {other:?}"
                );
                return Err(status);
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
        eprintln!(
            "libskamandros: {status}: the packer program ends with {} loop(s) still open",
            loops.len()
        );
        return Err(status);
    }
    Ok(())
}

/// The packer's `Config` for one unit: read `Dst` as 32-bit, write FP32 to the
/// cb's page. The output address is in 16-byte units and the generator always
/// adds the one 16-byte tile header unit it never writes; the base store takes
/// the same `- 1`.
///
/// The `Dst` row is *not* written here: `DEST_TARGET_REG_CFG_PACK_SEC0_Offset`
/// is [`MirOp::SetPackOffset`], so a pack changes one word of the bank rather
/// than all of it, and the fields below (formats, strides, the edge mask) are
/// only rewritten when a pack's dtype or mask differs from the last one.
/// (`Dst` addresses are 16-word rows, and tt-metal's own values for that field —
/// 0 and `DEST_REGISTER_HALF_SIZE`, 512 — are row counts. tt-metal splits the
/// same job: the field holds the half base, and `set_dst_write_addr(tile_index)`
/// puts the tile within it in the packer's `W` address counter
/// (`TT_SETADC(PAC, CH_0, SET_W, tile_index)`). The simulator does not model
/// that counter — a `SETADC` there leaves the pack reading row 0 — so the row is
/// written in that field, which is also what zyx did.)
fn pack_config(
    words: &mut ConfigWords,
    dtype: DType,
    dst_is_16_bit: bool,
    mask: PackMask,
    l1_acc: bool,
) -> Result<(), ttStatus> {
    if dtype.is_packed() && dtype != DType::Bf8 {
        let status = ttStatus::TT_ERROR_DATAPATH_DTYPE;
        eprintln!(
            "libskamandros: {status}: the packer writes no {} page",
            dtype.name()
        );
        return Err(status);
    }
    // `Out_data_format` is the L1 element's own format; `In_data_format` is the
    // kernel's `Dst` width. In 16-bit mode the packer reads a 16-bit `Dst` (two
    // bytes per element, so half the row stride) and its conversion is the
    // identity; in 32-bit mode it reads a 32-bit one and converts, which is how
    // a bf16 buffer is written out of an f32 `Dst`.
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
    config_set(
        words,
        thcon::THCON_SEC0_REG1_Exp_section_size,
        if dtype == DType::Bf8 { 4 } else { 0 },
    )?;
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
    let y_stride = if narrow {
        DST_ROW_BYTES / 2
    } else {
        DST_ROW_BYTES
    };
    config_set(words, pack0::PCK0_ADDR_CTRL_XY_REG_0_Ystride, y_stride)?;
    config_set(words, pack0::PCK0_ADDR_CTRL_ZW_REG_0_Zstride, 16 * y_stride)?;
    config_set(
        words,
        pack0::PCK0_ADDR_CTRL_ZW_REG_0_Wstride,
        4 * 16 * y_stride,
    )?;
    config_set(
        words,
        pack0::PCK_DEST_RD_CTRL_Read_32b_data,
        u32::from(!narrow),
    )?;
    config_set(words, pack0::PCK_DEST_RD_CTRL_Read_unsigned, 0)?;
    config_set(words, pack0::PCK_DEST_RD_CTRL_Read_int8, 0)?;
    config_set(words, pack0::PCK_DEST_RD_CTRL_Round_10b_mant, 0)?;
    // The early conversion's result, `IntermediateFormat` in
    // `Packers/FormatConversion.md`'s configuration table. tt-metal writes it
    // from the `Dst` format itself (`set_packer_config`'s
    // `ALU_FORMAT_SPEC_REG2_Dstacc`, `cpack_common.h:586`): a 32-bit `Dst`
    // keeps FP32 through the early stage and the late conversion truncates it
    // to BF16, while a 16-bit bf16 `Dst` is the identity. Leaving the field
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
            // comes from the remapped `Dst` row (groups 16, 32, ... read Dst
            // rows 16, 32, ...), never from `Dst` row 1. Keeping row 1 leaked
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

/// Pack `rows` rows of `Dst` from the offset [`MirOp::SetPackOffset`] set, to
/// the page the base write named.
///
/// The address generators' setup and the MOP template are `pack_init` in
/// `encode_pack`'s head, like every other invariant `Config` word; the run
/// itself is tt-metal's `MOP(1, 0, 0)` plus the `PAC` Z reset.
fn pack_rows(out: &mut Stream, rows: u32, last: bool) -> Result<(), ttStatus> {
    // tt-metal packs a whole tile with one `MOP` run over a 4x4 `PACR` grid:
    // `_llk_pack_` emits the Dst tile select, the packer destination, the
    // `MOP(1, 0, 0)` and the PAC z-counter reset, and nothing else
    // (`llk_pack.h:591-610`). The address mods, the counters and the template
    // are `pack_init` at the stream's head.
    if rows == crate::mir::Dst::ROWS {
        out.push(backend::mop(1, 0, 0).map_err(|_| ttStatus::TT_ERROR_PACK_OP)?);
        out.push(
            encode::Setadczw::ZERO
                .pk(1)
                .z0(1)
                .z0_val(0)
                .z1(1)
                .z1_val(0)
                .encode()
                .map_err(|_| ttStatus::TT_ERROR_SETADCZW)?,
        );
        return Ok(());
    }
    // A short run walks the same grid for as many four-row groups as it has,
    // with the template's own terminal address mod (slot 1 clears Y and Z) on
    // the last group.
    let groups = rows.div_ceil(4);
    for group in 0..groups {
        let remaining = rows - 4 * group;
        let mask = if remaining >= 4 {
            0b1111
        } else {
            (1 << remaining) - 1
        };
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
/// slot 0 advances the source Y by four (two Dst rows), slot 1 clears Y and Z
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
            entry = entry.set(*field, *value).map_err(|_| {
                crate::status::internal_bug(format_args!(
                    "encode: pack address mod {field:?} = {value} does not fit"
                ))
            })?;
        }
        entry.encode().map_err(|_| ttStatus::TT_ERROR_PACK_OP)
    };
    // tt-metal's three words, field for field: slot 0 steps the source *and*
    // the packer's destination by four (`0x104`), slot 1 clears both Ys and the
    // source Z (`0x2820`), slot 2 clears the source Y and steps the destination
    // Y and the source Z (`0x1120`) -- decoded from the compiled packer's
    // `ttsetc16 37/38/39` words (`/tmp/opencode/gt-row-sim/...trisc2.txt:8198`).
    out.push(slot(&[
        (t::ADDR_MOD_PACK_SEC0_YsrcIncr, 4),
        (t::ADDR_MOD_PACK_SEC0_YdstIncr, 4),
    ])?);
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
    out.push(
        encode::Setadcxx::ZERO
            .pk(1)
            .x0_val(0)
            .x1_val(15)
            .encode()
            .map_err(|_| ttStatus::TT_ERROR_SETADCXX_PACK)?,
    );
    out.push(
        encode::Setadcxy::ZERO
            .pk(1)
            .y0(1)
            .y0_val(0)
            .encode()
            .map_err(|_| ttStatus::TT_ERROR_SETADCXY_PACK)?,
    );
    out.push(
        encode::Setadczw::ZERO
            .pk(1)
            .z0(1)
            .z0_val(0)
            .z1(1)
            .z1_val(0)
            .w0(1)
            .w0_val(0)
            .w1(1)
            .w1_val(0)
            .encode()
            .map_err(|_| ttStatus::TT_ERROR_SETADCZW)?,
    );
    let pacr = |addr_mod: u32, last: u32| -> Result<u32, ttStatus> {
        encode::Pacr::ZERO
            .addr_mod(addr_mod)
            .last(last)
            .encode()
            .map(|i| i.word())
            .map_err(|_| ttStatus::TT_ERROR_PACR)
    };
    let words = [
        4,
        4,
        NOP_WORD,
        NOP_WORD,
        NOP_WORD,
        pacr(0, 0)?,
        NOP_WORD,
        pacr(1, 1)?,
        pacr(2, 0)?,
    ];
    encode_mop_sync(out)?;
    out.li(reg::T4, 0xFFB8_0000);
    for (i, word) in words.iter().enumerate() {
        out.li(reg::T5, *word);
        out.rv(rv::sw(reg::T5, reg::T4, 4 * i as i32));
    }
    out.rv(FENCE);
    Ok(())
}

/// Wait for the packer to drain, then post. Used by a program that has to know
/// its own output is complete.
#[allow(dead_code)]
fn pack_done(sem: Semaphore) -> Result<[Instruction; 2], ttStatus> {
    Ok([
        wait_for_packer(Before::EVERYTHING)
            .map_err(|e| crate::status::internal_bug(format_args!("encode: packer wait: {e}")))?,
        sync::post(sem),
    ])
}

#[allow(dead_code)]
fn unpack_done() -> Result<Instruction, ttStatus> {
    wait_for_unpacker0(Before::EVERYTHING)
        .map_err(|e| crate::status::internal_bug(format_args!("encode: unpacker wait: {e}")))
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
/// `Dst` index of an unpack-to-`Dst` are `UNP_A`'s.
const QUASAR_ENGINE_UNP_A: u32 = 0;
const QUASAR_ENGINE_UNP_B: u32 = 1;
const QUASAR_ENGINE_PACK0: u32 = 3;
/// Elements in one `Dst` tile: `UNPACR_DEST_TILE_INC` moves exactly one tile.
const QUASAR_TILE_ELEMENTS: u32 = 32 * 32;
/// Elements in one face: a 32x32 tile is four 16x16 faces, and a `Src` unpack
/// may move one at a time (`UNPACR{0,1}_FACE`).
const QUASAR_FACE_ELEMENTS: u32 = 16 * 16;
/// Elements in one face row: the `UNPACR{0,1}_ROW` run, and the scaler the
/// AB-reduce math reads (`llk_unpack_reduce.h`'s per-face scaler unpack).
const QUASAR_ROW_ELEMENTS: u32 = 16;
/// The address-modifier slot the SFPU's `Src`/`Dst` accesses name: `ADDR_MOD_7`,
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
/// `Tf32` (4), and a bf16 buffer unpacks as itself (5). It is *not* the `Dst`
/// format: a 32-bit accumulator is `Float32` (0).
fn src_register_format(dtype: DType) -> Result<u32, ttStatus> {
    match dtype {
        DType::Bf16 => Ok(DATA_FORMAT_BF16),
        DType::Tf32 => Ok(DATA_FORMAT_TF32),
        _ => {
            let _ = dtype;
            let status = ttStatus::TT_ERROR_DATAPATH_DTYPE;
            eprintln!(
                "libskamandros: {status}: a Src unpack of dtype {dtype:?}, which has no register format"
            );
            return Err(status);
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
            return Err(quasar_shape(
                "a whole-tile transposing unpack (the faces must be permuted one at a time)",
            ));
        }
        _ => {
            return Err(quasar_shape(
                "a `Src` run that is neither a face nor a tile",
            ));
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
fn quasar_unsupported(op: &MirOp) -> ttStatus {
    if std::env::var_os("SKAM_DEBUG").is_some() {
        eprintln!("libskamandros: no Quasar lowering for {op:?}");
    }
    ttStatus::TT_ERROR_UNSUPPORTED
}

/// Refuse a shape this backend cannot express yet, naming it under `SKAM_DEBUG`.
fn quasar_shape(what: &str) -> ttStatus {
    if std::env::var_os("SKAM_DEBUG").is_some() {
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

/// Push `SET_SRC`/`SET_DST_TILE_FACE_ROW_IDX` naming this page's tile.
///
/// The descriptor's base is the cb's first page, so the page is a tile index
/// into it, `(pointer - base) / page_bytes`. `opcode_base` is the instruction
/// word with every field but the counter already placed: the counter is a
/// run-time value, so the word is built in a register and pushed, the same way
/// `lower::emit_cb_base` pushes `SETDMAREG` on Blackhole.
fn quasar_page(
    out: &mut Stream,
    opcode_base: u32,
    cb: Cb,
    info: &crate::mir::CbInfo,
    field: i32,
) -> Result<(), ttStatus> {
    if !info.page_bytes.is_power_of_two() {
        let status = ttStatus::TT_ERROR_UNSUPPORTED;
        eprintln!(
            "libskamandros: {status}: cb {} has {}-byte pages, which is not a power of two",
            u32::from(cb),
            info.page_bytes
        );
        return Err(status);
    }
    out.asm(|a| {
        a.word(rv::lw(
            reg::T0,
            reg::A6,
            (u32::from(cb) * rv::cb::STRIDE) as i32 + field,
        ));
        a.li(reg::T1, info.base);
        a.word(rv::sub(reg::T0, reg::T0, reg::T1));
        a.word(rv::srli(reg::T0, reg::T0, info.page_bytes.trailing_zeros()));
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
fn quasar_seed(out: &mut Stream, m: &MachineKernel) -> Result<(), ttStatus> {
    let idle = quasar_idle(Core::Unpack);
    for &(index, value) in &m.sems {
        let sem = quasar_semaphore(index)?;
        // The `Dst` lock is a one-token semaphore (`semaphore_init`).
        let max = if index == crate::lower::SEM_MATH_PACK {
            1
        } else {
            qbackend::MAX_VALUE
        };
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
    bd: [Option<(Cb, u32)>; 2],
    /// Per unit: `(source, destination)` face the last `SETADCZW` named.
    faces: [(u32, u32); 2],
    /// Per unit: whether the last `UnpackConfig` sent its page to `Src` rather
    /// than `Dst`.
    to_src: [bool; 2],
    /// Per unit: whether that `Src` unpack transposes each face.
    src_transpose: [bool; 2],
}

/// The unpack hart's program.
///
/// A page reaches either `Dst` (`UNP_DEST`, one whole tile per
/// `UNPACR_DEST_TILE_INC`) or `SrcA`/`SrcB` (`UNP_A`/`UNP_B`, one
/// `UNPACR{0,1}_FACE` per face so the Matrix Unit can take a face at a time).
/// The `Dst` path is ordered by the semaphore sections; the `Src` path hands the
/// bank over with the instruction's `SetDatValid`, which is what the Matrix
/// Unit's reads wait for.
fn encode_unpack_quasar(
    m: &MachineKernel,
    ops: &[MirOp],
    out: &mut Stream,
) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    // `a0` = the launch arguments; word 2 is the CB interface table.
    out.rv(rv::lw(reg::A6, reg::A0, crate::mover::ARG_IFACE as i32 * 4));
    quasar_seed(out, m)?;
    let idle = quasar_idle(Core::Unpack);
    let block = quasar_block(Core::Unpack);
    let mut state = QuasarUnpackState::default();
    let mut loops = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        out.cur_tag = index as u32;
        out.note(index, op);
        if encode_int(op, out, &mut loops, &COMPUTE_PAIRS, m.core_info)? {
            continue;
        }
        match *op {
            MirOp::Loop { count } => {
                state = QuasarUnpackState::default();
                open_loop(out, &mut loops, count)?;
            }
            MirOp::EndLoop => close_loop(out, &mut loops)?,
            MirOp::Setdst { reg } => {
                // The `Dst` tile an unpack-to-`Dst` lands in.
                out.push(
                    qencode::set_dst_tile_face_row_idx(
                        QUASAR_TILE_SEL,
                        QUASAR_ENGINE_UNP_A,
                        u32::from(reg),
                    )
                    .map_err(quasar_unusable)?,
                );
            }
            MirOp::Setadcx { unit, first, count } => {
                // A descriptor-decoded unpack covers its own x/y/z: one whole
                // tile from element 0. A narrower run would need a descriptor per
                // shape, which nothing lowers yet.
                if unit != 0 || first != 0 || count != QUASAR_TILE_ELEMENTS {
                    return Err(quasar_shape("an element run narrower than a tile"));
                }
            }
            MirOp::Setadczw { u0, u1, z0, z1, .. } => {
                // The face the next unpack reads, and the face it is written
                // to. On `Src` these are the `UNPACR{0,1}_FACE` operands, so
                // they are remembered rather than written to a counter; a
                // Blackhole bank bakes them into `SETADCZW`, which Quasar's
                // descriptor does not have.
                for unit in [0usize, 1] {
                    if (unit == 0 && !u0) || (unit == 1 && !u1) {
                        continue;
                    }
                    let src = z0.unwrap_or(state.faces[unit].0);
                    let dst = z1.unwrap_or(src);
                    state.faces[unit] = (src, dst);
                }
            }
            MirOp::UnpackConfig {
                unit,
                to_src,
                dtype,
                haloize,
                add_dest_cntr,
                ch1_z_stride,
            } => {
                let u = usize::from(unit);
                state.to_src[u] = to_src;
                state.src_transpose[u] = to_src && haloize;
                // The address-mod fields a Blackhole unpacker bakes into its
                // bank describe the face a tile's destination starts at. On
                // Quasar that face is the `UNPACR_FACE` operand, so the two
                // fields are carried by `SETADCZW` and nothing is written here;
                // a `Dst` unpack has no face counter to steer at all.
                if !to_src && (haloize || add_dest_cntr || ch1_z_stride != 0) {
                    return Err(quasar_shape(
                        "an unpack into `Dst` with a face counter or a transpose",
                    ));
                }
                // `_llk_unpack_hw_configure_` (`llk_unpack_common.h:34-54`):
                // `UNP_A` and `UNP_DEST` share unpacker 0's `REG0`, `UNP_B` has
                // its own. A `Src` unpack writes the *register file's* format —
                // tf32 for a 32-bit operand, bf16 for a 16-bit one
                // (`genfiles.cpp:1074-1079`: `unpack_conditional_dst_format` is
                // `Tf32` when every buffer is f32 and dest accumulation is on) —
                // while a `Dst` unpack writes the accumulator's own format, which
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
                    (
                        qthcon::THCON_UNPACKER0_REG0_OUT_DATA_FORMAT,
                        quasar_dst_format(dtype, m.dst_is_16_bit),
                    )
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
            MirOp::QuasarUnpackBase { cb, unit, .. } => {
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
                // The page is a tile index into the descriptor; the engine's own
                // tile counter carries it (`_llk_unpack_unary_operand_` sets the
                // source counter to `l1_tile_idx` and the destination counter to
                // zero before running the MOP).
                quasar_page(
                    out,
                    set_src_tile_word(quasar_engine(unit)?),
                    cb,
                    info,
                    rv::cb::RD_PTR,
                )?;
                if state.to_src[u] {
                    out.push(
                        qencode::set_dst_tile_face_row_idx(
                            QUASAR_TILE_SEL,
                            quasar_engine(unit)?,
                            0,
                        )
                        .map_err(quasar_unusable)?,
                    );
                }
            }
            MirOp::Unpacr {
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
                    quasar_unpack_src(
                        out,
                        unit,
                        count,
                        flip,
                        state.faces[u],
                        state.src_transpose[u],
                        state.bd[u].is_some(),
                    )?;
                } else {
                    if unit != 0 || flip || count != QUASAR_TILE_ELEMENTS {
                        return Err(quasar_shape("an unpack that is not one tile into `Dst`"));
                    }
                    // `_llk_unpack_unary_operand_to_dest_mop_config_`: both the
                    // L1 and the `Dst` tile counters advance by one, so
                    // back-to-back runs land consecutive tiles.
                    out.push(
                        qencode::unpacr_dest_tile_inc(1, 1, QUASAR_UNPACK_BD, 0)
                            .map_err(quasar_unusable)?,
                    );
                }
            }
            MirOp::UnpacrNopSetDvalid { unit } => {
                let _ = unit;
                return Err(quasar_shape(
                    "an unpacker dummy-valid publication (`UNPACR_NOP` SET_DVALID)",
                ));
            }
            MirOp::CbWait { cb, n } => {
                out.asm(|a| {
                    rv::cb::wait_front(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2])
                })?;
            }
            MirOp::CbPop { cb, n } => {
                out.push(
                    qbackend::stallwait(qbackend::block::SYNC, idle).map_err(quasar_unusable)?,
                );
                out.asm(|a| {
                    // The cb's pop is a store, which a pushed `STALLWAIT` does
                    // not hold back: `tensix_sync` retires this hart's queued
                    // instructions before the page is handed back.
                    rv::coprocessor_done_quasar(a);
                    rv::cb::pop_front(
                        a,
                        reg::A6,
                        u32::from(cb),
                        n,
                        [reg::T0, reg::T1, reg::T2, reg::T6],
                    )
                })?;
            }
            MirOp::SemPost { sem } => {
                out.extend(qbackend::post_after(quasar_semaphore(sem)?, idle));
            }
            MirOp::SemWait { sem, .. } => {
                out.extend(qbackend::take_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_ZERO,
                    block,
                    idle,
                ));
            }
            MirOp::SemWaitNoGet { sem, .. } => {
                out.extend(qbackend::wait_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_ZERO,
                    block,
                    idle,
                ));
            }
            MirOp::SemGet { sem } => {
                out.extend(qbackend::get_after(quasar_semaphore(sem)?, idle));
            }
            MirOp::SemWaitFree { sem } => {
                out.extend(qbackend::wait_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_MAX,
                    block,
                    idle,
                ));
            }
            other => return Err(quasar_unsupported(&other)),
        }
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!(
            "libskamandros: {status}: the Quasar unpack program ends with {} loop(s) still open",
            loops.len()
        );
        return Err(status);
    }
    Ok(())
}

/// The math hart's program.
///
/// The SFPU reads and writes `Dst` at an address relative to the section base
/// `DEST_TARGET_REG_CFG_MATH_SEC1_Offset` holds — one section per `Dst` register,
/// 64 address units apart (`_set_dst_write_addr_`, `cmath_common.h:236-249`,
/// `64 = tile_index << get_dest_tile_size_log2(Tile32x32)`). Within a section the
/// SFPU's own counter steps by two per row pair, which is exactly the `at` the
/// lowering names, so the address the loop below emits is Blackhole's.
fn encode_math_quasar(m: &MachineKernel, ops: &[MirOp], out: &mut Stream) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    quasar_await_ready(out)?;
    // `_configure_alu_formats_` (`llk_math_common.h:80-115`) writes both width
    // bits: `Fp32_enabled` for the FPU and `SFPU_Fp32_enabled` for the SFPU's own
    // view of `Dst`. `MEASURED`: qsr refuses an SFPU `Dst` access with the second
    // bit clear (`sfpu_dest_mode: SFPU_Fp32_enabled=0`).
    let mut words = ConfigWords::new();
    config_set(
        &mut words,
        qalu::ALU_ACC_CTRL_Fp32_enabled,
        u32::from(!m.dst_is_16_bit),
    )?;
    config_set(
        &mut words,
        qalu::ALU_ACC_CTRL_SFPU_Fp32_enabled,
        u32::from(!m.dst_is_16_bit),
    )?;
    // `ALU_ACC_CTRL_Zero_Flag_disabled_src` (word 3) is *not* written: it resets
    // to zero, which is the value the comment above requires, and qsr refuses any
    // store to that word from a TRISC (`tensix_cfg_wr32: reg=3`,
    // `UnimplementedFunctionality`) — a simulator gap, so a program that writes
    // the same zero back would be untestable here for no gain.
    quasar_config_fields(out, &words)?;
    // `_sfpu_configure_addrmod_` (`ckernel_sfpu.h:32-45`): the SFPU's own
    // address modifier, `ADDR_MOD_7`, leaves every counter where it is — chosen
    // there precisely so it does not conflict with the A2D/matmul slots 0 and
    // 1. Every `Src`/`Dst` access names it, and it is written here rather than
    // trusted: the FPU's matmul leaves slot 0 stepping `Dst` by a row group,
    // and a `Config` word outlives the launch that wrote it.
    for field in [
        thread::ADDR_MOD_AB_SEC7_SrcAIncr,
        thread::ADDR_MOD_DST_SEC7_DestIncr,
    ] {
        quasar_config(out, &[(quasar_thread_word(field.addr32())?, 0)])?;
    }
    let idle = quasar_idle(Core::Math);
    let block = quasar_block(Core::Math);
    let mut section: Option<Dst> = None;
    let mut at = 0usize;
    let mut loops = Vec::new();
    while at < ops.len() {
        out.cur_tag = at as u32;
        out.note(at, &ops[at]);
        if encode_int(&ops[at], out, &mut loops, &COMPUTE_PAIRS, m.core_info)? {
            at += 1;
            continue;
        }
        match ops[at] {
            MirOp::Repeat { len, count } => {
                let body = ops.get(at + 1..at + 1 + len as usize).ok_or({
                    let _ = at;
                    ttStatus::TT_ERROR_MATH_REPEAT_BODY
                })?;
                // Loop replay, same contract as the Blackhole arm above:
                // the body once at its base rows, a RISC-V loop around it,
                // one `INCRWC` stepping `Dst` two rows per trip, `Setrwc`
                // zeroes containing the counter on both sides.
                quasar_math_op(
                    &MirOp::Setrwc {
                        src_a: 0,
                        src_b: 0,
                        dst: 0,
                        flip_src_a: false,
                        flip_src_b: false,
                        dst_cr: false,
                    },
                    0,
                    &mut section,
                    out,
                )?;
                open_loop(out, &mut loops, u32::from(count))?;
                for op in body {
                    repeat_body_op(op)?;
                    quasar_math_op(op, 0, &mut section, out)?;
                }
                quasar_math_op(
                    &MirOp::Incrwc {
                        src_a: 0,
                        src_b: 0,
                        dst: 2,
                    },
                    0,
                    &mut section,
                    out,
                )?;
                close_loop(out, &mut loops)?;
                quasar_math_op(
                    &MirOp::Setrwc {
                        src_a: 0,
                        src_b: 0,
                        dst: 0,
                        flip_src_a: false,
                        flip_src_b: false,
                        dst_cr: false,
                    },
                    0,
                    &mut section,
                    out,
                )?;
                at += 1 + len as usize;
                continue;
            }
            MirOp::Loop { count } => {
                section = None;
                open_loop(out, &mut loops, count)?;
            }
            MirOp::EndLoop => close_loop(out, &mut loops)?,
            MirOp::SemPost { sem } => {
                out.extend(qbackend::post_after(quasar_semaphore(sem)?, idle));
            }
            MirOp::SemWait { sem, .. } => {
                out.extend(qbackend::take_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_ZERO,
                    block,
                    idle,
                ));
            }
            MirOp::SemWaitNoGet { sem, .. } => {
                out.extend(qbackend::wait_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_ZERO,
                    block,
                    idle,
                ));
            }
            MirOp::SemGet { sem } => {
                out.extend(qbackend::get_after(quasar_semaphore(sem)?, idle));
            }
            MirOp::SemWaitFree { sem } => {
                out.extend(qbackend::wait_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_MAX,
                    block,
                    idle,
                ));
            }
            op => quasar_math_op(&op, 0, &mut section, out)?,
        }
        at += 1;
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!(
            "libskamandros: {status}: the Quasar math program ends with {} loop(s) still open",
            loops.len()
        );
        return Err(status);
    }
    Ok(())
}

/// Point the math hart's SFPU at `reg`'s section, when it is not there already.
fn quasar_section(out: &mut Stream, section: &mut Option<Dst>, reg: Dst) -> Result<(), ttStatus> {
    if *section == Some(reg) {
        return Ok(());
    }
    quasar_config(
        out,
        &[(
            qalu::DEST_TARGET_REG_CFG_MATH_SEC1_Offset.addr32(),
            u32::from(reg) * Dst::ROWS,
        )],
    )?;
    *section = Some(reg);
    Ok(())
}

/// The `Dst` row an FPU instruction names.
///
/// A Quasar FPU read or write is `dest_section_base + dest_counter + operand`
/// (`move_d2a_fixed_face`, `cmath_common.h:294-297`: "MOVD2A src is relative to
/// dest_section_base + dest_counter"), and the section base is the tile
/// (`_set_dst_write_addr_by_rows_`). So the operand is the row *within* the
/// tile and the base names the tile — the same split the SFPU arms use. `at`
/// is only absolute on Blackhole, where the counter is the whole address.
fn quasar_dst_row(
    out: &mut Stream,
    section: &mut Option<Dst>,
    reg: Dst,
    at: u32,
    row_delta: u32,
) -> Result<u32, ttStatus> {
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
fn quasar_compare_value(
    out: &mut Stream,
    greater: bool,
    fp32: bool,
    mod1: u32,
    vc: crate::mir::LReg,
    vd: crate::mir::LReg,
) -> Result<(), ttStatus> {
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
    let complement =
        tt_isa::isa::Instruction::with_operands(&tt_isa::isa::quasar::defs::SFPCOMPC, &[])
            .map_err(quasar_unusable)?;
    let clear = qencode::sfpmov(qsfpu::LREG_ZERO, u32::from(vd), 0).map_err(quasar_unusable)?;
    let mask_off = qencode::sfpencc(2, 10).map_err(quasar_unusable)?;
    for instruction in [mask_on, compare, fill, complement, clear, mask_off] {
        out.push(instruction);
    }
    Ok(())
}

fn quasar_math_op(
    op: &MirOp,
    row_delta: u32,
    section: &mut Option<Dst>,
    out: &mut Stream,
) -> Result<(), ttStatus> {
    match *op {
        MirOp::Sfpload {
            lreg,
            reg,
            at,
            dtype,
        } => {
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
        MirOp::Sfpstore {
            lreg,
            reg,
            at,
            dtype,
        } => {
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
        MirOp::UnarySfp {
            op: UnarySfpOp::Neg,
            a,
            d,
        } => out.push(qencode::sfpmov(u32::from(a), u32::from(d), 1).map_err(quasar_unusable)?),
        MirOp::UnarySfp {
            op: UnarySfpOp::Abs,
            a,
            d,
        } => out.push(qencode::sfpabs(u32::from(a), u32::from(d), 1).map_err(quasar_unusable)?),
        MirOp::UnarySfp {
            op: UnarySfpOp::BitNot,
            a,
            d,
        } => out.push(qencode::sfpnot(u32::from(a), u32::from(d)).map_err(quasar_unusable)?),
        MirOp::LaneConst { lreg, bits } => {
            for i in tt_isa::arch::quasar::sfpu::load_f32(u32::from(lreg), bits)
                .map_err(quasar_unusable)?
            {
                out.push(i);
            }
        }
        // The lane-register set. tt-metal builds its SFPU elementwise ops from
        // these, and `SFPMAD` covers add, subtract and multiply too (with `VC`
        // the constant one, or zero for the product), so these sequences follow
        // Blackhole's encoder instruction for instruction.
        MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a,
            b,
            d,
        } => {
            out.push(qsfpu::add(u32::from(a), u32::from(b), u32::from(d)).map_err(quasar_unusable)?)
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Sub,
            a,
            b,
            d,
        } => {
            out.push(qsfpu::sub(u32::from(a), u32::from(b), u32::from(d)).map_err(quasar_unusable)?)
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a,
            b,
            d,
        } => {
            out.push(qsfpu::mul(u32::from(a), u32::from(b), u32::from(d)).map_err(quasar_unusable)?)
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a,
            b,
            d,
        } => {
            // Quasar's `SFPAND` is the in-place form `VD = VD & VC`: move the
            // first operand in, then and the second into it.
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpand(u32::from(b), u32::from(d)).map_err(quasar_unusable)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::BitOr,
            a,
            b,
            d,
        } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpor(u32::from(b), u32::from(d)).map_err(quasar_unusable)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::BitXor,
            a,
            b,
            d,
        } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpxor(u32::from(b), u32::from(d)).map_err(quasar_unusable)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Shl,
            a,
            b,
            d,
        } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpshft(0, u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Shr,
            a,
            b,
            d,
        } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            // A negative amount is the logical right shift; `SFPIADD`'s
            // two's-complement form negates the amount in its own lane.
            out.push(
                qencode::sfpiadd(0, qsfpu::LREG_ZERO, u32::from(b), 6).map_err(quasar_unusable)?,
            );
            out.push(qencode::sfpshft(0, u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::IAdd,
            a,
            b,
            d,
        } => {
            out.push(qencode::sfpmov(u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpiadd(0, u32::from(a), u32::from(d), 4).map_err(quasar_unusable)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::ISub,
            a,
            b,
            d,
        } => {
            // `VC - VD` in two's complement, with the flags left alone (6 is
            // `ARG_2SCOMP_LREG_DST | CC_NONE`). The subtrahend moves in first:
            // the instruction's own register is the minuend.
            out.push(qencode::sfpmov(u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(qencode::sfpiadd(0, u32::from(a), u32::from(d), 6).map_err(quasar_unusable)?);
        }
        MirOp::BinarySfp {
            op: BinarySfpOp::Setexp,
            a,
            b,
            d,
        } => {
            out.push(qencode::sfpmov(u32::from(b), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(
                qencode::sfpsetexp(0, u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?,
            );
        }
        MirOp::SfpMov { a, d } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
        }
        MirOp::SfpAbs { mod1, a, d } => {
            out.push(qencode::sfpabs(u32::from(a), u32::from(d), mod1).map_err(quasar_unusable)?);
        }
        MirOp::SfpCast { mod1, a, d } => {
            out.push(
                qencode::sfpcast(u32::from(a), u32::from(d), quasar_cast_mode(mod1))
                    .map_err(quasar_unusable)?,
            );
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
        MirOp::SfpGt {
            mod1: mod1 @ 8..=15,
            fp32,
            vc,
            vd,
        } => {
            quasar_compare_value(out, true, fp32, mod1, vc, vd)?;
        }
        MirOp::SfpLe {
            mod1: mod1 @ 8..=15,
            fp32,
            vc,
            vd,
        } => {
            quasar_compare_value(out, false, fp32, mod1, vc, vd)?;
        }
        MirOp::SfpGt { mod1, fp32, vc, vd } => {
            // Quasar's `SFPGT` names the `imm12_math` operand Blackhole's does
            // not, and its low bit selects the comparison mode: fp32 or
            // two's-complement `int32` (`assembly.yaml#SFPGT`).
            out.push(
                qencode::sfpgt(u32::from(fp32), u32::from(vc), u32::from(vd), mod1)
                    .map_err(quasar_unusable)?,
            );
        }
        MirOp::SfpLe { mod1, fp32, vc, vd } => {
            out.push(
                qencode::sfple(u32::from(fp32), u32::from(vc), u32::from(vd), mod1)
                    .map_err(quasar_unusable)?,
            );
        }
        MirOp::SfpExexp { mod1, a, d } => {
            out.push(qencode::sfpexexp(u32::from(a), u32::from(d), mod1).map_err(quasar_unusable)?);
        }
        MirOp::SfpExman { mod1, a, d } => {
            out.push(qencode::sfpexman(u32::from(a), u32::from(d), mod1).map_err(quasar_unusable)?);
        }
        MirOp::SfpIadd { imm, a, d, mod1 } => {
            out.push(
                qencode::sfpiadd(imm, u32::from(a), u32::from(d), mod1).map_err(quasar_unusable)?,
            );
        }
        MirOp::SfpShft { mod1, amount, a, d } => {
            out.push(qencode::sfpmov(u32::from(a), u32::from(d), 0).map_err(quasar_unusable)?);
            out.push(
                qencode::sfpshft(0, u32::from(amount), u32::from(d), mod1)
                    .map_err(quasar_unusable)?,
            );
        }
        MirOp::SfpSetcc { mod1, a } => {
            out.push(qencode::sfpsetcc(0, u32::from(a), mod1).map_err(quasar_unusable)?);
        }
        MirOp::SfpEncc {
            first,
            second,
            mod1,
        } => {
            // Quasar's `SFPENCC` names one 12-bit `imm12_math` where Blackhole
            // names a 2-bit `Imm2` and a `VD`; the lowering's `second` is the
            // zero `VD`, so the same bits are written.
            if second != 0 {
                return Err(quasar_unsupported(op));
            }
            out.push(qencode::sfpencc(first, mod1).map_err(quasar_unusable)?);
        }
        // `SFPARECIP` has no Quasar encoding in the LLK's table at all, so a
        // reciprocal stays refused rather than guessed: `other` below reports it.
        MirOp::SfpMad { mod1, a, b, c, d } => {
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
        // one `MVMUL` writes eight `Dst` rows and does not step `Dst` by
        // itself, so the tile's rows are laid out by address modifiers 0..5
        // rather than by the `at` the MIR carries.
        MirOp::Mvmul {
            reg,
            at,
            addr_mod,
            flip_a,
            flip_b,
            b_transpose: _,
            src_banks: _,
        } => {
            let clear = u32::from(flip_a) | (u32::from(flip_b) << 1);
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            out.push(qencode::mvmul(clear, 0, addr_mod, row).map_err(quasar_unusable)?);
        }
        MirOp::Elw {
            op,
            bcast,
            addr_mod,
            clear,
            accum,
            reg,
            at,
            src_banks: _,
        } => {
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
                ElwOp::Add => qencode::Elwadd::ZERO
                    .clear_dvalid(clear)
                    .dest_accum_en(u32::from(accum))
                    .instr_mod19(code)
                    .addr_mode(addr_mod)
                    .dst(row)
                    .encode(),
                ElwOp::Sub => qencode::Elwsub::ZERO
                    .clear_dvalid(clear)
                    .dest_accum_en(u32::from(accum))
                    .instr_mod19(code)
                    .addr_mode(addr_mod)
                    .dst(row)
                    .encode(),
                ElwOp::Mul => qencode::Elwmul::ZERO
                    .clear_dvalid(clear)
                    .dest_accum_en(u32::from(accum))
                    .instr_mod19(code)
                    .addr_mode(addr_mod)
                    .dst(row)
                    .encode(),
            };
            out.push(encoded.map_err(quasar_unusable)?);
        }
        MirOp::Gapool {
            flip_src_b,
            flip_src_a,
            addr_mod,
            reg,
            at,
            src_banks: _,
        } => {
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
        MirOp::Gmpool {
            flip_src_b,
            flip_src_a,
            addr_mod,
            arg_max,
            reg,
            at,
            src_banks: _,
        } => {
            // Quasar's `GMPOOL` has no argument-index field: bit 14 is reserved
            // and must be zero, where Blackhole carries `ArgMax` there.
            if arg_max != 0 {
                return Err(quasar_shape("an arg-max pool"));
            }
            let clear = u32::from(flip_src_a) | (u32::from(flip_src_b) << 1);
            let row = quasar_dst_row(out, section, reg, at, row_delta)?;
            out.push(
                qencode::Gmpool::ZERO
                    .clear_dvalid(clear)
                    .instr_mod19(1)
                    .pool_addr_mode(addr_mod)
                    .rsvd(0)
                    .dst(row)
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        MirOp::Mova2d {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move8_rows,
            reg,
            at,
        } => {
            out.push(
                qencode::Mova2D::ZERO
                    .dest_32b_lo(u32::from(use_dst32b_lo))
                    .src(src_row)
                    .addr_mode(addr_mod)
                    .instr_mod(quasar_move(MoveKind::EightOrNone, move8_rows))
                    .dst(dst_row(reg, at, row_delta))
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        MirOp::Movd2b {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move4_rows,
            transpose,
            reg,
            at,
        } => {
            out.push(
                qencode::Movd2B::ZERO
                    .dest_32b_lo(u32::from(use_dst32b_lo))
                    .src(src_row)
                    .addr_mode(addr_mod)
                    .instr_mod(quasar_move(MoveKind::FourOrNone, move4_rows))
                    .transpose(u32::from(transpose))
                    .dst(dst_row(reg, at, row_delta))
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        MirOp::Movb2d {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move8_rows,
            move4_rows,
            reg,
            at,
        } => {
            out.push(
                qencode::Movb2D::ZERO
                    .dest_32b_lo(u32::from(use_dst32b_lo))
                    .src(src_row)
                    .addr_mode(addr_mod)
                    .transfer_sz(if move8_rows {
                        2
                    } else {
                        quasar_move(MoveKind::FourOrNone, move4_rows)
                    })
                    .bcast_datum0(0)
                    .dst(dst_row(reg, at, row_delta))
                    .encode()
                    .map_err(quasar_unusable)?,
            );
        }
        MirOp::Movb2a {
            src_a_row,
            addr_mod,
            move4_rows,
            src_b_row,
        } => {
            out.push(
                qencode::movb2_a(
                    src_a_row,
                    addr_mod,
                    quasar_move(MoveKind::FourOrNone, move4_rows),
                    src_b_row,
                )
                .map_err(quasar_unusable)?,
            );
        }
        MirOp::Zerosrc {
            zero_val,
            write_mode,
            bank_mask,
            clear_src_b,
            clear_src_a,
        } => {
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
        MirOp::Setrwc {
            src_a,
            src_b,
            dst,
            flip_src_a,
            flip_src_b,
            dst_cr,
        } => {
            // Quasar's `SETRWC` writes one `rwc_val` to *every* counter its
            // mask names (`SETRWC_ARGS`, `assembly.yaml`), where Blackhole's
            // carries a separate value per counter. The MIR's three values are
            // always equal (a reset), and anything else has no encoding here.
            if src_a != src_b || src_b != dst {
                let _ = (src_a, src_b, dst);
                return Err(quasar_shape("a `SETRWC` with per-counter values"));
            }
            // `bit_mask` names the counters: `SrcA`, `SrcB`, `Dst` and the
            // fidelity counter — tt-metal's `p_setrwc::SET_ABD_F`, which is
            // what `_reset_counters_` and every Blackhole `SETRWC` here set.
            // `clear_ab_vld` is the pair of data-valid clears, `rwc_cr` names
            // the Dest carriage return.
            out.push(
                qencode::setrwc(
                    u32::from(flip_src_a) | (u32::from(flip_src_b) << 1),
                    if dst_cr { 0b0100 } else { 0 },
                    src_a,
                    0b1111,
                )
                .map_err(quasar_unusable)?,
            );
        }
        MirOp::Incrwc { src_a, src_b, dst } => {
            out.push(qencode::incrwc(0, src_a, src_b, dst).map_err(quasar_unusable)?);
        }
        MirOp::AluAccCtrl {
            fp32,
            zero_flag_src,
        } => {
            // `_configure_alu_formats_` (`llk_math_common.h:81-116`) writes the
            // whole ALU block at once, the zero flags included; Quasar's word 3
            // is not modeled. `MEASURED`: qsr refuses a TRISC store to it
            // (`tensix_cfg_wr32: reg=3`), so only the width word is written,
            // which is the field these sequences switch around a `MOVD2B`/
            // `MOVB2D` pair. The deviation is the simulator's, not a choice:
            // word 3 is where tt-metal's own block write lands too.
            let _ = zero_flag_src;
            quasar_config(
                out,
                &[(qalu::ALU_ACC_CTRL_Fp32_enabled.addr32(), u32::from(fp32))],
            )?;
        }
        MirOp::SrcAFormat { format } => {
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
        MirOp::ThreadWord { addr, value } => {
            let at = quasar_thread_word(addr)?;
            quasar_config(out, &[(at, u32::from(value))])?;
        }
        MirOp::WaitMatrix => {
            // `STALLWAIT(STALL_SFPU, 0, 0, MATH)`, exactly what
            // `_llk_math_sfpu_start_` issues before the SFPU touches rows the
            // Matrix Unit has just written (`ckernel_sfpu.h:49-56`). The class
            // mask is held back until the unit drains; a semaphore circular-buffer operation
            // after this one adds its own `STALLWAIT(STALL_SYNC, MATH)`.
            out.push(
                qbackend::stallwait(qbackend::block::SFPU, &[qbackend::res::MATH])
                    .map_err(quasar_unusable)?,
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
    match addr {
        BH_FIDELITY => Ok(QS_FIDELITY + MATH),
        12..=19 => Ok(AB0 + SLOTS * MATH + (addr - 12)),
        28..=35 => Ok(DST0 + SLOTS * MATH + (addr - 28)),
        _ => Err(quasar_shape(
            "a `ThreadConfig` word with no Quasar counterpart",
        )),
    }
}

/// The pack hart's program: one `PACR0_TILE_INC` per tile out of `Dst`
/// (`_llk_pack_mop_config_`, `llk_pack.h:27-40`).
fn encode_pack_quasar(m: &MachineKernel, ops: &[MirOp], out: &mut Stream) -> Result<(), ttStatus> {
    if ops.is_empty() {
        return Ok(());
    }
    out.rv(rv::lw(reg::A6, reg::A0, crate::mover::ARG_IFACE as i32 * 4));
    quasar_await_ready(out)?;
    let idle = quasar_idle(Core::Pack);
    let mut in_format: Option<u32> = None;
    // `None` means "not written yet", not "the pass-through mask": the packer's
    // `Config` outlives the program that wrote it, so a launch that inherits an
    // edge mask from the one before it must write the pass-through values
    // before it packs anything (`_llk_pack_reduce_mask_clear_`).
    let mut pack_mask: Option<PackMask> = None;
    let mut bd: Option<(Cb, u32)> = None;
    let mut loops = Vec::new();
    for (index, op) in ops.iter().enumerate() {
        out.cur_tag = index as u32;
        out.note(index, op);
        if encode_int(op, out, &mut loops, &COMPUTE_PAIRS, m.core_info)? {
            continue;
        }
        match *op {
            MirOp::Loop { count } => {
                in_format = None;
                bd = None;
                open_loop(out, &mut loops, count)?;
            }
            MirOp::EndLoop => close_loop(out, &mut loops)?,
            MirOp::CbReserve { cb, n } => {
                out.asm(|a| {
                    rv::cb::reserve_back(a, reg::A6, u32::from(cb), n, [reg::T0, reg::T1, reg::T2])
                })?;
            }
            MirOp::QuasarPackBase { cb, .. } => {
                let info = &m.cbs[cb];
                let format = quasar_l1_format(info.dtype);
                if bd != Some((cb, format)) {
                    quasar_bd(out, QUASAR_PACK_BD, info.base, format)?;
                    bd = Some((cb, format));
                }
                quasar_page(
                    out,
                    set_dst_tile_word(QUASAR_ENGINE_PACK0),
                    cb,
                    info,
                    rv::cb::WR_PTR,
                )?;
            }
            MirOp::SetPackConfig {
                dtype,
                mask,
                l1_acc,
            } => {
                if l1_acc {
                    return Err(quasar_shape("an L1-accumulating pack"));
                }
                // The packer's input is the math `Dst`; its L1 output format is
                // the descriptor's (`llk_pack_common.h:105-124`). The input is
                // the bank's own format for the value's dtype — `Int32` for an
                // integer body, the float format otherwise (`data_format.cpp`
                // `get_single_pack_src_format`) — so a pack that would convert
                // between formats has no Quasar arm yet.
                if quasar_l1_format(dtype) != quasar_dst_format(dtype, m.dst_is_16_bit) {
                    return Err(quasar_shape("a converting pack"));
                }
                let format = quasar_dst_format(dtype, m.dst_is_16_bit);
                if in_format != Some(format) {
                    quasar_config(
                        out,
                        &[(qthcon::THCON_PACKER0_REG0_IN_DATA_FORMAT.addr32(), format)],
                    )?;
                    in_format = Some(format);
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
            MirOp::SetPackOffset { reg, at } => {
                // The `Dst` tile the packer reads; a partial tile is not lowered.
                if at != 0 {
                    return Err(quasar_shape("a pack that starts inside a tile"));
                }
                out.push(
                    qencode::set_src_tile_face_row_idx(
                        QUASAR_TILE_SEL,
                        QUASAR_ENGINE_PACK0,
                        u32::from(reg),
                    )
                    .map_err(quasar_unusable)?,
                );
            }
            MirOp::PackRows { rows, .. } => {
                if rows != Dst::ROWS {
                    return Err(quasar_shape("a pack shorter than a tile"));
                }
                out.push(
                    qencode::pacr0_tile_inc(1, 0, QUASAR_PACK_BD, 0).map_err(quasar_unusable)?,
                );
            }
            MirOp::CbPush { cb, n } => {
                out.push(
                    qbackend::stallwait(qbackend::block::SYNC, idle).map_err(quasar_unusable)?,
                );
                out.asm(|a| {
                    rv::coprocessor_done_quasar(a);
                    rv::cb::push_back(
                        a,
                        reg::A6,
                        u32::from(cb),
                        n,
                        [reg::T0, reg::T1, reg::T2, reg::T6],
                    )
                })?;
            }
            MirOp::SemPost { sem } => {
                out.extend(qbackend::post_after(quasar_semaphore(sem)?, idle));
            }
            MirOp::SemWait { sem, .. } => {
                out.extend(qbackend::take_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_ZERO,
                    quasar_block(Core::Pack),
                    idle,
                ));
            }
            MirOp::SemWaitNoGet { sem, .. } => {
                out.extend(qbackend::wait_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_ZERO,
                    quasar_block(Core::Pack),
                    idle,
                ));
            }
            MirOp::SemGet { sem } => {
                out.extend(qbackend::get_after(quasar_semaphore(sem)?, idle));
            }
            MirOp::SemWaitFree { sem } => {
                out.extend(qbackend::wait_after(
                    quasar_semaphore(sem)?,
                    qbackend::cond::STALL_ON_MAX,
                    quasar_block(Core::Pack),
                    idle,
                ));
            }
            other => return Err(quasar_unsupported(&other)),
        }
    }
    if !loops.is_empty() {
        let status = ttStatus::TT_ERROR_ENDLOOP_MACHINE;
        eprintln!(
            "libskamandros: {status}: the Quasar pack program ends with {} loop(s) still open",
            loops.len()
        );
        return Err(status);
    }
    Ok(())
}

/// Every program a Quasar launch stages: the two movers and the three compute
/// harts.
pub fn quasar_programs(m: &MachineKernel) -> Result<crate::module::QuasarProgram, ttStatus> {
    let mut out = Words::default();
    encode_mover(m, Core::Reader, false, &mut out.reader)?;
    encode_mover(m, Core::Writer, true, &mut out.writer)?;
    let unpack: Vec<MirOp> = m.stream(Core::Unpack).collect();
    let math: Vec<MirOp> = m.stream(Core::Math).collect();
    let pack: Vec<MirOp> = m.stream(Core::Pack).collect();
    encode_unpack_quasar(m, &unpack, &mut out.t0)?;
    encode_math_quasar(m, &math, &mut out.t1)?;
    encode_pack_quasar(m, &pack, &mut out.t2)?;
    let [reader, t0, t1, t2, writer] = out.words()?;
    Ok(crate::module::QuasarProgram {
        reader,
        writer,
        unpack: t0,
        math: t1,
        pack: t2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::LReg;

    /// A `bf4` `Src` unpack carries its whole scale in the config: the forced
    /// shared exponent 129 with `REG2_Force_shared_exp` set, and descriptor
    /// bit 5 (`NoBFPExpSection`) on, because the 512-byte page has no exponent
    /// block. A missing `Force_shared_exp`
    /// would make the unpacker walk an exponent stream that is not there, and
    /// a missing bit 5 is the same page read as if it had one.
    #[test]
    fn a_bf4_src_unpack_forces_the_shared_exponent_and_has_no_exp_section() {
        let mut words = ConfigWords::new();
        src_unpack_config(&mut words, 0, DType::Bf4, false, false, 0, true)
            .expect("a bf4 Src config");
        let at = |addr: u16| {
            words
                .words()
                .iter()
                .find(|(a, _)| *a == addr)
                .map(|(_, v)| *v)
        };
        let force = at(thcon::THCON_SEC0_REG2_Force_shared_exp.addr32())
            .expect("the forced-exponent enable is written");
        assert_ne!(
            force & 0x100,
            0,
            "REG2_Force_shared_exp is not set: the unpacker would read an exponent stream"
        );
        let exp = at(unpack0::UNP0_FORCED_SHARED_EXP_shared_exp.addr32())
            .expect("the forced shared exponent is written");
        assert_eq!(exp & 0xff, 129, "the recorded forced exponent is 129");
        let desc = at(thcon::THCON_SEC0_REG0_TileDescriptor.addr32())
            .expect("the tile descriptor's first word is written");
        assert_eq!(
            desc & 0xf,
            DATA_FORMAT_BFP4_B,
            "the descriptor names Bfp4_b"
        );
        assert_ne!(desc & (1 << 5), 0, "NoBFPExpSection (bit 5) is not set");
        assert_ne!(desc & (1 << 4), 0, "IsUncompressed (bit 4) is not set");
    }

    /// A math stream with one `Repeat` row body (load, lane move, store) run
    /// 32 times, and its unrolled equivalent with baked trip rows.
    fn repeat_pair() -> (Vec<MirOp>, Vec<MirOp>) {
        let lane = LReg(0);
        let body = vec![
            MirOp::Sfpload {
                lreg: lane,
                reg: Dst(0),
                at: 0,
                dtype: DType::F32,
            },
            MirOp::SfpMov {
                a: lane,
                d: LReg(1),
            },
            MirOp::Sfpstore {
                lreg: LReg(1),
                reg: Dst(1),
                at: 0,
                dtype: DType::F32,
            },
        ];
        let mut repeated = vec![MirOp::Repeat {
            len: body.len() as u16,
            count: 32,
        }];
        repeated.extend(body);
        let mut unrolled = Vec::new();
        for k in 0..32u32 {
            unrolled.push(MirOp::Sfpload {
                lreg: lane,
                reg: Dst(0),
                at: 2 * k,
                dtype: DType::F32,
            });
            unrolled.push(MirOp::SfpMov {
                a: lane,
                d: LReg(1),
            });
            unrolled.push(MirOp::Sfpstore {
                lreg: LReg(1),
                reg: Dst(1),
                at: 2 * k,
                dtype: DType::F32,
            });
        }
        (repeated, unrolled)
    }

    fn math_tensix_riscv(ops: &[MirOp]) -> (usize, usize) {
        let mut out = Stream::default();
        encode_math(ops, &mut out, false, 0).expect("the math program encodes");
        let mut tensix = 0;
        let mut riscv = 0;
        for e in out.rendered() {
            match e {
                Elem::Tensix(_) => tensix += 1,
                Elem::Riscv(_) => riscv += 1,
            }
        }
        (tensix, riscv)
    }

    /// `SRCA_SET_SetOvrdWithAddr` is a config-unit write the unpacker reads
    /// when the `UNPACR` executes, so the toggle must be committed before the
    /// next unpack even when the *config bank* is unchanged. The sequence
    /// below alternates unpackers so the third config toggles the bit back
    /// under a cached bank: without the commit stall the `Dst` unpack reads
    /// through the previous override (`ttsim`: `unpack_to_dst:
    /// SRCA_SET_SetOvrdWithAddr=1`) and the card reads a stale address.
    #[test]
    fn a_cached_unpack_config_still_commits_the_override_toggle() {
        let cfg = |unit: u8, to_src: bool| MirOp::UnpackConfig {
            unit,
            to_src,
            // A `Src` unpack has no `f32` register format; `Dst` takes the page.
            dtype: if to_src { DType::Tf32 } else { DType::F32 },
            haloize: false,
            add_dest_cntr: false,
            ch1_z_stride: 0,
        };
        let config_busy = |ops: &[MirOp]| -> usize {
            let mut out = Stream::default();
            encode_unpack(ops, &mut out, false, 0, false).expect("the unpack program encodes");
            out.rendered()
                .iter()
                .filter(|e| match e {
                    Elem::Tensix(i) => {
                        let def = i.def();
                        def.mnemonic() == "STALLWAIT"
                            && def
                                .fields()
                                .iter()
                                .any(|f| f.name() == "ConditionMask" && f.extract(i.word()) == 4096)
                    }
                    Elem::Riscv(_) => false,
                })
                .count()
        };
        // `Dst` on unit 0, `Src` on unit 1: the bank of unit 0 is cached and
        // the second config's toggle is the only thing between them.
        let first = [cfg(0, false), cfg(1, true)];
        // The third op is the same `Dst` config again: its bank is cached, so
        // only the toggle's own commit can order it.
        let mut repeat = first.to_vec();
        repeat.push(cfg(0, false));
        let before = config_busy(&first);
        let after = config_busy(&repeat);
        assert_eq!(
            after - before,
            1,
            "the cached config's override toggle is not committed (stalls {before} -> {after})"
        );
    }

    /// A run-time-bounded loop (`LoopReg`) is the same loop head as a literal
    /// one and must forget the unpacker's runtime config state there too. It
    /// arrives through `encode_int`, so a forget placed only in the
    /// `MirOp::Loop` arm left the cache describing the listing before the loop
    /// while the card entered it from the body's tail: the first `Dst` unpack of
    /// trip 2 was emitted without the `SRCA_SET_SetOvrdWithAddr` clear, ran
    /// through the `Src` override the body left set, and read the Src address
    /// (ttsim: `unpack_to_dst: SRCA_SET_SetOvrdWithAddr=1`; the card: the l2
    /// fold's per-trip drift, exact under a literal bound).
    #[test]
    fn a_runtime_bounded_loop_head_forgets_the_unpack_toggle() {
        let dst = MirOp::UnpackConfig {
            unit: 0,
            to_src: false,
            dtype: DType::F32,
            haloize: false,
            add_dest_cntr: false,
            ch1_z_stride: 0,
        };
        // The `SRCA_SET_SetOvrdWithAddr` writes: `CfgIndex` 5, whatever the
        // value, including the one `thread_config` makes before anything runs.
        let toggles = |ops: &[MirOp]| -> usize {
            let mut out = Stream::default();
            encode_unpack(ops, &mut out, false, 0, false).expect("the unpack program encodes");
            out.rendered()
                .iter()
                .filter(|e| match e {
                    Elem::Tensix(i) => {
                        let def = i.def();
                        def.mnemonic() == "SETC16"
                            && def
                                .fields()
                                .iter()
                                .any(|f| f.name() == "CfgIndex" && f.extract(i.word()) == 5)
                    }
                    Elem::Riscv(_) => false,
                })
                .count()
        };
        let program = |head: MirOp| -> Vec<MirOp> { vec![dst, head, dst, MirOp::EndLoop] };
        let konst = toggles(&program(MirOp::Loop { count: 2 }));
        let runtime = toggles(&program(MirOp::LoopReg { reg: 3 }));
        assert_eq!(
            runtime, konst,
            "a run-time-bounded loop head forgets less than a literal one \
             (toggle writes {runtime} vs {konst})"
        );
        // `thread_config`'s prologue clear, then the body's `Dst` after the head
        // forgot the cache. The `Dst` before the loop writes nothing, which is
        // exactly the elision that became stale at the head.
        assert_eq!(
            konst, 2,
            "the loop body's `Dst` did not re-clear the toggle"
        );
    }

    /// A `Repeat` is a loop around its body, not 32 copies of it: one body
    /// plus the loop and counter words, against the unrolled 32. The per-trip
    /// `INCRWC` steps `Dst` two rows, which is the `row_delta` the unrolled
    /// encoding baked into every `Sfpload`/`Sfpstore` (`dst_row`).
    #[test]
    fn a_repeat_body_is_one_copy_in_a_loop() {
        let (r, u) = repeat_pair();
        let (lt, lr) = math_tensix_riscv(&r);
        let (ut, ur) = math_tensix_riscv(&u);
        assert_eq!(ut - lt, 90, "the loop saves 90 Tensix words");
        assert_eq!(lr - ur, 9, "the loop is 9 RISC-V words");
    }

    /// A body with a `Dst`-rowed FPU op is refused, not replayed wrong: the
    /// trip `INCRWC` only steps the rows `Sfpload`/`Sfpstore` name.
    #[test]
    fn a_repeat_with_a_dst_rowed_op_is_refused() {
        let (mut r, _) = repeat_pair();
        r.insert(
            2,
            MirOp::Elw {
                op: ElwOp::Add,
                bcast: Bcast::None,
                addr_mod: 0,
                clear: 0,
                accum: false,
                reg: Dst(1),
                at: 0,
                src_banks: 3,
            },
        );
        r[0] = MirOp::Repeat { len: 4, count: 32 };
        let mut out = Stream::default();
        let err = encode_math(&r, &mut out, false, 0).expect_err("an Elw body refuses");
        assert_eq!(err, ttStatus::TT_ERROR_MATH_REPEAT_BODY);
    }

    /// A packer program with `packs` identical packs, each of the same 32x32
    /// `f32` tile shape with a different `Dst` row.
    fn packs(count: u8) -> MachineKernel {
        let mut m = MachineKernel::default();
        for pack in 0..count {
            let at = u32::from(pack) * 2;
            m.push(Core::Pack, MirOp::CbReserve { cb: Cb(0), n: 1 });
            crate::lower::push_pack_base(&mut m, Cb(0), 0, None).expect("the packer base encodes");
            m.push(
                Core::Pack,
                MirOp::SetPackConfig {
                    dtype: DType::F32,
                    mask: PackMask::None,
                    l1_acc: false,
                },
            );
            m.push(Core::Pack, MirOp::SetPackOffset { reg: Dst(0), at });
            m.push(
                Core::Pack,
                MirOp::PackRows {
                    rows: Dst::ROWS,
                    last: true,
                },
            );
            m.push(Core::Pack, MirOp::CbPush { cb: Cb(0), n: 1 });
        }
        m
    }

    fn pack_words(count: u8) -> usize {
        let words = encode(&packs(count), false)
            .expect("the packer program encodes")
            .words()
            .expect("the words are inline");
        words[3].len()
    }

    /// The packer's `Config` bank is written once for a run of packs that share
    /// a format and edge mask: a pack that changes only its `Dst` row rewrites
    /// that one field, not the 32 the bank holds (`pack_config`). This is the
    /// point of the split into `SetPackConfig`/`SetPackOffset`/`PackRows`; with
    /// one `Pack` op every pack paid for the whole bank.
    #[test]
    fn a_second_pack_rewrites_only_the_row() {
        let one = pack_words(1);
        let two = pack_words(2);
        let whole_bank = pack_config_words() * 3 + 1;
        // Measured: a pack is 131 words, a second identical one 82 (its base,
        // its row, the Y reset and the sixteen `PACR`s), and the bank alone is
        // 130 — so a run of packs no longer pays for the bank per pack.
        let second = two - one;
        assert!(
            second < whole_bank,
            "the second pack costs {second} words, the bank alone is {whole_bank}"
        );
    }

    /// The words `pack_config` seeds, i.e. what a full bank write costs before
    /// the `SETDMAREG` pairs are counted.
    fn pack_config_words() -> usize {
        let mut words = ConfigWords::new();
        pack_config(&mut words, DType::F32, false, PackMask::None, false)
            .expect("the pack config fits");
        words.program_len()
    }

    /// The pack's `Config` names its conversion mode completely: which width
    /// the packer reads from `Dst`, the intermediate format the early stage
    /// produces, and where the late stage lands in L1. `pack_config` wrote the
    /// first and last but left `IntermediateFormat` to the previous program,
    /// and that field is what selects the rounding early conversion over this
    /// pack's truncation (`Packers/FormatConversion.md`, "Configuring the
    /// conversions"; tt-metal's `set_packer_config` writes it from the `Dst`
    /// format, `cpack_common.h:586`).
    #[test]
    fn a_pack_names_its_early_conversion() {
        for (dst_is_16_bit, dst, read_32b) in
            [(false, DATA_FORMAT_FP32, 1), (true, DATA_FORMAT_BF16, 0)]
        {
            let mut words = ConfigWords::new();
            pack_config(
                &mut words,
                DType::Bf16,
                dst_is_16_bit,
                PackMask::None,
                false,
            )
            .unwrap();
            let read = |field: tt_isa::cfg::ConfigField| {
                let (_, word) = words
                    .words()
                    .iter()
                    .find(|(at, _)| *at == field.addr32())
                    .expect("pack_config writes every field it names");
                field.extract(*word)
            };
            assert_eq!(read(alu::ALU_FORMAT_SPEC_REG2_Dstacc), dst);
            assert_eq!(read(thcon::THCON_SEC0_REG1_In_data_format), dst);
            assert_eq!(
                read(thcon::THCON_SEC0_REG1_Out_data_format),
                DATA_FORMAT_BF16
            );
            assert_eq!(read(pack0::PCK_DEST_RD_CTRL_Read_32b_data), read_32b);
            assert_eq!(read(pack0::PCK_DEST_RD_CTRL_Read_int8), 0);
            assert_eq!(read(pack0::PCK_DEST_RD_CTRL_Round_10b_mant), 0);
        }
    }

    /// `Pack_L1_Acc` is the packer's accumulate bit (tt-metal's
    /// `packer_l1_acc`): set only by `store ... += %acc`, and part of the
    /// config's identity, so a `+=` after a `=` with the same format rewrites
    /// it instead of being skipped by the config cache.
    #[test]
    fn a_pack_accumulates_only_when_asked() {
        for l1_acc in [false, true] {
            let mut words = ConfigWords::new();
            pack_config(&mut words, DType::Bf16, true, PackMask::None, l1_acc).unwrap();
            let (_, word) = words
                .words()
                .iter()
                .find(|(at, _)| *at == thcon::THCON_SEC0_REG1_Pack_L1_Acc.addr32())
                .expect("pack_config writes the accumulate bit");
            assert_eq!(
                thcon::THCON_SEC0_REG1_Pack_L1_Acc.extract(*word),
                u32::from(l1_acc)
            );
        }
    }

    /// A row pack's edge mask keeps only the first row: tt-metal's Default
    /// tiled `REDUCE_COL` mask is mapping `0x1` (`llk_pack_common.h`), and a
    /// second-row pass-through leaked the pool's scratch rows into output
    /// row 1 on the card (a `sum_col` gate read 3727.8 / run-varying residue
    /// at element 16 instead of 0, while solo factor runs stayed exact). The
    /// 1x32-row mapping `0x5` is the Untilize mode, not this Default pack:
    /// the row's second half comes from the remapped `Dst` row.
    #[test]
    fn a_row_pack_passes_as_many_rows_as_the_bank_holds() {
        for dst_is_16_bit in [false, true] {
            let mut words = ConfigWords::new();
            pack_config(&mut words, DType::F32, dst_is_16_bit, PackMask::Col, false).unwrap();
            let read = |field: tt_isa::cfg::ConfigField| {
                let (_, word) = words
                    .words()
                    .iter()
                    .find(|(at, _)| *at == field.addr32())
                    .expect("pack_config writes every field it names");
                field.extract(*word)
            };
            assert_eq!(read(pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_0), 1);
            assert_eq!(
                read(pack0::TILE_ROW_SET_MAPPING_1_row_set_mapping_1),
                0,
                "the second row is masked out on a {}-bit Dst",
                if dst_is_16_bit { "16" } else { "32" }
            );
            assert_eq!(read(pack0::PCK_EDGE_OFFSET_SEC1_mask), 0xFFFF);
        }
    }

    /// The one thing the two target variants differ in: the unpacker's tile
    /// descriptor. Words 2 and 3 are zero for a tile this compiler stages, so
    /// the simulator's program omits them (`ttsim` refuses the write) and the
    /// card's writes them (`Config` outlives the program that wrote it). Both
    /// config paths — `Dst` and `Src` — must agree.
    #[test]
    fn the_tile_descriptor_tail_is_written_only_for_the_card() {
        let base = thcon::THCON_SEC0_REG0_TileDescriptor.addr32();
        for tail in [false, true] {
            let mut dst = ConfigWords::new();
            unpack_config(&mut dst, 1024, 0, DType::F32, false, false, 0, tail).unwrap();
            let mut src = ConfigWords::new();
            src_unpack_config(&mut src, 0, DType::Tf32, false, false, 0, tail).unwrap();
            for (name, words) in [("dst", &dst), ("src", &src)] {
                let tail_words: Vec<(u16, u32)> = words
                    .words()
                    .iter()
                    .copied()
                    .filter(|&(at, _)| at == base + 2 || at == base + 3)
                    .collect();
                if tail {
                    assert_eq!(
                        tail_words,
                        [(base + 2, 0), (base + 3, 0)],
                        "{name}: the card needs the whole descriptor"
                    );
                } else {
                    assert!(
                        tail_words.is_empty(),
                        "{name}: the simulator's variant omits the all-zero tail"
                    );
                }
            }
        }
    }
}
