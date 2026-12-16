// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Loop-invariant code motion over the machine IR.
//!
//! The machine program is one flat list, and every op carries the core it runs
//! on. Traversal is therefore per core: a hoist moves an op inside its own
//! core's stream and never touches another core's orders. The loops are
//! [`Op::Loop`]/[`Op::EndLoop`] and [`Op::LoopReg`]/[`Op::EndLoop`];
//! a `0` `Loop` is a body that never runs and a `LoopReg` is a trip count the
//! compiler cannot bound, so neither hoists — moving a body out of either would
//! run it when the program does not.
//!
//! Only a *prefix* of a loop body is moved. Hoisting a write earlier than a
//! read of the state it writes would change what that read sees, so a config
//! write that is preceded by an op in the body stays where it is. The target
//! this pass was written for — a `SETC16`/`Setrwc` block at the top of a tile
//! body — is exactly such a prefix.
//!
//! The one thing the pass must never do is change the program, so the
//! hoistable set is a whitelist of value-less hardware-configuration writes.
//! `Setrwc`/`Incrwc` are not in it: they reset or advance the row counters the
//! Matrix Unit and the SFPU mutate as they run, so the value a later iteration
//! starts from is *not* the value the op writes. The same goes for semaphores,
//! cb operations, NoC requests and polls, L1/DRAM stores, and every op that
//! writes a `DstId` or a lane register. Anything not in the whitelist is left in
//! place; a missed hoist is free.

use std::collections::{HashMap, HashSet};

use crate::kernel::{Core, IOp, Kernel, Op};
use crate::status::ttStatus;

/// `op` with every read of `from` renamed to `to`, or `None` when the op
/// reads `from` through a field this does not cover (the caller then refuses
/// the candidate -- a missed rename would silently break the program).
fn subst_reads(op: &Op, from: u8, to: u8) -> Option<Op> {
    let sub = |r: u8| if r == from { to } else { r };
    let mut probe = Vec::new();
    reg_reads(op, &mut probe);
    if !probe.contains(&from) {
        return Some(op.clone());
    }
    Some(match op.clone() {
        Op::SemPollBelow { sem, bound } => Op::SemPollBelow { sem, bound: sub(bound) },
        Op::SemWait { sem, before } => Op::SemWait { sem, before: sub(before) },
        Op::SemWaitNoGet { sem, before } => Op::SemWaitNoGet { sem, before: sub(before) },
        Op::Sw { value, base, at } => Op::Sw { value: sub(value), base: sub(base), at },
        Op::Bne { a, b, imm } => Op::Bne { a: sub(a), b: sub(b), imm },
        Op::NiuReadsFlushed { received, issued } => Op::NiuReadsFlushed { received, issued: sub(issued) },
        Op::NiuWritesFlushed { acked, issued, outstanding } => Op::NiuWritesFlushed { acked, issued: sub(issued), outstanding },
        Op::Addi { d, s, imm } => Op::Addi { d, s: sub(s), imm },
        Op::CmdbufWrReg { buffer, register, value } => Op::CmdbufWrReg { buffer, register, value: sub(value) },
        Op::L1PollNonZero { base, reg, .. } => Op::L1PollNonZero { base: sub(base), reg },
        Op::L1PollBelow { base, reg, bound, .. } => Op::L1PollBelow { base: sub(base), reg, bound: sub(bound) },
        Op::IfNonZero { cond } => Op::IfNonZero { cond: sub(cond) },
        Op::LoopReg { reg } => Op::LoopReg { reg: sub(reg) },
        Op::Lw { reg, base, at } => Op::Lw { reg, base: sub(base), at },
        Op::IArith { op, d, a, b } => Op::IArith { op, d, a: sub(a), b: sub(b) },
        Op::Cmov { cond, a, b, d } => Op::Cmov { cond: sub(cond), a: sub(a), b: sub(b), d },
        Op::SetDmaReg { value, target, high } => Op::SetDmaReg { value: sub(value), target, high },
        Op::QuasarUnpackBase { cb, unit, offset, extra } => Op::QuasarUnpackBase { cb, unit, offset, extra: extra.map(sub) },
        Op::QuasarPackBase { cb, offset, extra } => Op::QuasarPackBase { cb, offset, extra: extra.map(sub) },
        _ => return None,
    })
}

/// `op` with its destination register renamed `from` -> `to` (and any read
/// of `from` renamed too, for the init copies whose chain reads its own
/// intermediate values). `None` for an op with no destination to rename.
fn subst_dst(op: &Op, from: u8, to: u8) -> Option<Op> {
    let sub = |r: u8| if r == from { to } else { r };
    match op.clone() {
        Op::Li { reg, value } if reg == from => Some(Op::Li { reg: to, value }),
        Op::LoadArg { reg, arg } if reg == from => Some(Op::LoadArg { reg: to, arg }),
        Op::Lw { reg, base, at } if reg == from => Some(Op::Lw { reg: to, base: sub(base), at }),
        Op::LoadCoord { reg, axis } if reg == from => Some(Op::LoadCoord { reg: to, axis }),
        Op::Addi { d, s, imm } if d == from => Some(Op::Addi { d: to, s: sub(s), imm }),
        Op::IArith { op, d, a, b } if d == from => Some(Op::IArith { op, d: to, a: sub(a), b: sub(b) }),
        Op::Cmov { cond, a, b, d } if d == from => Some(Op::Cmov { cond: sub(cond), a: sub(a), b: sub(b), d: to }),
        _ => (reg_write(op) != Some(from)).then_some(op.clone()),
    }
}

/// The configuration state a hoistable op writes.
///
/// One variant per register bank entry the machine IR names, so two writes to
/// the same state conflict and two distinct states do not. `ThreadCfg` is a
/// `ThreadConfig` entry, which `SETC16` addresses by entry number; the rest are
/// the `Config` banks and the unpacker's/packer's own address state, which are
/// different spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum State {
    ThreadCfg(u16),
    Adczw,
    Adcx(u8),
    UnpackCfg(u8),
    AluAccCtrl,
    SrcAFormat,
    PackCfg,
    PackOffset,
    UnpackDst,
}

/// The one predicate: what a hoistable op writes, or `None` for every op that
/// stays where it is.
///
/// The arms are the predicate's whole list. An op that gains a new config
/// register (a new `Op` variant) is not hoistable until it is added here —
/// by omission, never by a wildcard that guesses.
fn write_state(op: &Op) -> Option<State> {
    match *op {
        Op::ThreadWord { addr, .. } => Some(State::ThreadCfg(addr)),
        Op::Setadczw { .. } => Some(State::Adczw),
        Op::Setadcx { unit, .. } => Some(State::Adcx(unit)),
        Op::UnpackConfig { unit, .. } => Some(State::UnpackCfg(unit)),
        Op::AluAccCtrl { .. } => Some(State::AluAccCtrl),
        Op::SrcAFormat { .. } => Some(State::SrcAFormat),
        Op::SetPackConfig { .. } => Some(State::PackCfg),
        Op::SetPackOffset { .. } => Some(State::PackOffset),
        Op::Setdst { .. } => Some(State::UnpackDst),
        _ => None,
    }
}

/// One op with its position in its core's stream, so a move can name both the
/// op and the loop marker it moves before. Borrows the snapshot's op: only
/// ops that actually move are cloned, at the insert.
#[derive(Clone, Copy)]
struct Item<'a> {
    at: usize,
    op: &'a Op,
}

/// A core's stream, parsed into the blocks the passes have to respect.
#[derive(Clone)]
enum Node<'a> {
    Op(Item<'a>),
    Loop { marker: Item<'a>, body: Vec<Node<'a>> },
    If { marker: Item<'a>, body: Vec<Node<'a>> },
    Repeat { marker: Item<'a>, body: Vec<Node<'a>> },
}

struct Parser<'a> {
    seq: &'a [&'a Op],
    at: usize,
}

impl<'a> Parser<'a> {
    /// Parse one block. A closing marker is left for the caller: a `Loop`'s
    /// `EndLoop` and an `IfNonZero`'s `EndIf` are consumed by their own arm.
    fn block(&mut self) -> Result<Vec<Node<'a>>, ttStatus> {
        let mut nodes = Vec::new();
        while self.at < self.seq.len() {
            let op: &Op = self.seq[self.at];
            match *op {
                Op::EndLoop | Op::EndIf => break,
                Op::Loop { .. } | Op::LoopReg { .. } => {
                    let marker = Item { at: self.at, op };
                    self.at += 1;
                    let body = self.block()?;
                    if !matches!(self.seq.get(self.at), Some(Op::EndLoop)) {
                        return Err(crate::status::internal_bug("licm: a loop has no matching endloop"));
                    }
                    self.at += 1;
                    nodes.push(Node::Loop { marker, body });
                }
                Op::IfNonZero { .. } => {
                    let marker = Item { at: self.at, op };
                    self.at += 1;
                    let body = self.block()?;
                    if !matches!(self.seq.get(self.at), Some(Op::EndIf)) {
                        return Err(crate::status::internal_bug("licm: an if has no matching endif"));
                    }
                    self.at += 1;
                    nodes.push(Node::If { marker, body });
                }
                Op::Repeat { len, .. } => {
                    let marker = Item { at: self.at, op };
                    self.at += 1;
                    let mut body = Vec::with_capacity(usize::from(len));
                    for _ in 0..len {
                        let Some(&op) = self.seq.get(self.at) else {
                            return Err(crate::status::internal_bug("licm: a repeat runs past its core's stream"));
                        };
                        body.push(Node::Op(Item { at: self.at, op }));
                        self.at += 1;
                    }
                    nodes.push(Node::Repeat { marker, body });
                }
                _ => {
                    nodes.push(Node::Op(Item { at: self.at, op }));
                    self.at += 1;
                }
            }
        }
        Ok(nodes)
    }
}

/// Count every configuration write in a block, including the nested blocks: a
/// candidate only hoists when it is the only writer of the state it writes.
fn count_writes(nodes: &[Node<'_>], counts: &mut HashMap<State, usize>) {
    for node in nodes {
        match node {
            Node::Op(item) => {
                if let Some(state) = write_state(item.op) {
                    *counts.entry(state).or_default() += 1;
                }
            }
            Node::Loop { body, .. } | Node::If { body, .. } | Node::Repeat { body, .. } => {
                count_writes(body, counts);
            }
        }
    }
}

/// Take the invariant configuration writes out of a loop body.
///
/// The writes need not be the body's leading run: an address computed in
/// per-iteration registers (`Li`/`Lw`/`IArith`) and a dataflow wait do not
/// read the unpacker's or the packer's configuration, so a write to that
/// configuration may move above them. A write is taken only when the body
/// writes its state exactly once and every op between the body head and it is
/// in [`transparent`]. The configuration fields are immediates (the two ops
/// that carry a `DstId` carry the tile index, not a CPU register), so there is
/// no operand to check -- the invariance test zyx's
/// `loop_invariant_code_motion` makes over an op's operands
/// (`zyx/src/kernel/licm.rs`) holds by construction here. Anything else stops
/// the scan, because a missed hoist is free and a wrong one is a wrong
/// program.
/// The CPU register an op writes, for the scalar half of the hoist. The
/// variants are every `Op` in `../op.rs` carrying a destination register
/// (`Li`/`LoadArg`/`Lw`/`Increment`/`Addi`/`LoadCoord`/`IArith`/`Cmov`);
/// Tensix, semaphore, CB and NoC ops write no CPU register. `Increment` is
/// counted (it is a write) but is never itself a candidate: it advances a
/// loop-carried counter.
fn reg_write(op: &Op) -> Option<u8> {
    match op {
        Op::Li { reg, .. }
        | Op::LoadArg { reg, .. }
        | Op::Lw { reg, .. }
        | Op::Increment { reg }
        | Op::LoadCoord { reg, .. }
        | Op::RoccPoll { reg, .. }
        | Op::L1PollNonZero { reg, .. }
        | Op::L1PollBelow { reg, .. } => Some(*reg),
        Op::Addi { d, .. } | Op::IArith { d, .. } | Op::Cmov { d, .. } => Some(*d),
        _ => None,
    }
}

/// The CPU registers an op reads, for the IVSR use conditions. Every variant
/// in `../op.rs` carrying a source register is listed; the rest read none
/// (their operands are immediates, semaphore numbers or CB ids).
fn reg_reads(op: &Op, out: &mut Vec<u8>) {
    match op {
        Op::SemPollBelow { bound, .. } | Op::SemWait { before: bound, .. } | Op::SemWaitNoGet { before: bound, .. } => out.push(*bound),
        Op::Sw { value, base, .. } => out.extend([*value, *base]),
        Op::Bne { a, b, .. } => out.extend([*a, *b]),
        Op::NiuReadsFlushed { issued, .. } => out.push(*issued),
        Op::NiuWritesFlushed { issued, .. } => out.push(*issued),
        Op::Increment { reg } | Op::LoopReg { reg } => out.push(*reg),
        Op::RoccPoll { .. } => {}
        Op::Addi { s, .. } => out.push(*s),
        Op::CmdbufWrReg { value, .. } => out.push(*value),
        Op::L1PollNonZero { base, .. } => out.push(*base),
        Op::L1PollBelow { base, bound, .. } => out.extend([*base, *bound]),
        Op::IfNonZero { cond } => out.push(*cond),
        Op::Lw { base, .. } => out.push(*base),
        Op::IArith { a, b, .. } => out.extend([*a, *b]),
        Op::Cmov { cond, a, b, .. } => out.extend([*cond, *a, *b]),
        Op::SetDmaReg { value, .. } => out.push(*value),
        Op::QuasarUnpackBase { extra: Some(r), .. } | Op::QuasarPackBase { extra: Some(r), .. } => out.push(*r),
        _ => {}
    }
}

/// Count every CPU-register write in a block, at any depth.
fn count_reg_writes(nodes: &[Node<'_>], counts: &mut HashMap<u8, usize>) {
    for node in nodes {
        match node {
            Node::Op(item) => {
                if let Some(reg) = reg_write(item.op) {
                    *counts.entry(reg).or_default() += 1;
                }
            }
            Node::Loop { body, .. } | Node::If { body, .. } | Node::Repeat { body, .. } => count_reg_writes(body, counts),
        }
    }
}

/// The scalar hoist candidate at `op`, as `(destination, source registers)`,
/// or `None` when the op is not a pure invariant computation. `Lw` qualifies
/// only from the argument block (`A0` base, `../riscv.rs`): the host writes
/// it, the program's stores name the NIU window, CB pointers and computed
/// destinations -- never the argument head -- so an argument word read in a
/// loop is the same word before it. `LoadArg` is that same read spelled
/// directly. `LoadCoord`'s value is the tile's own coordinate, constant for
/// the whole launch.
fn scalar_candidate(op: &Op) -> Option<(u8, [u8; 3], usize)> {
    match op {
        Op::Li { reg, .. } | Op::LoadCoord { reg, .. } => Some((*reg, [0, 0, 0], 0)),
        Op::LoadArg { reg, .. } => Some((*reg, [0, 0, 0], 0)),
        Op::Lw { reg, base, .. } if *base == crate::riscv::reg::A0 => Some((*reg, [*base, 0, 0], 1)),
        Op::Addi { d, s, .. } => Some((*d, [*s, 0, 0], 1)),
        Op::IArith { d, a, b, .. } => Some((*d, [*a, *b, 0], 2)),
        Op::Cmov { d, cond, a, b, .. } => Some((*d, [*cond, *a, *b], 3)),
        _ => None,
    }
}

fn take_prefix<'a>(body: &mut Vec<Node<'a>>) -> Vec<Item<'a>> {
    let mut counts = HashMap::new();
    count_writes(body, &mut counts);
    let mut reg_counts = HashMap::new();
    count_reg_writes(body, &mut reg_counts);
    let mut hoist: Vec<usize> = Vec::new();
    // Registers whose single body-write has been hoisted: a later candidate
    // may read them and stay invariant. Seeded per scan below.
    let mut scalar_hoisted: HashSet<u8> = HashSet::new();
    // The states a read before the current position consumes. A write may pass
    // only ops that do not read the state it writes. A `ThreadCfg` entry has no
    // dedicated reader modelled here, so it is conservative: any preceding
    // Tensix op that is not itself a configuration write may read it.
    let mut read_before: HashSet<State> = HashSet::new();
    let mut tt_before = 0usize;
    for (at, node) in body.iter().enumerate() {
        if let Node::Op(item) = node {
            if let Some(state) = write_state(item.op) {
                let passable = !matches!(state, State::ThreadCfg(_)) || tt_before == 0;
                if counts.get(&state).copied().unwrap_or(0) == 1 && !read_before.contains(&state) && passable {
                    hoist.push(at);
                }
            }
            // Scalar hoist: a pure computation (`scalar_candidate`) whose
            // destination the body writes exactly once -- this op -- and
            // whose sources the body does not write at all, or writes only
            // through an op already hoisted by this scan. Moving it above
            // the loop then changes no value any iteration reads: the
            // destination's only write precedes every body read of it from
            // above the loop, and each source still holds its pre-loop (or
            // hoisted) value at every read. `x0` is never a destination.
            if let Some((dst, srcs, nsrc)) = scalar_candidate(item.op) {
                let single = dst != 0 && reg_counts.get(&dst).copied().unwrap_or(0) == 1;
                let sources_free = srcs[..nsrc].iter().all(|s| *s == 0 || reg_counts.get(s).copied().unwrap_or(0) == 0 || scalar_hoisted.contains(s));
                if single && sources_free {
                    hoist.push(at);
                    scalar_hoisted.insert(dst);
                }
            }
        }
        scan_reads(node, &mut read_before, &mut tt_before);
    }
    hoist.sort_unstable();
    let mut out = Vec::with_capacity(hoist.len());
    for at in hoist.into_iter().rev() {
        if let Node::Op(item) = body.remove(at) {
            out.push(item);
        }
    }
    out.reverse();
    out
}

/// Collect every configuration state a node (and its nested blocks) may read,
/// and count the Tensix ops that are neither configuration writes nor
/// transparent to configuration.
fn scan_reads(node: &Node<'_>, states: &mut HashSet<State>, tt: &mut usize) {
    match node {
        Node::Op(item) => {
            if write_state(item.op).is_none() && !transparent(item.op) {
                *tt += 1;
            }
            for state in [
                State::Adczw,
                State::UnpackDst,
                State::PackCfg,
                State::PackOffset,
                State::AluAccCtrl,
                State::SrcAFormat,
            ] {
                if reads_state(item.op, state) {
                    states.insert(state);
                }
            }
            for unit in 0..2u8 {
                for state in [State::Adcx(unit), State::UnpackCfg(unit)] {
                    if reads_state(item.op, state) {
                        states.insert(state);
                    }
                }
            }
        }
        Node::Loop { body, .. } | Node::If { body, .. } | Node::Repeat { body, .. } => {
            for node in body {
                scan_reads(node, states, tt);
            }
        }
    }
}

/// Does this op read the configuration state? A write replaces the state and
/// reads nothing; a Tensix op that is not one of the known readers is assumed
/// to read everything, so it stops a hoist.
fn reads_state(op: &Op, state: State) -> bool {
    match op {
        // `_llk_unpack_configure_addresses_`/`UNPACR`: the walker's offsets,
        // the unit's format and this unit's destination select.
        Op::Unpacr { unit, .. } => matches!(state, State::Adczw | State::UnpackDst) || state == State::Adcx(*unit) || state == State::UnpackCfg(*unit),
        // `UNPACR_FACE`: the same unpack walk. The faces ride in the op's own
        // operands, but the unit's format bank is still the config the unpack
        // reads, and the conservative reading stops a hoist that could reorder
        // one across it.
        Op::UnpacrFace { unit, .. } => matches!(state, State::Adczw | State::UnpackDst) || state == State::Adcx(*unit) || state == State::UnpackCfg(*unit),
        // The packer reads its own format, its tile select and the address
        // modifiers.
        Op::PackRows { .. } => {
            matches!(state, State::Adczw | State::PackCfg | State::PackOffset)
        }
        // An FPU product walks the `DstId` with the address modifier.
        Op::Mvmul { .. } | Op::Mop { .. } => state == State::Adczw,
        op if write_state(op).is_some() => false,
        op if transparent(op) => false,
        _ => true,
    }
}

/// Does this op touch only RISC-V state -- integer/decimal arithmetic, memory,
/// the counter, a wait or a poll -- so that a configuration write may move
/// above it?
///
/// The list is deliberately narrow: every Tensix op that could read a
/// configuration bank is absent, as is every staging write to the
/// configuration bus (`Rdcfg`, `Wrcfg`, `Setdmareg`), and every branch or
/// nested block (`take_prefix` stops at those by construction).
fn transparent(op: &Op) -> bool {
    matches!(
        op,
        Op::Li { .. }
            | Op::LoadArg { .. }
            | Op::LoadCoord { .. }
            | Op::Lw { .. }
            | Op::Sw { .. }
            | Op::IArith { .. }
            | Op::Bne { .. }
            | Op::Increment { .. }
            | Op::Semset { .. }
            | Op::SemPost { .. }
            | Op::SemPostBare { .. }
            | Op::SemPollBelow { .. }
            | Op::SemWait { .. }
            | Op::SemWaitNoGet { .. }
            | Op::SemWaitFree { .. }
            | Op::SemGet { .. }
            | Op::CbWait { .. }
            | Op::CbPop { .. }
            | Op::CbReserve { .. }
            | Op::CbPush { .. }
            | Op::L1PollNonZero { .. }
            | Op::L1PollBelow { .. }
    )
}

/// One affine decomposition of a register's value in a loop body: its
/// coefficient on the loop counter, the single `Mul`/`Sll` op that first
/// scales the bare counter (the op the induction replaces), whether the
/// counter reaches the value unscaled (`direct`: only a bare counter read,
/// possibly through adds), and every top-level body op the decomposition
/// stands on, in body order when sorted.
struct Affine {
    coeff: i64,
    c_op: Option<usize>,
    direct: bool,
    chain: Vec<usize>,
}

impl Affine {
    fn invariant(chain: Vec<usize>) -> Affine {
        Affine { coeff: 0, c_op: None, direct: false, chain }
    }
}

// Where a register's current definition lives while scanning a body: the
// body position of its last top-level defining op. A register a nested
// block writes keeps its stale top-level entry here, which is sound to
// walk only because the candidate check refuses any chain standing on a
// register a nested block touches (`nested_regs` in `ivsr_loop`).

/// Depth bound for the affine walk: chains in mover addressing are tens of
/// ops; anything deeper is not the pattern and the walk gives up.
const IVSR_DEPTH: usize = 24;

/// `value`'s affine form on `counter` under `defs`. `defs` is the scan state
/// at the defining op being decomposed, so redefinitions earlier in the body
/// shadow later ones exactly as the program runs.
fn affine_reg(value: u8, upto: usize, counter: u8, defs: &HashMap<u8, Vec<usize>>, ops: &HashMap<usize, &Op>, depth: usize) -> Option<Affine> {
    if value == 0 {
        return Some(Affine::invariant(Vec::new()));
    }
    if value == counter {
        return Some(Affine { coeff: 1, c_op: None, direct: true, chain: Vec::new() });
    }
    if depth == 0 {
        return None;
    }
    // The definition live at `upto`: the last top-level write to `value`
    // strictly before it. (A scan-latest map would resolve an op's own
    // operand to itself -- `x20 = x20 x 32` -- and recurse to the depth
    // bound.)
    let idx = match defs.get(&value).and_then(|list| list.iter().rev().find(|pos| **pos < upto)) {
        Some(idx) => *idx,
        None => return Some(Affine::invariant(Vec::new())),
    };
    affine_op(idx, counter, defs, ops, depth - 1)
}

/// The constant a register holds by a `Li` definition under `defs`.
fn const_of(value: u8, upto: usize, defs: &HashMap<u8, Vec<usize>>, ops: &HashMap<usize, &Op>) -> Option<i64> {
    let idx = *defs.get(&value)?.iter().rev().find(|pos| **pos < upto)?;
    match ops.get(&idx) {
        Some(Op::Li { value, .. }) => Some(i64::from(*value)),
        _ => None,
    }
}

fn merge_c_op(a: &Affine, b: &Affine) -> Option<Option<usize>> {
    match (a.c_op, b.c_op) {
        (Some(x), Some(y)) if x != y => None,
        _ => Some(a.c_op.or(b.c_op)),
    }
}

fn affine_op(idx: usize, counter: u8, defs: &HashMap<u8, Vec<usize>>, ops: &HashMap<usize, &Op>, depth: usize) -> Option<Affine> {
    let op = ops.get(&idx)?;
    let mut chain = vec![idx];
    let add = |a: &Affine, b: &Affine, sign: i64| -> Option<Affine> {
        let c_op = merge_c_op(a, b)?;
        let mut chain = a.chain.clone();
        chain.extend(b.chain.iter().copied());
        Some(Affine { coeff: a.coeff + sign * b.coeff, c_op, direct: a.direct || b.direct, chain })
    };
    match op {
        Op::Li { .. } | Op::LoadArg { .. } | Op::LoadCoord { .. } => Some(Affine::invariant(chain)),
        Op::Lw { base, .. } => {
            // Only the host-written launch head (`a0`) and CB interface table
            // (`a6`) are loop-invariant memory: the program never stores to
            // them, while any other L1 load may be rewritten in the body.
            if *base != crate::riscv::reg::A0 && *base != crate::riscv::reg::A6 {
                return None;
            }
            let b = affine_reg(*base, idx, counter, defs, ops, depth)?;
            if b.coeff != 0 || b.direct {
                return None;
            }
            chain.extend(b.chain);
            Some(Affine::invariant(chain))
        }
        Op::Addi { s, .. } => {
            let a = affine_reg(*s, idx, counter, defs, ops, depth)?;
            let mut r = add(&a, &Affine::invariant(Vec::new()), 1)?;
            r.chain.extend(chain);
            Some(r)
        }
        Op::IArith { op: iop, a, b, .. } => {
            let x = affine_reg(*a, idx, counter, defs, ops, depth)?;
            let y = affine_reg(*b, idx, counter, defs, ops, depth)?;
            match iop {
                crate::kernel::IOp::Add => {
                    let mut r = add(&x, &y, 1)?;
                    r.chain.extend(chain);
                    Some(r)
                }
                crate::kernel::IOp::Sub => {
                    let mut r = add(&x, &y, -1)?;
                    r.chain.extend(chain);
                    Some(r)
                }
                crate::kernel::IOp::Mul => {
                    // The bare counter (or an already-scaled term) times a
                    // `Li` constant: the one op that first scales the counter
                    // becomes the induction's zeroed init op. A bare counter
                    // scaled here must arrive with an empty chain, or the
                    // init value is not zero.
                    for (scaled, other, other_aff) in [(&x, *b, &y), (&y, *a, &x)] {
                        if other_aff.coeff != 0 || other_aff.c_op.is_some() || other_aff.direct {
                            continue;
                        }
                        let Some(k) = const_of(other, idx, defs, ops) else {
                            continue;
                        };
                        if scaled.direct {
                            // The scaled subexpression's own ops belong to
                            // the chain too: the init copies them with the
                            // counter read zeroed, so dropping them would
                            // leave the init reading its scratch register.
                            let mut chain = scaled.chain.clone();
                            chain.extend(other_aff.chain.iter().copied());
                            chain.push(idx);
                            return Some(Affine { coeff: k, c_op: Some(idx), direct: false, chain });
                        }
                        if scaled.c_op.is_some() && !scaled.direct {
                            let mut chain = scaled.chain.clone();
                            chain.extend(other_aff.chain.iter().copied());
                            chain.push(idx);
                            return Some(Affine { coeff: scaled.coeff * k, c_op: scaled.c_op, direct: false, chain });
                        }
                    }
                    if x.coeff == 0 && y.coeff == 0 && !x.direct && !y.direct {
                        chain.extend(x.chain);
                        chain.extend(y.chain);
                        return Some(Affine::invariant(chain));
                    }
                    None
                }
                crate::kernel::IOp::Sll => {
                    if let Some(s) = const_of(*b, idx, defs, ops) {
                        if x.direct {
                            chain.extend(x.chain);
                            chain.extend(y.chain);
                            return Some(Affine { coeff: 1 << s, c_op: Some(idx), direct: false, chain });
                        }
                        if x.c_op.is_some() && !x.direct {
                            chain.extend(x.chain);
                            chain.extend(y.chain);
                            return Some(Affine { coeff: x.coeff << s, c_op: x.c_op, direct: false, chain });
                        }
                    }
                    if x.coeff == 0 && y.coeff == 0 && !x.direct && !y.direct {
                        chain.extend(x.chain);
                        chain.extend(y.chain);
                        return Some(Affine::invariant(chain));
                    }
                    None
                }
                _ => {
                    if x.coeff == 0 && y.coeff == 0 && !x.direct && !y.direct && x.c_op.is_none() && y.c_op.is_none() {
                        chain.extend(x.chain);
                        chain.extend(y.chain);
                        Some(Affine::invariant(chain))
                    } else {
                        None
                    }
                }
            }
        }
        _ => None,
    }
}

/// One entry of a loop body flattened through its `If` blocks: an op, an
/// `If` boundary with the register its condition reads, or a barrier (a
/// nested loop or repeat, whose interior the walk treats as opaque).
#[derive(Clone, Copy)]
enum Flat<'a> {
    Op(Item<'a>),
    IfStart { cond: u8 },
    IfEnd,
    Barrier,
}

fn flatten<'a>(nodes: &[Node<'a>], out: &mut Vec<Flat<'a>>) {
    for node in nodes {
        match node {
            Node::Op(item) => out.push(Flat::Op(*item)),
            Node::If { marker, body } => {
                let cond = match marker.op {
                    Op::IfNonZero { cond } => *cond,
                    _ => 0,
                };
                out.push(Flat::IfStart { cond });
                flatten(body, out);
                out.push(Flat::IfEnd);
            }
            Node::Loop { .. } | Node::Repeat { .. } => out.push(Flat::Barrier),
        }
    }
}

/// A scalar computation that has no side effect and reads only registers:
/// every value the scalar hoist may move out of a loop.
fn pure_scalar(op: &Op) -> bool {
    match op {
        Op::Li { .. } | Op::LoadArg { .. } | Op::LoadCoord { .. } | Op::Addi { .. } | Op::IArith { .. } | Op::Cmov { .. } => true,
        Op::Lw { base, .. } => *base == crate::riscv::reg::A0 || *base == crate::riscv::reg::A6,
        _ => false,
    }
}

/// The registers a block reads and writes, at every depth.
fn collect_block_regs(nodes: &[Node], reads: &mut HashSet<u8>, writes: &mut HashSet<u8>) {
    for node in nodes {
        match node {
            Node::Op(item) => {
                let mut rs = Vec::new();
                reg_reads(item.op, &mut rs);
                reads.extend(rs);
                if let Some(r) = reg_write(item.op) {
                    writes.insert(r);
                }
            }
            Node::Loop { body, .. } | Node::If { body, .. } | Node::Repeat { body, .. } => collect_block_regs(body, reads, writes),
        }
    }
}

/// Check every read/write of the chain's definitions in a block tree, using
/// `map[reg] = Some(top-level node)` for a top-level definition and `None` for
/// a definition the chain does not own (nested writes are always `None`).
/// Non-root chain results may only be read by chain ops; the root result may be
/// read anywhere, but must not be written by any other op and no read before its
/// definition may see an older value. Nested blocks run with a copy of the map
/// and leave every register they write unknown.
#[allow(clippy::too_many_arguments)]
fn scan_chain_uses(
    nodes: &[Node],
    map: &mut HashMap<u8, Option<usize>>,
    top_level: bool,
    chain_nodes: &HashSet<usize>,
    chain_ats: &HashSet<usize>,
    root_ni: usize,
    root_dst: u8,
    ok: &mut bool,
) {
    let mut top_index = 0usize;
    for node in nodes {
        match node {
            Node::Op(item) => {
                let in_chain = chain_ats.contains(&item.at);
                let ni = if top_level {
                    let n = top_index;
                    top_index += 1;
                    Some(n)
                } else {
                    None
                };
                let mut reads = Vec::new();
                reg_reads(item.op, &mut reads);
                for r in reads {
                    if r == 0 {
                        continue;
                    }
                    if r == root_dst {
                        if in_chain {
                            continue;
                        }
                        if map.get(&r) != Some(&Some(root_ni)) {
                            *ok = false;
                        }
                        continue;
                    }
                    if let Some(Some(d)) = map.get(&r) {
                        if chain_nodes.contains(d) && !in_chain {
                            *ok = false;
                        }
                    }
                }
                if let Some(dst) = reg_write(item.op) {
                    if dst == root_dst && !in_chain {
                        *ok = false;
                    }
                    let def = match ni {
                        Some(n) if chain_nodes.contains(&n) => Some(n),
                        _ => None,
                    };
                    map.insert(dst, def);
                }
            }
            Node::If { body, .. } | Node::Loop { body, .. } | Node::Repeat { body, .. } => {
                let mut inner = map.clone();
                scan_chain_uses(body, &mut inner, false, chain_nodes, chain_ats, root_ni, root_dst, ok);
                let mut reads = HashSet::new();
                let mut writes = HashSet::new();
                collect_block_regs(body, &mut reads, &mut writes);
                for r in writes {
                    map.insert(r, None);
                }
                if top_level {
                    // A nested block is one node in the top-level sequence.
                    top_index += 1;
                }
            }
        }
    }
}

/// Hoist one loop-invariant scalar chain out of a loop body. The chain's root
/// result must be a top-level pure scalar computation whose destination no
/// other body op writes, and every op feeding it must itself be a pure scalar
/// top-level definition, or a register the body never writes (save the current
/// loop's own counter, which changes each trip). Intermediate registers may be
/// pool temporaries reused later in the body: they are safe because every use
/// of their chain definition is inside the chain, and the chain executes once
/// before the loop. Returns the chain's items in body order; the caller records
/// them moved to the loop marker and splices them before the loop so an outer
/// loop can hoist the invariant prefix again.
fn hoist_scalar_chains<'a>(body: &mut Vec<Node<'a>>, counter: Option<u8>, extra_writes: &HashSet<u8>) -> Vec<Item<'a>> {
    let mut ops: HashMap<usize, &'a Op> = HashMap::new();
    let mut defs_at: Vec<HashMap<u8, Option<usize>>> = Vec::with_capacity(body.len());
    let mut map: HashMap<u8, Option<usize>> = HashMap::new();
    for (ni, node) in body.iter().enumerate() {
        defs_at.push(map.clone());
        match node {
            Node::Op(item) => {
                ops.insert(ni, item.op);
                if let Some(d) = reg_write(item.op) {
                    map.insert(d, Some(ni));
                }
            }
            Node::If { body, .. } | Node::Loop { body, .. } | Node::Repeat { body, .. } => {
                let mut reads = HashSet::new();
                let mut writes = HashSet::new();
                collect_block_regs(body, &mut reads, &mut writes);
                for r in writes {
                    map.insert(r, None);
                }
            }
        }
    }
    let mut writes_anywhere: HashMap<u8, usize> = HashMap::new();
    count_reg_writes(body, &mut writes_anywhere);

    let build = |root_ni: usize, ops: &HashMap<usize, &'a Op>, defs_at: &[HashMap<u8, Option<usize>>]| -> Option<Vec<usize>> {
        if !pure_scalar(ops.get(&root_ni)?) {
            return None;
        }
        let root_dst = reg_write(ops[&root_ni])?;
        if root_dst == 0 || Some(root_dst) == counter {
            return None;
        }
        let mut chain: Vec<usize> = Vec::new();
        let mut stack: Vec<usize> = vec![root_ni];
        while let Some(ni) = stack.pop() {
            if chain.contains(&ni) {
                continue;
            }
            let op = *ops.get(&ni)?;
            if !pure_scalar(op) {
                return None;
            }
            chain.push(ni);
            let mut reads = Vec::new();
            reg_reads(op, &mut reads);
            for reg in reads {
                if reg == 0 {
                    continue;
                }
                if Some(reg) == counter {
                    return None;
                }
                match defs_at[ni].get(&reg).copied().flatten() {
                    Some(d) => {
                        if d >= ni || !ops.contains_key(&d) {
                            return None;
                        }
                        stack.push(d);
                    }
                    None => {
                        if writes_anywhere.get(&reg).copied().unwrap_or(0) != 0 {
                            return None;
                        }
                    }
                }
            }
        }
        Some(chain)
    };

    for root_ni in (0..body.len()).rev() {
        let Some(root_op) = ops.get(&root_ni).copied() else { continue };
        if !pure_scalar(root_op) {
            continue;
        }
        let Some(chain) = build(root_ni, &ops, &defs_at) else { continue };
        let chain_set: HashSet<usize> = chain.iter().copied().collect();
        let chain_nodes: HashSet<usize> = chain.iter().copied().collect();
        let root_dst = match reg_write(root_op) {
            Some(r) => r,
            None => continue,
        };
        // Hoisted ops are inserted after the loop's own IVSR init at the same
        // marker; its scratch and the chain's result/external sources must not
        // overlap (the chain's own temporaries are recomputed by the chain).
        if extra_writes.contains(&root_dst) {
            continue;
        }
        let chain_writes: HashSet<u8> = chain.iter().filter_map(|ni| reg_write(ops[ni])).collect();
        let mut chain_sources = HashSet::new();
        for ni in &chain {
            let mut rs = Vec::new();
            reg_reads(ops[ni], &mut rs);
            for r in rs {
                if r != 0 && !chain_writes.contains(&r) {
                    chain_sources.insert(r);
                }
            }
            if reg_write(ops[ni]) == Some(root_dst) {
                // earlier chain writes to root are internal
            }
        }
        if chain_sources.iter().any(|r| extra_writes.contains(r)) {
            continue;
        }
        // Every non-root chain result is consumed only by chain ops, and no
        // op outside the chain writes the root result (otherwise the hoisted
        // value would not survive the loop).
        let chain_ats: HashSet<usize> = chain
            .iter()
            .map(|ni| match &body[*ni] {
                Node::Op(item) => item.at,
                _ => unreachable!("chain node is a top-level op"),
            })
            .collect();
        let mut map: HashMap<u8, Option<usize>> = HashMap::new();
        let mut ok = true;
        scan_chain_uses(body, &mut map, true, &chain_nodes, &chain_ats, root_ni, root_dst, &mut ok);
        if !ok {
            continue;
        }
        let mut sorted: Vec<usize> = chain_set.into_iter().collect();
        sorted.sort_unstable();
        let items: Vec<Item<'a>> = sorted
            .iter()
            .map(|ni| match &body[*ni] {
                Node::Op(item) => *item,
                _ => unreachable!("chain node is a top-level op"),
            })
            .collect();
        let ats: HashSet<usize> = items.iter().map(|i| i.at).collect();
        prune(body, &ats);
        return items;
    }
    Vec::new()
}

/// Remove the items named by `ats` from a block tree (IVSR chain ops the
/// rebuild stream will also skip; pruning keeps later passes in this same
/// rewrite from hoisting a dead chain op over the induction init).
fn prune(nodes: &mut Vec<Node>, ats: &HashSet<usize>) {
    let mut at = 0;
    while at < nodes.len() {
        match &mut nodes[at] {
            Node::Op(item) => {
                if ats.contains(&item.at) {
                    nodes.remove(at);
                    continue;
                }
            }
            Node::Loop { body, .. } | Node::If { body, .. } | Node::Repeat { body, .. } => prune(body, ats),
        }
        at += 1;
    }
}

/// Does any read in this block tree read one of `pending` registers before a
/// write in the same straight-line path? A branch is checked as its own path;
/// after an `If` or loop the pre-branch pending set is kept, because the block
/// may not run, so a later read must still rewrite the register first.
fn pending_read(nodes: &[Node], pending: &HashSet<u8>) -> bool {
    let mut p = pending.clone();
    for node in nodes {
        match node {
            Node::Op(item) => {
                let mut reads = Vec::new();
                reg_reads(item.op, &mut reads);
                if reads.iter().any(|r| p.contains(r)) {
                    return true;
                }
                if let Some(w) = reg_write(item.op) {
                    p.remove(&w);
                }
            }
            Node::If { marker, body } | Node::Loop { marker, body } | Node::Repeat { marker, body } => {
                let mut reads = Vec::new();
                reg_reads(marker.op, &mut reads);
                if reads.iter().any(|r| p.contains(r)) {
                    return true;
                }
                if pending_read(body, &p) {
                    return true;
                }
            }
        }
    }
    false
}

/// Could a store in the loop outside `moved_ats` write one of the site block's
/// `fields`? The site block is addressed by `sb` (or an `addi` of it for a
/// field's address); command-buffer stores through t5 and argument stores
/// through a0/a6 are disjoint. A store whose base cannot be resolved is
/// assumed to alias and refuses the hoist.
fn site_fields_clobbered(
    body: &[Node],
    moved_ats: &HashSet<usize>,
    sb: u8,
    fields: &HashSet<u32>,
    setup_offsets: &HashMap<usize, i32>,
    moved_offset: i32,
) -> bool {
    use crate::riscv::reg;
    let mut items = Vec::new();
    collect_items(body, &mut items);
    for (idx, item) in items.iter().enumerate() {
        if moved_ats.contains(&item.at) {
            continue;
        }
        if setup_offsets.get(&item.at).is_some_and(|off| *off != moved_offset) {
            continue;
        }
        let Op::Sw { base, at, .. } = *item.op else {
            continue;
        };
        if base == reg::T5 || base == reg::A0 || base == reg::A6 || base == reg::ZERO {
            continue;
        }
        let off = if base == sb {
            Some(at)
        } else {
            let mut found = None;
            for prev in items[..idx].iter().rev() {
                if reg_write(prev.op) == Some(base) {
                    if let Op::Addi { s, imm, .. } = *prev.op
                        && s == sb
                    {
                        found = Some(imm);
                    }
                    break;
                }
            }
            found
        };
        match off {
            Some(at) if at >= 0 && fields.contains(&(at as u32)) => return true,
            Some(_) => {}
            None => return true,
        }
    }
    false
}

/// Hoist a loop's expand geometry setup out of the body. A top-level run that
/// starts by loading the `MCAST_SITES` base (`sb`) and computes only pure
/// scalar values and stores/loads of the site's geometry words is moved to the
/// loop preheader with a copy of the base definition; the base definition
/// stays in the body because later code addresses the site through it. Every
/// geometry store in the moved prefix must be invariant (no register it reads
/// is written in the loop except through the moved chain, no other store in
/// the loop can alias its field) and no moved register may be live past the
/// prefix. Returns true when it moved anything.
fn hoist_site_setup(body: &mut Vec<Node>, marker_at: usize, counter: Option<u8>, extra: &mut HashMap<usize, Vec<Op>>, removed: &mut HashSet<usize>) -> bool {
    use crate::passes::mover::ARG_MCAST_SITES;
    use crate::riscv::reg;
    let mut writes: HashMap<u8, usize> = HashMap::new();
    count_reg_writes(body, &mut writes);
    let mut invariant: HashSet<u8> = HashSet::new();
    let mut pair_regs: HashSet<u8> = HashSet::new();
    for &(a, b) in crate::passes::lower::MOVER_PAIRS.iter().chain(crate::passes::lower::COMPUTE_PAIRS.iter()) {
        pair_regs.insert(a);
        pair_regs.insert(b);
    }
    for r in 0..32u8 {
        if r == 0 || r == reg::A0 || r == reg::A6 || (!writes.contains_key(&r) && !pair_regs.contains(&r) && Some(r) != counter) {
            invariant.insert(r);
        }
    }
    // The site block base of every top-level setup run, by op position: two
    // expands of the same loop use different site blocks, so a store through
    // one site's base register does not alias the other site's field.
    let mut setup_offsets: HashMap<usize, i32> = HashMap::new();
    {
        let mut i = 0usize;
        while i < body.len() {
            let (sb, mut off, mut consts) = match &body[i] {
                Node::Op(item) => match *item.op {
                    Op::LoadArg { reg, arg } if arg == ARG_MCAST_SITES => (reg, 0i64, HashMap::<u8, i64>::new()),
                    Op::Lw { reg, base, at } if base == reg::A0 && at == ARG_MCAST_SITES => (reg, 0i64, HashMap::<u8, i64>::new()),
                    _ => {
                        i += 1;
                        continue;
                    }
                },
                _ => {
                    i += 1;
                    continue;
                }
            };
            let start = i;
            let mut run_end = i;
            while run_end < body.len() && matches!(body[run_end], Node::Op(_)) {
                run_end += 1;
            }
            let mut j = i + 1;
            while j < run_end {
                let Node::Op(item) = &body[j] else { unreachable!("run is all Node::Op") };
                let op = item.op;
                let mut reads = Vec::new();
                reg_reads(op, &mut reads);
                let writes_sb = reg_write(op) == Some(sb);
                if reads.contains(&sb) && !writes_sb {
                    break;
                }
                match *op {
                    Op::Li { reg, value } => {
                        consts.insert(reg, i64::from(value));
                    }
                    Op::Addi { s, imm, .. } if s == sb => off += i64::from(imm),
                    Op::IArith { op: crate::kernel::IOp::Add, a, b, .. } => {
                        if a == sb && consts.contains_key(&b) {
                            off += consts[&b];
                        } else if b == sb && consts.contains_key(&a) {
                            off += consts[&a];
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            if let Ok(off) = i32::try_from(off) {
                for node in &body[start..run_end] {
                    if let Node::Op(item) = node {
                        setup_offsets.insert(item.at, off);
                    }
                }
            }
            i = run_end.max(start + 1);
        }
    }
    let mut changed = false;
    let mut at = 0usize;
    while at < body.len() {
        let is_start = match &body[at] {
            Node::Op(item) => match *item.op {
                Op::LoadArg { arg, .. } => arg == ARG_MCAST_SITES,
                Op::Lw { base, at: off, .. } => base == reg::A0 && off == ARG_MCAST_SITES,
                _ => false,
            },
            _ => false,
        };
        if !is_start {
            at += 1;
            continue;
        }
        let run_start = at;
        let mut run_end = at;
        while run_end < body.len() && matches!(body[run_end], Node::Op(_)) {
            run_end += 1;
        }
        let run: Vec<Item> = (run_start..run_end)
            .map(|ni| match &body[ni] {
                Node::Op(item) => *item,
                _ => unreachable!("run is all Node::Op"),
            })
            .collect();
        let sb = match *run[0].op {
            Op::LoadArg { reg, .. } | Op::Lw { reg, .. } => reg,
            _ => unreachable!("checked above"),
        };
        // The base definition: from the load through its final write of sb,
        // plus any non-sb pure ops before the first op that reads sb without
        // writing it.
        let mut prefix_end = 1usize;
        while prefix_end < run.len() {
            let op = run[prefix_end].op;
            let mut reads = Vec::new();
            reg_reads(op, &mut reads);
            let writes_sb = reg_write(op) == Some(sb);
            if reads.contains(&sb) && !writes_sb {
                break;
            }
            prefix_end += 1;
        }
        let prefix = &run[..prefix_end];
        let moved_offset = {
            let mut consts: HashMap<u8, i64> = HashMap::new();
            let mut off = 0i64;
            for item in &prefix[1..] {
                match *item.op {
                    Op::Li { reg, value } => {
                        consts.insert(reg, i64::from(value));
                    }
                    Op::Addi { s, imm, .. } if s == sb => off += i64::from(imm),
                    Op::IArith { op: crate::kernel::IOp::Add, a, b, .. } => {
                        if a == sb && consts.contains_key(&b) {
                            off += consts[&b];
                        } else if b == sb && consts.contains_key(&a) {
                            off += consts[&a];
                        }
                    }
                    _ => {}
                }
            }
            i32::try_from(off).unwrap_or(0)
        };
        let mut moved = false;
        for cut in (1..=run.len() - prefix_end).rev() {
            let rest = &run[prefix_end..prefix_end + cut];
            let mut fields: HashSet<u32> = HashSet::new();
            let mut defined: HashSet<u8> = HashSet::new();
            let mut arg_ptr: HashSet<u8> = HashSet::new();
            let mut site_ptr: HashSet<u8> = HashSet::new();
            site_ptr.insert(sb);
            for item in prefix {
                if let Some(w) = reg_write(item.op) {
                    defined.insert(w);
                }
            }
            let mut eligible = true;
            for item in rest {
                let op = item.op;
                let mut reads = Vec::new();
                reg_reads(op, &mut reads);
                for &r in &reads {
                    if r != 0 && !defined.contains(&r) && !invariant.contains(&r) {
                        eligible = false;
                        break;
                    }
                }
                if !eligible {
                    break;
                }
                match op {
                    Op::Sw { base, at, .. } if *base == sb && *at >= 0 => {
                        fields.insert(*at as u32);
                    }
                    Op::Lw { reg, base, at } if *base == sb => {
                        if *at < 0 {
                            eligible = false;
                            break;
                        }
                        fields.insert(*at as u32);
                        defined.insert(*reg);
                        arg_ptr.remove(reg);
                        site_ptr.remove(reg);
                    }
                    Op::Lw { reg, base, .. } => {
                        let arg_load = pure_scalar(op) && (*base == reg::A0 || *base == reg::A6);
                        let coord_load = arg_ptr.contains(base) && !site_ptr.contains(base);
                        if !arg_load && !coord_load {
                            eligible = false;
                            break;
                        }
                        if matches!(op, Op::Lw { base, at, .. } if *base == reg::A0 && *at == crate::passes::mover::ARG_COORDS) {
                            arg_ptr.insert(*reg);
                        } else {
                            arg_ptr.remove(reg);
                        }
                        site_ptr.remove(reg);
                        defined.insert(*reg);
                    }
                    _ if pure_scalar(op) => {
                        if let Some(w) = reg_write(op) {
                            let from_arg =
                                matches!(op, Op::LoadArg { arg, .. } if *arg == crate::passes::mover::ARG_COORDS) || reads.iter().any(|r| arg_ptr.contains(r));
                            let from_site = reads.iter().any(|r| site_ptr.contains(r));
                            if from_arg {
                                arg_ptr.insert(w);
                            } else {
                                arg_ptr.remove(&w);
                            }
                            if from_site {
                                site_ptr.insert(w);
                            }
                            defined.insert(w);
                        }
                    }
                    _ => {
                        eligible = false;
                        break;
                    }
                }
            }
            if !eligible {
                continue;
            }
            let moved_ats: HashSet<usize> = rest.iter().map(|i| i.at).collect();
            if site_fields_clobbered(body, &moved_ats, sb, &fields, &setup_offsets, moved_offset) {
                continue;
            }
            let moved_writes: HashSet<u8> = rest.iter().filter_map(|i| reg_write(i.op)).collect();
            // Build the body with this prefix removed to check live-out from
            // the point after the kept base definition.
            let mut trial = body.clone();
            trial.drain(run_start + prefix_end..run_start + prefix_end + cut);
            if pending_read(&trial[run_start + prefix_end..], &moved_writes) {
                continue;
            }
            let mut hoisted: Vec<Op> = prefix.iter().map(|i| i.op.clone()).collect();
            hoisted.extend(rest.iter().map(|i| i.op.clone()));
            extra.entry(marker_at).or_default().extend(hoisted);
            for item in rest {
                removed.insert(item.at);
            }
            body.drain(run_start + prefix_end..run_start + prefix_end + cut);
            changed = true;
            moved = true;
            break;
        }
        if moved {
            at = run_start;
        } else {
            at = run_end;
        }
    }
    changed
}

/// Induction-variable strength reduction over one loop body: an affine index
/// chain `D = base + counter * step` recomputed per iteration (the mover
/// index expressions `scalar_with` emits -- tt-metal's C compiler turns the
/// same source into `tile_id += stride`, one add) becomes a register
/// induction: the chain's invariant prefix and its zeroed first step are
/// computed once before the loop, the chain leaves the body, and one
/// `D += step` closes the body. The walk flattens `If` blocks (a mover
/// copy's span test wraps its index chain) but only when every enclosing
/// condition is value-invariant in the body -- a span test on the tile's own
/// coordinate -- so the condition has the same truth on every iteration and
/// the induction, stepped unconditionally at the body's close, either tracks
/// the chain exactly (condition true) or updates a register nothing reads
/// (condition false). One candidate per scan, rescanned after each.
fn hidden_clobbers(body: &[Node], core: Core) -> HashSet<u8> {
    let mut out = HashSet::new();
    fn walk(nodes: &[Node], out: &mut HashSet<u8>) {
        for node in nodes {
            match node {
                Node::Op(item) => match item.op {
                    Op::CbWait { .. }
                    | Op::CbPop { .. }
                    | Op::CbReserve { .. }
                    | Op::CbPush { .. }
                    | Op::L1Post { .. }
                    | Op::L1Wait { .. }
                    | Op::L1WaitFree { .. } => {
                        out.extend([crate::riscv::reg::T0, crate::riscv::reg::T1, crate::riscv::reg::T2, crate::riscv::reg::T6]);
                    }
                    Op::NiuReadsFlushed { .. } | Op::NiuWritesFlushed { .. } => {
                        out.insert(crate::riscv::reg::T4);
                    }
                    _ => {}
                },
                Node::Loop { body, .. } | Node::If { body, .. } | Node::Repeat { body, .. } => walk(body, out),
            }
        }
    }
    walk(body, &mut out);
    let _ = core;
    out
}

/// Safe fresh registers for one induction: registers the body does not name,
/// are not the encoder's hidden scratch for an op in the body, and are not a
/// role's reserved / saved / loop-counter state.
fn fresh_register(core: Core, body_regs: &HashSet<u8>, nested_regs: &HashSet<u8>, hidden: &HashSet<u8>, chain_regs: &HashSet<u8>, counter: u8) -> Option<u8> {
    use crate::riscv::reg;
    let candidates: &[u8] = match core {
        Core::Reader | Core::Writer => &[reg::T0, reg::T1, reg::T2, reg::T4, reg::T6, reg::A5, reg::A7, reg::S2, reg::S3, reg::S4],
        Core::Unpack | Core::Math | Core::Pack => &[reg::A2, reg::A3, reg::A4, reg::A5],
    };
    let mut reserved: HashSet<u8> = HashSet::new();
    let pairs: &[(u8, u8)] = match core {
        Core::Reader | Core::Writer => &crate::passes::lower::MOVER_PAIRS,
        Core::Unpack | Core::Math | Core::Pack => &crate::passes::lower::COMPUTE_PAIRS,
    };
    for (a, b) in pairs {
        reserved.insert(*a);
        reserved.insert(*b);
    }
    reserved.extend([reg::ZERO, reg::A0, reg::A6, reg::T3, reg::T5, reg::SP, 1, 3, 4]);
    if matches!(core, Core::Reader | Core::Writer) {
        reserved.extend([reg::S5, reg::S10, reg::S11]);
    }
    candidates.iter().copied().find(|r| {
        *r != counter && !reserved.contains(r) && !body_regs.contains(r) && !nested_regs.contains(r) && !hidden.contains(r) && !chain_regs.contains(r)
    })
}

fn ivsr_loop(
    body: &mut Vec<Node>,
    marker_at: usize,
    pairs: &[(u8, u8)],
    depth: usize,
    core: Core,
    removed: &mut HashSet<usize>,
    extra: &mut HashMap<usize, Vec<Op>>,
    replaced: &mut HashMap<usize, Op>,
) {
    let mut flat: Vec<Flat> = Vec::new();
    flatten(body, &mut flat);
    let mut ops: HashMap<usize, &Op> = HashMap::new();
    let mut last_op: Option<usize> = None;
    for (pos, f) in flat.iter().enumerate() {
        if let Flat::Op(item) = f {
            ops.insert(pos, item.op);
            last_op = Some(pos);
        }
    }
    // The counter is the encoder's pair register for this loop's nesting
    // depth (`open_loop_with`): it does not exist as an IR op -- the encoder
    // emits its zero and its increment -- so the body must not write it at
    // all, and the step anchors at the body's last op.
    let Some(counter) = pairs.get(depth).map(|pair| pair.0) else {
        return;
    };
    let Some(incr_pos) = last_op else {
        return;
    };
    let mut reg_counts = HashMap::new();
    count_reg_writes(body, &mut reg_counts);
    if reg_counts.get(&counter).copied().unwrap_or(0) != 0 {
        return;
    }
    // Registers any nested loop/repeat reads or writes: a chain cannot stand
    // on them, and a nested use of the induction register is a use the walk
    // cannot order against the step.
    let mut nested_regs: HashSet<u8> = HashSet::new();
    let mut nested_writes: HashSet<u8> = HashSet::new();
    for node in body.iter() {
        match node {
            Node::Loop { body: b, .. } | Node::Repeat { body: b, .. } => {
                let mut r = HashSet::new();
                let mut w = HashSet::new();
                collect_block_regs(b, &mut r, &mut w);
                nested_regs.extend(r);
                nested_regs.extend(&w);
                nested_writes.extend(w);
            }
            Node::Op(_) | Node::If { .. } => {}
        }
    }
    let hidden = hidden_clobbers(body, core);
    // Every top-level definition site by register, in flat order: the affine
    // walk resolves a read to the last site before it.
    let mut defs: HashMap<u8, Vec<usize>> = HashMap::new();
    for (pos, f) in flat.iter().enumerate() {
        if let Flat::Op(item) = f {
            if let Some(r) = reg_write(item.op) {
                defs.entry(r).or_default().push(pos);
            }
        }
    }
    let reaching = |reg: u8, before: usize| defs.get(&reg).and_then(|list| list.iter().rev().find(|q| **q < before)).copied();
    // Registers the body reads or writes at all: the fresh induction
    // register must be dead everywhere in the body.
    let mut body_regs: HashSet<u8> = HashSet::new();
    for f2 in &flat {
        if let Flat::Op(item2) = f2 {
            let mut reads = Vec::new();
            reg_reads(item2.op, &mut reads);
            body_regs.extend(reads);
            if let Some(r) = reg_write(item2.op) {
                body_regs.insert(r);
            }
        }
    }
    // Scan definition sites, keeping the best candidate (longest chain):
    // exactly one induction is applied per loop, because a second scan
    // would walk chains through the first's pool-register remains and
    // misread them.
    let mut if_stack: Vec<bool> = Vec::new();
    type IvCandidate = (usize, Affine, u8, u8, usize, Vec<(usize, Op)>);
    let mut best: Option<IvCandidate> = None;
    for pos in 0..flat.len() {
        match &flat[pos] {
            Flat::IfStart { cond } => {
                let inv = affine_reg(*cond, pos, counter, &defs, &ops, IVSR_DEPTH).is_some_and(|a| a.coeff == 0 && !a.direct && a.c_op.is_none());
                if_stack.push(inv);
                continue;
            }
            Flat::IfEnd => {
                if_stack.pop();
                continue;
            }
            Flat::Barrier | Flat::Op(_) => {}
        }
        let item = match &flat[pos] {
            Flat::Op(item) => *item,
            _ => continue,
        };
        let Some(dst) = reg_write(item.op) else {
            continue;
        };
        if dst == counter || dst == 0 {
            continue;
        }
        let Some(aff) = affine_op(pos, counter, &defs, &ops, IVSR_DEPTH) else {
            continue;
        };
        let coeff = aff.coeff;
        if coeff == 0 || if_stack.contains(&false) || !(-16384..=16384).contains(&coeff) {
            continue;
        }
        if best.as_ref().is_some_and(|(len, _, _, _, _, _)| aff.chain.len() <= *len) {
            continue;
        }
        let chain_set: HashSet<usize> = aff.chain.iter().copied().collect();
        let chain_regs: HashSet<u8> = aff.chain.iter().filter_map(|i| reg_write(ops[i])).filter(|r| *r != dst).collect();
        // No chain register may be named inside a nested loop: its nested
        // writes would not follow the chain's init/step, and its reads would
        // see the induction out of order.
        if nested_regs.contains(&dst) || chain_regs.iter().any(|r| nested_regs.contains(r)) {
            continue;
        }
        // Reaching-definition use check: pool registers are rewritten as
        // scratch all over the body, so a use counts against the chain only
        // when the definition it actually reads is a chain op (and the use
        // is not itself in the chain). A use of the destination counts for
        // the induction only when it reads this chain's own definition.
        let mut dst_used = false;
        let mut ok = true;
        for (p2, f2) in flat.iter().enumerate() {
            let Flat::Op(item2) = f2 else { continue };
            let mut reads = Vec::new();
            reg_reads(item2.op, &mut reads);
            for r in &reads {
                if chain_regs.contains(r) && !chain_set.contains(&p2) {
                    if let Some(d) = reaching(*r, p2) {
                        if chain_set.contains(&d) {
                            ok = false;
                        }
                    }
                }
                if *r == dst {
                    if p2 > incr_pos {
                        ok = false;
                    } else if reaching(*r, p2) == Some(pos) {
                        dst_used = true;
                    } else if let Some(d) = reaching(*r, p2) {
                        // A read of an intermediate chain definition (the
                        // destination is rewritten along the chain) would
                        // lose its definition when the chain leaves -- unless
                        // the read is itself a chain op, which leaves with it.
                        if chain_set.contains(&d) && !chain_set.contains(&p2) {
                            ok = false;
                        }
                    }
                }
            }
        }
        if !ok || !dst_used {
            continue;
        }
        // The destination can be the induction register itself when the body
        // writes it nowhere else and reads it after the chain (never an
        // earlier loop-carried read). Otherwise pick a dead register that no
        // hidden encoder op in this body clobbers.
        let defs_owned = defs.get(&dst).is_some_and(|list| list.iter().all(|q| chain_set.contains(q)));
        let mut reads_ok = true;
        if defs_owned && !nested_writes.contains(&dst) {
            for (p2, f2) in flat.iter().enumerate() {
                let Flat::Op(item2) = f2 else { continue };
                let mut reads = Vec::new();
                reg_reads(item2.op, &mut reads);
                if reads.contains(&dst) && !chain_set.contains(&p2) && (p2 < pos || reaching(dst, p2) != Some(pos)) {
                    reads_ok = false;
                    break;
                }
            }
        } else {
            reads_ok = false;
        }
        let dst_self = defs_owned && !nested_writes.contains(&dst) && reads_ok;
        let (fresh, renames, last_use) = if dst_self {
            let mut last = 0usize;
            for (p2, f2) in flat.iter().enumerate() {
                let Flat::Op(item2) = f2 else { continue };
                let mut reads = Vec::new();
                reg_reads(item2.op, &mut reads);
                if reads.contains(&dst) && !chain_set.contains(&p2) && reaching(dst, p2) == Some(pos) {
                    last = last.max(p2);
                }
            }
            (dst, Vec::new(), last)
        } else {
            let Some(fresh) = fresh_register(core, &body_regs, &nested_regs, &hidden, &chain_regs, counter) else {
                continue;
            };
            // Rename uses whose reaching definition is this chain; uses reading
            // an earlier scratch definition of the same pool register stay.
            let mut renames: Vec<(usize, Op)> = Vec::new();
            let mut rename_ok = true;
            let mut last = 0usize;
            for (p2, f2) in flat.iter().enumerate() {
                let Flat::Op(item2) = f2 else { continue };
                let mut reads = Vec::new();
                reg_reads(item2.op, &mut reads);
                if !reads.contains(&dst) || reaching(dst, p2) != Some(pos) {
                    continue;
                }
                match subst_reads(item2.op, dst, fresh) {
                    Some(new_op) => {
                        renames.push((item2.at, new_op));
                        last = last.max(p2);
                    }
                    None => {
                        rename_ok = false;
                        break;
                    }
                }
            }
            if !rename_ok || renames.is_empty() {
                continue;
            }
            (fresh, renames, last)
        };
        // The init prefix must resolve: every chain op with counter reads
        // renamed to `x0` and destination reads renamed to the induction
        // register.
        let mut sorted_chain = aff.chain.clone();
        sorted_chain.sort_unstable();
        sorted_chain.dedup();
        let mut init_ok = true;
        for &ci in &sorted_chain {
            let ok = subst_reads(ops[&ci], counter, 0).and_then(|o| {
                if reg_write(&o) == Some(dst) {
                    subst_dst(&o, dst, fresh)
                } else {
                    subst_reads(&o, dst, fresh)
                }
            });
            if ok.is_none() {
                init_ok = false;
                break;
            }
        }
        if !init_ok {
            continue;
        }
        // The step runs after the induction's last use, before the next
        // body op -- never at the body's tail, whose op may itself read the
        // induction register.
        let Some(step_at) = flat[last_use + 1..].iter().find_map(|f| match f {
            Flat::Op(item) => Some(item.at),
            _ => None,
        }) else {
            continue;
        };
        best = Some((aff.chain.len(), aff, fresh, dst, step_at, renames));
    }
    let Some((_, aff, fresh, dst, step_at, renames)) = best else {
        return;
    };
    let mut sorted_chain = aff.chain.clone();
    sorted_chain.sort_unstable();
    sorted_chain.dedup();
    let init: Vec<Op> = sorted_chain
        .iter()
        .map(|&ci| {
            let o = subst_reads(ops[&ci], counter, 0).expect("init resolved during scan");
            if reg_write(&o) == Some(dst) && fresh != dst {
                subst_dst(&o, dst, fresh).expect("init resolved during scan")
            } else {
                subst_reads(&o, dst, fresh).expect("init resolved during scan")
            }
        })
        .collect();
    // The init computes the counter-at-zero value with every counter read
    // replaced by `x0`, so it is self-contained: it runs once, before the
    // loop's `li counter, 0`, not once per iteration inside the body.
    extra.entry(marker_at).or_default().extend(init);
    let mut step_ops = Vec::new();
    let mut rem = aff.coeff;
    while rem != 0 {
        let chunk = if rem > 0 { rem.min(2047) } else { rem.max(-2048) };
        step_ops.push(Op::addi(fresh, fresh, chunk as i32));
        rem -= chunk;
    }
    extra.entry(step_at).or_default().extend(step_ops);
    for (at, new_op) in renames {
        replaced.insert(at, new_op);
    }
    let mut ats: HashSet<usize> = HashSet::new();
    for &ci in &sorted_chain {
        if let Flat::Op(item) = &flat[ci] {
            ats.insert(item.at);
            removed.insert(item.at);
        }
    }
    prune(body, &ats);
}

/// Rewrite every block bottom-up: an inner loop's hoists land at its parent's
/// top level first, so the parent sees them when it takes its own prefix.
fn rewrite(
    nodes: &mut Vec<Node>,
    moves: &mut HashMap<usize, usize>,
    removed: &mut HashSet<usize>,
    extra: &mut HashMap<usize, Vec<Op>>,
    replaced: &mut HashMap<usize, Op>,
    pairs: &[(u8, u8)],
    depth: usize,
    core: Core,
) {
    let mut at = 0;
    while at < nodes.len() {
        let mut hoisted = Vec::new();
        match &mut nodes[at] {
            Node::Loop { marker, body } => {
                rewrite(body, moves, removed, extra, replaced, pairs, depth + 1, core);
                // A zero-trip loop runs no body, and a register count may be
                // zero: hoisting out of either would run the body's writes when
                // the program does not. Only a literal, non-zero count hoists.
                if matches!(*marker.op, Op::Loop { count } if count >= 1) {
                    ivsr_loop(body, marker.at, pairs, depth, core, removed, extra, replaced);
                    let counter = pairs.get(depth).map(|pair| pair.0);
                    hoist_site_setup(body, marker.at, counter, extra, removed);
                    let extra_writes: HashSet<u8> = extra.get(&marker.at).into_iter().flatten().filter_map(reg_write).collect();
                    hoisted = hoist_scalar_chains(body, counter, &extra_writes);
                    hoisted.extend(take_prefix(body));
                    for item in &hoisted {
                        // The outermost anchor is the one that matters when an
                        // inner hoist is hoisted again by its parent; the later
                        // write to the map is the enclosing loop.
                        moves.insert(item.at, marker.at);
                    }
                }
            }
            Node::If { body, .. } | Node::Repeat { body, .. } => rewrite(body, moves, removed, extra, replaced, pairs, depth, core),
            Node::Op(_) => {}
        }
        if hoisted.is_empty() {
            at += 1;
        } else {
            let count = hoisted.len();
            nodes.splice(at..at, hoisted.into_iter().map(Node::Op));
            // Step past the inserted prefix and the loop node it now precedes.
            at += count + 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Invariant scalar CSE and hoisting.
//
// The earlier passes hoist a single, single-write chain out of a loop. A
// chain whose root register is reused as scratch, or a chain that repeats in
// a loop body, needs a register that survives the loop and a rewrite of the
// uses that read that register. This pass works on an owned structured copy of
// each core's machine stream, runs a proper backward liveness over the nested
// loops/ifs/repeats (including the encoder's hidden RISC scratch), and moves
// closed invariant expressions to the loop preheader only when a fresh/dead
// register and scratch registers are proven available. It also performs
// straight-line common-subexpression elimination when whole-role unused
// registers exist (the packer prologue).
// ---------------------------------------------------------------------------

fn rbit(reg: u8) -> u32 {
    if reg < 32 { 1u32 << reg } else { 0 }
}

/// CPU GPRs an encoder writes behind the op's own IR fields.
fn hidden_gpr_writes(op: &Op, out: &mut Vec<u8>) {
    match op {
        Op::CbWait { .. } | Op::CbPop { .. } | Op::CbReserve { .. } | Op::CbPush { .. } => {
            out.extend([crate::riscv::reg::T0, crate::riscv::reg::T1, crate::riscv::reg::T2, crate::riscv::reg::T6]);
        }
        Op::NiuReadsFlushed { .. } | Op::NiuWritesFlushed { .. } => out.push(crate::riscv::reg::T4),
        Op::L1Post { .. } | Op::L1WaitFree { .. } | Op::L1Wait { .. } => {
            out.extend([crate::riscv::reg::T0, crate::riscv::reg::T1]);
        }
        Op::SemPollBelow { .. } => out.extend([crate::riscv::reg::T0, crate::riscv::reg::T1, crate::riscv::reg::T2]),
        Op::SemPostBare { .. } => out.push(crate::riscv::reg::T0),
        Op::SetDmaReg { .. } => out.extend([crate::riscv::reg::T1, crate::riscv::reg::T2]),
        Op::MopSync | Op::TensixSync => out.extend([crate::riscv::reg::T0, crate::riscv::reg::T1]),
        Op::QuasarUnpackBase { .. } | Op::QuasarPackBase { .. } => {
            out.extend([crate::riscv::reg::T0, crate::riscv::reg::T1, crate::riscv::reg::T2]);
        }
        _ => {}
    }
}

fn reads_mask(op: &Op) -> u32 {
    let mut rs = Vec::new();
    reg_reads(op, &mut rs);
    rs.into_iter().fold(0, |m, r| m | rbit(r))
}

fn writes_mask(op: &Op) -> u32 {
    let mut m = reg_write(op).map_or(0, rbit);
    let mut hs = Vec::new();
    hidden_gpr_writes(op, &mut hs);
    for r in hs {
        m |= rbit(r);
    }
    m
}

#[derive(Clone)]
struct OwnOp {
    id: usize,
    origin: Option<usize>,
    anchor: usize,
    op: Op,
}

#[derive(Clone)]
struct OwnMarker {
    marker: OwnOp,
    end: Option<OwnOp>,
    body: Vec<OwnNode>,
}

#[derive(Clone)]
enum OwnNode {
    Op(OwnOp),
    Loop(OwnMarker),
    If(OwnMarker),
    Repeat(OwnMarker),
}

struct OwnTree {
    nodes: Vec<OwnNode>,
    next_id: usize,
}

fn own_op(seq: &[(usize, Op)], at: &mut usize, next_id: &mut usize) -> OwnOp {
    let (pos, op) = &seq[*at];
    let id = *next_id;
    *next_id += 1;
    OwnOp { id, origin: Some(*pos), anchor: *pos, op: op.clone() }
}

fn parse_own_block(seq: &[(usize, Op)], at: &mut usize, next_id: &mut usize) -> Result<Vec<OwnNode>, ttStatus> {
    let mut nodes = Vec::new();
    while *at < seq.len() {
        let op = &seq[*at].1;
        match op {
            Op::EndLoop | Op::EndIf => break,
            Op::Loop { .. } | Op::LoopReg { .. } => {
                let marker = own_op(seq, at, next_id);
                *at += 1;
                let body = parse_own_block(seq, at, next_id)?;
                if !matches!(seq.get(*at).map(|x| &x.1), Some(Op::EndLoop)) {
                    return Err(crate::status::internal_bug("licm-cse: a loop has no matching endloop"));
                }
                let end = own_op(seq, at, next_id);
                *at += 1;
                nodes.push(OwnNode::Loop(OwnMarker { marker, end: Some(end), body }));
            }
            Op::IfNonZero { .. } => {
                let marker = own_op(seq, at, next_id);
                *at += 1;
                let body = parse_own_block(seq, at, next_id)?;
                if !matches!(seq.get(*at).map(|x| &x.1), Some(Op::EndIf)) {
                    return Err(crate::status::internal_bug("licm-cse: an if has no matching endif"));
                }
                let end = own_op(seq, at, next_id);
                *at += 1;
                nodes.push(OwnNode::If(OwnMarker { marker, end: Some(end), body }));
            }
            Op::Repeat { len, .. } => {
                let marker = own_op(seq, at, next_id);
                *at += 1;
                let mut body = Vec::with_capacity(usize::from(*len));
                for _ in 0..*len {
                    if *at >= seq.len() {
                        return Err(crate::status::internal_bug("licm-cse: a repeat runs past its core's stream"));
                    }
                    body.push(OwnNode::Op(own_op(seq, at, next_id)));
                    *at += 1;
                }
                nodes.push(OwnNode::Repeat(OwnMarker { marker, end: None, body }));
            }
            _ => {
                nodes.push(OwnNode::Op(own_op(seq, at, next_id)));
                *at += 1;
            }
        }
    }
    Ok(nodes)
}

fn refs_op(o: &OwnOp) -> u32 {
    reads_mask(&o.op) | writes_mask(&o.op)
}

fn own_refs_mask(nodes: &[OwnNode]) -> u32 {
    let mut m = 0;
    for node in nodes {
        match node {
            OwnNode::Op(o) => m |= refs_op(o),
            OwnNode::Loop(x) | OwnNode::If(x) | OwnNode::Repeat(x) => {
                m |= refs_op(&x.marker);
                m |= own_refs_mask(&x.body);
                if let Some(e) = &x.end {
                    m |= refs_op(e);
                }
            }
        }
    }
    m
}

fn own_written_mask(nodes: &[OwnNode]) -> u32 {
    let mut m = 0;
    for node in nodes {
        match node {
            OwnNode::Op(o) => m |= writes_mask(&o.op),
            OwnNode::Loop(x) | OwnNode::If(x) | OwnNode::Repeat(x) => {
                m |= writes_mask(&x.marker.op);
                m |= own_written_mask(&x.body);
                if let Some(e) = &x.end {
                    m |= writes_mask(&e.op);
                }
            }
        }
    }
    m
}

struct LCell {
    reads: u32,
    writes: u32,
    succ: Vec<usize>,
}

struct Live {
    by_id: HashMap<usize, (u32, u32)>,
}

fn cfg_op_cell(op: &Op, succ: Vec<usize>, cells: &mut Vec<LCell>) -> usize {
    let idx = cells.len();
    cells.push(LCell { reads: reads_mask(op), writes: writes_mask(op), succ });
    idx
}

fn build_cfg(nodes: &[OwnNode], next: usize, cells: &mut Vec<LCell>, ids: &mut HashMap<usize, usize>) -> usize {
    let mut cur = next;
    for node in nodes.iter().rev() {
        match node {
            OwnNode::Op(o) => {
                let c = cfg_op_cell(&o.op, vec![cur], cells);
                ids.insert(o.id, c);
                cur = c;
            }
            OwnNode::If(m) => {
                let h = cells.len();
                cells.push(LCell { reads: 0, writes: 0, succ: Vec::new() });
                ids.insert(m.marker.id, h);
                let body_entry = build_cfg(&m.body, next, cells, ids);
                if let Some(e) = &m.end {
                    let _ = e;
                }
                cells[h] = LCell { reads: reads_mask(&m.marker.op), writes: writes_mask(&m.marker.op), succ: vec![body_entry, next] };
                cur = h;
            }
            OwnNode::Loop(m) | OwnNode::Repeat(m) => {
                let h = cells.len();
                cells.push(LCell { reads: 0, writes: 0, succ: Vec::new() });
                ids.insert(m.marker.id, h);
                let body_entry = build_cfg(&m.body, h, cells, ids);
                cells[h] = LCell { reads: reads_mask(&m.marker.op), writes: writes_mask(&m.marker.op), succ: vec![body_entry, next] };
                cur = h;
            }
        }
    }
    cur
}

fn liveness(nodes: &[OwnNode]) -> Live {
    let mut cells = vec![LCell { reads: 0, writes: 0, succ: Vec::new() }];
    let mut ids = HashMap::new();
    build_cfg(nodes, 0, &mut cells, &mut ids);
    let n = cells.len();
    let mut live_in = vec![0u32; n];
    loop {
        let mut changed = false;
        for c in 0..n {
            let mut out = 0u32;
            for &s in &cells[c].succ {
                out |= live_in[s];
            }
            let inn = cells[c].reads | (out & !cells[c].writes);
            if inn != live_in[c] {
                live_in[c] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut live_out = vec![0u32; n];
    for c in 0..n {
        let mut out = 0u32;
        for &s in &cells[c].succ {
            out |= live_in[s];
        }
        live_out[c] = out;
    }
    let mut by_id = HashMap::new();
    for (id, c) in ids {
        by_id.insert(id, (live_in[c], live_out[c]));
    }
    Live { by_id }
}

fn flatten_own_op(o: &OwnOp, core: Core, present: &mut HashSet<usize>, changed: &mut HashMap<usize, Op>, inserts: &mut HashMap<usize, Vec<(Core, Op)>>) {
    if let Some(pos) = o.origin {
        present.insert(pos);
        changed.insert(pos, o.op.clone());
    } else {
        inserts.entry(o.anchor).or_default().push((core, o.op.clone()));
    }
}

fn flatten_own(nodes: &[OwnNode], core: Core, present: &mut HashSet<usize>, changed: &mut HashMap<usize, Op>, inserts: &mut HashMap<usize, Vec<(Core, Op)>>) {
    for node in nodes {
        match node {
            OwnNode::Op(o) => flatten_own_op(o, core, present, changed, inserts),
            OwnNode::Loop(m) | OwnNode::If(m) | OwnNode::Repeat(m) => {
                flatten_own_op(&m.marker, core, present, changed, inserts);
                flatten_own(&m.body, core, present, changed, inserts);
                if let Some(e) = &m.end {
                    flatten_own_op(e, core, present, changed, inserts);
                }
            }
        }
    }
}

fn iop_tag(op: IOp) -> u8 {
    match op {
        IOp::Add => 0,
        IOp::Sub => 1,
        IOp::Mul => 2,
        IOp::Mulh => 3,
        IOp::Mulhsu => 4,
        IOp::Mulhu => 5,
        IOp::Div => 6,
        IOp::Divu => 7,
        IOp::Rem => 8,
        IOp::Remu => 9,
        IOp::And => 10,
        IOp::Or => 11,
        IOp::Xor => 12,
        IOp::Sll => 13,
        IOp::Srl => 14,
        IOp::Max => 15,
        IOp::Min => 16,
        IOp::Slt => 17,
        IOp::Eq => 18,
        IOp::Ne => 19,
    }
}

fn iop_from_tag(tag: u8) -> IOp {
    match tag {
        0 => IOp::Add,
        1 => IOp::Sub,
        2 => IOp::Mul,
        3 => IOp::Mulh,
        4 => IOp::Mulhsu,
        5 => IOp::Mulhu,
        6 => IOp::Div,
        7 => IOp::Divu,
        8 => IOp::Rem,
        9 => IOp::Remu,
        10 => IOp::And,
        11 => IOp::Or,
        12 => IOp::Xor,
        13 => IOp::Sll,
        14 => IOp::Srl,
        15 => IOp::Max,
        16 => IOp::Min,
        17 => IOp::Slt,
        18 => IOp::Eq,
        19 => IOp::Ne,
        _ => unreachable!("licm-cse: internal IOp tag"),
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Key {
    Zero,
    Const(u32),
    LoadArg(i32),
    LwA0(i32),
    LwA6(i32),
    LoadCoord(u8),
    Outside(u8),
    Addi(Box<Key>, i32),
    IArith(u8, Box<Key>, Box<Key>),
    Cmov(Box<Key>, Box<Key>, Box<Key>),
    NonInv,
}

impl Key {
    fn is_inv(&self) -> bool {
        match self {
            Key::NonInv => false,
            Key::Addi(a, _) => a.is_inv(),
            Key::IArith(_, a, b) => a.is_inv() && b.is_inv(),
            Key::Cmov(a, b, c) => a.is_inv() && b.is_inv() && c.is_inv(),
            _ => true,
        }
    }

    fn contains_load(&self) -> bool {
        match self {
            Key::LoadArg(_) | Key::LwA0(_) | Key::LwA6(_) | Key::LoadCoord(_) => true,
            Key::Zero | Key::Const(_) | Key::Outside(_) | Key::NonInv => false,
            Key::Addi(a, _) => a.contains_load(),
            Key::IArith(_, a, b) => a.contains_load() || b.contains_load(),
            Key::Cmov(a, b, c) => a.contains_load() || b.contains_load() || c.contains_load(),
        }
    }

    fn children<'a>(&'a self, out: &mut Vec<&'a Key>) {
        match self {
            Key::Addi(a, _) => out.push(a),
            Key::IArith(_, a, b) => {
                out.push(a);
                out.push(b);
            }
            Key::Cmov(a, b, c) => {
                out.push(a);
                out.push(b);
                out.push(c);
            }
            _ => {}
        }
    }

    fn size(&self) -> usize {
        match self {
            Key::Addi(a, _) => 1 + a.size(),
            Key::IArith(_, a, b) => 1 + a.size() + b.size(),
            Key::Cmov(a, b, c) => 1 + a.size() + b.size() + c.size(),
            _ => 1,
        }
    }

    fn leaf_regs(&self, out: &mut HashSet<u8>) {
        match self {
            Key::Outside(r) => {
                out.insert(*r);
            }
            Key::Addi(a, _) => a.leaf_regs(out),
            Key::IArith(_, a, b) => {
                a.leaf_regs(out);
                b.leaf_regs(out);
            }
            Key::Cmov(a, b, c) => {
                a.leaf_regs(out);
                b.leaf_regs(out);
                c.leaf_regs(out);
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
enum Resolved {
    Node(usize),
    Zero,
    Outside(u8),
    NonInv,
}

fn resolved_key(r: &Resolved, nodes: &[RNode]) -> Key {
    match r {
        Resolved::Node(n) => nodes[*n].key.clone(),
        Resolved::Zero => Key::Zero,
        Resolved::Outside(g) => Key::Outside(*g),
        Resolved::NonInv => Key::NonInv,
    }
}

struct RNode {
    pos: usize,
    dst: u8,
    key: Key,
}

struct RunAnalysis {
    nodes: Vec<RNode>,
    op_uses: Vec<Vec<(u8, Option<usize>)>>,
    uses: Vec<Vec<usize>>,
    key_counts: HashMap<Key, usize>,
}

fn analyze_run(run: &[OwnOp], forbid_outside: u32, scope_written: u32) -> RunAnalysis {
    use crate::riscv::reg;
    let mut nodes: Vec<RNode> = Vec::new();
    let mut uses: Vec<Vec<usize>> = Vec::new();
    let mut op_uses: Vec<Vec<(u8, Option<usize>)>> = Vec::with_capacity(run.len());
    let mut env: HashMap<u8, Option<usize>> = HashMap::new();
    for (pos, own) in run.iter().enumerate() {
        let op = &own.op;
        let mut rs = Vec::new();
        reg_reads(op, &mut rs);
        // Resolve reads before this op writes its destination.
        let mut res: HashMap<u8, Resolved> = HashMap::new();
        let mut ouses = Vec::new();
        for &r in &rs {
            let (rv, nid) = if r == 0 {
                (Resolved::Zero, None)
            } else {
                match env.get(&r) {
                    Some(Some(n)) => (Resolved::Node(*n), Some(*n)),
                    Some(None) => (Resolved::NonInv, None),
                    None => {
                        if (forbid_outside & rbit(r)) != 0 {
                            (Resolved::NonInv, None)
                        } else {
                            (Resolved::Outside(r), None)
                        }
                    }
                }
            };
            if let Some(n) = nid {
                uses[n].push(pos);
            }
            ouses.push((r, nid));
            res.insert(r, rv);
        }
        op_uses.push(ouses);
        let mut created: Option<usize> = None;
        if pure_scalar(op) {
            let dst = reg_write(op);
            let key = match op {
                Op::Li { value, .. } => Key::Const(*value),
                Op::LoadArg { arg, .. } => {
                    if (scope_written & rbit(reg::A0)) != 0 {
                        Key::NonInv
                    } else {
                        Key::LoadArg(*arg)
                    }
                }
                Op::Lw { base, at, .. } => match *base {
                    reg::A0 if (scope_written & rbit(reg::A0)) == 0 => Key::LwA0(*at),
                    reg::A6 if (scope_written & rbit(reg::A6)) == 0 => Key::LwA6(*at),
                    _ => Key::NonInv,
                },
                Op::LoadCoord { axis, .. } => Key::LoadCoord(*axis),
                Op::Addi { s, imm, .. } => Key::Addi(Box::new(resolved_key(&res[s], &nodes)), *imm),
                Op::IArith { op, a, b, .. } => Key::IArith(iop_tag(*op), Box::new(resolved_key(&res[a], &nodes)), Box::new(resolved_key(&res[b], &nodes))),
                Op::Cmov { cond, a, b, .. } => {
                    Key::Cmov(Box::new(resolved_key(&res[cond], &nodes)), Box::new(resolved_key(&res[a], &nodes)), Box::new(resolved_key(&res[b], &nodes)))
                }
                _ => Key::NonInv,
            };
            if key.is_inv() {
                if let Some(d) = dst {
                    if d != 0 {
                        let nid = nodes.len();
                        nodes.push(RNode { pos, dst: d, key: key.clone() });
                        uses.push(Vec::new());
                        env.insert(d, Some(nid));
                        created = Some(nid);
                    }
                }
            }
        }
        let mut ws = Vec::new();
        if let Some(d) = reg_write(op) {
            ws.push(d);
        }
        hidden_gpr_writes(op, &mut ws);
        for w in ws {
            if created.is_some() && Some(w) == reg_write(op) {
                continue;
            }
            env.insert(w, None);
        }
    }
    let mut key_counts = HashMap::new();
    for n in &nodes {
        *key_counts.entry(n.key.clone()).or_insert(0) += 1;
    }
    RunAnalysis { nodes, op_uses, uses, key_counts }
}

fn cse_pool(core: Core, max_loops: usize) -> Vec<u8> {
    use crate::riscv::reg;
    let mut raw: Vec<u8> = match core {
        Core::Reader | Core::Writer => vec![reg::T0, reg::T1, reg::T2, reg::T4, reg::T6, reg::A5, reg::A7, reg::S2, reg::S3, reg::S4],
        Core::Unpack | Core::Math | Core::Pack => vec![reg::T0, reg::T1, reg::T2, reg::T6, reg::A2, reg::A3, reg::A4, reg::A5],
    };
    let pairs: &[(u8, u8)] = match core {
        Core::Reader | Core::Writer => &crate::passes::lower::MOVER_PAIRS,
        _ => &crate::passes::lower::COMPUTE_PAIRS,
    };
    let mut reserved: HashSet<u8> = HashSet::new();
    if matches!(core, Core::Reader | Core::Writer) {
        for (idx, (a, b)) in pairs.iter().enumerate() {
            if idx < max_loops {
                reserved.insert(*a);
                reserved.insert(*b);
            }
        }
        for (idx, (a, b)) in pairs.iter().enumerate().skip(3) {
            if idx >= max_loops {
                raw.extend([*a, *b]);
            }
        }
    } else {
        for (a, b) in pairs {
            reserved.insert(*a);
            reserved.insert(*b);
        }
    }
    reserved.extend([reg::ZERO, reg::A0, reg::A6, reg::T3, reg::T5, reg::SP, 1, 3, 4]);
    raw.into_iter().filter(|r| !reserved.contains(r)).collect()
}

fn max_open_loops(nodes: &[OwnNode]) -> usize {
    let mut best = 0usize;
    for node in nodes {
        match node {
            OwnNode::Loop(m) => best = best.max(1 + max_open_loops(&m.body)),
            OwnNode::If(m) | OwnNode::Repeat(m) => best = best.max(max_open_loops(&m.body)),
            OwnNode::Op(_) => {}
        }
    }
    best
}

fn pair_mask() -> u32 {
    let mut m = 0u32;
    for (a, b) in crate::passes::lower::MOVER_PAIRS.iter().chain(crate::passes::lower::COMPUTE_PAIRS.iter()) {
        m |= rbit(*a) | rbit(*b);
    }
    m
}

fn emit_key(key: &Key, want: Option<u8>, scratch: &mut Vec<u8>, out: &mut Vec<Op>) -> Option<(u8, bool)> {
    let pop = |scratch: &mut Vec<u8>| scratch.pop();
    match key {
        Key::Zero => Some((0, false)),
        Key::Outside(r) => Some((*r, false)),
        Key::Const(value) => {
            let (d, owned) = match want {
                Some(w) => (w, false),
                None => (pop(scratch)?, true),
            };
            out.push(Op::Li { reg: d, value: *value });
            Some((d, owned))
        }
        Key::LoadArg(arg) => {
            let (d, owned) = match want {
                Some(w) => (w, false),
                None => (pop(scratch)?, true),
            };
            out.push(Op::LoadArg { reg: d, arg: *arg });
            Some((d, owned))
        }
        Key::LwA0(at) => {
            let (d, owned) = match want {
                Some(w) => (w, false),
                None => (pop(scratch)?, true),
            };
            out.push(Op::Lw { reg: d, base: crate::riscv::reg::A0, at: *at });
            Some((d, owned))
        }
        Key::LwA6(at) => {
            let (d, owned) = match want {
                Some(w) => (w, false),
                None => (pop(scratch)?, true),
            };
            out.push(Op::Lw { reg: d, base: crate::riscv::reg::A6, at: *at });
            Some((d, owned))
        }
        Key::LoadCoord(axis) => {
            let (d, owned) = match want {
                Some(w) => (w, false),
                None => (pop(scratch)?, true),
            };
            out.push(Op::LoadCoord { reg: d, axis: *axis });
            Some((d, owned))
        }
        Key::Addi(child, imm) => {
            let (s, os) = emit_key(child, None, scratch, out)?;
            let (d, od) = if let Some(w) = want {
                (w, false)
            } else if os {
                (s, true)
            } else {
                (pop(scratch)?, true)
            };
            out.push(Op::Addi { d, s, imm: *imm });
            if want.is_some() && os {
                scratch.push(s);
            }
            Some((d, od))
        }
        Key::IArith(tag, a, b) => {
            let (ra, oa) = emit_key(a, None, scratch, out)?;
            let (rb, ob) = emit_key(b, None, scratch, out)?;
            let (d, od) = if let Some(w) = want {
                (w, false)
            } else if oa {
                (ra, true)
            } else if ob {
                (rb, true)
            } else {
                (pop(scratch)?, true)
            };
            out.push(Op::IArith { op: iop_from_tag(*tag), d, a: ra, b: rb });
            if want.is_some() {
                if oa {
                    scratch.push(ra);
                }
                if ob {
                    scratch.push(rb);
                }
            } else {
                if oa && d != ra {
                    scratch.push(ra);
                } else if ob && d != rb {
                    scratch.push(rb);
                }
                if oa && ob && d != ra && d != rb {
                    scratch.push(rb);
                }
            }
            Some((d, od))
        }
        Key::Cmov(cond, a, b) => {
            let (rc, oc) = emit_key(cond, None, scratch, out)?;
            let (ra, oa) = emit_key(a, None, scratch, out)?;
            let (rb, ob) = emit_key(b, None, scratch, out)?;
            let (d, od) = if let Some(w) = want {
                (w, false)
            } else if oc {
                (rc, true)
            } else if oa {
                (ra, true)
            } else if ob {
                (rb, true)
            } else {
                (pop(scratch)?, true)
            };
            out.push(Op::Cmov { cond: rc, a: ra, b: rb, d });
            if want.is_some() {
                if oc {
                    scratch.push(rc);
                }
                if oa {
                    scratch.push(ra);
                }
                if ob {
                    scratch.push(rb);
                }
            } else {
                if oc && d != rc {
                    scratch.push(rc);
                }
                if oa && d != ra {
                    scratch.push(ra);
                }
                if ob && d != rb {
                    scratch.push(rb);
                }
            }
            Some((d, od))
        }
        Key::NonInv => None,
    }
}

struct RunCtx<'a> {
    live: &'a Live,
    core: Core,
    max_loops: usize,
    loop_hoist: bool,
    live_before: u32,
    forbidden_refs: u32,
    forbid_outside: u32,
    scope_written: u32,
    anchor: usize,
}

enum RunOutcome {
    Loop { pre: Vec<OwnOp> },
    Straight,
}

fn try_transform_run(run: &mut Vec<OwnOp>, ctx: &RunCtx, next_id: &mut usize) -> Option<RunOutcome> {
    if run.is_empty() {
        return None;
    }
    let last_id = run.last()?.id;
    let live_out_after_run = ctx.live.by_id.get(&last_id).map(|(_, out)| *out).unwrap_or(0);
    let an = analyze_run(run, ctx.forbid_outside, ctx.scope_written);
    if an.nodes.is_empty() {
        return None;
    }
    let mut candidates: Vec<Key> = Vec::new();
    let mut first_seen: HashMap<Key, usize> = HashMap::new();
    for n in &an.nodes {
        first_seen.entry(n.key.clone()).or_insert(n.pos);
    }
    if ctx.loop_hoist {
        for k in first_seen.keys() {
            if !k.contains_load() {
                continue;
            }
            let used = an.nodes.iter().enumerate().any(|(nid, n)| n.key == *k && !an.uses[nid].is_empty());
            if used {
                candidates.push(k.clone());
            }
        }
        candidates.sort_by_key(|k| (std::cmp::Reverse(k.size()), first_seen.get(k).copied().unwrap_or(usize::MAX)));
    } else {
        let mut child_of_repeated: HashSet<Key> = HashSet::new();
        for n in &an.nodes {
            if an.key_counts.get(&n.key).copied().unwrap_or(0) >= 2 {
                let mut ch = Vec::new();
                n.key.children(&mut ch);
                for c in ch {
                    child_of_repeated.insert(c.clone());
                }
            }
        }
        for (k, cnt) in &an.key_counts {
            if *cnt < 2 || child_of_repeated.contains(k) || !k.contains_load() {
                continue;
            }
            let used = an.nodes.iter().enumerate().any(|(nid, n)| n.key == *k && !an.uses[nid].is_empty());
            if used {
                candidates.push(k.clone());
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }
    if !ctx.loop_hoist {
        candidates.sort_by_key(|k| first_seen.get(k).copied().unwrap_or(usize::MAX));
    }

    for key in candidates {
        let root_ids: HashSet<usize> = an.nodes.iter().enumerate().filter(|(_, n)| n.key == key).map(|(id, _)| id).collect();
        if root_ids.is_empty() {
            continue;
        }
        let root_positions: HashSet<usize> = an.nodes.iter().enumerate().filter(|(id, _)| root_ids.contains(id)).map(|(_, n)| n.pos).collect();
        let mut removed_nodes: HashSet<usize> = root_ids.clone();
        let mut removed_ops: HashSet<usize> = root_positions.clone();
        loop {
            let mut added = false;
            for (nid, node) in an.nodes.iter().enumerate() {
                if removed_nodes.contains(&nid) {
                    continue;
                }
                // Only a producer feeding a removed node leaves with it.
                if an.uses[nid].is_empty() || an.uses[nid].iter().any(|p| !removed_ops.contains(p)) {
                    continue;
                }
                let later_write =
                    run.iter().enumerate().skip(node.pos + 1).any(|(p, own)| !removed_ops.contains(&p) && (writes_mask(&own.op) & rbit(node.dst)) != 0);
                if !later_write && (live_out_after_run & rbit(node.dst)) != 0 {
                    continue;
                }
                removed_nodes.insert(nid);
                removed_ops.insert(node.pos);
                added = true;
            }
            if !added {
                break;
            }
        }
        let mut ok = true;
        for nid in &removed_nodes {
            let node = &an.nodes[*nid];
            let later_write =
                run.iter().enumerate().skip(node.pos + 1).any(|(p, own)| !removed_ops.contains(&p) && (writes_mask(&own.op) & rbit(node.dst)) != 0);
            if !later_write && (live_out_after_run & rbit(node.dst)) != 0 {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut leaf_regs = HashSet::new();
        key.leaf_regs(&mut leaf_regs);
        let pool = cse_pool(ctx.core, ctx.max_loops);
        let fresh = pool.iter().copied().find(|r| !leaf_regs.contains(r) && (ctx.live_before & rbit(*r)) == 0 && (ctx.forbidden_refs & rbit(*r)) == 0);
        // A loop-hoisted value must survive every trip, so a fresh register
        // is selected only outside body writes, live-in values and reserved
        // pairs; a loop with none is left unchanged.
        let Some(fresh) = fresh else {
            continue;
        };
        let mut scratches: Vec<u8> = pool
            .iter()
            .copied()
            .filter(|r| {
                *r != fresh
                    && !leaf_regs.contains(r)
                    && (if ctx.loop_hoist {
                        (ctx.live_before & rbit(*r)) == 0
                    } else {
                        (ctx.forbidden_refs & rbit(*r)) == 0
                    })
            })
            .collect();
        scratches.reverse();
        let mut emitted: Vec<Op> = Vec::new();
        let Some((got, _)) = emit_key(&key, Some(fresh), &mut scratches, &mut emitted) else {
            continue;
        };
        if got != fresh {
            continue;
        }
        let mut rewritten: HashMap<usize, Op> = HashMap::new();
        let mut rewrite_ok = true;
        for (pos, own) in run.iter().enumerate() {
            if removed_ops.contains(&pos) {
                continue;
            }
            let mut map: HashMap<u8, u8> = HashMap::new();
            for (r, nid) in &an.op_uses[pos] {
                if let Some(nid) = nid {
                    if root_ids.contains(nid) && *r != fresh {
                        map.insert(*r, fresh);
                    }
                }
            }
            if map.is_empty() {
                continue;
            }
            let mut new_op = own.op.clone();
            for (from, to) in map {
                match subst_reads(&new_op, from, to) {
                    Some(n) => new_op = n,
                    None => {
                        rewrite_ok = false;
                        break;
                    }
                }
            }
            if !rewrite_ok {
                break;
            }
            rewritten.insert(pos, new_op);
        }
        if !rewrite_ok {
            continue;
        }
        let first_root = an.nodes.iter().enumerate().filter(|(id, _)| root_ids.contains(id)).map(|(_, n)| n.pos).min().unwrap_or(0);
        let anchor = if ctx.loop_hoist {
            ctx.anchor
        } else {
            match run.get(first_root).and_then(|o| o.origin) {
                Some(p) => p,
                None => continue,
            }
        };
        let mut synth: Vec<OwnOp> = Vec::with_capacity(emitted.len());
        for op in emitted {
            let id = *next_id;
            *next_id += 1;
            synth.push(OwnOp { id, origin: None, anchor, op });
        }
        let mut new_run: Vec<OwnOp> = Vec::with_capacity(run.len() + synth.len());
        if ctx.loop_hoist {
            for (pos, own) in run.iter().enumerate() {
                if removed_ops.contains(&pos) {
                    continue;
                }
                let mut o = own.clone();
                if let Some(nop) = rewritten.remove(&pos) {
                    o.op = nop;
                }
                new_run.push(o);
            }
            *run = new_run;
            return Some(RunOutcome::Loop { pre: synth });
        } else {
            for (pos, own) in run.iter().enumerate() {
                if pos == first_root {
                    new_run.extend(synth.iter().cloned());
                }
                if removed_ops.contains(&pos) {
                    continue;
                }
                let mut o = own.clone();
                if let Some(nop) = rewritten.remove(&pos) {
                    o.op = nop;
                }
                new_run.push(o);
            }
            *run = new_run;
            return Some(RunOutcome::Straight);
        }
    }
    None
}

/// Flatten a block into its items, in stream order. Closing markers are not
/// items: they are structural words the encoder emits, not ops to move.
fn collect_items<'a>(nodes: &[Node<'a>], out: &mut Vec<Item<'a>>) {
    for node in nodes {
        match node {
            Node::Op(item) => out.push(*item),
            Node::Loop { marker, body } | Node::If { marker, body } => {
                out.push(*marker);
                collect_items(body, out);
            }
            Node::Repeat { marker, body } => {
                out.push(*marker);
                collect_items(body, out);
            }
        }
    }
}

/// Hoist the loop-invariant config prefixes of every core's loops.
///
/// The three compute roles and the two movers each have their own stream; a
/// move is expressed as `(global op, global loop marker)` and the one flat list
/// is rebuilt at the end, so every op that does not move keeps its position and
/// no other core's stream is touched.
struct LoopInfo {
    live_before: u32,
    written: u32,
    anchor: usize,
    core: Core,
    max_loops: usize,
}

fn try_hoist_block_runs(nodes: &mut Vec<OwnNode>, info: &LoopInfo, live: &Live, next_id: &mut usize) -> Option<Vec<OwnOp>> {
    let mut i = 0;
    while i < nodes.len() {
        if matches!(nodes[i], OwnNode::Op(_)) {
            let start = i;
            while i < nodes.len() && matches!(nodes[i], OwnNode::Op(_)) {
                i += 1;
            }
            let mut run: Vec<OwnOp> = nodes[start..i]
                .iter()
                .map(|n| match n {
                    OwnNode::Op(o) => o.clone(),
                    _ => unreachable!("run is all ops"),
                })
                .collect();
            let ctx = RunCtx {
                live,
                core: info.core,
                max_loops: info.max_loops,
                loop_hoist: true,
                live_before: info.live_before,
                forbidden_refs: info.written,
                forbid_outside: info.written | pair_mask(),
                scope_written: info.written,
                anchor: info.anchor,
            };
            if let Some(RunOutcome::Loop { pre }) = try_transform_run(&mut run, &ctx, next_id) {
                let repl: Vec<OwnNode> = run.into_iter().map(OwnNode::Op).collect();
                nodes.splice(start..i, repl);
                return Some(pre);
            }
            continue;
        }
        let descended = match &mut nodes[i] {
            OwnNode::If(m) | OwnNode::Repeat(m) => try_hoist_block_runs(&mut m.body, info, live, next_id),
            OwnNode::Loop(_) => None,
            OwnNode::Op(_) => unreachable!(),
        };
        if descended.is_some() {
            return descended;
        }
        i += 1;
    }
    None
}

fn walk_loop_hoist(nodes: &mut Vec<OwnNode>, live: &Live, core: Core, max_loops: usize, next_id: &mut usize) -> bool {
    let mut i = 0;
    while i < nodes.len() {
        match &mut nodes[i] {
            OwnNode::Op(_) => {
                i += 1;
            }
            OwnNode::If(m) | OwnNode::Repeat(m) => {
                if walk_loop_hoist(&mut m.body, live, core, max_loops, next_id) {
                    return true;
                }
                i += 1;
            }
            OwnNode::Loop(m) => {
                if walk_loop_hoist(&mut m.body, live, core, max_loops, next_id) {
                    return true;
                }
                let marker_op = m.marker.op.clone();
                let marker_id = m.marker.id;
                let anchor = m.marker.origin;
                if let (Op::Loop { count }, Some(anchor)) = (marker_op, anchor) {
                    if count >= 1 {
                        if let Some(&(live_before, _)) = live.by_id.get(&marker_id) {
                            let written = own_written_mask(&m.body);
                            let info = LoopInfo { live_before, written, anchor, core, max_loops };
                            if let Some(pre) = try_hoist_block_runs(&mut m.body, &info, live, next_id) {
                                let pre_nodes: Vec<OwnNode> = pre.into_iter().map(OwnNode::Op).collect();
                                nodes.splice(i..i, pre_nodes);
                                return true;
                            }
                        }
                    }
                }
                i += 1;
            }
        }
    }
    false
}

fn try_cse_block_runs(nodes: &mut Vec<OwnNode>, live: &Live, core: Core, role_refs: u32, max_loops: usize, next_id: &mut usize) -> bool {
    let mut i = 0;
    while i < nodes.len() {
        if matches!(nodes[i], OwnNode::Op(_)) {
            let start = i;
            while i < nodes.len() && matches!(nodes[i], OwnNode::Op(_)) {
                i += 1;
            }
            let mut run: Vec<OwnOp> = nodes[start..i]
                .iter()
                .map(|n| match n {
                    OwnNode::Op(o) => o.clone(),
                    _ => unreachable!("run is all ops"),
                })
                .collect();
            let scope_written = run.iter().fold(0u32, |m, o| m | writes_mask(&o.op));
            let ctx =
                RunCtx { live, core, max_loops, loop_hoist: false, live_before: 0, forbidden_refs: role_refs, forbid_outside: 0, scope_written, anchor: 0 };
            if matches!(try_transform_run(&mut run, &ctx, next_id), Some(RunOutcome::Straight)) {
                let repl: Vec<OwnNode> = run.into_iter().map(OwnNode::Op).collect();
                nodes.splice(start..i, repl);
                return true;
            }
            continue;
        }
        let descended = match &mut nodes[i] {
            OwnNode::Loop(m) | OwnNode::If(m) | OwnNode::Repeat(m) => try_cse_block_runs(&mut m.body, live, core, role_refs, max_loops, next_id),
            OwnNode::Op(_) => unreachable!(),
        };
        if descended {
            return true;
        }
        i += 1;
    }
    false
}

impl Kernel {
    fn licm_cse_once(&mut self) -> Result<bool, ttStatus> {
        let original = self.snapshot();
        let mut trees: Vec<(Core, OwnTree)> = Vec::new();
        let mut any = false;
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            let seq: Vec<(usize, Op)> = original
                .iter()
                .enumerate()
                .filter(|(_, (c, op))| *c == core && !matches!(op, Op::Semset { .. }))
                .map(|(at, (_, op))| (at, op.clone()))
                .collect();
            if seq.is_empty() {
                continue;
            }
            let mut next_id = 0usize;
            let mut at = 0usize;
            let nodes = parse_own_block(&seq, &mut at, &mut next_id)?;
            if at != seq.len() {
                return Err(crate::status::internal_bug("licm-cse: a core's stream ends on a closing marker"));
            }
            let mut tree = OwnTree { nodes, next_id };
            let mut changed = false;
            loop {
                let live = liveness(&tree.nodes);
                let OwnTree { nodes, next_id } = &mut tree;
                let max_loops = max_open_loops(nodes);
                if walk_loop_hoist(nodes, &live, core, max_loops, next_id) {
                    changed = true;
                    continue;
                }
                let role_refs = own_refs_mask(nodes);
                if try_cse_block_runs(nodes, &live, core, role_refs, max_loops, next_id) {
                    changed = true;
                    continue;
                }
                break;
            }
            if changed {
                any = true;
            }
            trees.push((core, tree));
        }
        if !any {
            return Ok(false);
        }
        let mut present: HashSet<usize> = HashSet::new();
        let mut changed_ops: HashMap<usize, Op> = HashMap::new();
        let mut inserts: HashMap<usize, Vec<(Core, Op)>> = HashMap::new();
        for (core, tree) in &trees {
            flatten_own(&tree.nodes, *core, &mut present, &mut changed_ops, &mut inserts);
        }
        let mut out = Vec::with_capacity(original.len() + inserts.values().map(Vec::len).sum::<usize>());
        for (at, (core, op)) in original.iter().enumerate() {
            if let Some(ins) = inserts.remove(&at) {
                out.extend(ins);
            }
            if matches!(op, Op::Semset { .. }) {
                out.push((*core, op.clone()));
                continue;
            }
            if !present.contains(&at) {
                continue;
            }
            if let Some(newop) = changed_ops.get(&at) {
                out.push((*core, newop.clone()));
            } else {
                out.push((*core, op.clone()));
            }
        }
        if let Some((pos, _)) = inserts.into_iter().next() {
            return Err(crate::status::internal_bug(format_args!("licm-cse: insert anchor {pos} is not an original op")));
        }
        self.set_ops(out);
        Ok(true)
    }
}

impl Kernel {
    pub fn licm(&mut self) -> Result<(), ttStatus> {
        let mut converged = false;
        for _ in 0..1024 {
            if !self.licm_once()? {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(crate::status::internal_bug("licm: did not converge"));
        }
        let mut converged = false;
        for _ in 0..1024 {
            if !self.licm_cse_once()? {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(crate::status::internal_bug("licm: cse did not converge"));
        }
        Ok(())
    }

    fn licm_once(&mut self) -> Result<bool, ttStatus> {
        let original = self.snapshot();
        let mut inserts: HashMap<usize, Vec<(Core, Op)>> = HashMap::new();
        let mut replaced_ops: HashMap<usize, Op> = HashMap::new();
        let mut moved: HashSet<usize> = HashSet::new();

        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            // `Semset` is a table entry, not an instruction and not part of a
            // role's stream (`Kernel::stream` filters it), so it keeps its
            // place.
            let positions: Vec<usize> =
                original.iter().enumerate().filter(|(_, (c, op))| *c == core && !matches!(op, Op::Semset { .. })).map(|(at, _)| at).collect();
            if positions.is_empty() {
                continue;
            }
            let seq: Vec<&Op> = positions.iter().map(|&at| &original[at].1).collect();
            let mut parser = Parser { seq: &seq, at: 0 };
            let mut tree = parser.block()?;
            if parser.at != seq.len() {
                return Err(crate::status::internal_bug("licm: a core's stream ends on a closing marker"));
            }
            let mut moves = HashMap::new();
            let mut removed: HashSet<usize> = HashSet::new();
            let mut extra: HashMap<usize, Vec<Op>> = HashMap::new();
            let mut replaced: HashMap<usize, Op> = HashMap::new();
            let pairs: &[(u8, u8)] = match core {
                Core::Reader | Core::Writer => &crate::passes::lower::MOVER_PAIRS,
                _ => &crate::passes::lower::COMPUTE_PAIRS,
            };
            rewrite(&mut tree, &mut moves, &mut removed, &mut extra, &mut replaced, pairs, 0, core);
            if moves.is_empty() && removed.is_empty() && extra.is_empty() && replaced.is_empty() {
                continue;
            }
            let mut items = Vec::with_capacity(seq.len());
            collect_items(&tree, &mut items);
            // The IVSR init/step ops run before a hoisted chain at the same
            // anchor: the hoisted chain recomputes its own temporaries after
            // the init, so its result is the last write before the loop.
            for (anchor, new_ops) in extra {
                let anchor = positions[anchor];
                inserts.entry(anchor).or_default().extend(new_ops.into_iter().map(|op| (core, op)));
            }
            for item in items {
                let Some(&anchor) = moves.get(&item.at) else {
                    continue;
                };
                let global = positions[item.at];
                let anchor = positions[anchor];
                inserts.entry(anchor).or_default().push((core, item.op.clone()));
                moved.insert(global);
            }
            // IVSR removals leave the stream whole; its init and step ops are
            // new ops anchored at the loop marker and the body's increment.
            for at in &removed {
                moved.insert(positions[*at]);
            }
            for (at, new_op) in replaced {
                replaced_ops.insert(positions[at], new_op);
            }
        }

        if moved.is_empty() && inserts.is_empty() && replaced_ops.is_empty() {
            return Ok(false);
        }
        let mut out = Vec::with_capacity(original.len());
        for (at, entry) in original.iter().enumerate() {
            if let Some(hoisted) = inserts.get(&at) {
                out.extend(hoisted.iter().cloned());
            }
            if moved.contains(&at) {
                continue;
            }
            match replaced_ops.get(&at) {
                Some(new_op) => out.push((entry.0, new_op.clone())),
                None => out.push(entry.clone()),
            }
        }
        self.set_ops(out);
        Ok(true)
    }
}
