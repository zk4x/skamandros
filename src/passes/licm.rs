// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Loop-invariant code motion over the machine IR.
//!
//! The machine program is one flat list, and every op carries the core it runs
//! on. Traversal is therefore per core: a hoist moves an op inside its own
//! core's stream and never touches another core's orders. The counted loops are
//! the concrete back-edge `VirtJal`s whose close is `Addi`/`VirtBgeu`/`VirtJal`;
//! a literal zero count and a runtime-computed bound never hoist — moving a
//! body out of either would run it when the program does not.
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

use crate::dtype::DType;
use crate::kernel::{Core, Kernel, Op, OpId, OpKind, PackMask};
use crate::status::ttStatus;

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
/// (`Li`/`LoadArg`/`Lw`/`Increment`/`Addi`/`LoadCoord`/`IArith`/`Lui`/
/// `Jal`/`VirtJal`);
/// Tensix, semaphore, CB and NoC ops write no CPU register. `Increment` is
/// counted (it is a write) but is never itself a candidate: it advances a
/// loop-carried counter.
fn reg_write(op: &Op) -> Option<u8> {
    match op {
        Op::Li { reg, .. } | Op::LoadArg { reg, .. } | Op::Lw { reg, .. } | Op::Increment { reg } | Op::LoadCoord { reg, .. } => Some(*reg),
        Op::Addi { d, .. } | Op::IArith { d, .. } => Some(*d),
        _ => None,
    }
}

/// Count every CPU-register write in the body.
fn count_reg_writes(body: &[Item<'_>], counts: &mut HashMap<u8, usize>) {
    for item in body {
        if let Some(reg) = reg_write(item.op) {
            *counts.entry(reg).or_default() += 1;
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
        _ => None,
    }
}

fn take_prefix<'a>(body: &mut Vec<Item<'a>>, counter: Option<(u8, u8)>) -> Vec<Item<'a>> {
    let mut counts = HashMap::new();
    for item in body.iter() {
        if let Some(state) = write_state(item.op) {
            *counts.entry(state).or_default() += 1;
        }
    }
    let mut reg_counts = HashMap::new();
    count_reg_writes(body, &mut reg_counts);
    if let Some((index, limit)) = counter {
        // The encoder's loop machinery writes this loop's counter pair without
        // any op in the body: `li index, 0` and `li limit, count` at the head
        // (`open_loop_with`), `addi index, index, 1` at the tail of every trip
        // (`close_loop`). A hoist moves an op above the head, so a candidate
        // that reads either register would read the pre-loop value, and one
        // that writes it would be overwritten by the head's `li`. Counting
        // both as body writes makes the single-write and sources-free tests
        // below refuse them; the registers can never enter `scalar_hoisted`
        // because every op that writes one fails `single`.
        *reg_counts.entry(index).or_default() += 1;
        *reg_counts.entry(limit).or_default() += 1;
    }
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
    for (at, item) in body.iter().enumerate() {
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
        scan_reads(item.op, &mut read_before, &mut tt_before);
    }
    hoist.sort_unstable();
    let mut out = Vec::with_capacity(hoist.len());
    for at in hoist.into_iter().rev() {
        out.push(body.remove(at));
    }
    out.reverse();
    out
}

/// Collect every configuration state an op may read, and count the Tensix ops
/// that are neither configuration writes nor transparent to configuration.
fn scan_reads(op: &Op, states: &mut HashSet<State>, tt: &mut usize) {
    if write_state(op).is_none() && !transparent(op) {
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
        if reads_state(op, state) {
            states.insert(state);
        }
    }
    for unit in 0..2u8 {
        for state in [State::Adcx(unit), State::UnpackCfg(unit)] {
            if reads_state(op, state) {
                states.insert(state);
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

/// Hoist the loop-invariant config prefixes of every core's loops.
///
/// The three compute roles and the two movers each have their own stream; a
/// move puts the op before the loop's open sequence on the same core, so every
/// op that does not move keeps its position and no other core's stream is
/// touched.
impl Kernel {
    pub fn licm(&mut self) -> Result<(), ttStatus> {
        hoist_pack_config(self);
        let original = self.snapshot();
        let ids: Vec<OpId> = self.ops_with_kind().map(|(id, _, _)| id).collect();

        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            let pairs: &[(u8, u8)] = match core {
                Core::Reader | Core::Writer => &crate::lower::MOVER_PAIRS,
                Core::Unpack | Core::Math | Core::Pack => &crate::lower::COMPUTE_PAIRS,
            };
            let mut stream: Vec<(OpId, Op)> = Vec::new();
            for (at, (c, op)) in original.iter().enumerate() {
                if *c == core && !matches!(op, Op::Semset { .. }) {
                    stream.push((ids[at], op.clone()));
                }
            }
            if stream.is_empty() {
                continue;
            }
            let mut index_of: HashMap<OpId, usize> = HashMap::new();
            for (i, (id, _)) in stream.iter().enumerate() {
                index_of.insert(*id, i);
            }
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (i, (_, op)) in stream.iter().enumerate() {
                if let Op::VirtJal { target, .. } = *op {
                    if let Some(&top) = index_of.get(&target) {
                        if top < i {
                            spans.push((top, i));
                        }
                    }
                }
            }
            // Innermost loops first: an inner hoist can then be seen by the
            // enclosing loop's own prefix on a later scan.
            let mut ordered = spans.clone();
            ordered.sort_unstable_by_key(|(top, _)| std::cmp::Reverse(*top));
            for &(top, back) in &ordered {
                if back >= 3 && matches!(stream[back - 3].1, Op::Incrwc { src_a: 0, src_b: 0, dst: 2 }) {
                    continue;
                }
                let v = top.saturating_sub(2);
                if v >= stream.len() || !matches!(stream[v].1, Op::VirtBne { .. }) || back < 2 {
                    continue;
                }
                let depth = spans.iter().filter(|(t, b)| *t < top && top <= *b).count();
                let Some(&(index, limit)) = pairs.get(depth) else {
                    continue;
                };
                let is_const = v >= 2
                    && matches!(&stream[v - 2].1, Op::Li { reg, .. } if *reg == index)
                    && matches!(&stream[v - 1].1, Op::Li { reg, .. } if *reg == limit);
                if !is_const {
                    continue;
                }
                let count = match &stream[v - 1].1 {
                    Op::Li { value, .. } => *value,
                    _ => 0,
                };
                if count == 0 {
                    continue;
                }
                let open_start = v - 2;
                let close_start = back - 2;
                if top + 1 >= close_start {
                    continue;
                }
                let body_slice = &stream[top + 1..close_start];
                // A nested loop or conditional would need its own structural
                // boundary; skip this level and let the inner loop hoist its
                // own prefix.
                if body_slice.iter().any(|(_, op)| {
                    matches!(
                        op,
                        Op::VirtBne { .. }
                            | Op::VirtBgeu { .. }
                            | Op::VirtJal { .. }
                            | Op::Bne { .. }
                            | Op::Beq { .. }
                            | Op::Bltu { .. }
                            | Op::Bgeu { .. }
                            | Op::Jal { .. }
                            | Op::Lui { .. }
                    )
                }) {
                    continue;
                }
                let mut body: Vec<Item> = body_slice.iter().enumerate().map(|(k, (_, op))| Item { at: top + 1 + k, op }).collect();
                let hoisted = take_prefix(&mut body, Some((index, limit)));
                if hoisted.is_empty() {
                    continue;
                }
                let anchor = stream[open_start].0;
                for item in hoisted {
                    let id = stream[item.at].0;
                    self.move_op_before(id, anchor);
                }
            }
        }
        Ok(())
    }
}

/// tt-metal programs the packer's config once, at init, and the per-tile body
/// carries only the destination and the address: `pack_init` runs before the
/// loop and `_llk_pack_` reconfigures the per-tile state (`llk_pack.h`).
///
/// The lowering emits `SetPackConfig` where the store is, i.e. behind the
/// pack's wait, and once per output tile. Every repeat of the same config is
/// dropped here (a config is write-only state and only another config changes
/// it), and when one config is all the program uses it moves to just before the
/// pack's first blocking op: the packer is then configured while math still
/// owns `DstId`, instead of after the wait.
pub(super) fn hoist_pack_config(m: &mut Kernel) {
    let ids: Vec<OpId> = m.ops_with_kind().map(|(id, _, _)| id).collect();
    let mut current: Option<(DType, PackMask, bool)> = None;
    let mut kept: Vec<OpId> = Vec::new();
    for &id in &ids {
        if m.ops[id].kind == OpKind::Pack {
            if let Op::SetPackConfig { dtype, mask, l1_acc } = m.ops[id].op {
                let key = (dtype, mask, l1_acc);
                if current == Some(key) {
                    m.unlink_op(id);
                    continue;
                }
                current = Some(key);
                kept.push(id);
            }
        }
    }
    if kept.len() == 1 {
        let src = kept[0];
        let before = ids.iter().take_while(|&&id| id != src).copied().find(|&id| {
            m.ops[id].kind == OpKind::Pack
                && matches!(
                    m.ops[id].op,
                    Op::SemWait { .. } | Op::SemWaitNoGet { .. } | Op::SemWaitFree { .. } | Op::CbWait { .. } | Op::CbReserve { .. } | Op::WaitPacker
                )
        });
        if let Some(target) = before {
            m.move_op_before(src, target);
        }
    }
}

// Helper functions for peephole pass (extracted from 4a6c implementation)

pub(crate) fn reg_reads(op: &Op, out: &mut Vec<u8>) {
    match op {
        Op::SemPollBelow { bound, .. } | Op::SemWait { before: bound, .. } | Op::SemWaitNoGet { before: bound, .. } => out.push(*bound),
        Op::Sw { value, base, .. } => out.extend([*value, *base]),
        Op::Bne { a, b, .. } | Op::Beq { a, b, .. } | Op::Bltu { a, b, .. } | Op::Bgeu { a, b, .. } | Op::VirtBne { a, b, .. } | Op::VirtBgeu { a, b, .. } => {
            out.extend([*a, *b])
        }
        Op::NiuReadsFlushed { issued, .. } => out.push(*issued),
        Op::NiuWritesFlushed { issued, .. } => out.push(*issued),
        Op::Increment { reg } => out.push(*reg),
        Op::RoccPoll { .. } => {}
        Op::Addi { s, .. } => out.push(*s),
        Op::CmdbufWrReg { value, .. } => out.push(*value),
        Op::L1PollNonZero { base, .. } => out.push(*base),
        Op::L1PollBelow { base, bound, .. } => out.extend([*base, *bound]),
        Op::Lw { base, .. } => out.push(*base),
        Op::IArith { a, b, .. } => out.extend([*a, *b]),
        Op::SetDmaReg { value, .. } => out.push(*value),
        Op::QuasarUnpackBase { extra: Some(r), .. } | Op::QuasarPackBase { extra: Some(r), .. } => out.push(*r),
        _ => {}
    }
}

pub(crate) fn subst_reads(op: &Op, from: u8, to: u8) -> Option<Op> {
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
        Op::Beq { a, b, imm } => Op::Beq { a: sub(a), b: sub(b), imm },
        Op::Bltu { a, b, imm } => Op::Bltu { a: sub(a), b: sub(b), imm },
        Op::Bgeu { a, b, imm } => Op::Bgeu { a: sub(a), b: sub(b), imm },
        Op::VirtBne { a, b, target } => Op::VirtBne { a: sub(a), b: sub(b), target },
        Op::VirtBgeu { a, b, target } => Op::VirtBgeu { a: sub(a), b: sub(b), target },
        Op::NiuReadsFlushed { received, issued } => Op::NiuReadsFlushed { received, issued: sub(issued) },
        Op::NiuWritesFlushed { acked, issued, outstanding } => Op::NiuWritesFlushed { acked, issued: sub(issued), outstanding },
        Op::Addi { d, s, imm } => Op::Addi { d, s: sub(s), imm },
        Op::CmdbufWrReg { buffer, register, value } => Op::CmdbufWrReg { buffer, register, value: sub(value) },
        Op::L1PollNonZero { base, reg, .. } => Op::L1PollNonZero { base: sub(base), reg },
        Op::L1PollBelow { base, reg, bound, .. } => Op::L1PollBelow { base: sub(base), reg, bound: sub(bound) },
        Op::Lw { reg, base, at } => Op::Lw { reg, base: sub(base), at },
        Op::IArith { op, d, a, b } => Op::IArith { op, d, a: sub(a), b: sub(b) },
        Op::SetDmaReg { value, target, high } => Op::SetDmaReg { value: sub(value), target, high },
        Op::QuasarUnpackBase { cb, unit, offset, extra } => Op::QuasarUnpackBase { cb, unit, offset, extra: extra.map(sub) },
        Op::QuasarPackBase { cb, offset, extra } => Op::QuasarPackBase { cb, offset, extra: extra.map(sub) },
        _ => return None,
    })
}
