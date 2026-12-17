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

use crate::dtype::DType;
use crate::kernel::{Core, Kernel, Op, PackMask};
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

/// A core's stream, parsed into the blocks the passes have to respect.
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
        Op::Li { reg, .. } | Op::LoadArg { reg, .. } | Op::Lw { reg, .. } | Op::Increment { reg } | Op::LoadCoord { reg, .. } => Some(*reg),
        Op::Addi { d, .. } | Op::IArith { d, .. } | Op::Cmov { d, .. } => Some(*d),
        _ => None,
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

fn take_prefix<'a>(body: &mut Vec<Node<'a>>, counter: Option<(u8, u8)>) -> Vec<Item<'a>> {
    let mut counts = HashMap::new();
    count_writes(body, &mut counts);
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

/// Rewrite every block bottom-up: an inner loop's hoists land at its parent's
/// top level first, so the parent sees them when it takes its own prefix.
///
/// `pairs` is the core's loop-counter table (the movers count in
/// [`MOVER_PAIRS`](crate::lower::MOVER_PAIRS), the compute roles in
/// [`COMPUTE_PAIRS`](crate::lower::COMPUTE_PAIRS)) and `depth` the
/// number of encoder loops already open around `nodes`: a `Loop`/`LoopReg`
/// marker or a `Repeat` opens one ([`open_loop`](crate::passes::encode) and
/// the `Repeat` arm both call it), an `IfNonZero` does not. The loop being
/// scanned hoists with its own pair, `pairs[depth]`.
fn rewrite(nodes: &mut Vec<Node>, moves: &mut HashMap<usize, usize>, pairs: &[(u8, u8)], depth: usize) {
    let mut at = 0;
    while at < nodes.len() {
        let mut hoisted = Vec::new();
        match &mut nodes[at] {
            Node::Loop { marker, body } => {
                rewrite(body, moves, pairs, depth + 1);
                // A zero-trip loop runs no body, and a register count may be
                // zero: hoisting out of either would run the body's writes when
                // the program does not. Only a literal, non-zero count hoists.
                if matches!(*marker.op, Op::Loop { count } if count >= 1) {
                    hoisted = take_prefix(body, pairs.get(depth).copied());
                    for item in &hoisted {
                        // The outermost anchor is the one that matters when an
                        // inner hoist is hoisted again by its parent; the later
                        // write to the map is the enclosing loop.
                        moves.insert(item.at, marker.at);
                    }
                }
            }
            Node::If { body, .. } => rewrite(body, moves, pairs, depth),
            // A `Repeat` encodes as a RISC-V loop around its body (the replay
            // counter is the pair at this depth), so its body sits one level
            // deeper; it is never itself hoisted from.
            Node::Repeat { body, .. } => rewrite(body, moves, pairs, depth + 1),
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
impl Kernel {
    pub fn licm(&mut self) -> Result<(), ttStatus> {
        hoist_pack_config(self);
        let original = self.snapshot();
        let mut inserts: HashMap<usize, Vec<(Core, Op)>> = HashMap::new();
        let mut moved: HashSet<usize> = HashSet::new();

        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            // The encoder's counter table per role: the movers count in
            // `MOVER_PAIRS` (`encode_mover`), the compute roles in
            // `COMPUTE_PAIRS` (`encode_unpack`/`encode_math`/`encode_pack`).
            let pairs: &[(u8, u8)] = match core {
                Core::Reader | Core::Writer => &crate::lower::MOVER_PAIRS,
                Core::Unpack | Core::Math | Core::Pack => &crate::lower::COMPUTE_PAIRS,
            };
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
            rewrite(&mut tree, &mut moves, pairs, 0);
            if moves.is_empty() {
                continue;
            }
            let mut items = Vec::with_capacity(seq.len());
            collect_items(&tree, &mut items);
            for item in items {
                let Some(&anchor) = moves.get(&item.at) else {
                    continue;
                };
                let global = positions[item.at];
                let anchor = positions[anchor];
                inserts.entry(anchor).or_default().push((core, item.op.clone()));
                moved.insert(global);
            }
        }

        if moved.is_empty() {
            return Ok(());
        }
        let mut out = Vec::with_capacity(original.len());
        for (at, entry) in original.iter().enumerate() {
            if let Some(hoisted) = inserts.get(&at) {
                out.extend(hoisted.iter().cloned());
            }
            if moved.contains(&at) {
                continue;
            }
            out.push(entry.clone());
        }
        self.set_ops(out);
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
    let mut current: Option<(DType, PackMask, bool)> = None;
    let mut kept = 0usize;
    let mut ops = Vec::with_capacity(m.len());
    for (core, op) in m.take_ops() {
        if core == Core::Pack {
            if let Op::SetPackConfig { dtype, mask, l1_acc } = op {
                let key = (dtype, mask, l1_acc);
                if current == Some(key) {
                    continue;
                }
                current = Some(key);
                kept += 1;
            }
        }
        ops.push((core, op));
    }
    if kept == 1 {
        let src = ops.iter().position(|(core, op)| *core == Core::Pack && matches!(op, Op::SetPackConfig { .. }));
        if let Some(src) = src {
            let pos = ops[..src].iter().position(|(core, op)| {
                *core == Core::Pack
                    && matches!(
                        op,
                        Op::SemWait { .. } | Op::SemWaitNoGet { .. } | Op::SemWaitFree { .. } | Op::CbWait { .. } | Op::CbReserve { .. } | Op::WaitPacker
                    )
            });
            if let Some(pos) = pos {
                let cfg = ops.remove(src);
                ops.insert(pos, cfg);
            }
        }
    }
    m.set_ops(ops);
}

// Helper functions for peephole pass (extracted from 4a6c implementation)

pub(crate) fn reg_reads(op: &Op, out: &mut Vec<u8>) {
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
