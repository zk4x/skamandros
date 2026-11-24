// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Loop-invariant code motion over the machine IR.
//!
//! The machine program is one flat list, and every op carries the core it runs
//! on. Traversal is therefore per core: a hoist moves an op inside its own
//! core's stream and never touches another core's orders. The loops are
//! [`MirOp::Loop`]/[`MirOp::EndLoop`] and [`MirOp::LoopReg`]/[`MirOp::EndLoop`];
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
//! cb hand-offs, NoC requests and polls, L1/DRAM stores, and every op that
//! writes a `Dst` or a lane register. Anything not in the whitelist is left in
//! place; a missed hoist is free.

use std::collections::{HashMap, HashSet};

use crate::mir::{Core, MachineKernel, MirOp};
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
    PackBase,
    UnpackBase(u8),
    UnpackDst,
}

/// The one predicate: what a hoistable op writes, or `None` for every op that
/// stays where it is.
///
/// The arms are the predicate's whole list. An op that gains a new config
/// register (a new `MirOp` variant) is not hoistable until it is added here —
/// by omission, never by a wildcard that guesses.
fn write_state(op: &MirOp) -> Option<State> {
    match *op {
        MirOp::ThreadWord { addr, .. } => Some(State::ThreadCfg(addr)),
        MirOp::Setadczw { .. } => Some(State::Adczw),
        MirOp::Setadcx { unit, .. } => Some(State::Adcx(unit)),
        MirOp::UnpackConfig { unit, .. } => Some(State::UnpackCfg(unit)),
        MirOp::AluAccCtrl { .. } => Some(State::AluAccCtrl),
        MirOp::SrcAFormat { .. } => Some(State::SrcAFormat),
        MirOp::SetPackConfig { .. } => Some(State::PackCfg),
        MirOp::SetPackOffset { .. } => Some(State::PackOffset),
        MirOp::Setdst { .. } => Some(State::UnpackDst),
        // A run-time page index is a scalar register read. The op is only
        // invariant when the index is a constant page, so the `extra` form is
        // not on the list.
        MirOp::SetUnpackBase {
            unit, extra: None, ..
        } => Some(State::UnpackBase(unit)),
        MirOp::SetPackBase { extra: None, .. } => Some(State::PackBase),
        _ => None,
    }
}

/// One op with its position in its core's stream, so a move can name both the
/// op and the loop marker it moves before.
#[derive(Clone, Copy)]
struct Item {
    at: usize,
    op: MirOp,
}

/// A core's stream, parsed into the blocks the passes have to respect.
enum Node {
    Op(Item),
    Loop { marker: Item, body: Vec<Node> },
    If { marker: Item, body: Vec<Node> },
    Repeat { marker: Item, body: Vec<Node> },
}

struct Parser<'a> {
    seq: &'a [MirOp],
    at: usize,
}

impl Parser<'_> {
    /// Parse one block. A closing marker is left for the caller: a `Loop`'s
    /// `EndLoop` and an `IfNonZero`'s `EndIf` are consumed by their own arm.
    fn block(&mut self) -> Result<Vec<Node>, ttStatus> {
        let mut nodes = Vec::new();
        while self.at < self.seq.len() {
            let op = self.seq[self.at];
            match op {
                MirOp::EndLoop | MirOp::EndIf => break,
                MirOp::Loop { .. } | MirOp::LoopReg { .. } => {
                    let marker = Item { at: self.at, op };
                    self.at += 1;
                    let body = self.block()?;
                    if !matches!(self.seq.get(self.at), Some(MirOp::EndLoop)) {
                        return Err(crate::status::internal_bug(
                            "licm: a loop has no matching endloop",
                        ));
                    }
                    self.at += 1;
                    nodes.push(Node::Loop { marker, body });
                }
                MirOp::IfNonZero { .. } => {
                    let marker = Item { at: self.at, op };
                    self.at += 1;
                    let body = self.block()?;
                    if !matches!(self.seq.get(self.at), Some(MirOp::EndIf)) {
                        return Err(crate::status::internal_bug(
                            "licm: an if has no matching endif",
                        ));
                    }
                    self.at += 1;
                    nodes.push(Node::If { marker, body });
                }
                MirOp::Repeat { len, .. } => {
                    let marker = Item { at: self.at, op };
                    self.at += 1;
                    let mut body = Vec::with_capacity(usize::from(len));
                    for _ in 0..len {
                        let Some(op) = self.seq.get(self.at).copied() else {
                            return Err(crate::status::internal_bug(
                                "licm: a repeat runs past its core's stream",
                            ));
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
fn count_writes(nodes: &[Node], counts: &mut HashMap<State, usize>) {
    for node in nodes {
        match node {
            Node::Op(item) => {
                if let Some(state) = write_state(&item.op) {
                    *counts.entry(state).or_default() += 1;
                }
            }
            Node::Loop { body, .. } | Node::If { body, .. } | Node::Repeat { body, .. } => {
                count_writes(body, counts);
            }
        }
    }
}

/// Take the leading run of invariant config writes out of a loop body.
fn take_prefix(body: &mut Vec<Node>) -> Vec<Item> {
    let mut counts = HashMap::new();
    count_writes(body, &mut counts);
    let mut out = Vec::new();
    loop {
        let Some(Node::Op(item)) = body.first() else {
            break;
        };
        let item = *item;
        let Some(state) = write_state(&item.op) else {
            break;
        };
        if counts.get(&state).copied().unwrap_or(0) != 1 {
            break;
        }
        body.remove(0);
        out.push(item);
    }
    out
}

/// Rewrite every block bottom-up: an inner loop's hoists land at its parent's
/// top level first, so the parent sees them when it takes its own prefix.
fn rewrite(nodes: &mut Vec<Node>, moves: &mut HashMap<usize, usize>) {
    let mut at = 0;
    while at < nodes.len() {
        let mut hoisted = Vec::new();
        match &mut nodes[at] {
            Node::Loop { marker, body } => {
                rewrite(body, moves);
                // A zero-trip loop runs no body, and a register count may be
                // zero: hoisting out of either would run the body's writes when
                // the program does not. Only a literal, non-zero count hoists.
                if matches!(marker.op, MirOp::Loop { count } if count >= 1) {
                    hoisted = take_prefix(body);
                    for item in &hoisted {
                        // The outermost anchor is the one that matters when an
                        // inner hoist is hoisted again by its parent; the later
                        // write to the map is the enclosing loop.
                        moves.insert(item.at, marker.at);
                    }
                }
            }
            Node::If { body, .. } | Node::Repeat { body, .. } => rewrite(body, moves),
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
fn collect_items(nodes: &[Node], out: &mut Vec<Item>) {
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
pub(crate) fn licm(m: &mut MachineKernel) -> Result<(), ttStatus> {
    let original = m.ops.clone();
    let mut inserts: HashMap<usize, Vec<(Core, MirOp)>> = HashMap::new();
    let mut moved: HashSet<usize> = HashSet::new();

    for core in [
        Core::Reader,
        Core::Unpack,
        Core::Math,
        Core::Pack,
        Core::Writer,
    ] {
        // `Semset` is a table entry, not an instruction and not part of a
        // role's stream (`MachineKernel::stream` filters it), so it keeps its
        // place.
        let positions: Vec<usize> = original
            .iter()
            .enumerate()
            .filter(|(_, (c, op))| *c == core && !matches!(op, MirOp::Semset { .. }))
            .map(|(at, _)| at)
            .collect();
        if positions.is_empty() {
            continue;
        }
        let seq: Vec<MirOp> = positions.iter().map(|&at| original[at].1).collect();
        let mut parser = Parser { seq: &seq, at: 0 };
        let mut tree = parser.block()?;
        if parser.at != seq.len() {
            return Err(crate::status::internal_bug(
                "licm: a core's stream ends on a closing marker",
            ));
        }
        let mut moves = HashMap::new();
        rewrite(&mut tree, &mut moves);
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
            inserts.entry(anchor).or_default().push((core, item.op));
            moved.insert(global);
        }
    }

    if moved.is_empty() {
        return Ok(());
    }
    let mut out = Vec::with_capacity(original.len());
    for (at, entry) in original.iter().enumerate() {
        if let Some(hoisted) = inserts.get(&at) {
            out.extend(hoisted.iter().copied());
        }
        if moved.contains(&at) {
            continue;
        }
        out.push(*entry);
    }
    m.ops = out;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(addr: u16) -> MirOp {
        MirOp::ThreadWord { addr, value: 7 }
    }

    fn kernel(ops: Vec<(Core, MirOp)>) -> MachineKernel {
        MachineKernel {
            ops,
            ..MachineKernel::default()
        }
    }

    fn thread_words(m: &MachineKernel) -> Vec<usize> {
        m.ops
            .iter()
            .enumerate()
            .filter(|(_, (_, op))| matches!(op, MirOp::ThreadWord { .. }))
            .map(|(at, _)| at)
            .collect()
    }

    /// A literal count of one does run, so its prefix hoists.
    #[test]
    fn a_one_trip_loop_hoists_its_config() {
        let mut m = kernel(vec![
            (Core::Math, MirOp::Loop { count: 1 }),
            (Core::Math, config(12)),
            (Core::Math, MirOp::EndLoop),
        ]);
        licm(&mut m).expect("the stream is balanced");
        assert_eq!(m.ops[0].1, config(12), "the config is before the loop");
        assert_eq!(m.ops[1].1, MirOp::Loop { count: 1 });
        assert_eq!(m.ops[2].1, MirOp::EndLoop);
    }

    /// A zero-trip loop is a conditional that runs nothing: its body must not
    /// execute when the loop does not.
    #[test]
    fn a_zero_trip_loop_keeps_its_config() {
        let mut m = kernel(vec![
            (Core::Math, MirOp::Loop { count: 0 }),
            (Core::Math, config(12)),
            (Core::Math, MirOp::EndLoop),
        ]);
        licm(&mut m).expect("the stream is balanced");
        assert_eq!(thread_words(&m), vec![1], "the config is still inside");
        assert_eq!(m.ops[0].1, MirOp::Loop { count: 0 });
    }

    /// The conditional case: a register bound is unknown at compile time and
    /// may be zero, so nothing hoists out of it.
    #[test]
    fn a_register_bound_loop_keeps_its_config() {
        let mut m = kernel(vec![
            (Core::Math, MirOp::Li { reg: 4, value: 0 }),
            (Core::Math, MirOp::LoopReg { reg: 4 }),
            (Core::Math, config(12)),
            (Core::Math, MirOp::EndLoop),
        ]);
        licm(&mut m).expect("the stream is balanced");
        assert_eq!(thread_words(&m), vec![2], "the config is still inside");
        assert_eq!(m.ops[1].1, MirOp::LoopReg { reg: 4 });
    }

    /// `Setrwc` sits in the same block as the `SETC16`s but resets state the
    /// body's own instructions advance: it must stay inside the loop.
    #[test]
    fn setrwc_stays_inside_the_loop() {
        let word = config(12);
        let mut m = kernel(vec![
            (Core::Math, MirOp::Loop { count: 4 }),
            (Core::Math, word),
            (
                Core::Math,
                MirOp::Setrwc {
                    src_a: 0,
                    src_b: 0,
                    dst: 0,
                    flip_src_a: false,
                    flip_src_b: false,
                    dst_cr: false,
                },
            ),
            (Core::Math, MirOp::EndLoop),
        ]);
        licm(&mut m).expect("the stream is balanced");
        assert_eq!(m.ops[0].1, word);
        assert_eq!(m.ops[1].1, MirOp::Loop { count: 4 });
        assert!(
            matches!(m.ops[2].1, MirOp::Setrwc { .. }),
            "the stateful reset stays in the body"
        );
    }

    /// A write that another op in the loop also writes is not invariant.
    #[test]
    fn a_rewritten_config_state_does_not_hoist() {
        let first = config(12);
        let mut m = kernel(vec![
            (Core::Math, MirOp::Loop { count: 3 }),
            (Core::Math, first),
            (Core::Math, config(12)),
            (Core::Math, MirOp::EndLoop),
        ]);
        licm(&mut m).expect("the stream is balanced");
        assert_eq!(thread_words(&m), vec![1, 2], "both stay inside");
        assert_eq!(m.ops[0].1, MirOp::Loop { count: 3 });
    }

    /// Only the role that owns the op sees the move: the other role's stream
    /// and every non-moved op keep their positions.
    #[test]
    fn a_hoist_leaves_the_other_roles_stream_alone() {
        let unpack = MirOp::Setadczw {
            u0: false,
            u1: true,
            z0: Some(1),
            z1: None,
        };
        let word = config(12);
        let mut m = kernel(vec![
            (Core::Unpack, unpack),
            (Core::Unpack, MirOp::Loop { count: 2 }),
            (Core::Unpack, MirOp::WaitMatrix),
            (Core::Unpack, MirOp::EndLoop),
            (Core::Math, MirOp::Loop { count: 2 }),
            (Core::Math, word),
            (Core::Math, MirOp::EndLoop),
        ]);
        licm(&mut m).expect("both streams are balanced");
        let unpack_ops: Vec<MirOp> = m
            .ops
            .iter()
            .filter(|(core, _)| *core == Core::Unpack)
            .map(|(_, op)| *op)
            .collect();
        assert_eq!(
            unpack_ops,
            vec![
                unpack,
                MirOp::Loop { count: 2 },
                MirOp::WaitMatrix,
                MirOp::EndLoop
            ]
        );
        // The math word moved before its own loop and nowhere near the
        // unpacker's stream.
        let math: Vec<usize> = m
            .ops
            .iter()
            .enumerate()
            .filter(|(_, (core, _))| *core == Core::Math)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(m.ops[math[0]].1, word);
        assert_eq!(m.ops[math[1]].1, MirOp::Loop { count: 2 });
    }
}
