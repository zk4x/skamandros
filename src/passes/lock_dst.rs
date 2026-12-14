// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The four `Dst` locks, placed on the virtual IR.
//!
//! The math thread and the packer share the `Dst` register file, and tt-metal
//! gives them four circular-buffer operations: `tile_regs_acquire` (math takes it back),
//! `tile_regs_commit` (math hands its section over), `tile_regs_wait` (the
//! packer waits for that section) and `tile_regs_release` (the packer hands
//! `Dst` back). They are [`Op::MathLock`], [`Op::MathUnlock`], [`Op::PackLock`]
//! and [`Op::PackUnlock`] here.
//!
//! Placement is lazy, as in zyx's `tt_lock_dst`: the math cone opens at its
//! first compute op, the packer replaces it at a store to a cb, and a cone
//! that never packs emits no lock at all (a load into `Dst` that only the math
//! thread reads needs no circular-buffer operation). A cone is the section's live range, so it
//! spans the loop bodies that write it: `MathLock` goes before the first write
//! -- for an accumulation, before the reduction loop -- and `MathUnlock` with
//! the packer's wait after the last one, which is tt-metal's
//! `tile_regs_acquire` / `tile_regs_commit` / `tile_regs_wait` /
//! `tile_regs_release` around a block
//! (`programming_examples/long_matmul/kernels/compute/compute.cpp`). A loop
//! boundary only gives `Dst` back when the packer already holds it.

use crate::kernel::{Kernel, OpId, OpKind};
use crate::op::Op;
use crate::status::ttStatus;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Unlocked,
    Pack,
}

/// Does `op` run on the math thread and write `Dst`? A `load` unpacks into
/// `Dst` on the unpack thread, a store to an accumulator writes it in place,
/// and the eltwise ops write it only when their value is a tile: every compute
/// role also carries the scalar arithmetic of the loop indices and page
/// offsets, and a scalar `mul` is not the start of a section.
fn is_math(k: &Kernel, id: OpId, op: &Op) -> bool {
    match *op {
        Op::Matmul { .. } | Op::Sum { .. } | Op::Max { .. } => true,
        Op::Store { buffer, .. } => matches!(*k.at(buffer), Op::Acc { .. }),
        Op::FillCb { .. } => true,
        Op::Cast { .. }
        | Op::Unary { .. }
        | Op::Binary { .. }
        | Op::Select { .. }
        | Op::Transpose { .. } => k.shape(id) == crate::dtype::RegShape::Tile,
        _ => false,
    }
}

/// Does `op` drain `Dst` to a cb page? That is the packer's work; the
/// reserve/push around it belong to the same cone.
fn is_pack(k: &Kernel, op: &Op) -> bool {
    match *op {
        Op::Reserve { .. } | Op::Push { .. } => true,
        Op::Store { buffer, .. } => matches!(*k.at(buffer), Op::Cb { .. }),
        Op::FillCb { .. } => true,
        _ => false,
    }
}

/// Whether a loop bound is a comparison cast to i32: a zero-or-one-trip body,
/// the program's branch. It is not a `Dst` section boundary -- both sides of a
/// branch pack the same section, exactly as tt-metal's `if (last_out)` bodies
/// do inside the k loop.
fn is_branch(k: &Kernel, bound: OpId) -> bool {
    if let Op::Cast { src, .. } = *k.at(bound) {
        return matches!(
            *k.at(src),
            Op::Binary {
                op: crate::dtype::BOp::Cmplt
                    | crate::dtype::BOp::Cmpgt
                    | crate::dtype::BOp::Cmpge
                    | crate::dtype::BOp::Eq
                    | crate::dtype::BOp::NotEq,
                ..
            }
        );
    }
    false
}

/// Insert the four locks into `k`, which must already have its cb operations.
impl Kernel {
    pub fn lock_dst(&mut self) -> Result<(), ttStatus> {
        let mut in_compute = false;
        let mut state = State::Unlocked;
        // The first math op of a cone that has not packed yet: its `MathLock` is
        // only worth inserting if a pack follows.
        let mut pending: Option<OpId> = None;
        // The loop bodies enclosing the current op, innermost last.
        let mut loops: Vec<OpId> = Vec::new();
        // Loop starts whose body packs: each iteration releases `Dst` through the
        // pack, so each iteration must take it again at the body's top. A cone that
        // opened before the loop has its `MathLock` there and would otherwise post
        // on every trip without an acquire, which takes `SEM_MATH_PACK` past its
        // one-token maximum.
        let mut relock: Vec<OpId> = Vec::new();
        // Whether a compute op has run since the last pack. A program that only
        // copies (unpack straight to pack) has none, and needs no `Dst` lock.
        let mut has_math = false;
        // `(at, op)` insertions; applied from the back so positions stay valid.
        let mut edits: Vec<(OpId, Op)> = Vec::new();
        fn close(state: &mut State, at: OpId, edits: &mut Vec<(OpId, Op)>) {
            if *state == State::Pack {
                edits.push((at, Op::PackUnlock));
            }
            *state = State::Unlocked;
        }
        for (id, op) in self.ops() {
            match *op {
                Op::EndReader => {
                    in_compute = true;
                }
                Op::EndCompute => {
                    if in_compute {
                        close(&mut state, id, &mut edits);
                    }
                    pending = None;
                    in_compute = false;
                }
                Op::VirtLoop { bound, .. } if is_branch(self, bound) => {
                    loops.push(id);
                }
                Op::VirtLoop { .. } => {
                    // A loop boundary releases `Dst` if the packer holds it, but it
                    // does not end a cone that has not packed yet: tt-metal puts
                    // `tile_regs_acquire` before the reduction loop and
                    // `tile_regs_commit` after it, so the accumulator stays the
                    // math thread's across the whole loop
                    // (`programming_examples/long_matmul/kernels/compute/compute.cpp`,
                    // `tile_regs_acquire` ... `tile_regs_commit` around the `kt`
                    // loop). Dropping the cone's start here emitted the commit and
                    // the packer's wait with no acquire, and the math thread then
                    // cleared the section while the packer was reading it.
                    if in_compute {
                        close(&mut state, id, &mut edits);
                    }
                    loops.push(id);
                }
                Op::VirtEndLoop => {
                    // A branch's `endloop` closes no section: the branch body's
                    // pack belongs to the enclosing loop's trip.
                    let branch = loops
                        .last()
                        .map(|start| match *self.at(*start) {
                            Op::VirtLoop { bound, .. } => is_branch(self, bound),
                            _ => false,
                        })
                        .unwrap_or(false);
                    if in_compute && !branch {
                        close(&mut state, id, &mut edits);
                    }
                    let Some(start) = loops.pop() else {
                        return Err(crate::status::internal_bug(
                            "lock_dst: an end-of-loop has no open loop",
                        ));
                    };
                    // A cone that started inside the body is acquired once per
                    // enclosing section, before the body, not once per iteration:
                    // the same rule as a cone that opened before it.
                    if let Some(first) = pending {
                        if first > start {
                            pending = Some(start);
                        }
                    }
                }
                _ if in_compute => {
                    if is_pack(self, op) {
                        if let Some(&start) = loops.last() {
                            if !relock.contains(&start) {
                                relock.push(start);
                            }
                        }
                        match state {
                            State::Unlocked => {
                                // A cone that has done no compute is a straight
                                // unpack -> pack copy; its page is already ordered
                                // by the cb operations, so it takes no `Dst` lock.
                                if has_math {
                                    // A cone that opened at or before a loop which
                                    // packs per trip has relocked at the loop's top
                                    // each iteration; its commit after the loop has
                                    // no acquire of its own. `SEM_MATH_PACK` is a
                                    // one-token lock: the last trip's post and this
                                    // commit both try to set it, the post saturates
                                    // away, and the packer's wait after the loop
                                    // takes the trip's token (measured:
                                    // `sum_row_of_a_nested_fold_packs_every_key`,
                                    // `Pack: SemWaitNoGet sem6`, math finished, the
                                    // epilogue `cb4` never pushed). tt-metal's
                                    // `tile_regs_acquire` before `tile_regs_commit`
                                    // is the acquire that is missing here.
                                    // The commit sits outside a loop that packed
                                    // per trip: that loop's last trip released
                                    // `SEM_MATH_PACK` with its own post, and this
                                    // commit must take the lock again. The loop's
                                    // relock is inside its body; there is no
                                    // acquire out here.
                                    let commit_relock = relock.iter().any(|r| !loops.contains(r));
                                    if let Some(start) = pending.take() {
                                        edits.push((start, Op::MathLock));
                                    }
                                    // A pack inside a zero-or-one-trip body: the
                                    // commit and the packer's wait belong to the
                                    // whole trip, before the branch, exactly as
                                    // tt-metal's `tile_regs_commit` precedes its
                                    // `if (last_out)` / partial-pack split. Placed
                                    // at the store they would run only when the
                                    // branch is taken, and math's `tile_regs_acquire`
                                    // on the other trips would wait for a commit
                                    // that never came (measured: the card wedge --
                                    // `SemWait sem1` in math, the post only in the
                                    // last_out body).
                                    let anchor = loops
                                        .iter()
                                        .copied()
                                        .find(|start| match *self.at(*start) {
                                            Op::VirtLoop { bound, .. } => is_branch(self, bound),
                                            _ => false,
                                        })
                                        .unwrap_or(id);
                                    if commit_relock {
                                        edits.push((anchor, Op::MathLock));
                                    }
                                    // The math thread commits the section the pack
                                    // reads, even when the last writer was a loop
                                    // that ended before this store.
                                    edits.push((anchor, Op::MathUnlock));
                                    edits.push((anchor, Op::PackLock));
                                    state = State::Pack;
                                    has_math = false;
                                }
                            }
                            State::Pack => {}
                        }
                    } else if is_math(self, id, op) {
                        has_math = true;
                        match state {
                            // The get is the packer's release: `Dst` is ours again.
                            // A lock is only worth taking if this cone packs.
                            State::Pack => {
                                edits.push((id, Op::PackUnlock));
                                state = State::Unlocked;
                                pending = Some(id);
                            }
                            State::Unlocked => {
                                if pending.is_none() {
                                    pending = Some(id);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // A loop that packs inside its body gives `Dst` back every iteration, so it
        // must take it again at the top of every iteration. Without this a cone
        // opened before the loop posts once per trip while the packer's get is the
        // only release, and the one-token `SEM_MATH_PACK` overflows (ttsim:
        // `tensix_sempost: sem=1 sem_max=1`; the card saturates and then the
        // circular-buffer operation no longer orders anything). The take goes *inside* the body: a
        // lock before the `Loop` runs once, not once per trip.
        // Inserting from the back means a `MathLock` before `pending` and a
        // `MathUnlock` before the pack are both applied after later edits, so the
        // relative order at one position is the order in `edits` reversed. Push
        // each position's ops so the program order survives the reversal.
        edits.sort_by(|a, b| a.0.cmp(&b.0));
        for (at, op) in edits {
            self.insert_before(at, OpKind::Virtual, op);
        }
        for start in relock {
            self.insert_after(start, OpKind::Virtual, Op::MathLock);
        }
        Ok(())
    }
}
