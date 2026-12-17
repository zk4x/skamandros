// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `dce`: drop ops whose value no root needs.
//!
//! This is zyx's dead-code elimination shape: start from every root (an op
//! with a side effect or required declaration/control role), walk operands
//! backward, and unlink every op the closure never visits. Pure value ops --
//! literals, shapes, grid coordinates, casts, transposes, unary/binary
//! arithmetic, selects and non-circular loads -- are dead when unread.
//! Circular-buffer loads, accumulator writes (`matmul`, `sum`, `max`,
//! `acc_binary`, seeded loads and max/min against an accumulator), stores,
//! copies, collectives, fills, circular-buffer operations and all
//! declarations/control markers are roots.
//!
//! The pass runs on the virtual kernel before the movers and lowering.

use std::collections::HashSet;

use crate::dtype::BOp;
use crate::kernel::{Kernel, OpId};
use crate::op::Op;

impl Kernel {
    /// Unlink every op that is not transitively needed by a root op.
    pub fn dce(&mut self) {
        let mut live = HashSet::new();
        let mut work: Vec<OpId> = self.ops().filter(|(_, op)| !is_pure(self, op)).map(|(id, _)| id).collect();
        while let Some(id) = work.pop() {
            if !live.insert(id) {
                continue;
            }
            work.extend(self.at(id).parameters());
        }
        let mut at = self.head;
        while !at.is_null() {
            let next = self.ops[at].next;
            if !live.contains(&at) {
                self.unlink(at);
            }
            at = next;
        }
    }
}

/// Whether `op` has no effect and can be dropped when no live op reads it.
fn is_pure(k: &Kernel, op: &Op) -> bool {
    match op {
        Op::Const { .. }
        | Op::Shape(_)
        | Op::GridCoord { .. }
        | Op::Cast { .. }
        | Op::Bitcast { .. }
        | Op::Transpose { .. }
        | Op::Unary { .. }
        | Op::Select { .. } => true,
        Op::Binary { op, a, b } => !matches!(op, BOp::Max | BOp::Min) || (!k.is_acc(*a) && !k.is_acc(*b)),
        Op::Load { buffer, into, .. } => into.is_none() && !matches!(k.at(*buffer), Op::CbId { .. }),
        Op::CbId { .. } | Op::Acc { .. } => true,
        _ => false,
    }
}
