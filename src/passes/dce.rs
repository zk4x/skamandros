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
//! On the machine IR the same rule runs per straight-line run: a pure scalar op
//! whose destination register is not live after it is unlinked. Ops are
//! classified by `algebraics`' read/write masks.

use std::collections::HashSet;

use crate::dtype::BOp;
use crate::kernel::{Core, Kernel, OpId};
use crate::op::Op;
use crate::passes::algebraics::{branch_targets, edit_core, is_pure_scalar, rbit, reads_mask, reg_write, writes_mask};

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

    /// Drop pure scalar writes whose destination is overwritten before any
    /// read in the same straight run, then repair raw forward branches.
    pub fn machine_dce(&mut self) -> Result<(), crate::status::ttStatus> {
        let targeted = branch_targets(self);
        let fence = std::env::var_os("SKAM_NO_FENCE").is_none();
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            edit_core(self, core, &targeted, fence, &mut dce_run)?;
        }
        Ok(())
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

/// Backward local DCE over one straight run.
fn dce_run(run: &mut Vec<(OpId, Op)>) {
    let mut live = u32::MAX;
    let mut write = run.len();
    for read in (0..run.len()).rev() {
        let op = &run[read].1;
        if is_pure_scalar(op) {
            if let Some(dest) = reg_write(op) {
                if dest != crate::riscv::reg::ZERO && (live & rbit(dest)) == 0 {
                    continue;
                }
            }
        }
        live = (live & !writes_mask(op)) | reads_mask(op);
        write -= 1;
        if write != read {
            run.swap(write, read);
        }
    }
    if write > 0 {
        run.rotate_left(write);
        run.truncate(run.len() - write);
    }
}
