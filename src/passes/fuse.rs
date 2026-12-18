// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use crate::kernel::{Core, Kernel, Op, OpId, OpKind};
use crate::status::ttStatus;

/// Collapse every run of identical consecutive row triples into one body run by
/// a concrete counted loop.
///
/// A triple is fused with the next when the instructions are identical and both
/// `DstId` rows advance by exactly one, so the body is the row-0 form and the
/// repeat walks the rest.
impl Kernel {
    pub fn fuse(&mut self) -> Result<(), ttStatus> {
        // Collapse each compute role's runs in place, preserving every surviving
        // op id. The loop control takes fresh ids around the first triple.
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            let kind = OpKind::from(role);
            let ids: Vec<OpId> = self.ops_with_kind().filter(|(_, k, _)| *k == kind).map(|(id, _, _)| id).collect();
            let ops: Vec<Op> = ids.iter().map(|&id| self.at(id).clone()).collect();
            let index_of: BTreeMap<OpId, usize> = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (i, op) in ops.iter().enumerate() {
                if let Op::VirtJal { target, .. } = *op {
                    if let Some(&top) = index_of.get(&target) {
                        if top < i {
                            spans.push((top, i));
                        }
                    }
                }
            }
            let depth_at = |p: usize| spans.iter().filter(|(top, end)| *top <= p && p <= *end).count();
            let mut i = 0usize;
            while i < ops.len() {
                let Some(body) = triple(&ops, i) else {
                    i += 1;
                    continue;
                };
                let mut count = 1u16;
                let mut next = i + 3;
                let mut prev = body;
                while let Some(following) = triple(&ops, next) {
                    if !same_shifted(&prev, &following) {
                        break;
                    }
                    prev = following;
                    count += 1;
                    next += 3;
                }
                if count > 1 {
                    let (index, limit) = *crate::lower::COMPUTE_PAIRS.get(depth_at(i)).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
                    let zero = crate::riscv::reg::ZERO;
                    self.insert_op_before(ids[i], kind, Op::setrwc(0, 0, 0, false, false, false));
                    self.insert_op_before(ids[i], kind, Op::li(index, 0));
                    self.insert_op_before(ids[i], kind, Op::li(limit, u32::from(count)));
                    let bne = self.insert_op_before(ids[i], kind, Op::virt_bne(limit, zero, OpId::NULL));
                    let skip = self.insert_op_before(ids[i], kind, Op::virt_jal(zero, OpId::NULL));
                    let top = self.insert_op_before(ids[i], kind, Op::addi(zero, zero, 0));
                    let inc = self.insert_op_after(ids[i + 2], kind, Op::incrwc(0, 0, 2));
                    let addi = self.insert_op_after(inc, kind, Op::addi(index, index, 1));
                    let bgeu = self.insert_op_after(addi, kind, Op::virt_bgeu(index, limit, OpId::NULL));
                    let back = self.insert_op_after(bgeu, kind, Op::virt_jal(zero, OpId::NULL));
                    let end = self.insert_op_after(back, kind, Op::addi(zero, zero, 0));
                    self.insert_op_after(end, kind, Op::setrwc(0, 0, 0, false, false, false));
                    if let Op::VirtBne { target, .. } = self.at_mut(bne) {
                        *target = top;
                    }
                    if let Op::VirtJal { target, .. } = self.at_mut(skip) {
                        *target = end;
                    }
                    if let Op::VirtBgeu { target, .. } = self.at_mut(bgeu) {
                        *target = end;
                    }
                    if let Op::VirtJal { target, .. } = self.at_mut(back) {
                        *target = top;
                    }
                    for &id in &ids[i + 3..next] {
                        self.unlink_op(id);
                    }
                }
                i = next;
            }
        }
        // Group the roles in the encoder's order, preserving ids and relative
        // order inside each group.
        let mut order: Vec<OpId> = Vec::new();
        // Semset first.
        order.extend(self.ops_with_kind().filter(|(_, _, op)| matches!(op, Op::Semset { .. })).map(|(id, _, _)| id));
        for kind in [OpKind::Reader, OpKind::Writer, OpKind::Unpack, OpKind::Math, OpKind::Pack] {
            order.extend(self.ops_with_kind().filter(|(_, k, op)| *k == kind && !matches!(op, Op::Semset { .. })).map(|(id, _, _)| id));
        }
        for id in order {
            if self.tail != id {
                self.move_op_after(id, self.tail);
            }
        }
        Ok(())
    }
}

/// The three ops at `at` if they are a lane-register row body.
fn triple(ops: &[Op], at: usize) -> Option<[Op; 3]> {
    let a = ops.get(at)?.clone();
    let b = ops.get(at + 1)?.clone();
    let c = ops.get(at + 2)?.clone();
    match (&a, &b, &c) {
        (Op::Sfpload { .. }, Op::UnarySfp { .. } | Op::BinarySfp { .. }, Op::Sfpstore { .. }) => Some([a, b, c]),
        _ => None,
    }
}

/// Is `following` `body` with both `DstId` addresses two rows further on, and the
/// lane op itself identical?
fn same_shifted(body: &[Op; 3], following: &[Op; 3]) -> bool {
    match (body, following) {
        (
            [
                Op::Sfpload { lreg: la, reg: ra, at: aa, dtype: ia },
                op_a,
                Op::Sfpstore { lreg: sa, reg: sra, at: saa, dtype: isa },
            ],
            [
                Op::Sfpload { lreg: lb, reg: rb, at: ab, dtype: ib },
                op_b,
                Op::Sfpstore { lreg: sb, reg: srb, at: sab, dtype: isb },
            ],
        ) => la == lb && ra == rb && *ab == *aa + 2 && ia == ib && op_a == op_b && sa == sb && sra == srb && *sab == *saa + 2 && isa == isb,
        _ => false,
    }
}
