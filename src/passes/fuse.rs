// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

use crate::kernel::{Core, Kernel, Op, OpId, OpKind};

/// Collapse every run of identical consecutive row triples into one body plus a
/// [`Op::Repeat`].
///
/// A triple is fused with the next when the instructions are identical and both
/// `DstId` rows advance by exactly one, so the body is the row-0 form and the
/// repeat walks the rest.
impl Kernel {
    pub fn fuse(&mut self) {
        // Collapse each compute role's runs in place, preserving every surviving
        // op id. The inserted Repeat takes a fresh id before its body.
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            let ids: Vec<OpId> = self.ops_with_kind().filter(|(_, k, _)| *k == OpKind::from(role)).map(|(id, _, _)| id).collect();
            let ops: Vec<Op> = ids.iter().map(|&id| self.at(id).clone()).collect();
            let mut i = 0usize;
            while i < ops.len() {
                if let Op::Repeat { len, .. } = ops[i] {
                    i += 1 + len as usize;
                    continue;
                }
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
                    self.insert_op_before(ids[i], OpKind::from(role), Op::Repeat { len: 3, count });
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
