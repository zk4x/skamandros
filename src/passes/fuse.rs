// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

use crate::kernel::{Core, Kernel, Op};

/// Collapse every run of identical consecutive row triples into one body plus a
/// [`Op::Repeat`].
///
/// A triple is fused with the next when the instructions are identical and both
/// `DstId` rows advance by exactly one, so the body is the row-0 form and the
/// repeat walks the rest.
impl Kernel {
    pub fn fuse(&mut self) {
        let entries: Vec<(Core, Op)> = self.snapshot();
        let mut fused: Vec<(Core, Op)> = Vec::with_capacity(entries.len());
        // The semaphore inits are not instructions and have no stream; they stay at
        // the front, which is where `reg_sync` put them.
        fused.extend(entries.iter().filter(|(_, op)| matches!(op, Op::Semset { .. })).cloned());
        // The movers' segments are not row bodies: they stay as they are, on their
        // own two cores.
        for role in [Core::Reader, Core::Writer] {
            fused.extend(entries.iter().filter(|(core, _)| *core == role).cloned());
        }
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            let ops: Vec<Op> = entries
                .iter()
                .filter(|(core, op)| *core == role && !matches!(op, Op::Semset { .. }))
                .map(|(_, op)| op.clone())
                .collect();
            let mut out: Vec<Op> = Vec::with_capacity(ops.len());
            let mut i = 0usize;
            while i < ops.len() {
                // A body the allocator already fused is one unit: its ops must not
                // be wrapped in a second `Repeat` (the row deltas would compound).
                if let Op::Repeat { len, .. } = ops[i] {
                    let end = (i + 1 + len as usize).min(ops.len());
                    out.extend_from_slice(&ops[i..end]);
                    i = end;
                    continue;
                }
                let Some(body) = triple(&ops, i) else {
                    out.push(ops[i].clone());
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
                    out.push(Op::Repeat { len: 3, count });
                }
                out.extend_from_slice(&ops[i..i + 3]);
                i = next;
            }
            for op in out {
                fused.push((role, op));
            }
        }
        self.set_ops(fused);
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
        ) => {
            la == lb
                && ra == rb
                && ia == ib
                && *ab == *aa + 2
                && op_a == op_b
                && sa == sb
                && sra == srb
                && isa == isb
                && *sab == *saa + 2
        }
        _ => false,
    }
}
