// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The CBs the compiler owns, minted in the virtual IR.
//!
//! The datapath's page operands — a `matmul`'s two tiles, a `sum`'s operand and
//! scaler, a `max`'s operand, a transpose's source, an FPU broadcast's pair —
//! are read from L1 by the unpacker. A `load` already names a page. Anything
//! computed lives in `Dst` and has no page, so without this pass the lowering
//! invents one: it packs the value into a CB of its own and places the wait and
//! the pop by hand, after [`crate::sync_cbs`] has already run. That is a
//! circular-buffer operation no pass can see, and it is what let a page be pushed once and popped
//! twice.
//!
//! This pass mints that CB in the kernel, one page per *consumer* — a value read
//! by two ops gets two CBs, because a page is popped by the read that drains it
//! and two readers have no shared release. For each consumer it inserts:
//!
//! - `Op::Cb`, one page, the value's dtype;
//! - `Op::Store` of the value into that page, just before the consumer;
//! - `Op::Load` from that page, just before the consumer, which becomes the
//!   consumer's operand.
//!
//! Nothing else: [`crate::sync_cbs`] places the reserve/push around the store
//! and the wait/pop around the load, from those accesses, on this kernel, and
//! [`crate::lock_dst`] places the `Dst` locks around the store. That is the
//! point of the pass — after it, every CB a launch reads or writes is an
//! `Op::Cb` in the program, so every circular-buffer operation is placed by those two passes and
//! checked by `sync_cbs`' balance proof before the lowering runs.

use crate::kernel::{Kernel, OpId, OpKind};
use crate::op::Op;
use crate::status::ttStatus;

/// Mint a page per consumer for every computed page operand, in program order.
impl Kernel {
    pub fn add_cbs(&mut self) -> Result<(), ttStatus> {
        // The consumers are collected before the edit: the walk borrows the
        // kernel, and inserting ops moves the slab under it.
        let mut consumers: Vec<(OpId, OpId)> = Vec::new();
        for (id, op) in self.ops() {
            for operand in page_operands(self, op) {
                let value = owner(self, operand);
                // A `load` already has a page: its buffer's.
                if matches!(self.at(value), Op::Load { .. }) {
                    continue;
                }
                consumers.push((id, operand));
            }
        }
        if consumers.is_empty() {
            return Ok(());
        }
        // The declarations go at the head of the program, not beside their uses: a
        // page read inside a loop can have its circular-buffer operation hoisted above that loop by
        // `sync_cbs`, and a value defined inside a loop is not visible outside it.
        let zero = self.insert_before(
            self.head,
            OpKind::Virtual,
            Op::Const {
                dtype: crate::dtype::INDEX,
                bits: 0,
            },
        );
        self.names.insert(zero, "zero".to_string());
        let mut n = 0usize;
        for (consumer, operand) in consumers {
            let value = owner(self, operand);
            let dtype = self.dtype(value);
            // The page the unpacker fills is one tile: `SrcA`/`SrcB` take a tile and
            // a reduce's scaler is a page whose row 0 is the factor.
            let cb = self.insert_before(
                self.head,
                OpKind::Virtual,
                Op::Cb {
                    dtype,
                    page: [32, 32],
                    len: 1,
                },
            );
            self.names.insert(cb, format!("cb{n}"));
            // A scalar operand is a page filled with it; anything computed is
            // packed into the page. Both writes are the compiler's, so both go
            // through the same circular-buffer operation path.
            if self.is_const(value) && self.shape(value) == crate::dtype::RegShape::Scalar {
                self.insert_before(consumer, OpKind::Virtual, Op::FillCb { cb, value });
            } else {
                self.insert_before(
                    consumer,
                    OpKind::Virtual,
                    Op::Store {
                        src: value,
                        buffer: cb,
                        offset: zero,
                        shape: [32, 32],
                        add: false,
                    },
                );
            }
            let load = self.insert_before(
                consumer,
                OpKind::Virtual,
                Op::Load {
                    buffer: cb,
                    offset: zero,
                    shape: [32, 32],
                    into: None,
                },
            );
            self.names.insert(load, format!("page{n}"));
            n += 1;
            let mut replaced = false;
            for parameter in self.ops[consumer].op.parameters_mut() {
                if *parameter == operand {
                    *parameter = load;
                    replaced = true;
                    break;
                }
            }
            if !replaced {
                eprintln!("libskamandros: consumer {consumer} does not name {operand}");
                return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
            }
        }
        Ok(())
    }
}

/// The values one op reads from an L1 page because its `Src` banks are filled
/// by the unpacker: a `matmul`'s two operands, a reduce's operand and scaler,
/// and the two operands of an FPU broadcast.
fn page_operands(k: &Kernel, op: &Op) -> Vec<OpId> {
    if let Some((tile, narrow)) = crate::dtype::broadcast_pair(k, op) {
        return vec![tile, narrow];
    }
    match *op {
        Op::Matmul { a, b, .. } => vec![a, b],
        Op::Sum { x, s, .. } => vec![x, s],
        Op::Max { x, s, .. } => vec![x, s],
        Op::Transpose { src } => vec![src],
        _ => Vec::new(),
    }
}

/// The value a bitcast chain ends at: a bitcast has no home of its own.
fn owner(k: &Kernel, value: OpId) -> OpId {
    let mut at = value;
    while let Op::Bitcast { src, .. } = *k.at(at) {
        at = src;
    }
    at
}
