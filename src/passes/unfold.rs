// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `unfold`: the transcendentals written as the primitives the IR has.
//!
//! zyx does this in `tt_unfold`, on the way into its backend, so that the
//! native lowering only ever sees `add`/`sub`/`mul`, the bit ops, `Bitcast`,
//! `Cast`, comparisons and `Select`. skamandros does it itself: a caller writes
//! `log2`, `sin`, `cos`, `pow`, `div`, `reciprocal`, `sqrt`, `floor` or `trunc`
//! and this pass turns each into that primitive form, in the same arithmetic
//! zyx's bodies use.
//!
//! `exp2` is the one transcendental that stays an IR op. Its exponent assembly
//! is `SFPEXEXP`/`SFPSETEXP`, which no IR op spells, so `lower` emits it as a
//! machine body instead of it being unfolded here. `rsqrt` is the other: its
//! body is `lower`'s, and `sqrt` is the reciprocal of it.
//!
//! The pass runs on the unified IR, before `lower`: every value it creates is
//! an ordinary value, and the allocator is what turns a chain into one row
//! body.
//!
//! Nothing here is a new op: `log2`/`sin`/`cos` are `UOp`s, `pow`/`div` are
//! `BOp`s, and both are part of the program format already. A `pow` whose
//! operands are not floats is left alone, and `lower` refuses it loudly.
//!
//! The rewrite is in place: the op's own slot becomes the last op of its
//! expansion and the intermediates are inserted just before it, so every
//! consumer keeps naming the same id and the program keeps its order.

use crate::dtype::DType;
use crate::dtype::{BOp, UOp};
use crate::kernel::{Kernel, OpId, OpKind};
use crate::op::Op;
use crate::status::ttStatus;

/// Rewrite every transcendental into its primitive form, in place.
impl Kernel {
    pub fn unfold(&mut self) -> Result<(), ttStatus> {
        let mut at = self.head;
        while !at.is_null() {
            let next = self.ops[at].next;
            match *self.at(at) {
                Op::Unary { op: uop @ (UOp::Floor | UOp::Trunc | UOp::Sqrt), a } => {
                    let dtype = self.dtype(a);
                    match uop {
                        UOp::Trunc => {
                            let (pass, rt) = self.trunc_parts(at, a, dtype);
                            *self.at_mut(at) = Op::select(pass, a, rt);
                        }
                        // `floor x = trunc x` less one when `x` is negative and
                        // not integral. `trunc` already let the non-finite values
                        // through, so `x - trunc x` is zero there and the
                        // adjustment never fires.
                        UOp::Floor => {
                            let (pass, rt) = self.trunc_parts(at, a, dtype);
                            let t = self.insert_op_before(at, OpKind::Virtual, Op::select(pass, a, rt));
                            let frac = self.insert_op_before(at, OpKind::Virtual, Op::Binary { op: BOp::Sub, a, b: t });
                            let zero = self.const_at(0.0, dtype, at);
                            let down = self.insert_op_before(at, OpKind::Virtual, Op::Binary { op: BOp::Cmplt, a: frac, b: zero });
                            let one = self.const_at(1.0, dtype, at);
                            let less = self.insert_op_before(at, OpKind::Virtual, Op::Binary { op: BOp::Sub, a: t, b: one });
                            *self.at_mut(at) = Op::select(down, less, t);
                        }
                        // `sqrt x = 1/rsqrt x`: at `x = 0` the reciprocal square
                        // root is `+inf` and the reciprocal of that is `0`, at
                        // `x = +inf` it is `0` and the reciprocal is `+inf`, and a
                        // negative `x` is a `NaN` through both. Both are lane
                        // bodies in `lower`.
                        _ => {
                            let r = self.insert_op_before(at, OpKind::Virtual, Op::Unary { op: UOp::Rsqrt, a });
                            *self.at_mut(at) = Op::Unary { op: UOp::Reciprocal, a: r };
                        }
                    }
                }
                Op::Binary { op: bop @ (BOp::Pow | BOp::Div), a, b: rhs } => {
                    let float = self.dtype(a) != DType::I32 && self.dtype(rhs) != DType::I32;
                    match (bop, float) {
                        // `x^y = exp2(y log2 x)`. zyx's `unfold_pows` also folds an
                        // integer exponent by squaring and `x^0` to one; this keeps
                        // the float path only, and an integer `pow` is left for
                        // `lower` to refuse rather than silently mis-lowered here.
                        (BOp::Pow, true) => {
                            let l = self.insert_op_before(at, OpKind::Virtual, Op::Unary { op: UOp::Log2, a });
                            let p = self.insert_op_before(at, OpKind::Virtual, Op::Binary { op: BOp::Mul, a: rhs, b: l });
                            *self.at_mut(at) = Op::Unary { op: UOp::Exp2, a: p };
                        }
                        // `x / y = x * (1/y)`, the reciprocal being the lane body
                        // in `lower` (tt-metal's `_sfpu_reciprocal_`: a quadratic
                        // estimate and one Newton step per element width).
                        (BOp::Div, true) => {
                            let r = self.insert_op_before(at, OpKind::Virtual, Op::Unary { op: UOp::Reciprocal, a: rhs });
                            *self.at_mut(at) = Op::Binary { op: BOp::Mul, a, b: r };
                        }
                        // An integer `pow`/`div` stays for `lower` to refuse.
                        _ => {}
                    }
                }
                _ => {}
            }
            at = next;
        }
        Ok(())
    }

    /// The `trunc x` chain inserted before `at`: the `i32` round trip and the
    /// overflow/NaN guard, as `(pass, rt)` for the final `select(pass, x, rt)`.
    ///
    /// `trunc x`: toward zero. The IR's cast to `i32` truncates (the SFPU's
    /// `SFPCAST`), so `(f32)(i32)x` is the answer wherever the integer cast is
    /// exact. Outside that range the value is already integral, and a `NaN` is
    /// not a value to round: both pass through unchanged. `dtype` is the value's
    /// own: the constant and the `i32` round trip come back at it, so a bf16 tile
    /// only meets bf16 operands (`select` and the comparisons take one dtype),
    /// and a constant is the bf16 the lane reads.
    fn trunc_parts(&mut self, at: OpId, x: OpId, dtype: DType) -> (OpId, OpId) {
        let i = self.insert_op_before(at, OpKind::Virtual, Op::Cast { dtype: DType::I32, src: x });
        let rt = self.insert_op_before(at, OpKind::Virtual, Op::Cast { dtype, src: i });
        let abs = self.insert_op_before(at, OpKind::Virtual, Op::Unary { op: UOp::Abs, a: x });
        let big = self.const_at(2_147_483_648.0, dtype, at);
        let over = self.insert_op_before(at, OpKind::Virtual, Op::Binary { op: BOp::Cmpge, a: abs, b: big });
        let nan = self.insert_op_before(at, OpKind::Virtual, Op::Binary { op: BOp::NotEq, a: x, b: x });
        let pass = self.insert_op_before(at, OpKind::Virtual, Op::Binary { op: BOp::Or, a: over, b: nan });
        (pass, rt)
    }

    /// A constant at `dtype`, inserted before `at`: a `cast` of a constant is the
    /// conversion it names, and the lane reads the result's image (a bf16 constant
    /// is the truncation of the literal, zyx's `bf16::from_f32`).
    fn const_at(&mut self, value: f32, dtype: DType, at: OpId) -> OpId {
        let constant = self.insert_op_before(at, OpKind::Virtual, Op::const_op(DType::F32, value.to_bits()));
        if dtype == DType::F32 {
            constant
        } else {
            self.insert_op_before(at, OpKind::Virtual, Op::Cast { dtype, src: constant })
        }
    }
}
