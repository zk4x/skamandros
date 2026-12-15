// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

use crate::kernel::{IOp, Kernel, Op};

/// Replace `Mul`/`Div`/`Rem` by a constant power of two with a shift or a mask.
///
/// tt-metal's compiled Triton/LLK stream has no divide in it: the page index
/// arithmetic the KernelSpec lowerers generate (`index / rows_per_page`,
/// `index % rows_per_page`, `row % 32 / 16`) is folded by the C++ compiler into
/// `srl`, `andi` and `slli` (`cc1plus -O3`, and the cached `trisc0.elf` shows
/// `srl`/`andi`, never `div`). Our lowering emits `Li C` + `Div`/`Rem` because
/// the divisor is a value, not a literal, so the same fold belongs here, in one
/// place, over every site the movers and the unpacker share. The rewrite keeps
/// the instruction count (two ops in, two ops out) and the same registers, so
/// liveness and the pool are untouched; it only makes the second op a
/// single-cycle shift or bitwise-and instead of the core's ~20-cycle divide.
impl Kernel {
    pub fn strength_reduce(&mut self) {
        let ids: Vec<crate::kernel::OpId> = self.ops().map(|(id, _)| id).collect();
        for i in 1..ids.len() {
            let Op::Li { reg, value } = *self.at(ids[i - 1]) else {
                continue;
            };
            let Op::IArith { op, d, a, b } = *self.at(ids[i]) else {
                continue;
            };
            if b != reg {
                continue;
            }
            let (new_op, new_value) = match op {
                IOp::Mul => (IOp::Sll, value.trailing_zeros()),
                IOp::Div => (IOp::Srl, value.trailing_zeros()),
                IOp::Rem => (IOp::And, value.wrapping_sub(1)),
                _ => continue,
            };
            if !value.is_power_of_two() {
                continue;
            }
            *self.at_mut(ids[i - 1]) = Op::li(reg, new_value);
            *self.at_mut(ids[i]) = Op::i_arith(new_op, d, a, b);
        }
    }
}
