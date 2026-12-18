// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

use crate::kernel::{Kernel, OpKind};
use crate::status::ttStatus;

/// Fuse a loop whose body is one copy of a run of consecutive pages into one
/// copy of the whole run.
///
/// The reader's k-tile loop is `loop n { copy 32,32 %page [p+i] = %param [q+i] }`
/// on both sides: `i` is the tile index, and the movers resolve both offsets as
/// *page* indices with the unit's byte count as the request's length, so the
/// `n` one-page requests are the same bytes as one request of `n` pages at the
/// same address. tt-metal's reader issues one `noc_async_read` per tile
/// (`reader_bmm_tile_layout_in0_sender_padding.cpp:275-310`); the request count
/// is what costs on this row, and this is the one place the compiler can fold
/// it without changing the program.
///
/// The rewrite keeps the loop (count 1) so the induction's first value is still
/// the base address: the body then runs once with `i = 0`.
impl Kernel {
    /// Coalesce copy loops.
    pub fn coalesce_copy_loops(&mut self) -> Result<(), ttStatus> {
        coalesce_copy_loops_of(self)
    }
}

fn coalesce_copy_loops_of(k: &mut crate::kernel::Kernel) -> Result<(), ttStatus> {
    use crate::dtype::BOp;
    use crate::dtype::{DType, Dim};
    use crate::kernel::OpId;
    use crate::op::Op;
    let adds_var = |k: &crate::kernel::Kernel, offset: OpId, var: OpId| matches!(*k.at(offset), Op::Binary { op: BOp::Add, a, b } if (a == var) != (b == var));
    let mut at = k.head;
    while !at.is_null() {
        let next = k.ops[at].next;
        if let Op::VirtLoop { bound, unroll: false } = *k.at(at)
            && let Some(count) = k.const_i32(bound).filter(|&n| n >= 2).and_then(|n| u32::try_from(n).ok())
        {
            let copy_id = k.ops[at].next;
            if copy_id.is_null() {
                at = next;
                continue;
            }
            let Op::Copy { dst, src, dst_offset, src_offset, shape, ref span } = *k.at(copy_id) else {
                at = next;
                continue;
            };
            let end_id = k.ops[copy_id].next;
            if end_id.is_null() || !matches!(k.at(end_id), Op::VirtEndLoop) {
                at = next;
                continue;
            }
            let span = span.clone();
            if !adds_var(k, src_offset, at) || !adds_var(k, dst_offset, at) {
                at = next;
                continue;
            }
            let Some(wide) = Dim::from(shape[1]).checked_mul(Dim::from(count)) else {
                at = next;
                continue;
            };
            let one = k.push_id(OpKind::Virtual, Op::const_op(DType::I32, 1));
            *k.at_mut(at) = Op::virt_loop(one, false);
            *k.at_mut(copy_id) = Op::copy(dst, src, dst_offset, src_offset, [shape[0], wide], span);
        }
        at = next;
    }
    Ok(())
}
