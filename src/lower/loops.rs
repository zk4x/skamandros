// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Loop lowering: virtual loops become concrete RISC-V control ops with
//! stable `OpId` branch targets, edited in place on the linked list.

use super::scalar::*;
use super::*;
use crate::riscv::reg;

/// Whether a loop bound is a comparison cast to i32: a zero-or-one-trip body,
/// the program's branch. One trip at most, so it lowers to a conditional body
/// (which the deadlock model may skip) instead of a counted loop.
pub(super) fn branch_bound(k: &Kernel, bound: OpId) -> bool {
    if let Op::Cast { src, .. } = *k.at(bound) {
        return matches!(*k.at(src), Op::Binary { op: BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq, .. });
    }
    false
}

/// Evaluate one scalar expression into `dest` as ordinary ops, without touching
/// the list yet.
#[allow(clippy::too_many_arguments)]
fn scalar_ops(
    k: &Kernel,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    value: OpId,
    dest: u8,
    pool: &[u8],
    counters: &[u8],
    plan: &Plan,
    cbs: &crate::slab::Slab<CbId, crate::kernel::Cb>,
) -> Result<Vec<Op>, ttStatus> {
    let mut ops = Vec::new();
    let mut scratch = Pool::new(pool);
    scalar_with(k, &mut ops, param, loops, value, dest, &mut scratch, counters, plan, cbs)?;
    Ok(ops)
}

/// Insert one role's straight-line prefix before `at`.
fn insert_ops(k: &mut Kernel, at: OpId, core: Core, ops: Vec<Op>) {
    for op in ops {
        k.insert_op_before(at, core, op);
    }
}

/// Append a conditional-body guard to a scratch kernel: `cond != 0` enters
/// the body, `cond == 0` jumps to the end. Returns the `jal` op to close the
/// body with [`emit_close_if`].
pub(super) fn emit_open_if(m: &mut Kernel, core: Core, cond: u8) -> OpId {
    let bne = m.push_id(core, Op::virt_bne(cond, reg::ZERO, OpId::NULL));
    let jal = m.push_id(core, Op::virt_jal(reg::ZERO, OpId::NULL));
    let top = m.push_id(core, Op::addi(reg::ZERO, reg::ZERO, 0));
    if let Op::VirtBne { target, .. } = m.at_mut(bne) {
        *target = top;
    }
    jal
}

/// Append the end anchor of a conditional body and point its `jal` at it.
pub(super) fn emit_close_if(m: &mut Kernel, core: Core, jal: OpId) {
    let end = m.push_id(core, Op::addi(reg::ZERO, reg::ZERO, 0));
    if let Op::VirtJal { target, .. } = m.at_mut(jal) {
        *target = end;
    }
}

/// Append a counted loop's open sequence to a scratch kernel; returns the
/// `(top, end)` anchors. The body is pushed between this and
/// [`emit_close_counted_loop`].
pub(super) fn emit_open_counted_loop(m: &mut Kernel, core: Core, count: u32, index: u8, limit: u8) -> (OpId, OpId) {
    m.push(core, Op::li(index, 0));
    m.push(core, Op::li(limit, count));
    let bne = m.push_id(core, Op::virt_bne(limit, reg::ZERO, OpId::NULL));
    let jal = m.push_id(core, Op::virt_jal(reg::ZERO, OpId::NULL));
    let top = m.push_id(core, Op::addi(reg::ZERO, reg::ZERO, 0));
    let end = m.push_id(core, Op::addi(reg::ZERO, reg::ZERO, 0));
    if let Op::VirtBne { target, .. } = m.at_mut(bne) {
        *target = top;
    }
    if let Op::VirtJal { target, .. } = m.at_mut(jal) {
        *target = end;
    }
    (top, end)
}

/// Append a counted loop's increment and back edge, and move the end anchor
/// after it.
pub(super) fn emit_close_counted_loop(m: &mut Kernel, core: Core, top: OpId, end: OpId, index: u8, limit: u8) {
    m.push(core, Op::addi(index, index, 1));
    m.push(core, Op::virt_bgeu(index, limit, end));
    let last = m.push_id(core, Op::virt_jal(reg::ZERO, top));
    m.move_op_after(end, last);
}

/// Insert the canonical branch pair plus the role's two anchor ops before `at`:
/// `VirtBne cond, zero, top; VirtJal zero, end; top: nop; end: nop`. The `end`
/// anchor is moved to the end of the body when the closing marker is reached.
fn open_block(k: &mut Kernel, at: OpId, core: Core, cond: u8) -> (OpId, OpId) {
    let top = k.insert_op_before(at, core, Op::addi(reg::ZERO, reg::ZERO, 0));
    let end = k.insert_op_before(at, core, Op::addi(reg::ZERO, reg::ZERO, 0));
    k.insert_op_before(top, core, Op::virt_bne(cond, reg::ZERO, top));
    k.insert_op_before(top, core, Op::virt_jal(reg::ZERO, end));
    (top, end)
}

/// The controls one loop opened on one role: the role, the body's top anchor,
/// the end anchor, and the counter pair when this is a counted loop.
pub(super) type Open = Vec<(Core, OpId, OpId, Option<(u8, u8)>)>;

pub(super) fn lower_one(
    k: &Kernel,
    m: &mut Kernel,
    a: &Analysis,
    at: OpId,
    op: &Op,
    loops: &[OpId],
    mover: Option<Core>,
    stack: &mut Vec<Open>,
) -> Result<(), ttStatus> {
    let plan = &a.plan;
    let param = &a.param;
    let cbs = &a.base.cbs;
    let value = at;
    match *op {
        Op::VirtLoop { bound, .. } => {
            let depth = loops.len();
            let is_branch = branch_bound(k, bound);
            let const_count = if is_branch { None } else { bound_const(k, bound) };
            let mut opened: Open = Vec::new();
            let roles: &[Core] = if mover.is_some() {
                match mover {
                    Some(Core::Reader) => &[Core::Reader],
                    Some(Core::Writer) => &[Core::Writer],
                    _ => unreachable!(),
                }
            } else {
                &[Core::Unpack, Core::Math, Core::Pack]
            };
            for &core in roles {
                let (pool, counters, index, limit): (&[u8], &[u8], u8, u8) = match core {
                    Core::Reader | Core::Writer => {
                        let (index, limit) = *MOVER_PAIRS.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
                        (&MOVER_POOL, &MOVER_INDEX, index, limit)
                    }
                    Core::Unpack | Core::Math | Core::Pack => {
                        let (index, limit) = *COMPUTE_PAIRS.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
                        (&SCRATCH, &COMPUTE_INDEX, index, limit)
                    }
                };
                if is_branch {
                    let prefix = scalar_ops(k, param, loops, bound, limit, pool, counters, plan, cbs)?;
                    insert_ops(m, at, core, prefix);
                    let (top, end) = open_block(m, at, core, limit);
                    opened.push((core, top, end, None));
                } else {
                    let mut prefix = Vec::new();
                    if let Some(count) = const_count {
                        prefix.push(Op::li(index, 0));
                        prefix.push(Op::li(limit, count));
                    } else {
                        prefix.extend(scalar_ops(k, param, loops, bound, limit, pool, counters, plan, cbs)?);
                        prefix.push(Op::li(index, 0));
                    }
                    insert_ops(m, at, core, prefix);
                    let (top, end) = open_block(m, at, core, limit);
                    opened.push((core, top, end, Some((index, limit))));
                }
            }
            let _ = value;
            stack.push(opened);
        }
        Op::VirtEndLoop => {
            let opened = stack.pop().unwrap_or_default();
            for (core, top, end, counter) in opened {
                if let Some((index, limit)) = counter {
                    m.insert_op_before(at, core, Op::addi(index, index, 1));
                    m.insert_op_before(at, core, Op::virt_bgeu(index, limit, end));
                    m.insert_op_before(at, core, Op::virt_jal(reg::ZERO, top));
                }
                m.move_op_before(end, at);
            }
        }
        Op::Shape(_) => {}
        _ => {}
    }
    Ok(())
}
