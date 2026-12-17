// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Loop lowering: virtual loops and branches to the role-specific control ops.

use super::scalar::*;
/// Whether a loop bound is a comparison cast to i32: a zero-or-one-trip body,
/// the program's branch. One trip at most, so it lowers to `IfNonZero` (which
/// the deadlock model may skip) instead of a counted loop.
use super::*;

pub(super) fn branch_bound(k: &Kernel, bound: OpId) -> bool {
    if let Op::Cast { src, .. } = *k.at(bound) {
        return matches!(*k.at(src), Op::Binary { op: BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq, .. });
    }
    false
}

/// Lower `k` to the five programs, for `target`, over `data_base`.
/// Evaluate one scalar expression into `value`, append `tail` (the loop open or
/// branch), and push the sequence into `core`'s program.
pub(super) fn push_scalar(
    m: &mut Kernel,
    core: Core,
    k: &Kernel,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    value: OpId,
    dest: u8,
    pool: &[u8],
    counters: &[u8],
    plan: &Plan,
    tail: Op,
) -> Result<(), ttStatus> {
    let mut ops = Vec::new();
    let mut scratch = Pool::new(pool);
    scalar_with(k, &mut ops, param, loops, value, dest, &mut scratch, counters, plan, &m.cbs)?;
    ops.push(tail);
    for op in ops {
        m.push(core, op);
    }
    Ok(())
}

pub(super) fn run(k: &mut Kernel, data_base: u32) -> Result<(), ttStatus> {
    let target = k.target;
    let a = analyze(k, data_base, target)?;
    let plan = &a.plan;
    let param = &a.param;
    let entries = virtual_ops(k);
    let mut m = a.emit_kernel();
    let mut loops: Vec<OpId> = Vec::new();
    let mut mover: Option<Core> = Some(Core::Reader);
    let mut branches: Vec<bool> = Vec::new();
    let mut compute_loop_at: Vec<usize> = Vec::new();
    for (at, op) in entries.iter() {
        let at = *at;
        let value = at;
        match *op {
            Op::EndReader => {
                mover = None;
                continue;
            }
            Op::EndCompute => {
                mover = Some(Core::Writer);
                continue;
            }
            _ => {}
        }
        let start = m.len();
        'arm: {
            match *op {
                Op::VirtLoop { bound, .. } => {
                    let depth = loops.len();
                    if let Some(core) = mover {
                        // A mover segment's loop is that program's own: its own
                        // index/limit pair, its own temporaries, so `t5` (the NIU
                        // base) never holds an index.
                        let (_, limit) = *MOVER_PAIRS.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
                        if branch_bound(k, bound) {
                            push_scalar(&mut m, core, k, param, &loops, bound, limit, &MOVER_POOL, &MOVER_INDEX, plan, Op::IfNonZero { cond: limit })?;
                            branches.push(true);
                            loops.push(value);
                            break 'arm;
                        }
                        match bound_const(k, bound) {
                            Some(count) => m.push(core, Op::Loop { count }),
                            None => {
                                push_scalar(&mut m, core, k, param, &loops, bound, limit, &MOVER_POOL, &MOVER_INDEX, plan, Op::LoopReg { reg: limit })?;
                            }
                        }
                        branches.push(false);
                        loops.push(value);
                        break 'arm;
                    }
                    // The compute roles' counter pairs, one level each. A program's
                    // own loop nest and a block tile loop inside it share them; the
                    // table has seven and every role's encoder reads the same one.
                    let (_, limit) = *COMPUTE_PAIRS.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
                    compute_loop_at.push(m.len());
                    if branch_bound(k, bound) {
                        for role in [Core::Unpack, Core::Math, Core::Pack] {
                            push_scalar(&mut m, role, k, param, &loops, bound, limit, &SCRATCH, &COMPUTE_INDEX, plan, Op::IfNonZero { cond: limit })?;
                        }
                        branches.push(true);
                        loops.push(value);
                        break 'arm;
                    }
                    match bound_const(k, bound) {
                        Some(count) => {
                            m.push(Core::Unpack, Op::Loop { count });
                            m.push(Core::Math, Op::Loop { count });
                            m.push(Core::Pack, Op::Loop { count });
                        }
                        None => {
                            // A symbolic bound is RISC-V arithmetic in the role,
                            // like the C loop of a tt-metal kernel; the limit ends
                            // in the pair's limit register and the branch reads it.
                            for role in [Core::Unpack, Core::Math, Core::Pack] {
                                push_scalar(&mut m, role, k, param, &loops, bound, limit, &SCRATCH, &COMPUTE_INDEX, plan, Op::LoopReg { reg: limit })?;
                            }
                        }
                    }
                    branches.push(false);
                    loops.push(value);
                }
                Op::VirtEndLoop => {
                    loops.pop();
                    compute_loop_at.pop();
                    if branches.pop().unwrap_or(false) {
                        if let Some(core) = mover {
                            m.push(core, Op::EndIf);
                            break 'arm;
                        }
                        for role in [Core::Unpack, Core::Math, Core::Pack] {
                            m.push(role, Op::EndIf);
                        }
                        break 'arm;
                    }
                    if let Some(core) = mover {
                        m.push(core, Op::EndLoop);
                        break 'arm;
                    }
                    m.push(Core::Unpack, Op::EndLoop);
                    m.push(Core::Math, Op::EndLoop);
                    m.push(Core::Pack, Op::EndLoop);
                }
                Op::Shape(_) => {}
                _ => {}
            }
            break 'arm;
        }
        for (core, op) in m.drain_from(start) {
            k.attach_after_virtual(at, core, op);
        }
    }
    Ok(())
}
