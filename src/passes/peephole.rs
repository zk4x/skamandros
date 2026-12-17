// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Reader-local machine peepholes.
//!
//! The traced reader is the upstream bottleneck: its copy and expand loops
//! spend most instructions in address arithmetic and command-buffer assembly.
//! This pass reduces only instructions the trace attributes to the reader,
//! preserving every control-flow and memory effect:
//!
//! - forward constant propagation and algebraic identities within one straight
//!   run, folding a constant result to the shortest existing op;
//! - local copy propagation for a register move whose destination is
//!   overwritten again in the same run;
//! - backward dead-write removal for pure scalar ops whose destination is
//!   overwritten before any read in the same run;
//! - `Li` into `Addi x0` for constants that fit the hardware's signed 12-bit
//!   immediate.
//!
//! Raw `Op::Bne` carries a byte offset rather than an encoder label. Every
//! forward branch is mapped to its target op before the rewrite and its offset
//! recomputed after the word lengths change; a branch whose target is the next
//! instruction is removed as a no-op.

use crate::kernel::{Core, IOp, Kernel, Op};
use crate::passes::strength_reduce::{rbit, reads_mask, reg_write, writes_mask};
use crate::riscv::reg;
use crate::status::ttStatus;

fn fits_imm12(value: u32) -> Option<i32> {
    let v = value as i32;
    (-2048..=2047).contains(&v).then_some(v)
}

/// GPRs an op reads implicitly through its encoder's fixed base register.
fn implicit_reads_mask(op: &Op) -> u32 {
    let mut m = 0u32;
    match op {
        Op::CbWait { .. } | Op::CbPop { .. } | Op::CbReserve { .. } | Op::CbPush { .. } => m |= rbit(reg::A6),
        Op::NiuReadsFlushed { .. } | Op::NiuWritesFlushed { .. } => m |= rbit(reg::T5),
        _ => {}
    }
    m
}

fn full_reads_mask(op: &Op) -> u32 {
    reads_mask(op) | implicit_reads_mask(op)
}

fn full_writes_mask(op: &Op) -> u32 {
    writes_mask(op)
}

fn scalar_pure(op: &Op) -> bool {
    matches!(op, Op::Li { .. } | Op::Addi { .. } | Op::IArith { .. } | Op::Cmov { .. } | Op::LoadArg { .. } | Op::LoadCoord { .. })
}

fn eval_iop(op: IOp, a: u32, b: u32) -> Option<u32> {
    let sa = a as i32;
    let sb = b as i32;
    match op {
        IOp::Add => Some(a.wrapping_add(b)),
        IOp::Sub => Some(a.wrapping_sub(b)),
        IOp::Mul => Some(a.wrapping_mul(b)),
        IOp::Div if sb != 0 && !(sa == i32::MIN && sb == -1) => Some((sa / sb) as u32),
        IOp::Divu if b != 0 => Some(a / b),
        IOp::Rem if sb != 0 && !(sa == i32::MIN && sb == -1) => Some((sa % sb) as u32),
        IOp::Remu if b != 0 => Some(a % b),
        IOp::And => Some(a & b),
        IOp::Or => Some(a | b),
        IOp::Xor => Some(a ^ b),
        IOp::Sll => Some(a.wrapping_shl(b)),
        IOp::Srl => Some(a.wrapping_shr(b)),
        IOp::Max => Some(sa.max(sb) as u32),
        IOp::Min => Some(sa.min(sb) as u32),
        IOp::Slt => Some(u32::from(sa < sb)),
        IOp::Eq => Some(u32::from(a == b)),
        IOp::Ne => Some(u32::from(a != b)),
        IOp::Mulh | IOp::Mulhsu | IOp::Mulhu | IOp::Div | IOp::Divu | IOp::Rem | IOp::Remu => None,
    }
}

/// A register move expressed with existing machine ops: `d = src`.
fn move_source(op: &Op) -> Option<(u8, u8)> {
    match *op {
        Op::Addi { d, s, imm: 0 } if d != s => Some((d, s)),
        Op::IArith { op: IOp::Add, d, a, b } | Op::IArith { op: IOp::Or, d, a, b } | Op::IArith { op: IOp::Xor, d, a, b } => {
            if a == reg::ZERO && d != b {
                Some((d, b))
            } else if b == reg::ZERO && d != a {
                Some((d, a))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// A RoCC `cmdbuf_wr_reg` takes its operand in `rs1`, and the decoder does not
/// implement `rs1 = x0`: the Quasar sim refuses the word with
/// `UnimplementedFunctionality: rv64_rocc: funct3=2 r_src0=0` (the gather e2e,
/// 2026-12-16), and the RoCC words in tt-isa were measured from SFPI compiler
/// output, which never emits `rs1 = x0`. A copy-prop rename that would move
/// such an op's source to x0 is refused, and the move stays.
fn rocc_wr_reg_operand_zero(op: &Op) -> bool {
    matches!(op, Op::CmdbufWrReg { value: reg::ZERO, .. })
}

fn op_words(op: &Op, fence: bool) -> Result<usize, ttStatus> {
    let n = match op {
        Op::Li { .. } => 2,
        Op::Addi { .. } | Op::LoadArg { .. } | Op::Lw { .. } | Op::Sw { .. } | Op::Increment { .. } | Op::Bne { .. } | Op::Fence => 1,
        Op::LoadCoord { .. } => 3,
        Op::IArith { op: IOp::Eq | IOp::Ne, .. } => 2,
        Op::IArith { .. } => 1,
        Op::Cmov { .. } => 4,
        Op::Loop { .. } => 6,
        Op::EndLoop => 3,
        Op::IfNonZero { .. } => 2,
        Op::EndIf => 0,
        Op::NiuReadsFlushed { .. } => usize::from(fence) + 2,
        Op::NiuWritesFlushed { .. } => usize::from(fence) + 9,
        Op::L1PollNonZero { .. } => 4,
        Op::L1PollBelow { .. } => 3,
        Op::L1Post { .. } => 5,
        Op::L1WaitFree { .. } => 5,
        Op::L1Wait { .. } => 9,
        Op::CbReserve { .. } => 12,
        Op::CbWait { .. } => 9,
        Op::CbPush { .. } | Op::CbPop { .. } => 16,
        Op::CmdbufWrReg { .. } | Op::CmdbufIssue { .. } => 1,
        Op::RoccPoll { .. } => 2,
        other => {
            eprintln!("libskamandros: {}: machine_peephole has no word length for {other:?}", ttStatus::TT_ERROR_MOVER_PROGRAM);
            return Err(ttStatus::TT_ERROR_MOVER_PROGRAM);
        }
    };
    Ok(n)
}

fn get_known(known: &[Option<u32>; 32], reg: u8) -> Option<u32> {
    if (reg as usize) < 32 { known[reg as usize] } else { None }
}

fn set_known(known: &mut [Option<u32>; 32], reg: u8, value: Option<u32>) {
    if reg != reg::ZERO && (reg as usize) < 32 {
        known[reg as usize] = value;
    }
}

/// Forward constant propagation and algebraic identities over one straight run.
fn forward_run(run: &mut Vec<(usize, Op)>) -> bool {
    let mut known: [Option<u32>; 32] = [None; 32];
    known[reg::ZERO as usize] = Some(0);
    let mut out: Vec<(usize, Op)> = Vec::with_capacity(run.len());
    let mut changed = false;
    for (pos, op) in run.drain(..) {
        match op {
            Op::Li { reg: r, value } => {
                if r == reg::ZERO {
                    changed = true;
                    continue;
                }
                if get_known(&known, r) == Some(value) {
                    changed = true;
                    continue;
                }
                set_known(&mut known, r, Some(value));
                out.push((pos, Op::Li { reg: r, value }));
            }
            Op::Addi { d, s, imm } => {
                if d == reg::ZERO || (d == s && imm == 0) {
                    changed = true;
                    continue;
                }
                let res = get_known(&known, s).map(|v| v.wrapping_add(imm as u32));
                if let Some(r) = res {
                    if get_known(&known, d) == Some(r) {
                        changed = true;
                        continue;
                    }
                    set_known(&mut known, d, Some(r));
                    out.push((pos, Op::Addi { d, s, imm }));
                } else {
                    set_known(&mut known, d, None);
                    out.push((pos, Op::Addi { d, s, imm }));
                }
            }
            Op::IArith { op, d, a, b } => {
                if d == reg::ZERO {
                    changed = true;
                    continue;
                }
                let ka = get_known(&known, a);
                let kb = get_known(&known, b);
                let mut res = match (ka, kb) {
                    (Some(x), Some(y)) => eval_iop(op, x, y),
                    _ => None,
                };
                let mut remove = false;
                match op {
                    IOp::Add | IOp::Or | IOp::Xor => {
                        if ka == Some(0) && d == b {
                            remove = true;
                        }
                        if kb == Some(0) && d == a {
                            remove = true;
                        }
                    }
                    IOp::Sub => {
                        if kb == Some(0) && d == a {
                            remove = true;
                        }
                    }
                    IOp::Sll | IOp::Srl => {
                        if kb == Some(0) && d == a {
                            remove = true;
                        }
                    }
                    IOp::And => {
                        if ka == Some(0) || kb == Some(0) {
                            res = Some(0);
                        }
                    }
                    IOp::Mul => {
                        if kb == Some(1) && d == a {
                            remove = true;
                        }
                        if ka == Some(1) && d == b {
                            remove = true;
                        }
                        if ka == Some(0) || kb == Some(0) {
                            res = Some(0);
                        }
                    }
                    IOp::Eq | IOp::Ne if a == b => {
                        res = Some(u32::from(op == IOp::Eq));
                    }
                    _ => {}
                }
                if remove {
                    changed = true;
                    continue;
                }
                if let Some(r) = res {
                    if get_known(&known, d) == Some(r) {
                        changed = true;
                        continue;
                    }
                    if let Some(imm) = fits_imm12(r) {
                        changed = true;
                        out.push((pos, Op::Addi { d, s: reg::ZERO, imm }));
                        set_known(&mut known, d, Some(r));
                        continue;
                    }
                    if matches!(op, IOp::Eq | IOp::Ne) {
                        changed = true;
                        out.push((pos, Op::Li { reg: d, value: r }));
                        set_known(&mut known, d, Some(r));
                        continue;
                    }
                    set_known(&mut known, d, Some(r));
                    out.push((pos, Op::IArith { op, d, a, b }));
                } else {
                    set_known(&mut known, d, None);
                    out.push((pos, Op::IArith { op, d, a, b }));
                }
            }
            other => {
                let w = full_writes_mask(&other);
                for r in 0..32u8 {
                    if (w & rbit(r)) != 0 {
                        set_known(&mut known, r, None);
                    }
                }
                out.push((pos, other));
            }
        }
    }
    *run = out;
    changed
}

/// Local copy propagation: a move whose destination is overwritten again in
/// the same run can be deleted after its reads are renamed to the source.
fn copy_prop_run(run: &mut Vec<(usize, Op)>) -> bool {
    let mut i = 0;
    while i < run.len() {
        let Some((dest, src)) = move_source(&run[i].1) else {
            i += 1;
            continue;
        };
        if dest == reg::ZERO {
            i += 1;
            continue;
        }
        // Find the first later write to dest in this straight run.
        let mut write_at = None;
        for (j, (_, op)) in run.iter().enumerate().skip(i + 1) {
            if (full_writes_mask(op) & rbit(dest)) != 0 {
                write_at = Some(j);
                break;
            }
        }
        let Some(write_at) = write_at else {
            i += 1;
            continue;
        };
        let mut reads_dest = false;
        for (_, op) in run.iter().take(write_at + 1).skip(i + 1) {
            if (full_reads_mask(op) & rbit(dest)) != 0 {
                reads_dest = true;
                break;
            }
        }
        if !reads_dest {
            run.remove(i);
            return true;
        }
        // A non-zero source must stay live until dest is overwritten; the
        // overwriting op itself may read dest only before it writes it.
        let mut ok = true;
        if src != reg::ZERO {
            for (_, op) in run.iter().take(write_at + 1).skip(i + 1) {
                if (full_writes_mask(op) & rbit(src)) != 0 {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            i += 1;
            continue;
        }
        let mut edits: Vec<(usize, Op)> = Vec::new();
        for (j, (_, old)) in run.iter().enumerate().take(write_at + 1).skip(i + 1) {
            if (implicit_reads_mask(old) & rbit(dest)) != 0 {
                ok = false;
                break;
            }
            let Some(new_op) = crate::passes::licm::subst_reads(old, dest, src) else {
                ok = false;
                break;
            };
            if (reads_mask(&new_op) & rbit(dest)) != 0 {
                ok = false;
                break;
            }
            if rocc_wr_reg_operand_zero(&new_op) {
                ok = false;
                break;
            }
            edits.push((j, new_op));
        }
        if !ok {
            i += 1;
            continue;
        }
        for (j, new_op) in edits {
            run[j].1 = new_op;
        }
        run.remove(i);
        return true;
    }
    false
}

/// Drop pure scalar writes whose destination is overwritten before any read in
/// the same straight run. Starting with every register live is conservative
/// across the run boundary: only a later write in the run can kill a value.
fn backward_dce_run(run: &mut Vec<(usize, Op)>) -> bool {
    let mut live = u32::MAX;
    let mut keep = vec![true; run.len()];
    let mut changed = false;
    for i in (0..run.len()).rev() {
        let op = &run[i].1;
        if scalar_pure(op) {
            if let Some(dest) = reg_write(op) {
                if dest != reg::ZERO && (live & rbit(dest)) == 0 {
                    keep[i] = false;
                    changed = true;
                    continue;
                }
            }
        }
        live = (live & !full_writes_mask(op)) | full_reads_mask(op);
    }
    if changed {
        let mut i = 0;
        run.retain(|_| {
            let k = keep[i];
            i += 1;
            k
        });
    }
    changed
}

fn optimize_run(run: &mut Vec<(usize, Op)>) {
    // `copy_prop_run` deletes one move per call, and a large unrolled body can
    // hold hundreds of them: q4_0_gate_block8's reader run (~9.4k ops) needs
    // 337 iterations, far past a fixed 64 (the quasar e2e abort, 2026-12-16).
    // The budget scales with the run: every iteration makes at least one unit
    // of progress (a deletion or a fold) and there are at most `run.len()` of
    // them, so a legitimate chain converges. The transforms are monotone (they
    // only delete ops or rename reads to an equivalent source), so the cap is
    // a safety net against a bug, not a bound on real work; a program that
    // converges under the old 64 takes the identical path.
    let budget = run.len() + 64;
    for _ in 0..budget {
        let mut changed = false;
        if forward_run(run) {
            changed = true;
        }
        if copy_prop_run(run) {
            changed = true;
        }
        if backward_dce_run(run) {
            changed = true;
        }
        if !changed {
            return;
        }
    }
    unreachable!("machine_peephole: a straight run did not converge in {budget} iterations");
}

fn is_barrier(op: &Op) -> bool {
    matches!(op, Op::Loop { .. } | Op::LoopReg { .. } | Op::EndLoop | Op::IfNonZero { .. } | Op::EndIf | Op::Repeat { .. } | Op::Bne { .. } | Op::Semset { .. })
}

/// A raw forward branch's target, named by the original op position it lands
/// on so deletions and word-length changes can recompute the byte offset.
struct ForwardBranch {
    branch_pos: usize,
    target_pos: usize,
}

impl Kernel {
    /// Reader-only local peepholes, called from the strength-reduce stage.
    pub fn machine_peephole(&mut self) -> Result<(), ttStatus> {
        let ids: Vec<crate::kernel::OpId> = self.ops().map(|(id, _)| id).collect();
        let original = self.snapshot();
        let fence = std::env::var_os("SKAM_NO_FENCE").is_none();
        let reader: Vec<(usize, Op)> = original
            .iter()
            .enumerate()
            .filter(|(_, (core, op))| *core == Core::Reader && !matches!(op, Op::Semset { .. }))
            .map(|(at, (_, op))| (at, op.clone()))
            .collect();
        if reader.is_empty() {
            return Ok(());
        }

        // Resolve each raw forward branch to the op it targets in the current
        // layout before any instruction word count changes.
        let mut forward: Vec<ForwardBranch> = Vec::new();
        for (i, (_, op)) in reader.iter().enumerate() {
            let Op::Bne { imm, .. } = *op else { continue };
            if imm <= 4 {
                continue;
            }
            let mut words = (imm / 4) as usize - 1;
            let mut j = i + 1;
            while words > 0 && j < reader.len() {
                let n = op_words(&reader[j].1, fence)?;
                if n > words {
                    return Err(crate::status::internal_bug(format_args!("machine_peephole: raw branch at pos {} targets inside a multiword op", reader[i].0)));
                }
                words -= n;
                j += 1;
            }
            if words != 0 || j >= reader.len() {
                return Err(crate::status::internal_bug(format_args!("machine_peephole: raw branch at pos {} does not land on an op boundary", reader[i].0)));
            }
            forward.push(ForwardBranch { branch_pos: reader[i].0, target_pos: reader[j].0 });
        }

        // Split into straight runs and optimize each; control markers stay put.
        let mut optimized: Vec<(usize, Op)> = Vec::with_capacity(reader.len());
        let mut run: Vec<(usize, Op)> = Vec::new();
        for (pos, op) in reader {
            if is_barrier(&op) {
                if !run.is_empty() {
                    optimize_run(&mut run);
                    optimized.append(&mut run);
                }
                optimized.push((pos, op));
            } else {
                run.push((pos, op));
            }
        }
        if !run.is_empty() {
            optimize_run(&mut run);
            optimized.append(&mut run);
        }

        // Shorten every remaining constant that fits the signed 12-bit addi
        // immediate; this is the hardware's own materialisation, one word.
        for (_, op) in optimized.iter_mut() {
            if let Op::Li { reg: r, value } = *op {
                if let Some(imm) = fits_imm12(value) {
                    *op = Op::Addi { d: r, s: reg::ZERO, imm };
                }
            }
        }

        // Recompute raw forward branch offsets after the word lengths changed;
        // a branch that lands on the next instruction is a no-op.
        if !forward.is_empty() {
            loop {
                let mut remove: Vec<usize> = Vec::new();
                for spec in &forward {
                    let Some(bi) = optimized.iter().position(|(pos, _)| *pos == spec.branch_pos) else {
                        continue;
                    };
                    let Some(ti) = optimized.iter().position(|(pos, _)| *pos >= spec.target_pos) else {
                        return Err(crate::status::internal_bug(format_args!(
                            "machine_peephole: forward branch at pos {} lost its target pos {}",
                            spec.branch_pos, spec.target_pos
                        )));
                    };
                    let mut words = 1usize;
                    for (_, op) in &optimized[(bi + 1)..ti] {
                        words += op_words(op, fence)?;
                    }
                    let imm = i32::try_from(words * 4).map_err(|_| crate::status::internal_bug("machine_peephole: branch offset overflow"))?;
                    if imm == 4 {
                        remove.push(spec.branch_pos);
                    } else if let Op::Bne { imm: slot, .. } = &mut optimized[bi].1 {
                        *slot = imm;
                    } else {
                        return Err(crate::status::internal_bug("machine_peephole: forward branch op changed kind"));
                    }
                }
                if remove.is_empty() {
                    break;
                }
                optimized.retain(|(pos, _)| !remove.contains(pos));
            }
        }

        let mut by_pos: std::collections::HashMap<usize, Op> = optimized.into_iter().collect();
        for (at, (core, op)) in original.into_iter().enumerate() {
            if !(core == Core::Reader && !matches!(op, Op::Semset { .. })) {
                continue;
            }
            if let Some(new_op) = by_pos.remove(&at) {
                *self.at_mut(ids[at]) = new_op;
            } else {
                self.unlink_op(ids[at]);
            }
        }
        if let Some((pos, _)) = by_pos.into_iter().next() {
            return Err(crate::status::internal_bug(format_args!("machine_peephole: replaced op {pos} has no original slot")));
        }
        Ok(())
    }
}
