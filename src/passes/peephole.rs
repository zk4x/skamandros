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
use crate::passes::strength_reduce::{rbit, reads_mask, reg_write};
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
    let mut m = 0u32;
    match op {
        Op::SemPollBelow { bound, .. } | Op::SemWait { before: bound, .. } | Op::SemWaitNoGet { before: bound, .. } => m |= rbit(*bound),
        Op::Sw { value, base, .. } => m |= rbit(*value) | rbit(*base),
        Op::Bne { a, b, .. } | Op::Beq { a, b, .. } | Op::Bltu { a, b, .. } | Op::Bgeu { a, b, .. } | Op::VirtBne { a, b, .. } | Op::VirtBgeu { a, b, .. } => {
            m |= rbit(*a) | rbit(*b)
        }
        Op::NiuReadsFlushed { issued, .. } => m |= rbit(*issued),
        Op::NiuWritesFlushed { issued, .. } => m |= rbit(*issued),
        Op::Increment { reg } => m |= rbit(*reg),
        Op::RoccPoll { .. } => {}
        Op::Addi { s, .. } => m |= rbit(*s),
        Op::CmdbufWrReg { value, .. } => m |= rbit(*value),
        Op::L1PollNonZero { base, .. } => m |= rbit(*base),
        Op::L1PollBelow { base, bound, .. } => m |= rbit(*base) | rbit(*bound),
        Op::Lw { base, .. } => m |= rbit(*base),
        Op::IArith { a, b, .. } => m |= rbit(*a) | rbit(*b),
        Op::SetDmaReg { value, .. } => m |= rbit(*value),
        Op::QuasarUnpackBase { extra: Some(r), .. } | Op::QuasarPackBase { extra: Some(r), .. } => m |= rbit(*r),
        _ => {}
    }
    m | implicit_reads_mask(op)
}

fn full_writes_mask(op: &Op) -> u32 {
    let mut m = match op {
        Op::Li { reg, .. }
        | Op::LoadArg { reg, .. }
        | Op::Lw { reg, .. }
        | Op::Increment { reg }
        | Op::LoadCoord { reg, .. }
        | Op::RoccPoll { reg, .. }
        | Op::L1PollNonZero { reg, .. }
        | Op::L1PollBelow { reg, .. } => rbit(*reg),
        Op::Addi { d, .. } | Op::IArith { d, .. } | Op::Lui { d, .. } => rbit(*d),
        Op::Jal { d, .. } | Op::VirtJal { d, .. } if *d != 0 => rbit(*d),
        _ => 0,
    };
    match op {
        Op::CbWait { .. } | Op::CbPop { .. } | Op::CbReserve { .. } | Op::CbPush { .. } => m |= rbit(reg::T0) | rbit(reg::T1) | rbit(reg::T2) | rbit(reg::T6),
        Op::NiuReadsFlushed { .. } | Op::NiuWritesFlushed { .. } => m |= rbit(reg::T4),
        Op::L1Post { .. } | Op::L1WaitFree { .. } | Op::L1Wait { .. } => m |= rbit(reg::T0) | rbit(reg::T1),
        Op::SemPollBelow { .. } => m |= rbit(reg::T0) | rbit(reg::T1) | rbit(reg::T2),
        Op::SemPostBare { .. } => m |= rbit(reg::T0),
        Op::SetDmaReg { .. } => m |= rbit(reg::T1) | rbit(reg::T2),
        Op::MopSync | Op::TensixSync => m |= rbit(reg::T0) | rbit(reg::T1),
        Op::QuasarUnpackBase { .. } | Op::QuasarPackBase { .. } => m |= rbit(reg::T0) | rbit(reg::T1) | rbit(reg::T2),
        _ => {}
    }
    m
}

fn scalar_pure(op: &Op) -> bool {
    matches!(op, Op::Li { .. } | Op::Addi { .. } | Op::IArith { .. } | Op::Lui { .. } | Op::LoadArg { .. } | Op::LoadCoord { .. })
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
        Op::Addi { .. }
        | Op::LoadArg { .. }
        | Op::Lw { .. }
        | Op::Sw { .. }
        | Op::Increment { .. }
        | Op::Bne { .. }
        | Op::Beq { .. }
        | Op::Bltu { .. }
        | Op::Bgeu { .. }
        | Op::Jal { .. }
        | Op::Lui { .. }
        | Op::VirtJal { .. }
        | Op::Fence => 1,
        Op::LoadCoord { .. } => 3,
        Op::IArith { op: IOp::Eq | IOp::Ne, .. } => 2,
        Op::IArith { .. } => 1,
        Op::VirtBne { .. } | Op::VirtBgeu { .. } => 2,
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
    let mut changed = false;
    run.retain_mut(|(_, op)| match op {
        Op::Li { reg: r, value } => {
            let (r, value) = (*r, *value);
            if r == reg::ZERO {
                changed = true;
                return false;
            }
            if get_known(&known, r) == Some(value) {
                changed = true;
                return false;
            }
            set_known(&mut known, r, Some(value));
            true
        }
        Op::Addi { d, s, imm } => {
            let (d, s, imm) = (*d, *s, *imm);
            if d == reg::ZERO || (d == s && imm == 0) {
                changed = true;
                return false;
            }
            let res = get_known(&known, s).map(|v| v.wrapping_add(imm as u32));
            if let Some(r) = res {
                if get_known(&known, d) == Some(r) {
                    changed = true;
                    return false;
                }
                set_known(&mut known, d, Some(r));
                true
            } else {
                set_known(&mut known, d, None);
                true
            }
        }
        Op::IArith { op: iop, d, a, b } => {
            let (iop, d, a, b) = (*iop, *d, *a, *b);
            if d == reg::ZERO {
                changed = true;
                return false;
            }
            let ka = get_known(&known, a);
            let kb = get_known(&known, b);
            let mut res = match (ka, kb) {
                (Some(x), Some(y)) => eval_iop(iop, x, y),
                _ => None,
            };
            let mut remove = false;
            match iop {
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
                    res = Some(u32::from(iop == IOp::Eq));
                }
                _ => {}
            }
            if remove {
                changed = true;
                return false;
            }
            if let Some(r) = res {
                if get_known(&known, d) == Some(r) {
                    changed = true;
                    return false;
                }
                if let Some(imm) = fits_imm12(r) {
                    changed = true;
                    *op = Op::Addi { d, s: reg::ZERO, imm };
                    set_known(&mut known, d, Some(r));
                    return true;
                }
                if matches!(iop, IOp::Eq | IOp::Ne) {
                    changed = true;
                    *op = Op::Li { reg: d, value: r };
                    set_known(&mut known, d, Some(r));
                    return true;
                }
                set_known(&mut known, d, Some(r));
                true
            } else {
                set_known(&mut known, d, None);
                true
            }
        }
        other => {
            let w = full_writes_mask(other);
            for r in 0..32u8 {
                if (w & rbit(r)) != 0 {
                    set_known(&mut known, r, None);
                }
            }
            true
        }
    });
    changed
}

/// Local copy propagation: a move whose destination is overwritten again in
/// the same run can be deleted after its reads are renamed to the source.
fn copy_prop_run(run: &mut Vec<(usize, Op)>, write_pos: &mut [Vec<usize>; 32], read_pos: &mut [Vec<usize>; 32]) -> bool {
    for pos in write_pos.iter_mut().chain(read_pos.iter_mut()) {
        pos.clear();
    }
    for (j, (_, op)) in run.iter().enumerate() {
        let mut w = full_writes_mask(op);
        while w != 0 {
            write_pos[w.trailing_zeros() as usize].push(j);
            w &= w - 1;
        }
        let mut r = full_reads_mask(op);
        while r != 0 {
            read_pos[r.trailing_zeros() as usize].push(j);
            r &= r - 1;
        }
    }
    let mut i = 0;
    while i < run.len() {
        let Some((dest, src)) = move_source(&run[i].1) else {
            i += 1;
            continue;
        };
        if dest == reg::ZERO || dest >= 32 {
            i += 1;
            continue;
        }
        // Find the first later write to dest in this straight run.
        let wp = &write_pos[dest as usize];
        let wk = wp.partition_point(|&j| j <= i);
        let Some(&write_at) = wp.get(wk) else {
            i += 1;
            continue;
        };
        let rp = &read_pos[dest as usize];
        let rk = rp.partition_point(|&j| j <= i);
        let reads_dest = rp.get(rk).is_some_and(|&j| j <= write_at);
        if !reads_dest {
            run.remove(i);
            return true;
        }
        // A non-zero source must stay live until dest is overwritten; the
        // overwriting op itself may read dest only before it writes it.
        let mut ok = true;
        if src != reg::ZERO && src < 32 {
            let sw = &write_pos[src as usize];
            let sk = sw.partition_point(|&j| j <= i);
            if sw.get(sk).is_some_and(|&j| j <= write_at) {
                ok = false;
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
    let mut changed = false;
    let mut write = run.len();
    for read in (0..run.len()).rev() {
        let op = &run[read].1;
        if scalar_pure(op) {
            if let Some(dest) = reg_write(op) {
                if dest != reg::ZERO && (live & rbit(dest)) == 0 {
                    changed = true;
                    continue;
                }
            }
        }
        live = (live & !full_writes_mask(op)) | full_reads_mask(op);
        write -= 1;
        if write != read {
            run.swap(write, read);
        }
    }
    if changed {
        run.rotate_left(write);
        run.truncate(run.len() - write);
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
    let mut write_pos: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    let mut read_pos: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    for _ in 0..budget {
        let mut changed = false;
        if forward_run(run) {
            changed = true;
        }
        let has_move = run.iter().any(|(_, op)| move_source(op).is_some_and(|(dest, _)| dest != reg::ZERO && dest < 32));
        if has_move && copy_prop_run(run, &mut write_pos, &mut read_pos) {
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
    matches!(
        op,
        Op::VirtBne { .. }
            | Op::VirtBgeu { .. }
            | Op::VirtJal { .. }
            | Op::Bne { .. }
            | Op::Beq { .. }
            | Op::Bltu { .. }
            | Op::Bgeu { .. }
            | Op::Jal { .. }
            | Op::Semset { .. }
    )
}

/// A raw branch's byte offset, if the op is a raw control transfer.
fn raw_branch_imm(op: &Op) -> Option<i32> {
    match *op {
        Op::Bne { imm, .. } | Op::Beq { imm, .. } | Op::Bltu { imm, .. } | Op::Bgeu { imm, .. } | Op::Jal { imm, .. } => Some(imm),
        _ => None,
    }
}

/// Rewrite a raw branch's byte offset; `false` if the op kind changed.
fn set_raw_branch_imm(op: &mut Op, value: i32) -> bool {
    match op {
        Op::Bne { imm, .. } | Op::Beq { imm, .. } | Op::Bltu { imm, .. } | Op::Bgeu { imm, .. } | Op::Jal { imm, .. } => {
            *imm = value;
            true
        }
        _ => false,
    }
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
        let reader: Vec<(usize, &Op)> = original
            .iter()
            .enumerate()
            .filter(|(_, (core, op))| *core == Core::Reader && !matches!(op, Op::Semset { .. }))
            .map(|(at, (_, op))| (at, op))
            .collect();
        if reader.is_empty() {
            return Ok(());
        }

        // Resolve each raw forward branch to the op it targets in the current
        // layout before any instruction word count changes. Prefix sums are
        // built lazily only over ops a branch actually scans, so an unsupported
        // op outside every branch range is never handed to `op_words`.
        let mut forward: Vec<ForwardBranch> = Vec::new();
        let first_raw = reader.iter().position(|(_, op)| raw_branch_imm(op).is_some_and(|imm| imm > 4));
        if let Some(first_raw) = first_raw {
            let mut seg_base = first_raw + 1;
            let mut prefix: Vec<usize> = vec![0];
            for (i, (_, op)) in reader.iter().enumerate().skip(first_raw) {
                let Some(imm) = raw_branch_imm(op) else { continue };
                if imm <= 4 {
                    continue;
                }
                let words = (imm / 4) as usize - 1;
                let start = i + 1;
                if start > seg_base + (prefix.len() - 1) {
                    seg_base = start;
                    prefix.clear();
                    prefix.push(0);
                }
                let start_off = start - seg_base;
                let target_sum = prefix[start_off] + words;
                while *prefix.last().unwrap() < target_sum {
                    let next = seg_base + (prefix.len() - 1);
                    if next >= reader.len() {
                        return Err(crate::status::internal_bug(format_args!(
                            "machine_peephole: raw branch at pos {} does not land on an op boundary",
                            reader[i].0
                        )));
                    }
                    let n = op_words(reader[next].1, fence)?;
                    prefix.push(*prefix.last().unwrap() + n);
                }
                let off = start_off + prefix[start_off..].partition_point(|&s| s < target_sum);
                let j = seg_base + off;
                if prefix[off] > target_sum {
                    return Err(crate::status::internal_bug(format_args!("machine_peephole: raw branch at pos {} targets inside a multiword op", reader[i].0)));
                }
                if j >= reader.len() {
                    return Err(crate::status::internal_bug(format_args!(
                        "machine_peephole: raw branch at pos {} does not land on an op boundary",
                        reader[i].0
                    )));
                }
                forward.push(ForwardBranch { branch_pos: reader[i].0, target_pos: reader[j].0 });
            }
        }

        // A symbolic branch names its target by `OpId`; that op must survive
        // every rewrite so the id stays resolvable (the anchors are no-op
        // `addi x0,x0,0` and would otherwise look removable). Raw forward
        // branches are tracked by position and recomputed below, so their
        // targets may still be rewritten or dropped as dead code.
        let mut targeted: Vec<bool> = vec![false; ids.len()];
        let max_id = ids.iter().map(|id| usize::from(*id)).max().unwrap_or(0);
        let mut pos_of: Vec<usize> = vec![usize::MAX; max_id + 1];
        for (at, id) in ids.iter().enumerate() {
            pos_of[usize::from(*id)] = at;
        }
        for (_, op) in original.iter() {
            match op {
                Op::VirtBne { target, .. } | Op::VirtBgeu { target, .. } | Op::VirtJal { target, .. } => {
                    let at = pos_of.get(usize::from(*target)).copied().unwrap_or(usize::MAX);
                    if at != usize::MAX {
                        targeted[at] = true;
                    }
                }
                _ => {}
            }
        }
        // Split into straight runs and optimize each; control markers and
        // symbolic targets stay put.
        let mut optimized: Vec<(usize, Op)> = Vec::with_capacity(reader.len());
        let mut run: Vec<(usize, Op)> = Vec::new();
        for (pos, op) in reader {
            if is_barrier(op) || targeted[pos] {
                if !run.is_empty() {
                    optimize_run(&mut run);
                    optimized.append(&mut run);
                }
                optimized.push((pos, op.clone()));
            } else {
                run.push((pos, op.clone()));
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
                    let Ok(bi) = optimized.binary_search_by(|(pos, _)| pos.cmp(&spec.branch_pos)) else {
                        continue;
                    };
                    let ti = match optimized.binary_search_by(|(pos, _)| pos.cmp(&spec.target_pos)) {
                        Ok(ti) | Err(ti) => ti,
                    };
                    if ti >= optimized.len() {
                        return Err(crate::status::internal_bug(format_args!(
                            "machine_peephole: forward branch at pos {} lost its target pos {}",
                            spec.branch_pos, spec.target_pos
                        )));
                    }
                    let mut words = 1usize;
                    for (_, op) in &optimized[(bi + 1)..ti] {
                        words += op_words(op, fence)?;
                    }
                    let imm = i32::try_from(words * 4).map_err(|_| crate::status::internal_bug("machine_peephole: branch offset overflow"))?;
                    if imm == 4 {
                        remove.push(spec.branch_pos);
                    } else if !set_raw_branch_imm(&mut optimized[bi].1, imm) {
                        return Err(crate::status::internal_bug("machine_peephole: forward branch op changed kind"));
                    }
                }
                if remove.is_empty() {
                    break;
                }
                optimized.retain(|(pos, _)| !remove.contains(pos));
            }
        }

        let mut by_pos: Vec<Option<Op>> = vec![None; ids.len()];
        for (pos, op) in optimized {
            by_pos[pos] = Some(op);
        }
        for (at, (core, op)) in original.into_iter().enumerate() {
            if !(core == Core::Reader && !matches!(op, Op::Semset { .. })) {
                continue;
            }
            if let Some(new_op) = by_pos[at].take() {
                *self.at_mut(ids[at]) = new_op;
            } else {
                self.unlink_op(ids[at]);
            }
        }
        if let Some(pos) = by_pos.iter().position(|op| op.is_some()) {
            return Err(crate::status::internal_bug(format_args!("machine_peephole: replaced op {pos} has no original slot")));
        }
        Ok(())
    }
}
