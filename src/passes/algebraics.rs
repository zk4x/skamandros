// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! General machine-IR constant folding and algebraic simplification.
//!
//! Ops are classified by simple read/write conditions: scalar pure ops are
//! folded when their operands are known, algebraic identities reduce to moves
//! or vanish, and each core's straight-line runs are rewritten in place.
//! Branch imm fixups use the same op-word classification for every core.

use std::collections::HashSet;

use crate::kernel::{Core, IOp, Kernel, Op, OpId};
use crate::riscv::reg;
use crate::status::ttStatus;

pub(crate) fn rbit(r: u8) -> u32 {
    if r < 32 { 1u32 << r } else { 0 }
}

pub(crate) fn reg_write(op: &Op) -> Option<u8> {
    match op {
        Op::Li { reg, .. }
        | Op::LoadArg { reg, .. }
        | Op::Lw { reg, .. }
        | Op::Increment { reg }
        | Op::LoadCoord { reg, .. }
        | Op::RoccPoll { reg, .. }
        | Op::L1PollNonZero { reg, .. }
        | Op::L1PollBelow { reg, .. } => Some(*reg),
        Op::Addi { d, .. } | Op::Slli { d, .. } | Op::Srli { d, .. } | Op::Slti { d, .. } | Op::Andi { d, .. } | Op::IArith { d, .. } | Op::Lui { d, .. } => {
            Some(*d)
        }
        Op::Jal { d, .. } | Op::VirtJal { d, .. } if *d != 0 => Some(*d),
        _ => None,
    }
}

pub(crate) fn each_hidden_write(op: &Op, mut f: impl FnMut(u8)) {
    match op {
        Op::CbWait { .. } | Op::CbPop { .. } | Op::CbReserve { .. } | Op::CbPush { .. } => {
            f(reg::T0);
            f(reg::T1);
            f(reg::T2);
            f(reg::T6);
        }
        Op::NiuReadsFlushed { .. } | Op::NiuWritesFlushed { .. } => f(reg::T4),
        Op::L1Post { .. } | Op::L1WaitFree { .. } | Op::L1Wait { .. } => {
            f(reg::T0);
            f(reg::T1);
        }
        Op::SemPollBelow { .. } => {
            f(reg::T0);
            f(reg::T1);
            f(reg::T2);
        }
        Op::SemPostBare { .. } => f(reg::T0),
        Op::SetDmaReg { .. } => {
            f(reg::T1);
            f(reg::T2);
        }
        Op::MopSync | Op::TensixSync => {
            f(reg::T0);
            f(reg::T1);
        }
        Op::QuasarUnpackBase { .. } | Op::QuasarPackBase { .. } => {
            f(reg::T0);
            f(reg::T1);
            f(reg::T2);
        }
        // Quasar's config store and the math section switch assemble their
        // stores through `T0`/`T1` (`quasar_config`).
        Op::ThreadWord { .. }
        | Op::UnpackConfig { .. }
        | Op::SetPackConfig { .. }
        | Op::AluAccCtrl { .. }
        | Op::SrcAFormat { .. }
        | Op::SetDstTarget { .. }
        | Op::Sfpload { .. }
        | Op::Sfpstore { .. }
        | Op::Mvmul { .. }
        | Op::Elw { .. }
        | Op::Gapool { .. }
        | Op::Gmpool { .. }
        | Op::Mova2d { .. }
        | Op::Movd2b { .. }
        | Op::Movb2d { .. } => {
            f(reg::T0);
            f(reg::T1);
        }
        _ => {}
    }
}

pub(crate) fn each_reg_read(op: &Op, mut f: impl FnMut(u8)) {
    match op {
        Op::SemPollBelow { bound, .. } | Op::SemWait { before: bound, .. } | Op::SemWaitNoGet { before: bound, .. } => f(*bound),
        Op::Sw { value, base, .. } => {
            f(*value);
            f(*base);
        }
        Op::Bne { a, b, .. } | Op::Beq { a, b, .. } | Op::Bltu { a, b, .. } | Op::Bgeu { a, b, .. } | Op::VirtBne { a, b, .. } | Op::VirtBgeu { a, b, .. } => {
            f(*a);
            f(*b);
        }
        Op::NiuReadsFlushed { issued, .. } => f(*issued),
        Op::NiuWritesFlushed { issued, .. } => f(*issued),
        Op::Increment { reg } => f(*reg),
        Op::RoccPoll { .. } => {}
        Op::Addi { s, .. } | Op::Slli { s, .. } | Op::Srli { s, .. } | Op::Slti { s, .. } | Op::Andi { s, .. } => f(*s),
        Op::CmdbufWrReg { value, .. } => f(*value),
        Op::L1PollNonZero { base, .. } => f(*base),
        Op::L1PollBelow { base, bound, .. } => {
            f(*base);
            f(*bound);
        }
        Op::Lw { base, .. } => f(*base),
        Op::IArith { a, b, .. } => {
            f(*a);
            f(*b);
        }
        Op::SetDmaReg { value, .. } => f(*value),
        Op::QuasarUnpackBase { extra: Some(r), .. } | Op::QuasarPackBase { extra: Some(r), .. } => f(*r),
        _ => {}
    }
}

fn implicit_reads_mask(op: &Op) -> u32 {
    let mut m = 0u32;
    match op {
        Op::CbWait { .. } | Op::CbPop { .. } | Op::CbReserve { .. } | Op::CbPush { .. } => m |= rbit(reg::A6),
        Op::NiuReadsFlushed { .. } | Op::NiuWritesFlushed { .. } => m |= rbit(reg::T5),
        _ => {}
    }
    m
}

pub(crate) fn reads_mask(op: &Op) -> u32 {
    let mut m = 0u32;
    each_reg_read(op, |r| m |= rbit(r));
    m | implicit_reads_mask(op)
}

pub(crate) fn writes_mask(op: &Op) -> u32 {
    let mut m = reg_write(op).map_or(0, rbit);
    each_hidden_write(op, |r| m |= rbit(r));
    m
}

/// A scalar op with no memory, control or configuration side effect.
/// A literal constant written to a scalar register, in either spelling.
pub(crate) fn literal(op: &Op) -> Option<(u8, u32)> {
    match *op {
        Op::Li { reg, value } => Some((reg, value)),
        Op::Addi { d, s, imm } if s == reg::ZERO => Some((d, imm as u32)),
        Op::Slli { d, s, .. } | Op::Srli { d, s, .. } | Op::Andi { d, s, .. } if s == reg::ZERO => Some((d, 0)),
        Op::Slti { d, s, imm } if s == reg::ZERO => Some((d, u32::from(0i32 < imm))),
        _ => None,
    }
}

pub(crate) fn is_pure_scalar(op: &Op) -> bool {
    matches!(
        op,
        Op::Li { .. }
            | Op::Addi { .. }
            | Op::Slli { .. }
            | Op::Srli { .. }
            | Op::Slti { .. }
            | Op::Andi { .. }
            | Op::IArith { .. }
            | Op::Lui { .. }
            | Op::LoadArg { .. }
            | Op::LoadCoord { .. }
    )
}

pub(crate) fn is_barrier(op: &Op) -> bool {
    match *op {
        Op::Bne { a, b, .. } => a != b,
        Op::Beq { .. }
        | Op::Bltu { .. }
        | Op::Bgeu { .. }
        | Op::Jal { .. }
        | Op::VirtBne { .. }
        | Op::VirtBgeu { .. }
        | Op::VirtJal { .. }
        | Op::Semset { .. } => true,
        _ => false,
    }
}

fn fits_imm12(value: u32) -> Option<i32> {
    let v = value as i32;
    (-2048..=2047).contains(&v).then_some(v)
}

fn op_words(op: &Op, fence: bool) -> Result<usize, ttStatus> {
    let n = match op {
        Op::Li { .. } => 2,
        Op::Addi { .. }
        | Op::Slli { .. }
        | Op::Srli { .. }
        | Op::Slti { .. }
        | Op::Andi { .. }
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
        Op::L1Post { .. } | Op::L1WaitFree { .. } => 5,
        Op::L1Wait { .. } => 9,
        Op::CbReserve { .. } => 12,
        Op::CbWait { .. } => 9,
        Op::CbPush { .. } | Op::CbPop { .. } => 16,
        Op::CmdbufWrReg { .. } | Op::CmdbufIssue { .. } => 1,
        Op::RoccPoll { .. } => 2,
        other => {
            fail!(ttStatus::TT_ERROR_MOVER_PROGRAM, "algebraics has no word length for {other:?}");
        }
    };
    Ok(n)
}

fn raw_branch_imm(op: &Op) -> Option<i32> {
    match *op {
        Op::Bne { imm, .. } | Op::Beq { imm, .. } | Op::Bltu { imm, .. } | Op::Bgeu { imm, .. } | Op::Jal { imm, .. } => Some(imm),
        _ => None,
    }
}

fn set_raw_branch_imm(op: &mut Op, value: i32) -> bool {
    match op {
        Op::Bne { imm, .. } | Op::Beq { imm, .. } | Op::Bltu { imm, .. } | Op::Bgeu { imm, .. } | Op::Jal { imm, .. } => {
            *imm = value;
            true
        }
        _ => false,
    }
}

/// The symbolic branch target ids of the whole program.
pub(crate) fn branch_targets(k: &Kernel) -> HashSet<OpId> {
    k.ops()
        .filter_map(|(_, op)| match *op {
            Op::VirtBne { target, .. } | Op::VirtBgeu { target, .. } | Op::VirtJal { target, .. } => Some(target),
            _ => None,
        })
        .collect()
}

/// A core's stream ids in program order.
pub(crate) fn core_ids(k: &Kernel, core: Core) -> Vec<OpId> {
    k.ops_with_kind().filter(|(_, kind, op)| kind.core() == Some(core) && !matches!(op, Op::Semset { .. })).map(|(id, _, _)| id).collect()
}

/// Resolve each raw branch to its target op and direction.
fn resolve_branches(k: &Kernel, ids: &[OpId], fence: bool) -> Result<Vec<(OpId, OpId)>, ttStatus> {
    let mut out = Vec::new();
    for (i, &id) in ids.iter().enumerate() {
        let Some(imm) = raw_branch_imm(k.at(id)) else { continue };
        if imm % 4 != 0 {
            return Err(crate::status::internal_bug(format_args!("algebraics: raw branch {id} has unaligned offset {imm}")));
        }
        let delta = imm / 4;
        if delta == 0 {
            out.push((id, id));
            continue;
        }
        let target = if delta > 0 {
            let want = (delta - 1) as usize;
            let mut acc = 0usize;
            let mut j = i + 1;
            while acc < want {
                if j >= ids.len() {
                    return Err(crate::status::internal_bug(format_args!("algebraics: raw branch {id} does not land on an op boundary")));
                }
                acc += op_words(k.at(ids[j]), fence)?;
                if acc > want {
                    return Err(crate::status::internal_bug(format_args!("algebraics: raw branch {id} targets inside a multiword op")));
                }
                j += 1;
            }
            if j >= ids.len() {
                return Err(crate::status::internal_bug(format_args!("algebraics: raw branch {id} does not land on an op boundary")));
            }
            ids[j]
        } else {
            let want = (-delta) as usize;
            let mut acc = 0usize;
            let mut j = i;
            loop {
                if j == 0 {
                    return Err(crate::status::internal_bug(format_args!("algebraics: raw branch {id} targets before the stream")));
                }
                j -= 1;
                acc += op_words(k.at(ids[j]), fence)?;
                if acc == want {
                    break ids[j];
                }
                if acc > want {
                    return Err(crate::status::internal_bug(format_args!("algebraics: raw branch {id} targets inside a multiword op")));
                }
            }
        };
        out.push((id, target));
    }
    Ok(out)
}

fn flush_run(k: &mut Kernel, ids: &mut Vec<OpId>, run: &mut Vec<(OpId, Op)>, removed: &mut HashSet<OpId>, edit: &mut impl FnMut(&mut Vec<(OpId, Op)>)) {
    if run.is_empty() {
        return;
    }
    edit(run);
    let mut it = run.drain(..).peekable();
    for id in ids.drain(..) {
        if it.peek().is_some_and(|(rid, _)| *rid == id) {
            *k.at_mut(id) = it.next().unwrap().1;
        } else {
            k.unlink_op(id);
            removed.insert(id);
        }
    }
}

fn fix_branches(k: &mut Kernel, core: Core, branches: &[(OpId, OpId)], removed: &mut HashSet<OpId>, fence: bool) -> Result<(), ttStatus> {
    if branches.is_empty() {
        return Ok(());
    }
    loop {
        let mut drop: Vec<OpId> = Vec::new();
        for &(branch, target) in branches {
            if removed.contains(&branch) {
                continue;
            }
            let mut forward = false;
            let mut cur = k.ops[branch].next;
            while !cur.is_null() {
                if cur == target {
                    forward = true;
                    break;
                }
                cur = k.ops[cur].next;
            }
            let words = if branch == target {
                0i64
            } else if forward {
                let mut words = 1i64;
                let mut cur = k.ops[branch].next;
                while cur != target {
                    if cur.is_null() {
                        return Err(crate::status::internal_bug(format_args!("algebraics: branch {branch} lost its target {target}")));
                    }
                    if k.ops[cur].kind.core() == Some(core) {
                        words += op_words(k.at(cur), fence)? as i64;
                    }
                    cur = k.ops[cur].next;
                }
                words
            } else {
                let mut words = 0i64;
                let mut cur = k.ops[branch].prev;
                loop {
                    if cur.is_null() {
                        return Err(crate::status::internal_bug(format_args!("algebraics: branch {branch} lost its target {target}")));
                    }
                    if k.ops[cur].kind.core() == Some(core) {
                        words += op_words(k.at(cur), fence)? as i64;
                    }
                    if cur == target {
                        break -words;
                    }
                    cur = k.ops[cur].prev;
                }
            };
            let imm = i32::try_from(words * 4).map_err(|_| crate::status::internal_bug("algebraics: branch offset overflow"))?;
            let is_noop_drop = imm == 4 && matches!(*k.at(branch), Op::Bne { .. } | Op::Beq { .. } | Op::Bltu { .. } | Op::Bgeu { .. })
                || imm == 4 && matches!(*k.at(branch), Op::Jal { d: 0, .. });
            if is_noop_drop {
                drop.push(branch);
            } else if !set_raw_branch_imm(k.at_mut(branch), imm) {
                return Err(crate::status::internal_bug("algebraics: branch op changed kind"));
            }
        }
        if drop.is_empty() {
            break;
        }
        for id in drop {
            k.unlink_op(id);
            removed.insert(id);
        }
    }
    Ok(())
}

/// Edit every straight-line run of `core`, then repair raw branches.
pub(crate) fn edit_core(
    k: &mut Kernel,
    core: Core,
    targeted: &HashSet<OpId>,
    fence: bool,
    edit: &mut impl FnMut(&mut Vec<(OpId, Op)>),
) -> Result<(), ttStatus> {
    let ids = core_ids(k, core);
    if ids.is_empty() {
        return Ok(());
    }
    let branches = resolve_branches(k, &ids, fence)?;
    let mut barriers = targeted.clone();
    for &(_, target) in &branches {
        barriers.insert(target);
    }
    let mut removed = HashSet::new();
    let mut run_ids = Vec::new();
    let mut run = Vec::new();
    for &id in &ids {
        let op = k.at(id);
        if is_barrier(op) || barriers.contains(&id) {
            flush_run(k, &mut run_ids, &mut run, &mut removed, edit);
        } else {
            run_ids.push(id);
            run.push((id, op.clone()));
        }
    }
    flush_run(k, &mut run_ids, &mut run, &mut removed, edit);
    fix_branches(k, core, &branches, &mut removed, fence)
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

fn get_known(known: &[Option<u32>; 32], r: u8) -> Option<u32> {
    if (r as usize) < 32 { known[r as usize] } else { None }
}

fn set_known(known: &mut [Option<u32>; 32], r: u8, value: Option<u32>) {
    if r != reg::ZERO && (r as usize) < 32 {
        known[r as usize] = value;
    }
}

pub(crate) fn move_source(op: &Op) -> Option<(u8, u8)> {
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

/// `d = a op b` with an invariant scalar leaf, for LICM and CSE.
pub(crate) fn scalar_operands(op: &Op) -> Option<(u8, Vec<u8>)> {
    if !is_pure_scalar(op) {
        return None;
    }
    let dst = reg_write(op)?;
    let mut srcs = Vec::new();
    each_reg_read(op, |r| srcs.push(r));
    Some((dst, srcs))
}

fn forward_run(run: &mut Vec<(OpId, Op)>) -> bool {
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
            if let Some(imm) = fits_imm12(value) {
                *op = Op::Addi { d: r, s: reg::ZERO, imm };
                set_known(&mut known, r, Some(value));
                changed = true;
                return true;
            }
            set_known(&mut known, r, Some(value));
            true
        }
        Op::Lui { d: r, imm20 } => {
            let (r, imm20) = (*r, *imm20);
            if r == reg::ZERO {
                changed = true;
                return false;
            }
            set_known(&mut known, r, None);
            let _ = imm20;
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
        Op::Slli { d, s, shamt } => {
            let (d, s, shamt) = (*d, *s, (*shamt) & 31);
            if d == reg::ZERO {
                changed = true;
                return false;
            }
            if shamt == 0 {
                if d == s {
                    changed = true;
                    return false;
                }
                changed = true;
                *op = Op::Addi { d, s, imm: 0 };
                let v = get_known(&known, s);
                set_known(&mut known, d, v);
                return true;
            }
            if let Some(r) = get_known(&known, s).map(|v| v.wrapping_shl(shamt)) {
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
                set_known(&mut known, d, Some(r));
                return true;
            }
            set_known(&mut known, d, None);
            true
        }
        Op::Srli { d, s, shamt } => {
            let (d, s, shamt) = (*d, *s, (*shamt) & 31);
            if d == reg::ZERO {
                changed = true;
                return false;
            }
            if shamt == 0 {
                if d == s {
                    changed = true;
                    return false;
                }
                changed = true;
                *op = Op::Addi { d, s, imm: 0 };
                let v = get_known(&known, s);
                set_known(&mut known, d, v);
                return true;
            }
            if let Some(r) = get_known(&known, s).map(|v| v.wrapping_shr(shamt)) {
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
                set_known(&mut known, d, Some(r));
                return true;
            }
            set_known(&mut known, d, None);
            true
        }
        Op::Slti { d, s, imm } => {
            let (d, s, imm) = (*d, *s, *imm);
            if d == reg::ZERO {
                changed = true;
                return false;
            }
            if let Some(r) = get_known(&known, s).map(|v| u32::from((v as i32) < imm)) {
                if get_known(&known, d) == Some(r) {
                    changed = true;
                    return false;
                }
                changed = true;
                *op = Op::Addi { d, s: reg::ZERO, imm: r as i32 };
                set_known(&mut known, d, Some(r));
                return true;
            }
            set_known(&mut known, d, None);
            true
        }
        Op::Andi { d, s, imm } => {
            let (d, s, imm) = (*d, *s, *imm);
            if d == reg::ZERO {
                changed = true;
                return false;
            }
            let mask = imm as u32;
            if mask == 0 {
                changed = true;
                *op = Op::Addi { d, s: reg::ZERO, imm: 0 };
                set_known(&mut known, d, Some(0));
                return true;
            }
            if mask == u32::MAX {
                if d == s {
                    changed = true;
                    return false;
                }
                changed = true;
                *op = Op::Addi { d, s, imm: 0 };
                let v = get_known(&known, s);
                set_known(&mut known, d, v);
                return true;
            }
            if let Some(r) = get_known(&known, s).map(|v| v & mask) {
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
                set_known(&mut known, d, Some(r));
                return true;
            }
            set_known(&mut known, d, None);
            true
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
                IOp::Eq | IOp::Ne if ka.is_some() && kb.is_some() && ka == kb => {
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
                return true;
            }
            if matches!(iop, IOp::Add | IOp::Sub) {
                let add = match iop {
                    IOp::Add if kb.is_some() => kb.map(|c| (a, c as i32)),
                    IOp::Add if ka.is_some() => ka.map(|c| (b, c as i32)),
                    IOp::Sub if kb.is_some() => kb.and_then(|c| (c as i32).checked_neg()).map(|c| (a, c)),
                    _ => None,
                };
                if let Some((s, imm)) = add {
                    if (-2048..=2047).contains(&imm) {
                        changed = true;
                        *op = Op::Addi { d, s, imm };
                        set_known(&mut known, d, None);
                        return true;
                    }
                }
            }
            match iop {
                IOp::Sll if kb.is_some() => {
                    changed = true;
                    *op = Op::Slli { d, s: a, shamt: kb.unwrap() & 31 };
                    set_known(&mut known, d, None);
                    return true;
                }
                IOp::Srl if kb.is_some() => {
                    changed = true;
                    *op = Op::Srli { d, s: a, shamt: kb.unwrap() & 31 };
                    set_known(&mut known, d, None);
                    return true;
                }
                IOp::And => {
                    let (s, c) = match (kb, ka) {
                        (Some(c), _) => (a, c),
                        (_, Some(c)) => (b, c),
                        _ => (0, 0),
                    };
                    if kb.is_some() || ka.is_some() {
                        if let Some(imm) = fits_imm12(c) {
                            changed = true;
                            *op = Op::Andi { d, s, imm };
                            set_known(&mut known, d, None);
                            return true;
                        }
                    }
                }
                IOp::Slt if kb.is_some() => {
                    if let Some(imm) = fits_imm12(kb.unwrap()) {
                        changed = true;
                        *op = Op::Slti { d, s: a, imm };
                        set_known(&mut known, d, None);
                        return true;
                    }
                }
                _ => {}
            }
            set_known(&mut known, d, None);
            true
        }
        other => {
            let w = writes_mask(other);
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

fn fold_pow2(run: &mut [(OpId, Op)]) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i + 1 < run.len() {
        let Some((reg_val, value)) = literal(&run[i].1) else {
            i += 1;
            continue;
        };
        let Op::IArith { op, d, a, b } = run[i + 1].1 else {
            i += 1;
            continue;
        };
        if b != reg_val || !value.is_power_of_two() {
            i += 1;
            continue;
        }
        match op {
            IOp::Mul => {
                changed = true;
                run[i + 1].1 = Op::Slli { d, s: a, shamt: value.trailing_zeros() };
            }
            IOp::Div => {
                changed = true;
                run[i + 1].1 = Op::Srli { d, s: a, shamt: value.trailing_zeros() };
            }
            IOp::Rem => {
                let mask = value.wrapping_sub(1);
                if let Some(imm) = fits_imm12(mask) {
                    run[i + 1].1 = Op::Andi { d, s: a, imm };
                } else {
                    run[i].1 = Op::Li { reg: reg_val, value: mask };
                    run[i + 1].1 = Op::i_arith(IOp::And, d, a, b);
                }
                changed = true;
            }
            _ => {
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    changed
}

fn fold_addi_run(run: &mut Vec<(OpId, Op)>) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < run.len() {
        let (r, int) = match run[i].1 {
            Op::Addi { d, s, imm } if d == s && d != 0 => (d, imm),
            _ => {
                i += 1;
                continue;
            }
        };
        let mut total = Some(int);
        let mut j = i + 1;
        while j < run.len() {
            match run[j].1 {
                Op::Addi { d, s, imm } if d == r && s == r => match total.and_then(|t| t.checked_add(imm)) {
                    Some(t) => {
                        total = Some(t);
                        j += 1;
                    }
                    None => break,
                },
                _ => break,
            }
        }
        let Some(total) = total else {
            i = j;
            continue;
        };
        if j - i >= 2 {
            if total == 0 {
                run.drain(i..j);
                changed = true;
                continue;
            }
            if (-2048..=2047).contains(&total) {
                run[i].1 = Op::Addi { d: r, s: r, imm: total };
                run.drain(i + 1..j);
                changed = true;
                i += 1;
                continue;
            }
        }
        i = j;
    }
    changed
}

fn algebraics_run(run: &mut Vec<(OpId, Op)>) {
    run.retain(|(_, op)| !matches!(op, Op::Bne { a, b, .. } if a == b));
    let budget = run.len() + 64;
    for _ in 0..budget {
        let mut changed = false;
        if fold_pow2(run) {
            changed = true;
        }
        if forward_run(run) {
            changed = true;
        }
        if fold_addi_run(run) {
            changed = true;
        }
        if !changed {
            return;
        }
    }
    unreachable!("algebraics: a straight run did not converge in {budget} iterations");
}

/// Fold constants and algebraic identities across every core's straight runs.
impl Kernel {
    pub fn algebraics(&mut self) -> Result<(), ttStatus> {
        let targeted = branch_targets(self);
        let fence = std::env::var_os("SKAM_NO_FENCE").is_none();
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            edit_core(self, core, &targeted, fence, &mut algebraics_run)?;
        }
        Ok(())
    }
}

pub(crate) fn cse_key(op: &Op, regs: &[u32; 32]) -> Option<Key> {
    match *op {
        Op::Li { value, .. } => Some(Key::Const(value)),
        Op::Lui { imm20, .. } => Some(Key::Lui(imm20)),
        Op::Addi { s, imm, .. } => {
            if s == reg::ZERO {
                Some(Key::Const(imm as u32))
            } else {
                Some(Key::Addi(regs[s as usize], imm))
            }
        }
        Op::IArith { op, a, b, .. } => {
            let (mut x, mut y) = (regs[a as usize], regs[b as usize]);
            if matches!(op, IOp::Add | IOp::Mul | IOp::And | IOp::Or | IOp::Xor | IOp::Eq | IOp::Ne | IOp::Max | IOp::Min) && x > y {
                std::mem::swap(&mut x, &mut y);
            }
            Some(Key::IArith(op as u8, x, y))
        }
        Op::Slli { s, shamt, .. } => Some(Key::Slli(regs[s as usize], shamt & 31)),
        Op::Srli { s, shamt, .. } => Some(Key::Srli(regs[s as usize], shamt & 31)),
        Op::Slti { s, imm, .. } => Some(Key::Slti(regs[s as usize], imm)),
        Op::Andi { s, imm, .. } => Some(Key::Andi(regs[s as usize], imm)),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Const(u32),
    Lui(u32),
    Addi(u32, i32),
    IArith(u8, u32, u32),
    Slli(u32, u32),
    Srli(u32, u32),
    Slti(u32, i32),
    Andi(u32, i32),
}
