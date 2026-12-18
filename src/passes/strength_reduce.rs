// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use crate::kernel::{Core, IOp, Kernel};
use crate::op::Op;
use crate::riscv::reg;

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
        Op::Addi { d, .. } | Op::IArith { d, .. } | Op::Lui { d, .. } => Some(*d),
        Op::Jal { d, .. } | Op::VirtJal { d, .. } if *d != 0 => Some(*d),
        _ => None,
    }
}

fn each_reg_read(op: &Op, mut f: impl FnMut(u8)) {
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
        Op::Addi { s, .. } => f(*s),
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
        _ => {}
    }
}

pub(crate) fn reads_mask(op: &Op) -> u32 {
    let mut m = 0u32;
    each_reg_read(op, |r| m |= rbit(r));
    m
}

pub(crate) fn writes_mask(op: &Op) -> u32 {
    let mut m = reg_write(op).map_or(0, rbit);
    each_hidden_write(op, |r| m |= rbit(r));
    m
}

struct ROp {
    pos: usize,
    id: crate::kernel::OpId,
    op: Op,
    reads: u32,
    writes: u32,
}

fn remove_dead_branches(ops: &mut Vec<ROp>) {
    ops.retain(|ro| !matches!(ro.op, Op::Bne { a, b, .. } if a == b));
}

struct Cell {
    reads: u32,
    writes: u32,
    succ: [usize; 2],
    nsucc: u8,
    model: ModelOp,
}

/// What the deadlock checker's symbolic register model does with an op: it
/// evaluates `Li`, `Addi`, `LoadArg`, `IArith` and `Lui`, computes branch
/// guards from their read registers, and leaves every other destination
/// untouched. A rewrite that changes an `IArith` into an op the model does not
/// evaluate must therefore keep the model-visible dependence set unchanged;
/// `sens_out` is the register set whose value can reach a control read through
/// that model.
enum ModelOp {
    Control,
    Handled(u8),
    Unhandled,
}

struct Live {
    by_id: HashMap<crate::kernel::OpId, (u32, u32)>,
    sens_out: HashMap<crate::kernel::OpId, u32>,
}

fn model_op(op: &Op) -> ModelOp {
    match op {
        Op::Li { reg, .. } | Op::LoadArg { reg, .. } | Op::Addi { d: reg, .. } | Op::IArith { d: reg, .. } | Op::Lui { d: reg, .. } => ModelOp::Handled(*reg),
        Op::Jal { d, .. } | Op::VirtJal { d, .. } if *d != 0 => ModelOp::Handled(*d),
        Op::Jal { .. } | Op::VirtJal { .. } => ModelOp::Unhandled,
        Op::Bne { .. } | Op::Beq { .. } | Op::Bltu { .. } | Op::Bgeu { .. } | Op::VirtBne { .. } | Op::VirtBgeu { .. } => ModelOp::Control,
        _ => ModelOp::Unhandled,
    }
}

fn is_control(op: &Op) -> bool {
    matches!(
        op,
        Op::Bne { .. } | Op::Beq { .. } | Op::Bltu { .. } | Op::Bgeu { .. } | Op::Jal { .. } | Op::VirtBne { .. } | Op::VirtBgeu { .. } | Op::VirtJal { .. }
    )
}

/// Instruction words the raw control ops around a branch occupy. Raw branches
/// come from scalar selects (`bne +12; addi; jal +8; addi`) and short spins
/// (`lw; bne -4`); every op between branch and target there is one word, and
/// a multiword scalar op keeps its hardware length.
fn branch_word_len(op: &Op) -> usize {
    match op {
        Op::Li { .. } => 2,
        Op::LoadCoord { .. } => 3,
        Op::IArith { op: IOp::Eq | IOp::Ne, .. } => 2,
        Op::VirtBne { .. } | Op::VirtBgeu { .. } => 2,
        _ => 1,
    }
}

fn raw_target(ops: &[ROp], i: usize, imm: i32) -> Option<usize> {
    if imm % 4 != 0 {
        return None;
    }
    let delta = imm / 4;
    if delta == 0 {
        return Some(i);
    }
    if delta > 0 {
        // The immediate is a byte offset from the branch PC and the first op
        // after the branch starts at word offset 1, so the skipped ops between
        // branch and target span imm/4 - 1 words.
        let want = delta - 1;
        let mut acc = 0i32;
        let mut j = i + 1;
        while j < ops.len() {
            if acc == want {
                return Some(j);
            }
            acc += branch_word_len(&ops[j].op) as i32;
            j += 1;
            if acc > want {
                return None;
            }
        }
        // The target fell at or past the end of the sequence; refuse it.
        None
    } else {
        let want = -delta;
        let mut acc = 0i32;
        let mut j = i;
        while j > 0 {
            j -= 1;
            acc += branch_word_len(&ops[j].op) as i32;
            if acc == want {
                return Some(j);
            }
            if acc > want {
                return None;
            }
        }
        None
    }
}

/// The control successors of op `i`: (branch target, falls through).
fn control_succ(ops: &[ROp], i: usize, by_id: &HashMap<crate::kernel::OpId, usize>) -> Option<(Option<usize>, bool)> {
    let id_idx = |id| by_id.get(&id).copied();
    match ops[i].op {
        Op::VirtBne { target, .. } | Op::VirtBgeu { target, .. } => Some((id_idx(target), true)),
        Op::VirtJal { target, .. } => Some((id_idx(target), false)),
        Op::Bne { imm, .. } | Op::Beq { imm, .. } | Op::Bltu { imm, .. } | Op::Bgeu { imm, .. } => Some((raw_target(ops, i, imm), true)),
        Op::Jal { imm, .. } => Some((raw_target(ops, i, imm), false)),
        _ => None,
    }
}

fn liveness(ops: &[ROp]) -> Live {
    let n = ops.len();
    let mut by_id: HashMap<crate::kernel::OpId, usize> = HashMap::new();
    for (i, ro) in ops.iter().enumerate() {
        by_id.insert(ro.id, i);
    }
    let cells: Vec<Cell> = ops
        .iter()
        .enumerate()
        .map(|(i, ro)| {
            let mut succ = [0usize; 2];
            let mut nsucc = 0usize;
            let mut add = |s: usize| {
                if !succ[..nsucc].contains(&s) {
                    succ[nsucc] = s;
                    nsucc += 1;
                }
            };
            match control_succ(ops, i, &by_id) {
                Some((target, fallthrough)) => {
                    if let Some(t) = target {
                        add(t);
                    }
                    if fallthrough && i + 1 < n {
                        add(i + 1);
                    }
                }
                None => {
                    if i + 1 < n {
                        add(i + 1);
                    }
                }
            }
            Cell { reads: ro.reads, writes: ro.writes, succ, nsucc: nsucc as u8, model: model_op(&ro.op) }
        })
        .collect();
    let mut live_in = vec![0u32; n];
    loop {
        let mut changed = false;
        for c in (0..n).rev() {
            let mut out = 0u32;
            for k in 0..usize::from(cells[c].nsucc) {
                out |= live_in[cells[c].succ[k]];
            }
            let inn = cells[c].reads | (out & !cells[c].writes);
            if inn != live_in[c] {
                live_in[c] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut live_out = vec![0u32; n];
    for c in 0..n {
        let mut out = 0u32;
        for k in 0..usize::from(cells[c].nsucc) {
            out |= live_in[cells[c].succ[k]];
        }
        live_out[c] = out;
    }
    let mut sens_in = vec![0u32; n];
    loop {
        let mut changed = false;
        for c in (0..n).rev() {
            let mut out = 0u32;
            for k in 0..usize::from(cells[c].nsucc) {
                out |= sens_in[cells[c].succ[k]];
            }
            let inn = match cells[c].model {
                ModelOp::Control => out | cells[c].reads,
                ModelOp::Handled(dst) => {
                    if (out & rbit(dst)) != 0 {
                        (out & !rbit(dst)) | cells[c].reads
                    } else {
                        out
                    }
                }
                ModelOp::Unhandled => out,
            };
            if inn != sens_in[c] {
                sens_in[c] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut sens_out_cell = vec![0u32; n];
    for c in 0..n {
        let mut out = 0u32;
        for k in 0..usize::from(cells[c].nsucc) {
            out |= sens_in[cells[c].succ[k]];
        }
        sens_out_cell[c] = out;
    }
    let mut by_id_out = HashMap::new();
    let mut sens_out = HashMap::new();
    for (id, c) in by_id {
        by_id_out.insert(id, (live_in[c], live_out[c]));
        sens_out.insert(id, sens_out_cell[c]);
    }
    Live { by_id: by_id_out, sens_out }
}

fn fold_add_sub(op: &Op, reg_val: u8, value: u32) -> Option<(u8, Op)> {
    let Op::IArith { op, d, a, b } = *op else {
        return None;
    };
    match op {
        IOp::Add => {
            let (other, imm) = if a == reg_val && b != reg_val {
                (b, value as i32)
            } else if b == reg_val && a != reg_val {
                (a, value as i32)
            } else {
                return None;
            };
            if !(-2048..=2047).contains(&imm) {
                return None;
            }
            Some((d, Op::Addi { d, s: other, imm }))
        }
        IOp::Sub => {
            if b != reg_val || a == reg_val {
                return None;
            }
            let c = value as i32;
            let imm = c.checked_neg()?;
            if !(-2048..=2047).contains(&imm) {
                return None;
            }
            Some((d, Op::Addi { d, s: a, imm }))
        }
        _ => None,
    }
}

/// The maximal straight-line runs: no control op inside, and no branch lands
/// on an op between the run's first and last element.
fn blocks(ops: &[ROp]) -> Vec<(usize, usize)> {
    let n = ops.len();
    let by_id: HashMap<crate::kernel::OpId, usize> = ops.iter().enumerate().map(|(i, ro)| (ro.id, i)).collect();
    let mut target = vec![false; n];
    for i in 0..n {
        if let Some((Some(t), _)) = control_succ(ops, i, &by_id) {
            if t < n {
                target[t] = true;
            }
        }
    }
    let mut runs = Vec::new();
    let mut start = 0usize;
    for i in 0..n {
        if is_control(&ops[i].op) {
            if start < i {
                runs.push((start, i));
            }
            start = i + 1;
            continue;
        }
        if i > start && target[i] {
            runs.push((start, i));
            start = i;
        }
    }
    if start < n {
        runs.push((start, n));
    }
    runs
}

fn fold_runs(ops: &mut Vec<ROp>, live: &Live, runs: &[(usize, usize)]) {
    let mut removes: Vec<usize> = Vec::new();
    let mut plans: Vec<(usize, usize, Op)> = Vec::new();
    let mut used_targets: HashSet<usize> = HashSet::new();
    let mut touches_by_reg: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    // Runs are processed in reverse so an earlier run's removals do not shift
    // the indices of a later one.
    for &(start, end) in runs.iter().rev() {
        plans.clear();
        used_targets.clear();
        for touch in &mut touches_by_reg {
            touch.clear();
        }
        for (j, ro) in ops.iter().enumerate().take(end).skip(start) {
            let mut mask = ro.reads | ro.writes;
            while mask != 0 {
                let reg = mask.trailing_zeros() as usize;
                touches_by_reg[reg].push(j);
                mask &= mask - 1;
            }
        }
        for li in start..end {
            let (reg_val, value) = match ops[li].op {
                Op::Li { reg, value } => (reg, value),
                _ => continue,
            };
            if reg_val == 0 {
                continue;
            }
            let touches = &touches_by_reg[usize::from(reg_val)];
            let next = touches.partition_point(|&j| j <= li);
            let Some(&j) = touches.get(next) else {
                continue;
            };
            let ro = &ops[j];
            if (ro.reads & rbit(reg_val)) != 0 {
                if used_targets.contains(&j) {
                    continue;
                }
                if let Some((dst, new_op)) = fold_add_sub(&ro.op, reg_val, value) {
                    let dead = dst == reg_val || live.by_id.get(&ro.id).is_some_and(|(_, out)| (out & rbit(reg_val)) == 0);
                    let sensitive = live.sens_out.get(&ro.id).is_some_and(|m| (*m & rbit(dst)) != 0);
                    if dead && !sensitive {
                        plans.push((li, j, new_op));
                        used_targets.insert(j);
                    }
                }
            }
        }
        for (_, target, new_op) in &plans {
            ops[*target].op = new_op.clone();
            ops[*target].reads = reads_mask(new_op);
            ops[*target].writes = writes_mask(new_op);
        }
        removes.extend(plans.iter().map(|(li, _, _)| *li));
    }
    let mut keep = vec![true; ops.len()];
    for at in removes {
        keep[at] = false;
    }
    let mut i = 0usize;
    ops.retain(|_| {
        let k = keep[i];
        i += 1;
        k
    });
}

fn max_open_loops(ops: &[ROp]) -> usize {
    let by_id: HashMap<crate::kernel::OpId, usize> = ops.iter().enumerate().map(|(i, ro)| (ro.id, i)).collect();
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for i in 0..ops.len() {
        if let Some((Some(t), _)) = control_succ(ops, i, &by_id) {
            if t <= i {
                loops.push((t, i));
            }
        }
    }
    let mut diff = vec![0i32; ops.len() + 1];
    for (a, b) in loops {
        diff[a] += 1;
        diff[b + 1] -= 1;
    }
    let mut cur = 0i32;
    let mut best = 0usize;
    for d in diff {
        cur += d;
        best = best.max(cur.max(0) as usize);
    }
    best
}

fn hidden_loop_pair_mask(core: Core, max_loops: usize) -> u32 {
    let pairs: &[(u8, u8)] = match core {
        Core::Reader | Core::Writer => &crate::lower::MOVER_PAIRS,
        Core::Unpack | Core::Math | Core::Pack => &crate::lower::COMPUTE_PAIRS,
    };
    let mut m = 0;
    for (a, b) in pairs.iter().take(max_loops) {
        m |= rbit(*a) | rbit(*b);
    }
    m
}

fn fold_addi_runs(ops: &mut Vec<ROp>, live: &Live, core: Core, max_loops: usize, runs: &[(usize, usize)]) {
    let mut plans: Vec<(usize, usize, Vec<Op>)> = Vec::new();
    for &(start, end) in runs.iter().rev() {
        collect_addi_plans(ops, start, end, live, core, max_loops, &mut plans);
    }
    let mut keep = vec![true; ops.len()];
    let mut removed = false;
    for (at, len, new_ops) in plans {
        let new_len = new_ops.len();
        for (j, op) in new_ops.into_iter().enumerate() {
            ops[at + j].op = op;
        }
        if len > new_len {
            removed = true;
            for j in new_len..len {
                keep[at + j] = false;
            }
        }
    }
    if removed {
        let mut i = 0usize;
        ops.retain(|_| {
            let k = keep[i];
            i += 1;
            k
        });
    }
}

fn collect_addi_plans(ops: &[ROp], start: usize, end: usize, live: &Live, core: Core, max_loops: usize, plans: &mut Vec<(usize, usize, Vec<Op>)>) {
    let mut p = start;
    while p < end {
        let (r, imm) = match ops[p].op {
            Op::Addi { d, s, imm } if d == s && d != 0 => (d, imm),
            _ => {
                p += 1;
                continue;
            }
        };
        let mut q = p + 1;
        let mut total = imm;
        let mut overflow = false;
        while q < end {
            match ops[q].op {
                Op::Addi { d, s, imm: next_imm } if d == r && s == r => {
                    match total.checked_add(next_imm) {
                        Some(v) => total = v,
                        None => {
                            overflow = true;
                            break;
                        }
                    }
                    q += 1;
                }
                _ => break,
            }
        }
        let k = q - p;
        if k >= 2 && !overflow {
            let last_id = ops[q - 1].id;
            if total == 0 {
                plans.push((p, k, Vec::new()));
            } else if (-2048..=2047).contains(&total) {
                plans.push((p, k, vec![Op::Addi { d: r, s: r, imm: total }]));
            } else if k >= 4 && matches!(core, Core::Reader | Core::Writer) && total != i32::MIN {
                let mag = total.unsigned_abs();
                if mag <= i32::MAX as u32 {
                    let mut reserved = hidden_loop_pair_mask(core, max_loops);
                    for rr in [reg::ZERO, reg::A0, reg::A6, reg::T3, reg::T5, reg::SP, 1, 3, 4] {
                        reserved |= rbit(rr);
                    }
                    let line = live.by_id.get(&last_id).copied().map_or(u32::MAX, |(_, out)| out);
                    let sensitive = live.sens_out.get(&last_id).copied().unwrap_or(0);
                    let tmp = if (sensitive & rbit(r)) == 0 {
                        (0..32u8).find(|t| *t != r && (reserved & rbit(*t)) == 0 && (line & rbit(*t)) == 0)
                    } else {
                        None
                    };
                    if let Some(tmp) = tmp {
                        let opk = if total > 0 { IOp::Add } else { IOp::Sub };
                        plans.push((p, k, vec![Op::Li { reg: tmp, value: mag }, Op::IArith { op: opk, d: r, a: r, b: tmp }]));
                    }
                }
            }
        }
        p = q;
    }
}

/// Replace `Mul`/`Div`/`Rem` by a constant power of two with a shift or a mask,
/// drop branches whose operands are equal (a `bne x, x` is never taken), and
/// fold a same-block literal `li` plus `add`/`sub` into the hardware's `addi`
/// when the literal dies at that use.
impl Kernel {
    fn strength_reduce_pow2(&mut self) {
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

    pub fn strength_reduce(&mut self) {
        self.strength_reduce_pow2();
        let ids: Vec<crate::kernel::OpId> = self.ops().map(|(id, _)| id).collect();
        let semset: Vec<bool> = self.ops().map(|(_, op)| matches!(op, Op::Semset { .. })).collect();
        let mut present: Vec<Option<Op>> = vec![None; ids.len()];
        let mut changed = false;
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            let mut ops: Vec<ROp> = self
                .positional()
                .enumerate()
                .filter(|(_, (c, op))| *c == core && !matches!(op, Op::Semset { .. }))
                .map(|(pos, (_, op))| ROp { pos, id: ids[pos], op: op.clone(), reads: reads_mask(op), writes: writes_mask(op) })
                .collect();
            if ops.is_empty() {
                continue;
            }
            remove_dead_branches(&mut ops);
            let live = liveness(&ops);
            let runs = blocks(&ops);
            fold_runs(&mut ops, &live, &runs);
            let live = liveness(&ops);
            let runs = blocks(&ops);
            let max_loops = max_open_loops(&ops);
            fold_addi_runs(&mut ops, &live, core, max_loops, &runs);
            for ro in ops {
                present[ro.pos] = Some(ro.op);
            }
            changed = true;
        }
        if !changed {
            return;
        }
        for (at, &is_semset) in semset.iter().enumerate() {
            if is_semset {
                continue;
            }
            if let Some(new_op) = present[at].take() {
                *self.at_mut(ids[at]) = new_op;
            } else {
                self.unlink_op(ids[at]);
            }
        }
    }
}
