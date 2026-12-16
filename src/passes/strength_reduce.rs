// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use crate::kernel::{Core, IOp, Kernel};
use crate::op::Op;
use crate::riscv::reg;

fn rbit(r: u8) -> u32 {
    if r < 32 { 1u32 << r } else { 0 }
}

fn reg_write(op: &Op) -> Option<u8> {
    match op {
        Op::Li { reg, .. }
        | Op::LoadArg { reg, .. }
        | Op::Lw { reg, .. }
        | Op::Increment { reg }
        | Op::LoadCoord { reg, .. }
        | Op::RoccPoll { reg, .. }
        | Op::L1PollNonZero { reg, .. }
        | Op::L1PollBelow { reg, .. } => Some(*reg),
        Op::Addi { d, .. } | Op::IArith { d, .. } | Op::Cmov { d, .. } => Some(*d),
        _ => None,
    }
}

fn reg_reads(op: &Op, out: &mut Vec<u8>) {
    match op {
        Op::SemPollBelow { bound, .. } | Op::SemWait { before: bound, .. } | Op::SemWaitNoGet { before: bound, .. } => out.push(*bound),
        Op::Sw { value, base, .. } => out.extend([*value, *base]),
        Op::Bne { a, b, .. } => out.extend([*a, *b]),
        Op::NiuReadsFlushed { issued, .. } => out.push(*issued),
        Op::NiuWritesFlushed { issued, .. } => out.push(*issued),
        Op::Increment { reg } | Op::LoopReg { reg } => out.push(*reg),
        Op::RoccPoll { .. } => {}
        Op::Addi { s, .. } => out.push(*s),
        Op::CmdbufWrReg { value, .. } => out.push(*value),
        Op::L1PollNonZero { base, .. } => out.push(*base),
        Op::L1PollBelow { base, bound, .. } => out.extend([*base, *bound]),
        Op::IfNonZero { cond } => out.push(*cond),
        Op::Lw { base, .. } => out.push(*base),
        Op::IArith { a, b, .. } => out.extend([*a, *b]),
        Op::Cmov { cond, a, b, .. } => out.extend([*cond, *a, *b]),
        Op::SetDmaReg { value, .. } => out.push(*value),
        Op::QuasarUnpackBase { extra: Some(r), .. } | Op::QuasarPackBase { extra: Some(r), .. } => out.push(*r),
        _ => {}
    }
}

fn hidden_gpr_writes(op: &Op, out: &mut Vec<u8>) {
    match op {
        Op::CbWait { .. } | Op::CbPop { .. } | Op::CbReserve { .. } | Op::CbPush { .. } => {
            out.extend([reg::T0, reg::T1, reg::T2, reg::T6]);
        }
        Op::NiuReadsFlushed { .. } | Op::NiuWritesFlushed { .. } => out.push(reg::T4),
        Op::L1Post { .. } | Op::L1WaitFree { .. } | Op::L1Wait { .. } => out.extend([reg::T0, reg::T1]),
        Op::SemPollBelow { .. } => out.extend([reg::T0, reg::T1, reg::T2]),
        Op::SemPostBare { .. } => out.push(reg::T0),
        Op::SetDmaReg { .. } => out.extend([reg::T1, reg::T2]),
        Op::MopSync | Op::TensixSync => out.extend([reg::T0, reg::T1]),
        Op::QuasarUnpackBase { .. } | Op::QuasarPackBase { .. } => out.extend([reg::T0, reg::T1, reg::T2]),
        _ => {}
    }
}

fn reads_mask(op: &Op) -> u32 {
    let mut rs = Vec::new();
    reg_reads(op, &mut rs);
    rs.into_iter().fold(0, |m, r| m | rbit(r))
}

fn writes_mask(op: &Op) -> u32 {
    let mut m = reg_write(op).map_or(0, rbit);
    let mut hs = Vec::new();
    hidden_gpr_writes(op, &mut hs);
    for r in hs {
        m |= rbit(r);
    }
    m
}

struct ROp {
    pos: usize,
    id: usize,
    op: Op,
}

enum RNode {
    Op(ROp),
    Loop { marker: ROp, end: ROp, body: Vec<RNode> },
    If { marker: ROp, end: ROp, body: Vec<RNode> },
    Repeat { marker: ROp, body: Vec<RNode> },
}

struct RParser {
    seq: Vec<(usize, Op)>,
    at: usize,
    next_id: usize,
}

impl RParser {
    fn op(&mut self) -> ROp {
        let (pos, op) = self.seq[self.at].clone();
        let id = self.next_id;
        self.next_id += 1;
        ROp { pos, id, op }
    }

    fn block(&mut self) -> Vec<RNode> {
        let mut nodes = Vec::new();
        while self.at < self.seq.len() {
            match self.seq[self.at].1 {
                Op::EndLoop | Op::EndIf => break,
                Op::Loop { .. } | Op::LoopReg { .. } => {
                    let marker = self.op();
                    self.at += 1;
                    let body = self.block();
                    assert!(matches!(self.seq.get(self.at).map(|x| &x.1), Some(Op::EndLoop)), "strength_reduce: loop without endloop");
                    let end = self.op();
                    self.at += 1;
                    nodes.push(RNode::Loop { marker, end, body });
                }
                Op::IfNonZero { .. } => {
                    let marker = self.op();
                    self.at += 1;
                    let body = self.block();
                    assert!(matches!(self.seq.get(self.at).map(|x| &x.1), Some(Op::EndIf)), "strength_reduce: if without endif");
                    let end = self.op();
                    self.at += 1;
                    nodes.push(RNode::If { marker, end, body });
                }
                Op::Repeat { len, .. } => {
                    let marker = self.op();
                    self.at += 1;
                    let mut body = Vec::with_capacity(usize::from(len));
                    for _ in 0..usize::from(len) {
                        assert!(self.at < self.seq.len(), "strength_reduce: repeat past stream");
                        body.push(RNode::Op(self.op()));
                        self.at += 1;
                    }
                    nodes.push(RNode::Repeat { marker, body });
                }
                _ => {
                    nodes.push(RNode::Op(self.op()));
                    self.at += 1;
                }
            }
        }
        nodes
    }
}

fn remove_dead_branches(nodes: &mut Vec<RNode>) {
    let mut i = 0;
    while i < nodes.len() {
        match &mut nodes[i] {
            RNode::Op(ro) => {
                if matches!(ro.op, Op::Bne { a, b, .. } if a == b) {
                    nodes.remove(i);
                    continue;
                }
            }
            RNode::Loop { body, .. } | RNode::If { body, .. } | RNode::Repeat { body, .. } => {
                remove_dead_branches(body);
            }
        }
        i += 1;
    }
}

fn prune_empty_loops(nodes: &mut Vec<RNode>) {
    let mut i = 0;
    while i < nodes.len() {
        match &mut nodes[i] {
            RNode::Loop { body, .. } => {
                prune_empty_loops(body);
                if body.is_empty() {
                    nodes.remove(i);
                    continue;
                }
            }
            RNode::If { body, .. } | RNode::Repeat { body, .. } => prune_empty_loops(body),
            RNode::Op(_) => {}
        }
        i += 1;
    }
}

struct Cell {
    reads: u32,
    writes: u32,
    succ: Vec<usize>,
    model: ModelOp,
}

/// What the deadlock checker's symbolic register model does with an op: it
/// evaluates `Li`, `LoadArg` and `IArith`, reads a register at `IfNonZero` and
/// `LoopReg`, and leaves every other destination untouched. A rewrite that
/// changes an `IArith` into an op the model does not evaluate must therefore
/// keep the model-visible dependence set unchanged; `sens_out` is the register
/// set whose value can reach a control read through that model.
enum ModelOp {
    Control(u8),
    Handled(u8),
    Unhandled,
}

struct Live {
    by_id: HashMap<usize, (u32, u32)>,
    sens_out: HashMap<usize, u32>,
}

fn model_op(op: &Op) -> ModelOp {
    match op {
        Op::IfNonZero { cond } => ModelOp::Control(*cond),
        Op::LoopReg { reg } => ModelOp::Control(*reg),
        Op::Li { reg, .. } | Op::LoadArg { reg, .. } => ModelOp::Handled(*reg),
        Op::IArith { d, .. } => ModelOp::Handled(*d),
        _ => ModelOp::Unhandled,
    }
}

fn build_cfg(nodes: &[RNode], next: usize, cells: &mut Vec<Cell>, ids: &mut HashMap<usize, usize>) -> usize {
    let mut cur = next;
    for node in nodes.iter().rev() {
        match node {
            RNode::Op(ro) => {
                let idx = cells.len();
                cells.push(Cell { reads: reads_mask(&ro.op), writes: writes_mask(&ro.op), succ: vec![cur], model: model_op(&ro.op) });
                ids.insert(ro.id, idx);
                cur = idx;
            }
            RNode::If { marker, body, .. } => {
                let idx = cells.len();
                cells.push(Cell { reads: 0, writes: 0, succ: Vec::new(), model: ModelOp::Unhandled });
                ids.insert(marker.id, idx);
                let body_entry = build_cfg(body, next, cells, ids);
                cells[idx] = Cell { reads: reads_mask(&marker.op), writes: writes_mask(&marker.op), succ: vec![body_entry, next], model: model_op(&marker.op) };
                cur = idx;
            }
            RNode::Loop { marker, body, .. } | RNode::Repeat { marker, body, .. } => {
                let idx = cells.len();
                cells.push(Cell { reads: 0, writes: 0, succ: Vec::new(), model: ModelOp::Unhandled });
                ids.insert(marker.id, idx);
                let body_entry = build_cfg(body, idx, cells, ids);
                cells[idx] = Cell { reads: reads_mask(&marker.op), writes: writes_mask(&marker.op), succ: vec![body_entry, next], model: model_op(&marker.op) };
                cur = idx;
            }
        }
    }
    cur
}

fn liveness(nodes: &[RNode]) -> Live {
    let mut cells = vec![Cell { reads: 0, writes: 0, succ: Vec::new(), model: ModelOp::Unhandled }];
    let mut ids = HashMap::new();
    build_cfg(nodes, 0, &mut cells, &mut ids);
    let n = cells.len();
    let mut live_in = vec![0u32; n];
    loop {
        let mut changed = false;
        for c in 0..n {
            let mut out = 0u32;
            for &s in &cells[c].succ {
                out |= live_in[s];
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
        for &s in &cells[c].succ {
            out |= live_in[s];
        }
        live_out[c] = out;
    }
    let mut sens_in = vec![0u32; n];
    loop {
        let mut changed = false;
        for c in 0..n {
            let mut out = 0u32;
            for &s in &cells[c].succ {
                out |= sens_in[s];
            }
            let inn = match cells[c].model {
                ModelOp::Control(reg) => out | rbit(reg),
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
        for &s in &cells[c].succ {
            out |= sens_in[s];
        }
        sens_out_cell[c] = out;
    }
    let mut by_id = HashMap::new();
    let mut sens_out = HashMap::new();
    for (id, c) in ids {
        by_id.insert(id, (live_in[c], live_out[c]));
        sens_out.insert(id, sens_out_cell[c]);
    }
    Live { by_id, sens_out }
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

fn fold_runs(nodes: &mut Vec<RNode>, live: &Live) {
    let mut i = 0;
    while i < nodes.len() {
        if !matches!(nodes[i], RNode::Op(_)) {
            match &mut nodes[i] {
                RNode::Loop { body, .. } | RNode::If { body, .. } | RNode::Repeat { body, .. } => fold_runs(body, live),
                RNode::Op(_) => {}
            }
            i += 1;
            continue;
        }
        let start = i;
        while i < nodes.len() && matches!(nodes[i], RNode::Op(_)) {
            i += 1;
        }
        let end = i;
        let mut plans: Vec<(usize, usize, Op)> = Vec::new();
        let mut used_targets: HashSet<usize> = HashSet::new();
        for li in 0..(end - start) {
            let (reg_val, value) = match &nodes[start + li] {
                RNode::Op(ro) => match ro.op {
                    Op::Li { reg, value } => (reg, value),
                    _ => continue,
                },
                _ => unreachable!(),
            };
            if reg_val == 0 {
                continue;
            }
            for j in (li + 1)..(end - start) {
                let RNode::Op(ro) = &nodes[start + j] else { unreachable!() };
                let rm = reads_mask(&ro.op);
                let wm = writes_mask(&ro.op);
                if (rm & rbit(reg_val)) != 0 {
                    if used_targets.contains(&j) {
                        break;
                    }
                    if let Some((dst, new_op)) = fold_add_sub(&ro.op, reg_val, value) {
                        let dead = dst == reg_val || live.by_id.get(&ro.id).is_some_and(|(_, out)| (out & rbit(reg_val)) == 0);
                        let sensitive = live.sens_out.get(&ro.id).is_some_and(|m| (*m & rbit(dst)) != 0);
                        if dead && !sensitive {
                            plans.push((li, j, new_op));
                            used_targets.insert(j);
                        }
                    }
                    break;
                }
                if (wm & rbit(reg_val)) != 0 {
                    break;
                }
            }
        }
        if !plans.is_empty() {
            for (_, target, new_op) in &plans {
                let RNode::Op(ro) = &mut nodes[start + *target] else { unreachable!() };
                ro.op = new_op.clone();
            }
            let mut removes: Vec<usize> = plans.iter().map(|(li, _, _)| start + *li).collect();
            removes.sort_unstable();
            removes.dedup();
            for at in removes.into_iter().rev() {
                nodes.remove(at);
            }
        }
    }
}

fn max_open_loops(nodes: &[RNode]) -> usize {
    let mut best = 0usize;
    for node in nodes {
        match node {
            RNode::Loop { body, .. } => best = best.max(1 + max_open_loops(body)),
            RNode::If { body, .. } | RNode::Repeat { body, .. } => best = best.max(max_open_loops(body)),
            RNode::Op(_) => {}
        }
    }
    best
}

fn hidden_loop_pair_mask(core: Core, max_loops: usize) -> u32 {
    let pairs: &[(u8, u8)] = match core {
        Core::Reader | Core::Writer => &crate::passes::lower::MOVER_PAIRS,
        Core::Unpack | Core::Math | Core::Pack => &crate::passes::lower::COMPUTE_PAIRS,
    };
    let mut m = 0;
    for (a, b) in pairs.iter().take(max_loops) {
        m |= rbit(*a) | rbit(*b);
    }
    m
}

fn fold_addi_runs(nodes: &mut Vec<RNode>, live: &Live, core: Core, max_loops: usize) {
    let mut i = 0;
    while i < nodes.len() {
        if matches!(nodes[i], RNode::Op(_)) {
            let start = i;
            while i < nodes.len() && matches!(nodes[i], RNode::Op(_)) {
                i += 1;
            }
            fold_addi_run_slice(nodes, start, i, live, core, max_loops);
            continue;
        }
        match &mut nodes[i] {
            RNode::Loop { body, .. } | RNode::If { body, .. } | RNode::Repeat { body, .. } => fold_addi_runs(body, live, core, max_loops),
            RNode::Op(_) => {}
        }
        i += 1;
    }
}

fn fold_addi_run_slice(nodes: &mut Vec<RNode>, start: usize, end: usize, live: &Live, core: Core, max_loops: usize) {
    struct Plan {
        at: usize,
        len: usize,
        ops: Vec<Op>,
    }
    let mut plans: Vec<Plan> = Vec::new();
    let mut p = start;
    while p < end {
        let (r, imm) = match &nodes[p] {
            RNode::Op(ro) => match ro.op {
                Op::Addi { d, s, imm } if d == s && d != 0 => (d, imm),
                _ => {
                    p += 1;
                    continue;
                }
            },
            _ => unreachable!(),
        };
        let mut q = p + 1;
        let mut total = imm;
        let mut overflow = false;
        while q < end {
            let RNode::Op(ro) = &nodes[q] else { unreachable!() };
            match ro.op {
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
            let last_id = match &nodes[q - 1] {
                RNode::Op(ro) => Some(ro.id),
                _ => None,
            };
            if total == 0 {
                plans.push(Plan { at: p, len: k, ops: Vec::new() });
            } else if (-2048..=2047).contains(&total) {
                plans.push(Plan { at: p, len: k, ops: vec![Op::Addi { d: r, s: r, imm: total }] });
            } else if k >= 4 && matches!(core, Core::Reader | Core::Writer) && total != i32::MIN {
                let mag = total.unsigned_abs();
                if mag <= i32::MAX as u32 {
                    let mut reserved = hidden_loop_pair_mask(core, max_loops);
                    for rr in [reg::ZERO, reg::A0, reg::A6, reg::T3, reg::T5, reg::SP, 1, 3, 4] {
                        reserved |= rbit(rr);
                    }
                    let line = last_id.and_then(|id| live.by_id.get(&id).copied()).map_or(u32::MAX, |(_, out)| out);
                    let sensitive = last_id.and_then(|id| live.sens_out.get(&id).copied()).unwrap_or(0);
                    let tmp = if (sensitive & rbit(r)) == 0 {
                        (0..32u8).find(|t| *t != r && (reserved & rbit(*t)) == 0 && (line & rbit(*t)) == 0)
                    } else {
                        None
                    };
                    if let Some(tmp) = tmp {
                        let opk = if total > 0 { IOp::Add } else { IOp::Sub };
                        plans.push(Plan { at: p, len: k, ops: vec![Op::Li { reg: tmp, value: mag }, Op::IArith { op: opk, d: r, a: r, b: tmp }] });
                    }
                }
            }
        }
        p = q;
    }
    for plan in plans.into_iter().rev() {
        let new_len = plan.ops.len();
        for (j, op) in plan.ops.into_iter().enumerate() {
            if let RNode::Op(ro) = &mut nodes[plan.at + j] {
                ro.op = op;
            }
        }
        if plan.len > new_len {
            nodes.drain(plan.at + new_len..plan.at + plan.len);
        }
    }
}

fn flatten(nodes: &[RNode], out: &mut Vec<(usize, Op)>) {
    for node in nodes {
        match node {
            RNode::Op(ro) => out.push((ro.pos, ro.op.clone())),
            RNode::Loop { marker, end, body } => {
                out.push((marker.pos, marker.op.clone()));
                flatten(body, out);
                out.push((end.pos, end.op.clone()));
            }
            RNode::If { marker, end, body } => {
                out.push((marker.pos, marker.op.clone()));
                flatten(body, out);
                out.push((end.pos, end.op.clone()));
            }
            RNode::Repeat { marker, body } => {
                out.push((marker.pos, marker.op.clone()));
                flatten(body, out);
            }
        }
    }
}

/// Replace `Mul`/`Div`/`Rem` by a constant power of two with a shift or a mask,
/// remove loops whose bodies are empty, drop branches whose operands are equal
/// (a `bne x, x` is never taken), and fold a same-block literal `li` plus
/// `add`/`sub` into the hardware's `addi` when the literal dies at that use.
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
        let original = self.snapshot();
        let mut present: HashMap<usize, Op> = HashMap::new();
        let mut changed = false;
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            let seq: Vec<(usize, Op)> = original
                .iter()
                .enumerate()
                .filter(|(_, (c, op))| *c == core && !matches!(op, Op::Semset { .. }))
                .map(|(at, (_, op))| (at, op.clone()))
                .collect();
            if seq.is_empty() {
                continue;
            }
            let mut parser = RParser { seq, at: 0, next_id: 0 };
            let mut nodes = parser.block();
            assert_eq!(parser.at, parser.seq.len(), "strength_reduce: core stream ends on closing marker");
            remove_dead_branches(&mut nodes);
            prune_empty_loops(&mut nodes);
            let live = liveness(&nodes);
            fold_runs(&mut nodes, &live);
            let max_loops = max_open_loops(&nodes);
            let live = liveness(&nodes);
            fold_addi_runs(&mut nodes, &live, core, max_loops);
            let mut flat = Vec::new();
            flatten(&nodes, &mut flat);
            for (pos, op) in flat {
                present.insert(pos, op);
            }
            changed = true;
        }
        if !changed {
            return;
        }
        let mut out = Vec::with_capacity(original.len());
        for (at, (core, op)) in original.into_iter().enumerate() {
            if matches!(op, Op::Semset { .. }) {
                out.push((core, op));
                continue;
            }
            if let Some(new_op) = present.remove(&at) {
                out.push((core, new_op));
            }
        }
        self.set_ops(out);
    }
}
