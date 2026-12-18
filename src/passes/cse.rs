// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! General machine-IR CSE and copy propagation.
//!
//! Within each straight-line run, pure scalar ops are value-numbered by their
//! operation and current operand value ids. A repeated expression becomes a
//! move from the register still holding its value; a move whose destination is
//! overwritten before any read is eliminated by copy propagation. Ops are
//! classified by `algebraics`: reads/writes masks, pure scalar and control
//! barriers, so the same pass covers every core.

use std::collections::HashMap;

use crate::kernel::{Core, Kernel, Op, OpId};
use crate::passes::algebraics::{Key, branch_targets, cse_key, edit_core, is_pure_scalar, literal, move_source, rbit, reads_mask, reg_write, writes_mask};
use crate::passes::licm::subst_reads;
use crate::riscv::reg;
use crate::status::ttStatus;

fn rocc_wr_reg_operand_zero(op: &Op) -> bool {
    matches!(op, Op::CmdbufWrReg { value: reg::ZERO, .. })
}

/// Copy propagation: delete a move whose destination is overwritten before any
/// read, or rename reads up to the overwrite to the source.
fn copy_prop_run(run: &mut Vec<(OpId, Op)>, write_pos: &mut [Vec<usize>; 32], read_pos: &mut [Vec<usize>; 32]) -> bool {
    for pos in write_pos.iter_mut().chain(read_pos.iter_mut()) {
        pos.clear();
    }
    for (j, (_, op)) in run.iter().enumerate() {
        let mut w = writes_mask(op);
        while w != 0 {
            write_pos[w.trailing_zeros() as usize].push(j);
            w &= w - 1;
        }
        let mut r = reads_mask(op);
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
            let Some(new_op) = subst_reads(old, dest, src) else {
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

/// Value-number pure scalar ops and replace repeats with a move from the
/// register still holding the value.
fn value_cse_run(run: &mut Vec<(OpId, Op)>) -> bool {
    let mut regs: [u32; 32] = [0; 32];
    let mut next = 1u32;
    regs[reg::ZERO as usize] = 0;
    for slot in regs.iter_mut().skip(1) {
        *slot = next;
        next += 1;
    }
    let mut table: HashMap<Key, u32> = HashMap::new();
    let mut changed = false;
    let mut i = 0;
    while i < run.len() {
        let op = run[i].1.clone();
        if is_pure_scalar(&op) {
            let Some(dst) = reg_write(&op) else {
                i += 1;
                continue;
            };
            if dst != reg::ZERO {
                if literal(&op).is_some() {
                    regs[dst as usize] = next;
                    next += 1;
                    i += 1;
                    continue;
                }
                let Some(key) = cse_key(&op, &regs) else {
                    regs[dst as usize] = next;
                    next += 1;
                    i += 1;
                    continue;
                };
                if let Some(&id) = table.get(&key)
                    && let Some(holder) = (0..32u8).find(|&r| regs[r as usize] == id)
                {
                    if holder == dst {
                        run.remove(i);
                        changed = true;
                        continue;
                    }
                    run[i].1 = Op::Addi { d: dst, s: holder, imm: 0 };
                    regs[dst as usize] = id;
                    changed = true;
                    i += 1;
                    continue;
                }
                let id = next;
                next += 1;
                table.insert(key, id);
                regs[dst as usize] = id;
            }
        } else {
            let w = writes_mask(&op);
            for r in 1..32u8 {
                if (w & rbit(r)) != 0 {
                    regs[r as usize] = next;
                    next += 1;
                }
            }
        }
        i += 1;
    }
    changed
}

fn cse_run(run: &mut Vec<(OpId, Op)>) {
    let budget = run.len() + 64;
    let mut write_pos: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    let mut read_pos: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    for _ in 0..budget {
        let mut changed = false;
        if value_cse_run(run) {
            changed = true;
        }
        let has_move = run.iter().any(|(_, op)| move_source(op).is_some_and(|(dest, _)| dest != reg::ZERO && dest < 32));
        if has_move && copy_prop_run(run, &mut write_pos, &mut read_pos) {
            changed = true;
        }
        if !changed {
            return;
        }
    }
    unreachable!("cse: a straight run did not converge in {budget} iterations");
}

impl Kernel {
    pub fn cse(&mut self) -> Result<(), ttStatus> {
        let targeted = branch_targets(self);
        let fence = std::env::var_os("SKAM_NO_FENCE").is_none();
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            edit_core(self, core, &targeted, fence, &mut cse_run)?;
        }
        Ok(())
    }
}
