// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The deadlock model: can a launch of this machine kernel finish?
//!
//! A launch runs five programs at once — the reader and writer on their movers,
//! the unpacker, math and packer on Tensix's three threads — and they wait on
//! each other through the circular-buffer counters and the sync unit's
//! semaphores. A program whose waits form a cycle does not fail: every one of
//! the five sits in a `while` loop on L1 until the firmware's watchdog gives up,
//! and the board is left with five stranded cores.
//!
//! This module is that state machine, without the silicon: the cbs' counters,
//! the semaphores' values and each role's program counter. It steps the five
//! roles in a fair round-robin; when a whole pass makes no progress every role
//! is blocked, which is a deadlock no scheduling can avoid. It is a
//! reachability check, not a heuristic: the ops a role executes when it *is*
//! runnable are its own program, and "runnable" is exactly what the hardware
//! admits.
//!
//! `SKAM_DEBUG=4` prints the state a stall reached (see [`crate::debug`]).

use std::collections::{BTreeMap, HashMap};

use crate::kernel::{Core, Kernel, Op, OpId};
use crate::passes::algebraics::literal;
use crate::status::ttStatus;

/// The counter of one circular buffer.
///
/// `received` and `acked` are the two 16-bit halves of one L1 word
/// (`riscv.rs::cb::COUNTERS`), so every step masks to 16 bits: the model has to
/// wrap at 65,536 exactly where the halfwords do.
#[derive(Debug, Default, Clone, Copy)]
struct CbCounters {
    pages: u32,
    received: u32,
    acked: u32,
}

/// One role's program counter and the integer registers its scalar and
/// control ops have written.
struct Role<'a> {
    kernel: &'a Kernel,
    core: Core,
    ids: Vec<OpId>,
    /// Stable `OpId` of each op's branch target to its role-stream position.
    targets: HashMap<OpId, usize>,
    pc: usize,
    /// Trips the model gives a runtime-bound loop with an unknown compare,
    /// see [`symbolic_trips`].
    reg_trips: u32,
    /// The value of every launch argument the model loads: a chosen launch, not
    /// the host's. Scalars, page counts and addresses all get the same word, so
    /// a loop's bound and a guard's recomputation of it read the same value.
    /// The factor 4 is the tile-grid divide (`k / in0_block_w`, `>> 2`), so a
    /// bound written that way runs exactly `reg_trips` times.
    arg_value: u32,
    /// Branch positions whose guard the model could not compute: with no value
    /// in the condition register the taken path runs once per launch (the first
    /// reach) and is skipped after that, as before.
    taken: std::collections::BTreeSet<usize>,
    /// How many times an unknown-bound `VirtBgeu` has closed its loop, so a
    /// runtime bound whose value the model cannot compute still runs
    /// [`Self::reg_trips`] trips instead of spinning forever.
    unknown_loops: BTreeMap<usize, u32>,
    /// The RISC-V integer registers the role's scalar ops have written; `None`
    /// is a register the model has not computed.
    regs: [Option<u32>; 32],
    /// An upper bound on this role's executed ops over all loop trips.
    budget: u64,
    done: bool,
}

/// `ARG_VALUE`'s factor: the tile-grid divide the lowering writes as `>> 2`
/// (`k / in0_block_w`, `src/lower.rs`'s `scalar_with` bound).
const ARG_SCALE: u32 = 4;

/// Upper bound on one role's executed ops, summing the product of the loop
/// counts enclosing each op. Counts come from the concrete counted-loop open
/// `li index,0; li limit,count`; a runtime bound (a scalar-computed limit)
/// counts one trip, matching the model's old runtime-bound budget.
fn stream_budget(k: &Kernel, core: Core) -> (u64, Vec<OpId>) {
    let stream: Vec<(OpId, &Op)> =
        k.ops_with_kind().filter(|(_, kind, op)| *kind == core.into() && !matches!(op, Op::Semset { .. })).map(|(id, _, op)| (id, op)).collect();
    let index_of: HashMap<OpId, usize> = stream.iter().enumerate().map(|(i, (id, _))| (*id, i)).collect();
    let mut spans: Vec<(usize, usize, u64)> = Vec::new();
    for (i, (_, op)) in stream.iter().enumerate() {
        let Op::VirtJal { target, .. } = **op else {
            continue;
        };
        let Some(&top) = index_of.get(&target) else {
            continue;
        };
        if top >= i {
            continue;
        }
        let v = top.saturating_sub(2);
        let (start, count) = if v >= 2 && literal(stream[v - 2].1).is_some_and(|(_, value)| value == 0) && literal(stream[v - 1].1).is_some() {
            let count = literal(stream[v - 1].1).map_or(1, |(_, value)| u64::from(value).max(1));
            (v - 2, count)
        } else if v >= 1 && literal(stream[v - 1].1).is_some_and(|(_, value)| value == 0) {
            (v - 1, 1)
        } else {
            (v, 1)
        };
        let end = if i + 1 < stream.len() && matches!(*stream[i + 1].1, Op::Addi { d: 0, s: 0, imm: 0 }) {
            i + 1
        } else {
            i
        };
        spans.push((start, end, count));
    }
    let len = stream.len();
    let mut events: Vec<(usize, bool, u64)> = Vec::new();
    for &(start, end, count) in &spans {
        events.push((start, true, count));
        events.push((end + 1, false, count));
    }
    events.sort_unstable_by_key(|(pos, add, _)| (*pos, !*add));
    let mut active: Vec<u64> = Vec::new();
    let mut budget = 0u64;
    let mut product = 1u64;
    let mut prev = 0usize;
    let mut i = 0usize;
    while i < events.len() {
        let pos = events[i].0;
        if pos > prev {
            budget = budget.saturating_add(product.saturating_mul((pos - prev) as u64));
            prev = pos;
        }
        while i < events.len() && events[i].0 == pos {
            let (_, add, count) = events[i];
            if add {
                active.push(count);
            } else {
                let slot = active.iter().position(|&n| n == count).expect("deadlock: loop span removal without active span");
                active.swap_remove(slot);
            }
            i += 1;
        }
        product = active.iter().fold(1u64, |n, &count| n.saturating_mul(count));
    }
    if prev < len {
        budget = budget.saturating_add(product.saturating_mul((len - prev) as u64));
    }
    (budget, stream.into_iter().map(|(id, _)| id).collect())
}

/// A register's value; `x0` is always zero.
fn reg_of(regs: &[Option<u32>; 32], reg: u8) -> Option<u32> {
    if reg == 0 { Some(0) } else { regs[usize::from(reg)] }
}

/// Write a register; `x0` discards the write.
fn set_reg_of(regs: &mut [Option<u32>; 32], reg: u8, value: Option<u32>) {
    if reg != 0 {
        regs[usize::from(reg)] = value;
    }
}

/// Target role-stream position of a symbolic branch, or the next op when
/// the target is somehow absent (verify refuses that before launch).
fn target_of(targets: &HashMap<OpId, usize>, pc: usize, target: OpId) -> usize {
    targets.get(&target).copied().unwrap_or(pc + 1)
}

/// RISC-V byte-displacement branch/jump target: PC-relative bytes measured
/// from the branch instruction itself.
fn pc_offset_of(pc: usize, imm: i32) -> usize {
    (pc as isize + (imm as isize) / 4) as usize
}

/// The value of `d = a op b` in RISC-V, or `None` when either operand is
/// unknown.
fn iarith_of(regs: &[Option<u32>; 32], op: crate::kernel::IOp, a: u8, b: u8) -> Option<u32> {
    use crate::kernel::IOp;
    let a = reg_of(regs, a)?;
    let b = reg_of(regs, b)?;
    Some(match op {
        IOp::Add => a.wrapping_add(b),
        IOp::Sub => a.wrapping_sub(b),
        IOp::Mul => a.wrapping_mul(b),
        IOp::Mulh => ((a as i64 * b as i64) >> 32) as u32,
        IOp::Mulhsu => (((a as i32 as i64) * b as i64) >> 32) as u32,
        IOp::Mulhu => ((a as u64 * b as u64) >> 32) as u32,
        IOp::Divu => a.checked_div(b).unwrap_or(u32::MAX),
        IOp::Remu => {
            if b == 0 {
                a
            } else {
                a % b
            }
        }
        IOp::Div => {
            if b == 0 {
                u32::MAX
            } else {
                (a as i32).wrapping_div(b as i32) as u32
            }
        }
        IOp::Rem => {
            if b == 0 {
                a
            } else {
                (a as i32).wrapping_rem(b as i32) as u32
            }
        }
        IOp::And => a & b,
        IOp::Or => a | b,
        IOp::Xor => a ^ b,
        IOp::Sll => a << (b & 31),
        IOp::Srl => a >> (b & 31),
        IOp::Max => (a as i32).max(b as i32) as u32,
        IOp::Min => (a as i32).min(b as i32) as u32,
        IOp::Slt => u32::from((a as i32) < (b as i32)),
        IOp::Eq => u32::from(a == b),
        IOp::Ne => u32::from(a != b),
    })
}

impl<'a> Role<'a> {
    /// The op the role is about to run, if any.
    fn current(&self) -> Option<Op> {
        self.ids.get(self.pc).map(|id| self.kernel.at(*id).clone())
    }

    fn op(&self, at: usize) -> &'a Op {
        self.kernel.at(self.ids[at])
    }

    fn new(m: &'a Kernel, core: Core, reg_trips: u32) -> Self {
        let (budget, ids) = stream_budget(m, core);
        let targets: HashMap<OpId, usize> = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        Self {
            kernel: m,
            core,
            ids,
            targets,
            pc: 0,
            reg_trips,
            arg_value: reg_trips.saturating_mul(ARG_SCALE),
            taken: std::collections::BTreeSet::new(),
            unknown_loops: BTreeMap::new(),
            regs: [None; 32],
            budget,
            done: false,
        }
    }

    /// One op. `false` means it is not runnable right now.
    fn step(&mut self, pace: &mut Pace) -> bool {
        let Some(&id) = self.ids.get(self.pc) else {
            self.done = true;
            return false;
        };
        let op = self.kernel.at(id);
        // Any register the op writes is unknown again until the modeled arms
        // below compute it: a `Lw` or a CB macro's scratch sits between a
        // literal and a branch, and keeping the old value made a spin on that
        // register never exit.
        let mut touched = [0u8; 8];
        let mut ntouched = 0usize;
        let modeled = matches!(
            op,
            Op::Li { .. }
                | Op::Addi { .. }
                | Op::Slli { .. }
                | Op::Srli { .. }
                | Op::Slti { .. }
                | Op::Andi { .. }
                | Op::LoadArg { .. }
                | Op::IArith { .. }
                | Op::Lui { .. }
                | Op::Jal { .. }
                | Op::VirtJal { .. }
        );
        if let Some(reg) = super::algebraics::reg_write(op) {
            if !modeled {
                touched[ntouched] = reg;
                ntouched += 1;
            }
        }
        super::algebraics::each_hidden_write(op, |r| {
            touched[ntouched] = r;
            ntouched += 1;
        });
        debug_assert!(ntouched <= touched.len(), "deadlock: more hidden register writes than expected");
        for &reg in &touched[..ntouched] {
            set_reg_of(&mut self.regs, reg, None);
        }
        match *op {
            // A concrete branch runs on the values the model computed. A
            // guard it could not compute keeps the old law -- run the taken
            // path on the first reach so its pushes are visible, skip it
            // afterwards.
            Op::VirtBne { a, b, target } => {
                let (va, vb) = (reg_of(&self.regs, a), reg_of(&self.regs, b));
                let take = match (va, vb) {
                    (Some(a), Some(b)) => a != b,
                    _ => self.taken.insert(self.pc),
                };
                if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_SYNC) {
                    eprintln!(
                        "deadlock: {:?} guard pc {} a{}={:?} b{}={:?} take {}{}",
                        self.core,
                        self.pc,
                        a,
                        va,
                        b,
                        vb,
                        take,
                        if va.is_none() || vb.is_none() {
                            " (unknown: taken on the first reach, skipped after)"
                        } else {
                            ""
                        }
                    );
                }
                if take {
                    self.pc = target_of(&self.targets, self.pc, target);
                } else {
                    self.pc += 1;
                }
                true
            }
            Op::VirtBgeu { a, b, target } => {
                let mut reset_trips = false;
                let take = match (reg_of(&self.regs, a), reg_of(&self.regs, b)) {
                    (Some(a), Some(b)) => a >= b,
                    _ => {
                        let n = self.unknown_loops.entry(self.pc).or_insert(0);
                        *n += 1;
                        let done = *n >= self.reg_trips.max(1);
                        reset_trips = done;
                        done
                    }
                };
                if reset_trips {
                    self.unknown_loops.remove(&self.pc);
                }
                if take {
                    self.pc = target_of(&self.targets, self.pc, target);
                } else {
                    self.pc += 1;
                }
                true
            }
            Op::VirtJal { d, target } => {
                if d != 0 {
                    set_reg_of(&mut self.regs, d, Some((self.pc as u32 + 1).wrapping_mul(4)));
                }
                self.pc = target_of(&self.targets, self.pc, target);
                true
            }
            Op::Bne { a, b, imm } | Op::Beq { a, b, imm } | Op::Bltu { a, b, imm } | Op::Bgeu { a, b, imm } => {
                let take = match (reg_of(&self.regs, a), reg_of(&self.regs, b)) {
                    (Some(a), Some(b)) => match op {
                        Op::Bne { .. } => a != b,
                        Op::Beq { .. } => a == b,
                        Op::Bltu { .. } => a < b,
                        _ => a >= b,
                    },
                    _ => self.taken.insert(self.pc),
                };
                self.pc = if take { pc_offset_of(self.pc, imm) } else { self.pc + 1 };
                true
            }
            Op::Jal { d, imm } => {
                if d != 0 {
                    set_reg_of(&mut self.regs, d, Some((self.pc as u32 + 1).wrapping_mul(4)));
                }
                self.pc = pc_offset_of(self.pc, imm);
                true
            }
            Op::Lui { d, imm20 } => {
                set_reg_of(&mut self.regs, d, Some(imm20 << 12));
                self.pc += 1;
                true
            }
            Op::CbReserve { cb, n } => {
                let cb_counters = pace.cb_counters(cb.0);
                // The counters are L1 halfwords: a CB whose consumer has run
                // ahead of its producer wraps, and `reserve_back`'s unsigned
                // compare then admits the producer. The model has to wrap the
                // same way, or it reports a stall the silicon does not have:
                // tt-metal keeps `fifo_num_pages - (received - acked)` in a
                // `uint16_t` (`dataflow_api.h:421-424`), and the emitted poll
                // truncates to 16 bits (`riscv.rs::cb::reserve_back`).
                let in_flight = cb_counters.received.wrapping_sub(cb_counters.acked) & 0xFFFF;
                let free = cb_counters.pages.wrapping_sub(in_flight) & 0xFFFF;
                if free < n {
                    return false;
                }
                self.pc += 1;
                true
            }
            Op::CbPush { cb, n } => {
                let cb_counters = pace.cb_counters_mut(cb.0);
                cb_counters.received = cb_counters.received.wrapping_add(n) & 0xFFFF;
                self.pc += 1;
                true
            }
            Op::CbWait { cb, n } => {
                let cb_counters = pace.cb_counters(cb.0);
                if (cb_counters.received.wrapping_sub(cb_counters.acked) & 0xFFFF) < n {
                    return false;
                }
                self.pc += 1;
                true
            }
            Op::CbPop { cb, n } => {
                let cb_counters = pace.cb_counters_mut(cb.0);
                cb_counters.acked = cb_counters.acked.wrapping_add(n) & 0xFFFF;
                self.pc += 1;
                true
            }
            Op::SemPost { sem } => {
                let (value, max) = pace.sem(sem);
                // `SEMPOST` **saturates** at the semaphore's maximum; it does
                // not stall the thread (`riscv.rs`: "`SEMPOST`: increment
                // `sem`, saturating at 15"). A blocking post here changed the
                // reachable states and hid a real cycle: the `gdn_fused` body
                //  passed the model and wedged the card.
                pace.set_sem(sem, (value + 1).min(max));
                self.pc += 1;
                true
            }
            Op::SemWait { sem, before } => {
                let (value, _) = pace.sem(sem);
                if value == u32::from(before) {
                    return false;
                }
                pace.set_sem(sem, value - 1);
                self.pc += 1;
                true
            }
            Op::SemWaitNoGet { sem, before } => {
                let (value, _) = pace.sem(sem);
                if value == u32::from(before) {
                    return false;
                }
                self.pc += 1;
                true
            }
            Op::SemGet { sem } => {
                let (value, _) = pace.sem(sem);
                pace.set_sem(sem, value.saturating_sub(1));
                self.pc += 1;
                true
            }
            Op::SemWaitFree { sem } => {
                let (value, max) = pace.sem(sem);
                if value >= max {
                    return false;
                }
                self.pc += 1;
                true
            }
            // The L1 l1_semaphore is one flag per excess edge: the producer sets it
            // after its engine work, the consumer polls it and clears it. The
            // model runs it as a produced/taken pair with a capacity of one, the
            // same state `SemPost`/`SemWait` keep for the Sync Unit.
            Op::L1Post { at } => {
                // A l1_semaphore word is a flag: the store sets it to one, full or
                // not (`encode.rs`: a plain `sw` of `1`); it does not wait.
                pace.set_l1(at, 1);
                self.pc += 1;
                true
            }
            Op::L1WaitFree { at } => {
                let (value, max) = pace.l1(at);
                if value >= max {
                    return false;
                }
                self.pc += 1;
                true
            }
            Op::L1Wait { at } => {
                let (value, _) = pace.l1(at);
                if value == 0 {
                    return false;
                }
                pace.set_l1(at, value - 1);
                self.pc += 1;
                true
            }
            Op::TensixSync => {
                self.pc += 1;
                true
            }
            // The scalar register file: the ops `lower` emits to compute a
            // loop bound or a branch guard (`Li`, a launch argument, and
            // `IArith` over them). Without these a guard has no value.
            Op::Li { reg, value } => {
                set_reg_of(&mut self.regs, reg, Some(value));
                self.pc += 1;
                true
            }
            // The peephole pass writes a 12-bit literal as `addi x, x0, imm`;
            // the guard/loop-bound model reads it like the literal it came from.
            Op::Addi { d, s, imm } => {
                let value = reg_of(&self.regs, s).map(|v| v.wrapping_add(imm as u32));
                set_reg_of(&mut self.regs, d, value);
                self.pc += 1;
                true
            }
            Op::Slli { d, s, shamt } => {
                let value = reg_of(&self.regs, s).map(|v| v.wrapping_shl(shamt & 31));
                set_reg_of(&mut self.regs, d, value);
                self.pc += 1;
                true
            }
            Op::Srli { d, s, shamt } => {
                let value = reg_of(&self.regs, s).map(|v| v.wrapping_shr(shamt & 31));
                set_reg_of(&mut self.regs, d, value);
                self.pc += 1;
                true
            }
            Op::Slti { d, s, imm } => {
                let value = reg_of(&self.regs, s).map(|v| u32::from((v as i32) < imm));
                set_reg_of(&mut self.regs, d, value);
                self.pc += 1;
                true
            }
            Op::Andi { d, s, imm } => {
                let value = reg_of(&self.regs, s).map(|v| v & imm as u32);
                set_reg_of(&mut self.regs, d, value);
                self.pc += 1;
                true
            }
            Op::LoadArg { reg, .. } => {
                set_reg_of(&mut self.regs, reg, Some(self.arg_value));
                self.pc += 1;
                true
            }
            Op::IArith { op, d, a, b } => {
                let value = iarith_of(&self.regs, op, a, b);
                set_reg_of(&mut self.regs, d, value);
                self.pc += 1;
                true
            }
            _ => {
                self.pc += 1;
                true
            }
        }
    }
}

/// The cbs and semaphores of one launch. Indexed directly (cb slab ids and
/// semaphore numbers are small dense ranges): this simulation steps every
/// op, and a tree lookup per cb/semaphore touch was measurable in compile
/// time.
#[derive(Debug)]
struct Pace {
    cbs: Vec<CbCounters>,
    sems: [(u32, u32); 256],
    /// The L1 l1_semaphore's words, by address: `(value, max)`, a one-token flag.
    l1: BTreeMap<u32, (u32, u32)>,
}

impl Pace {
    fn new(m: &Kernel) -> Self {
        // A cb a role waits on before it publishes it is loop-carried: the wait
        // of trip i consumes the push of trip i-1, so the body enters with one
        // page set in flight (tt-metal's `intermed0`, whose `copy_tile` is
        // gated by `enable_reload = block > 0` and so never waits on the first
        // trip). Without this seed the model runs the first trip's wait against
        // an empty fifo and reports a cycle the hardware does not have.
        let mut carried: BTreeMap<u16, u32> = BTreeMap::new();
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            let mut waiting: BTreeMap<u16, u32> = BTreeMap::new();
            let mut pushed: std::collections::BTreeSet<u16> = std::collections::BTreeSet::new();
            let want: crate::kernel::OpKind = core.into();
            for (_, kind, op) in m.ops_with_kind() {
                if kind != want || matches!(op, Op::Semset { .. }) {
                    continue;
                }
                match op {
                    Op::CbWait { cb, n } | Op::CbPop { cb, n } => {
                        if !pushed.contains(&cb.0) {
                            let e = waiting.entry(cb.0).or_insert(0);
                            *e = (*e).max(*n);
                        }
                    }
                    Op::CbPush { cb, .. } => {
                        pushed.insert(cb.0);
                    }
                    _ => {}
                }
            }
            for (cb, n) in waiting {
                // Only a page the same role both waits on and publishes is
                // carried across trips; a consumer-only cb (the output) starts
                // empty, as the hardware has it.
                if !pushed.contains(&cb) {
                    continue;
                }
                let e = carried.entry(cb).or_insert(0);
                *e = (*e).max(n);
            }
        }
        let mut cbs = vec![CbCounters::default(); m.cbs.iter().count()];
        for (cb, info) in m.cbs.iter() {
            let pages = info.len;
            cbs[cb.0 as usize] = CbCounters { pages, received: carried.get(&cb.0).copied().unwrap_or(0), acked: 0 };
        }
        let mut sems = [(0, 0); 256];
        for &(sem, value) in &m.sems {
            let max = tt_isa::arch::blackhole::sync::MAX_VALUE as u32;
            sems[sem as usize] = (u32::from(value), max);
        }
        Self {
            cbs,
            sems,
            l1: m.l1_sem_init.iter().enumerate().map(|(i, value)| (m.l1_sem_base + 4 * u32::try_from(i).unwrap_or(0), (u32::from(*value), 1))).collect(),
        }
    }

    fn l1(&self, at: u32) -> (u32, u32) {
        self.l1.get(&at).copied().unwrap_or((0, 1))
    }

    fn set_l1(&mut self, at: u32, value: u32) {
        self.l1.insert(at, (value, 1));
    }

    fn cb_counters(&self, cb: u16) -> CbCounters {
        self.cbs.get(cb as usize).copied().unwrap_or_default()
    }

    fn cb_counters_mut(&mut self, cb: u16) -> &mut CbCounters {
        let at = cb as usize;
        if at >= self.cbs.len() {
            self.cbs.resize(at + 1, CbCounters::default());
        }
        &mut self.cbs[at]
    }

    fn sem(&self, sem: u8) -> (u32, u32) {
        self.sems[sem as usize]
    }

    fn set_sem(&mut self, sem: u8, value: u32) {
        let max = self.sem(sem).1;
        self.sems[sem as usize] = (value, max);
    }
}

/// What a blocked role's current op needs another role to do.
#[derive(Clone, Copy)]
enum Waits {
    /// A `cb_push_back` publishes the page a `cb_wait_front`/`cb_reserve_back`
    /// needs.
    Push(u16),
    /// A `cb_pop_front` frees the page a `cb_reserve_back` needs.
    Pop(u16),
    /// A `sem_post` gives the token a `sem_wait`/`sem_wait_no_get` needs.
    Post(u8),
    /// A `sem_wait`/`sem_get` frees the slot a `sem_wait_free`/`sem_post`
    /// needs.
    Take(u8),
}

impl Waits {
    fn name(self) -> String {
        match self {
            Waits::Push(cb) => format!("cb{cb} push"),
            Waits::Pop(cb) => format!("cb{cb} pop"),
            Waits::Post(sem) => format!("sem{sem} post"),
            Waits::Take(sem) => format!("sem{sem} take"),
        }
    }
}

/// What the op is waiting for, if it is a blocking circular-buffer operation.
fn waits(op: &Op) -> Option<Waits> {
    match *op {
        Op::CbReserve { cb, .. } => Some(Waits::Pop(cb.0)),
        Op::CbWait { cb, .. } => Some(Waits::Push(cb.0)),
        Op::SemWait { sem, .. } | Op::SemWaitNoGet { sem, .. } => Some(Waits::Post(sem)),
        Op::SemWaitFree { sem } | Op::SemPost { sem } => Some(Waits::Take(sem)),
        _ => None,
    }
}

/// Would `op` give the blocked role what `waits` names?
fn provides(waits: Waits, op: &Op) -> bool {
    match (waits, op) {
        (Waits::Push(cb), Op::CbPush { cb: at, .. }) => cb == at.0,
        (Waits::Pop(cb), Op::CbPop { cb: at, .. }) => cb == at.0,
        (Waits::Post(sem), Op::SemPost { sem: at }) => sem == *at,
        (Waits::Take(sem), Op::SemWait { sem: at, .. } | Op::SemGet { sem: at }) => sem == *at,
        _ => false,
    }
}

/// The next op in `role`'s stream that provides `waits`, wrapping through the
/// role's loops: `(index, wrapped)`.
fn next_provider(role: &Role, from: usize, waits: Waits) -> Option<(usize, bool)> {
    for step in 0..role.ids.len() {
        let at = (from + step) % role.ids.len();
        if provides(waits, role.op(at)) {
            return Some((at, at < from));
        }
    }
    None
}

/// One edge of the wait graph: the blocked role and op, the resource, and the
/// role and op that would provide it.
type WaitEdge = (usize, usize, usize, bool, Waits);

fn walk_cycle(current: usize, start: usize, edges: &[WaitEdge], path: &mut Vec<WaitEdge>, on_path: &mut Vec<usize>, out: &mut Vec<Vec<WaitEdge>>) {
    for &edge in edges.iter().filter(|edge| edge.0 == current) {
        let next = edge.1;
        if next == start {
            let mut cycle = path.clone();
            cycle.push(edge);
            out.push(cycle);
        } else if !on_path.contains(&next) && path.len() < edges.len() {
            on_path.push(next);
            path.push(edge);
            walk_cycle(next, start, edges, path, on_path, out);
            path.pop();
            on_path.pop();
        }
    }
}

/// Print the blocked roles, the op that would unblock each, and every cycle in
/// that graph. `verify` names the pass that refused; this names the roles and
/// stream ops that close the wait loop.
fn report_waits(roles: &[Role]) {
    let mut edges: Vec<WaitEdge> = Vec::new();
    for (waiter, role) in roles.iter().enumerate() {
        if role.done {
            continue;
        }
        let Some(op) = role.current() else {
            continue;
        };
        let Some(want) = waits(&op) else {
            continue;
        };
        for (provider, other) in roles.iter().enumerate() {
            if provider == waiter || other.done {
                continue;
            }
            if let Some((at, wrapped)) = next_provider(other, other.pc, want) {
                edges.push((waiter, provider, at, wrapped, want));
            }
        }
    }
    eprintln!("deadlock: the roles' waits, and the op that would satisfy each:");
    for (waiter, role) in roles.iter().enumerate() {
        if role.done {
            continue;
        }
        let Some(op) = role.current() else {
            continue;
        };
        let Some(want) = waits(&op) else {
            eprintln!("  {:?}[{}] {op:?} is not a circular-buffer operation wait", role.core, role.pc);
            continue;
        };
        let mut any = false;
        for &(_, provider, at, wrapped, want) in edges.iter().filter(|e| e.0 == waiter) {
            any = true;
            eprintln!(
                "  {core:?}[{pc}] {op:?} needs {provcore:?}[{at}] {prov:?} ({want}{wrapped}, but it is blocked)",
                core = role.core,
                pc = role.pc,
                op = op,
                provcore = roles[provider].core,
                at = at,
                prov = roles[provider].op(at),
                want = want.name(),
                wrapped = if wrapped { " (next iteration)" } else { "" },
            );
        }
        if !any {
            eprintln!("  {:?}[{}] {op:?} needs {} but no other role provides it", role.core, role.pc, want.name());
        }
    }
    let mut cycles: Vec<Vec<WaitEdge>> = Vec::new();
    for start in 0..roles.len() {
        let mut path = Vec::new();
        let mut on_path = vec![start];
        walk_cycle(start, start, &edges, &mut path, &mut on_path, &mut cycles);
    }
    let mut seen: Vec<Vec<usize>> = Vec::new();
    for cycle in &cycles {
        let mut key: Vec<usize> = cycle.iter().map(|edge| edge.0).collect();
        // Rotate the smallest role to the front so the same loop found at
        // different starts prints once.
        let min = key.iter().enumerate().min_by_key(|(_, role)| **role).map(|(at, _)| at).unwrap_or(0);
        key.rotate_left(min);
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        eprintln!("deadlock cycle ({} edges):", cycle.len());
        for &(waiter, provider, at, wrapped, want) in cycle {
            eprintln!(
                "  {wcore:?}[{wpc}] {wop:?} --needs {want}--> {pcore:?}[{at}] {prov:?}{wrapped}",
                wcore = roles[waiter].core,
                wpc = roles[waiter].pc,
                wop = roles[waiter].current().unwrap_or(Op::Nop),
                want = want.name(),
                pcore = roles[provider].core,
                at = at,
                prov = roles[provider].op(at),
                wrapped = if wrapped { " (next iteration)" } else { "" },
            );
        }
    }
    if cycles.is_empty() {
        eprintln!("deadlock: no cycle: a role waits for an op that is not ahead of it");
    }
}

/// Step every role until all are done (the launch finishes) or a whole pass
/// makes no progress (no schedule can finish it).
///
/// `Err` carries the op every role is blocked on, in `[Reader, Unpack, Math,
/// Pack, Writer]` order; a role that finished reports `None`.
impl Kernel {
    pub fn stalled(&self) -> Result<(), Vec<(Core, Option<Op>)>> {
        drive(self, symbolic_trips(self))
    }
}

/// Step the roles to completion or to a no-progress pass.
fn drive(m: &Kernel, reg_trips: u32) -> Result<(), Vec<(Core, Option<Op>)>> {
    let cores = [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer];
    let mut roles: Vec<Role> = cores.iter().map(|&c| Role::new(m, c, reg_trips)).collect();
    let mut pace = Pace::new(m);
    let mut budget = 0u64;
    for role in &roles {
        budget = budget.saturating_add(role.budget);
    }
    for _ in 0..budget.max(1) {
        let mut progress = false;
        for role in &mut roles {
            if role.done {
                continue;
            }
            if role.pc >= role.ids.len() {
                role.done = true;
                continue;
            }
            while role.step(&mut pace) {
                progress = true;
            }
        }
        if roles.iter().all(|r| r.done) {
            return Ok(());
        }
        if !progress {
            report_waits(&roles);
            let blocked: Vec<(Core, Option<Op>)> = roles.iter().map(|r| (r.core, if r.done { None } else { r.current() })).collect();
            if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_SYNC) {
                eprintln!("pace: {pace:?}");
                for role in &roles {
                    eprintln!("pace: {:?} at op {} of {}", role.core, role.pc, role.ids.len());
                    let from = role.pc.saturating_sub(4);
                    let to = (role.pc + 6).min(role.ids.len());
                    for at in from..to {
                        eprintln!("pace:   {} {} {:?}", at, if at == role.pc { "->" } else { "  " }, role.op(at));
                    }
                }
            }
            return Err(blocked);
        }
    }
    eprintln!(
        "skamandros: the deadlock model used its whole {budget}-pass budget without reaching every \
         role's end; this is the model's bound, not a program that stalls"
    );
    report_waits(&roles);
    Err(roles.iter().map(|r| (r.core, r.current())).collect())
}

/// Trips the model gives one runtime-bound loop.
///
/// Its count is a launch value the model has no literal for, but the loop
/// cannot run for ever without the pipeline either stalling or repeating: every
/// resource a hand-off can wait on saturates. A circular buffer holds `pages`
/// pages, so its in-flight count cannot exceed that before a reserve waits; a
/// sync-unit semaphore tops out at `MAX_VALUE`. A loop whose waits are still
/// met after one more trip than the largest of those bounds has saturated every
/// counter it can move, and a further trip reads the same state. Running that
/// far is what makes a *runtime* bound's hand-off checked at all: one trip is
/// the case the benchmarks at small K hid, and skipping was the hole that let a
/// launch with an unsatisfiable hand-off reach the card and hang it.
fn symbolic_trips(m: &Kernel) -> u32 {
    let pages = m.cbs.iter().map(|(_, info)| info.len).max().unwrap_or(1);
    let max_sem = u32::from(tt_isa::arch::blackhole::sync::MAX_VALUE);
    pages.max(max_sem) + 1
}

/// Refuse a machine kernel whose launch cannot finish.
impl Kernel {
    pub fn check_deadlock(&self) -> Result<(), ttStatus> {
        check_niu_barriers(self)?;
        match self.stalled() {
            Ok(()) => Ok(()),
            Err(blocked) => {
                eprintln!("skamandros: deadlock deadlock, every core is blocked:");
                for (core, op) in blocked {
                    match op {
                        Some(op) => eprintln!("  {core:?}: {op:?}"),
                        None => eprintln!("  {core:?}: finished"),
                    }
                }
                eprintln!("libskamandros: the roles' waits form a cycle");
                Err(ttStatus::TT_ERROR_CB_DEADLOCK)
            }
        }
    }
}

/// Prove that a mover's NIU barrier cannot count an issue the NIU was never
/// asked for.
///
/// The read barrier spins until the NIU's cumulative read-response counter
/// equals a software count that `s5` holds; that count advances only at an
/// issued read. The write barrier compares the acknowledgement count and the
/// per-ID level against the same kind of issue. An `Increment { s5 }` with no
/// issue after it moves the target where nothing will reach it: the same kind
/// of unreachable wait the cb proof refuses, one level down. Every read or
/// write issue in a mover's body is an `LI 1; SW CMD_CTRL`; an increment must
/// be followed by one before the next barrier. A barrier with no new increment
/// is legal: its target is the seed, which is already met. The seed itself is
/// the encoder's prologue, once per program, and is asserted by the encoder
/// tests.
fn check_niu_barriers(m: &Kernel) -> Result<(), ttStatus> {
    use crate::riscv::reg;
    use tt_isa::arch::blackhole::noc::niu::initiator;
    // The Quasar movers complete through the overlay's RoCC counter
    // (`RoccPoll`); the NIU barriers belong to Blackhole's movers.
    match m.target {
        crate::kernel::Target::Quasar => Ok(()),
        crate::kernel::Target::Blackhole => {
            for core in [Core::Reader, Core::Writer] {
                // A count advanced by `Increment s5` and not matched by an issue is a
                // target the NIU will never acknowledge: the spin cannot finish.
                let mut pending = false;
                let mut last_li: BTreeMap<u8, u32> = BTreeMap::new();
                let want: crate::kernel::OpKind = core.into();
                for (_, kind, op) in m.ops_with_kind() {
                    if kind != want || matches!(op, Op::Semset { .. }) {
                        continue;
                    }
                    match op {
                        Op::Increment { reg: r } if *r == reg::S5 => pending = true,
                        Op::Li { reg: r, value } => {
                            last_li.insert(*r, *value);
                        }
                        // The peephole pass materialises a 12-bit literal as the
                        // one-word hardware `addi x, x0, imm`; it is the same
                        // constant for this control-word check.
                        Op::Addi { d: r, s, imm } if *s == crate::riscv::reg::ZERO => {
                            last_li.insert(*r, *imm as u32);
                        }
                        Op::Sw { value, at, .. } if *at == initiator::CMD_CTRL as i32 => {
                            if last_li.get(value) == Some(&1) {
                                pending = false;
                            }
                        }
                        Op::NiuReadsFlushed { issued: r, .. } => {
                            if core != Core::Reader || *r != reg::S5 || pending {
                                eprintln!(
                                    "skamandros: NIU barrier deadlock: {core:?}: {op:?} counts an issue the NIU was never asked for, so its target never moves"
                                );
                                return Err(ttStatus::TT_ERROR_CB_DEADLOCK);
                            }
                        }
                        Op::NiuWritesFlushed { issued: r, .. } if (core != Core::Writer || *r != reg::S5 || pending) => {
                            eprintln!(
                                "skamandros: NIU barrier deadlock: {core:?}: {op:?} counts an issue the NIU was never asked for, so its target never moves"
                            );
                            return Err(ttStatus::TT_ERROR_CB_DEADLOCK);
                        }
                        _ => {}
                    }
                }
            }
            Ok(())
        }
    }
}
