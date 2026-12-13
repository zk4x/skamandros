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

use std::collections::BTreeMap;

use crate::mir::{Core, MachineKernel, MirOp};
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

/// Write out `Repeat { len, count }` bodies.
///
/// `Repeat` is a meta-op: the encoder emits the `len` ops after it `count`
/// times (`encode.rs`), so the hardware runs the body, while a walk that treats
/// the marker as one op sees none of its waits. The `gdn_fused` wedge sat inside
/// one such body: the model accepted the launch and the card hung.
/// Expansion here makes the model see exactly the ops the encoder emits; a
/// nested `Repeat` is expanded inside its body first, and loops inside a
/// repeated body become one `Loop`/`EndLoop` pair per copy, which is what the
/// encoder produces.
fn expand_repeats(ops: Vec<MirOp>) -> Vec<MirOp> {
    let mut out = Vec::with_capacity(ops.len());
    let mut at = 0usize;
    while at < ops.len() {
        match ops[at] {
            MirOp::Repeat { len, count } => {
                let end = at + 1 + usize::from(len);
                let body = expand_repeats(ops[at + 1..end].to_vec());
                for _ in 0..count {
                    out.extend_from_slice(&body);
                }
                at = end;
            }
            op => {
                out.push(op);
                at += 1;
            }
        }
    }
    out
}

/// One open loop: where it started, the trips left, and the counter pair the
/// encoder keeps for it.
///
/// The per-iteration index is not a MIR op. `open_loop`/`open_loop_reg` zero
/// the pair's index register and copy the bound into its limit register, and
/// `close_loop` increments the index before the back edge
/// (`encode.rs:253-296`), so the body reads the trip number from a register
/// the model has to write itself.
#[derive(Debug)]
struct LoopFrame {
    start: usize,
    left: u32,
    /// The pair's index and limit registers at this nesting depth, when the
    /// depth has a pair (`lower::COMPUTE_PAIRS`/`MOVER_PAIRS`, the table the
    /// encoder reads for the same loop).
    index: Option<u8>,
    limit: Option<u8>,
    /// The trip this iteration is on, 0-based: the value `close_loop` leaves
    /// in the index register.
    trip: u32,
}

/// One role's program counter, its open loops and the integer registers its
/// scalar ops have written.
struct Role {
    core: Core,
    ops: Vec<MirOp>,
    pc: usize,
    loops: Vec<LoopFrame>,
    /// Trips the model gives a runtime-bound loop, see [`symbolic_trips`].
    reg_trips: u32,
    /// The value of every launch argument the model loads: a chosen launch, not
    /// the host's. Scalars, page counts and addresses all get the same word, so
    /// a loop's bound and a guard's recomputation of it read the same value;
    /// `LoopReg` clamps the trips to [`Self::reg_trips`]. The factor 4 is the
    /// tile-grid divide (`k / in0_block_w`, `>> 2`), so a bound written that
    /// way runs exactly `reg_trips` times.
    arg_value: u32,
    /// The `loop` and `endloop` pairs, so a zero-trip loop can be skipped.
    exits: BTreeMap<usize, usize>,
    /// The `IfNonZero` and `EndIf` pairs, and the bodies whose guard the model
    /// could not compute: with no value in the condition register the body runs
    /// once per launch (the first reach) and is skipped after that, as before.
    conds: BTreeMap<usize, usize>,
    taken: std::collections::BTreeSet<usize>,
    /// The RISC-V integer registers the role's scalar ops have written; `None`
    /// is a register the model has not computed.
    regs: [Option<u32>; 32],
    done: bool,
}

/// `ARG_VALUE`'s factor: the tile-grid divide the lowering writes as `>> 2`
/// (`k / in0_block_w`, `src/lower.rs`'s `scalar_with` bound).
const ARG_SCALE: u32 = 4;

impl Role {
    fn new(m: &MachineKernel, core: Core, reg_trips: u32) -> Self {
        let ops: Vec<MirOp> = expand_repeats(m.stream(core).collect());
        let mut exits = BTreeMap::new();
        let mut open: Vec<usize> = Vec::new();
        for (at, op) in ops.iter().enumerate() {
            match op {
                // A runtime-bound loop is still a loop: the encoder pairs
                // `LoopReg` with the same `EndLoop` (`encode.rs::open_loop_reg`),
                // and `EndLoop` is documented as the back edge of *either*
                // marker (`mir.rs`). Without it here, the loop's `EndLoop` closes
                // the enclosing literal loop instead.
                MirOp::Loop { .. } | MirOp::LoopReg { .. } => open.push(at),
                MirOp::EndLoop => {
                    if let Some(start) = open.pop() {
                        exits.insert(start, at);
                        exits.insert(at, start);
                    }
                }
                _ => {}
            }
        }
        let mut conds = BTreeMap::new();
        let mut open_if: Vec<usize> = Vec::new();
        for (at, op) in ops.iter().enumerate() {
            match op {
                MirOp::IfNonZero { .. } => open_if.push(at),
                MirOp::EndIf => {
                    if let Some(start) = open_if.pop() {
                        conds.insert(start, at);
                        conds.insert(at, start);
                    }
                }
                _ => {}
            }
        }
        Self {
            core,
            ops,
            pc: 0,
            loops: Vec::new(),
            reg_trips,
            arg_value: reg_trips.saturating_mul(ARG_SCALE),
            exits,
            conds,
            taken: std::collections::BTreeSet::new(),
            regs: [None; 32],
            done: false,
        }
    }

    /// The op the role is about to run, if any.
    fn current(&self) -> Option<MirOp> {
        self.ops.get(self.pc).copied()
    }

    /// A register's value; `x0` is always zero.
    fn reg(&self, reg: u8) -> Option<u32> {
        if reg == 0 {
            Some(0)
        } else {
            self.regs[usize::from(reg)]
        }
    }

    /// Write a register; `x0` discards the write.
    fn set_reg(&mut self, reg: u8, value: Option<u32>) {
        if reg != 0 {
            self.regs[usize::from(reg)] = value;
        }
    }

    /// The index and limit registers of the loop at `depth`: the same pair the
    /// encoder opens it with (`lower::COMPUTE_PAIRS` for the Tensix roles,
    /// `lower::MOVER_PAIRS` for the movers).
    fn pair(&self, depth: usize) -> (Option<u8>, Option<u8>) {
        let pairs: &[(u8, u8)] = match self.core {
            Core::Reader | Core::Writer => &crate::lower::MOVER_PAIRS,
            Core::Unpack | Core::Math | Core::Pack => &crate::lower::COMPUTE_PAIRS,
        };
        match pairs.get(depth) {
            Some(&(index, limit)) => (Some(index), Some(limit)),
            None => (None, None),
        }
    }

    /// Open a loop at this pc: the encoder's `li(index, 0)` and the bound in
    /// the limit register (`open_loop_reg`, `encode.rs:281-284`).
    fn open_loop(&mut self, trips: u32) {
        let (index, limit) = self.pair(self.loops.len());
        if let Some(index) = index {
            self.set_reg(index, Some(0));
        }
        if let Some(limit) = limit {
            self.set_reg(limit, Some(trips));
        }
        self.loops.push(LoopFrame {
            start: self.pc,
            left: trips,
            index,
            limit,
            trip: 0,
        });
    }

    /// The value of `d = a op b` in RISC-V, or `None` when either operand is
    /// unknown. `Div`/`Rem`/`Max`/`Min`/`Slt` are signed, the shifts mask to
    /// 31 bits, and division by zero follows the ISA (`-1`, remainder `a`)
    /// rather than panicking.
    fn iarith(&self, op: crate::mir::IOp, a: u8, b: u8) -> Option<u32> {
        use crate::mir::IOp;
        let a = self.reg(a)?;
        let b = self.reg(b)?;
        Some(match op {
            IOp::Add => a.wrapping_add(b),
            IOp::Sub => a.wrapping_sub(b),
            IOp::Mul => a.wrapping_mul(b),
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

    /// One op. `false` means it is not runnable right now.
    fn step(&mut self, pace: &mut Pace) -> bool {
        let Some(op) = self.current() else {
            self.done = true;
            return false;
        };
        match op {
            // A guard the model computed runs its body exactly on the trips the
            // condition holds on: `block < n-1` is the k-loop's own index
            // against its own bound, not a free choice. A guard it could not
            // compute keeps the old law -- run the body on the first reach so
            // its pushes are visible, skip it afterwards.
            MirOp::IfNonZero { cond } => {
                let take = match self.reg(cond) {
                    Some(value) => value != 0,
                    None => self.taken.insert(self.pc),
                };
                if take {
                    self.pc += 1;
                } else {
                    match self.conds.get(&self.pc).copied() {
                        Some(end) => self.pc = end + 1,
                        None => self.pc += 1,
                    }
                }
                return true;
            }
            MirOp::EndIf => {
                self.pc += 1;
                return true;
            }
            MirOp::Loop { count } => {
                if count == 0 {
                    if let Some(&end) = self.exits.get(&self.pc) {
                        self.pc = end + 1;
                    } else {
                        self.pc += 1;
                    }
                } else {
                    self.open_loop(count);
                    self.pc += 1;
                }
                true
            }
            MirOp::EndLoop => {
                let mut index_update: Option<(u8, u32)> = None;
                let next = match self.loops.last_mut() {
                    Some(frame) => {
                        frame.left -= 1;
                        if frame.left == 0 {
                            let start = frame.start;
                            self.loops.pop();
                            // The loop just closed: step past its `endloop`.
                            match self.exits.get(&start).copied() {
                                Some(end) => Some(end + 1),
                                None => Some(start + 1),
                            }
                        } else {
                            frame.trip += 1;
                            if let Some(index) = frame.index {
                                index_update = Some((index, frame.trip));
                            }
                            Some(frame.start + 1)
                        }
                    }
                    // Unbalanced marker: the parse has already refused this.
                    None => Some(self.pc + 1),
                };
                if let Some((index, trip)) = index_update {
                    self.set_reg(index, Some(trip));
                }
                if let Some(next) = next {
                    self.pc = next;
                }
                true
            }
            MirOp::CbReserve { cb, n } => {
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
            MirOp::CbPush { cb, n } => {
                let cb_counters = pace.cb_counters_mut(cb.0);
                cb_counters.received = cb_counters.received.wrapping_add(n) & 0xFFFF;
                self.pc += 1;
                true
            }
            MirOp::CbWait { cb, n } => {
                let cb_counters = pace.cb_counters(cb.0);
                if (cb_counters.received.wrapping_sub(cb_counters.acked) & 0xFFFF) < n {
                    return false;
                }
                self.pc += 1;
                true
            }
            MirOp::CbPop { cb, n } => {
                let cb_counters = pace.cb_counters_mut(cb.0);
                cb_counters.acked = cb_counters.acked.wrapping_add(n) & 0xFFFF;
                self.pc += 1;
                true
            }
            MirOp::SemPost { sem } => {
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
            MirOp::SemWait { sem, before } => {
                let (value, _) = pace.sem(sem);
                if value == u32::from(before) {
                    return false;
                }
                pace.set_sem(sem, value - 1);
                self.pc += 1;
                true
            }
            MirOp::SemWaitNoGet { sem, before } => {
                let (value, _) = pace.sem(sem);
                if value == u32::from(before) {
                    return false;
                }
                self.pc += 1;
                true
            }
            MirOp::SemGet { sem } => {
                let (value, _) = pace.sem(sem);
                pace.set_sem(sem, value.saturating_sub(1));
                self.pc += 1;
                true
            }
            MirOp::SemWaitFree { sem } => {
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
            MirOp::L1Post { at } => {
                // A l1_semaphore word is a flag: the store sets it to one, full or
                // not (`encode.rs`: a plain `sw` of `1`); it does not wait.
                pace.set_l1(at, 1);
                self.pc += 1;
                true
            }
            MirOp::L1WaitFree { at } => {
                let (value, max) = pace.l1(at);
                if value >= max {
                    return false;
                }
                self.pc += 1;
                true
            }
            MirOp::L1Wait { at } => {
                let (value, _) = pace.l1(at);
                if value == 0 {
                    return false;
                }
                pace.set_l1(at, value - 1);
                self.pc += 1;
                true
            }
            MirOp::TensixSync => {
                self.pc += 1;
                true
            }
            // A runtime-bound loop's trips are a launch value. The model loads
            // every argument as the same word, so the bound's own arithmetic
            // evaluates, and the trips are that value clamped to
            // [`symbolic_trips`] (one more than a saturating counter): long
            // enough to expose a leak, never longer than the old fixed count.
            MirOp::LoopReg { reg } => {
                let trips = match self.reg(reg) {
                    Some(value) => value.min(self.reg_trips),
                    None => self.reg_trips,
                };
                if trips == 0 {
                    if let Some(&end) = self.exits.get(&self.pc) {
                        self.pc = end + 1;
                    } else {
                        self.pc += 1;
                    }
                } else {
                    self.open_loop(trips);
                    self.pc += 1;
                }
                true
            }
            // The scalar register file: the ops `lower` emits to compute a
            // loop bound or a branch guard (`Li`, a launch argument, and
            // `IArith` over them). Without these a guard has no value.
            MirOp::Li { reg, value } => {
                self.set_reg(reg, Some(value));
                self.pc += 1;
                true
            }
            MirOp::LoadArg { reg, .. } => {
                self.set_reg(reg, Some(self.arg_value));
                self.pc += 1;
                true
            }
            MirOp::IArith { op, d, a, b } => {
                let value = self.iarith(op, a, b);
                self.set_reg(d, value);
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

/// The cbs and semaphores of one launch.
#[derive(Debug)]
struct Pace {
    cbs: BTreeMap<u16, CbCounters>,
    sems: BTreeMap<u8, (u32, u32)>,
    /// The L1 l1_semaphore's words, by address: `(value, max)`, a one-token flag.
    l1: BTreeMap<u32, (u32, u32)>,
}

impl Pace {
    fn new(m: &MachineKernel) -> Self {
        // A cb a role waits on before it publishes it is loop-carried: the wait
        // of trip i consumes the push of trip i-1, so the body enters with one
        // page set in flight (tt-metal's `intermed0`, whose `copy_tile` is
        // gated by `enable_reload = block > 0` and so never waits on the first
        // trip). Without this seed the model runs the first trip's wait against
        // an empty fifo and reports a cycle the hardware does not have.
        let mut carried: BTreeMap<u16, u32> = BTreeMap::new();
        for core in [
            Core::Reader,
            Core::Unpack,
            Core::Math,
            Core::Pack,
            Core::Writer,
        ] {
            let mut waiting: BTreeMap<u16, u32> = BTreeMap::new();
            let mut pushed: std::collections::BTreeSet<u16> = std::collections::BTreeSet::new();
            for op in m.stream(core) {
                match op {
                    MirOp::CbWait { cb, n } | MirOp::CbPop { cb, n } => {
                        if !pushed.contains(&cb.0) {
                            let e = waiting.entry(cb.0).or_insert(0);
                            *e = (*e).max(n);
                        }
                    }
                    MirOp::CbPush { cb, .. } => {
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
        let mut cbs = BTreeMap::new();
        for (cb, info) in m.cbs.iter() {
            let pages = u32::try_from(info.len).unwrap_or(0);
            cbs.insert(
                cb.0,
                CbCounters {
                    pages,
                    received: carried.get(&cb.0).copied().unwrap_or(0),
                    acked: 0,
                },
            );
        }
        let mut sems = BTreeMap::new();
        for &(sem, value) in &m.sems {
            let max = if u32::from(sem) == u32::from(crate::lower::SEM_MATH_PACK) {
                1
            } else {
                tt_isa::arch::blackhole::sync::MAX_VALUE as u32
            };
            sems.insert(sem, (u32::from(value), max));
        }
        Self {
            cbs,
            sems,
            l1: m
                .l1_sem_init
                .iter()
                .enumerate()
                .map(|(i, value)| {
                    (
                        m.l1_sem_base + 4 * u32::try_from(i).unwrap_or(0),
                        (u32::from(*value), 1),
                    )
                })
                .collect(),
        }
    }

    fn l1(&self, at: u32) -> (u32, u32) {
        self.l1.get(&at).copied().unwrap_or((0, 1))
    }

    fn set_l1(&mut self, at: u32, value: u32) {
        self.l1.insert(at, (value, 1));
    }

    fn cb_counters(&self, cb: u16) -> CbCounters {
        self.cbs.get(&cb).copied().unwrap_or_default()
    }

    fn cb_counters_mut(&mut self, cb: u16) -> &mut CbCounters {
        self.cbs.entry(cb).or_default()
    }

    fn sem(&self, sem: u8) -> (u32, u32) {
        self.sems.get(&sem).copied().unwrap_or((0, 0))
    }

    fn set_sem(&mut self, sem: u8, value: u32) {
        let max = self.sem(sem).1;
        self.sems.insert(sem, (value, max));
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
fn waits(op: &MirOp) -> Option<Waits> {
    match *op {
        MirOp::CbReserve { cb, .. } => Some(Waits::Pop(cb.0)),
        MirOp::CbWait { cb, .. } => Some(Waits::Push(cb.0)),
        MirOp::SemWait { sem, .. } | MirOp::SemWaitNoGet { sem, .. } => Some(Waits::Post(sem)),
        MirOp::SemWaitFree { sem } | MirOp::SemPost { sem } => Some(Waits::Take(sem)),
        _ => None,
    }
}

/// Would `op` give the blocked role what `waits` names?
fn provides(waits: Waits, op: &MirOp) -> bool {
    match (waits, *op) {
        (Waits::Push(cb), MirOp::CbPush { cb: at, .. }) => cb == at.0,
        (Waits::Pop(cb), MirOp::CbPop { cb: at, .. }) => cb == at.0,
        (Waits::Post(sem), MirOp::SemPost { sem: at }) => sem == at,
        (Waits::Take(sem), MirOp::SemWait { sem: at, .. } | MirOp::SemGet { sem: at }) => sem == at,
        _ => false,
    }
}

/// The next op in `role`'s stream that provides `waits`, wrapping through the
/// role's loops: `(index, wrapped)`.
fn next_provider(role: &Role, from: usize, waits: Waits) -> Option<(usize, bool)> {
    if role.ops.is_empty() {
        return None;
    }
    for step in 0..role.ops.len() {
        let at = (from + step) % role.ops.len();
        if provides(waits, &role.ops[at]) {
            return Some((at, at < from));
        }
    }
    None
}

/// One edge of the wait graph: the blocked role and op, the resource, and the
/// role and op that would provide it.
type WaitEdge = (usize, usize, usize, bool, Waits);

fn walk_cycle(
    current: usize,
    start: usize,
    edges: &[WaitEdge],
    path: &mut Vec<WaitEdge>,
    on_path: &mut Vec<usize>,
    out: &mut Vec<Vec<WaitEdge>>,
) {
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
            eprintln!(
                "  {:?}[{}] {op:?} is not a circular-buffer operation wait",
                role.core, role.pc
            );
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
                prov = roles[provider].ops[at],
                want = want.name(),
                wrapped = if wrapped { " (next iteration)" } else { "" },
            );
        }
        if !any {
            eprintln!(
                "  {:?}[{}] {op:?} needs {} but no other role provides it",
                role.core,
                role.pc,
                want.name()
            );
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
        let min = key
            .iter()
            .enumerate()
            .min_by_key(|(_, role)| **role)
            .map(|(at, _)| at)
            .unwrap_or(0);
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
                wop = roles[waiter].current().unwrap_or(MirOp::EndLoop),
                want = want.name(),
                pcore = roles[provider].core,
                at = at,
                prov = roles[provider].ops[at],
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
pub(crate) fn stalled(m: &MachineKernel) -> Result<(), Vec<(Core, Option<MirOp>)>> {
    let (done, blocked, _, roles) = drive(m, symbolic_trips(m));
    if done {
        return Ok(());
    }
    report_waits(&roles);
    Err(blocked)
}

/// Step the roles to completion or to a no-progress pass.
///
/// `(finished, blocked, state, roles)`: `finished` is true when every role ran
/// to its end; otherwise `blocked` names each unfinished role's current op,
/// `state` is the pace at that instant, and `roles` are the stalled role
/// programs (the pc every role stopped at, which is what [`report_waits`] must
/// read — a fresh [`Role::new`] sits at pc 0 and names the wrong ops).
fn drive(
    m: &MachineKernel,
    reg_trips: u32,
) -> (bool, Vec<(Core, Option<MirOp>)>, Pace, Vec<Role>) {
    let cores = [
        Core::Reader,
        Core::Unpack,
        Core::Math,
        Core::Pack,
        Core::Writer,
    ];
    let mut roles: Vec<Role> = cores
        .iter()
        .map(|&c| Role::new(m, c, reg_trips))
        .collect();
    let mut pace = Pace::new(m);
    let mut budget = 0u64;
    for role in &roles {
        let mut trips = 1u64;
        let mut open: Vec<u64> = Vec::new();
        for op in &role.ops {
            match op {
                MirOp::Loop { count } => {
                    let count = u64::from(*count).max(1);
                    open.push(count);
                    trips = trips.saturating_mul(count);
                }
                MirOp::LoopReg { .. } => open.push(1),
                MirOp::EndLoop => {
                    if let Some(count) = open.pop() {
                        trips /= count;
                    }
                }
                _ => {}
            }
            budget = budget.saturating_add(trips);
        }
    }
    for _ in 0..budget.max(1) {
        let mut progress = false;
        for role in &mut roles {
            if role.done {
                continue;
            }
            if role.current().is_none() {
                role.done = true;
                continue;
            }
            while role.step(&mut pace) {
                progress = true;
            }
        }
        if roles.iter().all(|r| r.done) {
            return (true, Vec::new(), pace, roles);
        }
        if !progress {
            let blocked: Vec<(Core, Option<MirOp>)> = roles
                .iter()
                .map(|r| (r.core, if r.done { None } else { r.current() }))
                .collect();
            if std::env::var_os("SKAM_DEBUG").is_some() {
                eprintln!("pace: {pace:?}");
                for role in &roles {
                    eprintln!(
                        "pace: {:?} at op {} of {}, loops {:?}",
                        role.core,
                        role.pc,
                        role.ops.len(),
                        role.loops
                    );
                    let from = role.pc.saturating_sub(4);
                    let to = (role.pc + 6).min(role.ops.len());
                    for at in from..to {
                        eprintln!(
                            "pace:   {} {} {:?}",
                            at,
                            if at == role.pc { "->" } else { "  " },
                            role.ops[at]
                        );
                    }
                }
            }
            return (false, blocked, pace, roles);
        }
    }
    eprintln!(
        "skamandros: the deadlock model used its whole {budget}-pass budget without reaching every \
         role's end; this is the model's bound, not a program that stalls"
    );
    let blocked: Vec<(Core, Option<MirOp>)> = roles.iter().map(|r| (r.core, r.current())).collect();
    (false, blocked, pace, roles)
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
fn symbolic_trips(m: &MachineKernel) -> u32 {
    let pages = m.cbs.iter().map(|(_, info)| info.len).max().unwrap_or(1);
    let max_sem = u32::from(tt_isa::arch::blackhole::sync::MAX_VALUE);
    u32::try_from(pages).unwrap_or(u32::MAX).max(max_sem) + 1
}

/// Refuse a machine kernel whose launch cannot finish.
pub(crate) fn check(m: &MachineKernel) -> Result<(), ttStatus> {
    check_niu_barriers(m)?;
    match stalled(m) {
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
fn check_niu_barriers(m: &MachineKernel) -> Result<(), ttStatus> {
    use crate::riscv::reg;
    use tt_isa::arch::blackhole::noc::niu::initiator;
    // The Quasar movers complete through the overlay's RoCC counter
    // (`RoccPoll`); the NIU barriers belong to Blackhole's movers.
    if m.target != crate::mir::Target::Blackhole {
        return Ok(());
    }
    for core in [Core::Reader, Core::Writer] {
        // A count advanced by `Increment s5` and not matched by an issue is a
        // target the NIU will never acknowledge: the spin cannot finish.
        let mut pending = false;
        let mut last_li: BTreeMap<u8, u32> = BTreeMap::new();
        for op in m.stream(core) {
            match op {
                MirOp::Increment { reg: r } if r == reg::S5 => pending = true,
                MirOp::Li { reg: r, value } => {
                    last_li.insert(r, value);
                }
                MirOp::Sw { value, at, .. } if at == initiator::CMD_CTRL as i32 => {
                    if last_li.get(&value) == Some(&1) {
                        pending = false;
                    }
                }
                MirOp::NiuReadsFlushed { issued: r, .. } => {
                    if core != Core::Reader || r != reg::S5 || pending {
                        eprintln!(
                            "skamandros: NIU barrier deadlock: {core:?}: {op:?} counts an issue the NIU was never asked for, so its target never moves"
                        );
                        return Err(ttStatus::TT_ERROR_CB_DEADLOCK);
                    }
                }
                MirOp::NiuWritesFlushed { issued: r, .. } => {
                    if core != Core::Writer || r != reg::S5 || pending {
                        eprintln!(
                            "skamandros: NIU barrier deadlock: {core:?}: {op:?} counts an issue the NIU was never asked for, so its target never moves"
                        );
                        return Err(ttStatus::TT_ERROR_CB_DEADLOCK);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Fixtures that take seconds each to lower and encode in a debug build.
/// `recorded_fixtures_pace` skips them; `recorded_fixtures_pace_all`, run
/// explicitly, compiles every fixture.
#[cfg(test)]
const HEAVY_FIXTURES: &[&str] = &[
    "gdn_fused_full.ir",
    "gdn_half1_loop.ir",
    "ksplit_c2.ir",
    "ksplit_c4.ir",
    "prefill_chunk_c40.ir",
    "q4_0_gate_block8.ir",
    "qwen_attn_gate_qg_band_masked_n1.ir",
    "qwen_attn_gate_qg_band_masked_n33.ir",
    "qwen_delta_one_head.ir",
    "qwen_dense_matmul_band_fields.ir",
    "qwen_gdn_fused_h16.ir",
    "qwen_q4_gemm4_fused_residual.ir",
    "qwen_q4_gemm4_prefill_merge.ir",
    "tt_metal_bmm.ir",
];

/// The recorded one-launch body must compile and pace: this is the feature
/// gate for the fused block, and it fails while the compiler cannot make
/// the body schedulable. The same body is compiled by
/// `tests/e2e.rs::the_recorded_fused_body_is_accepted_e2e`; this copy is
/// run explicitly because it takes about 33 s in a debug build.
#[test]
#[ignore]
fn the_recorded_fused_body_paces() {
    let text =
        std::fs::read_to_string("programs/gdn_fused_full.ir").expect("programs/gdn_fused_full.ir");
    let k = crate::ir::Kernel::parse(&text).expect("parse");
    crate::compile::compile_uncached(&k, crate::mir::Target::Blackhole)
        .expect("the recorded fused body must compile and pace");
}

/// The 64-token last chunk's chunked scan: its sub-chunk `loop` runs **one**
/// trip, and the wrap semaphore's take must pair with its post inside that
/// body. Keyed on execution counts alone, the take (left in the peel) and the
/// post (inside the one-trip body) both counted once per outer trip and the
/// counts agreed, so the take stayed outside the body and the Math/Pack roles
/// cycled over `sem2`/`sem6` — the launch was refused `TT_ERROR_CB_DEADLOCK`
/// while the same body at two and three trips compiled. The rule is the nest
/// (`optimize.rs::reg_sync`), not the counts. Fixture is the example's
/// `gdn_chunk::scan_all_tiles_program(2, 1, 48, 128)` verbatim.
#[test]
fn the_short_chunks_one_trip_loop_paces() {
    let text = std::fs::read_to_string("programs/qwen_gdn_scan_tt2.ir")
        .expect("programs/qwen_gdn_scan_tt2.ir");
    let k = crate::ir::Kernel::parse(&text).expect("parse");
    crate::compile::compile_uncached(&k, crate::mir::Target::Blackhole)
        .expect("a one-trip sub-chunk loop must pace");
}

/// Every other recorded fixture that compiles must still pace: a refusal
/// here is a false positive that would stop a working kernel. The heavy
/// fixtures are compiled by `recorded_fixtures_pace_all`.
#[test]
fn recorded_fixtures_pace() {
    pace_recorded(HEAVY_FIXTURES);
}

/// The full corpus, including the fixtures that take seconds each to lower
/// in a debug build. Run explicitly:
/// `cargo test --lib -- --ignored recorded_fixtures_pace_all`.
#[test]
#[ignore]
fn recorded_fixtures_pace_all() {
    pace_recorded(&[]);
}

#[cfg(test)]
fn pace_recorded(skip: &[&str]) {
    let mut refused = Vec::new();
    let mut checked = 0usize;
    let mut entries: Vec<_> = std::fs::read_dir("programs")
        .expect("programs/")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "ir"))
        .collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if skip.contains(&name) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(k) = crate::ir::Kernel::parse(&text) else {
            continue;
        };
        if std::env::var("SKAM_EDGES").is_ok() {
            eprintln!("SKAM_EDGES fixture {}", path.display());
        }
        match crate::compile::compile_uncached(&k, crate::mir::Target::Blackhole) {
            Ok(_) => checked += 1,
            Err(crate::status::ttStatus::TT_ERROR_CB_DEADLOCK) => {
                refused.push(path.display().to_string());
            }
            Err(_) => {}
        }
    }
    assert!(checked > 0, "no fixture compiled");
    assert!(
        refused.is_empty(),
        "the model refused working fixtures: {refused:#?}"
    );
    eprintln!("deadlock model: {checked} fixtures accepted");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::DType;
    use crate::mir::{CbInfo, MirOp};
    use crate::status::ttStatus;

    /// One CB of `len` pages.
    fn new_cb(m: &mut MachineKernel, len: u16) -> crate::mir::Cb {
        m.cbs.push(CbInfo {
            dtype: DType::F32,
            page: [32, 32],
            len: len.into(),
            base: 0,
            page_bytes: 4096,
            iface_entry: 0,
        })
    }

    /// A consumer that waits for a page its producer cannot publish until the
    /// consumer's own post: the two block each other whatever the order.
    #[test]
    fn a_cycle_through_a_cb_and_a_semaphore_is_refused() {
        let mut m = MachineKernel::default();
        let cb = new_cb(&mut m, 1);
        m.sems = vec![(0, 0)];
        // The producer needs the token first, so it never publishes.
        m.push(Core::Math, MirOp::SemWait { sem: 0, before: 0 });
        m.push(Core::Math, MirOp::CbReserve { cb, n: 1 });
        m.push(Core::Math, MirOp::CbPush { cb, n: 1 });
        // The consumer publishes the token only after reading the page.
        m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
        m.push(Core::Unpack, MirOp::CbPop { cb, n: 1 });
        m.push(Core::Unpack, MirOp::SemPost { sem: 0 });
        assert_eq!(
            check(&m).expect_err("the cycle must be refused"),
            ttStatus::TT_ERROR_CB_DEADLOCK
        );
    }

    /// The same circular-buffer operation with the producer's reserve *after* its post: the
    /// consumer's wait is satisfied, the page is released, the next producer
    /// runs.
    #[test]
    fn a_cb_operation_that_orders_the_post_first_finishes() {
        let mut m = MachineKernel::default();
        let cb = new_cb(&mut m, 1);
        m.sems = vec![(0, 0)];
        m.push(Core::Reader, MirOp::CbReserve { cb, n: 1 });
        m.push(Core::Reader, MirOp::CbPush { cb, n: 1 });
        m.push(Core::Math, MirOp::SemPost { sem: 0 });
        m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
        m.push(Core::Unpack, MirOp::SemWait { sem: 0, before: 0 });
        m.push(Core::Unpack, MirOp::CbPop { cb, n: 1 });
        m.push(Core::Math, MirOp::CbReserve { cb, n: 1 });
        check(&m).expect("this circular-buffer operation completes");
    }

    /// cumulative-wait probe (counting half): tt-metal requires repeated
    /// `cb_wait_front`s without an intervening pop to carry cumulative totals
    /// (`dataflow_api.h`, `cb_wait_front` doc: 8, 16, 24, 32, then one pop).
    /// This stages exactly that — Wait(1), Wait(2), Pop(2) over two pushed
    /// pages — and the model must accept it: the counters only ever see
    /// paired push/pop totals, so a totals-rule-conformant stream finishes.
    /// The placement half (`sync_cbs::waits_without_a_pop_are_cumulative`)
    /// pins that our emission never stages the non-cumulative form.
    #[test]
    fn cumulative_waits_without_a_pop_finish() {
        let mut m = MachineKernel::default();
        let cb = new_cb(&mut m, 4);
        m.push(Core::Reader, MirOp::CbReserve { cb, n: 2 });
        m.push(Core::Reader, MirOp::CbPush { cb, n: 2 });
        m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
        m.push(Core::Unpack, MirOp::CbWait { cb, n: 2 });
        m.push(Core::Unpack, MirOp::CbPop { cb, n: 2 });
        check(&m).expect("cumulative waits finish");
    }

    /// A `sum` fold inside a loop, one page per tile: the shape a norm walks.
    /// It is accepted today (and runs on the card), so the model must not
    /// refuse it.
    #[test]
    fn a_fold_inside_a_loop_finishes() {
        const PROGRAM: &str = "\
grid 1,1
%px = param f32 2048
%pone = param tf32 1024
%po = param f32 2048
%bx = buffer f32 32,32
%bones = buffer tf32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,1
%zero = const f32 0
%one = const i32 1
%n = const i32 2
copy 32,32 %bones [0] = %pone [0]
store 32,32 %acc = %zero
%i = loop %n
  %oi = mul %i %one
  copy 32,32 %bx [0] = %px [%oi]
  load 32,32 %x = %bx [0]
  %sq = mul %x %x
  %sqt = cast %sq to tf32
  copy 32,32 %bones [0] = %pone [0]
  load 32,32 %ones = %bones [0]
  sum %acc %sqt %ones
endloop
store 32,32 %bo [0] = %acc
copy 32,32 %po [0] = %bo [0]
";
        let k = crate::ir::Kernel::parse(PROGRAM).expect("parses");
        k.verify().expect("verifies");
        let k = crate::unfold::unfold(&k).expect("unfold");
        let mut k = crate::mover::add_movers(&k).expect("movers");
        k.sync_cbs().expect("cbs");
        let mut m = k.lower().expect("lower");
        crate::optimize::reg_sync(&mut m).expect("semaphores");
        m.sems.extend(crate::lower::LOCK_SEMS);
        check(&m).expect("a fold in a loop completes");
    }

    /// A count advanced with no issue behind it is a target the NIU will never
    /// acknowledge, refused like a cb deadlock rather than shipped to spin on
    /// the card.
    #[test]
    fn a_niu_barrier_behind_a_count_with_no_issue_is_refused() {
        let mut m = MachineKernel::default();
        m.push(
            Core::Writer,
            MirOp::Increment {
                reg: crate::riscv::reg::S5,
            },
        );
        m.push(
            Core::Writer,
            MirOp::NiuWritesFlushed {
                acked: tt_isa::arch::blackhole::noc::niu::WR_ACK_RECEIVED as i32,
                issued: crate::riscv::reg::S5,
                outstanding: tt_isa::arch::blackhole::noc::niu::reqs_outstanding(crate::mover::TXN)
                    as i32,
            },
        );
        assert_eq!(check(&m), Err(ttStatus::TT_ERROR_CB_DEADLOCK));
    }

    /// A barrier with no new count is legal: its target is the seed's value,
    /// which is already met, so it cannot spin.
    #[test]
    fn a_niu_barrier_with_no_new_count_passes_the_proof() {
        let mut m = MachineKernel::default();
        m.push(
            Core::Writer,
            MirOp::NiuWritesFlushed {
                acked: tt_isa::arch::blackhole::noc::niu::WR_ACK_RECEIVED as i32,
                issued: crate::riscv::reg::S5,
                outstanding: tt_isa::arch::blackhole::noc::niu::reqs_outstanding(crate::mover::TXN)
                    as i32,
            },
        );
        check_niu_barriers(&m).expect("a barrier with nothing outstanding");
    }

    /// The reachable shape: one marked issue, then the barrier.
    #[test]
    fn a_niu_barrier_behind_one_marked_issue_passes_the_proof() {
        use crate::riscv::reg;
        use tt_isa::arch::blackhole::noc::niu::initiator;
        let mut m = MachineKernel::default();
        m.push(Core::Writer, MirOp::Increment { reg: reg::S5 });
        m.push(
            Core::Writer,
            MirOp::Li {
                reg: reg::T0,
                value: 1,
            },
        );
        m.push(
            Core::Writer,
            MirOp::Sw {
                value: reg::T0,
                base: reg::T5,
                at: initiator::CMD_CTRL as i32,
            },
        );
        m.push(
            Core::Writer,
            MirOp::NiuWritesFlushed {
                acked: tt_isa::arch::blackhole::noc::niu::WR_ACK_RECEIVED as i32,
                issued: crate::riscv::reg::S5,
                outstanding: tt_isa::arch::blackhole::noc::niu::reqs_outstanding(crate::mover::TXN)
                    as i32,
            },
        );
        check_niu_barriers(&m).expect("one issue behind the barrier");
    }
}
