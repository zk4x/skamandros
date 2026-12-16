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

use crate::kernel::{Core, Kernel, Op};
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
fn expand_repeats(ops: Vec<Op>) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len());
    let mut at = 0usize;
    while at < ops.len() {
        match ops[at].clone() {
            Op::Repeat { len, count } => {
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
    /// The trip this iteration is on, 0-based: the value `close_loop` leaves
    /// in the index register.
    trip: u32,
}

/// One role's program counter, its open loops and the integer registers its
/// scalar ops have written.
struct Role {
    core: Core,
    ops: Vec<Op>,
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
    fn new(m: &Kernel, core: Core, reg_trips: u32) -> Self {
        let ops: Vec<Op> = expand_repeats(m.stream(core).collect());
        let mut exits = BTreeMap::new();
        let mut open: Vec<usize> = Vec::new();
        for (at, op) in ops.iter().enumerate() {
            match op {
                // A runtime-bound loop is still a loop: the encoder pairs
                // `LoopReg` with the same `EndLoop` (`encode.rs::open_loop_reg`),
                // and `EndLoop` is documented as the back edge of *either*
                // marker (`mir.rs`). Without it here, the loop's `EndLoop` closes
                // the enclosing literal loop instead.
                Op::Loop { .. } | Op::LoopReg { .. } => open.push(at),
                Op::EndLoop => {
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
                Op::IfNonZero { .. } => open_if.push(at),
                Op::EndIf => {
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
    fn current(&self) -> Option<Op> {
        self.ops.get(self.pc).cloned()
    }

    /// A register's value; `x0` is always zero.
    fn reg(&self, reg: u8) -> Option<u32> {
        if reg == 0 { Some(0) } else { self.regs[usize::from(reg)] }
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
            Core::Reader | Core::Writer => &crate::passes::lower::MOVER_PAIRS,
            Core::Unpack | Core::Math | Core::Pack => &crate::passes::lower::COMPUTE_PAIRS,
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
        self.loops.push(LoopFrame { start: self.pc, left: trips, index, trip: 0 });
    }

    /// The value of `d = a op b` in RISC-V, or `None` when either operand is
    /// unknown. `Div`/`Rem`/`Max`/`Min`/`Slt` are signed, the shifts mask to
    /// 31 bits, and division by zero follows the ISA (`-1`, remainder `a`)
    /// rather than panicking.
    fn iarith(&self, op: crate::kernel::IOp, a: u8, b: u8) -> Option<u32> {
        use crate::kernel::IOp;
        let a = self.reg(a)?;
        let b = self.reg(b)?;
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
            Op::IfNonZero { cond } => {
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
                true
            }
            Op::EndIf => {
                self.pc += 1;
                true
            }
            Op::Loop { count } => {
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
            Op::EndLoop => {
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
            // A runtime-bound loop's trips are a launch value. The model loads
            // every argument as the same word, so the bound's own arithmetic
            // evaluates, and the trips are that value clamped to
            // [`symbolic_trips`] (one more than a saturating counter): long
            // enough to expose a leak, never longer than the old fixed count.
            Op::LoopReg { reg } => {
                // The clamp must not fall below a bound the same symbolic arg
                // derives with a smaller shift than the loop's own (`arg >> 1`
                // here, trips clamped at `arg_value >> 2`): the guard that
                // compares the counter against that bound (`counter == bound-1`
                // gating the last channel's push) then never fires in the
                // model and the push is invisible — a false deadlock on the
                // 7-channel part, whose bounds shift by one more than the
                // 8-channel part's. `reg_trips * ARG_SCALE` is the arg word
                // itself, so every shift of it stays reachable.
                let trips = match self.reg(reg) {
                    Some(value) => value.min(self.reg_trips * ARG_SCALE),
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
            Op::Li { reg, value } => {
                self.set_reg(reg, Some(value));
                self.pc += 1;
                true
            }
            // The peephole pass writes a 12-bit literal as `addi x, x0, imm`;
            // the guard/loop-bound model reads it like the literal it came from.
            Op::Addi { d, s, imm } => {
                let value = self.reg(s).map(|v| v.wrapping_add(imm as u32));
                self.set_reg(d, value);
                self.pc += 1;
                true
            }
            Op::LoadArg { reg, .. } => {
                self.set_reg(reg, Some(self.arg_value));
                self.pc += 1;
                true
            }
            Op::IArith { op, d, a, b } => {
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
            for op in m.stream(core) {
                match op {
                    Op::CbWait { cb, n } | Op::CbPop { cb, n } => {
                        if !pushed.contains(&cb.0) {
                            let e = waiting.entry(cb.0).or_insert(0);
                            *e = (*e).max(n);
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
    match (waits, op.clone()) {
        (Waits::Push(cb), Op::CbPush { cb: at, .. }) => cb == at.0,
        (Waits::Pop(cb), Op::CbPop { cb: at, .. }) => cb == at.0,
        (Waits::Post(sem), Op::SemPost { sem: at }) => sem == at,
        (Waits::Take(sem), Op::SemWait { sem: at, .. } | Op::SemGet { sem: at }) => sem == at,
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
                prov = roles[provider].ops[at],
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
                wop = roles[waiter].current().unwrap_or(Op::EndLoop),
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
impl Kernel {
    pub fn stalled(&self) -> Result<(), Vec<(Core, Option<Op>)>> {
        stalled_of(self)
    }
}
fn stalled_of(m: &Kernel) -> Result<(), Vec<(Core, Option<Op>)>> {
    let result = drive(m, symbolic_trips(m));
    if result.finished {
        return Ok(());
    }
    report_waits(&result.roles);
    Err(result.blocked)
}

/// What one role simulation run ended in: whether every role ran to its end,
/// each unfinished role's current op, and the stalled role programs (the pc every role stopped at, which is what [`report_waits`]
/// must read — a fresh [`Role::new`] sits at pc 0 and names the wrong ops).
struct Drive {
    finished: bool,
    blocked: Vec<(Core, Option<Op>)>,
    roles: Vec<Role>,
}

/// Step the roles to completion or to a no-progress pass.
fn drive(m: &Kernel, reg_trips: u32) -> Drive {
    let cores = [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer];
    let mut roles: Vec<Role> = cores.iter().map(|&c| Role::new(m, c, reg_trips)).collect();
    let mut pace = Pace::new(m);
    let mut budget = 0u64;
    for role in &roles {
        let mut trips = 1u64;
        let mut open: Vec<u64> = Vec::new();
        for op in &role.ops {
            match op {
                Op::Loop { count } => {
                    let count = u64::from(*count).max(1);
                    open.push(count);
                    trips = trips.saturating_mul(count);
                }
                Op::LoopReg { .. } => open.push(1),
                Op::EndLoop => {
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
            return Drive { finished: true, blocked: Vec::new(), roles };
        }
        if !progress {
            let blocked: Vec<(Core, Option<Op>)> = roles.iter().map(|r| (r.core, if r.done { None } else { r.current() })).collect();
            if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_SYNC) {
                eprintln!("pace: {pace:?}");
                for role in &roles {
                    eprintln!("pace: {:?} at op {} of {}, loops {:?}", role.core, role.pc, role.ops.len(), role.loops);
                    let from = role.pc.saturating_sub(4);
                    let to = (role.pc + 6).min(role.ops.len());
                    for at in from..to {
                        eprintln!("pace:   {} {} {:?}", at, if at == role.pc { "->" } else { "  " }, role.ops[at]);
                    }
                }
            }
            return Drive { finished: false, blocked, roles };
        }
    }
    eprintln!(
        "skamandros: the deadlock model used its whole {budget}-pass budget without reaching every \
         role's end; this is the model's bound, not a program that stalls"
    );
    let blocked: Vec<(Core, Option<Op>)> = roles.iter().map(|r| (r.core, r.current())).collect();
    Drive { finished: false, blocked, roles }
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
                for op in m.stream(core) {
                    match op {
                        Op::Increment { reg: r } if r == reg::S5 => pending = true,
                        Op::Li { reg: r, value } => {
                            last_li.insert(r, value);
                        }
                        // The peephole pass materialises a 12-bit literal as the
                        // one-word hardware `addi x, x0, imm`; it is the same
                        // constant for this control-word check.
                        Op::Addi { d: r, s, imm } if s == crate::riscv::reg::ZERO => {
                            last_li.insert(r, imm as u32);
                        }
                        Op::Sw { value, at, .. } if at == initiator::CMD_CTRL as i32 => {
                            if last_li.get(&value) == Some(&1) {
                                pending = false;
                            }
                        }
                        Op::NiuReadsFlushed { issued: r, .. } => {
                            if core != Core::Reader || r != reg::S5 || pending {
                                eprintln!(
                                    "skamandros: NIU barrier deadlock: {core:?}: {op:?} counts an issue the NIU was never asked for, so its target never moves"
                                );
                                return Err(ttStatus::TT_ERROR_CB_DEADLOCK);
                            }
                        }
                        Op::NiuWritesFlushed { issued: r, .. } if (core != Core::Writer || r != reg::S5 || pending) => {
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
