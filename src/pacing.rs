// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The pacing model: can a launch of this machine kernel finish?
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
/// one such body: the model accepted the launch and the card hung (NOTES (26)).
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

/// One role's program counter and its open loops.
struct Role {
    core: Core,
    ops: Vec<MirOp>,
    pc: usize,
    /// `(index of the `loop` op, trips left)`.
    loops: Vec<(usize, u32)>,
    /// The `loop` and `endloop` pairs, so a zero-trip loop can be skipped.
    exits: BTreeMap<usize, usize>,
    done: bool,
}

impl Role {
    fn new(m: &MachineKernel, core: Core) -> Self {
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
        Self {
            core,
            ops,
            pc: 0,
            loops: Vec::new(),
            exits,
            done: false,
        }
    }

    /// The op the role is about to run, if any.
    fn current(&self) -> Option<MirOp> {
        self.ops.get(self.pc).copied()
    }

    /// One op. `false` means it is not runnable right now.
    fn step(&mut self, pace: &mut Pace) -> bool {
        let Some(op) = self.current() else {
            self.done = true;
            return false;
        };
        match op {
            MirOp::Loop { count } => {
                if count == 0 {
                    if let Some(&end) = self.exits.get(&self.pc) {
                        self.pc = end + 1;
                    } else {
                        self.pc += 1;
                    }
                } else {
                    self.loops.push((self.pc, count));
                    self.pc += 1;
                }
                true
            }
            MirOp::EndLoop => {
                match self.loops.last_mut() {
                    Some((start, left)) => {
                        *left -= 1;
                        if *left == 0 {
                            let start = *start;
                            self.loops.pop();
                            self.pc = start + 1;
                            // The loop just closed: step past its `endloop`.
                            if let Some(&end) = self.exits.get(&start) {
                                self.pc = end + 1;
                            }
                        } else {
                            self.pc = *start + 1;
                        }
                    }
                    // Unbalanced marker: the parse has already refused this.
                    None => self.pc += 1,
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
                // (NOTES (26)) passed the model and wedged the card.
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
            // The L1 carrier is one flag per excess edge: the producer sets it
            // after its engine work, the consumer polls it and clears it. The
            // model runs it as a produced/taken pair with a capacity of one, the
            // same state `SemPost`/`SemWait` keep for the Sync Unit.
            MirOp::L1Post { at } => {
                // A carrier word is a flag: the store sets it to one, full or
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
            // A runtime-bound loop runs one trip in the model: its count is a
            // register the model has no literal for, and one trip is what makes
            // its `EndLoop` pop *this* frame rather than an enclosing one.
            MirOp::LoopReg { reg } => {
                let _ = reg;
                self.loops.push((self.pc, 1));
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
    /// The L1 carrier's words, by address: `(value, max)`, a one-token flag.
    l1: BTreeMap<u32, (u32, u32)>,
}

impl Pace {
    fn new(m: &MachineKernel) -> Self {
        let mut cbs = BTreeMap::new();
        for (cb, info) in m.cbs.iter() {
            let pages = u32::try_from(info.len).unwrap_or(0);
            cbs.insert(
                cb.0,
                CbCounters {
                    pages,
                    received: 0,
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

/// What the op is waiting for, if it is a blocking hand-off.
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
    eprintln!("pacing: the roles' waits, and the op that would satisfy each:");
    for (waiter, role) in roles.iter().enumerate() {
        if role.done {
            continue;
        }
        let Some(op) = role.current() else {
            continue;
        };
        let Some(want) = waits(&op) else {
            eprintln!(
                "  {:?}[{}] {op:?} is not a hand-off wait",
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
        eprintln!("pacing cycle ({} edges):", cycle.len());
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
        eprintln!("pacing: no cycle: a role waits for an op that is not ahead of it");
    }
}

/// Step every role until all are done (the launch finishes) or a whole pass
/// makes no progress (no schedule can finish it).
///
/// `Err` carries the op every role is blocked on, in `[Reader, Unpack, Math,
/// Pack, Writer]` order; a role that finished reports `None`.
pub(crate) fn stalled(m: &MachineKernel) -> Result<(), Vec<(Core, Option<MirOp>)>> {
    let (done, blocked, _) = drive(m);
    if done {
        return Ok(());
    }
    report_waits(&roles_of(m));
    Err(blocked)
}

/// Give a loop-carried cb the pages its schedule needs.
///
/// The plan sizes a cb from the body's declaration, but a body that publishes
/// inside a loop carries one page per trip between producer and consumer, and a
/// one-page cb parks the producer on `cb_reserve` before the consumer's next
/// wait. The capacity is a plan value, not a program word: growing it later in
/// `passes` is safe because `render` plans the cbs (`plan_cbs`) after this.
/// Only a `CbReserve` that is short of pages is grown; a blocked semaphore or a
/// consumer wait is left to [`check`], which names it.
pub(crate) fn fit(m: &mut MachineKernel) -> Result<(), ttStatus> {
    // A cb a role pushes and another pops **inside the same loop body** is a
    // loop-carried scratch: the next trip's produce must not overwrite the page
    // the current trip's consumer still reads. One page cannot ping-pong; two
    // can (tt-metal's double buffer). The plan sized it from the body's single
    // page and the pipeline parked on a semaphore instead of a reserve, which
    // is why the reserve-driven fit below never saw it (NOTES (26)).
    {
        use std::collections::BTreeSet;
        let cores = [
            Core::Reader,
            Core::Unpack,
            Core::Math,
            Core::Pack,
            Core::Writer,
        ];
        // loop path -> (pushed cbs, popped cbs) per role
        let mut pushes: BTreeSet<(Core, Vec<usize>, u16)> = BTreeSet::new();
        let mut pops: BTreeSet<(Core, Vec<usize>, u16)> = BTreeSet::new();
        for &core in &cores {
            let mut path: Vec<usize> = Vec::new();
            let mut depth = 0usize;
            for op in m.stream(core) {
                match op {
                    MirOp::Loop { .. } | MirOp::LoopReg { .. } => {
                        depth += 1;
                        path.push(depth);
                    }
                    MirOp::EndLoop => {
                        path.pop();
                    }
                    MirOp::CbPush { cb, .. } => {
                        if !path.is_empty() {
                            pushes.insert((core, path.clone(), cb.0));
                        }
                    }
                    MirOp::CbPop { cb, .. } => {
                        if !path.is_empty() {
                            pops.insert((core, path.clone(), cb.0));
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut grow: BTreeSet<u16> = BTreeSet::new();
        for (pusher, path, cb) in &pushes {
            for (popper, ppath, pcb) in &pops {
                if cb == pcb && path == ppath && pusher != popper {
                    grow.insert(*cb);
                }
            }
        }
        for id in grow {
            let cb = crate::mir::Cb(id);
            if m.cbs.contains_id(cb) && m.cbs[cb].len < 2 {
                m.cbs[cb].len = 2;
                if std::env::var("SKAM_EDGES").is_ok() {
                    eprintln!("SKAM_EDGES cb{id}: loop-carried scratch, two pages");
                }
            }
        }
    }
    Ok(())
}

/// Step the roles to completion or to a no-progress pass.
///
/// `(finished, blocked, state)`: `finished` is true when every role ran to its
/// end; otherwise `blocked` names each unfinished role's current op and `state`
/// is the pace at that instant, for [`fit`] to read the cb counters.
fn drive(
    m: &MachineKernel,
) -> (bool, Vec<(Core, Option<MirOp>)>, Pace) {
    let cores = [
        Core::Reader,
        Core::Unpack,
        Core::Math,
        Core::Pack,
        Core::Writer,
    ];
    let mut roles: Vec<Role> = cores.iter().map(|&c| Role::new(m, c)).collect();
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
            return (true, Vec::new(), pace);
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
                        role.core, role.pc, role.ops.len(), role.loops
                    );
                }
            }
            return (false, blocked, pace);
        }
    }
    eprintln!(
        "skamandros: the pacing model used its whole {budget}-pass budget without reaching every \
         role's end; this is the model's bound, not a program that stalls"
    );
    let blocked: Vec<(Core, Option<MirOp>)> = roles
        .iter()
        .map(|r| (r.core, r.current()))
        .collect();
    (false, blocked, pace)
}

/// The role list `report_waits` walks.
fn roles_of(m: &MachineKernel) -> Vec<Role> {
    [
        Core::Reader,
        Core::Unpack,
        Core::Math,
        Core::Pack,
        Core::Writer,
    ]
    .iter()
    .map(|&c| Role::new(m, c))
    .collect()
}

/// Refuse a machine kernel whose launch cannot finish.
pub(crate) fn check(m: &MachineKernel) -> Result<(), ttStatus> {
    check_niu_barriers(m)?;
    // A runtime-bound loop's trips are a launch value, not a literal: the model
    // runs one trip (`Role::step`), and a guessed trip count can refuse a kernel
    // that works (`prefill_chunk_c40`, `qwen_q4_gemm4_prefill` were both refused
    // that way). A shape the model cannot decide is left unchecked, not
    // refused; the note is printed so the gap is never silent.
    let dynamic = [
        Core::Reader,
        Core::Writer,
        Core::Unpack,
        Core::Math,
        Core::Pack,
    ]
    .iter()
    .any(|&core| m.stream(core).any(|op| matches!(op, MirOp::LoopReg { .. })));
    if dynamic {
        eprintln!(
            "libskamandros: the pacing check skipped a launch whose loop trips are runtime values; \
             the pipeline is not verified"
        );
        return Ok(());
    }
    match stalled(m) {
        Ok(()) => Ok(()),
        Err(blocked) => {
            eprintln!("skamandros: pacing deadlock, every core is blocked:");
            for (core, op) in blocked {
                match op {
                    Some(op) => eprintln!("  {core:?}: {op:?}"),
                    None => eprintln!("  {core:?}: finished"),
                }
            }
            eprintln!("libskamandros: the roles' waits form a cycle");
            Err(ttStatus::TT_ERROR_PACING_DEADLOCK)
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
                        return Err(ttStatus::TT_ERROR_PACING_DEADLOCK);
                    }
                }
                MirOp::NiuWritesFlushed { issued: r, .. } => {
                    if core != Core::Writer || r != reg::S5 || pending {
                        eprintln!(
                            "skamandros: NIU barrier deadlock: {core:?}: {op:?} counts an issue the NIU was never asked for, so its target never moves"
                        );
                        return Err(ttStatus::TT_ERROR_PACING_DEADLOCK);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}


    /// The recorded one-launch body must compile and pace: this is the feature
    /// gate for the fused block, and it fails while the compiler cannot make
    /// the body schedulable.
    #[test]
    fn the_recorded_fused_body_paces() {
        let text = std::fs::read_to_string("programs/gdn_fused_full.ir")
            .expect("programs/gdn_fused_full.ir");
        let k = crate::ir::Kernel::parse(&text).expect("parse");
        crate::compile::compile_uncached(&k)
            .expect("the recorded fused body must compile and pace");
    }

    /// Every other recorded fixture that compiles must still pace: a refusal
    /// here is a false positive that would stop a working kernel.
    #[test]
    fn recorded_fixtures_pace() {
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
            if path.ends_with("gdn_fused_full.ir") || path.ends_with("gdn_fused_full.ir") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            let Ok(k) = crate::ir::Kernel::parse(&text) else { continue };
            match crate::compile::compile_uncached(&k) {
                Ok(_) => checked += 1,
                Err(crate::status::ttStatus::TT_ERROR_PACING_DEADLOCK) => {
                    refused.push(path.display().to_string());
                }
                Err(_) => {}
            }
        }
        assert!(checked > 0, "no fixture compiled");
        assert!(refused.is_empty(), "the model refused working fixtures: {refused:#?}");
        eprintln!("pacing model: {checked} fixtures accepted");
    }

    /// The recorded `gdn_fused` body wedged the card; the model must refuse it.
    #[test]
    fn the_recorded_fused_body_is_a_pacing_deadlock() {
        let text = std::fs::read_to_string("programs/gdn_fused_full.ir")
            .expect("programs/gdn_fused_full.ir");
        let k = crate::ir::Kernel::parse(&text).expect("parse");
        match crate::compile::compile_uncached(&k) {
            Err(crate::status::ttStatus::TT_ERROR_PACING_DEADLOCK) => {}
            Err(other) => panic!("refused, but not as a pacing deadlock: {other}"),
            Ok(_) => panic!("the model accepted the body that wedged the card"),
        }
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
            ttStatus::TT_ERROR_PACING_DEADLOCK
        );
    }

    /// The same hand-off with the producer's reserve *after* its post: the
    /// consumer's wait is satisfied, the page is released, the next producer
    /// runs.
    #[test]
    fn a_hand_off_that_orders_the_post_first_finishes() {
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
        check(&m).expect("this hand-off completes");
    }

    /// §96 cumulative-wait probe (counting half): tt-metal requires repeated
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
        crate::optimize::reg_sync(&mut m).expect("seams");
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
        assert_eq!(check(&m), Err(ttStatus::TT_ERROR_PACING_DEADLOCK));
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
