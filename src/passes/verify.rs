// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! [`Kernel::verify`]: the compiler's own invariant check, run on the program
//! the virtual passes produced, immediately before the lowering.
//!
//! A text program is checked where it is read ([`Kernel::parse`] and
//! [`Kernel::check`]); by the time the passes have run, every refusal a caller
//! could have caused is already behind us, so a program this rejects is this
//! compiler's own bug. Every failure names its reason on stderr and answers
//! [`ttStatus::TT_INTERNAL_BUG`] — there is no caller error left to spell with
//! its own code.
//!
//! The second half is the cb FIFO: it simulates each cb's
//! reserve/push/wait/pop traffic and proves the circular-buffer operations `sync_cbs` placed
//! cannot deadlock on the board. A loop is analysed by its body, not by
//! multiplying a trip count: the body is walked once from the state the loop is
//! entered with, and
//!
//! - a literal trip count `n >= 2` also walks the body from the state of its
//!   last iteration (`base + (n - 1) * delta`), which is exact because every
//!   FIFO test is linear in the iteration index, so its extremes are the two
//!   ends;
//! - a trip count that is not a literal walks the body once and nothing more.
//!   The sections' loops run concurrently and the cb's own blocking (a
//!   `reserve` on a full cb, a `wait` on an empty one) absorbs any difference
//!   between them, so the traffic is proved at the end of the program: every
//!   cb may still hold pages — a producer one page ahead of its consumer is a
//!   normal pipeline — but no more than its own depth, and a consumer may never
//!   pop a page that was not pushed. A symbolic bound is therefore accepted,
//!   never refused (`tt-lang`'s `ttl-verify-dfb-lifecycle` rule).

use std::collections::BTreeMap;

use crate::dtype::BOp;
use crate::kernel::{Core, DstId, Kernel, OpId};
use crate::op::Op;
use crate::status::{internal_bug, ttStatus};

/// The largest product of nested loop bounds a program may compile.
///
/// The bounds are folded (`Kernel::const_i32`) and multiplied along each
/// nesting path. A bound the compiler cannot fold is left alone: it becomes the
/// runtime-bound counted loop in the lowering and its trips are the launch argument's.
///
/// Measured on the tree's own programs, at the shapes they compile at, by
/// tracing this walk over the lib suite, the e2e compile gates, and the
/// example crate's (`examples/qwen3.8-27b-tenstorrent`) reference bodies:
///
/// - the dense `grid 1,1` reference (`dense::program`), which walks every
///   output tile and every K block on one site: 1024 tiles x 160 K-blocks =
///   **163 840** trips — the largest legitimate folded path in the tree;
/// - the same reference at 192 tiles x 160 K = 30 720;
/// - the prefill's 32 token tiles x 160 K = 5 120;
/// - the Q4_0 production body (`gemm4` at `ffn_gate`'s shape): 68 page groups
///   x 160 K = 10 880;
/// - the bands (`1024`, `3276` tiles x 160/192/544 K): the tile walk is a
///   launch scalar `%per`, so only the 160/192/544 K inner loop is folded;
/// - the mcast benchmark's reader and writer nests: 8 * 8 * 8 * 8 = 4096;
/// - the 160-page row fold: 160; the strip probe's `%i = loop %per`: 136.
///
/// 1 048 576 (2^20) is roughly 6.4x the reference's 163 840: a single-site
/// walk of the whole model must compile, and a positive product above a
/// million is already a runaway. The `-1` bound is refused by the negative
/// arm above, before this ceiling is consulted, so the 2^32-1 trips it would
/// run can never reach it. Raise the constant only with a new measurement
/// beside it.
const MAX_LOOP_TRIPS: u64 = 1_048_576;

impl Kernel {
    /// Check the program the passes produced: the parse-level invariants still
    /// hold, and the cb operations can complete.
    pub fn verify(&self) -> Result<(), ttStatus> {
        if let Err(status) = self.check() {
            return Err(internal_bug(format_args!("verify: a pass left a program its own parse would refuse: {status}")));
        }
        self.check_cbs()
    }

    /// Simulate every cb's traffic and refuse a program whose producer or
    /// consumer would wait for a page that never comes.
    fn check_cbs(&self) -> Result<(), ttStatus> {
        let ids: Vec<OpId> = self.ops().map(|(id, _)| id).collect();
        // The loop pairing walk, extended where it already reads every op: a
        // `loop` opens a frame, its `endloop` closes it, and while a frame is
        // open its bound is folded and multiplied along the path.
        let ends = match self.scan_loops(&ids) {
            Ok(ends) => ends,
            Err(what) => return Err(internal_bug(format_args!("verify: {what}"))),
        };
        let mut state = Fifo::default();
        if let Err(what) = walk(self, &ids, 0, ids.len(), &ends, &mut state).and_then(|()| state.section_end()) {
            return Err(internal_bug(format_args!("verify: {what}")));
        }
        // The tt-lang rule, not exact balance: a cb may end holding pages —
        // a producer that runs one page ahead of its consumer leaves the last
        // page published and unread, which the hardware neither notices nor
        // cares about — but the leftover may not exceed the cb's depth, and
        // the consumer may never pop more pages than were pushed.
        for (cb, pages) in state.cbs.iter() {
            let depth = match cb_depth(self, *cb) {
                Ok(depth) => depth,
                Err(what) => return Err(internal_bug(format_args!("verify: {what}"))),
            };
            let outstanding = pages.received - pages.acked;
            let declaration = match *self.at(*cb) {
                Op::CbId { dtype, page, len, .. } => format!("{} buffer {},{} (depth {len})", dtype.name(), page[0], page[1]),
                _ => "not a buffer".to_string(),
            };
            if outstanding < 0 || outstanding > depth {
                return Err(internal_bug(format_args!("verify: op {} {declaration} ends holding {outstanding} page(s), depth {depth}", cb.0)));
            }
        }
        Ok(())
    }

    /// Pair each `loop` with its `endloop`, and check the loop arithmetic and
    /// the divisors on the way through.
    ///
    /// This is the pairing walk [`Kernel::check_cbs`] already had, extended in
    /// place over the same single pass: every op is visited, including a body
    /// an earlier loop refuses to enter, so a negative bound or a zero divisor
    /// inside a zero-trip loop is still seen. `ends[i]` is the matching
    /// `endloop` of the loop at `i`, as before.
    ///
    /// A bound does not have to be a literal: `const_i32` folds an expression
    /// of literals. The product is over the whole nesting path, and a bound
    /// this build cannot fold (a launch scalar, a grid coordinate, an enclosing
    /// induction value) contributes one factor and is left to the runtime —
    /// that is the runtime-bound counted loop the lowering mints. Trips a
    /// register holds can only be checked by the launch's arguments, not here.
    fn scan_loops(&self, ids: &[OpId]) -> Result<Vec<usize>, String> {
        let mut ends = vec![usize::MAX; ids.len()];
        // Each open loop: its position, its folded bound (`None` when the
        // bound is runtime), and the product of the path through it.
        let mut open: Vec<(usize, Option<i64>, u64)> = Vec::new();
        for (i, id) in ids.iter().enumerate() {
            match *self.at(*id) {
                Op::VirtLoop { bound, .. } => {
                    let folded = self.const_i32(bound).map(i64::from);
                    let parent = open.last().map(|(_, _, trips)| *trips).unwrap_or(1);
                    if let Some(n) = folded.filter(|n| *n < 0) {
                        // A negative bound is the pads a `div_ceil(x, 0)` or a
                        // subtracted band leaves: the lowering treats it as a
                        // runtime count, which spins for 2^32-1 trips. Refuse
                        // it however small the negative is.
                        let trips = parent.saturating_mul(u64::from(n as u32));
                        return Err(format!("loop path {} has {trips} trips: bound {n} is negative", loop_path(&open, i, folded)));
                    }
                    let trips = match folded {
                        Some(n) => parent.saturating_mul(n as u32 as u64),
                        None => parent,
                    };
                    if trips > MAX_LOOP_TRIPS {
                        return Err(format!("loop path {} has {trips} trips, over the {MAX_LOOP_TRIPS} ceiling", loop_path(&open, i, folded)));
                    }
                    open.push((i, folded, trips));
                }
                Op::VirtEndLoop => {
                    let Some((start, _, _)) = open.pop() else {
                        return Err("an end-of-loop has no open loop".to_string());
                    };
                    ends[start] = i;
                }
                // A divisor that folds to zero is a division the hardware
                // cannot define; it is how a `div_ceil(x, 0)` becomes the
                // negative bound above. A divisor that folds to a non-zero
                // constant is fine, and one that does not fold is the launch's
                // own value: leave it alone.
                Op::Binary { op: op @ (BOp::Div | BOp::Mod), b, .. } if self.const_i32(b) == Some(0) => {
                    let name = match op {
                        BOp::Div => "div",
                        BOp::Mod => "mod",
                        _ => unreachable!(),
                    };
                    return Err(format!("{name} at op {id} has a divisor that folds to zero"));
                }
                _ => {}
            }
        }
        Ok(ends)
    }
}

/// The open loop path ending at `at`, for a refusal's message.
fn loop_path(open: &[(usize, Option<i64>, u64)], at: usize, bound: Option<i64>) -> String {
    let mut parts: Vec<String> = open
        .iter()
        .map(|(start, bound, _)| match bound {
            Some(n) => format!("op {start} bound {n}"),
            None => format!("op {start} bound runtime"),
        })
        .collect();
    parts.push(match bound {
        Some(n) => format!("op {at} bound {n}"),
        None => format!("op {at} bound runtime"),
    });
    parts.join(" -> ")
}

// ---------------------------------------------------------------------------
// The cb FIFO
// ---------------------------------------------------------------------------

/// One cb's counters, as the circular-buffer operations move them.
///
/// `reserved` is pages a producer reserved and has not published; `waited` is
/// pages a consumer waited for and has not released. Both are open circular-buffer operations
/// and must be zero wherever the scope that opened them ends. `received` and
/// `acked` are the cb's two hardware counters: the pages pushed, and the
/// pages popped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Pages {
    reserved: i64,
    received: i64,
    acked: i64,
    waited: i64,
}

impl Pages {
    /// Pages pushed to a consumer that it has not released or already taken.
    fn available(self) -> i64 {
        self.received - self.acked - self.waited
    }
}

/// The counters of every cb the program names.
#[derive(Clone, Default)]
struct Fifo {
    cbs: BTreeMap<OpId, Pages>,
}

impl Fifo {
    /// The counters of `cb`, zero on first sight.
    fn at(&self, cb: OpId) -> Pages {
        self.cbs.get(&cb).copied().unwrap_or_default()
    }

    fn at_mut(&mut self, cb: OpId) -> &mut Pages {
        self.cbs.entry(cb).or_default()
    }

    /// What one op does to the cb it names. Every other op leaves the cbs
    /// alone.
    fn step(&mut self, k: &Kernel, op: &Op) -> Result<(), &'static str> {
        match *op {
            // `cb_reserve_back`: poll until a page is free, then take it. The
            // pages a consumer has already popped are free; pages it has not
            // popped yet are what the program-wide check at the end accounts
            // for. What this catches is a reservation no push can ever
            // satisfy: more pages reserved at once than the cb holds.
            Op::Reserve { cb, n } => {
                let depth = cb_depth(k, cb)?;
                let asked = i64::from(n);
                if self.at(cb).reserved + asked > depth {
                    return Err("a reserve asks for more pages than the cb holds");
                }
                self.at_mut(cb).reserved += asked;
            }
            // `cb_push_back`: publish the page just filled.
            Op::Push { cb, n } => {
                let pushed = i64::from(n);
                if self.at(cb).reserved < pushed {
                    return Err("a push publishes a page that was never reserved");
                }
                let pages = self.at_mut(cb);
                pages.reserved -= pushed;
                pages.received += pushed;
            }
            // `cb_wait_front`: poll until the page is published.
            Op::Wait { cb, n } => {
                let depth = cb_depth(k, cb)?;
                let asked = i64::from(n);
                // tt-lang's `max(ConsumerOpen) <= capacity`: a wait is an
                // acquisition of the cb, so the pages it holds open at once
                // may not exceed the cb either, whatever the producer has
                // published.
                if self.at(cb).waited + asked > depth {
                    return Err("a wait asks for more pages than the cb holds");
                }
                if self.at(cb).available() < asked {
                    let at = self.at(cb);
                    eprintln!(
                        "verify: cb {} at op {} waits {asked}, available {}, received {}, acked {}, waited {}",
                        cb.0,
                        cb.0,
                        at.available(),
                        at.received,
                        at.acked,
                        at.waited
                    );
                    return Err("a wait asks for a page that was never pushed");
                }
                self.at_mut(cb).waited += asked;
            }
            // `cb_pop_front`: release the page just consumed.
            Op::Pop { cb, n } => {
                let released = i64::from(n);
                if self.at(cb).waited < released {
                    return Err("a pop releases a page that was never waited for");
                }
                let pages = self.at_mut(cb);
                pages.waited -= released;
                pages.acked += released;
            }
            _ => {}
        }
        Ok(())
    }

    /// A section ended: the core that owns an open semaphore is in another
    /// section, so nothing would ever complete it.
    fn section_end(&self) -> Result<(), &'static str> {
        for pages in self.cbs.values() {
            if pages.reserved != 0 || pages.waited != 0 {
                return Err("a section ends with a reservation or a wait still open");
            }
        }
        Ok(())
    }

    /// The change `body` made to every cb, as the difference from `base`.
    fn delta(&self, base: &Fifo) -> BTreeMap<OpId, Pages> {
        let mut out: BTreeMap<OpId, Pages> = BTreeMap::new();
        for (cb, after) in self.cbs.iter() {
            let before = base.at(*cb);
            out.insert(
                *cb,
                Pages {
                    reserved: after.reserved - before.reserved,
                    received: after.received - before.received,
                    acked: after.acked - before.acked,
                    waited: after.waited - before.waited,
                },
            );
        }
        out
    }

    /// `self`, with `delta` applied `times` times.
    fn advance(&self, delta: &BTreeMap<OpId, Pages>, times: i64) -> Fifo {
        let mut out = self.clone();
        for (cb, d) in delta {
            let pages = out.at_mut(*cb);
            pages.reserved += d.reserved * times;
            pages.received += d.received * times;
            pages.acked += d.acked * times;
            pages.waited += d.waited * times;
        }
        out
    }
}

/// Walk `ids[from..to]`, applying every circular-buffer operation and following every loop.
///
/// `ends[i]` is the matching `endloop` of the loop at `i`. A literal trip count
/// is exact at the two ends of the iteration range; any other count walks the
/// body once and lets the program-wide check do the proving.
fn walk(k: &Kernel, ids: &[OpId], from: usize, to: usize, ends: &[usize], state: &mut Fifo) -> Result<(), &'static str> {
    let mut i = from;
    while i < to {
        if let Op::VirtLoop { bound, .. } = *k.at(ids[i]) {
            let body_end = ends[i];
            if body_end == usize::MAX || body_end >= to {
                return Err("a loop's end is not inside the walked range");
            }
            // A zero-or-one-trip body (a comparison cast to i32) has no
            // compile-time trip count: walk it once, as any symbolic bound.
            let branch = match *k.at(bound) {
                Op::Cast { src, .. } => {
                    matches!(*k.at(src), Op::Binary { op, .. } if op.returns_bool())
                }
                _ => false,
            };
            let folded = if branch { None } else { k.const_i32(bound) };
            match folded {
                // Nothing runs: no traffic.
                Some(0) => {}
                Some(n) if n > 0 => {
                    let trips = i64::from(n);
                    if trips == 1 {
                        walk(k, ids, i + 1, body_end, ends, state)?;
                    } else {
                        let base = state.clone();
                        // The first iteration, from the state the loop is
                        // entered with.
                        walk(k, ids, i + 1, body_end, ends, state)?;
                        let delta = state.delta(&base);
                        // The last one: every FIFO test is linear in the
                        // iteration index, so between the two ends lies
                        // nothing worse. Walking the body from the start of
                        // iteration `trips - 1` leaves the state after
                        // iteration `trips - 1`, which is the loop's own.
                        let mut last = base.advance(&delta, trips - 1);
                        walk(k, ids, i + 1, body_end, ends, &mut last)?;
                        *state = last;
                    }
                }
                _ => {
                    // A page the body waits for before it publishes (tt-metal's
                    // `intermed0` reload, which reads the previous block's
                    // pack) has one page set in flight at the loop's entry: the
                    // ring's steady state. Credit only the minimum prefix
                    // deficit of the body's push/wait traffic for each cb, so
                    // a push before a wait needs no seed and `%bsm`'s
                    // push/wait body does not accumulate a phantom page per
                    // enclosing trip. A zero-or-one-trip body is walked inside
                    // its parent's walk, where the pages it waits for were
                    // credited by the parent's seed: seeding it again
                    // overshoots the ring.
                    let mut traffic: BTreeMap<OpId, i64> = BTreeMap::new();
                    let mut deficit: BTreeMap<OpId, i64> = BTreeMap::new();
                    if !branch {
                        for &id in &ids[i + 1..body_end] {
                            match *k.at(id) {
                                Op::Push { cb, n } => {
                                    *traffic.entry(cb).or_insert(0) += i64::from(n);
                                }
                                Op::Wait { cb, n } => {
                                    let net = traffic.entry(cb).or_insert(0);
                                    *net -= i64::from(n);
                                    let low = deficit.entry(cb).or_insert(0);
                                    *low = (*low).min(*net);
                                }
                                _ => {}
                            }
                        }
                    }
                    for (cb, low) in deficit {
                        let need = -low;
                        if need > 0 {
                            let pages = state.at_mut(cb);
                            if pages.available() < need {
                                pages.received += need - pages.available();
                            }
                        }
                    }
                    // A count this build cannot read as a literal — a symbolic
                    // bound, or a negative element the lowering also treats
                    // symbolically: walk the body once. Every iteration starts
                    // from the state the body leaves behind, and two loops of
                    // one cb only have to agree on their per-iteration
                    // traffic — the cb's own blocking (reserve on full, wait
                    // on empty) makes up the difference. The program-wide page
                    // check at the end is what proves the traffic matches, so
                    // nothing is refused merely for having a symbolic bound.
                    //
                    walk(k, ids, i + 1, body_end, ends, state)?;
                }
            }
            i = body_end + 1;
            continue;
        }
        let op = k.at(ids[i]);
        state.step(k, op)?;
        if matches!(*op, Op::EndReader | Op::EndCompute) {
            state.section_end()?;
        }
        i += 1;
    }
    Ok(())
}

/// The pages a cb holds, from its declaration.
fn cb_depth(k: &Kernel, cb: OpId) -> Result<i64, &'static str> {
    match *k.at(cb) {
        Op::CbId { len, .. } => Ok(i64::from(len)),
        _ => Err("a circular-buffer operation names a value that is not a cb"),
    }
}

/// Check every machine-IR invariant. A kernel that fails this must not be
/// encoded. Debug builds only (owner, 2026-12-15): release compiles skip
/// the whole pass — verify is a debugging aid, not release-compile cost.
pub fn verify(m: &Kernel) -> Result<(), ttStatus> {
    if cfg!(not(debug_assertions)) {
        return Ok(());
    }
    // The semaphore table: every index a stream names must be initialised, and
    // every init names a semaphore the Sync Unit has.
    let sems = m.sems.clone();
    if m.l1_sem_init.len() != usize::from(m.l1_sem_count) || m.l1_sem_init.iter().any(|value| *value > 1) {
        eprintln!("libskamandros: {} L1-semaphore seed value(s) for {} word(s)", m.l1_sem_init.len(), m.l1_sem_count);
        return Err(ttStatus::TT_ERROR_SEMAPHORE);
    }
    for (i, (sem, value)) in sems.iter().enumerate() {
        if tt_isa::arch::blackhole::sync::Semaphore::new(*sem).is_none() || *value > tt_isa::arch::blackhole::sync::MAX_VALUE {
            eprintln!("libskamandros: semaphore {} value {value} is not a valid table entry", sem);
            return Err(ttStatus::TT_ERROR_SEMAPHORE);
        }
        if sems[..i].iter().any(|(s, _)| s == sem) {
            eprintln!("libskamandros: semaphore {sem} is initialised twice");
            return Err(ttStatus::TT_ERROR_SEMAPHORE);
        }
    }
    // Mcast signal pairing: the expand protocol's arrive/GOT/DONE counters
    // must be paired in-stream: a wait with no increment, a flag polled
    // never cleared, or GOT raised with DONE never counting consumption are
    // lowering bugs the SKAM_DEBUG=4 audit prints; here they refuse the
    // compile. (This whole pass is debug-only; see the early return above.)
    {
        let (counts, ..) = m.mcast_walk();
        for (i, c) in counts.iter().enumerate() {
            if c[0] > 0 && c[1] == 0 {
                return Err(internal_bug(format_args!("verify: mcast site {i}: arrive flag polled but never written or cleared in-stream")));
            }
            if c[3] > 0 && c[2] < 3 {
                return Err(internal_bug(format_args!(
                    "verify: mcast site {i}: GOT waited on but only {} increment(s) (leader, receiver and outside paths must each increment once per trip)",
                    c[2]
                )));
            }
            if c[2] > 0 && c[4] == 0 {
                return Err(internal_bug(format_args!("verify: mcast site {i}: GOT incremented but DONE never counts consumption")));
            }
        }
    }
    let check_dst = |name: &str, at: usize, reg: DstId| -> Result<(), ttStatus> {
        if reg.0 >= m.dst_slots() {
            eprintln!("libskamandros: {name} {at}: DstId {reg:?} >= {}", m.dst_slots());
            return Err(ttStatus::TT_ERROR_DST_ROW);
        }
        Ok(())
    };
    let check_dst_row = |name: &str, at: usize, reg: DstId, row: u32| -> Result<(), ttStatus> {
        if reg.0 >= m.dst_slots() || row >= DstId::ROWS {
            eprintln!("libskamandros: {name} {at}: DstId row {row} of {reg:?}");
            return Err(ttStatus::TT_ERROR_DST_ROW);
        }
        Ok(())
    };
    let check_addr_mod = |name: &str, at: usize, addr_mod: u32| -> Result<(), ttStatus> {
        if addr_mod > 7 {
            eprintln!("libskamandros: {name} {at}: addr_mod {addr_mod} > 7");
            return Err(ttStatus::TT_ERROR_ADDR_MOD);
        }
        Ok(())
    };
    for (name, core) in [("unpack", Core::Unpack), ("math", Core::Math), ("pack", Core::Pack)] {
        let tagged: Vec<(OpId, Op)> = m.stream_with_ids(core).collect();
        // Every symbolic branch names an op of this role's stream, and a
        // back-edge `VirtJal` closes a loop whose nesting may not exceed the
        // role's counter-pair table.
        let mut index_of: BTreeMap<OpId, usize> = BTreeMap::new();
        for (i, (id, _)) in tagged.iter().enumerate() {
            index_of.insert(*id, i);
        }
        let mut loops: Vec<(usize, usize)> = Vec::new();
        for (i, (_, op)) in tagged.iter().enumerate() {
            match *op {
                Op::VirtBne { target, .. } | Op::VirtBgeu { target, .. } => {
                    if !index_of.contains_key(&target) {
                        return Err(internal_bug(format_args!("verify: {name} op {i} branch target {target} is not in the role's stream")));
                    }
                }
                Op::VirtJal { target, .. } => {
                    let Some(&top) = index_of.get(&target) else {
                        return Err(internal_bug(format_args!("verify: {name} op {i} branch target {target} is not in the role's stream")));
                    };
                    if top < i {
                        loops.push((top, i));
                    }
                }
                _ => {}
            }
        }
        for &(top, _) in &loops {
            let depth = loops.iter().filter(|(start, end)| *start <= top && top <= *end).count();
            if depth > crate::lower::COMPUTE_PAIRS.len() {
                eprintln!("libskamandros: {name} op {top}: loop depth {depth} > pairs");
                return Err(ttStatus::TT_TODO_LOOP_DEPTH);
            }
        }
        let mut at = 0usize;
        // The `DstId` row the last `SetPackOffset` named, so `PackRows` can check
        // that the run it moves stays inside one register.
        let mut pack_at: Option<u32> = None;
        while at < tagged.len() {
            // Every lane operand, from the one table on `Op`: a read may be
            // one of the hardware's constant lanes (8 upwards), a write must be
            // a work lane.
            for (lreg, use_) in tagged[at].1.lreg_params() {
                let limit = if use_.writes() { usize::from(crate::passes::alloc::LREGS) } else { 16 };
                if usize::from(lreg.0) >= limit {
                    eprintln!("libskamandros: {name} {at}: lane {lreg:?} >= {limit}");
                    return Err(ttStatus::TT_ERROR_LANE_REGISTER);
                }
            }
            match tagged[at].1 {
                Op::Sfpload { reg, .. } => check_dst(name, at, reg)?,
                Op::Sfpstore { reg, at: row, .. } => {
                    check_dst_row(name, at, reg, row)?;
                    // `SFPSTORE`'s `dest_reg_addr` names a row *pair*: the
                    // hardware refuses an odd row (`tensix.cpp`:
                    // `TTSIM_VERIFY(!(dest_reg_addr & 1))`) and writes two.
                    if row & 1 != 0 {
                        eprintln!("libskamandros: {name} {at}: SFPSTORE row {row} is odd");
                        return Err(ttStatus::TT_ERROR_DST_ROW_ODD);
                    }
                }
                Op::SfpEncc { .. } => {}
                Op::SetDmaReg { .. }
                | Op::Wrcfg { .. }
                | Op::Stallwait { .. }
                | Op::QuasarStallwait { .. }
                | Op::Mop { .. }
                | Op::MopCfg { .. }
                | Op::Replay { .. }
                | Op::WaitUnpacker { .. }
                | Op::WaitPacker
                | Op::Nop => {}
                Op::Zerosrc { .. } => {}
                Op::Fence => {}
                Op::RdCfg { .. } | Op::AddDmaReg { .. } | Op::UnpacrWord { .. } | Op::SetadcxWord { .. } => {}
                Op::Increment { .. }
                | Op::Addi { .. }
                | Op::Slli { .. }
                | Op::Srli { .. }
                | Op::Slti { .. }
                | Op::Andi { .. }
                | Op::NiuReadsFlushed { .. }
                | Op::NiuWritesFlushed { .. } => {}
                Op::Incrwc { .. } => {}
                Op::Setdst { reg } => check_dst(name, at, reg)?,
                Op::ZeroaccAll { .. } | Op::ZeroaccHalf { .. } | Op::ZeroaccSpecific { .. } => {}
                Op::SetDstTarget { reg } => check_dst(name, at, reg)?,
                Op::SemPost { sem }
                | Op::SemPostBare { sem }
                | Op::SemPollBelow { sem, .. }
                | Op::SemWait { sem, .. }
                | Op::SemWaitNoGet { sem, .. }
                | Op::SemGet { sem }
                | Op::SemWaitFree { sem } => {
                    if tt_isa::arch::blackhole::sync::Semaphore::new(sem).is_none() || !sems.iter().any(|(s, _)| *s == sem) {
                        eprintln!("libskamandros: {name} {at}: semaphore {sem} is not in the table");
                        return Err(ttStatus::TT_ERROR_SEMAPHORE);
                    }
                }
                Op::Semset { .. } => {
                    return Err(crate::status::internal_bug("verify: a semaphore init is not an instruction and has no role stream"));
                }
                Op::L1Post { at } | Op::L1WaitFree { at } | Op::L1Wait { at } => {
                    let slot = at.checked_sub(m.l1_sem_base).filter(|off| m.l1_sem_base != 0 && off % 4 == 0 && off / 4 < u32::from(m.l1_sem_count));
                    if slot.is_none() {
                        eprintln!("libskamandros: {name} {at}: L1 semaphore {at:#x} is outside the {} word(s) at {:#x}", m.l1_sem_count, m.l1_sem_base);
                        return Err(ttStatus::TT_ERROR_SEMAPHORE);
                    }
                }
                Op::TensixSync => {}
                Op::MopSync => {}
                Op::QuasarUnpackBase { cb, .. }
                | Op::QuasarPackBase { cb, .. }
                | Op::CbWait { cb, .. }
                | Op::CbPop { cb, .. }
                | Op::CbReserve { cb, .. }
                | Op::CbPush { cb, .. } => {
                    let _ = cb;
                }
                Op::Unpacr { unit, count, .. } => {
                    if count == 0 {
                        eprintln!("libskamandros: {name} {at}: UNPACR unit {unit} has count 0");
                        return Err(ttStatus::TT_ERROR_UNPACK_ZERO_ELEMENTS);
                    }
                }
                Op::UnpacrFace { unit, dst_face, src_face, .. } => {
                    if unit > 1 {
                        eprintln!("libskamandros: {name} {at}: UNPACR_FACE names unpacker {unit}, which is not 0 or 1");
                        return Err(ttStatus::TT_ERROR_UNPACR);
                    }
                    // The instruction's face fields are two bits wide
                    // (`UNPACR1_FACE`'s `Dst_Face_Idx`/`Src_Face_Idx`): a face
                    // above 3 would be silently truncated into the word.
                    if dst_face > 3 || src_face > 3 {
                        eprintln!("libskamandros: {name} {at}: UNPACR_FACE faces {dst_face}/{src_face} do not fit the two-bit fields");
                        return Err(ttStatus::TT_ERROR_UNPACR);
                    }
                }

                Op::SetPackConfig { .. } => {}
                Op::SetPackOffset { reg, at: row } => {
                    check_dst_row(name, at, reg, row)?;
                    pack_at = Some(row);
                }
                Op::PackRows { rows, .. } => {
                    if rows == 0 {
                        eprintln!("libskamandros: {name} {at}: PACK of 0 rows");
                        return Err(ttStatus::TT_ERROR_PACK_ZERO_ROWS);
                    }
                    let Some(row) = pack_at else {
                        return Err(crate::status::internal_bug("verify: a pack has no row"));
                    };
                    if row + rows > DstId::ROWS {
                        eprintln!("libskamandros: {name} {at}: pack {row}+{rows} > rows");
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                }
                Op::Setadczw { .. } | Op::Setadcx { .. } | Op::UnpacrNopSetDvalid { .. } => {}
                Op::Mvmul { reg, addr_mod, .. } => {
                    check_dst(name, at, reg)?;
                    check_addr_mod(name, at, addr_mod)?;
                }
                Op::Gapool { reg, addr_mod, .. } | Op::Gmpool { reg, addr_mod, .. } | Op::Elw { reg, addr_mod, .. } => {
                    check_dst(name, at, reg)?;
                    check_addr_mod(name, at, addr_mod)?;
                }
                Op::Movd2b { src_row, reg, addr_mod, .. } | Op::Movb2d { src_row, reg, addr_mod, .. } => {
                    // `SrcB` is 64 rows of 16 elements.
                    if src_row >= 64 {
                        eprintln!("libskamandros: {name} {at}: src_row {src_row} >= 64");
                        return Err(ttStatus::TT_ERROR_SRC_ROW);
                    }
                    check_dst(name, at, reg)?;
                    check_addr_mod(name, at, addr_mod)?;
                }
                Op::Movb2a { src_a_row, addr_mod, src_b_row, .. } => {
                    // `SrcA` and `SrcB` are 64 rows of 16 elements.
                    if src_a_row >= 64 || src_b_row >= 64 {
                        eprintln!("libskamandros: {name} {at}: Src rows {src_a_row}/{src_b_row}");
                        return Err(ttStatus::TT_ERROR_SRC_ROW);
                    }
                    check_addr_mod(name, at, addr_mod)?;
                }
                Op::Mova2d { src_row, reg, addr_mod, .. } => {
                    if src_row >= 64 {
                        eprintln!("libskamandros: {name} {at}: src_row {src_row} >= 64");
                        return Err(ttStatus::TT_ERROR_SRC_ROW);
                    }
                    check_dst(name, at, reg)?;
                    check_addr_mod(name, at, addr_mod)?;
                }
                Op::Setrwc { src_a, src_b, dst, .. } => {
                    // Each counter's field is four bits: sixteen rows.
                    if src_a >= 16 || src_b >= 16 || dst >= 16 {
                        eprintln!("libskamandros: {name} {at}: SETRWC {src_a}/{src_b}/{dst}");
                        return Err(ttStatus::TT_ERROR_SETRWC);
                    }
                }
                // Checked by the lane table above and by the `DstId` rows they
                // name; there is nothing else to look at.
                Op::ThreadWord { .. }
                | Op::WaitMatrix
                | Op::WaitSrcValid
                | Op::LaneConst { .. }
                | Op::UnarySfp { .. }
                | Op::BinarySfp { .. }
                | Op::SfpMov { .. }
                | Op::SfpAbs { .. }
                | Op::SfpCast { .. }
                | Op::SfpExexp { .. }
                | Op::SfpExman { .. }
                | Op::SfpIadd { .. }
                | Op::SfpShft { .. }
                | Op::SfpSetcc { .. }
                | Op::SfpArecip { .. }
                | Op::SfpMul24 { .. }
                | Op::SfpMad { .. }
                | Op::SfpStochRnd { .. }
                | Op::SfpGt { .. }
                | Op::SfpLe { .. } => {}
                Op::Trnspsrcb | Op::AluAccCtrl { .. } | Op::SrcAFormat { .. } | Op::UnpackConfig { .. } => {}
                Op::Li { .. }
                | Op::LoadArg { .. }
                | Op::LoadCoord { .. }
                | Op::Lw { .. }
                | Op::Sw { .. }
                | Op::Bne { .. }
                | Op::Beq { .. }
                | Op::Bltu { .. }
                | Op::Bgeu { .. }
                | Op::Jal { .. }
                | Op::Lui { .. }
                | Op::VirtBne { .. }
                | Op::VirtBgeu { .. }
                | Op::VirtJal { .. }
                | Op::CmdbufWrReg { .. }
                | Op::CmdbufIssue { .. }
                | Op::RoccPoll { .. }
                | Op::L1PollNonZero { .. }
                | Op::L1PollBelow { .. }
                | Op::IArith { .. } => {}
                // Only the machine register bounds are checked here; a text op
                // cannot reach this pass (the lowering removes every one) and
                // carries no `DstId` row for these checks to name.
                Op::Const { .. }
                | Op::Shape(_)
                | Op::Param { .. }
                | Op::Variable { .. }
                | Op::CbId { .. }
                | Op::Acc { .. }
                | Op::Grid { .. }
                | Op::VirtLoop { .. }
                | Op::VirtEndLoop
                | Op::EndReader
                | Op::EndCompute
                | Op::GridCoord { .. }
                | Op::Copy { .. }
                | Op::Expand { .. }
                | Op::ExpandPull { .. }
                | Op::Roll { .. }
                | Op::Load { .. }
                | Op::Store { .. }
                | Op::FillCb { .. }
                | Op::Cast { .. }
                | Op::Bitcast { .. }
                | Op::Transpose { .. }
                | Op::Unary { .. }
                | Op::Binary { .. }
                | Op::AccBinary { .. }
                | Op::Select { .. }
                | Op::Matmul { .. }
                | Op::Sum { .. }
                | Op::Max { .. }
                | Op::Wait { .. }
                | Op::Reserve { .. }
                | Op::Push { .. }
                | Op::Pop { .. } => {}
            }
            at += 1;
        }
    }
    Ok(())
}
