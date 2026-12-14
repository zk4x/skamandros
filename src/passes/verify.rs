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
use crate::kernel::{Kernel, OpId};
use crate::op::Op;
use crate::status::{internal_bug, ttStatus};

/// The largest product of nested loop bounds a program may compile.
///
/// The bounds are folded (`Kernel::const_i32`) and multiplied along each
/// nesting path. A bound the compiler cannot fold is left alone: it becomes the
/// runtime `LoopReg` in the lowering and its trips are the launch argument's.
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
            return Err(internal_bug(format_args!(
                "verify: a pass left a program its own parse would refuse: {status}"
            )));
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
        if let Err(what) =
            walk(self, &ids, 0, ids.len(), &ends, &mut state).and_then(|()| state.section_end())
        {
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
            if outstanding < 0 || outstanding > depth {
                return Err(internal_bug(format_args!(
                    "verify: cb {cb} ends holding {outstanding} page(s), depth {depth}"
                )));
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
    /// that is the `LoopReg` the lowering mints. `LoopReg` trips a register
    /// holds can only be checked by the launch's arguments, not here.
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
                        return Err(format!(
                            "loop path {} has {trips} trips: bound {n} is negative",
                            loop_path(&open, i, folded)
                        ));
                    }
                    let trips = match folded {
                        Some(n) => parent.saturating_mul(n as u32 as u64),
                        None => parent,
                    };
                    if trips > MAX_LOOP_TRIPS {
                        return Err(format!(
                            "loop path {} has {trips} trips, over the {MAX_LOOP_TRIPS} ceiling",
                            loop_path(&open, i, folded)
                        ));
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
                Op::Binary {
                    op: op @ (BOp::Div | BOp::Mod),
                    b,
                    ..
                } => {
                    if self.const_i32(b) == Some(0) {
                        let name = match op {
                            BOp::Div => "div",
                            BOp::Mod => "mod",
                            _ => unreachable!(),
                        };
                        return Err(format!(
                            "{name} at op {id} has a divisor that folds to zero"
                        ));
                    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The ids in program order, the order [`Kernel::scan_loops`] walks.
    fn ids(k: &Kernel) -> Vec<OpId> {
        k.ops().map(|(id, _)| id).collect()
    }

    /// A bound of `-1` is 2^32-1 trips, which spins on the board instead of
    /// failing the compile. The refusal names the path and the product.
    #[test]
    fn a_negative_loop_bound_is_refused_with_its_product() {
        const PROGRAM: &str = "\
grid 1,1
%n = const i32 -1
%i = loop %n
endloop
";
        let k = Kernel::parse(PROGRAM).expect("parses");
        let what = k
            .scan_loops(&ids(&k))
            .expect_err("a -1 bound must be refused");
        assert!(what.contains("-1"), "{what}");
        assert!(what.contains("4294967295"), "{what}");
        assert!(what.contains("loop path"), "{what}");
    }

    /// The dense example's `grid 1,1` reference (`dense::program` in
    /// `examples/qwen3.8-27b-tenstorrent`): one site walks every output tile
    /// and every K block. It is legitimate — the band's answers are compared
    /// against it — so the trip budget must not refuse it.
    fn reference_program(k_blocks: usize, n_tiles: usize) -> String {
        let mut text = String::new();
        let mut w = |line: String| {
            text.push_str(&line);
            text.push('\n');
        };
        w("grid 1,1".into());
        w(format!("%pa = param bf16 {}", k_blocks * 1024));
        w(format!("%pb = param bf16 {}", k_blocks * n_tiles * 1024));
        w(format!("%pc = param f32 {}", n_tiles * 1024));
        w("%ba = buffer bf16 32,32".into());
        w("%bb = buffer bf16 32,32".into());
        w("%bo = buffer f32 32,32".into());
        w("%acc = acc f32 32,32".into());
        w("%zero = const f32 0".into());
        w(format!("%nkb = const i32 {k_blocks}"));
        w(format!("%nt = const i32 {n_tiles}"));
        w("%t = loop %nt".into());
        w("  store 32,32 %acc = %zero".into());
        w("  %k = loop %nkb".into());
        w("    copy 32,32 %ba [0] = %pa [%k]".into());
        w("    load 32,32 %a = %ba [0]".into());
        w("    %kt = mul %k %nt".into());
        w("    %pbk = add %kt %t".into());
        w("    copy 32,32 %bb [0] = %pb [%pbk]".into());
        w("    load 32,32 %b = %bb [0]".into());
        w("    matmul %acc %a %b".into());
        w("  endloop".into());
        w("  store 32,32 %bo [0] = %acc".into());
        w("  copy 32,32 %pc [%t] = %bo [0]".into());
        w("endloop".into());
        text
    }

    /// The benchmark band's largest path: a 160-page K walk around a 3-site
    /// band is 480 trips, well inside the ceiling. The dense reference's own
    /// paths — 192 tiles x 160 K and 1024 tiles x 160 K — compile too: 30 720
    /// trips must pass, and 163 840 is the tree's largest legitimate product.
    #[test]
    fn a_loop_nest_of_160_by_3_trips_passes() {
        const PROGRAM: &str = "\
grid 1,1
%a = const i32 160
%b = const i32 3
%i = loop %a
%j = loop %b
endloop
endloop
";
        let k = Kernel::parse(PROGRAM).expect("parses");
        k.scan_loops(&ids(&k))
            .expect("480 trips is inside the ceiling");
        k.verify().expect("the nest verifies");
    }

    /// The dense reference body compiles at both tile counts. Run explicitly:
    /// the 160-by-1024 body takes seconds to compile in a debug build.
    #[test]
    #[ignore]
    fn the_dense_reference_compiles() {
        for (k_blocks, n_tiles) in [(160usize, 192usize), (160, 1024)] {
            let text = reference_program(k_blocks, n_tiles);
            let k = Kernel::parse(&text).expect("the dense reference parses");
            crate::compile::compile(&k, crate::kernel::Target::Blackhole)
                .expect("the dense reference compiles");
        }
    }

    /// A `div` whose divisor folds to zero is the shape that leaves a bound
    /// negative; it is refused and named.
    #[test]
    fn a_div_by_a_folded_zero_is_refused() {
        const PROGRAM: &str = "\
grid 1,1
%x = const i32 8
%z = const i32 0
%q = div %x %z
";
        let k = Kernel::parse(PROGRAM).expect("parses");
        let what = k
            .scan_loops(&ids(&k))
            .expect_err("a zero divisor must be refused");
        assert!(what.contains("div"), "{what}");
        assert!(what.contains("zero"), "{what}");
    }

    /// A divisor that is a launch scalar is not known at compile time: it is
    /// the launch's value and is left alone.
    #[test]
    fn a_div_by_a_parameter_passes() {
        const PROGRAM: &str = "\
grid 1,1
%x = const i32 8
%d = param i32 0
%q = div %x %d
";
        let k = Kernel::parse(PROGRAM).expect("parses");
        k.scan_loops(&ids(&k))
            .expect("an unknown divisor is left alone");
        k.verify().expect("the program verifies");
    }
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
fn walk(
    k: &Kernel,
    ids: &[OpId],
    from: usize,
    to: usize,
    ends: &[usize],
    state: &mut Fifo,
) -> Result<(), &'static str> {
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
                    // ring's steady state. Credit it, or the body's first wait
                    // looks at an empty fifo.
                    // A zero-or-one-trip body is walked inside its parent's
                    // walk, where the pages it waits for were credited by the
                    // parent's seed: seeding it again overshoots the ring.
                    let mut carried: BTreeMap<OpId, i64> = BTreeMap::new();
                    for j in if branch { body_end } else { i + 1 }..body_end {
                        match *k.at(ids[j]) {
                            Op::Wait { cb, n } => {
                                let e = carried.entry(cb).or_insert(0);
                                *e = (*e).max(i64::from(n));
                            }
                            Op::Push { cb, .. } => {
                                carried.entry(cb).or_insert(0);
                            }
                            _ => {}
                        }
                    }
                    for (cb, n) in carried {
                        let pages = state.at_mut(cb);
                        if pages.available() < n {
                            pages.received += n - pages.available();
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
        Op::Cb { len, .. } => Ok(i64::from(len)),
        _ => Err("a circular-buffer operation names a value that is not a cb"),
    }
}
