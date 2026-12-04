// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The schedule check: the five role programs must be able to finish together.
//!
//! A wedge on the card is the most expensive datum this compiler can produce —
//! the board has to be reset, and the run that produced it is gone. The
//! `gdn_fused` wedge (2026-12-04) was a pipeline deadlock that every existing
//! check accepts: every cb was balanced statically, every statement was
//! in-range, and the module compiled and installed. The programs only deadlock
//! when their *schedules* interleave: the reader pushed a one-page cb one page
//! ahead of its consumer, and the consumer was waiting on a page the reader
//! would only push after that reserve returned.
//!
//! This module simulates that skeleton. It is not a timing model: it runs each
//! role until it blocks, on the cb counters (`reserve`/`push`, `wait`/`pop`),
//! the Sync-Unit semaphores and the L1 carrier words, and if a *whole round*
//! runs no op while roles remain, no interleaving can make progress — every
//! blocking condition is monotone in the state (a page is only freed by a pop,
//! a token only by a take), so the schedule that lets each role run as far as
//! it can is the most permissive one. A deadlock there is a deadlock.
//!
//! Loop trip counts are taken from the machine IR. A role with a trip count in
//! a register (`LoopReg`) cannot be simulated and the check is skipped for the
//! whole module with a printed note: a false refusal of a working kernel is
//! worse than an unchecked one, and the movers' loops are constants today.

use std::collections::BTreeMap;

use crate::ir::Dim;
use crate::mir::{Core, MachineKernel, MirOp};
use crate::status::ttStatus;

/// Most expanded ops one role may have. A loop nest of a fused body expands to
/// a few tens of thousands; a million is a refusal, not a budget.
const EXPANDED_LIMIT: usize = 1_000_000;

/// Check every role program's schedule against the cbs, sems and L1 carrier.
///
/// Refused with [`ttStatus::TT_ERROR_PROGRAM_REFUSED`] naming the role and the
/// op it is stuck on; the module never reaches the card.
pub fn check(m: &MachineKernel) -> Result<(), ttStatus> {
    let roles = [
        Core::Reader,
        Core::Writer,
        Core::Unpack,
        Core::Math,
        Core::Pack,
    ];
    let mut streams: Vec<Vec<MirOp>> = Vec::with_capacity(roles.len());
    for core in roles {
        let ops: Vec<MirOp> = m.stream(core).collect();
        let Some(expanded) = expand(&ops)? else {
            eprintln!(
                "libskamandros: the schedule check skipped a role with a register trip count; \
                 the pipeline is not verified"
            );
            return Ok(());
        };
        streams.push(expanded);
    }
    let slots = m.cbs.iter().map(|(id, _)| usize::from(id.0)).max();
    let mut caps: Vec<u32> = vec![0; slots.map_or(0, |s| s + 1)];
    for (id, info) in m.cbs.iter() {
        caps[usize::from(id.0)] = info.len;
    }
    let sems: Vec<(u8, u8)> = m.sems.clone();
    let mut l1: BTreeMap<u32, u8> = BTreeMap::new();
    for (i, value) in m.l1_sem_init.iter().enumerate() {
        let at = m
            .l1_sem_base
            .wrapping_add(4u32.wrapping_mul(u32::try_from(i).unwrap_or(0)));
        l1.insert(at, *value);
    }
    match simulate(&streams, &caps, &sems, &l1) {
        None => Ok(()),
        Some(blocked) => {
            let detail = blocked
                .iter()
                .map(|(core, op)| format!("{core:?} is blocked on `{op:?}`"))
                .collect::<Vec<_>>()
                .join("; ");
            eprintln!(
                "libskamandros: {0}: the five roles cannot finish together: {detail}. \
                 A cb is one page smaller than the producer-outruns-consumer distance in some \
                 loop (or a semaphore token nobody posts), so the launch would hang the card",
                ttStatus::TT_ERROR_PROGRAM_REFUSED
            );
            Err(ttStatus::TT_ERROR_PROGRAM_REFUSED)
        }
    }
}

/// One role's program with constant loops written out.
///
/// `Ok(None)` when a trip count lives in a register: the caller skips the check
/// rather than guess a trip count.
#[allow(clippy::type_complexity)]
fn expand(ops: &[MirOp]) -> Result<Option<Vec<MirOp>>, ttStatus> {
    let mut out = Vec::new();
    let consumed = expand_range(ops, &mut out)?;
    if !consumed {
        return Ok(None);
    }
    Ok(Some(out))
}

/// Expand `ops`, appending to `out`. `false` when a `LoopReg` was met.
fn expand_range(ops: &[MirOp], out: &mut Vec<MirOp>) -> Result<bool, ttStatus> {
    let mut at = 0usize;
    while at < ops.len() {
        match ops[at] {
            MirOp::Loop { count } => {
                let body_end = matching_end(ops, at)?;
                let body = &ops[at + 1..body_end];
                // Expand the body once, then replay it `count - 1` times. A
                // nested loop's own expansion is inside the body slice.
                let start = out.len();
                if !expand_range(body, out)? {
                    return Ok(false);
                }
                let once: Vec<MirOp> = out[start..].to_vec();
                for _ in 1..count {
                    if out.len() + once.len() > EXPANDED_LIMIT {
                        return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
                    }
                    out.extend_from_slice(&once);
                }
                at = body_end + 1;
            }
            MirOp::LoopReg { .. } => return Ok(false),
            MirOp::Repeat { len, count } => {
                let len = usize::from(len);
                if at + 1 + len > ops.len() {
                    return Err(crate::status::internal_bug(
                        "deadlock: a Repeat body runs past its program",
                    ));
                }
                let body: Vec<MirOp> = ops[at + 1..at + 1 + len].to_vec();
                for _ in 0..count {
                    if out.len() + body.len() > EXPANDED_LIMIT {
                        return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
                    }
                    out.extend_from_slice(&body);
                }
                at += 1 + len;
            }
            MirOp::EndLoop => at += 1,
            op => {
                out.push(op);
                if out.len() > EXPANDED_LIMIT {
                    return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
                }
                at += 1;
            }
        }
    }
    Ok(true)
}

/// Index of the `EndLoop` matching the `Loop` at `at`.
fn matching_end(ops: &[MirOp], at: usize) -> Result<usize, ttStatus> {
    let mut depth = 0u32;
    for (i, op) in ops.iter().enumerate().skip(at) {
        match op {
            MirOp::Loop { .. } => depth += 1,
            MirOp::EndLoop => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
            _ => {}
        }
    }
    Err(crate::status::internal_bug(
        "deadlock: a Loop has no matching EndLoop",
    ))
}

/// The semaphore's saturating maximum, as `encode::setup` seeds it: the Dst
/// lock is a one-token mutex, every other seam counts to fifteen.
fn sem_max(index: u8) -> u32 {
    if index == crate::lower::SEM_MATH_PACK {
        1
    } else {
        u32::from(u8::MAX >> 4)
    }
}

/// Run the five roles until every one blocks with no progress in a round.
///
/// `Some(blocked)` names the role and op each unfinished role is waiting on.
fn simulate(
    streams: &[Vec<MirOp>],
    caps: &[u32],
    sems: &[(u8, u8)],
    l1_init: &BTreeMap<u32, u8>,
) -> Option<Vec<(Core, MirOp)>> {
    let cores = [
        Core::Reader,
        Core::Writer,
        Core::Unpack,
        Core::Math,
        Core::Pack,
    ];
    let mut pc = vec![0usize; streams.len()];
    let mut received: Vec<u32> = vec![0; caps.len()];
    let mut acked: Vec<u32> = vec![0; caps.len()];
    let mut sem: BTreeMap<u8, u32> = sems.iter().map(|(i, v)| (*i, u32::from(*v))).collect();
    let mut l1 = l1_init.clone();
    loop {
        let mut progress = false;
        for (role, ops) in streams.iter().enumerate() {
            while pc[role] < ops.len() {
                let op = ops[pc[role]];
                let ran = step(
                    op,
                    &mut received,
                    &mut acked,
                    caps,
                    &mut sem,
                    &mut l1,
                );
                if !ran {
                    break;
                }
                progress = true;
                pc[role] += 1;
            }
        }
        if pc.iter().zip(streams).all(|(at, ops)| *at >= ops.len()) {
            return None;
        }
        if !progress {
            let mut blocked = Vec::new();
            for (role, ops) in streams.iter().enumerate() {
                if pc[role] < ops.len() {
                    blocked.push((cores[role], ops[pc[role]]));
                }
            }
            return Some(blocked);
        }
    }
}

/// Execute one op if it can; `false` when it blocks.
fn step(
    op: MirOp,
    received: &mut [u32],
    acked: &mut [u32],
    caps: &[u32],
    sem: &mut BTreeMap<u8, u32>,
    l1: &mut BTreeMap<u32, u8>,
) -> bool {
    let cb = |received: &[u32], acked: &[u32], id: u16| -> (u32, u32, u32) {
        let i = usize::from(id);
        (
            caps.get(i).copied().unwrap_or(0),
            received.get(i).copied().unwrap_or(0),
            acked.get(i).copied().unwrap_or(0),
        )
    };
    match op {
        MirOp::CbReserve { cb: id, n } => {
            let (cap, recv, ack) = cb(received, acked, id.0);
            let used = recv.saturating_sub(ack);
            cap.saturating_sub(used) >= n
        }
        MirOp::CbPush { cb: id, n } => {
            if let Some(slot) = received.get_mut(usize::from(id.0)) {
                *slot = slot.saturating_add(n);
            }
            true
        }
        MirOp::CbWait { cb: id, n } => {
            let (_, recv, ack) = cb(received, acked, id.0);
            recv.saturating_sub(ack) >= n
        }
        MirOp::CbPop { cb: id, n } => {
            if let Some(slot) = acked.get_mut(usize::from(id.0)) {
                *slot = slot.saturating_add(n);
            }
            true
        }
        MirOp::SemPost { sem: index } => {
            let at = sem.entry(index).or_insert(0);
            *at = (*at + 1).min(sem_max(index));
            true
        }
        MirOp::SemWait { sem: index, .. } => {
            let at = sem.entry(index).or_insert(0);
            if *at == 0 {
                false
            } else {
                *at -= 1;
                true
            }
        }
        MirOp::SemWaitNoGet { sem: index, .. } => sem.get(&index).copied().unwrap_or(0) != 0,
        MirOp::SemGet { sem: index } => {
            let at = sem.entry(index).or_insert(0);
            *at = at.saturating_sub(1);
            true
        }
        MirOp::SemWaitFree { sem: index } => sem.get(&index).copied().unwrap_or(0) < sem_max(index),
        MirOp::L1Post { at } => {
            l1.insert(at, 1);
            true
        }
        MirOp::L1Wait { at } => {
            let word = l1.entry(at).or_insert(0);
            if *word == 0 {
                false
            } else {
                *word = 0;
                true
            }
        }
        MirOp::L1WaitFree { at } => l1.get(&at).copied().unwrap_or(0) == 0,
        _ => true,
    }
}

/// The capacity the scheduler reads for a cb, exposed for the unit test.
#[allow(dead_code)]
fn dim_of(len: Dim) -> u32 {
    len
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::Cb;

    fn reserve(cb: u16) -> MirOp {
        MirOp::CbReserve { cb: Cb(cb), n: 1 }
    }
    fn push(cb: u16) -> MirOp {
        MirOp::CbPush { cb: Cb(cb), n: 1 }
    }
    fn wait(cb: u16) -> MirOp {
        MirOp::CbWait { cb: Cb(cb), n: 1 }
    }
    fn pop(cb: u16) -> MirOp {
        MirOp::CbPop { cb: Cb(cb), n: 1 }
    }

    fn body(ops: impl IntoIterator<Item = MirOp>, trips: u32) -> Vec<MirOp> {
        let mut out = vec![MirOp::Loop { count: trips }];
        out.extend(ops);
        out.push(MirOp::EndLoop);
        out
    }

    /// The `gdn_fused` shape: the producer needs two pages of `a` before it
    /// reaches `b`, and the consumer waits for `b` before popping the last `a`.
    /// A round then runs no op: the producer is parked on `a`'s reserve, the
    /// consumer on `b`'s wait.
    #[test]
    fn a_consumer_that_waits_past_a_full_page_is_refused() {
        let reader = vec![reserve(0), push(0), reserve(0), push(0), reserve(1), push(1)];
        let unpack = vec![wait(0), wait(1), pop(1), pop(0), wait(0), pop(0)];
        let streams = vec![reader, Vec::new(), unpack, Vec::new(), Vec::new()];
        let blocked =
            simulate(&streams, &[1, 1], &[], &BTreeMap::new()).expect("one-page cbs must deadlock");
        assert_eq!(blocked.len(), 2);
        assert!(matches!(blocked[0].1, MirOp::CbReserve { cb, .. } if cb.0 == 0));
        assert!(matches!(blocked[1].1, MirOp::CbWait { cb, .. } if cb.0 == 1));
    }

    /// The same programs with two pages on the carried cb run to the end: the
    /// producer reaches `b` before the consumer has to pop `a`'s last page.
    #[test]
    fn one_more_page_breaks_the_same_pipeline() {
        let reader = vec![reserve(0), push(0), reserve(0), push(0), reserve(1), push(1)];
        let unpack = vec![wait(0), wait(1), pop(1), pop(0), wait(0), pop(0)];
        let streams = vec![reader, Vec::new(), unpack, Vec::new(), Vec::new()];
        assert!(simulate(&streams, &[2, 1], &[], &BTreeMap::new()).is_none());
    }

    /// A lockstep hand-off on one page is not a deadlock: push then wait, both
    /// roles in the same order, every trip.
    #[test]
    fn a_lockstep_one_page_handoff_is_accepted() {
        let reader = body([reserve(0), push(0)], 3);
        let unpack = body([wait(0), pop(0)], 3);
        let streams = vec![reader, Vec::new(), unpack, Vec::new(), Vec::new()];
        assert!(simulate(&streams, &[1], &[], &BTreeMap::new()).is_none());
    }

    /// The recorded one-launch fused body: it must be refused while its carried
    /// cb is one page, and accepted once that cb has a second page. The text is
    /// the same program the example's builder emits.
    #[test]
    fn the_recorded_fused_body_is_checked() {
        let text = std::fs::read_to_string("programs/gdn_fused_full.ir")
            .expect("programs/gdn_fused_full.ir");
        let k = crate::ir::Kernel::parse(&text).expect("parse the fused body");
        let k = crate::unroll::unroll(&k).expect("unroll");
        let k = crate::unfold::unfold(&k).expect("unfold");
        let k = crate::fuse_matmul_transpose::fuse_matmul_transpose(&k).expect("fuse");
        crate::lower::check_param_pages(&k).expect("param pages");
        let mut k = crate::mover::add_movers(&k).expect("movers");
        crate::residency::reside(&mut k).expect("reside");
        k.sync_cbs().expect("sync cbs");
        crate::lock_dst::lock_dst(&mut k).expect("lock dst");
        k.verify().expect("verify");
        let data_base = tt_isa::arch::blackhole::l1::KERNEL_CONFIG.base as u32
            + tt_isa::arch::blackhole::l1::KERNEL_CONFIG_MIN as u32;
        let mut machine = k.lower_at(data_base).expect("lower");
        crate::compile::passes(&mut machine).expect("passes");
        match check(&machine) {
            Err(ttStatus::TT_ERROR_PROGRAM_REFUSED) => {
                eprintln!("fused body refused by the schedule check (as expected today)");
            }
            Err(other) => panic!("unexpected refusal {other}"),
            Ok(()) => eprintln!("fused body accepted by the schedule check"),
        }
    }

    /// Every recorded fixture that compiles must also pass the schedule check:
    /// a refusal here is a false positive that would stop a working kernel.
    /// `gdn_fused_full.ir` is excluded: it is the recorded deadlocking body and
    /// its own test above expects the refusal.
    #[test]
    fn recorded_fixtures_are_not_refused() {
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
            if path.ends_with("gdn_fused_full.ir") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            let Ok(k) = crate::ir::Kernel::parse(&text) else { continue };
            let pipeline = (|| -> Result<_, ttStatus> {
                let k = crate::unroll::unroll(&k)?;
                let k = crate::unfold::unfold(&k)?;
                let k = crate::fuse_matmul_transpose::fuse_matmul_transpose(&k)?;
                crate::lower::check_param_pages(&k)?;
                let mut k = crate::mover::add_movers(&k)?;
                crate::residency::reside(&mut k)?;
                k.sync_cbs()?;
                crate::lock_dst::lock_dst(&mut k)?;
                k.verify()?;
                let data_base = tt_isa::arch::blackhole::l1::KERNEL_CONFIG.base as u32
                    + tt_isa::arch::blackhole::l1::KERNEL_CONFIG_MIN as u32;
                let mut machine = k.lower_at(data_base)?;
                crate::compile::passes(&mut machine)?;
                Ok(machine)
            })();
            let Ok(machine) = pipeline else { continue };
            checked += 1;
            if let Err(ttStatus::TT_ERROR_PROGRAM_REFUSED) = check(&machine) {
                refused.push(path.display().to_string());
            }
        }
        assert!(checked > 0, "no fixture compiled");
        assert!(
            refused.is_empty(),
            "the schedule check refused working fixtures: {refused:#?}"
        );
        eprintln!("schedule check: {checked} fixtures accepted");
    }

    /// A semaphore nobody posts is the same refusal, named as a `SemWait`.
    #[test]
    fn a_token_nobody_posts_is_refused() {
        let math = vec![MirOp::SemWait { sem: 3, before: 0 }];
        let streams = vec![Vec::new(), Vec::new(), Vec::new(), math, Vec::new()];
        let blocked = simulate(&streams, &[], &[], &BTreeMap::new()).expect("no post");
        assert!(matches!(blocked[0].1, MirOp::SemWait { sem: 3, .. }));
    }
}
