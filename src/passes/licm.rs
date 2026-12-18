// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Loop-invariant code motion over the machine IR.
//!
//! The machine program is one flat list, and every op carries the core it runs
//! on. Traversal is therefore per core: a hoist moves an op inside its own
//! core's stream and never touches another core's orders. The counted loops are
//! the concrete back-edge `VirtJal`s whose close is `Addi`/`VirtBgeu`/`VirtJal`;
//! a literal zero count and a runtime-computed bound never hoist — moving a
//! body out of either would run it when the program does not.
//!
//! Only a *prefix* of a loop body is moved. Hoisting a write earlier than a
//! read of the state it writes would change what that read sees, so a config
//! write that is preceded by an op in the body stays where it is. The target
//! this pass was written for — a `SETC16`/`Setrwc` block at the top of a tile
//! body — is exactly such a prefix.
//!
//! The one thing the pass must never do is change the program, so the
//! hoistable set is a whitelist of value-less hardware-configuration writes.
//! `Setrwc`/`Incrwc` are not in it: they reset or advance the row counters the
//! Matrix Unit and the SFPU mutate as they run, so the value a later iteration
//! starts from is *not* the value the op writes. The same goes for semaphores,
//! cb operations, NoC requests and polls, L1/DRAM stores, and every op that
//! writes a `DstId` or a lane register. Anything not in the whitelist is left in
//! place; a missed hoist is free.

use std::collections::{HashMap, HashSet};

use crate::dtype::DType;
use crate::kernel::{Core, Kernel, Op, OpId, OpKind, PackMask};
use crate::passes::algebraics::{each_reg_read, is_pure_scalar, move_source, rbit, reads_mask, reg_write, writes_mask};
use crate::status::ttStatus;

/// The configuration state a hoistable op writes.
///
/// One variant per register bank entry the machine IR names, so two writes to
/// the same state conflict and two distinct states do not. `ThreadCfg` is a
/// `ThreadConfig` entry, which `SETC16` addresses by entry number; the rest are
/// the `Config` banks and the unpacker's/packer's own address state, which are
/// different spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum State {
    ThreadCfg(u16),
    Adczw,
    Adcx(u8),
    UnpackCfg(u8),
    AluAccCtrl,
    SrcAFormat,
    PackCfg,
    PackOffset,
    UnpackDst,
}

/// The one predicate: what a hoistable op writes, or `None` for every op that
/// stays where it is.
///
/// The arms are the predicate's whole list. An op that gains a new config
/// register (a new `Op` variant) is not hoistable until it is added here —
/// by omission, never by a wildcard that guesses.
fn write_state(op: &Op) -> Option<State> {
    match *op {
        Op::ThreadWord { addr, .. } => Some(State::ThreadCfg(addr)),
        Op::Setadczw { .. } => Some(State::Adczw),
        Op::Setadcx { unit, .. } => Some(State::Adcx(unit)),
        Op::UnpackConfig { unit, .. } => Some(State::UnpackCfg(unit)),
        Op::AluAccCtrl { .. } => Some(State::AluAccCtrl),
        Op::SrcAFormat { .. } => Some(State::SrcAFormat),
        Op::SetPackConfig { .. } => Some(State::PackCfg),
        Op::SetPackOffset { .. } => Some(State::PackOffset),
        Op::Setdst { .. } => Some(State::UnpackDst),
        _ => None,
    }
}

/// One op with its position in its core's stream, so a move can name both the
/// op and the loop marker it moves before. Borrows the snapshot's op: only
/// ops that actually move are cloned, at the insert.
#[derive(Clone, Copy)]
struct Item<'a> {
    at: usize,
    op: &'a Op,
}

/// Take the invariant configuration writes out of a loop body.
///
/// The writes need not be the body's leading run: an address computed in
/// per-iteration registers (`Li`/`Lw`/`IArith`) and a dataflow wait do not
/// read the unpacker's or the packer's configuration, so a write to that
/// configuration may move above them. A write is taken only when the body
/// writes its state exactly once and every op between the body head and it is
/// in [`transparent`]. The configuration fields are immediates (the two ops
/// that carry a `DstId` carry the tile index, not a CPU register), so there is
/// no operand to check -- the invariance test zyx's
/// `loop_invariant_code_motion` makes over an op's operands
/// (`zyx/src/kernel/licm.rs`) holds by construction here. Anything else stops
/// the scan, because a missed hoist is free and a wrong one is a wrong
/// program.
fn take_prefix<'a>(body: &mut Vec<Item<'a>>) -> Vec<Item<'a>> {
    let mut counts = HashMap::new();
    for item in body.iter() {
        if let Some(state) = write_state(item.op) {
            *counts.entry(state).or_default() += 1;
        }
    }
    let mut hoist: Vec<usize> = Vec::new();
    // The states a read before the current position consumes. A write may pass
    // only ops that do not read the state it writes. A `ThreadCfg` entry has no
    // dedicated reader modelled here, so it is conservative: any preceding
    // Tensix op that is not itself a configuration write may read it.
    let mut read_before: HashSet<State> = HashSet::new();
    let mut tt_before = 0usize;
    for (at, item) in body.iter().enumerate() {
        if let Some(state) = write_state(item.op) {
            let passable = !matches!(state, State::ThreadCfg(_)) || tt_before == 0;
            if counts.get(&state).copied().unwrap_or(0) == 1 && !read_before.contains(&state) && passable {
                hoist.push(at);
            }
        }
        scan_reads(item.op, &mut read_before, &mut tt_before);
    }
    hoist.sort_unstable();
    let mut out = Vec::with_capacity(hoist.len());
    for at in hoist.into_iter().rev() {
        out.push(body.remove(at));
    }
    out.reverse();
    out
}

/// Collect every configuration state an op may read, and count the Tensix ops
/// that are neither configuration writes nor transparent to configuration.
fn scan_reads(op: &Op, states: &mut HashSet<State>, tt: &mut usize) {
    if write_state(op).is_none() && !transparent(op) {
        *tt += 1;
    }
    for state in [
        State::Adczw,
        State::UnpackDst,
        State::PackCfg,
        State::PackOffset,
        State::AluAccCtrl,
        State::SrcAFormat,
    ] {
        if reads_state(op, state) {
            states.insert(state);
        }
    }
    for unit in 0..2u8 {
        for state in [State::Adcx(unit), State::UnpackCfg(unit)] {
            if reads_state(op, state) {
                states.insert(state);
            }
        }
    }
}

/// Does this op read the configuration state? A write replaces the state and
/// reads nothing; a Tensix op that is not one of the known readers is assumed
/// to read everything, so it stops a hoist.
fn reads_state(op: &Op, state: State) -> bool {
    match op {
        // `_llk_unpack_configure_addresses_`/`UNPACR`: the walker's offsets,
        // the unit's format and this unit's destination select.
        Op::Unpacr { unit, .. } => matches!(state, State::Adczw | State::UnpackDst) || state == State::Adcx(*unit) || state == State::UnpackCfg(*unit),
        // `UNPACR_FACE`: the same unpack walk. The faces ride in the op's own
        // operands, but the unit's format bank is still the config the unpack
        // reads, and the conservative reading stops a hoist that could reorder
        // one across it.
        Op::UnpacrFace { unit, .. } => matches!(state, State::Adczw | State::UnpackDst) || state == State::Adcx(*unit) || state == State::UnpackCfg(*unit),
        // The packer reads its own format, its tile select and the address
        // modifiers.
        Op::PackRows { .. } => {
            matches!(state, State::Adczw | State::PackCfg | State::PackOffset)
        }
        // An FPU product walks the `DstId` with the address modifier.
        Op::Mvmul { .. } | Op::Mop { .. } => state == State::Adczw,
        op if write_state(op).is_some() => false,
        op if transparent(op) => false,
        _ => true,
    }
}

/// Does this op touch only RISC-V state -- integer/decimal arithmetic, memory,
/// the counter, a wait or a poll -- so that a configuration write may move
/// above it?
///
/// The list is deliberately narrow: every Tensix op that could read a
/// configuration bank is absent, as is every staging write to the
/// configuration bus (`Rdcfg`, `Wrcfg`, `Setdmareg`), and every branch or
/// nested block (`take_prefix` stops at those by construction).
fn transparent(op: &Op) -> bool {
    matches!(
        op,
        Op::Li { .. }
            | Op::LoadArg { .. }
            | Op::LoadCoord { .. }
            | Op::Lw { .. }
            | Op::Sw { .. }
            | Op::Slli { .. }
            | Op::Srli { .. }
            | Op::Slti { .. }
            | Op::Andi { .. }
            | Op::IArith { .. }
            | Op::Bne { .. }
            | Op::Increment { .. }
            | Op::Semset { .. }
            | Op::SemPost { .. }
            | Op::SemPostBare { .. }
            | Op::SemPollBelow { .. }
            | Op::SemWait { .. }
            | Op::SemWaitNoGet { .. }
            | Op::SemWaitFree { .. }
            | Op::SemGet { .. }
            | Op::CbWait { .. }
            | Op::CbPop { .. }
            | Op::CbReserve { .. }
            | Op::CbPush { .. }
            | Op::L1PollNonZero { .. }
            | Op::L1PollBelow { .. }
    )
}

// ---- Generalized scalar LICM: dominance tree, dominance frontiers, SSA metadata ----

const EXTERNAL: usize = usize::MAX;

fn bitset_ids(words: &[u64]) -> Vec<usize> {
    let mut out = Vec::new();
    for (wi, &word) in words.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let b = w.trailing_zeros() as usize;
            out.push(wi * 64 + b);
            w &= w - 1;
        }
    }
    out
}

fn bitset_has(words: &[u64], bit: usize) -> bool {
    (words[bit / 64] & (1u64 << (bit % 64))) != 0
}

fn bitset_set(words: &mut [u64], bit: usize) {
    words[bit / 64] |= 1u64 << (bit % 64);
}

fn explicit_reads(op: &Op) -> Vec<u8> {
    let mut out = Vec::new();
    each_reg_read(op, |r| {
        if !out.contains(&r) {
            out.push(r);
        }
    });
    out
}

fn is_control(op: &Op) -> bool {
    matches!(
        op,
        Op::VirtBne { .. } | Op::VirtBgeu { .. } | Op::VirtJal { .. } | Op::Bne { .. } | Op::Beq { .. } | Op::Bltu { .. } | Op::Bgeu { .. } | Op::Jal { .. }
    )
}

fn op_cost(op: &Op) -> u64 {
    match op {
        Op::Li { .. } => 2,
        Op::LoadCoord { .. } => 3,
        Op::IArith { op: crate::kernel::IOp::Eq | crate::kernel::IOp::Ne, .. } => 2,
        Op::VirtBne { .. } | Op::VirtBgeu { .. } => 2,
        _ => 1,
    }
}

fn set_dest(op: &mut Op, reg: u8) -> bool {
    match op {
        Op::Li { reg: r, .. } | Op::LoadArg { reg: r, .. } | Op::Lw { reg: r, .. } | Op::LoadCoord { reg: r, .. } => {
            *r = reg;
            true
        }
        Op::Addi { d, .. } | Op::Slli { d, .. } | Op::Srli { d, .. } | Op::Slti { d, .. } | Op::Andi { d, .. } | Op::IArith { d, .. } | Op::Lui { d, .. } => {
            *d = reg;
            true
        }
        _ => false,
    }
}

fn apply_subst(op: &Op, subs: &[(u8, u8)]) -> Op {
    let mut op = op.clone();
    for &(from, to) in subs {
        if let Some(next) = subst_reads(&op, from, to) {
            op = next;
        }
    }
    op
}

#[derive(Clone, Copy)]
struct UseRec {
    op: usize,
    explicit: bool,
    read_write: bool,
}

struct LoopInfo {
    id: usize,
    header_block: usize,
    block_in_loop: Vec<bool>,
    anchor: usize,
    excluded: Vec<u8>,
    count: Option<u32>,
    sw_a0: bool,
}

struct SsaInfo {
    ids: Vec<OpId>,
    block_of: Vec<usize>,
    dom: Vec<Vec<u64>>,
    reachable: Vec<bool>,
    protected: Vec<bool>,
    branch_targets: HashSet<usize>,
    op_def_ids: Vec<Vec<(u8, usize)>>,
    def_op: Vec<usize>,
    def_block: Vec<usize>,
    reads: Vec<Vec<(u8, usize)>>,
    uses_of_def: Vec<Vec<UseRec>>,
    loops: Vec<LoopInfo>,
}

impl SsaInfo {
    fn block_dominates(&self, a: usize, b: usize) -> bool {
        if a == b {
            return true;
        }
        if !self.reachable[a] || !self.reachable[b] {
            return false;
        }
        bitset_has(&self.dom[b], a)
    }

    fn op_dominates(&self, a: usize, b: usize) -> bool {
        if a == b {
            return true;
        }
        let ba = self.block_of[a];
        let bb = self.block_of[b];
        if ba == bb { a < b } else { self.block_dominates(ba, bb) }
    }

    fn read_def(&self, at: usize, reg: u8) -> usize {
        for (r, d) in &self.reads[at] {
            if *r == reg {
                return *d;
            }
        }
        EXTERNAL
    }

    fn is_phi(&self, did: usize) -> bool {
        did != EXTERNAL && self.def_op[did] == EXTERNAL
    }

    fn op_dst_def(&self, k: &Kernel, op_idx: usize) -> Option<usize> {
        let dst = reg_write(k.at(self.ids[op_idx]))?;
        self.op_def_ids[op_idx].iter().find(|(r, _)| *r == dst).map(|(_, d)| *d)
    }
}

fn build_ssa(k: &Kernel, core: Core) -> Result<SsaInfo, ttStatus> {
    let ids = crate::passes::algebraics::core_ids(k, core);
    let len = ids.len();
    let mut index_of = HashMap::new();
    for (i, &id) in ids.iter().enumerate() {
        index_of.insert(id, i);
    }
    let fence = std::env::var_os("SKAM_NO_FENCE").is_none();
    let raw = crate::passes::algebraics::resolve_branches(k, &ids, fence)?;
    let mut raw_targets: HashMap<usize, usize> = HashMap::new();
    let mut protected = vec![false; len];
    let mut branch_targets: HashSet<usize> = HashSet::new();
    for (b, t) in raw {
        let (Some(&bi), Some(&ti)) = (index_of.get(&b), index_of.get(&t)) else {
            continue;
        };
        raw_targets.insert(bi, ti);
        branch_targets.insert(ti);
        let (lo, hi) = if bi <= ti { (bi, ti) } else { (ti, bi) };
        for p in &mut protected[lo..=hi] {
            *p = true;
        }
    }
    for &id in &ids {
        match *k.at(id) {
            Op::VirtBne { target, .. } | Op::VirtBgeu { target, .. } | Op::VirtJal { target, .. } => {
                if let Some(&t) = index_of.get(&target) {
                    branch_targets.insert(t);
                }
            }
            _ => {}
        }
    }
    let replay_mask = k.replay_mask()?;
    let replay: HashMap<OpId, bool> = k.ops().map(|(id, _)| id).zip(replay_mask).collect();
    for (i, &id) in ids.iter().enumerate() {
        if replay.get(&id).copied().unwrap_or(false) || matches!(*k.at(id), Op::Replay { load: true, count, .. } if count > 0) {
            protected[i] = true;
        }
        // `unpack_context` (after LICM) recognizes a stored unpack base address
        // by the adjacent `Li cfg_addr` + `Sw` through that same register.
        // Hoisting the `Li` breaks that adjacency and changes the context plan.
        if let Op::Li { reg, .. } = *k.at(id)
            && let Some(&next) = ids.get(i + 1)
            && matches!(*k.at(next), Op::Sw { base, at: 0, .. } if base == reg)
        {
            protected[i] = true;
        }
    }
    let mut succs = vec![Vec::new(); len];
    for i in 0..len {
        let op = k.at(ids[i]);
        let mut s = Vec::new();
        let mut push = |x: usize| {
            if !s.contains(&x) {
                s.push(x);
            }
        };
        match *op {
            Op::VirtJal { target, .. } => {
                if let Some(&t) = index_of.get(&target) {
                    push(t);
                }
            }
            Op::VirtBne { target, .. } | Op::VirtBgeu { target, .. } => {
                if i + 1 < len {
                    push(i + 1);
                }
                if let Some(&t) = index_of.get(&target) {
                    push(t);
                }
            }
            Op::Jal { .. } => {
                if let Some(&t) = raw_targets.get(&i) {
                    push(t);
                }
            }
            Op::Bne { .. } | Op::Beq { .. } | Op::Bltu { .. } | Op::Bgeu { .. } => {
                if i + 1 < len {
                    push(i + 1);
                }
                if let Some(&t) = raw_targets.get(&i) {
                    push(t);
                }
            }
            _ => {
                if i + 1 < len {
                    push(i + 1);
                }
            }
        }
        succs[i] = s;
    }
    let mut leaders = vec![false; len];
    if len > 0 {
        leaders[0] = true;
    }
    for i in 1..len {
        if is_control(k.at(ids[i - 1])) || branch_targets.contains(&i) {
            leaders[i] = true;
        }
    }
    let mut blocks = Vec::new();
    let mut block_of = vec![0usize; len];
    let mut at = 0usize;
    while at < len {
        let start = at;
        at += 1;
        while at < len && !leaders[at] {
            at += 1;
        }
        let b = blocks.len();
        for x in &mut block_of[start..at] {
            *x = b;
        }
        blocks.push((start, at));
    }
    let nb = blocks.len();
    let mut pred_blocks = vec![Vec::new(); nb];
    let mut succ_blocks = vec![Vec::new(); nb];
    for i in 0..len {
        let b = block_of[i];
        for &s in &succs[i] {
            let sb = block_of[s];
            if sb != b {
                if !pred_blocks[sb].contains(&b) {
                    pred_blocks[sb].push(b);
                }
                if !succ_blocks[b].contains(&sb) {
                    succ_blocks[b].push(sb);
                }
            }
        }
    }
    let mut reachable = vec![false; nb];
    if nb > 0 {
        reachable[0] = true;
        let mut work = vec![0usize];
        while let Some(b) = work.pop() {
            for &s in &succ_blocks[b] {
                if !reachable[s] {
                    reachable[s] = true;
                    work.push(s);
                }
            }
        }
    }
    let words = nb.div_ceil(64);
    let mut all_ones = vec![0u64; words];
    for b in 0..nb {
        bitset_set(&mut all_ones, b);
    }
    let mut dom = vec![vec![0u64; words]; nb];
    for b in 0..nb {
        if reachable[b] {
            if b == 0 {
                bitset_set(&mut dom[b], 0);
            } else {
                dom[b] = all_ones.clone();
            }
        } else {
            bitset_set(&mut dom[b], b);
        }
    }
    loop {
        let mut changed = false;
        for b in 0..nb {
            if b == 0 || !reachable[b] {
                continue;
            }
            let preds: Vec<usize> = pred_blocks[b].iter().copied().filter(|p| reachable[*p]).collect();
            let mut new_dom = vec![0u64; words];
            if preds.is_empty() {
                bitset_set(&mut new_dom, b);
            } else {
                new_dom = dom[preds[0]].clone();
                for p in &preds[1..] {
                    for w in 0..words {
                        new_dom[w] &= dom[*p][w];
                    }
                }
                bitset_set(&mut new_dom, b);
            }
            if new_dom != dom[b] {
                dom[b] = new_dom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut idom: Vec<Option<usize>> = vec![None; nb];
    for b in 0..nb {
        if !reachable[b] || b == 0 {
            continue;
        }
        let mut best: Option<(usize, usize)> = None;
        for d in 0..nb {
            if d == b || !bitset_has(&dom[b], d) {
                continue;
            }
            let n = bitset_ids(&dom[d]).len();
            if best.is_none_or(|(_, bn)| n > bn) {
                best = Some((d, n));
            }
        }
        idom[b] = best.map(|(d, _)| d);
    }
    let mut df = vec![vec![0u64; words]; nb];
    for y in 0..nb {
        if !reachable[y] {
            continue;
        }
        let preds: Vec<usize> = pred_blocks[y].iter().copied().filter(|p| reachable[*p]).collect();
        if preds.len() < 2 {
            continue;
        }
        let stop = idom[y];
        for p in preds {
            let mut runner = p;
            while Some(runner) != stop && reachable[runner] {
                bitset_set(&mut df[runner], y);
                match idom[runner] {
                    Some(parent) => runner = parent,
                    None => break,
                }
            }
        }
    }
    let mut def_op: Vec<usize> = Vec::new();
    let mut def_block: Vec<usize> = Vec::new();
    let mut op_def_ids: Vec<Vec<(u8, usize)>> = vec![Vec::new(); len];
    let mut def_blocks_of_reg: Vec<Vec<usize>> = vec![Vec::new(); 32];
    for i in 0..len {
        let mut w = writes_mask(k.at(ids[i]));
        while w != 0 {
            let r = w.trailing_zeros() as u8;
            w &= w - 1;
            if r == 0 {
                continue;
            }
            let did = def_op.len();
            def_op.push(i);
            def_block.push(block_of[i]);
            op_def_ids[i].push((r, did));
            if !def_blocks_of_reg[r as usize].contains(&block_of[i]) {
                def_blocks_of_reg[r as usize].push(block_of[i]);
            }
        }
    }
    let mut phi_present = vec![vec![false; 32]; nb];
    for r in 1..32usize {
        let mut work: Vec<usize> = def_blocks_of_reg[r].iter().copied().filter(|b| reachable[*b]).collect();
        work.sort_unstable();
        work.dedup();
        while let Some(x) = work.pop() {
            for y in bitset_ids(&df[x]) {
                if !phi_present[y][r] {
                    phi_present[y][r] = true;
                    work.push(y);
                }
            }
        }
    }
    let mut phi_def: Vec<Vec<Option<usize>>> = vec![vec![None; 32]; nb];
    let mut phis_by_block: Vec<Vec<(u8, usize)>> = vec![Vec::new(); nb];
    for b in 0..nb {
        for r in 1..32u8 {
            if phi_present[b][r as usize] {
                let did = def_op.len();
                def_op.push(EXTERNAL);
                def_block.push(b);
                phi_def[b][r as usize] = Some(did);
                phis_by_block[b].push((r, did));
            }
        }
    }
    let mut reads: Vec<Vec<(u8, usize)>> = vec![Vec::new(); len];
    let mut uses_of_def: Vec<Vec<UseRec>> = vec![Vec::new(); def_op.len()];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (b, parent) in idom.iter().enumerate() {
        if let Some(parent) = *parent {
            children[parent].push(b);
        }
    }
    let mut stacks: Vec<Vec<usize>> = vec![Vec::new(); 32];
    if nb > 0 {
        rename_block(0, &blocks, &ids, k, &op_def_ids, &phis_by_block, &children, &succ_blocks, &mut stacks, &mut reads, &mut uses_of_def);
    }
    let mut loops = Vec::new();
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();
    for i in 0..len {
        for &s in &succs[i] {
            let hb = block_of[s];
            let tb = block_of[i];
            if hb == tb || !reachable[hb] || !reachable[tb] || !bitset_has(&dom[tb], hb) {
                continue;
            }
            if !seen_edges.insert((hb, tb)) {
                continue;
            }
            let Op::VirtJal { target, .. } = *k.at(ids[i]) else {
                continue;
            };
            if index_of.get(&target) != Some(&blocks[hb].0) {
                continue;
            }
            let mut set: HashSet<usize> = HashSet::new();
            set.insert(hb);
            set.insert(tb);
            let mut work = if tb != hb { vec![tb] } else { Vec::new() };
            while let Some(b) = work.pop() {
                for &p in &pred_blocks[b] {
                    if set.insert(p) {
                        work.push(p);
                    }
                }
            }
            let externals: Vec<usize> = pred_blocks[hb].iter().copied().filter(|p| !set.contains(p) && reachable[*p]).collect();
            if externals.len() != 1 {
                continue;
            }
            let entry_block = externals[0];
            let (es, ee) = blocks[entry_block];
            if ee <= es {
                continue;
            }
            let branch_idx = ee - 1;
            let head_idx = blocks[hb].0;
            if s != head_idx || head_idx != branch_idx + 2 || protected[branch_idx] || i == 0 {
                continue;
            }
            let Op::VirtBne { target: bt, .. } = *k.at(ids[branch_idx]) else {
                continue;
            };
            if index_of.get(&bt) != Some(&head_idx) {
                continue;
            }
            let Op::VirtBgeu { a: index, b: limit, .. } = *k.at(ids[i - 1]) else {
                continue;
            };
            if branch_idx < 1 {
                continue;
            }
            let (open_start, count) = match *k.at(ids[branch_idx - 1]) {
                Op::Li { reg, value } if reg == limit && branch_idx >= 2 => {
                    let Op::Li { reg: idx, value: v0 } = *k.at(ids[branch_idx - 2]) else {
                        continue;
                    };
                    if idx != index || v0 != 0 {
                        continue;
                    }
                    (branch_idx - 2, Some(value))
                }
                Op::Li { reg, .. } if reg == index => (branch_idx - 1, None),
                _ => continue,
            };
            if protected[open_start] {
                continue;
            }
            let mut block_in_loop = vec![false; nb];
            for &b in &set {
                block_in_loop[b] = true;
            }
            let mut sw_a0 = false;
            for b in &set {
                let (bs, be) = blocks[*b];
                for &id in &ids[bs..be] {
                    if matches!(*k.at(id), Op::Sw { base, .. } if base == crate::riscv::reg::A0) {
                        sw_a0 = true;
                    }
                }
            }
            loops.push(LoopInfo { id: 0, header_block: hb, block_in_loop, anchor: open_start, excluded: vec![index, limit], count, sw_a0 });
        }
    }
    loops.sort_by_key(|l| std::cmp::Reverse(l.block_in_loop.iter().filter(|x| **x).count()));
    for (i, l) in loops.iter_mut().enumerate() {
        l.id = i;
    }
    Ok(SsaInfo { ids, block_of, dom, reachable, protected, branch_targets, op_def_ids, def_op, def_block, reads, uses_of_def, loops })
}

#[allow(clippy::too_many_arguments)]
fn rename_block(
    b: usize,
    blocks: &[(usize, usize)],
    ids: &[OpId],
    k: &Kernel,
    op_def_ids: &[Vec<(u8, usize)>],
    phis_by_block: &[Vec<(u8, usize)>],
    children: &[Vec<usize>],
    succ_blocks: &[Vec<usize>],
    stacks: &mut [Vec<usize>],
    reads: &mut [Vec<(u8, usize)>],
    uses_of_def: &mut [Vec<UseRec>],
) {
    let mut pushed: Vec<u8> = Vec::new();
    for &(r, did) in &phis_by_block[b] {
        stacks[r as usize].push(did);
        pushed.push(r);
    }
    let (bs, be) = blocks[b];
    for i in bs..be {
        let op = k.at(ids[i]);
        let rm = reads_mask(op);
        let rw_mask = writes_mask(op);
        let explicit = explicit_reads(op);
        for r in 0..32u8 {
            if (rm & rbit(r)) == 0 {
                continue;
            }
            let did = if r == 0 {
                EXTERNAL
            } else {
                stacks[r as usize].last().copied().unwrap_or(EXTERNAL)
            };
            reads[i].push((r, did));
            if did != EXTERNAL {
                let rw = (rw_mask & rbit(r)) != 0;
                let ex = explicit.contains(&r);
                uses_of_def[did].push(UseRec { op: i, explicit: ex, read_write: rw });
            }
        }
        for &(r, did) in &op_def_ids[i] {
            stacks[r as usize].push(did);
            pushed.push(r);
        }
    }
    for &s in &succ_blocks[b] {
        for &(r, _) in &phis_by_block[s] {
            let did = stacks[r as usize].last().copied().unwrap_or(EXTERNAL);
            if did != EXTERNAL {
                uses_of_def[did].push(UseRec { op: EXTERNAL, explicit: false, read_write: false });
            }
        }
    }
    for &c in &children[b] {
        rename_block(c, blocks, ids, k, op_def_ids, phis_by_block, children, succ_blocks, stacks, reads, uses_of_def);
    }
    for &r in pushed.iter().rev() {
        stacks[r as usize].pop();
    }
}

fn loop_contains_op(info: &SsaInfo, lp: &LoopInfo, op: usize) -> bool {
    lp.block_in_loop[info.block_of[op]]
}

fn loop_contains_loop(outer: &LoopInfo, inner: &LoopInfo) -> bool {
    outer.block_in_loop[inner.header_block]
}

fn candidate_base(k: &Kernel, info: &SsaInfo, op_idx: usize) -> bool {
    if !info.reachable[info.block_of[op_idx]] || info.protected[op_idx] || info.branch_targets.contains(&op_idx) {
        return false;
    }
    let op = k.at(info.ids[op_idx]);
    let lw_a0 = matches!(*op, Op::Lw { base, .. } if base == crate::riscv::reg::A0);
    if !is_pure_scalar(op) && !lw_a0 {
        return false;
    }
    if move_source(op).is_some() {
        return false;
    }
    let Some(dst) = reg_write(op) else {
        return false;
    };
    if dst == crate::riscv::reg::ZERO
        || dst == crate::riscv::reg::A0
        || dst == crate::riscv::reg::A6
        || dst == crate::riscv::reg::T5
        || dst == crate::riscv::reg::S5
    {
        return false;
    }
    if info.loops.iter().any(|lp| lp.excluded.contains(&dst)) {
        return false;
    }
    true
}

fn def_available_outside(info: &SsaInfo, did: usize, lp: &LoopInfo) -> bool {
    if did == EXTERNAL {
        return true;
    }
    if info.is_phi(did) {
        let pb = info.def_block[did];
        if lp.block_in_loop[pb] {
            return false;
        }
        return info.block_dominates(pb, info.block_of[lp.anchor]);
    }
    let j = info.def_op[did];
    if lp.block_in_loop[info.block_of[j]] {
        return false;
    }
    info.op_dominates(j, lp.anchor)
}

fn compute_targets(op_idx: usize, k: &Kernel, info: &SsaInfo, computed: &mut [bool], target: &mut [Option<usize>], visiting: &mut [bool]) -> Option<usize> {
    if computed[op_idx] {
        return target[op_idx];
    }
    if visiting[op_idx] {
        return None;
    }
    visiting[op_idx] = true;
    let mut found = None;
    if candidate_base(k, info, op_idx) {
        let op = k.at(info.ids[op_idx]);
        let dst = reg_write(op).unwrap_or(0);
        let block = info.block_of[op_idx];
        let mut chains: Vec<usize> = info.loops.iter().filter(|l| l.block_in_loop[block]).map(|l| l.id).collect();
        chains.sort_by_key(|&li| std::cmp::Reverse(info.loops[li].block_in_loop.iter().filter(|x| **x).count()));
        for li in chains {
            let lp = &info.loops[li];
            if lp.excluded.contains(&dst) {
                continue;
            }
            if lp.sw_a0 && (matches!(*op, Op::LoadArg { .. }) || matches!(*op, Op::Lw { base, .. } if base == crate::riscv::reg::A0)) {
                continue;
            }
            let mut ok = true;
            for r in explicit_reads(op) {
                if r == 0 {
                    continue;
                }
                let did = info.read_def(op_idx, r);
                if did == EXTERNAL {
                    continue;
                }
                if info.is_phi(did) {
                    if !def_available_outside(info, did, lp) {
                        ok = false;
                        break;
                    }
                } else {
                    let d = info.def_op[did];
                    if !loop_contains_op(info, lp, d) {
                        if !def_available_outside(info, did, lp) {
                            ok = false;
                            break;
                        }
                    } else {
                        let Some(td) = compute_targets(d, k, info, computed, target, visiting) else {
                            ok = false;
                            break;
                        };
                        if !(td == li || loop_contains_loop(&info.loops[td], lp)) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if ok {
                found = Some(li);
                break;
            }
        }
    }
    visiting[op_idx] = false;
    computed[op_idx] = true;
    target[op_idx] = found;
    found
}

fn op_exec_factor(info: &SsaInfo, op_idx: usize) -> u64 {
    let block = info.block_of[op_idx];
    let mut f = 1u64;
    for lp in &info.loops {
        if lp.block_in_loop[block] {
            let c = match lp.count {
                Some(0) => return 0,
                Some(n) => n as u64,
                None => 1,
            };
            f = f.saturating_mul(c);
        }
    }
    f
}

fn target_exec_factor(info: &SsaInfo, target_id: usize) -> u64 {
    let target_lp = &info.loops[target_id];
    let mut f = 1u64;
    for lp in &info.loops {
        if lp.id != target_lp.id && loop_contains_loop(lp, target_lp) {
            let c = match lp.count {
                Some(0) => return 0,
                Some(n) => n as u64,
                None => 1,
            };
            f = f.saturating_mul(c);
        }
    }
    f
}

struct Layout {
    persistent: Vec<usize>,
    copies: HashMap<usize, bool>,
    order_by_target: HashMap<usize, Vec<usize>>,
    pos_by_op: HashMap<usize, usize>,
    temps_by_target: HashMap<usize, Vec<(usize, usize)>>,
}

fn layout_selection(k: &Kernel, info: &SsaInfo, target: &[Option<usize>], deps: &[Vec<usize>], selected: &[usize], free_count: usize) -> Option<Layout> {
    let tset: HashSet<usize> = selected.iter().copied().collect();
    for &i in selected {
        if deps[i].iter().any(|d| !tset.contains(d)) {
            return None;
        }
        target[i]?;
    }
    let mut order_by_target: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut pos_by_op: HashMap<usize, usize> = HashMap::new();
    let mut targets_seen: Vec<usize> = Vec::new();
    for &i in selected {
        let li = target[i]?;
        if let std::collections::hash_map::Entry::Vacant(e) = order_by_target.entry(li) {
            e.insert(Vec::new());
            targets_seen.push(li);
        }
        order_by_target.get_mut(&li).unwrap().push(i);
    }
    for li in &targets_seen {
        let mut ops = order_by_target.get(li).unwrap().clone();
        ops.sort_unstable();
        let mut state: HashMap<usize, u8> = HashMap::new();
        let mut out: Vec<usize> = Vec::new();
        fn visit(
            op: usize,
            li: usize,
            tset: &HashSet<usize>,
            target: &[Option<usize>],
            deps: &[Vec<usize>],
            state: &mut HashMap<usize, u8>,
            out: &mut Vec<usize>,
        ) -> bool {
            match state.get(&op).copied().unwrap_or(0) {
                1 => return false,
                2 => return true,
                _ => {}
            }
            state.insert(op, 1);
            for &d in &deps[op] {
                if !tset.contains(&d) {
                    return false;
                }
                if target[d] == Some(li) && !visit(d, li, tset, target, deps, state, out) {
                    return false;
                }
            }
            state.insert(op, 2);
            out.push(op);
            true
        }
        for &op in &ops {
            if !visit(op, *li, &tset, target, deps, &mut state, &mut out) {
                return None;
            }
        }
        for (pos, &op) in out.iter().enumerate() {
            pos_by_op.insert(op, pos);
        }
        order_by_target.insert(*li, out);
    }
    let mut copies: HashMap<usize, bool> = HashMap::new();
    for &i in selected {
        let did = info.op_dst_def(k, i)?;
        let copy = info.uses_of_def[did].iter().any(|u| {
            if u.op == EXTERNAL || !u.explicit {
                return true;
            }
            if tset.contains(&u.op) {
                return false;
            }
            u.read_write
        });
        copies.insert(i, copy);
    }
    let mut persistent: Vec<usize> = Vec::new();
    let mut temps_by_target: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for &i in selected {
        let did = info.op_dst_def(k, i)?;
        let li = target[i]?;
        let pos_i = *pos_by_op.get(&i)?;
        let mut persist = copies[&i];
        let mut end = pos_i;
        if !persist {
            for u in &info.uses_of_def[did] {
                if u.op == EXTERNAL || !tset.contains(&u.op) {
                    persist = true;
                    break;
                }
                if target[u.op] != Some(li) {
                    persist = true;
                    break;
                }
                let p = *pos_by_op.get(&u.op)?;
                if p > end {
                    end = p;
                }
            }
        }
        if persist {
            persistent.push(i);
        } else {
            temps_by_target.entry(li).or_default().push((i, end));
        }
    }
    persistent.sort_unstable();
    if persistent.len() > free_count {
        return None;
    }
    let avail = free_count - persistent.len();
    for intervals in temps_by_target.values_mut() {
        intervals.sort_by_key(|&(op, _)| pos_by_op.get(&op).copied().unwrap_or(0));
        let mut active: Vec<usize> = Vec::new();
        for &(op, end) in intervals.iter() {
            let start = *pos_by_op.get(&op)?;
            active.retain(|e| *e > start);
            if active.len() >= avail {
                return None;
            }
            if end > start {
                active.push(end);
            }
        }
    }
    Some(Layout { persistent, copies, order_by_target, pos_by_op, temps_by_target })
}

impl Kernel {
    fn hoist_scalar_general(&mut self, core: Core) -> Result<(), ttStatus> {
        let info = build_ssa(self, core)?;
        let len = info.ids.len();
        if len == 0 || info.loops.is_empty() {
            return Ok(());
        }
        let mut used = 0u32;
        for id in &info.ids {
            let op = self.at(*id);
            used |= reads_mask(op) | writes_mask(op);
        }
        // S5 is never a hoist destination: the Blackhole mover encoder emits
        // its NoC completion-count seed (`lw s5, t5, ...`) outside the IR, so a
        // fresh slot here would overwrite that seed on mover cores.
        let candidates = [
            crate::riscv::reg::S0,
            crate::riscv::reg::S1,
            crate::riscv::reg::S2,
            crate::riscv::reg::S3,
            crate::riscv::reg::S4,
            crate::riscv::reg::S6,
            crate::riscv::reg::S7,
            crate::riscv::reg::S8,
            crate::riscv::reg::S9,
            crate::riscv::reg::S10,
            crate::riscv::reg::S11,
        ];
        let free: Vec<u8> = candidates.into_iter().filter(|r| (used & rbit(*r)) == 0).collect();
        if free.is_empty() {
            return Ok(());
        }
        let mut computed = vec![false; len];
        let mut target: Vec<Option<usize>> = vec![None; len];
        let mut visiting = vec![false; len];
        for i in 0..len {
            compute_targets(i, self, &info, &mut computed, &mut target, &mut visiting);
        }
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); len];
        let mut benefit: Vec<u64> = vec![0; len];
        for i in 0..len {
            let Some(li) = target[i] else {
                continue;
            };
            let lp = &info.loops[li];
            let op = self.at(info.ids[i]);
            for r in explicit_reads(op) {
                if r == 0 {
                    continue;
                }
                let did = info.read_def(i, r);
                if did != EXTERNAL && !info.is_phi(did) {
                    let j = info.def_op[did];
                    if loop_contains_op(&info, lp, j) && !deps[i].contains(&j) {
                        deps[i].push(j);
                    }
                }
            }
            let orig = op_exec_factor(&info, i);
            let after = target_exec_factor(&info, li);
            if orig > after {
                benefit[i] = op_cost(op).saturating_mul(orig - after);
            }
        }
        let mut closure_cache: HashMap<usize, Vec<usize>> = HashMap::new();
        fn closure(op: usize, deps: &[Vec<usize>], cache: &mut HashMap<usize, Vec<usize>>, out: &mut Vec<usize>) {
            if out.contains(&op) {
                return;
            }
            if let Some(c) = cache.get(&op) {
                for &x in c {
                    if !out.contains(&x) {
                        out.push(x);
                    }
                }
                return;
            }
            let mut local = Vec::new();
            for &d in &deps[op] {
                closure(d, deps, cache, &mut local);
            }
            local.push(op);
            cache.insert(op, local.clone());
            for x in local {
                if !out.contains(&x) {
                    out.push(x);
                }
            }
        }
        let mut cands: Vec<usize> = (0..len).filter(|&i| target[i].is_some() && benefit[i] > 0).collect();
        let closure_benefit: HashMap<usize, u64> = cands
            .iter()
            .map(|&i| {
                let mut cl = Vec::new();
                closure(i, &deps, &mut closure_cache, &mut cl);
                (i, cl.iter().map(|&x| benefit[x]).sum::<u64>())
            })
            .collect();
        cands.sort_by(|a, b| closure_benefit.get(b).cmp(&closure_benefit.get(a)).then_with(|| benefit[*b].cmp(&benefit[*a])).then_with(|| a.cmp(b)));
        let mut selected: Vec<usize> = Vec::new();
        let mut changed = true;
        while changed {
            changed = false;
            for &i in &cands {
                let mut cl = Vec::new();
                closure(i, &deps, &mut closure_cache, &mut cl);
                let mut trial = selected.clone();
                let mut added = false;
                for x in cl {
                    if !trial.contains(&x) {
                        trial.push(x);
                        added = true;
                    }
                }
                if !added {
                    continue;
                }
                trial.sort_unstable();
                if layout_selection(self, &info, &target, &deps, &trial, free.len()).is_some() {
                    selected = trial;
                    changed = true;
                }
            }
        }
        if selected.is_empty() {
            return Ok(());
        }
        let layout = layout_selection(self, &info, &target, &deps, &selected, free.len())
            .ok_or_else(|| crate::status::internal_bug("licm: selected plan became infeasible"))?;
        let mut fresh: HashMap<usize, u8> = HashMap::new();
        let p = layout.persistent.len();
        for (idx, &op) in layout.persistent.iter().enumerate() {
            fresh.insert(op, free[idx]);
        }
        let temp_pool: Vec<u8> = free[p..].to_vec();
        let mut target_ids: Vec<usize> = layout.order_by_target.keys().copied().collect();
        target_ids.sort_unstable();
        for li in target_ids {
            let order = &layout.order_by_target[&li];
            let temps: HashSet<usize> = layout.temps_by_target.get(&li).map(|v| v.iter().map(|&(op, _)| op).collect()).unwrap_or_default();
            let mut temp_intervals: Vec<(usize, usize)> = Vec::new();
            for &op in order {
                if temps.contains(&op) {
                    let end = layout.temps_by_target.get(&li).and_then(|v| v.iter().find(|&&(o, _)| o == op).map(|&(_, e)| e)).unwrap_or(layout.pos_by_op[&op]);
                    temp_intervals.push((layout.pos_by_op[&op], end));
                }
            }
            let mut free_slots: Vec<usize> = (0..temp_pool.len()).collect();
            let mut active: Vec<(usize, usize)> = Vec::new();
            for &op in order {
                if !temps.contains(&op) {
                    continue;
                }
                let start = layout.pos_by_op[&op];
                let end = temp_intervals.iter().find(|&&(s, _)| s == start).map(|&(_, e)| e).unwrap_or(start);
                let mut keep = Vec::new();
                for (e, s) in active {
                    if e <= start {
                        free_slots.push(s);
                    } else {
                        keep.push((e, s));
                    }
                }
                active = keep;
                let slot = free_slots.pop().ok_or_else(|| crate::status::internal_bug("licm: temp slot exhausted after feasible layout"))?;
                fresh.insert(op, temp_pool[slot]);
                if end > start {
                    active.push((end, slot));
                } else {
                    free_slots.push(slot);
                }
            }
        }
        let mut hoisted_by_target: HashMap<usize, Vec<(usize, Op)>> = HashMap::new();
        let selected_set: HashSet<usize> = selected.iter().copied().collect();
        let mut fresh_by_def: HashMap<usize, u8> = HashMap::new();
        for &i in &selected {
            if let Some(did) = info.op_dst_def(self, i) {
                fresh_by_def.insert(did, fresh[&i]);
            }
        }
        for &i in &selected {
            let op0 = self.at(info.ids[i]).clone();
            let mut subs = Vec::new();
            for r in explicit_reads(&op0) {
                if r == 0 {
                    continue;
                }
                let did = info.read_def(i, r);
                if let Some(&fr) = fresh_by_def.get(&did)
                    && fr != r
                {
                    subs.push((r, fr));
                }
            }
            let mut h = apply_subst(&op0, &subs);
            if !set_dest(&mut h, fresh[&i]) {
                return Err(crate::status::internal_bug(format_args!("licm: selected op has no scalar destination: {op0:?}")));
            }
            let li = target[i].unwrap();
            hoisted_by_target.entry(li).or_default().push((i, h));
        }
        let mut selected_orig: HashMap<usize, Op> = HashMap::new();
        for &i in &selected {
            selected_orig.insert(i, self.at(info.ids[i]).clone());
        }
        for idx in 0..len {
            if selected_set.contains(&idx) {
                continue;
            }
            let op0 = self.at(info.ids[idx]).clone();
            let rw_mask = writes_mask(&op0);
            let mut subs = Vec::new();
            for r in explicit_reads(&op0) {
                if r == 0 || (rw_mask & rbit(r)) != 0 {
                    continue;
                }
                let did = info.read_def(idx, r);
                if let Some(&fr) = fresh_by_def.get(&did)
                    && fr != r
                {
                    subs.push((r, fr));
                }
            }
            if !subs.is_empty() {
                let new_op = apply_subst(&op0, &subs);
                *self.at_mut(info.ids[idx]) = new_op;
            }
        }
        for &i in &selected {
            let id = info.ids[i];
            if layout.copies.get(&i).copied().unwrap_or(false) {
                let op0 = &selected_orig[&i];
                let dst = reg_write(op0).unwrap_or(0);
                *self.at_mut(id) = Op::Addi { d: dst, s: fresh[&i], imm: 0 };
            } else {
                self.unlink_op(id);
            }
        }
        let mut targets: Vec<usize> = hoisted_by_target.keys().copied().collect();
        targets.sort_unstable();
        for li in targets {
            let anchor_id = info.ids[info.loops[li].anchor];
            let order = &layout.order_by_target[&li];
            let hoisted = hoisted_by_target.remove(&li).unwrap();
            let map: HashMap<usize, Op> = hoisted.into_iter().collect();
            for &s in order {
                if let Some(op) = map.get(&s) {
                    self.insert_op_before(anchor_id, core, op.clone());
                }
            }
        }
        Ok(())
    }
}

/// Hoist the loop-invariant config prefixes of every core's loops.
///
/// The three compute roles and the two movers each have their own stream; a
/// move puts the op before the loop's open sequence on the same core, so every
/// op that does not move keeps its position and no other core's stream is
/// touched.
impl Kernel {
    pub fn licm(&mut self) -> Result<(), ttStatus> {
        hoist_pack_config(self);
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            let pairs: &[(u8, u8)] = match core {
                Core::Reader | Core::Writer => &crate::lower::MOVER_PAIRS,
                Core::Unpack | Core::Math | Core::Pack => &crate::lower::COMPUTE_PAIRS,
            };
            // The core's stream, in program order: its own ids, read live. A
            // hoist moves an op inside this stream only, so no other core's
            // stream changes under the scan below.
            let kind = OpKind::from(core);
            let stream: Vec<OpId> =
                self.ops_with_kind().filter(|(_, k, _)| *k == kind).filter(|(_, _, op)| !matches!(op, Op::Semset { .. })).map(|(id, _, _)| id).collect();
            if stream.is_empty() {
                continue;
            }
            let mut index_of: HashMap<OpId, usize> = HashMap::new();
            for (i, &id) in stream.iter().enumerate() {
                index_of.insert(id, i);
            }
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (i, &id) in stream.iter().enumerate() {
                if let Op::VirtJal { target, .. } = *self.at(id)
                    && let Some(&top) = index_of.get(&target)
                    && top < i
                {
                    spans.push((top, i));
                }
            }
            // Innermost loops first: an inner hoist can then be seen by the
            // enclosing loop's own prefix on a later scan.
            let mut ordered = spans.clone();
            ordered.sort_unstable_by_key(|(top, _)| std::cmp::Reverse(*top));
            for &(top, back) in &ordered {
                if back >= 3 && matches!(*self.at(stream[back - 3]), Op::Incrwc { src_a: 0, src_b: 0, dst: 2 }) {
                    continue;
                }
                let v = top.saturating_sub(2);
                if v >= stream.len() || !matches!(*self.at(stream[v]), Op::VirtBne { .. }) || back < 2 {
                    continue;
                }
                let depth = spans.iter().filter(|(t, b)| *t < top && top <= *b).count();
                let Some(&(index, limit)) = pairs.get(depth) else {
                    continue;
                };
                let is_const = v >= 2
                    && matches!(*self.at(stream[v - 2]), Op::Li { reg, .. } if reg == index)
                    && matches!(*self.at(stream[v - 1]), Op::Li { reg, .. } if reg == limit);
                if !is_const {
                    continue;
                }
                let count = match *self.at(stream[v - 1]) {
                    Op::Li { value, .. } => value,
                    _ => 0,
                };
                if count == 0 {
                    continue;
                }
                let open_start = v - 2;
                let close_start = back - 2;
                if top + 1 >= close_start {
                    continue;
                }
                // A nested loop or conditional would need its own structural
                // boundary; skip this level and let the inner loop hoist its
                // own prefix.
                if (top + 1..close_start).any(|at| {
                    matches!(
                        *self.at(stream[at]),
                        Op::VirtBne { .. }
                            | Op::VirtBgeu { .. }
                            | Op::VirtJal { .. }
                            | Op::Bne { .. }
                            | Op::Beq { .. }
                            | Op::Bltu { .. }
                            | Op::Bgeu { .. }
                            | Op::Jal { .. }
                            | Op::Lui { .. }
                    )
                }) {
                    continue;
                }
                let mut body: Vec<Item> = (top + 1..close_start).map(|at| Item { at, op: self.at(stream[at]) }).collect();
                let hoisted = take_prefix(&mut body);
                if hoisted.is_empty() {
                    continue;
                }
                // The ids are collected before the move: the hoisted items
                // borrow the ops, and the move edits the list.
                let move_ids: Vec<OpId> = hoisted.iter().map(|item| stream[item.at]).collect();
                let anchor = stream[open_start];
                for id in move_ids {
                    self.move_op_before(id, anchor);
                }
            }
        }
        for core in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            self.hoist_scalar_general(core)?;
        }
        Ok(())
    }
}

/// tt-metal programs the packer's config once, at init, and the per-tile body
/// carries only the destination and the address: `pack_init` runs before the
/// loop and `_llk_pack_` reconfigures the per-tile state (`llk_pack.h`).
///
/// The lowering emits `SetPackConfig` where the store is, i.e. behind the
/// pack's wait, and once per output tile. Every repeat of the same config is
/// dropped here (a config is write-only state and only another config changes
/// it), and when one config is all the program uses it moves to just before the
/// pack's first blocking op: the packer is then configured while math still
/// owns `DstId`, instead of after the wait.
pub(super) fn hoist_pack_config(m: &mut Kernel) {
    let ids: Vec<OpId> = m.ops_with_kind().map(|(id, _, _)| id).collect();
    let mut current: Option<(DType, PackMask, bool)> = None;
    let mut kept: Vec<OpId> = Vec::new();
    for &id in &ids {
        if m.ops[id].kind == OpKind::Pack {
            if let Op::SetPackConfig { dtype, mask, l1_acc } = m.ops[id].op {
                let key = (dtype, mask, l1_acc);
                if current == Some(key) {
                    m.unlink_op(id);
                    continue;
                }
                current = Some(key);
                kept.push(id);
            }
        }
    }
    if kept.len() == 1 {
        let src = kept[0];
        let before = ids.iter().take_while(|&&id| id != src).copied().find(|&id| {
            m.ops[id].kind == OpKind::Pack
                && matches!(
                    m.ops[id].op,
                    Op::SemWait { .. } | Op::SemWaitNoGet { .. } | Op::SemWaitFree { .. } | Op::CbWait { .. } | Op::CbReserve { .. } | Op::WaitPacker
                )
        });
        if let Some(target) = before {
            m.move_op_before(src, target);
        }
    }
}

// Helper functions for peephole pass (extracted from 4a6c implementation)

pub(crate) fn subst_reads(op: &Op, from: u8, to: u8) -> Option<Op> {
    let sub = |r: u8| if r == from { to } else { r };
    let mut probe = Vec::new();
    each_reg_read(op, |r| probe.push(r));
    if !probe.contains(&from) {
        return Some(op.clone());
    }
    Some(match op.clone() {
        Op::SemPollBelow { sem, bound } => Op::SemPollBelow { sem, bound: sub(bound) },
        Op::SemWait { sem, before } => Op::SemWait { sem, before: sub(before) },
        Op::SemWaitNoGet { sem, before } => Op::SemWaitNoGet { sem, before: sub(before) },
        Op::Sw { value, base, at } => Op::Sw { value: sub(value), base: sub(base), at },
        Op::Bne { a, b, imm } => Op::Bne { a: sub(a), b: sub(b), imm },
        Op::Beq { a, b, imm } => Op::Beq { a: sub(a), b: sub(b), imm },
        Op::Bltu { a, b, imm } => Op::Bltu { a: sub(a), b: sub(b), imm },
        Op::Bgeu { a, b, imm } => Op::Bgeu { a: sub(a), b: sub(b), imm },
        Op::VirtBne { a, b, target } => Op::VirtBne { a: sub(a), b: sub(b), target },
        Op::VirtBgeu { a, b, target } => Op::VirtBgeu { a: sub(a), b: sub(b), target },
        Op::NiuReadsFlushed { received, issued } => Op::NiuReadsFlushed { received, issued: sub(issued) },
        Op::NiuWritesFlushed { acked, issued, outstanding } => Op::NiuWritesFlushed { acked, issued: sub(issued), outstanding },
        Op::Addi { d, s, imm } => Op::Addi { d, s: sub(s), imm },
        Op::Slli { d, s, shamt } => Op::Slli { d, s: sub(s), shamt },
        Op::Srli { d, s, shamt } => Op::Srli { d, s: sub(s), shamt },
        Op::Slti { d, s, imm } => Op::Slti { d, s: sub(s), imm },
        Op::Andi { d, s, imm } => Op::Andi { d, s: sub(s), imm },
        Op::CmdbufWrReg { buffer, register, value } => Op::CmdbufWrReg { buffer, register, value: sub(value) },
        Op::L1PollNonZero { base, reg, .. } => Op::L1PollNonZero { base: sub(base), reg },
        Op::L1PollBelow { base, reg, bound, .. } => Op::L1PollBelow { base: sub(base), reg, bound: sub(bound) },
        Op::Lw { reg, base, at } => Op::Lw { reg, base: sub(base), at },
        Op::IArith { op, d, a, b } => Op::IArith { op, d, a: sub(a), b: sub(b) },
        Op::SetDmaReg { value, target, high } => Op::SetDmaReg { value: sub(value), target, high },
        Op::QuasarUnpackBase { cb, unit, offset, extra } => Op::QuasarUnpackBase { cb, unit, offset, extra: extra.map(sub) },
        Op::QuasarPackBase { cb, offset, extra } => Op::QuasarPackBase { cb, offset, extra: extra.map(sub) },
        _ => return None,
    })
}
