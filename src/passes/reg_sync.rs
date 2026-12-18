// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The passes over the machine IR: role synchronization, fusion and
//! verification.
//!
//! Allocation (`DstId` slots, `Src` banks, lane registers) happens in
//! [`crate::alloc`], before lowering, because it is an SSA property. What is
//! left to do after the machine IR exists is the row body: the lowering emits
//! one load/op/store triple per `DstId` row, and fusion collapses a run of them
//! into one body plus a repeat, which is what the hardware's replay expander and
//! row-address modifier execute. The semaphores between the three roles are
//! derived here too ([`reg_sync`]), from the accesses themselves.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::kernel::{Core, DstId, Kernel, Op, OpId};
use crate::status::ttStatus;

/// The three compute cores, as 0/1/2: the movers have no `DstId` accesses.
fn compute_slot(core: Core) -> Option<usize> {
    match core {
        Core::Unpack => Some(0),
        Core::Math => Some(1),
        Core::Pack => Some(2),
        Core::Reader | Core::Writer => None,
    }
}

/// Which sub-unit of the math thread touches `DstId`. The SFPU and the Matrix
/// Unit are independent pipelines: program order does not order an SFPU write
/// ahead of a Matrix read/write of the same rows, so `reg_sync` inserts the
/// explicit `STALLWAIT` the hardware needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MathUnit {
    Sfpu,
    Matrix,
}

/// One `DstId` access, in program order: the position of the op in
/// [`Kernel::ops`], the role that issues it, whether it writes, and for a math
/// access which pipeline issues it.
#[derive(Debug, Clone, Copy)]
struct Access {
    at: usize,
    role: Core,
    write: bool,
    unit: Option<MathUnit>,
}

/// An ordered `(producer, consumer)` role edge: one Sync Unit semaphore carries
/// every semaphore between those two roles of one kind.
///
/// `kind` separates the two kinds of reuse semaphore a role pair can have. A *loop
/// wrap* semaphore's take is the first write of a loop body and its post the last
/// read, so its semaphore starts with one credit per semaphore the bodies
/// perform: the first iteration overwrites nothing. That credit is fungible
/// with any token on the same counter, and a straight-line semaphore's take would
/// spend it: the peeled last block's second subblock then skipped waiting for
/// its own first subblock's pack, and the packer read an accumulator the
/// unpacker had already reseeded. Those credits must therefore never share a
/// counter with a semaphore that has none, so the wrap semaphores of a role pair get
/// their own semaphore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Edge {
    producer: Core,
    consumer: Core,
    kind: EdgeKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum EdgeKind {
    /// A data or straight-line reuse semaphore, which starts at zero.
    Semaphore,
    /// A loop-wrap semaphore, whose semaphore starts with the semaphore credit.
    Wrap,
}

/// One reuse semaphore entry: an ordered [`Edge`], the post position after the
/// slot's last reader, and the take position before the same slot's next
/// writer (both already through `post_at`/`take_at` where that applies).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SemaphoreEntry {
    edge: Edge,
    post: usize,
    take: usize,
}

/// One data semaphore entry: an ordered [`Edge`], its post and take positions,
/// and the write position (`epoch`) whose published data the entry carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DataEntry {
    edge: Edge,
    post: usize,
    take: usize,
    epoch: usize,
}

/// A loop body or scope span: the region the position-based ranking keys on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Window {
    start: usize,
    end: usize,
}

/// One write epoch of one `DstId` section: the writer and the position of its
/// write, and per reader role the first and last read position in the epoch.
#[derive(Debug)]
struct Epoch {
    writer: Core,
    write_at: usize,
    readers: Vec<ReaderEntry>,
}

/// One reader role of an [`Epoch`]: `first` is the position of its first read
/// (the take side of the edge), `last` the position of its last read (the post
/// side, and the reuse edge's post when the next epoch overwrites the slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReaderEntry {
    role: Core,
    first: usize,
    last: usize,
}

/// The result of [`select_l1_semaphore`]: the edges the Sync Unit keeps and
/// the carried entries whose handshakes move to L1 words.
struct L1Selection {
    edges: Vec<Edge>,
    carries: Vec<SemaphoreEntry>,
}

/// The role semaphores over the `DstId` slots.
///
/// The hardware has no `DstId` lock: the Sync Unit holds eight flat 4-bit
/// counters, and the only ordering between the unpacker, the math thread and
/// the packer is one `SEMPOST`/`SEMWAIT` per direction. So the pass derives,
/// per physical slot, who writes it and who reads it, in program order, and
/// emits the semaphores that are actually needed:
///
/// - a **data** semaphore when a reader in another role follows a writer: the writer
///   posts after its last write, the reader takes before its first read;
/// - a **reuse** semaphore when a later epoch overwrites a slot some other role read:
///   the reader posts after its last read, the next writer takes before its
///   first write;
/// - a **loop** semaphore when both ends are in the same loop body: the body runs
///   `count` times, so the writer may not overwrite the slot until the reader
///   has taken the previous iteration's. Such an edge starts with one token per
///   semaphore the body performs, so the first iteration's writes have nothing to
///   wait for.
///
/// All three are counting semaphores, so one semaphore serves one ordered edge —
/// every slot and epoch on that edge shares it. A counting semaphore's tokens
/// carry no identity, so the k-th take consumes the k-th post and a take that
/// arrives before its own post would spend somebody else's token. Both take
/// kinds therefore wait for the post of the slot they need: a reading consumer
/// takes as many tokens as there are posts up to the slot it reads, and a
/// writing consumer (a loop or reuse semaphore) takes as many as the rank of its own
/// slot's post. Reads by the role that wrote the slot need no semaphore: they are
/// the same stream. Initial values are zero unless the edge paces a loop; a
/// producer always posts before any take of its edge.
///
/// This must run before [`fuse`]: it reads the cross-role program order, which
/// fusion replaces with the three per-role streams.
/// The execution count of every position, per role, in one pass.
///
/// A position's count is the product of the trip counts of the loops `role` has
/// opened before it. Asking for many positions by walking to each would be
/// quadratic on a large body; this records every position's product in one walk
/// per role, so each lookup is an index. A runtime bound counts as one trip
/// because the register's value is not known here; a runtime loop's *nesting*
/// is tracked separately (`runtime_depth` in [`reg_sync`]), so two positions are
/// only compared when they sit inside the same runtime-bound loops.
fn exec_profile(ops: &[(Core, &Op)], ids: &[OpId]) -> Result<BTreeMap<Core, Vec<u128>>, ttStatus> {
    let mut profile: BTreeMap<Core, Vec<u128>> = BTreeMap::new();
    for role in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
        let stream: Vec<(usize, OpId, &Op)> =
            ops.iter().zip(ids.iter()).enumerate().filter(|(_, ((r, _), _))| *r == role).map(|(at, ((_, op), id))| (at, *id, *op)).collect();
        let mut index_of: HashMap<OpId, usize> = HashMap::new();
        for (i, (_, id, _)) in stream.iter().enumerate() {
            index_of.insert(*id, i);
        }
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (i, (_, _, op)) in stream.iter().enumerate() {
            if let Op::VirtJal { target, .. } = **op {
                if let Some(&top) = index_of.get(&target) {
                    if top < i {
                        let synthetic = i >= 3 && matches!(stream[i - 3].2, Op::Incrwc { src_a: 0, src_b: 0, dst: 2 });
                        if !synthetic {
                            pairs.push((top, i));
                        }
                    }
                }
            }
        }
        pairs.sort_unstable_by_key(|(top, _)| *top);
        let mut spans: Vec<(usize, usize, u128)> = Vec::new();
        for &(top, back) in pairs.iter() {
            let Some(&(_, _, close)) = stream.get(back.wrapping_sub(1)) else {
                continue;
            };
            let Op::VirtBgeu { a: index, b: limit, .. } = *close else {
                continue;
            };
            let v = top.saturating_sub(2);
            let is_const = v >= 2
                && matches!(stream[v - 2].2, Op::Li { reg, value: 0 } if *reg == index)
                && matches!(stream[v - 1].2, Op::Li { reg, .. } if *reg == limit);
            let (start_local, count) = if is_const {
                let value = match *stream[v - 1].2 {
                    Op::Li { value, .. } => value,
                    _ => 0,
                };
                (v - 2, u128::from(value).max(1))
            } else if v >= 1 && matches!(stream[v - 1].2, Op::Li { reg, .. } if *reg == index) {
                (v - 1, 1)
            } else {
                (v, 1)
            };
            let end_local = if back + 1 < stream.len() && matches!(stream[back + 1].2, Op::Addi { d: 0, s: 0, imm: 0 }) {
                back + 1
            } else {
                back
            };
            spans.push((stream[start_local].0, stream[end_local].0, count));
        }
        // Each span is active for `start < p <= end`, i.e. the half-open
        // position range `start+1 ..= end`. Sweep the sorted boundaries once:
        // the product is constant between events, and recomputing it only on
        // an event keeps the walk linear in the role stream plus the loop
        // count instead of stream length times loop count.
        let mut events: Vec<(usize, bool, u128)> = Vec::new();
        for &(start, end, count) in &spans {
            if start < end {
                events.push((start + 1, true, count));
                events.push((end + 1, false, count));
            }
        }
        events.sort_unstable_by_key(|(pos, add, _)| (*pos, !*add));
        let mut active: Vec<u128> = Vec::new();
        let mut at = Vec::with_capacity(ops.len() + 1);
        let mut next_event = 0usize;
        let mut product = 1u128;
        for p in 0..=ops.len() {
            let mut changed = false;
            while next_event < events.len() && events[next_event].0 == p {
                let (_, add, count) = events[next_event];
                if add {
                    active.push(count);
                } else {
                    let slot = active.iter().position(|&n| n == count).expect("reg_sync: span removal without active span");
                    active.swap_remove(slot);
                }
                next_event += 1;
                changed = true;
            }
            if changed {
                product = active.iter().fold(1u128, |n, &count| n.saturating_mul(count));
            }
            at.push(product);
        }
        profile.insert(role, at);
    }
    Ok(profile)
}

/// Which over-capacity edges the L1-word l1_semaphore holds, and the word each of
/// their semaphores owns: one [`SemaphoreEntry`] per carried edge entry (the
/// post/take sites being the `post_at`/`take_at` insert positions).
///
/// The old rule runs first, in the old order: a body the one-word l1_semaphore
/// moved keeps its edge (and its single word) bit for bit. Past that, any
/// edge may be carried, cheapest first: one word per semaphore entry and one per
/// data entry it performs. A refusal names the true counts: the edges over
/// the Sync Unit, the words they need, and the l1_semaphore's capacity.
fn select_l1_semaphore(
    edges: &[Edge],
    semaphores: &[SemaphoreEntry],
    data: &[DataEntry],
    free_len: usize,
    post_at: &dyn Fn(usize) -> usize,
    take_at: &dyn Fn(usize) -> usize,
) -> Result<L1Selection, ttStatus> {
    let excess = edges.len().saturating_sub(free_len);
    let mut l1_semaphore_edges: Vec<Edge> = Vec::new();
    let mut selected: BTreeSet<Edge> = BTreeSet::new();
    let mut carries: Vec<SemaphoreEntry> = Vec::new();
    if excess == 0 {
        return Ok(L1Selection { edges: l1_semaphore_edges, carries });
    }
    let mut sem_counts: BTreeMap<Edge, usize> = BTreeMap::new();
    for entry in semaphores {
        *sem_counts.entry(entry.edge).or_insert(0) += 1;
    }
    let mut data_counts: BTreeMap<Edge, usize> = BTreeMap::new();
    for entry in data {
        *data_counts.entry(entry.edge).or_insert(0) += 1;
    }
    for edge in edges {
        if l1_semaphore_edges.len() >= excess {
            break;
        }
        if edge.kind == EdgeKind::Semaphore && sem_counts.get(edge).copied().unwrap_or(0) == 1 && data_counts.get(edge).copied().unwrap_or(0) == 0 {
            l1_semaphore_edges.push(*edge);
            selected.insert(*edge);
        }
    }
    if l1_semaphore_edges.len() < excess {
        let words_on = |edge: &Edge| -> usize { sem_counts.get(edge).copied().unwrap_or(0) + data_counts.get(edge).copied().unwrap_or(0) };
        let mut rest: Vec<(usize, Edge)> = edges.iter().copied().filter(|edge| !selected.contains(edge)).map(|edge| (words_on(&edge), edge)).collect();
        rest.sort_unstable();
        for (_, edge) in rest.into_iter().take(excess - l1_semaphore_edges.len()) {
            l1_semaphore_edges.push(edge);
            selected.insert(edge);
        }
    }
    for entry in semaphores {
        if selected.contains(&entry.edge) {
            carries.push(SemaphoreEntry { edge: entry.edge, post: post_at(entry.post), take: take_at(entry.take) });
        }
    }
    for entry in data {
        if selected.contains(&entry.edge) {
            carries.push(SemaphoreEntry { edge: entry.edge, post: post_at(entry.post), take: take_at(entry.take) });
        }
    }
    let cap = crate::lower::L1_SEMS.saturating_sub(crate::lower::L1_SEMS_RESERVED);
    if carries.len() > usize::from(cap) {
        for (i, e) in edges.iter().enumerate() {
            eprintln!("reg_sync overflow sem{i} = {e:?}");
        }
        for entry in semaphores {
            eprintln!("reg_sync overflow semaphore {:?} post@{} take@{}", entry.edge, entry.post, entry.take);
        }
        for entry in data {
            eprintln!("reg_sync overflow data {:?} post@{} take@{} epoch@{}", entry.edge, entry.post, entry.take, entry.epoch);
        }
        return Err(crate::status::internal_bug(format_args!(
            "reg_sync: {excess} edge(s) over the Sync Unit's {free_len} need {} L1 words, more than the {cap} L1 semaphores after the reserve",
            carries.len()
        )));
    }
    Ok(L1Selection { edges: l1_semaphore_edges, carries })
}

/// The initial credit a loop-wrap semaphore needs: the largest number of takes
/// on its edge inside any one loop body (plus the takes outside every loop).
///
/// One counting semaphore carries every body of a role pair, so seeding it with
/// the whole program's take count gives each later body the earlier bodies'
/// untouched credits; its reuse takes then stop waiting for its own producer and
/// a looped body reads a `DstId` before the packer has drained it (the h16 `%c4`
/// stage-4 scale race, NOTES 29o-48/49). Each body's first iteration takes only
/// its own takes before its first post, so the largest such count is what the
/// semaphore must start with. A nested body's inner takes are inside the outer
/// body's span, so the max still covers its first iteration.
fn wrap_preseed(takes: &[usize], levels: &[(usize, usize)]) -> u32 {
    let mut best = takes.iter().filter(|&&t| !levels.iter().any(|&(start, end)| start < t && t < end)).count();
    for &(start, end) in levels {
        let in_body = takes.iter().filter(|&&t| start < t && t < end).count();
        best = best.max(in_body);
    }
    best as u32
}

/// The `DstId` accesses of one program, grouped by allocated section, plus
/// the same-thread stalls between the independent SFPU and Matrix pipelines.
struct DstModel {
    touches: Vec<Vec<Access>>,
    stalls: Vec<(usize, Op)>,
}

fn collect_dsts(kernel: &Kernel, ops: &[(Core, &Op)], recorded: &[bool]) -> Result<DstModel, ttStatus> {
    // The unpacker's `DstId` target, the packer's, and per unit whether the
    // unpacker is configured for `Src`: an `UNPACR` writes `DstId` only when its
    // unit is on the `DstId` path. The two targets are separate state: an unpack
    // and a pack of one program name different registers, and `licm` hoists the
    // pack's `SetPackOffset` ahead of the unpack's `UNPACR`, so one shared
    // variable made the unpack's write look like a write of the pack's register
    // and no unpack->math semaphore was derived (the math then read a `DstId`
    // the unpacker had not written).
    let mut unpack_target: Option<DstId> = None;
    let mut pack_target: Option<DstId> = None;
    let mut math_target: Option<DstId> = None;
    let mut to_src = [false; 2];
    // The semaphore is per `DstId` section, not per register: a block value's
    // tiles are one unit, so math and pack hand the whole section over with one
    // pair of semaphores, exactly tt-metal's `tile_regs_commit` and
    // `tile_regs_wait` around a whole `out_subblock_num_tiles`
    // (`bmm_large_block_zm.cpp:55-110`). A register that is not part of a block
    // is a section of its own.
    let mut section_of: BTreeMap<DstId, usize> = BTreeMap::new();
    let mut sections: Vec<Vec<DstId>> = Vec::with_capacity(usize::from(kernel.dsts.len()));
    let mut grouped: BTreeMap<u32, Vec<DstId>> = BTreeMap::new();
    for (reg, info) in kernel.dsts.iter() {
        if info.section != 0 {
            grouped.entry(info.section).or_default().push(reg);
        }
    }
    for (_, group) in grouped {
        let index = sections.len();
        for reg in &group {
            section_of.insert(*reg, index);
        }
        sections.push(group);
    }
    for (reg, info) in kernel.dsts.iter() {
        if info.section == 0 && !section_of.contains_key(&reg) {
            section_of.insert(reg, sections.len());
            sections.push(vec![reg]);
        }
    }
    // One bucket per section, filled in program order.
    let mut touches: Vec<Vec<Access>> = vec![Vec::new(); sections.len()];
    let mut stalls: Vec<(usize, Op)> = Vec::new();
    let mut last_math_unit: Vec<Option<(usize, MathUnit)>> = vec![None; sections.len()];
    let mut next_math_wait_matrix: Vec<Option<usize>> = vec![None; ops.len() + 1];
    let mut next_wait = None;
    for at in (0..ops.len()).rev() {
        if ops[at].0 == Core::Math && matches!(&ops[at].1, Op::WaitMatrix) {
            next_wait = Some(at);
        }
        next_math_wait_matrix[at] = next_wait;
    }
    for (at, (role, op)) in ops.iter().enumerate() {
        if recorded[at] {
            // The physical stream position of a recorded instruction is not
            // a live access: a `REPLAY` load captures it into the buffer and
            // it executes only when a `MOP` expands that buffer.
            continue;
        }
        // Each entry is `(reg, write, completion position, math unit)`. The
        // position is where the access completes for the other thread: a
        // Matrix Unit write is not in flight at its own `MOP` but until the
        // next `WAIT_MATRIX` that drains the unit, so a consumer released at
        // the op can read a `DstId` the unit is still writing (the pack of a
        // `sum`/matmul that follows a loop read the loop's last tile;
        // o-9..16).
        let mut touched: Vec<(DstId, bool, usize, Option<MathUnit>)> = Vec::new();
        match **op {
            Op::Setdst { reg } => unpack_target = Some(reg),
            Op::UnpackConfig { unit, to_src: src, .. } => to_src[unit as usize] = src,
            Op::Unpacr { unit, .. } | Op::UnpacrWord { unit, .. } | Op::UnpacrFace { unit, .. } => {
                if !to_src[unit as usize] {
                    let Some(reg) = unpack_target else {
                        return Err(crate::status::internal_bug("reg_sync: an unpack has no destination register"));
                    };
                    touched.push((reg, true, at, None));
                }
            }
            Op::Sfpstore { reg, .. } => touched.push((reg, true, at, Some(MathUnit::Sfpu))),
            Op::Sfpload { reg, .. } => touched.push((reg, false, at, Some(MathUnit::Sfpu))),
            Op::SetDstTarget { reg } if *role == Core::Math => math_target = Some(reg),
            Op::Mop { .. } if *role == Core::Math => {
                let Some(reg) = math_target else {
                    return Err(crate::status::internal_bug("reg_sync: a math MOP has no SetDstTarget register"));
                };
                touched.push((reg, false, at, Some(MathUnit::Matrix)));
                let drain = next_math_wait_matrix[at].unwrap_or(at);
                touched.push((reg, true, drain, Some(MathUnit::Matrix)));
            }
            // The Matrix Unit's accumulator: `MVMUL` carries the register it
            // accumulates into. It reads the rows it writes -- that is what
            // `accumulate` means, and it is how a page the unpacker seeded into
            // `DstId` (tt-metal's `copy_tile` reload of the partial sum,
            // `bmm_large_block_zm.cpp:56-68`) reaches the unit: the read comes
            // before the write, so the semaphore is the seed's write edge, not
            // the unit's own.
            Op::Mvmul { reg, .. } => {
                touched.push((reg, false, at, Some(MathUnit::Matrix)));
                let drain = next_math_wait_matrix[at].unwrap_or(at);
                touched.push((reg, true, drain, Some(MathUnit::Matrix)));
            }
            Op::Elw { reg, .. } | Op::Gapool { reg, .. } | Op::Gmpool { reg, .. } | Op::Mova2d { reg, .. } | Op::Movb2d { reg, .. } => {
                touched.push((reg, true, at, Some(MathUnit::Matrix)))
            }
            // `MOVD2B` reads `DstId` into `SrcB`.
            Op::Movd2b { reg, .. } => touched.push((reg, false, at, Some(MathUnit::Matrix))),
            // A section clear is one write of the whole region it names: every
            // slot of the bank (`CLR_ALL`) or of the active half
            // (`CLR_HALF`), not just the first slot the op carries. The
            // sections' producers and consumers are derived from these
            // accesses, so a clear that named one slot would leave the rest of
            // its section without a writer.
            Op::ZeroaccAll { reg } => {
                let section = kernel.dsts.get(reg).map(|info| info.section).unwrap_or(0);
                for (other, info) in kernel.dsts.iter() {
                    if section == 0 || info.section == section {
                        touched.push((other, true, at, Some(MathUnit::Matrix)));
                    }
                }
            }
            Op::ZeroaccSpecific { reg, .. } => {
                touched.push((reg, true, at, Some(MathUnit::Matrix)));
            }
            Op::ZeroaccHalf { reg } => {
                let half = u32::from(reg) / (u32::from(kernel.dst_slots()) / 2);
                for (other, _) in kernel.dsts.iter() {
                    if u32::from(other) / (u32::from(kernel.dst_slots()) / 2) == half {
                        touched.push((other, true, at, Some(MathUnit::Matrix)));
                    }
                }
            }
            // `SetPackOffset` only names the register; the transfer that reads
            // it is the `PACR`s of `PackRows`, and that is where the read
            // completes (so the release semaphore goes after them, not after the
            // setting).
            Op::SetPackOffset { reg, .. } => pack_target = Some(reg),
            Op::PackRows { .. } => {
                let Some(reg) = pack_target else {
                    return Err(crate::status::internal_bug("reg_sync: a pack has no source register"));
                };
                touched.push((reg, false, at, None));
            }
            _ => {}
        }
        for (reg, write, at, unit) in touched {
            let section = *section_of.get(&reg).ok_or_else(|| crate::status::internal_bug(format_args!("reg_sync: `DstId` {reg:?} is in no section")))?;
            touches[section].push(Access { at, role: *role, write, unit });
            if let Some(unit) = unit
                && *role == Core::Math
                && let Some((prev_at, prev_unit)) = last_math_unit[section]
            {
                if prev_unit != unit {
                    let _ = prev_at;
                    // The drain between the two math units, emitted natively
                    // for the target: Blackhole's `(block, condition)` pair,
                    // Quasar's `(block, resources)` — the same stall tt-metal
                    // spells on each chip (`llk_math_common.h`'s
                    // `_llk_math_sfpu_start_` is `STALLWAIT(STALL_SFPU, MATH)`
                    // on Quasar), never one form translated into the other.
                    let stall = match kernel.target {
                        crate::kernel::Target::Quasar => {
                            use tt_isa::arch::quasar::backend::{block, res};
                            match (prev_unit, unit) {
                                (MathUnit::Sfpu, MathUnit::Matrix) => Op::quasar_stallwait(block::MATH, [res::SFPU, 0, 0]),
                                (MathUnit::Matrix, MathUnit::Sfpu) => Op::quasar_stallwait(block::SFPU, [res::MATH, 0, 0]),
                                _ => unreachable!(),
                            }
                        }
                        crate::kernel::Target::Blackhole => {
                            use tt_isa::arch::blackhole::backend::{block, cond};
                            let (stall_block, stall_cond) = match (prev_unit, unit) {
                                (MathUnit::Sfpu, MathUnit::Matrix) => (block::MATRIX, cond::SFPU_BUSY),
                                (MathUnit::Matrix, MathUnit::Sfpu) => (block::SFPU, cond::MATRIX_BUSY),
                                _ => unreachable!(),
                            };
                            Op::stallwait(stall_block, stall_cond)
                        }
                    };
                    stalls.push((at, stall));
                }
                last_math_unit[section] = Some((at, unit));
            } else if let Some(unit) = unit
                && *role == Core::Math
            {
                last_math_unit[section] = Some((at, unit));
            }
        }
    }
    for accesses in &mut touches {
        accesses.sort_by_key(|a| a.at);
    }
    if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_SYNC) {
        // One line per `DstId` section: a semaphore and a physical slot are per
        // section, so a section with a read and no write, or one whose
        // producer is a different role than its consumer, is the seam. This is
        // the check that names a hoisted `SetPackOffset` sharing the unpacker's
        // target: section N read by math, written by nobody.
        for (section, accesses) in touches.iter().enumerate() {
            if accesses.is_empty() {
                continue;
            }
            eprint!("reg_sync section {section} {:?}:", sections[section]);
            for a in accesses {
                let unit = match a.unit {
                    Some(MathUnit::Sfpu) => "sfpu",
                    Some(MathUnit::Matrix) => "matrix",
                    None => "",
                };
                eprint!(" {:?}[{}]{}{}", a.role, a.at, if a.write { "w" } else { "r" }, if unit.is_empty() { String::new() } else { format!("/{unit}") });
            }
            eprintln!();
        }
        eprintln!("reg_sync targets: unpack {unpack_target:?}, pack {pack_target:?}, math {math_target:?}");
    }
    Ok(DstModel { touches, stalls })
}

/// The loop bodies, their per-role markers and the runtime-bound flags, plus
/// the conditional spans a post has to be hoisted out of.
struct LoopNest {
    levels: Vec<(usize, usize)>,
    markers: Vec<[Option<usize>; 3]>,
    runtime_level: Vec<bool>,
    exec: BTreeMap<Core, Vec<u128>>,
    conditional_ends: Vec<(usize, usize, Core)>,
}

impl LoopNest {
    fn new(ops: &[(Core, &Op)], ids: &[OpId]) -> Result<Self, ttStatus> {
        let mut conditional_ends: Vec<(usize, usize, Core)> = Vec::new();
        let mut levels: Vec<(usize, usize)> = Vec::new();
        // Every compute role's own loop-head anchor per loop ordinal: the
        // inward Wrap repair re-emits a take just inside the consumer's body,
        // so it needs the consumer's position, not the level's minimum over
        // roles.
        let mut markers: Vec<[Option<usize>; 3]> = Vec::new();
        let mut runtime_level: Vec<bool> = Vec::new();
        for role in [Core::Reader, Core::Unpack, Core::Math, Core::Pack, Core::Writer] {
            let stream: Vec<(usize, OpId, &Op)> =
                ops.iter().zip(ids.iter()).enumerate().filter(|(_, ((r, _), _))| *r == role).map(|(at, ((_, op), id))| (at, *id, *op)).collect();
            let mut index_of: HashMap<OpId, usize> = HashMap::new();
            for (i, (_, id, _)) in stream.iter().enumerate() {
                index_of.insert(*id, i);
            }
            let mut backedges: Vec<(usize, usize)> = Vec::new();
            for (i, (_, _, op)) in stream.iter().enumerate() {
                if let Op::VirtJal { target, .. } = **op {
                    if let Some(&top) = index_of.get(&target) {
                        if top < i {
                            backedges.push((top, i));
                        }
                    }
                }
            }
            let back_tops: BTreeSet<usize> = backedges.iter().map(|(top, _)| *top).collect();
            for (i, (at, _, op)) in stream.iter().enumerate() {
                let Op::VirtBne { target, .. } = **op else {
                    continue;
                };
                let Some(&top) = index_of.get(&target) else {
                    continue;
                };
                if back_tops.contains(&top) {
                    continue;
                }
                let Some((_, _, next)) = stream.get(i + 1) else {
                    continue;
                };
                let Op::VirtJal { target: end_target, .. } = **next else {
                    continue;
                };
                let Some(&end_idx) = index_of.get(&end_target) else {
                    continue;
                };
                if end_idx > i {
                    conditional_ends.push((*at, stream[end_idx].0, role));
                }
            }
            let Some(r) = compute_slot(role) else {
                continue;
            };
            let mut real_loops: Vec<(usize, usize)> =
                backedges.into_iter().filter(|(_, back)| !(*back >= 3 && matches!(stream[*back - 3].2, Op::Incrwc { src_a: 0, src_b: 0, dst: 2 }))).collect();
            real_loops.sort_unstable_by_key(|(top, _)| *top);
            for (ordinal, (top, back)) in real_loops.into_iter().enumerate() {
                let Some(&(_, _, close)) = stream.get(back.wrapping_sub(1)) else {
                    continue;
                };
                let Op::VirtBgeu { a: index, b: limit, .. } = *close else {
                    continue;
                };
                let v = top.saturating_sub(2);
                let is_const = v >= 2
                    && matches!(stream[v - 2].2, Op::Li { reg, value: 0 } if *reg == index)
                    && matches!(stream[v - 1].2, Op::Li { reg, .. } if *reg == limit);
                let runtime = !is_const;
                let start_local = if is_const {
                    v - 2
                } else if v >= 1 && matches!(stream[v - 1].2, Op::Li { reg, .. } if *reg == index) {
                    v - 1
                } else {
                    v
                };
                let end_local = if back + 1 < stream.len() && matches!(stream[back + 1].2, Op::Addi { d: 0, s: 0, imm: 0 }) {
                    back + 1
                } else {
                    back
                };
                let start_at = stream[start_local].0;
                let end_at = stream[end_local].0;
                let top_at = stream[top].0;
                if ordinal == levels.len() {
                    levels.push((start_at, end_at));
                    markers.push([None; 3]);
                    runtime_level.push(runtime);
                } else {
                    levels[ordinal].0 = levels[ordinal].0.min(start_at);
                    levels[ordinal].1 = levels[ordinal].1.max(end_at);
                    runtime_level[ordinal] |= runtime;
                }
                markers[ordinal][r] = Some(top_at);
            }
        }
        let exec = exec_profile(ops, ids)?;
        Ok(Self { levels, markers, runtime_level, exec, conditional_ends })
    }

    fn hoist_end(&self, writer: usize, reader: usize) -> usize {
        let mut bodies: Vec<(usize, usize)> = self.levels.iter().filter(|(start, end)| *start < writer && writer < *end).copied().collect();
        bodies.sort_by_key(|b| std::cmp::Reverse(b.0));
        match bodies.into_iter().find(|(start, end)| !(*start < reader && reader < *end)) {
            Some((_, end)) => end + 1,
            None => writer + 1,
        }
    }

    fn hoist_begin(&self, writer: usize, reader: usize) -> usize {
        let mut bodies: Vec<(usize, usize)> = self.levels.iter().filter(|(start, end)| *start < reader && reader < *end).copied().collect();
        bodies.sort_by_key(|a| a.0);
        match bodies.into_iter().find(|(start, end)| !(*start < writer && writer < *end)) {
            Some((start, _)) => start,
            None => reader,
        }
    }

    fn runtime_depth(&self, at: usize) -> usize {
        self.levels.iter().enumerate().filter(|(ordinal, (start, end))| self.runtime_level[*ordinal] && *start < at && at <= *end).count()
    }

    fn place_post(&self, writer: usize, reader: usize, take: usize, producer: Core, consumer: Core) -> Option<usize> {
        let innermost = self.hoist_end(writer, reader);
        if self.runtime_depth(innermost) == self.runtime_depth(take) && self.exec[&producer][innermost] == self.exec[&consumer][take] {
            return Some(innermost);
        }
        let want_depth = self.runtime_depth(take);
        let want_count = self.exec[&consumer][take];
        let mut bodies: Vec<(usize, usize)> = self.levels.iter().filter(|(start, end)| *start < writer && writer < *end).copied().collect();
        bodies.sort_by_key(|b| std::cmp::Reverse(b.0));
        bodies
            .into_iter()
            .map(|(_, end)| end + 1)
            .chain(std::iter::once(writer + 1))
            .find(|at| self.runtime_depth(*at) == want_depth && self.exec[&producer][*at] == want_count)
    }

    fn scope(&self, at: usize) -> Option<Window> {
        self.levels
            .iter()
            .filter(|(start, end)| *start < at && at < *end)
            .max_by_key(|(start, _)| *start)
            .map(|(start, end)| Window { start: *start, end: *end })
    }
}

fn derive_handshakes(
    touches: &[Vec<Access>],
    nest: &LoopNest,
    take_at: &dyn Fn(usize) -> usize,
    post_at: &dyn Fn(usize) -> usize,
) -> Result<(Vec<DataEntry>, Vec<SemaphoreEntry>), ttStatus> {
    let scope = |at: usize| nest.scope(at);
    let hoist_begin = |writer: usize, reader: usize| nest.hoist_begin(writer, reader);
    let place_post = |writer: usize, reader: usize, take: usize, producer: Core, consumer: Core| nest.place_post(writer, reader, take, producer, consumer);
    let levels = &nest.levels;
    let markers = &nest.markers;
    let exec = &nest.exec;
    // A wait placed inside a conditional guard would run only on the trips
    // that guard is taken, leaving the matching post undecremented on the
    // other trips until the semaphore saturates. Move it ahead of every guard
    // on its role: the guard itself still runs every trip, so the wait runs
    // once per trip on every path, which is what the post (also hoisted out of
    // the producer's guards) executes.
    let hoist_conds = |role: Core, mut at: usize| -> usize {
        while let Some((start, _, _)) =
            nest.conditional_ends.iter().filter(|(start, end, r)| *r == role && *start < at && at <= *end).max_by_key(|(start, _, _)| *start)
        {
            at = *start;
        }
        at
    };
    let mut data: Vec<DataEntry> = Vec::new();
    // A [`SemaphoreEntry`]: a post after the slot's last reader and the take
    // before the same slot's next writer.
    let mut semaphores: Vec<SemaphoreEntry> = Vec::new();
    for events in touches {
        // One epoch per write: the data an epoch publishes is what the reads
        // that follow it (before the next write) consume. Every reader is
        // recorded, including one on the writer's own thread: the reuse semaphore
        // below must see a math read of a slot the math thread itself last
        // wrote (the in-place `transpose` writes its `DstId` back on the math
        // thread), or the next unpacker write overwrites the slot while that
        // read is still in flight. Only the data semaphore needs the reader on a
        // different thread.
        let mut epochs: Vec<Epoch> = Vec::new();
        for &Access { at, role, write, .. } in events {
            if write {
                epochs.push(Epoch { writer: role, write_at: at, readers: Vec::new() });
            } else if let Some(epoch) = epochs.last_mut() {
                match epoch.readers.iter_mut().find(|r| r.role == role) {
                    Some(r) => r.last = at,
                    None => epoch.readers.push(ReaderEntry { role, first: at, last: at }),
                }
            }
        }
        for (n, epoch) in epochs.iter().enumerate() {
            let Epoch { writer, write_at, readers } = epoch;
            for &ReaderEntry { role: reader, first, .. } in readers {
                if reader == *writer {
                    // A read on the writer's own thread is ordered by that
                    // stream and needs no semaphore.
                    continue;
                }
                let take = hoist_conds(reader, hoist_begin(*write_at, first));
                if let Some(post) = place_post(*write_at, first, take, *writer, reader) {
                    data.push(DataEntry { edge: Edge { producer: *writer, consumer: reader, kind: EdgeKind::Semaphore }, post, take, epoch: *write_at });
                }
            }
            // The reuse edge: a slot written again in the next epoch must not be
            // overwritten while this epoch's readers still need it. A next write
            // in the *same* body is a straight-line reuse. A next write in
            // another body would be the loop wrap, which the deadlock semaphore
            // below covers once per iteration -- but a next write *after* the
            // body (the body's enclosing loop has exited, and an epilogue
            // reuses the slot) is not covered by the wrap at all: the wrap's
            // take is the body's first write, and there is no first write after
            // the loop to take it. That epoch needs its own edge, whose post
            // runs once after the loop exits (not once per trip) so the single
            // epilogue take cannot spend one trip's token and overwrite the slot
            // while the loop still needs its last trip's value. tt-metal's
            // `tile_regs_release` before the next `tile_regs_acquire`
            // (`tt_metal/hw/inc/api/compute/reg_api.h`): the release is posted
            // once the section is drained, and the next writer waits for it.
            // Datum: `a_pack_written_rmw_ring_returns_each_page` -- page 0 (the
            // epilogue's `dst0`) came back as page 2's value because the
            // epilogue's unpack wrote `dst0` while the loop's last trip still
            // owed its `dst0` to the packer.
            if let Some(Epoch { writer: next_writer, write_at: next_write, .. }) = epochs.get(n + 1) {
                for &ReaderEntry { role: reader, last, .. } in readers {
                    if reader == *next_writer {
                        continue;
                    }
                    let edge = Edge { producer: reader, consumer: *next_writer, kind: EdgeKind::Semaphore };
                    if scope(last) == scope(*next_write) {
                        semaphores.push(SemaphoreEntry { edge, post: last + 1, take: *next_write });
                    } else {
                        // A cross-body epoch: the reader is inside a loop
                        // and the next writer follows it. Emit the edge only
                        // when the post and the take run the same number of
                        // times; an unequal pair leaves a counting semaphore
                        // unbalanced, and one take can spend another trip's
                        // token. The ring's epilogue writer is at the top
                        // level, so both run once.
                        let take = hoist_begin(last, *next_write);
                        if let Some(post) = place_post(last, *next_write, take, reader, *next_writer) {
                            semaphores.push(SemaphoreEntry { edge, post, take });
                        }
                    }
                }
            }
        }
        // A body runs its accesses `count` times, so the previous iteration's
        // content is still being read when the first write of the next one
        // starts. The reader that releases the slot is the body's last reader,
        // and the write that overwrites it is the body's first write.
        for (start, end) in levels {
            let in_body = |a: &Access| *start < a.at && a.at < *end;
            let last_read = events.iter().rev().find(|a| in_body(a) && !a.write);
            let Some(r) = last_read else {
                continue;
            };
            // Every role that writes the section in the body needs its own
            // wrap wait: a write in one role's conditional branch must still
            // wait for the previous trip's reader on that path, and the same
            // section can be written by different roles on different trips
            // (Math's zero fill on early k blocks and Unpack's reload on the
            // last one). One semaphore per writer role pairs one post from the
            // body's last reader with one take on that role per trip.
            let mut writer_roles: Vec<Core> = Vec::new();
            for w in events.iter().filter(|a| in_body(a) && a.write) {
                if w.role != r.role && !writer_roles.contains(&w.role) {
                    writer_roles.push(w.role);
                }
            }
            for role in writer_roles {
                let w = events.iter().find(|a| in_body(a) && a.write && a.role == role).expect("writer role has a write");
                let edge = Edge { producer: r.role, consumer: role, kind: EdgeKind::Wrap };
                // Count, do not infer. A take and its post must run the same
                // number of times, and nesting depth is not that number: the
                // attention band's take sits at depth 1 and its post at depth 2,
                // and the emitted program balances because the inner loop runs
                // once per take (card-green, bit-exact at 24 heads). So the check
                // is the execution count -- the product of the trip counts of the
                // loops each op sits in, the accounting `sync_cbs`'s balance uses,
                // with a runtime bound one trip as the deadlock model runs it --
                // and it is the count, not the shape, that decides.
                //
                // The repair is justified by the same count. A take that runs more
                // often than its post is hoisted out of the innermost body that
                // holds the take but not the post: the epilogue's extra operand
                // page kept its take once per K trip against one post per token,
                // and moving it to the phase boundary made the counts 1 and 1.
                // Hoisting can only move a take out of a body, never into one, so
                // a take that still runs fewer times than its post has no outward
                // repair. It has an inward one: the deepest body holding the post
                // but not the take is the post's own loop, and the consumer's own
                // top anchor for that body plus one is the first position in
                // the consumer's stream that runs once per trip. Re-emitting the
                // take there pairs the counts trip by trip: with the one semaphore
                // credit the edge starts with, the k-th take consumes the (k-1)-th
                // post, so each trip's first write waits for the previous trip's
                // last drain -- the packed-section semaphore, one trip at a time.
                // The take sits before the trip's first write, never after it: a
                // take is a wait before the consumer's next access, and at the
                // tail it would trail the writes it paces. A take with no such
                // body, or with no marker of its own (no `DstId` access lands
                // there), keeps the refusal below, with both counts and nests.
                let post = post_at(r.at + 1);
                let mut take = take_at(w.at);
                // The take must pair with the post *trip by trip*, so it belongs in
                // the same loop nest. Keying this on the execution counts alone is
                // wrong for a body that runs once: a take left in an outer body and
                // a post inside a one-trip inner body count the same, yet the
                // outer take pairs with a different iteration than the post does
                // (measured: the 64-token chunk's sub-chunk loop, one trip, was
                // refused as a Math<->Pack cycle over `sem2`/`sem6`; two trips
                // happened to be repaired by the count comparison and compiled).
                // So key on the nest, not the counts: hoist the take out of every
                // body the post is not in, then move it into the innermost body
                // that holds the post.
                while let Some((start, _)) = levels
                    .iter()
                    .filter(|(start, end)| *start < take && take <= *end)
                    .filter(|(start, end)| !(*start < post && post <= *end))
                    .max_by_key(|(start, _)| *start)
                {
                    take = *start;
                }
                let target = levels
                    .iter()
                    .enumerate()
                    .filter(|(_, (start, end))| *start < post && post <= *end)
                    .filter(|(_, (start, end))| !(*start < take && take <= *end))
                    .max_by_key(|(_, (start, _))| *start);
                if let Some((o, _)) = target {
                    if let Some(marker) = compute_slot(w.role).and_then(|s| markers[o][s]) {
                        take = take_at(marker + 1);
                    }
                }
                // A write inside a conditional guard runs only on the trips
                // its branch is taken. The wrap wait must still run on every
                // trip of the loop, or the undecremented posts from skipped
                // trips saturate the semaphore and stall the producer; hoist
                // the take ahead of the outermost guard on its role.
                take = hoist_conds(role, take);
                let take_count = exec[&w.role][take];
                let post_count = exec[&r.role][post];

                if take_count != post_count {
                    let nests = |at: usize| -> Vec<(usize, usize)> { levels.iter().filter(|(start, end)| *start < at && at <= *end).copied().collect() };
                    return Err(crate::status::internal_bug(format_args!(
                        "reg_sync: a Wrap take runs {take_count} time(s) at {take} and its post runs {post_count} time(s) at {post}, so their counts differ and the semaphore cannot balance; the take's loops are {:?} and the post's are {:?} ({edge:?}, read at {}, write at {})",
                        nests(take),
                        nests(post),
                        r.at,
                        w.at
                    )));
                }
                semaphores.push(SemaphoreEntry { edge, post: r.at + 1, take });
            }
        }
    }
    // One semaphore, however many bodies name it. Nested loops report the same
    // first write and last read for each level that contains the section, and
    // only the innermost body actually runs the semaphore; counting the levels
    // separately started the semaphore with tokens no post would ever match,
    // and the consumer then ran a whole section ahead of its producer.
    semaphores.sort_unstable();
    semaphores.dedup();
    // Nested bodies that share a take are one runtime semaphore too, even when
    // their last reads differ: the take is the body's first write, and the post
    // that pairs with it is the one the same body performs after its own last
    // read. An enclosing body reports the same first write but its last read is
    // a later one (the out-block body's section is read again in its epilogue),
    // so it adds a second post per iteration with no second take; the count then
    // grows by one semaphore per iteration, and the four-bit semaphore stops the
    // producer a few iterations in. Sorted by post, the innermost body's post is
    // the first of the group, and that is the one `take_at`/`post_at` keep.
    let mut paired: BTreeSet<(Edge, usize)> = BTreeSet::new();
    semaphores.retain(|entry| paired.insert((entry.edge, entry.take)));
    // Edges are keyed by role pair and kind alone (see `Edge::stream`), which
    // is metalium-rs's channel: a counting semaphore per pair whose credits are
    // the sections in flight (`crates/tt-kernels/src/channel.rs:1-30`, and
    // `DstPlan::HALF`'s `free = 2` at `tile_op/dst.rs:44-48`). Keying by loop
    // body multiplied one program's edges by its body count and refused a
    // fold-and-scale norm for want of semaphores the hardware does not need.
    // A deadlock semaphore starts with one token per semaphore the body performs.
    //
    // Every `take` of a body must be covered, not only the takes that precede
    // the producer's first post in the *pre-fusion* order: the five roles are
    // separate programs and the schedule is the hardware's, so a role can reach
    // all of its body's takes before the producer gets to run again. Counting
    // only the takes before the first post left three credits against a
    // ten-section body whose first wrap take sat one op *before* the data post
    // that unblocks the packer — each role waiting for the other's next
    // instruction, a true deadlock (measured: `l2`, `ssm_norm`, `rms_norm`).
    //
    // Running a body ahead is safe because `reg_sync` derives these semaphores from
    // the *allocated* slots: `alloc_dsts` reuses a slot across sections once
    // the previous section has read it, and the semaphore between those two sections
    // is what paces the reuse. A body with more live sections than `DstId`
    // slots is refused in allocation instead.
    // The handshake table at `SKAM_DEBUG=3`: one line per entry with its post
    // and take positions, how often each runs, the loop bodies each sits in,
    // and any conditional guard on the consumer's role still enclosing the
    // take. A deadlock cycle naming a semaphore can be checked against this
    // table alone — unequal counts or a guarded take are visible here, without
    // a pace dump.
    if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_KERNEL) {
        let count = |role: Core, at: usize| exec.get(&role).and_then(|v| v.get(at)).copied().unwrap_or(0);
        let loops_of = |at: usize| -> Vec<(usize, usize)> { levels.iter().filter(|(start, end)| *start < at && at <= *end).copied().collect() };
        let guarded = |role: Core, at: usize| -> Vec<usize> {
            nest.conditional_ends.iter().filter(|(start, end, r)| *r == role && *start < at && at <= *end).map(|(start, _, _)| *start).collect()
        };
        for entry in &data {
            eprintln!(
                "reg_sync handshake data {:?} post@{} x{} take@{} x{} take_guards={:?} post_loops={:?} take_loops={:?}",
                entry.edge,
                entry.post,
                count(entry.edge.producer, entry.post),
                entry.take,
                count(entry.edge.consumer, entry.take),
                guarded(entry.edge.consumer, entry.take),
                loops_of(entry.post),
                loops_of(entry.take),
            );
        }
        for entry in &semaphores {
            eprintln!(
                "reg_sync handshake {:?} post@{} x{} take@{} x{} take_guards={:?} post_loops={:?} take_loops={:?}",
                entry.edge,
                entry.post,
                count(entry.edge.producer, post_at(entry.post)),
                entry.take,
                count(entry.edge.consumer, entry.take),
                guarded(entry.edge.consumer, entry.take),
                loops_of(entry.post),
                loops_of(entry.take),
            );
        }
    }
    Ok((data, semaphores))
}
impl Kernel {
    pub fn reg_sync(&mut self) -> Result<(), ttStatus> {
        // Analyze the order as a vector, then insert the semaphores in place.
        let ids: Vec<crate::kernel::OpId> = self.ops().map(|(id, _)| id).collect();
        // The analysis reads the live ops by reference; no mutation happens
        // until the first insertion below, so no clone of the program is made.
        let ops: Vec<(Core, &Op)> = self.positional().collect();
        // A synthetic fused-body repeat loop is the explicit counted loop
        // bracketed by `Setrwc` with `Incrwc(0,0,2)` at its close; its body is
        // one unit, so a semaphore whose end is an op inside it must sit
        // outside the whole sequence, never between the loop and its ops
        // (that would put the semaphore in the repeated region and run it 32
        // times).
        let mut repeats: Vec<(usize, usize)> = Vec::new();
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            let stream: Vec<(usize, OpId, &Op)> =
                ops.iter().zip(ids.iter()).enumerate().filter(|(_, ((r, _), _))| *r == role).map(|(at, ((_, op), id))| (at, *id, *op)).collect();
            let mut index_of: HashMap<OpId, usize> = HashMap::new();
            for (i, (_, id, _)) in stream.iter().enumerate() {
                index_of.insert(*id, i);
            }
            for (i, (_, _, op)) in stream.iter().enumerate() {
                if let Op::VirtJal { target, .. } = **op {
                    if let Some(&top) = index_of.get(&target) {
                        if top < i && i >= 3 && matches!(stream[i - 3].2, Op::Incrwc { src_a: 0, src_b: 0, dst: 2 }) {
                            let v = top.saturating_sub(2);
                            let start_local = if v >= 3
                                && matches!(stream[v - 3].2, Op::Setrwc { src_a: 0, src_b: 0, dst: 0, flip_src_a: false, flip_src_b: false, dst_cr: false })
                            {
                                v - 3
                            } else {
                                v.saturating_sub(2)
                            };
                            let end = if i + 2 < stream.len() { stream[i + 2].0 + 1 } else { ops.len() };
                            repeats.push((stream[start_local].0, end));
                        }
                    }
                }
            }
        }
        let take_at = |p: usize| -> usize { repeats.iter().filter(|(start, end)| *start < p && p < *end).map(|(start, _)| *start).min().unwrap_or(p) };
        let post_at = |p: usize| -> usize { repeats.iter().filter(|(start, end)| *start < p && p <= *end).map(|(_, end)| *end).max().unwrap_or(p) };
        let recorded = self.replay_mask()?;
        let model = collect_dsts(self, &ops, &recorded)?;
        let nest = LoopNest::new(&ops, &ids)?;
        let (data, semaphores) = derive_handshakes(&model.touches, &nest, &take_at, &post_at)?;
        let mut stalls: Vec<(usize, Op)> = Vec::new();
        let mut stall_at: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (at, op) in model.stalls {
            let at = take_at(at);
            let indices = stall_at.entry(at).or_default();
            if !indices.iter().any(|&i| stalls[i].1 == op) {
                indices.push(stalls.len());
                stalls.push((at, op));
            }
        }
        if data.is_empty() && semaphores.is_empty() {
            return Ok(());
        }
        let mut edge_set: BTreeSet<Edge> = BTreeSet::new();
        for entry in &data {
            edge_set.insert(entry.edge);
        }
        for entry in &semaphores {
            edge_set.insert(entry.edge);
        }
        let edges: Vec<Edge> = edge_set.into_iter().collect();
        // The lowering's fixed semaphores (`lower::FIXED_SEMS`) may not be
        // overlaid by a derived edge.
        let reserved = crate::lower::FIXED_SEMS;
        let mut free: Vec<u8> = Vec::new();
        for candidate in 0..tt_isa::arch::blackhole::sync::Semaphore::COUNT {
            if !reserved.iter().any(|(sem, _)| *sem == candidate) {
                free.push(candidate);
            }
        }
        // The edges the Sync Unit cannot hold are carried by the L1-word handshake.
        // Every carried semaphore gets its own word — one per semaphore entry and one
        // per data entry — so take-consumes-own-post holds with token identity:
        // each word is posted once and taken once per pass, exactly like one
        // token on its own counter, and the Sync Unit's rank/batch counting is
        // only needed where tokens stay fungible. A word is a one-token flag
        // (`L1Post` sets, `L1Wait` takes, `L1WaitFree` waits for the take); a hand
        // inside a loop body cycles its word once a trip, with the guard as the
        // backpressure. Posts on one edge run in the producer's stream order and
        // takes in the consumer's, so waiting on the word of the take's own post
        // implies every earlier post ran: one wait per semaphore replaces the
        // batched waits. The selection prefers the edges with the fewest semaphores
        // so the cheapest edge is the one moved.
        let excess = edges.len().saturating_sub(free.len());
        let L1Selection { edges: l1_semaphore_edges, carries } = select_l1_semaphore(&edges, &semaphores, &data, free.len(), &post_at, &take_at)?;
        if excess > 0 && self.l1_sem_base == 0 {
            return Err(crate::status::internal_bug("reg_sync: an edge needs the L1 l1_semaphore, but the arena never placed its words"));
        }
        let l1_edges: BTreeSet<Edge> = l1_semaphore_edges.iter().copied().collect();
        let sync_edges: Vec<Edge> = edges.iter().copied().filter(|edge| !l1_edges.contains(edge)).collect();
        let sync_edge_index: BTreeMap<Edge, usize> = sync_edges.iter().enumerate().map(|(i, edge)| (*edge, i)).collect();
        let l1_at = |index: u8| self.l1_sem_base + u32::from(index) * 4;
        // The word each carried semaphore entry and each carried data entry owns, by
        // position in `semaphores`/`data`; `None` rides the Sync Unit.
        let mut semaphore_word: Vec<Option<u8>> = vec![None; semaphores.len()];
        let mut data_word: Vec<Option<u8>> = vec![None; data.len()];
        {
            let mut carry_word: BTreeMap<(Edge, usize, usize), usize> = BTreeMap::new();
            for (i, entry) in carries.iter().enumerate() {
                carry_word.entry((entry.edge, entry.post, entry.take)).or_insert(i);
            }
            let at_word = |edge: Edge, post: usize, take: usize| -> u8 {
                carry_word.get(&(edge, post, take)).map(|&i| i as u8).expect("a carried semaphore owns a l1_semaphore word")
            };
            for (i, entry) in semaphores.iter().enumerate() {
                if l1_edges.contains(&entry.edge) {
                    semaphore_word[i] = Some(at_word(entry.edge, post_at(entry.post), take_at(entry.take)));
                }
            }
            for (i, entry) in data.iter().enumerate() {
                if l1_edges.contains(&entry.edge) {
                    data_word[i] = Some(at_word(entry.edge, post_at(entry.post), take_at(entry.take)));
                }
            }
        }
        if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_KERNEL) {
            for (i, e) in sync_edges.iter().enumerate() {
                eprintln!("reg_sync edge sem{} = {e:?}", free[i]);
            }
            for (i, entry) in carries.iter().enumerate() {
                eprintln!("reg_sync l1 edge {i} at {:#x} = {:?}", l1_at(i as u8), entry.edge);
            }
            for entry in &semaphores {
                eprintln!("reg_sync semaphore {:?} post@{} take@{}", entry.edge, entry.post, entry.take);
            }
            for entry in &data {
                eprintln!("reg_sync data {:?} post@{} take@{} epoch@{}", entry.edge, entry.post, entry.take, entry.epoch);
            }
        }
        let sem = |edge: Edge| -> Result<u8, ttStatus> {
            match sync_edge_index.get(&edge) {
                Some(&index) => Ok(free[index]),
                None => Err(crate::status::internal_bug("reg_sync: a semaphore's edge is not in the edge set")),
            }
        };
        // The machine-IR ops one Sync Unit post of `edge` runs, in program order.
        // The guard comes first so the post cannot fill a counter the consumer
        // has not taken.
        let sync_post_ops = |edge: Edge| -> Result<Vec<Op>, ttStatus> { Ok(vec![Op::SemWaitFree { sem: sem(edge)? }, Op::SemPost { sem: sem(edge)? }]) };
        // One Sync Unit take. `SemWait` is a wait and a `SEMGET`, and it sits where
        // `SemWait` sat, before the consumer's next access.
        let sync_take_op = |edge: Edge| -> Result<Op, ttStatus> { Ok(Op::sem_wait(sem(edge)?, 0)) };
        // One l1_semaphore word's post: the guard first, as above; the `TensixSync`
        // orders the producer's engine work before the flag the consumer polls.
        let l1_post_ops = |at: u32| -> Vec<Op> { vec![Op::L1WaitFree { at }, Op::TensixSync, Op::L1Post { at }] };
        // One l1_semaphore word's take: the poll is a wait and a clear.
        let l1_take_op = |at: u32| -> Op { Op::L1Wait { at } };
        // A counting semaphore pairs posts with takes in the producer's order, but a
        // consumer can read a slot the producer wrote *second* before one it wrote
        // first: `div` reads the divisor (the second page) to form the reciprocal
        // before it reads the dividend. So a take needs as many tokens as there are
        // posts up to the one it needs, and the takes are batched at the read that
        // needs them. Within one body the ranks are local; a semaphore whose ends are in
        // different bodies is a single shot (`place_post`/`hoist_begin` have already
        // moved it out), so one token is its whole count.
        //
        // The rank of each data post on its edge within its body: the n-th post of
        // that edge in that scope.
        let mut counted_rank: BTreeMap<(Edge, Option<Window>, usize), usize> = BTreeMap::new();
        let mut counted_scope: BTreeMap<(Edge, Option<Window>), usize> = BTreeMap::new();
        let mut rank_by_epoch_scope: BTreeMap<(usize, Option<Window>), usize> = BTreeMap::new();
        // Ranked by *distinct* posting position, because the posts below collapse
        // two posts at one position into one publish (the token carries no
        // identity). Ranking every post while publishing one per position gave a
        // take three more waits per accumulator section than there were tokens,
        // and the Sync Unit's four-bit count then stalled the producer once enough
        // output blocks had gone by -- a hang the simulator, whose `SEMPOST` into a
        // full semaphore is only verified, never shows.
        let mut data_posts: Vec<&DataEntry> = data.iter().collect();
        data_posts.sort_by_key(|entry| entry.post);
        for entry in data_posts {
            let at = nest.scope(entry.post);
            let where_ = post_at(entry.post);
            let n = match counted_rank.get(&(entry.edge, at, where_)).copied() {
                Some(n) => n,
                None => {
                    let count = counted_scope.entry((entry.edge, at)).or_insert(0);
                    *count += 1;
                    let n = *count;
                    counted_rank.insert((entry.edge, at, where_), n);
                    n
                }
            };
            rank_by_epoch_scope.entry((entry.epoch, at)).or_insert(n);
        }
        let mut taken: BTreeMap<(Edge, Option<Window>), usize> = BTreeMap::new();
        let mut data_order: Vec<usize> = (0..data.len()).collect();
        data_order.sort_by_key(|i| data[*i].take);
        let mut inserts: Vec<(usize, (Core, Op))> = Vec::new();
        for &di in &data_order {
            let entry = data[di];
            // A carried semaphore owns its word: one wait on the word of the take's
            // own post. Posts on the edge run in the producer's stream order and
            // earlier takes already waited on earlier words, so one wait covers
            // the batched rank the Sync Unit would count.
            if let Some(word) = data_word[di] {
                inserts.push((take_at(entry.take), (entry.edge.consumer, l1_take_op(l1_at(word)))));
                continue;
            }
            let at = nest.scope(entry.take);
            let hops = entry.post == entry.epoch + 1 && nest.scope(entry.epoch) == at;
            let need = if hops {
                rank_by_epoch_scope.get(&(entry.epoch, at)).copied().unwrap_or(1)
            } else {
                1
            };
            let seen = taken.entry((entry.edge, at)).or_insert(0);
            for _ in *seen..need {
                inserts.push((take_at(entry.take), (entry.edge.consumer, sync_take_op(entry.edge)?)));
            }
            *seen = (*seen).max(need);
        }
        // A semaphore's post and take sit on one counting semaphore shared by the whole
        // edge, and a counting semaphore's tokens carry no identity: the k-th take
        // consumes the k-th post. That is wrong when the body releases the slots in
        // a different order than it writes them -- `div` releases the divisor (the
        // second page) before the dividend, while the unpacker refills the dividend
        // first -- because the first take would then spend the second slot's token
        // and the unpacker would refill a page the math is still reading. So each
        // take waits for the post of *its own* slot: as many tokens as that post's
        // rank among the body's posts on the edge. The takes are handled in program
        // order, so an early take that waits for a later post covers the takes
        // before it, and the initial value `reuse` recorded (one token per semaphore
        // the body performs) still lets the first iteration through.
        let mut post_rank = vec![0usize; semaphores.len()];
        let mut post_order: Vec<usize> = (0..semaphores.len()).collect();
        post_order.sort_by_key(|i| semaphores[*i].post);
        let mut paced_counts: BTreeMap<(Edge, Option<Window>), usize> = BTreeMap::new();
        for &i in &post_order {
            let entry = semaphores[i];
            let at = nest.scope(entry.post);
            let count = paced_counts.entry((entry.edge, at)).or_insert(0);
            *count += 1;
            post_rank[i] = *count;
        }
        let mut take_order: Vec<usize> = (0..semaphores.len()).collect();
        take_order.sort_by_key(|i| semaphores[*i].take);
        let mut paced_seen: BTreeMap<(Edge, Option<Window>), usize> = BTreeMap::new();
        for &i in &take_order {
            let entry = semaphores[i];
            if let Some(word) = semaphore_word[i] {
                inserts.push((take_at(entry.take), (entry.edge.consumer, l1_take_op(l1_at(word)))));
                continue;
            }
            let at = nest.scope(entry.take);
            let need = post_rank[i];
            let seen = paced_seen.entry((entry.edge, at)).or_insert(0);
            for _ in *seen..need {
                inserts.push((take_at(entry.take), (entry.edge.consumer, sync_take_op(entry.edge)?)));
            }
            *seen = (*seen).max(need);
        }
        for (i, entry) in semaphores.iter().enumerate() {
            let (edge, at) = (entry.edge, entry.post);
            // Inserted in this order because `insert(at, ..)` puts the new op in
            // front of what is already there: the post goes in first, so the guard
            // ends up before it.
            // A guard+post that would land immediately before its own role's
            // lock-release instead lands immediately after it: the consumer's
            // lock-wait precedes its takes, so a guard that blocks on a full
            // semaphore strands the release behind it and the lock-wait behind
            // the release (measured: the chunked prefill fills sem1 while Pack
            // waits for Math's unlock-post behind Math's guard). The release
            // goes first; the guard still gates the post, and the overwrite stays
            // gated by the acquire and the guard. Adjacent only, so the trip
            // count cannot change: the op at `at` is the release itself, never a
            // loop boundary.
            let at = post_at(at);
            // Out of any conditional body of the producer (see `conditional_ends`).
            let at = nest
                .conditional_ends
                .iter()
                .filter(|(start, end, role)| *role == edge.producer && *start < at && at <= *end)
                .map(|(_, end, _)| end + 1)
                .max()
                .unwrap_or(at);
            let at = match ops.get(at) {
                Some((role, Op::SemPost { sem })) if *role == edge.producer && reserved.iter().any(|(s, _)| s == sem) => at + 1,
                _ => at,
            };
            let mut post = match semaphore_word[i] {
                Some(word) => l1_post_ops(l1_at(word)),
                None => sync_post_ops(edge)?,
            };
            // tt-metal's `_llk_pack_dest_section_done_` is
            // `TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK)` before it
            // releases the section ("wait for pack to finish",
            // `tt_metal/tt-llk/tt_llk_blackhole/common/inc/llk_pack_common.h`):
            // the `PACR`s read `DstId` asynchronously, so a release posted right
            // after `packrows` lets the next unpacker write the slot the packer is
            // still reading. `WaitPacker` is inserted by this pass (the release is
            // a `Op` it mints); the Blackhole pack path encodes it, a Quasar
            // kernel has no such op, so the gate is the target.
            // Datum: `a_pack_written_rmw_ring_returns_each_page` page 0 came back
            // as page 3's raw value (the unpack item3's write landed inside the
            // pack engine's read of dst5, math item3's result landed after it).
            match self.target {
                crate::kernel::Target::Blackhole => {
                    if edge.producer == Core::Pack {
                        post.insert(0, Op::WaitPacker);
                    }
                }
                crate::kernel::Target::Quasar => {}
            }
            for op in post.into_iter().rev() {
                inserts.push((at, (edge.producer, op)));
            }
        }
        // Each data post is one token, guarded like every other post.
        //
        // Two posts of one edge at one position are one publish: the token carries
        // no identity, and the consumer takes one token for the reads it finds
        // there. A body whose slot is written inside a loop and read after it
        // hoists every slot's post to the loop's end, so a section of four
        // accumulators put four posts in a row there while the packer took one --
        // three tokens per section that nobody spent, and the fourth section's
        // math blocked in `SemWaitFree` against the Sync Unit's maximum. That is a
        // hang no simulator shows (`SEMPOST` into a full semaphore is a
        // non-contractual verify there, a stalled thread here), and it grows with
        // the number of output blocks, which is why the one-block program passed
        // and the reuse kernel never finished.
        let mut posted: BTreeSet<(Edge, Option<Window>, usize)> = BTreeSet::new();
        for (di, entry) in data.iter().enumerate() {
            let (edge, post) = (entry.edge, entry.post);
            let at = post_at(post);
            let at = match ops.get(at) {
                Some((role, Op::SemPost { sem })) if *role == edge.producer && reserved.iter().any(|(s, _)| s == sem) => at + 1,
                _ => at,
            };
            // A carried semaphore posts its own word: no collapsing, so the take
            // consumes exactly the post it names.
            if let Some(word) = data_word[di] {
                for op in l1_post_ops(l1_at(word)).into_iter().rev() {
                    inserts.push((at, (edge.producer, op)));
                }
                continue;
            }
            let scope_of_post = nest.scope(post);
            if !posted.insert((edge, scope_of_post, at)) {
                continue;
            }
            for op in sync_post_ops(edge)?.into_iter().rev() {
                inserts.push((at, (edge.producer, op)));
            }
        }
        for (at, op) in stalls {
            inserts.push((at, (Core::Math, op)));
        }
        // Group by original position, preserving insertion order. At a position
        // before an existing op the vector `insert` put each new op in front of
        // the previous ones, so replay the group in reverse; at the tail it
        // appended, so keep the group's order.
        let mut groups: std::collections::BTreeMap<usize, Vec<(Core, Op)>> = std::collections::BTreeMap::new();
        for (at, op) in inserts {
            groups.entry(at).or_default().push(op);
        }
        // `Semset` is not an instruction: `encode::setup` folds the table below into
        // the run's semaphore inits, before any role is released.
        let mut inits: Vec<(Core, Op)> = Vec::new();
        for (index, edge) in sync_edges.iter().enumerate() {
            // One token per semaphore the *whole* program performs before it posts:
            // every nested body that paces on this edge contributes its own, and a
            // single iteration takes all of them before the first post. Taking the
            // largest body alone under-counts a nested program and deadlocks on its
            // first iteration (a two-deep body takes two tokens and a one-token
            // semaphore has one).
            // A wrap semaphore starts with the largest body's take count, not the
            // whole program's (see `wrap_preseed`); a data/straight-line semaphore
            // starts at zero.
            let value: u32 = if edge.kind == EdgeKind::Wrap {
                let takes: Vec<usize> = semaphores.iter().filter(|entry| entry.edge == *edge).map(|entry| entry.take).collect();
                wrap_preseed(&takes, &nest.levels)
            } else {
                0
            };
            if value > u32::from(tt_isa::arch::blackhole::sync::MAX_VALUE) {
                return Err(crate::status::internal_bug(format_args!(
                    "reg_sync: edge {edge:?} performs {value} loop semaphores per iteration, more than the {} a semaphore can start with",
                    tt_isa::arch::blackhole::sync::MAX_VALUE
                )));
            }
            let sem = free[index];
            if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_KERNEL) {
                eprintln!("reg_sync init sem{sem} = {value} {edge:?}");
            }
            inits.push((Core::Unpack, Op::semset(sem, value as u8)));
        }
        self.sems = inits
            .iter()
            .filter_map(|(_, op)| match *op {
                Op::Semset { sem, value } => Some((sem, value)),
                _ => None,
            })
            .collect();
        self.l1_sem_count = u8::try_from(carries.len()).map_err(|_| crate::status::internal_bug("reg_sync: more L1-semaphore words than a u8 can name"))?;
        // A carried semaphore whose take sits before its post releases the epoch
        // before the body's first write, so that word must start with one token;
        // otherwise the first take would wait for a post that is itself gated on
        // the write it is about to perform. The mask edge (`Math -> Unpack`) is
        // that shape: the unpacker's take sits before the block's mask write, and
        // the math's post after its read of the previous mask.
        self.l1_sem_init = carries.iter().map(|entry| u8::from(entry.take < entry.post)).collect();
        if let Some(&first) = ids.first() {
            for (core, op) in inits {
                self.insert_op_before(first, core, op);
            }
        } else {
            for (core, op) in inits {
                self.push(core, op);
            }
        }
        for (at, group) in groups {
            if at < ids.len() {
                for (core, op) in group.into_iter().rev() {
                    self.insert_op_before(ids[at], core, op);
                }
            } else if at == ids.len() {
                for (core, op) in group {
                    let tail = self.tail;
                    self.insert_op_after(tail, core, op);
                }
            } else {
                return Err(crate::status::internal_bug(format_args!("reg_sync: insertion position {at} is past the program end {}", ids.len())));
            }
        }
        Ok(())
    }
}
