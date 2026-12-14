// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The passes over the machine IR: role synchronization, fusion and
//! verification.
//!
//! Allocation (`Dst` slots, `Src` banks, lane registers) happens in
//! [`crate::alloc`], before lowering, because it is an SSA property. What is
//! left to do after the machine IR exists is the row body: the lowering emits
//! one load/op/store triple per `Dst` row, and fusion collapses a run of them
//! into one body plus a repeat, which is what the hardware's replay expander and
//! row-address modifier execute. The semaphores between the three roles are
//! derived here too ([`reg_sync`]), from the accesses themselves.

use std::collections::{BTreeMap, BTreeSet};

use crate::kernel::{Core, Dst, DstId, IOp, Kernel, LRegId, Op, OpKind, Target};
use crate::status::ttStatus;

/// The three compute cores, as 0/1/2: the movers have no `Dst` accesses.
fn compute_slot(core: Core) -> Option<usize> {
    match core {
        Core::Unpack => Some(0),
        Core::Math => Some(1),
        Core::Pack => Some(2),
        Core::Reader | Core::Writer => None,
    }
}

/// One `Dst` access, in program order: the position of the op in
/// [`Kernel::ops`], the role that issues it, and whether it writes.
#[derive(Debug, Clone, Copy)]
struct Access {
    at: usize,
    role: Core,
    write: bool,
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
    /// Which semaphore stream the edge carries. `reg_sync` keys edges by role
    /// pair and kind alone, so this is always 0 and stays in the type for the
    /// debug print: a counting semaphore's tokens carry no identity, and every
    /// section of a body leaves through the same pair, so another body's
    /// sections are the same semaphore continued — tt-lang coalesces them into
    /// one cumulative acquire (`TTLCoalesceDFBAcquires.cpp:9-28`). Keying by
    /// body was what multiplied a program's edges by its loop count and pushed
    /// a fold-and-scale norm to ten against the seven the Sync Unit leaves.
    stream: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum EdgeKind {
    /// A data or straight-line reuse semaphore, which starts at zero.
    Semaphore,
    /// A loop-wrap semaphore, whose semaphore starts with the semaphore credit.
    Wrap,
}

/// The role semaphores over the `Dst` slots.
///
/// The hardware has no `Dst` lock: the Sync Unit holds eight flat 4-bit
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
fn exec_profile(ops: &[(Core, Op)]) -> BTreeMap<Core, Vec<u128>> {
    let mut profile: BTreeMap<Core, Vec<u128>> = BTreeMap::new();
    for role in [
        Core::Reader,
        Core::Unpack,
        Core::Math,
        Core::Pack,
        Core::Writer,
    ] {
        let mut at = Vec::with_capacity(ops.len() + 1);
        let mut stack: Vec<u128> = Vec::new();
        let mut cur = 1u128;
        for (r, op) in ops {
            at.push(cur);
            if *r != role {
                continue;
            }
            match *op {
                Op::Loop { count } => {
                    stack.push(cur);
                    cur *= u128::from(count).max(1);
                }
                Op::LoopReg { .. } => stack.push(cur),
                Op::EndLoop => cur = stack.pop().unwrap_or(1),
                _ => {}
            }
        }
        at.push(cur);
        profile.insert(role, at);
    }
    profile
}

/// Which over-capacity edges the L1-word l1_semaphore holds, and the word each of
/// their semaphores owns: `(edge, post site, take site)`, the sites being the
/// `post_at`/`take_at` insert positions.
///
/// The old rule runs first, in the old order: a body the one-word l1_semaphore
/// moved keeps its edge (and its single word) bit for bit. Past that, any
/// edge may be carried, cheapest first: one word per semaphore entry and one per
/// data entry it performs. A refusal names the true counts: the edges over
/// the Sync Unit, the words they need, and the l1_semaphore's capacity.
fn select_l1_semaphore(
    edges: &[Edge],
    semaphores: &[(Edge, usize, usize)],
    data: &[(Edge, usize, usize, usize)],
    free_len: usize,
    post_at: &dyn Fn(usize) -> usize,
    take_at: &dyn Fn(usize) -> usize,
) -> Result<(Vec<Edge>, Vec<(Edge, usize, usize)>), ttStatus> {
    let excess = edges.len().saturating_sub(free_len);
    let mut l1_semaphore_edges: Vec<Edge> = Vec::new();
    let mut carries: Vec<(Edge, usize, usize)> = Vec::new();
    if excess == 0 {
        return Ok((l1_semaphore_edges, carries));
    }
    for edge in edges {
        if l1_semaphore_edges.len() >= excess {
            break;
        }
        if edge.kind == EdgeKind::Semaphore
            && semaphores.iter().filter(|(e, _, _)| e == edge).count() == 1
            && !data.iter().any(|(e, _, _, _)| e == edge)
        {
            l1_semaphore_edges.push(*edge);
        }
    }
    if l1_semaphore_edges.len() < excess {
        let words_on = |edge: &Edge| -> usize {
            semaphores.iter().filter(|(e, _, _)| e == edge).count()
                + data.iter().filter(|(e, _, _, _)| e == edge).count()
        };
        let mut rest: Vec<(usize, Edge)> = edges
            .iter()
            .copied()
            .filter(|edge| !l1_semaphore_edges.contains(edge))
            .map(|edge| (words_on(&edge), edge))
            .collect();
        rest.sort_unstable();
        for (_, edge) in rest.into_iter().take(excess - l1_semaphore_edges.len()) {
            l1_semaphore_edges.push(edge);
        }
    }
    for &(edge, post, take) in semaphores {
        if l1_semaphore_edges.contains(&edge) {
            carries.push((edge, post_at(post), take_at(take)));
        }
    }
    for &(edge, post, take, _) in data {
        if l1_semaphore_edges.contains(&edge) {
            carries.push((edge, post_at(post), take_at(take)));
        }
    }
    let cap = crate::passes::lower::L1_SEMS.saturating_sub(crate::passes::lower::L1_SEMS_RESERVED);
    if carries.len() > usize::from(cap) {
        for (i, e) in edges.iter().enumerate() {
            eprintln!("SKAM_EDGES_OVER sem{i} = {e:?}");
        }
        for (edge, post, take) in semaphores {
            eprintln!("SKAM_EDGES_OVER semaphore {edge:?} post@{post} take@{take}");
        }
        for (edge, post, take, epoch) in data {
            eprintln!("SKAM_EDGES_OVER data {edge:?} post@{post} take@{take} epoch@{epoch}");
        }
        return Err(crate::status::internal_bug(format_args!(
            "reg_sync: {excess} edge(s) over the Sync Unit's {free_len} need {} L1 words, more than the {cap} L1 semaphores after the reserve",
            carries.len()
        )));
    }
    Ok((l1_semaphore_edges, carries))
}

/// The initial credit a loop-wrap semaphore needs: the largest number of takes
/// on its edge inside any one loop body (plus the takes outside every loop).
///
/// One counting semaphore carries every body of a role pair, so seeding it with
/// the whole program's take count gives each later body the earlier bodies'
/// untouched credits; its reuse takes then stop waiting for its own producer and
/// a looped body reads a `Dst` before the packer has drained it (the h16 `%c4`
/// stage-4 scale race, NOTES 29o-48/49). Each body's first iteration takes only
/// its own takes before its first post, so the largest such count is what the
/// semaphore must start with. A nested body's inner takes are inside the outer
/// body's span, so the max still covers its first iteration.
fn wrap_preseed(takes: &[usize], levels: &[(usize, usize)]) -> u32 {
    let mut best = takes
        .iter()
        .filter(|&&t| !levels.iter().any(|&(start, end)| start < t && t < end))
        .count();
    for &(start, end) in levels {
        let in_body = takes.iter().filter(|&&t| start < t && t < end).count();
        best = best.max(in_body);
    }
    best as u32
}

impl Kernel {
    pub fn reg_sync(&mut self) -> Result<(), ttStatus> {
        // The pass inserts semaphores between ops, so it works on the order as a
        // vector and rebuilds the slab at the end.
        let mut ops: Vec<(Core, Op)> = self.snapshot();
        // A fused body is one unit: a semaphore whose end is an op inside a `Repeat`
        // must sit outside the whole body, never between the marker and its ops
        // (that would put the semaphore in the repeated region and run it 32 times).
        let mut repeats: Vec<(usize, usize)> = Vec::new();
        for (at, (_, op)) in ops.iter().enumerate() {
            if let Op::Repeat { len, .. } = *op {
                repeats.push((at, at + 1 + usize::from(len)));
            }
        }
        // The zero-or-one-trip bodies (each role's `IfNonZero` .. `EndIf`): a
        // producer's release inside one runs only when the branch is taken, while
        // its consumer's take runs every trip. tt-metal's release
        // (`tile_regs_release`) sits outside its `if (last_out)` split, so a post
        // found inside a conditional body is hoisted to just after its `EndIf`.
        let mut conditional_ends: Vec<(usize, usize, Core)> = Vec::new();
        {
            let mut open: BTreeMap<Core, Vec<usize>> = BTreeMap::new();
            for (at, (role, op)) in ops.iter().enumerate() {
                match *op {
                    Op::IfNonZero { .. } => open.entry(*role).or_default().push(at),
                    Op::EndIf => {
                        if let Some(start) = open.get_mut(role).and_then(|v| v.pop()) {
                            conditional_ends.push((start, at, *role));
                        }
                    }
                    _ => {}
                }
            }
        }
        let take_at = |p: usize| -> usize {
            repeats
                .iter()
                .filter(|(start, end)| *start < p && p < *end)
                .map(|(start, _)| *start)
                .min()
                .unwrap_or(p)
        };
        let post_at = |p: usize| -> usize {
            repeats
                .iter()
                .filter(|(start, end)| *start < p && p <= *end)
                .map(|(_, end)| *end)
                .max()
                .unwrap_or(p)
        };
        // The unpacker's `Dst` target, the packer's, and per unit whether the
        // unpacker is configured for `Src`: an `UNPACR` writes `Dst` only when its
        // unit is on the `Dst` path. The two targets are separate state: an unpack
        // and a pack of one program name different registers, and `licm` hoists the
        // pack's `SetPackOffset` ahead of the unpack's `UNPACR`, so one shared
        // variable made the unpack's write look like a write of the pack's register
        // and no unpack->math semaphore was derived (the math then read a `Dst`
        // the unpacker had not written).
        let mut unpack_target: Option<Dst> = None;
        let mut pack_target: Option<Dst> = None;
        let mut to_src = [false; 2];
        // The semaphore is per `Dst` section, not per register: a block value's
        // tiles are one unit, so math and pack hand the whole section over with one
        // pair of semaphores, exactly tt-metal's `tile_regs_commit` and
        // `tile_regs_wait` around a whole `out_subblock_num_tiles`
        // (`bmm_large_block_zm.cpp:55-110`). A register that is not part of a block
        // is a section of its own.
        let mut section_of: BTreeMap<Dst, usize> = BTreeMap::new();
        let mut sections: Vec<Vec<Dst>> =
            Vec::with_capacity(usize::from(self.dsts.len()) + self.sections.len());
        for group in &self.sections {
            let index = sections.len();
            sections.push(group.clone());
            for reg in group {
                section_of.insert(*reg, index);
            }
        }
        for (reg, _) in self.dsts.iter() {
            if !section_of.contains_key(&reg) {
                section_of.insert(reg, sections.len());
                sections.push(vec![reg]);
            }
        }
        // One bucket per section, filled in program order.
        let mut touches: Vec<Vec<Access>> = vec![Vec::new(); sections.len()];
        for (at, (role, op)) in ops.iter().enumerate() {
            // Each entry is `(reg, write, position)`. The position is where the
            // access *completes* for the other thread: a Matrix Unit write is not
            // in flight at its own `MVMUL` but until the next `WAIT_MATRIX` that
            // drains the unit, so a consumer released at the `MVMUL` can read a
            // `Dst` the unit is still writing (the pack of a `sum`/matmul that
            // follows a loop read the loop's last tile; o-9..16).
            let mut touched: Vec<(Dst, bool, usize)> = Vec::new();
            match *op {
                Op::Setdst { reg } => unpack_target = Some(reg),
                Op::UnpackConfig {
                    unit, to_src: src, ..
                } => to_src[unit as usize] = src,
                Op::Unpacr { unit, .. } | Op::UnpacrWord { unit, .. } => {
                    if !to_src[unit as usize] {
                        // A recorded body (`Replay{exec:false,load:true}`) executes
                        // when the MOP runs the replay buffer, *after* the init
                        // configs that follow the record in program order (tt-metal
                        // records first and configures second). Its path is that
                        // config's, so an unpack that a later `UNPACK_CONFIG`
                        // sends to `Src` writes no `Dst` and needs no register.
                        let src_after = ops[at..]
                        .iter()
                        .take_while(|(_, o)| !matches!(o, Op::Mop { .. }))
                        .any(|(_, o)| {
                            matches!(*o, Op::UnpackConfig { unit: u, to_src: true, .. } if u == unit)
                        });
                        if !src_after {
                            let Some(reg) = unpack_target else {
                                return Err(crate::status::internal_bug(
                                    "reg_sync: an unpack has no destination register",
                                ));
                            };
                            touched.push((reg, true, at));
                        }
                    }
                }
                Op::Sfpstore { reg, .. } => touched.push((reg, true, at)),
                Op::Sfpload { reg, .. } => touched.push((reg, false, at)),
                // The Matrix Unit's accumulator: `MVMUL` carries the register it
                // accumulates into. It reads the rows it writes -- that is what
                // `accumulate` means, and it is how a page the unpacker seeded into
                // `Dst` (tt-metal's `copy_tile` reload of the partial sum,
                // `bmm_large_block_zm.cpp:56-68`) reaches the unit: the read comes
                // before the write, so the semaphore is the seed's write edge, not
                // the unit's own.
                Op::Mvmul { reg, .. } => {
                    // The seed read happens at the `MVMUL` itself.
                    touched.push((reg, false, at));
                    // The write is complete only when the unit drains. The
                    // nearest `WAIT_MATRIX` after this instruction (there is one
                    // at the end of every product) is that point; a program
                    // without one keeps the instruction's own index.
                    let drain = ops[at..]
                        .iter()
                        .position(|(r, o)| *r == Core::Math && matches!(o, Op::WaitMatrix))
                        .map(|k| at + k)
                        .unwrap_or(at);
                    touched.push((reg, true, drain));
                }
                Op::Elw { reg, .. }
                | Op::Gapool { reg, .. }
                | Op::Gmpool { reg, .. }
                | Op::Mova2d { reg, .. }
                | Op::Movb2d { reg, .. } => touched.push((reg, true, at)),
                // `MOVD2B` reads `Dst` into `SrcB`.
                Op::Movd2b { reg, .. } => touched.push((reg, false, at)),
                // A section clear is one write of the whole region it names: every
                // slot of the bank (`CLR_ALL`) or of the active half
                // (`CLR_HALF`), not just the first slot the op carries. The
                // sections' producers and consumers are derived from these
                // accesses, so a clear that named one slot would leave the rest of
                // its section without a writer.
                Op::ZeroaccAll => {
                    for (reg, _) in self.dsts.iter() {
                        touched.push((reg, true, at));
                    }
                }
                Op::ZeroaccHalf { reg } => {
                    let half = u32::from(reg) / (u32::from(self.dst_slots()) / 2);
                    for (other, _) in self.dsts.iter() {
                        if u32::from(other) / (u32::from(self.dst_slots()) / 2) == half {
                            touched.push((other, true, at));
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
                        return Err(crate::status::internal_bug(
                            "reg_sync: a pack has no source register",
                        ));
                    };
                    touched.push((reg, false, at));
                }
                _ => {}
            }
            for (reg, write, at) in touched {
                let section = *section_of.get(&reg).ok_or_else(|| {
                    crate::status::internal_bug(format_args!(
                        "reg_sync: `Dst` {reg:?} is in no section"
                    ))
                })?;
                touches[section].push(Access {
                    at,
                    role: *role,
                    write,
                });
            }
        }
        if std::env::var_os("SKAM_DST_TRACE").is_some() {
            // One line per `Dst` section: a semaphore and a physical slot are per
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
                    eprint!(" {:?}[{}]{}", a.role, a.at, if a.write { "w" } else { "r" });
                }
                eprintln!();
            }
            eprintln!("reg_sync targets: unpack {unpack_target:?}, pack {pack_target:?}");
        }
        // The loop bodies. Every role emits a marker for every IR loop at the same
        // point in the program, so the n-th loop a role opens is the n-th loop every
        // other role opens: pairing the roles by that ordinal gives one region per
        // IR loop, spanning all three roles' body ops. (A symbolic bound puts the
        // role's RISC-V count computation between the markers, so the three markers
        // of one loop are not adjacent in the list.)
        let mut levels: Vec<(usize, usize)> = Vec::new();
        // Every compute role's own `Loop` marker per loop ordinal: the inward
        // Wrap repair re-emits a take just inside the consumer's marker, so it
        // needs the consumer's position, not the level's minimum over roles.
        let mut markers: Vec<[Option<usize>; 3]> = Vec::new();
        let mut stacks: Vec<Vec<usize>> = vec![Vec::new(); 3];
        let mut opened = [0usize; 3];
        for (at, (role, op)) in ops.iter().enumerate() {
            let Some(r) = compute_slot(*role) else {
                continue;
            };
            match op {
                Op::Loop { .. } | Op::LoopReg { .. } => {
                    let ordinal = opened[r];
                    opened[r] += 1;
                    stacks[r].push(ordinal);
                    if ordinal == levels.len() {
                        levels.push((at, 0));
                        markers.push([None; 3]);
                    } else {
                        levels[ordinal].0 = levels[ordinal].0.min(at);
                    }
                    markers[ordinal][r] = Some(at);
                }
                Op::EndLoop => {
                    let Some(ordinal) = stacks[r].pop() else {
                        return Err(crate::status::internal_bug(
                            "reg_sync: an end-of-loop has no open loop",
                        ));
                    };
                    levels[ordinal].1 = levels[ordinal].1.max(at);
                }
                _ => {}
            }
        }
        // One execution-count table for every edge this pass reasons about. Its
        // positions are global op indices; `exec[role][at]` is how many times
        // `role` runs the op at `at`, so a post and its take run the same number
        // of times exactly when those two products agree.
        let exec = exec_profile(&ops);
        // A level is runtime-bound when any role's marker for it is a `LoopReg`: the
        // ordinal pairing below makes the level one region, so the bound is shared.
        let runtime_level: Vec<bool> = markers
            .iter()
            .map(|markers| {
                markers
                    .iter()
                    .any(|marker| marker.is_some_and(|at| matches!(ops[at].1, Op::LoopReg { .. })))
            })
            .collect();
        // A semaphore whose two ends are in different bodies happens once for the
        // whole loop, not once per iteration: the take sits before the outermost
        // body that holds the reader but not the writer, and the post goes after
        // the innermost body that holds the writer but not the reader. Positions
        // are `insert` indices into `Kernel::ops`.
        //
        // tt-metal's hand-off is one guard and one token per section
        // (`wait_for_dest_available` then `unpack_to_dest_tile_done`,
        // `cunpack_common.h:967-977`; `math_unpack_to_dest_tile_ready`,
        // `cmath_common.h:256-260`), so the post and the take must run the same
        // number of times. The placement above counts a runtime-bound loop as one
        // trip (`exec_profile`), so it cannot see that a post *inside* a runtime
        // loop and a take *outside* it diverge after the first trip. The row's
        // Pack->Unpack `Dst` guard came out posting once per k block and taking
        // once per out block: the four-bit semaphore saturated and the launch
        // wedged past fifteen middle trips (`NOTES.md`, the benchmark-row entry).
        //
        // When the two ends sit at different runtime-loop depths the post is
        // hoisted out of the runtime loops (innermost first) until it matches the
        // take, and is not emitted if no body yields a matching count: an
        // unbalanced counting semaphore lets one trip spend another trip's token.
        let hoist_end = |writer: usize, reader: usize| -> usize {
            let mut bodies: Vec<(usize, usize)> = levels
                .iter()
                .filter(|(start, end)| *start < writer && writer < *end)
                .copied()
                .collect();
            bodies.sort_by(|a, b| b.0.cmp(&a.0));
            match bodies
                .into_iter()
                .find(|(start, end)| !(*start < reader && reader < *end))
            {
                Some((_, end)) => end + 1,
                None => writer + 1,
            }
        };
        let hoist_begin = |writer: usize, reader: usize| -> usize {
            let mut bodies: Vec<(usize, usize)> = levels
                .iter()
                .filter(|(start, end)| *start < reader && reader < *end)
                .copied()
                .collect();
            // Outermost first: the take must run as often as the post. The
            // innermost body runs once per enclosing trip instead, which left the
            // nested M-row gather's mask take running once per token against one
            // post for the whole program (Math waited on sem0 with the unpacker
            // already finished). When the writer is inside an enclosing body,
            // every body above it holds the writer too and is filtered out, so the
            // outermost remaining body is still the one nested directly in the
            // writer's body -- the once-per-semaphore placement it always had.
            bodies.sort_by(|a, b| a.0.cmp(&b.0));
            match bodies
                .into_iter()
                .find(|(start, end)| !(*start < writer && writer < *end))
            {
                Some((start, _)) => start,
                None => reader,
            }
        };
        // How many runtime-bound loops enclose a position. A body spans
        // `(start, end]`: `start` is the `Loop` op, so a position at `start` is
        // before the body and `start + 1` is inside it.
        let runtime_depth = |at: usize| -> usize {
            levels
                .iter()
                .enumerate()
                .filter(|(ordinal, (start, end))| {
                    runtime_level[*ordinal] && *start < at && at <= *end
                })
                .count()
        };
        // The post that runs as often as `take`: the placement above, or the
        // nearest body end (innermost out) whose runtime-loop depth and count
        // product match. `None` means the ends cannot be balanced.
        let place_post = |writer: usize,
                          reader: usize,
                          take: usize,
                          producer: Core,
                          consumer: Core|
         -> Option<usize> {
            let innermost = hoist_end(writer, reader);
            if runtime_depth(innermost) == runtime_depth(take)
                && exec[&producer][innermost] == exec[&consumer][take]
            {
                return Some(innermost);
            }
            let want_depth = runtime_depth(take);
            let want_count = exec[&consumer][take];
            let mut bodies: Vec<(usize, usize)> = levels
                .iter()
                .filter(|(start, end)| *start < writer && writer < *end)
                .copied()
                .collect();
            bodies.sort_by(|a, b| b.0.cmp(&a.0));
            bodies
                .into_iter()
                .map(|(_, end)| end + 1)
                .chain(std::iter::once(writer + 1))
                .find(|at| runtime_depth(*at) == want_depth && exec[&producer][*at] == want_count)
        };
        // The innermost body containing `at`.
        let scope = |at: usize| -> Option<(usize, usize)> {
            levels
                .iter()
                .filter(|(start, end)| *start < at && at < *end)
                .max_by_key(|(start, _)| *start)
                .copied()
        };
        // Edges are keyed by role pair and kind alone: see `Edge::stream`. Every
        // section of every body of one pair is the same counting semaphore.
        let stream_of = |_at: usize| -> u8 { 0 };
        // A semaphore names the ordered edge it carries; the semaphore index is assigned
        // once all edges are known. A data semaphore counts its posts, because the
        // consumer's take count must match them (see below); a reuse or deadlock semaphore
        // is one post and one take, in role order, and its take waits for the post
        // of its own slot (see below).
        let mut data: Vec<(Edge, usize, usize, usize)> = Vec::new();
        // `(edge, post position, take position)`: a post after the slot's last
        // reader and the take before the same slot's next writer.
        let mut semaphores: Vec<(Edge, usize, usize)> = Vec::new();
        for events in &touches {
            // One epoch per write: the data an epoch publishes is what the reads
            // that follow it (before the next write) consume. Every reader is
            // recorded, including one on the writer's own thread: the reuse semaphore
            // below must see a math read of a slot the math thread itself last
            // wrote (the in-place `transpose` writes its `Dst` back on the math
            // thread), or the next unpacker write overwrites the slot while that
            // read is still in flight. Only the data semaphore needs the reader on a
            // different thread.
            let mut epochs: Vec<((Core, usize), Vec<(Core, usize, usize)>)> = Vec::new();
            for &Access { at, role, write } in events {
                if write {
                    epochs.push(((role, at), Vec::new()));
                } else if let Some((_, readers)) = epochs.last_mut() {
                    match readers.iter_mut().find(|r| r.0 == role) {
                        Some(r) => r.2 = at,
                        None => readers.push((role, at, at)),
                    }
                }
            }
            for (n, ((writer, write_at), readers)) in epochs.iter().enumerate() {
                for &(reader, first, _) in readers {
                    if reader == *writer {
                        // A read on the writer's own thread is ordered by that
                        // stream and needs no semaphore.
                        continue;
                    }
                    let take = hoist_begin(*write_at, first);
                    if let Some(post) = place_post(*write_at, first, take, *writer, reader) {
                        data.push((
                            Edge {
                                producer: *writer,
                                consumer: reader,
                                kind: EdgeKind::Semaphore,
                                stream: stream_of(post),
                            },
                            post,
                            take,
                            *write_at,
                        ));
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
                if let Some(((next_writer, next_write), _)) = epochs.get(n + 1) {
                    for &(reader, _, last) in readers {
                        if reader == *next_writer {
                            continue;
                        }
                        let edge = Edge {
                            producer: reader,
                            consumer: *next_writer,
                            kind: EdgeKind::Semaphore,
                            stream: stream_of(*next_write),
                        };
                        if scope(last) == scope(*next_write) {
                            semaphores.push((edge, last + 1, *next_write));
                        } else {
                            // A cross-body epoch: the reader is inside a loop
                            // and the next writer follows it. Emit the edge only
                            // when the post and the take run the same number of
                            // times; an unequal pair leaves a counting semaphore
                            // unbalanced, and one take can spend another trip's
                            // token. The ring's epilogue writer is at the top
                            // level, so both run once.
                            let take = hoist_begin(last, *next_write);
                            if let Some(post) =
                                place_post(last, *next_write, take, reader, *next_writer)
                            {
                                semaphores.push((edge, post, take));
                            }
                        }
                    }
                }
            }
            // A body runs its accesses `count` times, so the previous iteration's
            // content is still being read when the first write of the next one
            // starts. The reader that releases the slot is the body's last reader,
            // and the write that overwrites it is the body's first write.
            for (start, end) in &levels {
                let in_body = |a: &Access| *start < a.at && a.at < *end;
                let first_write = events.iter().find(|a| in_body(a) && a.write);
                let last_read = events.iter().rev().find(|a| in_body(a) && !a.write);
                let (Some(w), Some(r)) = (first_write, last_read) else {
                    continue;
                };
                if w.role == r.role {
                    continue;
                }
                let edge = Edge {
                    producer: r.role,
                    consumer: w.role,
                    kind: EdgeKind::Wrap,
                    stream: stream_of(w.at),
                };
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
                // `Loop` marker for that body plus one is the first position in
                // the consumer's stream that runs once per trip. Re-emitting the
                // take there pairs the counts trip by trip: with the one semaphore
                // credit the edge starts with, the k-th take consumes the (k-1)-th
                // post, so each trip's first write waits for the previous trip's
                // last drain -- the packed-section semaphore, one trip at a time.
                // The take sits before the trip's first write, never after it: a
                // take is a wait before the consumer's next access, and at the
                // tail it would trail the writes it paces. A take with no such
                // body, or with no marker of its own (no `Dst` access lands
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
                let take_count = exec[&w.role][take];
                let post_count = exec[&r.role][post];

                if take_count != post_count {
                    let nests = |at: usize| -> Vec<(usize, usize)> {
                        levels
                            .iter()
                            .filter(|(start, end)| *start < at && at <= *end)
                            .copied()
                            .collect()
                    };
                    return Err(crate::status::internal_bug(format_args!(
                        "reg_sync: a Wrap take runs {take_count} time(s) at {take} and its post runs {post_count} time(s) at {post}, so their counts differ and the semaphore cannot balance; the take's loops are {:?} and the post's are {:?} ({edge:?}, read at {}, write at {})",
                        nests(take),
                        nests(post),
                        r.at,
                        w.at
                    )));
                }
                semaphores.push((edge, r.at + 1, take));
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
        semaphores.retain(|(edge, _, take)| paired.insert((*edge, *take)));
        // Math and Pack already carry tt-metal's section protocol in the IR:
        // `MathLock`/`MathUnlock`/`PackLock`/`PackRelease` are
        // `tile_regs_acquire`/`commit`/`wait`/`release` on the one
        // `SEM_MATH_PACK` token (`lower.rs`, `LOCK_SEMS`), and the intermed0
        // partials ride their cb's credits. The counting edges derived from the
        // slot reuse between those two roles are the same handshake counted a
        // second time: the section's data token and the wrap token. With them the
        // pack took the data token only in one of the two pack branches, so the
        // count grew by one per block and stopped the math thread at its guard on
        // any launch long enough to reach the cap. Drop them and keep the lock.
        let math_pack = |edge: &Edge| {
            matches!(
                (edge.producer, edge.consumer),
                (Core::Math, Core::Pack) | (Core::Pack, Core::Math)
            )
        };
        data.retain(|(edge, _, _, _)| !math_pack(edge));
        semaphores.retain(|(edge, _, _)| !math_pack(edge));
        // Edges are keyed by role pair and kind alone (see `Edge::stream`), which
        // is metalium-rs's channel: a counting semaphore per pair whose credits are
        // the sections in flight (`crates/tt-kernels/src/channel.rs:1-30`, and
        // `DstPlan::HALF`'s `free = 2` at `tile_op/dst.rs:44-48`). Keying by loop
        // body multiplied one program's edges by its body count and refused a
        // fold-and-scale norm for want of semaphores the hardware does not need.
        // The `Math`<->`Pack` pair is not among them: that pair's order is the
        // `Dst` section lock the IR already carries, dropped just above.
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
        // is what paces the reuse. The interleaving to keep in mind is math writing
        // section `n+1` while the packer still reads section `n`: the `SemWaitFree`
        // on the next `MathLock` (the one-token `SEM_MATH_PACK`) holds math at the
        // section boundary until the packer's release, and the unpacker's write of
        // section `n+1` waits on the wrap take that math's read of section `n`
        // posts. A body with more live sections than `Dst` slots is refused in
        // allocation instead.
        let mut reuse: Vec<(Edge, usize, u8)> = Vec::new();
        for &(edge, post, _) in &semaphores {
            if edge.kind != EdgeKind::Wrap {
                continue;
            }
            match reuse.iter_mut().find(|(e, _, _)| *e == edge) {
                Some(count) => count.2 = count.2.saturating_add(1),
                None => reuse.push((edge, post, 1)),
            }
        }
        if data.is_empty() && semaphores.is_empty() {
            return Ok(());
        }
        let mut edges: Vec<Edge> = Vec::new();
        for &(edge, _, _, _) in &data {
            if !edges.contains(&edge) {
                edges.push(edge);
            }
        }
        for &(edge, _, _) in &semaphores {
            if !edges.contains(&edge) {
                edges.push(edge);
            }
        }
        edges.sort_unstable();
        // The IR-level `Dst` locks keep `SEM_MATH_PACK` for the whole-section
        // semaphore (`lower::LOCK_SEMS`), so no semaphore may be laid over it.
        let reserved = crate::passes::lower::LOCK_SEMS;
        let mut free: Vec<u8> = Vec::new();
        for candidate in 0..tt_isa::arch::blackhole::sync::Semaphore::COUNT as u8 {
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
        let (l1_semaphore_edges, carries) =
            select_l1_semaphore(&edges, &semaphores, &data, free.len(), &post_at, &take_at)?;
        if excess > 0 && self.l1_sem_base == 0 {
            return Err(crate::status::internal_bug(
                "reg_sync: an edge needs the L1 l1_semaphore, but the arena never placed its words",
            ));
        }
        let sync_edges: Vec<Edge> = edges
            .iter()
            .copied()
            .filter(|edge| !l1_semaphore_edges.contains(edge))
            .collect();
        let l1_at = |index: u8| self.l1_sem_base + u32::from(index) * 4;
        // The word each carried semaphore entry and each carried data entry owns, by
        // position in `semaphores`/`data`; `None` rides the Sync Unit.
        let mut semaphore_word: Vec<Option<u8>> = vec![None; semaphores.len()];
        let mut data_word: Vec<Option<u8>> = vec![None; data.len()];
        {
            let at_word = |edge: Edge, post: usize, take: usize| -> u8 {
                carries
                    .iter()
                    .position(|&(e, p, t)| e == edge && p == post && t == take)
                    .map(|i| i as u8)
                    .expect("a carried semaphore owns a l1_semaphore word")
            };
            for (i, &(edge, post, take)) in semaphores.iter().enumerate() {
                if l1_semaphore_edges.contains(&edge) {
                    semaphore_word[i] = Some(at_word(edge, post_at(post), take_at(take)));
                }
            }
            for (i, &(edge, post, take, _)) in data.iter().enumerate() {
                if l1_semaphore_edges.contains(&edge) {
                    data_word[i] = Some(at_word(edge, post_at(post), take_at(take)));
                }
            }
        }
        if std::env::var("SKAM_EDGES").is_ok() {
            for (i, e) in sync_edges.iter().enumerate() {
                eprintln!("SKAM_EDGES sem{} = {e:?}", free[i]);
            }
            for (i, &(e, _, _)) in carries.iter().enumerate() {
                eprintln!("SKAM_EDGES l1{i} at {:#x} = {e:?}", l1_at(i as u8));
            }
            for (edge, post, take) in &semaphores {
                eprintln!("SKAM_EDGES semaphore {edge:?} post@{post} take@{take}");
            }
            for (edge, post, take, epoch) in &data {
                eprintln!("SKAM_EDGES data {edge:?} post@{post} take@{take} epoch@{epoch}");
            }
        }
        let sem = |edge: Edge| -> Result<u8, ttStatus> {
            match sync_edges.iter().position(|e| *e == edge) {
                Some(index) => Ok(free[index]),
                None => Err(crate::status::internal_bug(
                    "reg_sync: a semaphore's edge is not in the edge set",
                )),
            }
        };
        // The machine-IR ops one Sync Unit post of `edge` runs, in program order.
        // The guard comes first so the post cannot fill a counter the consumer
        // has not taken.
        let sync_post_ops = |edge: Edge| -> Result<Vec<Op>, ttStatus> {
            Ok(vec![
                Op::SemWaitFree { sem: sem(edge)? },
                Op::SemPost { sem: sem(edge)? },
            ])
        };
        // One Sync Unit take. `SemWait` is a wait and a `SEMGET`, and it sits where
        // `SemWait` sat, before the consumer's next access.
        let sync_take_op = |edge: Edge| -> Result<Op, ttStatus> {
            Ok(Op::SemWait {
                sem: sem(edge)?,
                before: 0,
            })
        };
        // One l1_semaphore word's post: the guard first, as above; the `TensixSync`
        // orders the producer's engine work before the flag the consumer polls.
        let l1_post_ops =
            |at: u32| -> Vec<Op> { vec![Op::L1WaitFree { at }, Op::TensixSync, Op::L1Post { at }] };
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
        let mut rank: Vec<(usize, Option<(usize, usize)>, usize)> = Vec::new();
        // Ranked by *distinct* posting position, because the posts below collapse
        // two posts at one position into one publish (the token carries no
        // identity). Ranking every post while publishing one per position gave a
        // take three more waits per accumulator section than there were tokens,
        // and the Sync Unit's four-bit count then stalled the producer once enough
        // output blocks had gone by -- a hang the simulator, whose `SEMPOST` into a
        // full semaphore is only verified, never shows.
        let mut counted: Vec<(Edge, Option<(usize, usize)>, usize, usize)> = Vec::new();
        let mut data_posts: Vec<&(Edge, usize, usize, usize)> = data.iter().collect();
        data_posts.sort_by_key(|(_, post, _, _)| *post);
        for (edge, post, _, epoch) in &data_posts {
            let at = scope(*post);
            let where_ = post_at(*post);
            let n = match counted
                .iter()
                .find(|(e, s, p, _)| e == edge && *s == at && *p == where_)
            {
                Some(k) => k.3,
                None => {
                    let n = counted
                        .iter()
                        .filter(|(e, s, _, _)| e == edge && *s == at)
                        .count()
                        + 1;
                    counted.push((*edge, at, where_, n));
                    n
                }
            };
            rank.push((*epoch, at, n));
        }
        let mut taken: Vec<(Edge, Option<(usize, usize)>, usize)> = Vec::new();
        let mut data_order: Vec<usize> = (0..data.len()).collect();
        data_order.sort_by_key(|i| data[*i].2);
        let mut inserts: Vec<(usize, (Core, Op))> = Vec::new();
        for &di in &data_order {
            let (edge, post, take, epoch) = data[di];
            // A carried semaphore owns its word: one wait on the word of the take's
            // own post. Posts on the edge run in the producer's stream order and
            // earlier takes already waited on earlier words, so one wait covers
            // the batched rank the Sync Unit would count.
            if let Some(word) = data_word[di] {
                inserts.push((take_at(take), (edge.consumer, l1_take_op(l1_at(word)))));
                continue;
            }
            let at = scope(take);
            let hops = post == epoch + 1 && scope(epoch) == at;
            let need = if hops {
                rank.iter()
                    .find(|(e, s, _)| e == &epoch && *s == at)
                    .map(|(_, _, n)| *n)
                    .unwrap_or(1)
            } else {
                1
            };
            let seen = match taken.iter().position(|(e, s, _)| e == &edge && *s == at) {
                Some(i) => &mut taken[i].2,
                None => {
                    taken.push((edge, at, 0));
                    let i = taken.len() - 1;
                    &mut taken[i].2
                }
            };
            for _ in *seen..need {
                inserts.push((take_at(take), (edge.consumer, sync_take_op(edge)?)));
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
        post_order.sort_by_key(|i| semaphores[*i].1);
        let mut paced_counts: Vec<(Edge, Option<(usize, usize)>, usize)> = Vec::new();
        for &i in &post_order {
            let (edge, post, _) = semaphores[i];
            let at = scope(post);
            post_rank[i] = match paced_counts
                .iter()
                .position(|(e, s, _)| *e == edge && *s == at)
            {
                Some(k) => {
                    paced_counts[k].2 += 1;
                    paced_counts[k].2
                }
                None => {
                    paced_counts.push((edge, at, 1));
                    1
                }
            };
        }
        let mut take_order: Vec<usize> = (0..semaphores.len()).collect();
        take_order.sort_by_key(|i| semaphores[*i].2);
        let mut paced_seen: Vec<(Edge, Option<(usize, usize)>, usize)> = Vec::new();
        for &i in &take_order {
            let (edge, _, take) = semaphores[i];
            if let Some(word) = semaphore_word[i] {
                inserts.push((take_at(take), (edge.consumer, l1_take_op(l1_at(word)))));
                continue;
            }
            let at = scope(take);
            let need = post_rank[i];
            let seen = match paced_seen
                .iter()
                .position(|(e, s, _)| *e == edge && *s == at)
            {
                Some(k) => &mut paced_seen[k].2,
                None => {
                    paced_seen.push((edge, at, 0));
                    let k = paced_seen.len() - 1;
                    &mut paced_seen[k].2
                }
            };
            for _ in *seen..need {
                inserts.push((take_at(take), (edge.consumer, sync_take_op(edge)?)));
            }
            *seen = (*seen).max(need);
        }
        for (i, &(edge, at, _)) in semaphores.iter().enumerate() {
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
            let at = conditional_ends
                .iter()
                .filter(|(start, end, role)| *role == edge.producer && *start < at && at <= *end)
                .map(|(_, end, _)| end + 1)
                .max()
                .unwrap_or(at);
            let at = match ops.get(at) {
                Some((role, Op::SemPost { sem }))
                    if *role == edge.producer && reserved.iter().any(|(s, _)| s == sem) =>
                {
                    at + 1
                }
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
            // the `PACR`s read `Dst` asynchronously, so a release posted right
            // after `packrows` lets the next unpacker write the slot the packer is
            // still reading. `WaitPacker` is inserted by this pass (the release is
            // a `Op` it mints); the Blackhole pack path encodes it, a Quasar
            // kernel has no such op, so the gate is the target.
            // Datum: `a_pack_written_rmw_ring_returns_each_page` page 0 came back
            // as page 3's raw value (the unpack item3's write landed inside the
            // pack engine's read of dst5, math item3's result landed after it).
            if edge.producer == Core::Pack && self.target == crate::kernel::Target::Blackhole {
                post.insert(0, Op::WaitPacker);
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
        let mut posted: Vec<(Edge, Option<(usize, usize)>, usize)> = Vec::new();
        for (di, (edge, post, _, _)) in data.iter().enumerate() {
            let at = post_at(*post);
            let at = match ops.get(at) {
                Some((role, Op::SemPost { sem }))
                    if *role == edge.producer && reserved.iter().any(|(s, _)| s == sem) =>
                {
                    at + 1
                }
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
            if posted.contains(&(*edge, scope(*post), at)) {
                continue;
            }
            posted.push((*edge, scope(*post), at));
            for op in sync_post_ops(*edge)?.into_iter().rev() {
                inserts.push((at, (edge.producer, op)));
            }
        }
        // Apply from the back, so the earlier positions stay valid.
        inserts.sort_by(|a, b| b.0.cmp(&a.0));
        for (at, op) in inserts {
            ops.insert(at, op);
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
                let takes: Vec<usize> = semaphores
                    .iter()
                    .filter(|(e, _, _)| e == edge)
                    .map(|(_, _, take)| *take)
                    .collect();
                wrap_preseed(&takes, &levels)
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
            if std::env::var("SKAM_EDGES").is_ok() {
                eprintln!("SKAM_EDGES init sem{sem} = {value} {edge:?}");
            }
            inits.push((
                Core::Unpack,
                Op::Semset {
                    sem,
                    value: value as u8,
                },
            ));
        }
        self.sems = inits
            .iter()
            .filter_map(|(_, op)| match *op {
                Op::Semset { sem, value } => Some((sem, value)),
                _ => None,
            })
            .collect();
        self.l1_sem_count = u8::try_from(carries.len()).map_err(|_| {
            crate::status::internal_bug("reg_sync: more L1-semaphore words than a u8 can name")
        })?;
        // A carried semaphore whose take sits before its post releases the epoch
        // before the body's first write, so that word must start with one token;
        // otherwise the first take would wait for a post that is itself gated on
        // the write it is about to perform. The mask edge (`Math -> Unpack`) is
        // that shape: the unpacker's take sits before the block's mask write, and
        // the math's post after its read of the previous mask.
        self.l1_sem_init = carries
            .iter()
            .map(|(_, post, take)| u8::from(*take < *post))
            .collect();
        self.set_ops(inits.into_iter().chain(ops).collect());
        Ok(())
    }
}

/// Replace `Mul`/`Div`/`Rem` by a constant power of two with a shift or a mask.
///
/// tt-metal's compiled Triton/LLK stream has no divide in it: the page index
/// arithmetic the KernelSpec lowerers generate (`index / rows_per_page`,
/// `index % rows_per_page`, `row % 32 / 16`) is folded by the C++ compiler into
/// `srl`, `andi` and `slli` (`cc1plus -O3`, and the cached `trisc0.elf` shows
/// `srl`/`andi`, never `div`). Our lowering emits `Li C` + `Div`/`Rem` because
/// the divisor is a value, not a literal, so the same fold belongs here, in one
/// place, over every site the movers and the unpacker share. The rewrite keeps
/// the instruction count (two ops in, two ops out) and the same registers, so
/// liveness and the pool are untouched; it only makes the second op a
/// single-cycle shift or bitwise-and instead of the core's ~20-cycle divide.
impl Kernel {
    pub fn strength_reduce(&mut self) {
        for i in 1..self.len() {
            let Op::Li { reg, value } = self.op_at(i - 1) else {
                continue;
            };
            let Op::IArith { op, d, a, b } = self.op_at(i) else {
                continue;
            };
            if b != reg {
                continue;
            }
            let (new_op, new_value) = match op {
                IOp::Mul => (IOp::Sll, value.trailing_zeros()),
                IOp::Div => (IOp::Srl, value.trailing_zeros()),
                IOp::Rem => (IOp::And, value.wrapping_sub(1)),
                _ => continue,
            };
            if !value.is_power_of_two() {
                continue;
            }
            let core = self.core_at(i);
            self.set_op_at(
                i - 1,
                Op::Li {
                    reg,
                    value: new_value,
                },
            );
            self.set_op_at(
                i,
                Op::IArith {
                    op: new_op,
                    d,
                    a,
                    b,
                },
            );
            let _ = core;
        }
    }
}

/// Give each unpack tile its own config context, tt-metal's double buffer.
///
/// tt-metal writes **both** operands' base addresses into the current context
/// (`_llk_unpack_configure_addresses_(address_b, address_a, cfg)`,
/// `llk_unpack_AB_matmul.h:379`), issues the tile's `UNPACR` + MOP, and only
/// then flips the context (`switch_config_context`, `cunpack_common.h:163-181`).
/// The two base words are `THCON_SEC{n}_REG3_Base_address` and
/// `..._Base_cntx1_address`, and the `UNPACR` reads the second when its `Set
/// OvrdThreadId` operand (this IR's `multi_context_mode`) is set and the
/// thread's `UNPACK_MISC_CFG_CfgContextOffset` is 1 (ttsim
/// `tensix.cpp:2798-2803, 2893-2897`).
///
/// A tile in the lowering's stream is the pair of base writes whose unpackers
/// differ — A (unpacker 1) then B (unpacker 0) — so the pass groups exactly
/// that pair, writes both into the same context, and switches once at the group
/// head. The pin's drain moves with it: one full `WaitUnpacker` per tile (both
/// units) replaces the per-page drains, because the switch must not overtake
/// the tile's `UNPACR`s. That is tt-metal's per-tile `wait_for_next_context`,
/// expressed with the one wait this ISA/IR has.
///
/// [`crate::encode`] programs both contexts of the unpack config words, so the
/// format a tile's `UNPACR` reads is present whichever context it lands in.
impl Kernel {
    pub fn unpack_context(&mut self) {
        use tt_isa::arch::blackhole::backend::{block, cond};
        use tt_isa::cfg::blackhole::thcon;
        if self.target != Target::Blackhole {
            return;
        }
        let bases = [
            thcon::THCON_SEC0_REG3_Base_address.addr32(),
            thcon::THCON_SEC1_REG3_Base_address.addr32(),
        ];
        let cfg_base = <tt_isa::arch::blackhole::Blackhole as tt_isa::arch::Arch>::TENSIX_CFG_BASE;
        // (region start, identity op, region end, cfg word, stored?)
        let mut writes: Vec<(usize, usize, usize, u16, bool, Core)> = Vec::new();
        let mut region_start = 0usize;
        // A base write is one of the lowering's two forms for the unpack role: the
        // scalar store the two-operand matmul path uses (`Li` of the `Config`
        // word's byte address, `Sw` into it — tt-metal's `cfg[...] = address`,
        // `_llk_unpack_configure_addresses_`, `llk_unpack_common.h:366-376`), and
        // the staged `SETDMAREG`/`WRCFG` form the single-base paths use. Both are
        // collected, in stream order, so the context sequence covers either.
        let word_of = |op: &Op| -> Option<u16> {
            let Op::Li { value, .. } = *op else {
                return None;
            };
            let at = u64::from(value).checked_sub(cfg_base)?;
            if at % 4 != 0 {
                return None;
            }
            let cfg = u16::try_from(at / 4).ok()?;
            bases.contains(&cfg).then_some(cfg)
        };
        for k in 3..self.len() {
            if let Op::Sw { base, at: 0, .. } = self.op_at(k) {
                let Op::Li { reg, .. } = self.op_at(k - 1) else {
                    continue;
                };
                if reg != base {
                    continue;
                }
                let Some(cfg) = word_of(&self.op_at(k - 1)) else {
                    continue;
                };
                let end = match self.entry_at(k + 1).map(|e| e.1) {
                    Some(Op::Stallwait { block: b, cond: c })
                        if b == block::UNPACKER && c == 1 << 10 =>
                    {
                        k + 2
                    }
                    _ => k + 1,
                };
                writes.push((region_start, k - 1, end, cfg, true, self.core_at(k - 1)));
                region_start = end;
                continue;
            }
            let (Op::Wrcfg { input, cfg }, true) = (
                self.op_at(k),
                matches!(self.entry_at(k + 1).map(|e| e.1), Some(Op::Nop)),
            ) else {
                continue;
            };
            if input != crate::passes::encode::BASE_GPR as u8 || !bases.contains(&cfg) {
                continue;
            }
            let staged = matches!(
                self.entry_at(k - 3).map(|e| e.1),
                Some(Op::SetDmaReg { high: false, .. })
            ) && matches!(
                self.entry_at(k - 2).map(|e| e.1),
                Some(Op::SetDmaReg { high: true, .. })
            ) && matches!(
                self.entry_at(k - 1).map(|e| e.1),
                Some(Op::Stallwait { block: b, cond: c })
                    if b == block::CONFIG && c == cond::SCALAR_OUTSTANDING
            );
            if !staged {
                continue;
            }
            let end = match self.entry_at(k + 2).map(|e| e.1) {
                Some(Op::Stallwait { block: b, cond: c })
                    if b == block::UNPACKER | block::CONFIG && c == cond::CONFIG_BUSY =>
                {
                    k + 3
                }
                _ => k + 2,
            };
            writes.push((region_start, k, end, cfg, false, self.core_at(k)));
            region_start = end;
        }
        let Some(&(_, _, _, _, _, _)) = writes.first() else {
            return;
        };
        let mut out: Vec<(Core, Op)> = Vec::with_capacity(self.len() + writes.len());
        let mut context = 0u16;
        let mut cursor = 0usize;
        let address_op = |op: &Op| matches!(op, Op::Lw { .. } | Op::Li { .. } | Op::IArith { .. });
        let mut previous: Option<(u16, usize)> = None;
        for &(_, identity, end, cfg, stored, core) in writes.iter() {
            let previous_end = previous.map_or(0, |(_, end)| end);
            let mut build_start = if stored { identity } else { identity - 3 };
            while build_start > previous_end && address_op(&self.op_at(build_start - 1)) {
                build_start -= 1;
            }
            // A *tile* is the pair of base writes whose unpackers differ: A on
            // unpacker 1 then B on unpacker 0, both into the context current when
            // the call starts (the doc above). The context flips at the head of a
            // tile — a unit-1 write that follows a unit-0 write — and nowhere
            // else. A body whose two operands both go to unpacker 0 (the SFPU
            // path's x then c) is not a tile: flipping between them filled the
            // next trip's first write with the context the previous trip's second
            // write owned, so every trip after the first unpacked c's base for x
            // (`NOTES.md`, "the x unpack reads the c config context").
            let new_tile = previous.is_some_and(|(previous_cfg, previous_end)| {
                build_start == previous_end && previous_cfg == bases[0] && cfg == bases[1]
            });
            if new_tile {
                context ^= 1;
            }
            // tt-metal's `switch_config_context` is the call's **last** statement,
            // after `t6_semaphore_get` (`llk_unpack_AB_matmul.h:421-427`): the
            // switch lands immediately after the previous call's `SEMGET`, never
            // at the head of this one's address build. It is an op of the same
            // core as the base write, because that call's `SEMGET` is in that
            // core's stream.
            let switch_at = (previous_end..build_start)
                .rev()
                .find(|&i| matches!(self.op_at(i), Op::SemGet { .. }))
                .map_or(build_start, |i| i + 1);
            while cursor < end {
                // The first call needs no switch: the kernel startup leaves
                // context 0 selected (`SETC16 41,0`, the reference's word 6), and
                // tt-metal's `switch_config_context` only ever runs at the end of
                // a call.
                if new_tile && cursor == switch_at {
                    out.push((
                        core,
                        Op::ThreadWord {
                            addr:
                                tt_isa::cfg::blackhole::thread::UNPACK_MISC_CFG_CfgContextOffset_0
                                    .addr32(),
                            value: if context == 0 { 0x0000 } else { 0x0101 },
                        },
                    ));
                }
                let (core, op) = (self.core_at(cursor), self.op_at(cursor));
                let op = if cursor == identity {
                    if stored {
                        match op {
                            Op::Li { reg, value } => Op::Li {
                                reg,
                                value: value + 4 * u32::from(context),
                            },
                            other => other,
                        }
                    } else {
                        Op::Wrcfg {
                            input: crate::passes::encode::BASE_GPR as u8,
                            cfg: cfg + context,
                        }
                    }
                } else {
                    op
                };
                out.push((core, op));
                cursor += 1;
            }
            previous = Some((cfg, end));
        }
        out.extend(self.tail_from(cursor));
        let mut writing = 0u16;
        for (_, op) in out.iter_mut() {
            match *op {
                Op::Li { value, .. } => {
                    if let Some(at) = u64::from(value).checked_sub(cfg_base) {
                        if at % 4 == 0 {
                            if let Ok(cfg) = u16::try_from(at / 4) {
                                if cfg == bases[0] || cfg == bases[0] + 1 {
                                    writing = cfg - bases[0];
                                }
                            }
                        }
                    }
                }
                Op::Wrcfg { cfg, .. } => {
                    if cfg == bases[0] || cfg == bases[0] + 1 {
                        writing = cfg - bases[0];
                    }
                }
                Op::Mop {
                    template: 0,
                    ref mut mask_lo,
                    ..
                } => {
                    *mask_lo = if writing == 0 { 0 } else { 0xff };
                }
                _ => {}
            }
        }
        self.set_ops(out);
    }
}

/// Collapse every run of identical consecutive row triples into one body plus a
/// [`Op::Repeat`].
///
/// A triple is fused with the next when the instructions are identical and both
/// `Dst` rows advance by exactly one, so the body is the row-0 form and the
/// repeat walks the rest.
impl Kernel {
    pub fn fuse(&mut self) {
        let entries: Vec<(Core, Op)> = self.snapshot();
        let mut fused: Vec<(Core, Op)> = Vec::with_capacity(entries.len());
        // The semaphore inits are not instructions and have no stream; they stay at
        // the front, which is where `reg_sync` put them.
        fused.extend(
            entries
                .iter()
                .filter(|(_, op)| matches!(op, Op::Semset { .. }))
                .copied(),
        );
        // The movers' segments are not row bodies: they stay as they are, on their
        // own two cores.
        for role in [Core::Reader, Core::Writer] {
            fused.extend(entries.iter().filter(|(core, _)| *core == role).copied());
        }
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            let ops: Vec<Op> = entries
                .iter()
                .filter(|(core, op)| *core == role && !matches!(op, Op::Semset { .. }))
                .map(|(_, op)| *op)
                .collect();
            let mut out: Vec<Op> = Vec::with_capacity(ops.len());
            let mut i = 0usize;
            while i < ops.len() {
                // A body the allocator already fused is one unit: its ops must not
                // be wrapped in a second `Repeat` (the row deltas would compound).
                if let Op::Repeat { len, .. } = ops[i] {
                    let end = (i + 1 + len as usize).min(ops.len());
                    out.extend_from_slice(&ops[i..end]);
                    i = end;
                    continue;
                }
                let Some(body) = triple(&ops, i) else {
                    out.push(ops[i]);
                    i += 1;
                    continue;
                };
                let mut count = 1u16;
                let mut next = i + 3;
                let mut prev = body;
                while let Some(following) = triple(&ops, next) {
                    if !same_shifted(&prev, &following) {
                        break;
                    }
                    prev = following;
                    count += 1;
                    next += 3;
                }
                if count > 1 {
                    out.push(Op::Repeat { len: 3, count });
                }
                out.extend_from_slice(&ops[i..i + 3]);
                i = next;
            }
            for op in out {
                fused.push((role, op));
            }
        }
        self.set_ops(fused);
    }
}

/// The three ops at `at` if they are a lane-register row body.
fn triple(ops: &[Op], at: usize) -> Option<[Op; 3]> {
    let [a, b, c] = [*ops.get(at)?, *ops.get(at + 1)?, *ops.get(at + 2)?];
    match (a, b, c) {
        (Op::Sfpload { .. }, Op::UnarySfp { .. } | Op::BinarySfp { .. }, Op::Sfpstore { .. }) => {
            Some([a, b, c])
        }
        _ => None,
    }
}

/// Is `following` `body` with both `Dst` addresses two rows further on, and the
/// lane op itself identical?
fn same_shifted(body: &[Op; 3], following: &[Op; 3]) -> bool {
    match (body, following) {
        (
            [
                Op::Sfpload {
                    lreg: la,
                    reg: ra,
                    at: aa,
                    dtype: ia,
                },
                op_a,
                Op::Sfpstore {
                    lreg: sa,
                    reg: sra,
                    at: saa,
                    dtype: isa,
                },
            ],
            [
                Op::Sfpload {
                    lreg: lb,
                    reg: rb,
                    at: ab,
                    dtype: ib,
                },
                op_b,
                Op::Sfpstore {
                    lreg: sb,
                    reg: srb,
                    at: sab,
                    dtype: isb,
                },
            ],
        ) => {
            la == lb
                && ra == rb
                && ia == ib
                && *ab == *aa + 2
                && op_a == op_b
                && sa == sb
                && sra == srb
                && isa == isb
                && *sab == *saa + 2
        }
        _ => false,
    }
}

/// Check every machine-IR invariant. A kernel that fails this must not be
/// encoded.
pub fn verify(m: &Kernel) -> Result<(), ttStatus> {
    // The semaphore table: every index a stream names must be initialised, and
    // every init names a semaphore the Sync Unit has.
    let sems = m.sems.clone();
    if m.l1_sem_init.len() != usize::from(m.l1_sem_count)
        || m.l1_sem_init.iter().any(|value| *value > 1)
    {
        eprintln!(
            "libskamandros: {} L1-semaphore seed value(s) for {} word(s)",
            m.l1_sem_init.len(),
            m.l1_sem_count
        );
        return Err(ttStatus::TT_ERROR_SEMAPHORE);
    }
    for (i, (sem, value)) in sems.iter().enumerate() {
        if tt_isa::arch::blackhole::sync::Semaphore::new(*sem).is_none()
            || *value > tt_isa::arch::blackhole::sync::MAX_VALUE
        {
            eprintln!(
                "libskamandros: semaphore {} value {value} is not a valid table entry",
                sem
            );
            return Err(ttStatus::TT_ERROR_SEMAPHORE);
        }
        if sems[..i].iter().any(|(s, _)| s == sem) {
            eprintln!("libskamandros: semaphore {sem} is initialised twice");
            return Err(ttStatus::TT_ERROR_SEMAPHORE);
        }
    }
    for (name, ops) in [
        ("unpack", m.stream(Core::Unpack).collect::<Vec<_>>()),
        ("math", m.stream(Core::Math).collect::<Vec<_>>()),
        ("pack", m.stream(Core::Pack).collect::<Vec<_>>()),
    ] {
        let mut at = 0usize;
        let mut depth = 0usize;
        // The `Dst` row the last `SetPackOffset` named, so `PackRows` can check
        // that the run it moves stays inside one register.
        let mut pack_at: Option<u32> = None;
        while at < ops.len() {
            // Every lane operand, from the one table on `Op`: a read may be
            // one of the hardware's constant lanes (8 upwards), a write must be
            // a work lane.
            for (lreg, use_) in ops[at].lreg_params() {
                let limit = if use_.writes() {
                    usize::from(crate::passes::alloc::LREGS)
                } else {
                    16
                };
                if usize::from(lreg.0) >= limit {
                    eprintln!("libskamandros: {name} {at}: lane {lreg:?} >= {limit}");
                    return Err(ttStatus::TT_ERROR_LANE_REGISTER);
                }
            }
            match ops[at] {
                Op::Sfpload { reg, .. } => {
                    if reg.0 >= m.dst_slots() {
                        eprintln!(
                            "libskamandros: {name} {at}: Dst {reg:?} >= {}",
                            m.dst_slots()
                        );
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                }
                Op::Sfpstore { reg, at: row, .. } => {
                    if reg.0 >= m.dst_slots() || row >= Dst::ROWS {
                        eprintln!("libskamandros: {name} {at}: Dst row {row} of {reg:?}");
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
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
                | Op::Mop { .. }
                | Op::MopCfg { .. }
                | Op::Replay { .. }
                | Op::WaitUnpacker { .. }
                | Op::WaitPacker
                | Op::Nop => {}
                Op::Zerosrc { .. } => {}
                Op::Fence => {}
                Op::RdCfg { .. }
                | Op::AddDmaReg { .. }
                | Op::UnpacrWord { .. }
                | Op::SetadcxWord { .. } => {}
                Op::Increment { .. }
                | Op::Addi { .. }
                | Op::NiuReadsFlushed { .. }
                | Op::NiuWritesFlushed { .. } => {}
                Op::Incrwc { .. } => {}
                Op::Setdst { reg } => {
                    if reg.0 >= m.dst_slots() {
                        eprintln!(
                            "libskamandros: {name} {at}: Dst {reg:?} >= {}",
                            m.dst_slots()
                        );
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                }
                Op::ZeroaccAll | Op::ZeroaccHalf { .. } => {}
                Op::SetDstTarget { reg } => {
                    if reg.0 >= m.dst_slots() {
                        eprintln!(
                            "libskamandros: {name} {at}: Dst {reg:?} >= {}",
                            m.dst_slots()
                        );
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                }
                Op::SemPost { sem }
                | Op::SemPostBare { sem }
                | Op::SemPollBelow { sem, .. }
                | Op::SemWait { sem, .. }
                | Op::SemWaitNoGet { sem, .. }
                | Op::SemGet { sem }
                | Op::SemWaitFree { sem } => {
                    if tt_isa::arch::blackhole::sync::Semaphore::new(sem).is_none()
                        || !sems.iter().any(|(s, _)| *s == sem)
                    {
                        eprintln!(
                            "libskamandros: {name} {at}: semaphore {sem} is not in the table"
                        );
                        return Err(ttStatus::TT_ERROR_SEMAPHORE);
                    }
                }
                Op::Semset { .. } => {
                    return Err(crate::status::internal_bug(
                        "verify: a semaphore init is not an instruction and has no role stream",
                    ));
                }
                Op::L1Post { at } | Op::L1WaitFree { at } | Op::L1Wait { at } => {
                    let slot = at.checked_sub(m.l1_sem_base).filter(|off| {
                        m.l1_sem_base != 0 && off % 4 == 0 && off / 4 < u32::from(m.l1_sem_count)
                    });
                    if slot.is_none() {
                        eprintln!(
                            "libskamandros: {name} {at}: L1 semaphore {at:#x} is outside the {} word(s) at {:#x}",
                            m.l1_sem_count, m.l1_sem_base
                        );
                        return Err(ttStatus::TT_ERROR_SEMAPHORE);
                    }
                }
                Op::TensixSync => {}
                Op::MopSync => {}
                Op::Repeat { len, count } => {
                    if len == 0 || count == 0 {
                        eprintln!("libskamandros: {name} {at}: repeat len {len}, count {count}");
                        return Err(ttStatus::TT_ERROR_REPEAT_EMPTY);
                    }
                    if at + 1 + len as usize > ops.len() {
                        eprintln!("libskamandros: {name} {at}: repeat body {len} > ops");
                        return Err(ttStatus::TT_ERROR_REPEAT_BODY);
                    }
                }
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

                Op::SetPackConfig { .. } => {}
                Op::SetPackOffset { reg, at: row } => {
                    if reg.0 >= m.dst_slots() || row >= Dst::ROWS {
                        eprintln!("libskamandros: {name} {at}: Dst row {row} of {reg:?}");
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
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
                    if row + rows > Dst::ROWS {
                        eprintln!("libskamandros: {name} {at}: pack {row}+{rows} > rows");
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                }
                Op::Setadczw { .. } | Op::Setadcx { .. } | Op::UnpacrNopSetDvalid { .. } => {}
                Op::Mvmul { reg, addr_mod, .. } => {
                    if reg.0 >= m.dst_slots() {
                        eprintln!(
                            "libskamandros: {name} {at}: Dst {reg:?} >= {}",
                            m.dst_slots()
                        );
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                    if addr_mod > 7 {
                        eprintln!("libskamandros: {name} {at}: addr_mod {addr_mod} > 7");
                        return Err(ttStatus::TT_ERROR_ADDR_MOD);
                    }
                }
                Op::Gapool { reg, addr_mod, .. }
                | Op::Gmpool { reg, addr_mod, .. }
                | Op::Elw { reg, addr_mod, .. } => {
                    if reg.0 >= m.dst_slots() {
                        eprintln!(
                            "libskamandros: {name} {at}: Dst {reg:?} >= {}",
                            m.dst_slots()
                        );
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                    if addr_mod > 7 {
                        eprintln!("libskamandros: {name} {at}: addr_mod {addr_mod} > 7");
                        return Err(ttStatus::TT_ERROR_ADDR_MOD);
                    }
                }
                Op::Movd2b {
                    src_row,
                    reg,
                    addr_mod,
                    ..
                }
                | Op::Movb2d {
                    src_row,
                    reg,
                    addr_mod,
                    ..
                } => {
                    // `SrcB` is 64 rows of 16 elements.
                    if src_row >= 64 {
                        eprintln!("libskamandros: {name} {at}: src_row {src_row} >= 64");
                        return Err(ttStatus::TT_ERROR_SRC_ROW);
                    }
                    if reg.0 >= m.dst_slots() {
                        eprintln!(
                            "libskamandros: {name} {at}: Dst {reg:?} >= {}",
                            m.dst_slots()
                        );
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                    if addr_mod > 7 {
                        eprintln!("libskamandros: {name} {at}: addr_mod {addr_mod} > 7");
                        return Err(ttStatus::TT_ERROR_ADDR_MOD);
                    }
                }
                Op::Movb2a {
                    src_a_row,
                    addr_mod,
                    src_b_row,
                    ..
                } => {
                    // `SrcA` and `SrcB` are 64 rows of 16 elements.
                    if src_a_row >= 64 || src_b_row >= 64 {
                        eprintln!("libskamandros: {name} {at}: Src rows {src_a_row}/{src_b_row}");
                        return Err(ttStatus::TT_ERROR_SRC_ROW);
                    }
                    if addr_mod > 7 {
                        eprintln!("libskamandros: {name} {at}: addr_mod {addr_mod} > 7");
                        return Err(ttStatus::TT_ERROR_ADDR_MOD);
                    }
                }
                Op::Mova2d {
                    src_row,
                    reg,
                    addr_mod,
                    ..
                } => {
                    if src_row >= 64 {
                        eprintln!("libskamandros: {name} {at}: src_row {src_row} >= 64");
                        return Err(ttStatus::TT_ERROR_SRC_ROW);
                    }
                    if reg.0 >= m.dst_slots() {
                        eprintln!(
                            "libskamandros: {name} {at}: Dst {reg:?} >= {}",
                            m.dst_slots()
                        );
                        return Err(ttStatus::TT_ERROR_DST_ROW);
                    }
                    if addr_mod > 7 {
                        eprintln!("libskamandros: {name} {at}: addr_mod {addr_mod} > 7");
                        return Err(ttStatus::TT_ERROR_ADDR_MOD);
                    }
                }
                Op::Setrwc {
                    src_a, src_b, dst, ..
                } => {
                    // Each counter's field is four bits: sixteen rows.
                    if src_a >= 16 || src_b >= 16 || dst >= 16 {
                        eprintln!("libskamandros: {name} {at}: SETRWC {src_a}/{src_b}/{dst}");
                        return Err(ttStatus::TT_ERROR_SETRWC);
                    }
                }
                // Checked by the lane table above and by the `Dst` rows they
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
                Op::Trnspsrcb
                | Op::AluAccCtrl { .. }
                | Op::SrcAFormat { .. }
                | Op::UnpackConfig { .. } => {}
                Op::Loop { count } => {
                    let _ = count;
                    depth += 1;
                    if depth > crate::passes::lower::COMPUTE_PAIRS.len() {
                        eprintln!("libskamandros: {name} {at}: depth {depth} > pairs");
                        return Err(ttStatus::TT_TODO_LOOP_DEPTH);
                    }
                }
                Op::LoopReg { reg } => {
                    let _ = reg;
                    depth += 1;
                    if depth > crate::passes::lower::COMPUTE_PAIRS.len() {
                        eprintln!("libskamandros: {name} {at}: depth {depth} > pairs");
                        return Err(ttStatus::TT_TODO_LOOP_DEPTH);
                    }
                }
                Op::Li { .. }
                | Op::LoadArg { .. }
                | Op::LoadCoord { .. }
                | Op::Lw { .. }
                | Op::Sw { .. }
                | Op::Bne { .. }
                | Op::CmdbufWrReg { .. }
                | Op::CmdbufIssue { .. }
                | Op::RoccPoll { .. }
                | Op::L1PollNonZero { .. }
                | Op::L1PollBelow { .. }
                | Op::IArith { .. }
                | Op::Cmov { .. } => {}
                // A multicast copy's conditional bodies live on the movers,
                // which this check does not walk; the encoder checks their
                // nesting.
                Op::IfNonZero { .. } | Op::EndIf => {}
                Op::EndLoop => {
                    depth = depth.checked_sub(1).ok_or_else(|| {
                        let _ = (name, at);
                        ttStatus::TT_ERROR_ENDLOOP_MACHINE
                    })?;
                }
                // Only the machine register bounds are checked here; a text op
                // cannot reach this pass (the lowering removes every one) and
                // carries no `Dst` row for these checks to name.
                Op::Const { .. }
                | Op::Shape(_)
                | Op::Param { .. }
                | Op::Variable { .. }
                | Op::Cb { .. }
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
                | Op::Pop { .. }
                | Op::MathLock
                | Op::MathUnlock
                | Op::PackLock
                | Op::PackUnlock => {}
            }
            at += 1;
        }
        if depth != 0 {
            eprintln!("libskamandros: {name} ends with {depth} loop(s) open");
            return Err(ttStatus::TT_ERROR_ENDLOOP_MACHINE);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Kernel;
    use crate::kernel::LReg;

    const NEG: &str = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%b0 = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
load 32,32 %x = %b0 [0]
%y = neg %x
store 32,32 %b0 [0] = %y
copy 32,32 %out [0] = %b0 [0]
";

    /// The wrap pre-seed is the largest body's take count, not the whole
    /// program's: two sequential loops each take one token before their first
    /// post, and seeding the sum (2) would let the second loop's take skip its
    /// producer (the h16 `%c4` scale race, NOTES 29o-49).
    #[test]
    fn a_wrap_semaphore_starts_with_the_largest_body_not_the_sum() {
        // Two sequential loops: takes at 11 and 31, each body spans 10..20 and
        // 30..40. The old whole-program count was 2; each body needs 1.
        assert_eq!(wrap_preseed(&[11, 31], &[(10, 20), (30, 40)]), 1);
        // One body with three takes before its first post needs three.
        assert_eq!(wrap_preseed(&[11, 12, 13], &[(10, 20)]), 3);
        // A nested body's inner takes are inside the outer span: the outer
        // first iteration takes all of them.
        assert_eq!(wrap_preseed(&[12, 22], &[(10, 30), (11, 21)]), 2);
        // A take outside every loop runs once and is counted whole.
        assert_eq!(wrap_preseed(&[5, 12], &[(10, 20)]), 1);
    }

    fn machine() -> Kernel {
        let k = Kernel::parse(NEG).unwrap();
        k.verify().unwrap();
        let k = {
            let mut __k = k.clone();
            __k.unfold().unwrap();
            __k
        };
        let mut k = {
            let mut __k = k.clone();
            __k.add_movers().unwrap();
            __k
        };
        k.lower().unwrap();
        let mut m = k;
        // The same order `compile` uses: the semaphores are derived from the
        // accesses, the allocations are brought inside the hardware's limits,
        // then fusion collapses the row bodies around them.
        m.reg_sync().expect("the syncs are placed");
        m.alloc().expect("the registers fit");
        m
    }

    /// The math core's program, which is what the row-body tests look at.
    fn math(m: &Kernel) -> Vec<Op> {
        m.stream(Core::Math).collect()
    }

    /// The IR index of the `n`th math op.
    fn math_at(m: &Kernel, n: usize) -> usize {
        m.iter()
            .enumerate()
            .filter(|(_, (role, _))| *role == Core::Math)
            .nth(n)
            .map(|(i, _)| i)
            .expect("the math stream has that many ops")
    }

    #[test]
    fn a_semaphore_breaks_a_run() {
        let mut m = machine();
        // Cut the body: a semaphore in the middle must stop fusion across it.
        let at = math_at(&m, 3 * 16);
        let mut entries: Vec<(Core, Op)> = m.snapshot();
        entries.insert(at, (Core::Math, Op::SemPost { sem: 7 }));
        m.set_ops(entries);
        m.fuse();
        let repeats = math(&m)
            .iter()
            .filter(|op| matches!(op, Op::Repeat { .. }))
            .count();
        assert_eq!(repeats, 2, "one repeat on each side of the semaphore");
    }

    #[test]
    fn a_different_op_is_not_fused() {
        let mut m = machine();
        // Row 1 negated with a different lane register: not the same body.
        let at = math_at(&m, 5);
        let mut entries: Vec<(Core, Op)> = m.snapshot();
        if let Op::UnarySfp { d, .. } = &mut entries[at].1 {
            *d = LRegId(5);
        }
        m.set_ops(entries);
        m.fuse();
        let repeats: Vec<u16> = math(&m)
            .iter()
            .filter_map(|op| match op {
                Op::Repeat { count, .. } => Some(*count),
                _ => None,
            })
            .collect();
        assert_eq!(repeats, vec![30], "the changed row splits the run");
    }

    #[test]
    fn the_machine_verifies_before_and_after_fusion() {
        let mut m = machine();
        verify(&m).expect("lowered machine is valid");
        m.fuse();
        verify(&m).expect("fused machine is valid");
    }

    #[test]
    fn a_bad_lane_register_is_refused() {
        let mut m = machine();
        m.push(
            Core::Math,
            Op::Sfpload {
                lreg: LRegId(9),
                reg: DstId(0),
                at: 0,
                dtype: crate::dtype::DType::F32,
            },
        );
        assert!(verify(&m).is_err());
    }

    #[test]
    fn a_dst_row_past_the_last_tile_is_refused() {
        let mut m = machine();
        m.push(
            Core::Math,
            Op::Sfpstore {
                lreg: LRegId(0),
                reg: DstId(m.dst_slots()),
                at: 0,
                dtype: crate::dtype::DType::F32,
            },
        );
        assert!(verify(&m).is_err());
    }

    #[test]
    fn an_odd_sfpstore_row_is_refused() {
        // `SFPSTORE`'s address names a row pair; the hardware refuses an odd
        // one, so the machine IR must too, before it reaches the encoder.
        let mut m = machine();
        m.push(
            Core::Math,
            Op::Sfpstore {
                lreg: LRegId(0),
                reg: DstId(0),
                at: 1,
                dtype: crate::dtype::DType::F32,
            },
        );
        assert_eq!(
            verify(&m).expect_err("an odd row"),
            ttStatus::TT_ERROR_DST_ROW_ODD
        );
    }

    #[test]
    fn a_repeat_that_runs_past_its_program_is_refused() {
        let mut m = machine();
        m.push(Core::Math, Op::Repeat { len: 99, count: 2 });
        assert!(verify(&m).is_err());
    }

    /// One program through the machine passes `compile` runs, up to the
    /// deadlock proof (the render and its block-growth loop are `compile`'s).
    fn paced(text: &str) -> Kernel {
        let mut m = synced(text);
        m.check_deadlock().unwrap();
        m.fuse();
        m.verify_machine().unwrap();
        m
    }

    /// The pipeline through `reg_sync`, without the deadlock gate: for bodies
    /// that refuse in deadlock, so a test can still pin their semaphore placement.
    fn synced(text: &str) -> Kernel {
        let k = Kernel::parse(text).unwrap();
        let k = {
            let mut __k = k.clone();
            __k.unroll().unwrap();
            __k
        };
        let k = {
            let mut __k = k.clone();
            __k.unfold().unwrap();
            __k
        };
        let k = {
            let mut __k = k.clone();
            __k.fuse_matmul_transpose().unwrap();
            __k
        };
        let mut k = {
            let mut __k = k.clone();
            __k.add_movers().unwrap();
            __k
        };
        k.sync_cbs().unwrap();
        k.lock_dst().unwrap();
        k.verify().unwrap();
        k.lower().unwrap();
        let mut m = k;
        m.fuse_bodies().unwrap();
        m.licm().unwrap();
        m.alloc().unwrap();
        m.reg_sync().unwrap();
        m.sems.extend(crate::passes::lower::LOCK_SEMS);
        m.verify_machine().unwrap();
        m
    }

    /// No semaphore guard+post sits immediately before its own role's
    /// lock-release. The consumer's lock-wait precedes its takes, so a guard
    /// that blocks on a full semaphore strands the release behind it and the
    /// lock-wait behind the release: the chunked prefill filled sem1 with 15
    /// lock-free Math->Pack posts while Pack waited for Math's unlock-post
    /// behind Math's guard (`TT_ERROR_CB_DEADLOCK`, Math sem1 <->
    /// Pack sem6). `reg_sync` lays the release first; the guard still gates
    /// the post.
    ///
    /// Fixture: `programs/prefill_chunk_c40.ir`, emitted by 's qwen35-tt
    /// `q4_0::gemm4_prefill_chunk_program(160, 544, 32, 4, 40, 0)` (5072
    /// bytes). The body still refuses in deadlock (a second, loop-nested site
    /// with the same shape, reported separately), so this test pins the
    /// placement through `synced`, not the deadlock gate.
    #[test]
    fn no_semaphore_post_sits_before_a_lock_release() {
        use crate::kernel::Op;
        let m = synced(include_str!("../../programs/prefill_chunk_c40.ir"));
        let reserved = crate::passes::lower::LOCK_SEMS;
        let is_reserved = |sem: u8| reserved.iter().any(|(s, _)| *s == sem);
        for role in [
            Core::Reader,
            Core::Unpack,
            Core::Math,
            Core::Pack,
            Core::Writer,
        ] {
            let ops: Vec<Op> = m.stream(role).collect();
            for w in ops.windows(3) {
                if let (
                    Op::SemWaitFree { sem: g },
                    Op::SemPost { sem: p },
                    Op::SemPost { sem: r },
                ) = (w[0], w[1], w[2])
                {
                    assert!(
                        g != p || !is_reserved(r),
                        "{role:?}: semaphore guard+post on sem{g} sits immediately before the role's lock-release on sem{r}"
                    );
                }
            }
        }
    }

    /// A `Dst` slot the math thread read after writing it in place must still
    /// be paced before the unpacker writes it again. The transpose lowers to
    /// an unpack into `Dst` followed by `MOVD2B`/`MOVB2D`/`MOVA2D` that read
    /// and write the same rows on the math thread, so the epoch immediately
    /// before the next unpack write has a `Math` writer and only `Math`
    /// readers. `reg_sync` only recorded cross-role readers, so no
    /// `Math -> Unpack` reuse semaphore was emitted and the next `sumt` unpack
    /// overwrote the transposed tile while the math thread was still reading
    /// it: the fused linear-attention body's `del[r]` came out exactly zero
    /// for `r = 0,1,2` and right for `r = 3` (the last iteration reuses no
    /// row). The semaphore is one post (after the math read) and one take (before
    /// the unpack write), on the `Math -> Unpack` edge.
    #[test]
    fn a_math_read_after_an_in_place_write_paces_the_next_unpack_write() {
        use crate::dtype::DType;
        use crate::kernel::{Dst, DstInfo};
        let mut m = Kernel::default();
        m.dsts.push(DstInfo {
            dtype: DType::F32,
            shape: [32, 32],
            row: 0,
        });
        let d = DstId(0);
        let unpack = |m: &mut Kernel, count: u32| {
            m.push(Core::Unpack, Op::Setdst { reg: d });
            m.push(
                Core::Unpack,
                Op::UnpackConfig {
                    unit: 0,
                    to_src: false,
                    dtype: DType::F32,
                    haloize: false,
                    add_dest_cntr: true,
                    ch1_z_stride: 0,
                },
            );
            m.push(
                Core::Unpack,
                Op::Unpacr {
                    unit: 0,
                    count,
                    flip: false,
                    addr_mode: 0,
                },
            );
        };
        // The transpose's own unpack, then the math thread's in-place
        // read/write/read of the same rows.
        unpack(&mut m, 256);
        m.push(
            Core::Math,
            Op::Movd2b {
                use_dst32b_lo: true,
                src_row: 16,
                addr_mod: 1,
                move4_rows: true,
                transpose: false,
                reg: d,
                at: 0,
            },
        );
        m.push(
            Core::Math,
            Op::Movb2d {
                use_dst32b_lo: false,
                src_row: 16,
                addr_mod: 1,
                move8_rows: false,
                move4_rows: true,
                reg: d,
                at: 0,
            },
        );
        m.push(
            Core::Math,
            Op::Sfpload {
                lreg: LRegId(0),
                reg: d,
                at: 0,
                dtype: DType::F32,
            },
        );
        // The next iteration's `sumt` load reuses the slot.
        unpack(&mut m, 1024);

        m.reg_sync().expect("the semaphores are derivable");

        let math_posts: Vec<u8> = m
            .iter()
            .filter_map(|(role, op)| match op {
                Op::SemWaitFree { sem } if role == Core::Math => Some(*sem),
                _ => None,
            })
            .collect();
        let unpack_takes: Vec<u8> = m
            .iter()
            .filter_map(|(role, op)| match op {
                Op::SemWait { sem, .. } if role == Core::Unpack => Some(*sem),
                _ => None,
            })
            .collect();
        assert!(
            math_posts.iter().any(|sem| unpack_takes.contains(sem)),
            "the math read's semaphore must have an unpack take before the reuse: \
             math posts {math_posts:?}, unpack takes {unpack_takes:?}"
        );
    }

    /// Nine distinct role edges with one semaphore each: two over the seven
    /// semaphores, two words, which the l1_semaphore holds.
    #[test]
    fn two_over_single_semaphores_need_two_words() {
        use Core::{Math, Pack, Unpack};
        let edges = [
            (Unpack, Math, EdgeKind::Semaphore),
            (Unpack, Math, EdgeKind::Wrap),
            (Unpack, Pack, EdgeKind::Semaphore),
            (Unpack, Pack, EdgeKind::Wrap),
            (Math, Unpack, EdgeKind::Semaphore),
            (Math, Pack, EdgeKind::Semaphore),
            (Pack, Unpack, EdgeKind::Semaphore),
            (Pack, Unpack, EdgeKind::Wrap),
            (Pack, Math, EdgeKind::Semaphore),
        ];
        let (edge_list, semaphores): (Vec<Edge>, Vec<(Edge, usize, usize)>) = edges
            .into_iter()
            .enumerate()
            .map(|(i, (producer, consumer, kind))| {
                let edge = Edge {
                    producer,
                    consumer,
                    kind,
                    stream: 0,
                };
                (edge, (edge, 10 * i, 10 * i + 1))
            })
            .unzip();
        let (l1_semaphore, carries) =
            select_l1_semaphore(&edge_list, &semaphores, &[], 7, &|p| p, &|t| t).unwrap();
        assert_eq!(l1_semaphore.len(), 2);
        assert_eq!(carries.len(), 2);
    }

    /// The same nine edges, but the two cheapest carry five semaphores each:
    /// ten words do not fit the eight the l1_semaphore holds, and the refusal names
    /// the true counts — the edges over, the words needed, the capacity.
    #[test]
    fn seventeen_words_do_not_fit_sixteen() {
        use Core::{Math, Pack, Unpack};
        let edges = [
            (Unpack, Math, EdgeKind::Semaphore),
            (Unpack, Math, EdgeKind::Wrap),
            (Unpack, Pack, EdgeKind::Semaphore),
            (Unpack, Pack, EdgeKind::Wrap),
            (Math, Unpack, EdgeKind::Semaphore),
            (Math, Pack, EdgeKind::Semaphore),
            (Pack, Unpack, EdgeKind::Semaphore),
            (Pack, Unpack, EdgeKind::Wrap),
            (Pack, Math, EdgeKind::Semaphore),
        ];
        let mut edge_list = Vec::new();
        let mut semaphores = Vec::new();
        for (i, (producer, consumer, kind)) in edges.into_iter().enumerate() {
            let edge = Edge {
                producer,
                consumer,
                kind,
                stream: 0,
            };
            edge_list.push(edge);
            // Nine semaphores on every edge, so no edge takes the old
            // single-semaphore rule and the two cheapest still need eighteen
            // words, past the sixteen the l1_semaphore holds.
            for k in 0..9 {
                semaphores.push((edge, 100 * i + 2 * k, 100 * i + 2 * k + 1));
            }
        }
        let err = select_l1_semaphore(&edge_list, &semaphores, &[], 7, &|p| p, &|t| t)
            .expect_err("eighteen words do not fit sixteen");
        assert_eq!(
            err,
            ttStatus::TT_INTERNAL_BUG,
            "an over-wide body is refused, never silently carried"
        );
    }

    /// The K-split with two chunks (544 K-blocks over 160 tiles): 8
    /// sequential expands of one l1_semaphore cb (one site each, sites 0..7)
    /// filled by 8 pushes in a later loop. The k-th expand pairs with the
    /// k-th push in program order, so the packer increments every site's
    /// PACKED word once per trip. The shared-FIFO form starved the odd
    /// sites (their PACKED waits never met: the tile-(1,2) wedge,
    /// KERNELS.md 286fee68); this form emits one PACKED increment per site
    /// on Pack. The site_base triple (LoadArg MCAST_SITES, Li site*96, Add)
    /// names the site, the site_addr triple (Add d,s,Zero, Li 20, Add d,d,c)
    /// names the word. `paced` already proves the semaphore budget green.
    ///
    /// Fixture: `programs/ksplit_c2.ir`, emitted by 's qwen35-tt
    /// `q4_0::gemm4_fused_bf16_program(544, 160, 0, 2)` (5926 bytes).
    #[test]
    fn ksplit_push_hook_covers_every_site() {
        use crate::kernel::{IOp, Op};
        let m = paced(include_str!("../../programs/ksplit_c2.ir"));
        let bytes = crate::kernel::McastSite::BYTES;
        let ops: Vec<Op> = m.stream(Core::Pack).collect();
        let mut covered = [false; 8];
        let mut site: Option<u32> = None;
        let mut i = 0;
        while i + 2 < ops.len() {
            if let (
                Op::LoadArg { arg, .. },
                Op::Li { value: v, .. },
                Op::IArith { op: IOp::Add, .. },
            ) = (ops[i], ops[i + 1], ops[i + 2])
            {
                if arg == crate::passes::mover::ARG_MCAST_SITES && v % bytes == 0 {
                    site = Some(v / bytes);
                }
            }
            if let (
                Op::IArith {
                    op: IOp::Add, b, ..
                },
                Op::Li { value: 20, .. },
                Op::IArith { op: IOp::Add, .. },
            ) = (ops[i], ops[i + 1], ops[i + 2])
            {
                if b == crate::riscv::reg::ZERO
                    && let Some(s) = site
                    && s < 8
                {
                    covered[s as usize] = true;
                }
            }
            i += 1;
        }
        assert!(
            covered.iter().all(|c| *c),
            "every expand site needs its PACKED increment on Pack, covered {covered:?}"
        );
    }

    /// A Dst-load of an expanded cb with no arrival left is refused at
    /// lowering: the c2 fixture with its first expand deleted has eight loads
    /// against seven expands, so the last load finds an empty FIFO and would
    /// emit no GOT wait and no DONE count while the reader's next-trip DONE
    /// wait stands ( KERNELS.md 286fee68: the old shared FIFO hid this as
    /// a silent skip). The intact fixture still lowers — the sibling test
    /// above pins the Pack side, this one pins the load side.
    #[test]
    fn a_load_without_an_expand_arrival_is_refused() {
        let full = include_str!("../../programs/ksplit_c2.ir");
        let mut dropped = false;
        let broken: String = full
            .lines()
            .filter(|l| {
                if !dropped && l.trim_start().starts_with("expand %l1_semaphore") {
                    dropped = true;
                    false
                } else {
                    true
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(dropped, "the fixture must contain an expand to delete");
        let k = Kernel::parse(&broken).unwrap();
        let k = {
            let mut __k = k.clone();
            __k.unroll().unwrap();
            __k
        };
        let k = {
            let mut __k = k.clone();
            __k.unfold().unwrap();
            __k
        };
        let k = {
            let mut __k = k.clone();
            __k.fuse_matmul_transpose().unwrap();
            __k
        };
        let mut k = {
            let mut __k = k.clone();
            __k.add_movers().unwrap();
            __k
        };
        k.sync_cbs().unwrap();
        k.lock_dst().unwrap();
        k.verify().unwrap();
        assert!(
            k.lower().is_err(),
            "seven expands cannot feed eight loads: the last load has no arrival"
        );
    }
}

/// Fuse a loop whose body is one copy of a run of consecutive pages into one
/// copy of the whole run.
///
/// The reader's k-tile loop is `loop n { copy 32,32 %page [p+i] = %param [q+i] }`
/// on both sides: `i` is the tile index, and the movers resolve both offsets as
/// *page* indices with the unit's byte count as the request's length, so the
/// `n` one-page requests are the same bytes as one request of `n` pages at the
/// same address. tt-metal's reader issues one `noc_async_read` per tile
/// (`reader_bmm_tile_layout_in0_sender_padding.cpp:275-310`); the request count
/// is what costs on this row, and this is the one place the compiler can fold
/// it without changing the program.
///
/// The rewrite keeps the loop (count 1) so the induction's first value is still
/// the base address: the body then runs once with `i = 0`.
impl Kernel {
    /// Coalesce copy loops.
    pub fn coalesce_copy_loops(&mut self) -> Result<(), ttStatus> {
        coalesce_copy_loops_of(self)
    }
}

fn coalesce_copy_loops_of(k: &mut crate::kernel::Kernel) -> Result<(), ttStatus> {
    use crate::dtype::BOp;
    use crate::dtype::{DType, Dim};
    use crate::kernel::OpId;
    use crate::op::Op;
    let ops: Vec<(OpId, Op)> = k.ops().map(|(id, op)| (id, op.clone())).collect();
    let adds_var = |k: &crate::kernel::Kernel, offset: OpId, var: OpId| matches!(*k.at(offset), Op::Binary { op: BOp::Add, a, b } if (a == var) != (b == var));
    for (i, (id, op)) in ops.iter().enumerate() {
        let Op::VirtLoop {
            bound,
            unroll: false,
        } = op
        else {
            continue;
        };
        let Some(count) = k.const_i32(*bound).and_then(|n| u32::try_from(n).ok()) else {
            continue;
        };
        if count < 2 {
            continue;
        }
        let (Some((copy_id, Op::Copy { .. })), Some((_, Op::EndLoop))) =
            (ops.get(i + 1), ops.get(i + 2))
        else {
            continue;
        };
        let Op::Copy {
            dst,
            src,
            dst_offset,
            src_offset,
            shape,
            span,
        } = *k.at(*copy_id)
        else {
            continue;
        };
        if !adds_var(k, src_offset, *id) || !adds_var(k, dst_offset, *id) {
            continue;
        }
        let Some(wide) = Dim::from(shape[1]).checked_mul(Dim::from(count)) else {
            continue;
        };
        let one = k.push_id(
            OpKind::Virtual,
            Op::Const {
                dtype: DType::I32,
                bits: 1,
            },
        );
        *k.at_mut(*id) = Op::VirtLoop {
            bound: one,
            unroll: false,
        };
        *k.at_mut(*copy_id) = Op::Copy {
            dst,
            src,
            dst_offset,
            src_offset,
            shape: [shape[0], wide],
            span,
        };
    }
    Ok(())
}
