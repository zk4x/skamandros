// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The cb operations: the virtual-IR pass that places `wait`/`reserve`/`push`/
//! `pop` where a page crosses a core.
//!
//! It runs on the program `add_movers` assembled — the reader, compute and
//! writer sections, the staged parameter accesses, the loops — and mutates it in
//! place. It works in two steps, not one judging proof:
//!
//! - Insert (dumb): every write gets a `reserve` before it and a `push`
//!   after it for exactly the pages its access moves; every read gets a
//!   `wait` before it and a `pop` after it for exactly the pages it moves.
//!   A write is one page per push the same way tt-metal's reader is
//!   (`cb_reserve_back`; `noc_async_read_page`; `cb_push_back`). Nothing is
//!   refused here for counting reasons.
//! - Coalesce: the reads that each take a whole stated block share one
//!   wait/pop per straight-line body, sized from the producer runs that feed
//!   the body (feeding runs times the block). A partial read keeps its
//!   per-access circular-buffer operation, so interleaved produce/consume stays ordered.
//!
//! The trip-count balance at the end (`check_cbs_balanced`) and the deadlock
//! model after lowering stay the final proofs; they refuse real shortfalls
//! loudly instead of the pass guessing them in advance.
//!
//! `Op::Cb::page` says what a page is and `Op::Cb::len` how many pages the cb
//! holds; a circular-buffer operation's `n` is pages throughout, like `cb_wait_front`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BOp, Kernel, Op, OpId};
use crate::status::ttStatus;

/// One read of a page, as the scan sees it.
struct Consumer {
    cb: OpId,
    at: OpId,
    /// The loops enclosing the read, outermost first.
    stack: Vec<OpId>,
    /// A copy out of the cb (the writer) rather than a `load` (the unpack).
    writer: bool,
    /// The page the read names inside the cb's block (`load ... = %ba [3]`:
    /// page 3), when that is a constant. The pages one loop body's reads name
    /// are the block the consumer waits for and releases together.
    page: Option<u32>,
}

/// One run of writes that fill one block, ending at its publish (the
/// `expand`, or the write that reaches the block's last page).
struct Run {
    first: OpId,
    publish: OpId,
    /// The shallowest loop stack the run's writes sit in: the block's scope.
    level: Vec<OpId>,
    /// The stack of the run's first write, which is where its walk starts.
    first_stack: Vec<OpId>,
}

/// A cb the rolling rule owns: a ring of `d` entries of `r` pages, filled
/// once with a `d - 1`-entry prologue and then rotated one entry per entry
/// step. The block machinery cannot see it (its steady-state indices wrap, so
/// they name no extent), so it carries its own circular-buffer operations and its own balance
/// argument instead.
struct Ring {
    /// Pages per entry: one channel run.
    r: u32,
    /// The prologue's pages: `(d - 1) * r`. The balance skips exactly the
    /// pushes that publish them (see `check_cbs_balanced`).
    prologue: u32,
}

/// A traced ring slot index: `((ind + shift) mod d) * r + within`, where
/// `ind` is the entry loop's induction and the `lanes` are the within-entry
/// loops peeled off around it.
struct RingSlot {
    /// The induction loop itself.
    ind: OpId,
    /// The bound's folded value, when it folds.
    bound: Option<i32>,
    /// The ring length the index wraps modulo.
    modulus: i32,
    /// The lead: `d - 1` ahead on the producer, `0` on the consumer.
    shift: i32,
    /// The constant offset inside the entry.
    within: i64,
    /// The within-entry induction loops peeled off the index.
    lanes: Vec<OpId>,
}

/// The whole state of one `sync_cbs` run. Each phase below fills its own
/// fields and reads the earlier phases'; the driver only orders the phases
/// and applies the edits. Splitting the pass this way keeps every rule
/// inspectable on its own: a phase can dump its maps and the rest of the
/// pipeline is untouched.
#[derive(Default)]
struct Placement {
    /// Every cb the program stages.
    cbs: BTreeSet<OpId>,
    /// Every read of a cb page, in program order.
    consumers: Vec<Consumer>,
    /// The end of each loop, by its opening op.
    end_of: BTreeMap<OpId, OpId>,
    /// Where each cb is written: the loop depths of its writes.
    producer_depths: BTreeMap<OpId, BTreeSet<usize>>,
    /// How many writes each cb has.
    writes: BTreeMap<OpId, usize>,
    /// Every write to a cb: its cb, the loop stack it sits in, the page it
    /// names when that is a constant, and whether it is a `copy` into the cb
    /// (the mover's NoC read) rather than a `store` (the packer's L1 write).
    write_info: BTreeMap<OpId, (OpId, Vec<OpId>, Option<u32>, bool)>,
    /// The last `Src` reader of each load: the load's page is released after it.
    last_src: BTreeMap<OpId, (OpId, Vec<OpId>)>,
    /// Every op's position in program order.
    position: BTreeMap<OpId, usize>,
    /// The mover segment each op sits in: roles run concurrently, so a textual
    /// order across segments says nothing about runtime order.
    op_section: BTreeMap<OpId, u8>,
    /// The straight-line region each op sits in: reads in one region belong to
    /// the same block body when the block is produced outside every loop.
    region_of: BTreeMap<OpId, u32>,
    /// The scope of every write, as the folded bound of each enclosing loop.
    producer_paths: BTreeMap<OpId, Vec<Vec<Option<i32>>>>,
    /// Pages handed off together: the cb's block.
    block: BTreeMap<OpId, u32>,
    /// A cb the ring cbs `fold_ring_wraps` owns, with their entry size and prologue.
    rings: BTreeMap<OpId, Ring>,
    /// The producing run per block-fill, in program order.
    runs: BTreeMap<OpId, Vec<Run>>,
    /// The scope that publishes each run, per cb.
    publish_paths: BTreeMap<OpId, Vec<Vec<Option<i32>>>>,
    /// The producer scopes the consumers take their pages from, per cb.
    consumed: BTreeMap<OpId, BTreeSet<Vec<Option<i32>>>>,
    /// One wait/pop per (cb, loop body).
    block_loop_bodies: BTreeMap<(OpId, OpId), (usize, OpId, usize, OpId, u32)>,
    /// One wait/pop per (cb, straight-line region).
    block_regions: BTreeMap<(OpId, u32), (usize, OpId, usize, OpId, u32)>,
    /// Partial reads pending a body's span check, per (cb, body loop).
    pending_loops: BTreeMap<(OpId, OpId), Vec<(usize, OpId, usize, OpId, u32)>>,
    /// Partial reads pending a body's span check, per (cb, region).
    pending_regions: BTreeMap<(OpId, u32), Vec<(usize, OpId, usize, OpId, u32)>>,
    /// Pending reads merged into a whole-block group's span, per (cb, body).
    merged_loops: BTreeMap<(OpId, OpId), Vec<(usize, OpId, usize, OpId, u32)>>,
    /// Pending reads merged into a whole-block group's span, per (cb, region).
    merged_regions: BTreeMap<(OpId, u32), Vec<(usize, OpId, usize, OpId, u32)>>,
    /// A page produced outside the reading loops, shared by the whole loop.
    hoisted: BTreeMap<(OpId, OpId), u32>,
    /// Every `+=` store into a cb: the store, its cb, and the loops it sits in.
    /// tt-metal's `intermed0` accumulate.
    accumulates: Vec<(OpId, OpId, Vec<OpId>)>,
    /// A reader's prologue fill taken over by the loop's own push, per cb.
    taken_over: BTreeMap<OpId, (usize, Vec<OpId>)>,
    /// The circular-buffer operation insertions, applied after the scan so the ids stay valid.
    edits: Vec<(OpId, Op, bool)>,
}

impl Kernel {
    /// The scan: every cb, every read of one, every write to one, and where
    /// each sits (loop stack, section, straight-line region, position).
    /// Refuses circular-buffer operations that are already present and loops without an end;
    /// everything else it records without judging.
    fn scan_cbs(&self) -> Result<Placement, ttStatus> {
        let mut p = Placement::default();
        for (id, op) in self.ops() {
            match *op {
                Op::Cb { .. } => {
                    p.cbs.insert(id);
                }
                Op::Wait { .. } | Op::Reserve { .. } | Op::Push { .. } | Op::Pop { .. } => {
                    eprintln!(
                        "libskamandros: circular-buffer operations already present at op {id}"
                    );
                    return Err(ttStatus::TT_INTERNAL_BUG);
                }
                _ => {}
            }
        }

        let mut loops: Vec<OpId> = Vec::new();
        let (branch_loops, branch_ends) = branch_loops(self);
        let _ = (&branch_loops, &branch_ends);
        // The loads whose page a later `Src` reader still needs, and the loop
        // stack the reader sits in (so a read that repeats is released after
        // its loop, not once per iteration).
        let mut pending: BTreeSet<OpId> = BTreeSet::new();
        let mut region = 0u32;
        let mut section = 0u8;
        // The load that most recently seeded each accumulator. A later seed
        // supersedes an earlier one, so only its consumers may release its page.
        let mut seed_of_acc: BTreeMap<OpId, OpId> = BTreeMap::new();

        for (at, op) in self.ops() {
            p.position.insert(at, p.position.len());
            p.op_section.insert(at, section);
            p.region_of.insert(at, region);
            // The loads this op reads from `Src`, by operand. There are only a
            // handful per op, so checking them against `pending` costs
            // O(operands) instead of the inverse, which is O(pending) for every
            // op and quadratic on a large body.
            let mut reads: Vec<OpId> = Vec::new();
            match *op {
                Op::Matmul { a, b, .. } => {
                    reads.push(crate::ir::alias_source(self, a));
                    reads.push(crate::ir::alias_source(self, b));
                }
                Op::Sum { x, s, .. } => {
                    reads.push(crate::ir::alias_source(self, x));
                    reads.push(crate::ir::alias_source(self, s));
                }
                Op::Max { x, .. } => reads.push(crate::ir::alias_source(self, x)),
                Op::Transpose { src } => reads.push(crate::ir::alias_source(self, src)),
                _ => {}
            }
            // A `load ... into %acc` seeds an accumulator instead of defining a
            // value of its own: the page it read is still in use until the op
            // that consumes that accumulator (`matmul`, a fold, or an in-place
            // max/min). Its last reader is that op, exactly as a matmul
            // operand's last reader is the matmul.
            if let Some(acc) = match *op {
                Op::Matmul { acc, .. }
                | Op::Sum { acc, .. }
                | Op::Max { acc, .. }
                | Op::AccBinary { acc, .. } => Some(acc),
                _ => None,
            } {
                if let Some(load) = seed_of_acc.get(&acc) {
                    reads.push(*load);
                }
            }
            // An FPU broadcast reads both operands from `Src` pages, so its op
            // is the page's last reader even though the IR names it as an
            // ordinary binary op. Without this the pop lands at the load, before
            // the unpack, and the producer may refill the page under the
            // unpacker. A narrow operand that is a scalar immediate is a lane
            // constant, not a page (the same rule `lower::scalar_const` folds).
            if let Some((tile, narrow)) = crate::ir::broadcast_pair(self, op) {
                if !is_scalar_immediate(self, narrow) {
                    reads.push(crate::ir::alias_source(self, tile));
                    reads.push(crate::ir::alias_source(self, narrow));
                }
            }
            for load in reads {
                if pending.contains(&load) {
                    p.last_src.insert(load, (at, loops.clone()));
                }
            }
            let section_before = section;
            match *op {
                Op::EndReader => {
                    section = 1;
                }
                Op::EndCompute => {
                    section = 2;
                }
                Op::Loop { .. } => loops.push(at),
                Op::EndLoop => {
                    let opened = loops.pop().ok_or(ttStatus::TT_ERROR_ENDLOOP_WITHOUT_LOOP)?;
                    p.end_of.insert(opened, at);
                }
                Op::Copy {
                    dst,
                    src,
                    dst_offset,
                    src_offset,
                    shape,
                    ..
                } => {
                    if p.cbs.contains(&src) {
                        p.consumers.push(Consumer {
                            cb: src,
                            at,
                            stack: loops.clone(),
                            writer: true,
                            page: cb_page(self, src, shape, src_offset),
                        });
                    } else if p.cbs.contains(&dst) {
                        p.producer_depths
                            .entry(dst)
                            .or_default()
                            .insert(loops.len());
                        *p.writes.entry(dst).or_default() += 1;
                        let page = cb_page(self, dst, shape, dst_offset);
                        p.write_info.insert(at, (dst, loops.clone(), page, true));
                    }
                }
                // An `expand` publishes a page of the cb it fans out: the page
                // the leader's `copy` filled travels to every core in the span, so
                // the fan-out is the write on the receiver as much as on the
                // sender. Its page joins the block for the same reason a copy's
                // does.
                Op::Expand { src, pages, .. } | Op::ExpandPull { src, pages, .. }
                    if p.cbs.contains(&src) =>
                {
                    p.producer_depths
                        .entry(src)
                        .or_default()
                        .insert(loops.len());
                    *p.writes.entry(src).or_default() += 1;
                    // The fan-out publishes the whole reservation, so the block it
                    // names is `pages` long: the last page is `pages - 1`.
                    let page = self
                        .const_i32(pages)
                        .and_then(|n| u32::try_from(n).ok())
                        .and_then(|n| n.checked_sub(1));
                    p.write_info.insert(at, (src, loops.clone(), page, true));
                }
                Op::Load {
                    buffer,
                    offset,
                    shape,
                    ..
                } if section == 1 && p.cbs.contains(&buffer) => {
                    p.consumers.push(Consumer {
                        cb: buffer,
                        at,
                        stack: loops.clone(),
                        writer: false,
                        page: cb_page(self, buffer, shape, offset),
                    });
                    pending.insert(at);
                }
                Op::Store {
                    buffer,
                    offset,
                    shape,
                    add,
                    ..
                } if p.cbs.contains(&buffer) => {
                    // `+=` is the packer adding into a page the cb already
                    // holds: no page is reserved or published, so it places no
                    // circular-buffer operation. The page's one push is the
                    // overwrite that initialized it and its one pop is the
                    // read that consumes it (`packer_l1_acc`).
                    // A `+=` into a page the cb already holds: the packer adds
                    // into the page set, and the set is published and drained
                    // once per block (see `insert_accesses`).
                    if add {
                        p.accumulates.push((at, buffer, loops.clone()));
                        continue;
                    }
                    if !add {
                        p.producer_depths
                            .entry(buffer)
                            .or_default()
                            .insert(loops.len());
                        *p.writes.entry(buffer).or_default() += 1;
                        let page = cb_page(self, buffer, shape, offset);
                        p.write_info
                            .insert(at, (buffer, loops.clone(), page, false));
                    }
                }
                Op::FillCb { cb, .. } if p.cbs.contains(&cb) => {
                    p.producer_depths.entry(cb).or_default().insert(loops.len());
                    *p.writes.entry(cb).or_default() += 1;
                    p.write_info.insert(at, (cb, loops.clone(), None, false));
                }
                _ => {}
            }
            if section != section_before {
                // Loads belong to the compute section only; a section boundary
                // ends every pending read.
                pending.clear();
            }
            if let Op::Load {
                into: Some(acc), ..
            } = *op
            {
                seed_of_acc.insert(acc, at);
            }
            if matches!(
                *op,
                Op::Loop { .. } | Op::EndLoop | Op::EndReader | Op::EndCompute
            ) {
                region += 1;
            }
        }

        // The scope of every write, as the folded bound of each enclosing loop
        // (`None` for a run-time bound). A read pairs with the writer scope that
        // encloses it: the k loop on both sides folds to the same `None`, while the
        // peel and the subblock loops name their constants. Positions say nothing
        // -- `add_movers` emits all reader copies before all compute ops.
        for (_, (cb, stack, _, _)) in &p.write_info {
            let path = stack
                .iter()
                .map(|loop_op| scope_key(self, *loop_op))
                .collect::<Result<Vec<Option<i32>>, ttStatus>>()?;
            p.producer_paths.entry(*cb).or_default().push(path);
        }
        Ok(p)
    }

    /// The block: the pages one circular-buffer operation of a cb moves. A `copy` moves the
    /// page it names; a block `load`/`store` moves its `m * n` tile pages, all
    /// at the circular-buffer operation's base. tt-metal's reader reserves a block, issues every
    /// read of it, barriers once and pushes once
    /// (`reader_bmm_tile_layout.cpp:76-113`), and its compute waits the same
    /// block and walks the tiles by index (`bmm_large_block_zm.cpp:46-126`).
    ///
    /// The block is one number for the cb, not one per side: the write pointer
    /// and the read pointer only stay in step if both advance the same amount
    /// per circular-buffer operation. It is the highest page either side names; a page index that
    /// is a loop value names no maximum, so such a cb takes the other side's
    /// count.
    fn derive_blocks(
        &mut self,
        write_info: &BTreeMap<OpId, (OpId, Vec<OpId>, Option<u32>, bool)>,
        consumers: &[Consumer],
        block: &mut BTreeMap<OpId, u32>,
    ) -> Result<(), ttStatus> {
        // The named extent and the pages one access of the side moves. The moves
        // count resolves a cb whose every page index is a loop value: the walk
        // still hands off `moves` pages at a time, so the block is that count.
        let named_pages =
            |pages: &[(OpId, Option<u32>, u32)]| -> BTreeMap<OpId, (Option<u32>, u32)> {
                let mut named: BTreeMap<OpId, (Option<u32>, u32)> = BTreeMap::new();
                for (cb, page, moves) in pages {
                    let entry = named.entry(*cb).or_insert((None, 0));
                    entry.1 = entry.1.max(*moves);
                    // An access whose page index is a loop value names no maximum, but
                    // it does not erase the pages another access on the same side does
                    // name: the block is the extent the side names, and the unknown
                    // walk stays inside it. A side whose every access is unknown is
                    // `None`, and then the other side's extent is the cb's.
                    if let Some(p) = page {
                        let known = entry.0.unwrap_or(0);
                        entry.0 = Some(known.max(p.saturating_add(*moves)));
                    }
                }
                named
            };
        let write_pages = named_pages(
            &write_info
                .iter()
                .map(|(at, (cb, _, page, _))| Ok((*cb, *page, access_pages(self, *at)?)))
                .collect::<Result<Vec<_>, ttStatus>>()?,
        );
        let read_pages = named_pages(
            &consumers
                .iter()
                .map(|consumer| Ok((consumer.cb, consumer.page, access_pages(self, consumer.at)?)))
                .collect::<Result<Vec<_>, ttStatus>>()?,
        );
        {
            let cbs: BTreeSet<OpId> = write_pages
                .keys()
                .chain(read_pages.keys())
                .copied()
                .collect();
            for cb in cbs {
                self.refuse_two_producer_roles(cb, write_info, consumers)?;
                let (written, write_moves) = write_pages.get(&cb).copied().unwrap_or((None, 0));
                let (read, read_moves) = read_pages.get(&cb).copied().unwrap_or((None, 0));
                let pages = match (written, read) {
                    // Both sides name pages: the same block on both, or the two
                    // pointers would advance by different amounts. A **ring** is
                    // the one form that legitimately names two extents: its
                    // write side is the constant prologue (`d - 1` entries) and
                    // its read side is an epilogue that sweeps the whole ring, so
                    // the two differ by construction (`write block 3 != read 4`,
                    // card 2026-12-09). `ring_shape` is the rule that owns that
                    // shape; ask it before refusing, and let its prologue extent
                    // be the block `fold_ring_wraps` then consumes.
                    (Some(a), Some(b)) if a != b => {
                        let ring = match *self.at(cb) {
                            Op::Cb { len, .. } => self
                                .ring_shape(cb, a, len, write_info)?
                                .or(self.ring_shape(cb, b, len, write_info)?),
                            _ => None,
                        };
                        if let Some(ring) = ring {
                            block.insert(cb, ring.prologue);
                            continue;
                        }
                        eprintln!("libskamandros: cb {cb}: write block {a} != read {b}");
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                    (Some(a), Some(_)) => a,
                    // One side's page index is a loop value: the other side's
                    // named extent is the block. The walk that names no page reads
                    // inside it, one access at a time; it does not shrink the
                    // block the producer reserved and published in one circular-buffer operation.
                    (Some(a), None) | (None, Some(a)) => a,
                    // Both sides walk pages by a loop value. Each circular-buffer operation still
                    // moves its access's page count, and the two sides must agree
                    // on it or the read and write pointers drift.
                    (None, None) => {
                        // One side can be **absent**, not merely unnamed: a
                        // truncated body's tail stage writes pages nothing
                        // reads yet (`fused_upto(v, 1|2)` after its publish), or
                        // a copy-only page is read and never written. A page
                        // set with no reader has no circular-buffer operation to place, so it
                        // takes no block; refusing it made every prefix body
                        // uncompilable (`cb 53 walks pages by a loop value on
                        // both sides with 1/0 pages per access`).
                        if read_moves == 0 || write_moves == 0 {
                            continue;
                        }
                        if write_moves != read_moves {
                            // The producer's block is the unit even when its
                            // page index is a loop value: a 4-page `store` of
                            // a subblock is read by four 1-page writer copies
                            // from the same slot, exactly as the constant-index
                            // form (where `(Some, None)` already takes the
                            // producer's extent). One reserve/push of
                            // `write_moves` and one wait/pop of the same count
                            // keep the pointers together; only a producer that
                            // moves fewer pages than the reader cannot work.
                            if write_moves == 0
                                || read_moves == 0
                                || write_moves < read_moves
                                || write_moves % read_moves != 0
                            {
                                eprintln!(
                                    "libskamandros: cb {cb} walks pages by a loop value on both sides with {write_moves}/{read_moves} pages per access"
                                );
                                return Err(ttStatus::TT_ERROR_CB_BLOCK);
                            }
                        }
                        write_moves
                    }
                };
                if pages > 1 {
                    // A block larger than the cb could never be handed off: no
                    // reserve of that many pages can pass against this depth,
                    // so the fusion must refuse here, loudly, rather than stamp
                    // a block the parser refuses and let `verify` report the
                    // pass's own program as an internal bug.
                    let len = match *self.at(cb) {
                        Op::Cb { len, .. } => len,
                        _ => {
                            eprintln!("libskamandros: sync_cbs: cb {cb} is not a cb");
                            return Err(ttStatus::TT_INTERNAL_BUG);
                        }
                    };
                    if pages > len {
                        eprintln!(
                            "libskamandros: cb {cb} block {pages} > {len} pages: the accesses name a wider block than the cb holds (written {written:?} x {write_moves}, read {read:?} x {read_moves})"
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                    block.insert(cb, pages);
                }
            }
        }
        Ok(())
    }

    /// One CB has one producer **role**.
    ///
    /// tt-metal's cb API is one producing thread per cb ("one thread pushes a
    /// cb, never two", `tt_metal/hw/inc/api/cb_api.h:110-120`, quoted at
    /// `insert_accesses` below): the reader fills a page from DRAM, the pack
    /// writes one from `Dst`, and the circular-buffer operation model — one reserve/push pair and
    /// one wait/pop pair per (cb, body) — has no way to describe a page that
    /// both roles write. A body that does it anyway is the recorded deadlock:
    /// `src/kernels/blocks.rs`'s `dense_band_residual_program` states it —
    /// "an unpack-read then pack-write of one slot is the CB circular-buffer operation this
    /// compiler deadlocks on" — and it is what the conv de-interleave's
    /// transpose body hit on the card (`TT_ERROR_FIRMWARE_TIMEOUT`,
    /// tile (1,2), generation 2580, ack `0x4070c` static at the previous
    /// generation, `status 0xb97e0000` and panic `0x3d010000` **not** in
    /// `mailbox::status` / `mailbox::panic_code`, i.e. the tile never ran the
    /// generation and no firmware panic happened; the body is
    /// `copy %bin[0] = %ps[%p]; load %x = %bin[0]; store %bin[0] = %y;
    /// copy %po[%p] = %bin[0]`).
    ///
    /// The repair is the caller's and is one line: the pack gets its own page
    /// (`%bo`), which is what every other body in the tree does. An `expand`
    /// fan-out is exempt — it publishes its l1_semaphore and the old rules own it
    /// (`ring_shape` states the same exemption).
    ///
    /// Refused at compile time, before any core is released, and the check costs
    /// one pass over the probe's write list at compile time (no launch cost).
    fn refuse_two_producer_roles(
        &self,
        cb: OpId,
        write_info: &BTreeMap<OpId, (OpId, Vec<OpId>, Option<u32>, bool)>,
        consumers: &[Consumer],
    ) -> Result<(), ttStatus> {
        // The write list's own flag already says which side wrote: `copy` is
        // the mover's NoC read, `store` is the packer's L1 write (`write_info`).
        let mut reader = false;
        let mut pack = false;
        let mut fill = false;
        for (at, (wcb, _, _, _)) in write_info {
            if *wcb != cb {
                continue;
            }
            match *self.at(*at) {
                Op::Copy { .. } => reader = true,
                Op::Store { .. } => pack = true,
                Op::FillCb { .. } => fill = true,
                _ => {}
            }
        }
        // The mover reading the page back is what makes the two publishers
        // illegal: the packed value has to cross L1 to the reader, so the page
        // needs a push from the pack, while the reader already publishes it.
        // One page, two publishes, one wait — that is the deadlock.
        //   - pack then copy-out (`store %bo; copy %out = %bo`) has no reader
        //     write: legal, and every body in the tree does it.
        //   - reader fill then a dead store of the same page has no mover read
        //     of the packed value: legal (a dead write), and the compiler
        //     ignores it.
        //   - both: refused.
        let mover_reads = consumers.iter().any(|c| c.cb == cb && c.writer);
        let _ = fill;
        if reader && pack && mover_reads {
            let name = self.names.get(&cb).map(String::as_str).unwrap_or("?");
            eprintln!(
                "libskamandros: cb {cb} ({name}) is written by more than one producer role \
                 ({}{}{}): a page is filled either by the reader (`copy`) or by the pack \
                 (`store`), never both — give the pack its own page",
                if reader { "reader-copy " } else { "" },
                if pack { "pack-store " } else { "" },
                if fill { "fill " } else { "" },
            );
            return Err(ttStatus::TT_ERROR_CB_BLOCK);
        }
        Ok(())
    }

    /// The `k mod D` ring-wrap rule.
    ///
    /// A ring cb holds `d` entries of `r` pages (`len = d * r`). The program
    /// fills entries `0..d - 1` once (the prologue, constant indices), then
    /// each entry step issues the entry `d - 1` ahead as one channel run of
    /// `r` pages and consumes the entry the window just freed:
    /// producer slot `(k + d - 1) mod d` against consumer slot `k mod d`.
    /// The wrapped producer index is the consumed entry revisited, not a new
    /// page, so the steady-state writes name no extent and the block machinery
    /// would count them as zero (`cb 22 writes 0/8`).
    ///
    /// What this claims, and what keeps two live entries from overlapping:
    ///
    /// - the prologue covers exactly pages `0..(d-1)*r`, each once;
    /// - every entry step publishes exactly `r` pages and consumes exactly
    ///   `r` pages, so each trip is net zero and the only residency is the
    ///   prologue, which fits because `(d-1)*r < d*r = len`;
    /// - the producer entry leads the consumer entry by exactly `d - 1`
    ///   modulo `d` (the same induction, the same modulus, `(cp - cc) mod d
    ///   == d - 1`), so a step overwrites an entry only after the trip that
    ///   consumed it. Any other distance — including producer and consumer on
    ///   the same slot — is refused loudly here, not miscounted.
    ///
    /// The circular-buffer operations are per access (one reserve/push per write, one wait/pop
    /// per read, sized by the pages the access moves), and the balance proves
    /// the steady state cancels exactly once the prologue pushes are set
    /// aside (their residency is the capacity check above, not a leak: every
    /// overwrite follows a consume by the distance rule).
    fn fold_ring_wraps(&mut self, p: &mut Placement) -> Result<(), ttStatus> {
        let cbs: Vec<(OpId, u32, u32)> = p
            .block
            .iter()
            .map(|(cb, block)| {
                let len = match *self.at(*cb) {
                    Op::Cb { len, .. } => len,
                    _ => 0,
                };
                (*cb, *block, len)
            })
            .collect();
        for (cb, stated, len) in cbs {
            let Some(ring) = self.ring_shape(cb, stated, len, &p.write_info)? else {
                continue;
            };
            let (r, prologue_pages) = (ring.r, ring.prologue);
            let d = len / r;
            // The steady writes' own stack; the entry loop is its innermost
            // loop. The producer induction below must be that loop itself.
            let steady_stack = p
                .write_info
                .iter()
                .filter(|(_, (wcb, _, page, _))| *wcb == cb && page.is_none())
                .map(|(_, (_, stack, _, _))| stack.clone())
                .next()
                .ok_or(ttStatus::TT_INTERNAL_BUG)?;
            let entry_loop = *steady_stack.last().ok_or(ttStatus::TT_INTERNAL_BUG)?;
            if !matches!(*self.at(entry_loop), Op::Loop { .. }) {
                continue;
            }
            // Bound keys compare structurally across the mover's per-segment
            // rebuilds; two loops with the same key count the same trips.
            let mut bounds = Bounds::default();
            let mut steady_keys: Vec<u32> = Vec::new();
            for loop_op in &steady_stack {
                steady_keys.push(bounds.key(
                    self,
                    match *self.at(*loop_op) {
                        Op::Loop { bound, .. } => bound,
                        _ => return Err(ttStatus::TT_INTERNAL_BUG),
                    },
                )?);
            }
            // The producer and consumer slot formulas, traced off their index
            // expressions. Both must be `(ind + c) mod d` on the same trip
            // count; anything else is not a wrap.
            let mut producer: Option<(u32, Option<i32>, i32)> = None;
            let mut traced = true;
            let mut within: BTreeSet<u32> = BTreeSet::new();
            for (at, (wcb, _, page, _)) in &p.write_info {
                if *wcb != cb || page.is_some() {
                    continue;
                }
                let dst = match *self.at(*at) {
                    Op::Copy { dst_offset, .. } => dst_offset,
                    Op::Store { offset, .. } => offset,
                    _ => {
                        traced = false;
                        break;
                    }
                };
                let Some(slot) = self.trace_ring_slot(dst, r) else {
                    // Not a wrapped slot: not a ring, leave it to the old rules.
                    traced = false;
                    break;
                };
                if slot.modulus != d as i32 || slot.ind != entry_loop || !slot.lanes.is_empty() {
                    eprintln!(
                        "libskamandros: sync_cbs: cb {cb} ring producer slot at {at} is not one entry step"
                    );
                    return Err(ttStatus::TT_ERROR_CB_BLOCK);
                }
                if slot.within < 0 || slot.within >= i64::from(r) {
                    eprintln!(
                        "libskamandros: sync_cbs: cb {cb} ring producer is outside its entry at {at}"
                    );
                    return Err(ttStatus::TT_ERROR_CB_BLOCK);
                }
                within.insert(slot.within as u32);
                let entry = bounds.key(
                    self,
                    match *self.at(slot.ind) {
                        Op::Loop { bound, .. } => bound,
                        _ => return Err(ttStatus::TT_INTERNAL_BUG),
                    },
                )?;
                let key = (entry, slot.bound, slot.shift);
                match &producer {
                    Some(seen) if *seen != key => {
                        eprintln!(
                            "libskamandros: sync_cbs: cb {cb} ring producer moves between slots at {at}"
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                    _ => producer = Some(key),
                }
            }
            if !traced {
                continue;
            }
            let Some((producer_entry, producer_bound, cp)) = producer else {
                continue;
            };
            if producer_entry != steady_keys[steady_keys.len() - 1] {
                eprintln!(
                    "libskamandros: sync_cbs: cb {cb} ring producer does not count the entry loop"
                );
                return Err(ttStatus::TT_ERROR_CB_BLOCK);
            }
            if within.len() != r as usize || within.iter().copied().ne(0..r) {
                eprintln!(
                    "libskamandros: sync_cbs: cb {cb} ring producer does not cover one entry"
                );
                return Err(ttStatus::TT_ERROR_CB_BLOCK);
            }
            let mut consumer: Option<(u32, Option<i32>, i32)> = None;
            let mut coverage: u64 = 0;
            for read in &p.consumers {
                if read.cb != cb {
                    continue;
                }
                let Some(offset) = (match *self.at(read.at) {
                    Op::Load { offset, .. } => Some(offset),
                    Op::Copy { src_offset, .. } => Some(src_offset),
                    _ => None,
                }) else {
                    continue;
                };
                let Some(slot) = self.trace_ring_slot(offset, r) else {
                    continue;
                };
                if slot.modulus != d as i32 {
                    continue;
                }
                // The read sits at or below the entry loop, on the same trip
                // counts (bound keys, not op ids: the movers rebuild every
                // loop per segment). The loops below the entry loop all fold,
                // and their trips multiply into the entry's pages.
                if read.stack.len() < steady_stack.len() {
                    eprintln!(
                        "libskamandros: sync_cbs: cb {cb} ring read at {} is outside the entry loop",
                        read.at
                    );
                    return Err(ttStatus::TT_ERROR_CB_BLOCK);
                }
                for (i, _loop_op) in steady_stack.iter().enumerate() {
                    let read_key = bounds.key(
                        self,
                        match *self.at(read.stack[i]) {
                            Op::Loop { bound, .. } => bound,
                            _ => return Err(ttStatus::TT_INTERNAL_BUG),
                        },
                    )?;
                    if read_key != steady_keys[i] {
                        eprintln!(
                            "libskamandros: sync_cbs: cb {cb} ring read at {} is outside the entry loop",
                            read.at
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                }
                if slot.ind != read.stack[steady_stack.len() - 1] {
                    eprintln!(
                        "libskamandros: sync_cbs: cb {cb} ring consumer at {} does not count the entry loop",
                        read.at
                    );
                    return Err(ttStatus::TT_ERROR_CB_BLOCK);
                }
                let mut trips: u64 = 1;
                for loop_op in &read.stack[steady_stack.len()..] {
                    if !slot.lanes.contains(loop_op) {
                        eprintln!(
                            "libskamandros: sync_cbs: cb {cb} ring read at {} walks outside its slot",
                            read.at
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                    let Some(bound) = self.const_i32(match *self.at(*loop_op) {
                        Op::Loop { bound, .. } => bound,
                        _ => return Err(ttStatus::TT_INTERNAL_BUG),
                    }) else {
                        eprintln!(
                            "libskamandros: sync_cbs: cb {cb} ring read at {} walks an unbounded loop",
                            read.at
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    };
                    if bound <= 0 {
                        eprintln!(
                            "libskamandros: sync_cbs: cb {cb} ring read at {} walks a non-positive loop",
                            read.at
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                    trips = trips
                        .checked_mul(bound as u64)
                        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                }
                for lane in &slot.lanes {
                    if !read.stack[steady_stack.len()..].contains(lane) {
                        eprintln!(
                            "libskamandros: sync_cbs: cb {cb} ring slot at {} names a loop outside its stack",
                            read.at
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                    if *lane == entry_loop {
                        eprintln!(
                            "libskamandros: sync_cbs: cb {cb} ring consumer walks its own entry loop in the slot at {}",
                            read.at
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                }
                if slot.within < 0 || slot.within >= i64::from(r) {
                    eprintln!(
                        "libskamandros: sync_cbs: cb {cb} ring consumer is outside its entry at {}",
                        read.at
                    );
                    return Err(ttStatus::TT_ERROR_CB_BLOCK);
                }
                coverage = coverage
                    .checked_add(
                        u64::from(access_pages(self, read.at)?)
                            .checked_mul(trips)
                            .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?,
                    )
                    .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                let entry = bounds.key(
                    self,
                    match *self.at(slot.ind) {
                        Op::Loop { bound, .. } => bound,
                        _ => return Err(ttStatus::TT_INTERNAL_BUG),
                    },
                )?;
                let key = (entry, slot.bound, slot.shift);
                match &consumer {
                    Some(seen) if *seen != key => {
                        eprintln!(
                            "libskamandros: sync_cbs: cb {cb} ring consumer moves between slots at {}",
                            read.at
                        );
                        return Err(ttStatus::TT_ERROR_CB_BLOCK);
                    }
                    _ => consumer = Some(key),
                }
            }
            let Some((consumer_entry, consumer_bound, cc)) = consumer else {
                // No wrapped read: not a ring, leave it to the old rules.
                continue;
            };
            if coverage != u64::from(r) {
                eprintln!(
                    "libskamandros: sync_cbs: cb {cb} ring entry step consumes {coverage} pages, not {r}"
                );
                return Err(ttStatus::TT_ERROR_CB_BLOCK);
            }
            if producer_entry != consumer_entry || producer_bound != consumer_bound {
                eprintln!(
                    "libskamandros: sync_cbs: cb {cb} ring producer and consumer count different trips"
                );
                return Err(ttStatus::TT_ERROR_CB_BLOCK);
            }
            let ahead = (cp - cc).rem_euclid(d as i32);
            if ahead != d as i32 - 1 {
                eprintln!(
                    "libskamandros: sync_cbs: cb {cb} ring producer leads consumer by {ahead} entries, not {}: two live entries overlap",
                    d as i32 - 1,
                );
                return Err(ttStatus::TT_ERROR_CB_BLOCK);
            }
            // The ring owns this cb now: drop the block the constant prologue
            // named (the steady state wraps inside it) and place per-access
            // circular-buffer operations instead.
            p.block.remove(&cb);
            p.rings.insert(
                cb,
                Ring {
                    r,
                    prologue: prologue_pages,
                },
            );
            // The circular-buffer operations. A constant page index is honoured by the
            // lowering on top of the write pointer (`copy_to`: the index is
            // the only thing that places the page), so constant writes publish
            // as one reservation over their consecutive run — per-write
            // reserve/push pairs would advance the pointer under the index and
            // count every page twice (the rolling prologue landed on pages
            // 0,2,4,..,14 of a 12-page ring). The steady state's indices are
            // dynamic, so the pointer places each page and every write keeps
            // its own pair.
            let mut writes: Vec<(OpId, u32, bool)> = Vec::new();
            for (at, (wcb, _, page, _)) in &p.write_info {
                if *wcb != cb {
                    continue;
                }
                writes.push((*at, access_pages(self, *at)?, page.is_some()));
            }
            writes.sort_by_key(|(at, _, _)| p.position.get(at).copied().unwrap_or(usize::MAX));
            let mut run: Vec<(OpId, u32)> = Vec::new();
            let flush = |run: &mut Vec<(OpId, u32)>, edits: &mut Vec<(OpId, Op, bool)>| {
                let total: u32 = run.iter().map(|(_, n)| n).sum();
                if total == 0 {
                    return;
                }
                let first = run.first().map(|(at, _)| *at).unwrap();
                let last = run.last().map(|(at, _)| *at).unwrap();
                edits.push((first, Op::Reserve { cb, n: total }, true));
                edits.push((last, Op::Push { cb, n: total }, false));
                run.clear();
            };
            for (at, n, constant) in writes {
                if constant {
                    run.push((at, n));
                } else {
                    flush(&mut run, &mut p.edits);
                    p.edits.push((at, Op::Reserve { cb, n }, true));
                    // A steady write publishes one body later, at the end of
                    // the loop it feeds. The push is the read barrier: placed
                    // at the copy it waits for that read before the body's
                    // compute has run, so a ring's prefetch buys nothing (the
                    // launch is then one DRAM round trip per K step). At the
                    // body's end the same barrier waits for the page that was
                    // issued before this body's compute, which is tt-metal's
                    // reader-ahead-by-one-stage: `cb_reserve_back`,
                    // `noc_async_read` for the next block, the compute of the
                    // current one, then `noc_async_read_barrier` +
                    // `cb_push_back` (`reader_bmm_tile_layout.cpp`).
                    let end = p
                        .write_info
                        .get(&at)
                        .and_then(|(_, stack, _, _)| stack.last().copied())
                        .and_then(|inner| p.end_of.get(&inner).copied());
                    match end {
                        Some(end) => p.edits.push((end, Op::Push { cb, n }, true)),
                        None => p.edits.push((at, Op::Push { cb, n }, false)),
                    }
                }
            }
            flush(&mut run, &mut p.edits);
            for read in &p.consumers {
                if read.cb != cb {
                    continue;
                }
                let n = access_pages(self, read.at)?;
                p.edits.push((read.at, Op::Wait { cb, n }, true));
                let depth = read.stack.len();
                let pop_at = if read.writer || !p.last_src.contains_key(&read.at) {
                    read.at
                } else {
                    let (reader, stack) = &p.last_src[&read.at];
                    match stack.get(depth) {
                        Some(outer) => {
                            let Some(&end) = p.end_of.get(outer) else {
                                eprintln!("libskamandros: sync_cbs: a read's loop has no end");
                                return Err(ttStatus::TT_INTERNAL_BUG);
                            };
                            end
                        }
                        None => *reader,
                    }
                };
                p.edits.push((pop_at, Op::Pop { cb, n }, false));
            }
        }
        Ok(())
    }

    /// Whether a cb is ring-shaped: a stated block the constant prologue
    /// covers exactly, inside a strictly longer ring with room to rotate.
    /// Returns the entry size and the prologue pages, or `None` when the old
    /// rules own the cb.
    fn ring_shape(
        &self,
        cb: OpId,
        stated: u32,
        len: u32,
        write_info: &BTreeMap<OpId, (OpId, Vec<OpId>, Option<u32>, bool)>,
    ) -> Result<Option<Ring>, ttStatus> {
        let mut pages = vec![false; stated as usize];
        let mut steady: Vec<OpId> = Vec::new();
        let mut steady_stack: Option<Vec<OpId>> = None;
        let mut moved: u64 = 0;
        for (at, (wcb, stack, page, _)) in write_info {
            if *wcb != cb {
                continue;
            }
            if matches!(*self.at(*at), Op::Expand { .. } | Op::ExpandPull { .. }) {
                // The fan-out publishes, not the ring: the old rules own it.
                return Ok(None);
            }
            match page {
                Some(page) => {
                    let n = u64::from(access_pages(self, *at)?);
                    for i in *page..page.saturating_add(n as u32) {
                        if i >= stated {
                            return Ok(None);
                        }
                        pages[i as usize] = true;
                    }
                }
                None => {
                    match &steady_stack {
                        Some(seen) if *seen != *stack => return Ok(None),
                        _ => steady_stack = Some(stack.clone()),
                    }
                    steady.push(*at);
                    moved = moved
                        .checked_add(u64::from(access_pages(self, *at)?))
                        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                }
            }
        }
        if steady.is_empty() || !pages.iter().all(|covered| *covered) {
            return Ok(None);
        }
        if len <= stated || stated == 0 {
            return Ok(None);
        }
        let r = len - stated;
        if len % r != 0 {
            return Ok(None);
        }
        let d = len / r;
        if d < 2 || stated != (d - 1) * r || moved != u64::from(r) {
            return Ok(None);
        }
        Ok(Some(Ring {
            r,
            prologue: stated,
        }))
    }

    /// Peel `add`/`sub` of constants and of loop inductions off a slot value.
    /// Returns the remaining base, the constant folded off, and the induction
    /// loops peeled (the within-entry lane).
    fn strip_addends(&self, mut value: OpId) -> (OpId, i64, Vec<OpId>) {
        let mut folded: i64 = 0;
        let mut lanes: Vec<OpId> = Vec::new();
        loop {
            let Op::Binary { op, a, b } = *self.at(value) else {
                break;
            };
            match op {
                BOp::Add => {
                    if let Some(c) = self.const_i32(a) {
                        folded += i64::from(c);
                        value = b;
                    } else if let Some(c) = self.const_i32(b) {
                        folded += i64::from(c);
                        value = a;
                    } else if matches!(*self.at(a), Op::Loop { .. }) {
                        lanes.push(a);
                        value = b;
                    } else if matches!(*self.at(b), Op::Loop { .. }) {
                        lanes.push(b);
                        value = a;
                    } else {
                        break;
                    }
                }
                BOp::Sub => {
                    if let Some(c) = self.const_i32(b) {
                        folded -= i64::from(c);
                        value = a;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        (value, folded, lanes)
    }

    /// A ring slot index: `((ind + shift) mod d) * r + within`, where `ind`
    /// is the entry loop's induction. Returns the induction, its folded
    /// bound, the modulus, the shift, the within-entry offset and the peeled
    /// lane loops.
    fn trace_ring_slot(&self, value: OpId, r: u32) -> Option<RingSlot> {
        let (base, within, lanes) = self.strip_addends(value);
        let entry = match *self.at(base) {
            Op::Binary { op: BOp::Mul, a, b } => {
                if self.const_i32(a) == Some(r as i32) {
                    b
                } else if self.const_i32(b) == Some(r as i32) {
                    a
                } else {
                    return None;
                }
            }
            _ if r == 1 => base,
            _ => return None,
        };
        let Op::Binary { op: BOp::Mod, a, b } = *self.at(entry) else {
            return None;
        };
        let d = self.const_i32(b)?;
        let (ind, shift, inner) = self.strip_addends(a);
        if !inner.is_empty() {
            return None;
        }
        if !matches!(*self.at(ind), Op::Loop { .. }) {
            return None;
        }
        let Ok(shift) = i32::try_from(shift) else {
            return None;
        };
        let bound = self.const_i32(match *self.at(ind) {
            Op::Loop { bound, .. } => bound,
            _ => return None,
        });
        Some(RingSlot {
            ind,
            bound,
            modulus: d,
            shift,
            within,
            lanes,
        })
    }

    /// A block's circular-buffer operation lives in the scope that publishes the block, not in
    /// the loops below it: the `expand` that fans the reservation out sits at
    /// the block's own scope while the pages are filled by the walk under it.
    /// A run is the writes that fill one block, ending at its publish (the
    /// `expand`, or the write that reaches the block's last page); the peeled
    /// prologue and epilogue are runs of their own because each publishes its
    /// own block.
    fn build_runs(
        &mut self,
        consumers: &[Consumer],
        producer_paths: &BTreeMap<OpId, Vec<Vec<Option<i32>>>>,
        write_info: &BTreeMap<OpId, (OpId, Vec<OpId>, Option<u32>, bool)>,
        end_of: &BTreeMap<OpId, OpId>,
        position: &BTreeMap<OpId, usize>,
        block: &mut BTreeMap<OpId, u32>,
        runs: &mut BTreeMap<OpId, Vec<Run>>,
        publish_paths: &mut BTreeMap<OpId, Vec<Vec<Option<i32>>>>,
    ) -> Result<(), ttStatus> {
        {
            // A block whose producing loops all end before the reading loop is a
            // fill: the pages are written once and read afterwards. It is the same
            // produced block as an `expand`'s, resolved by scope: the block's scope
            // is the loops the writer and the first reader share, the produced
            // pages are the writes' access counts times their trip counts, and the
            // block is published by one write run -- one Reserve before the first
            // producing loop, one Push after the last.
            //
            // tt-metal stages a whole block this way: one
            // `cb_reserve_back`/`cb_push_back` pair around the fill and one
            // `cb_wait_front`/`cb_pop_front` pair on the consumer
            // (`reader_bmm_tile_layout.cpp:76-113`, `bmm_large_block_zm.cpp:46-126`),
            // with one pushing thread per cb (`cb_api.h:116-120`). The proof is
            // program order plus capacity: every producing loop ends before the
            // first reading loop starts, the pushes are no more than `len`, and the
            // consumer's one pop releases exactly the pages it waited for.
            let mut fill_runs: BTreeMap<OpId, Vec<Run>> = BTreeMap::new();
            {
                // The producer scopes the consumers take their pages from, per cb.
                let mut decided: BTreeMap<OpId, (u32, OpId, OpId, Vec<OpId>)> = BTreeMap::new();
                for consumer in consumers {
                    let read_keys = consumer
                        .stack
                        .iter()
                        .map(|loop_op| scope_key(self, *loop_op))
                        .collect::<Result<Vec<Option<i32>>, ttStatus>>()?;
                    let Some(paths) = producer_paths.get(&consumer.cb) else {
                        continue;
                    };
                    // A write at the read's own scope or above it is the ancestor
                    // form, not a fill: the block machinery below already orders
                    // it.
                    let ancestor = (0..=read_keys.len()).rev().find(|depth| {
                        paths
                            .iter()
                            .any(|path| path.len() == *depth && path[..] == read_keys[..*depth])
                    });
                    if ancestor.is_some() {
                        continue;
                    }
                    let (branch_ids, _branch_end_ids) = branch_loops(self);
                    let mut branch_pages: BTreeMap<Vec<OpId>, u32> = BTreeMap::new();
                    let mut depth: Option<usize> = None;
                    let mut branch_fill: Option<OpId> = None;
                    let mut pages = 0u32;
                    let mut loops: BTreeSet<OpId> = BTreeSet::new();
                    let mut not_a_fill: Option<&str> = None;
                    for (at, (wcb, stack, _, _)) in write_info {
                        if *wcb != consumer.cb {
                            continue;
                        }
                        let mut common = 0usize;
                        while common < stack.len() && common < consumer.stack.len() {
                            // Loop identity is segment-local: `add_movers`
                            // rebuilds every loop per segment, so a producer
                            // loop and its consumer never share an `OpId`.
                            // The bound is what trips the same number of
                            // times, and bounds live in the prologue, which
                            // the mover shares, never duplicates.
                            if !same_scope(self, stack[common], consumer.stack[common])? {
                                break;
                            }
                            common += 1;
                        }
                        // The write must be in a loop below the shared scope; the
                        // read may sit directly in that scope, which is tt-metal's
                        // compute side (`cb_wait_front(cb, block_tiles)` then
                        // `block_w` unrolled tile reads, `bmm_large_block_zm.cpp:46-126`).
                        if common >= stack.len() {
                            not_a_fill = Some("a write is not in a loop below the read's scope");
                            continue;
                        }
                        match depth {
                            Some(seen) if seen != common => {
                                not_a_fill = Some("the cb's writes do not share one fill scope");
                            }
                            _ => depth = Some(common),
                        }
                        let producer_loop = stack[common];
                        let Some(&publish) = end_of.get(&producer_loop) else {
                            not_a_fill = Some("the producer loop has no end");
                            continue;
                        };
                        // The fill must end before the first read: the reading loop
                        // when the read is nested below the block's scope, the read
                        // itself when the read sits directly in it.
                        let read_at = consumer.stack.get(common).copied().unwrap_or(consumer.at);
                        let (Some(&after), Some(&before)) =
                            (position.get(&publish), position.get(&read_at))
                        else {
                            return Err(ttStatus::TT_INTERNAL_BUG);
                        };
                        if after >= before {
                            // Loop-carried: the producer sits *after* the read
                            // in the same body, so the read consumes the
                            // previous trip's write and the body's own trip
                            // ordering paces it -- the cb form of `reg_sync`'s
                            // Wrap accounting. tt-metal's `intermed0` is
                            // exactly this: a page the packer adds into on every
                            // k trip and the next trip reads back.
                            // Loop-carried, whatever the depth of the branch
                            // bodies around it: the producer sits after the read
                            // in the same body, so the read consumes the previous
                            // trip's write and the body's trip ordering paces it
                            // (the cb form of `reg_sync`'s Wrap). tt-metal's
                            // `intermed0` is this page: added into on every k trip
                            // and read back by the next.
                            let _ = producer_loop;
                        }
                        let mut moved = access_pages(self, *at)?;
                        for loop_op in &stack[common..] {
                            match scope_key(self, *loop_op)? {
                                Some(bound) if bound > 0 => {
                                    moved = moved
                                        .checked_mul(bound as u32)
                                        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                                }
                                // A trip count that does not fold is a launch
                                // scalar (the k-block count): the fill is
                                // sized for one trip and the ring is given
                                // the pages its schedule needs by
                                // `deadlock::check`, which already sizes a
                                // loop-carried cb per trip. Refusing here
                                // forced the program to be peeled so the fill
                                // sat outside the runtime loop
                                // (`bmm_large_block_zm_fused_bias_activation_metal2.cpp`
                                // writes one k body and branches on
                                // `enable_reload`/`last_out`).
                                _ => break,
                            }
                        }
                        // Sibling branches are alternatives, not a sum: the
                        // first block initializes the page and every other one
                        // adds into it, so the fill is one page set, not two.
                        // Group by the stack with the branch loops removed and
                        // take the widest branch.
                        let mut key: Vec<OpId> = Vec::new();
                        for loop_op in &stack[..common] {
                            key.push(*loop_op);
                        }
                        let mut branched = false;
                        for loop_op in &stack[common..] {
                            if branch_ids.contains(loop_op) {
                                branched = true;
                            } else {
                                key.push(*loop_op);
                            }
                        }
                        // The innermost branch body around the publishing write,
                        // below the fill's scope: tt-metal's
                        // `if (last_out) { reserve; pack; push }` puts the
                        // whole circular-buffer operation *inside* the branch,
                        // so it runs once per out block, not once per trip.
                        if let Some(inner) = stack[common.min(stack.len())..]
                            .iter()
                            .rev()
                            .find(|l| branch_ids.contains(l))
                            .copied()
                        {
                            branch_fill = Some(inner);
                        }
                        if branched {
                            let entry = branch_pages.entry(key).or_insert(0);
                            *entry = (*entry).max(moved);
                        } else {
                            pages = pages
                                .checked_add(moved)
                                .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                        }
                        loops.insert(producer_loop);
                    }
                    let Some(common) = depth else {
                        eprintln!(
                            "libskamandros: cb {} ({:?}) is read at {} but no producing loop ends before it; a fill needs the writing loop to finish first (cb_api.h:116-120: one thread pushes a cb)",
                            consumer.cb,
                            self.names.get(&consumer.cb),
                            consumer.at
                        );
                        return Err(ttStatus::TT_TODO_CB_READ_OUTSIDE_LOOP);
                    };
                    if let Some(reason) = not_a_fill {
                        eprintln!(
                            "libskamandros: cb {} ({:?}) is read at {} but is not a fill: {reason}",
                            consumer.cb,
                            self.names.get(&consumer.cb),
                            consumer.at
                        );
                        return Err(ttStatus::TT_TODO_CB_READ_OUTSIDE_LOOP);
                    }
                    let len = match *self.at(consumer.cb) {
                        Op::Cb { len, .. } => len,
                        _ => 0,
                    };
                    pages = pages.checked_add(
                        branch_pages.values().copied().max().unwrap_or(0),
                    ).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                    if pages == 0 || pages > len {
                        eprintln!(
                            "libskamandros: cb {} ({:?}) is filled with {pages} pages into a cb of len {len}; a fill is written once and must fit",
                            consumer.cb,
                            self.names.get(&consumer.cb),
                        );
                        return Err(ttStatus::TT_ERROR_CB_UNBALANCED);
                    }
                    // A publishing write inside a branch fills inside that
                    // branch; otherwise the fill is the enclosing loop.
                    let (first, last) = match branch_fill {
                        Some(branch) => {
                            let end = *end_of.get(&branch).ok_or_else(|| {
                                crate::status::internal_bug(
                                    "sync_cbs: a branch fill has no end",
                                )
                            })?;
                            (branch, end)
                        }
                        None => (
                            *loops
                                .iter()
                                .min_by_key(|loop_op| {
                                    position.get(loop_op).copied().unwrap_or(usize::MAX)
                                })
                                .unwrap(),
                            *loops
                                .iter()
                                .filter_map(|loop_op| end_of.get(loop_op))
                                .max_by_key(|at| position.get(at).copied().unwrap_or(0))
                                .unwrap(),
                        ),
                    };
                    let scope = consumer.stack[..common].to_vec();
                    match decided.get(&consumer.cb) {
                        Some((n, f, l, s))
                            if *n == pages && *f == first && *l == last && *s == scope => {}
                        Some(_) => {
                            eprintln!(
                                "libskamandros: cb {} is published in two different scopes",
                                consumer.cb
                            );
                            return Err(ttStatus::TT_ERROR_CB_BLOCK);
                        }
                        None => {
                            decided.insert(consumer.cb, (pages, first, last, scope));
                        }
                    }
                }
                for (cb, (pages, first, last, scope)) in decided {
                    block.insert(cb, pages);
                    let mut first_stack = scope.clone();
                    first_stack.push(first);
                    fill_runs.entry(cb).or_default().push(Run {
                        first,
                        publish: last,
                        level: scope,
                        first_stack,
                    });
                }
            }
            let mut by_cb: BTreeMap<OpId, Vec<OpId>> = BTreeMap::new();
            for (at, (cb, _, _, _)) in write_info {
                by_cb.entry(*cb).or_default().push(*at);
            }
            for (cb, list) in by_cb {
                let Some(&pages) = block.get(&cb) else {
                    continue;
                };
                // The fill's producing run is already resolved: its writes are
                // published by one reserve/push over the whole producing loops.
                if let Some(prepared) = fill_runs.remove(&cb) {
                    runs.entry(cb).or_default().extend(prepared);
                    continue;
                }
                let mut at = 0usize;
                while at < list.len() {
                    let first = list[at];
                    let first_stack = write_info[&first].1.clone();
                    let mut level = first_stack.clone();
                    let mut extent = 0u32;
                    // At least one write of this run names no page.
                    let mut run_time_page = false;
                    let (publish, next) = {
                        let mut next = at;
                        loop {
                            let id = list[next];
                            let (_, stack, page, _) = &write_info[&id];
                            if stack.len() < level.len() {
                                level = stack.clone();
                            }
                            let moved = access_pages(self, id)?;
                            match page {
                                Some(page) => extent = extent.max(page.saturating_add(moved)),
                                // A write at a run-time page names no extent, but
                                // it still moves `moved` pages: a run of such
                                // writes covers them by counting. That is the
                                // shape a kernel-owned L1 region has -- the fill
                                // and the per-trip updates together cover the
                                // block (`gdn_chunk::scan_all_tiles`'s carried
                                // delta-state panel).
                                None => {
                                    run_time_page = true;
                                    extent = extent.saturating_add(moved);
                                }
                            }
                            if matches!(*self.at(id), Op::Expand { .. } | Op::ExpandPull { .. }) {
                                break (id, next + 1);
                            }
                            // A copy that reaches the block's last page still
                            // leaves the publish to the `expand` that follows it.
                            let followed = list.get(next + 1).copied();
                            let followed_by_expand = followed.is_some_and(|f| {
                                matches!(*self.at(f), Op::Expand { src, .. } | Op::ExpandPull { src, .. } if src == cb)
                            });
                            if extent >= pages && !followed_by_expand {
                                break (id, next + 1);
                            }
                            next += 1;
                            if next >= list.len() {
                                if extent < pages {
                                    if run_time_page {
                                        // The writes walk run-time pages, so the
                                        // extent is the program's business: a
                                        // partial run is a per-trip update of a
                                        // block an earlier run already published
                                        // (a kernel-owned L1 region's carry), not
                                        // a fill that falls short.
                                        break (id, next);
                                    }
                                    // The program's writes do not add up to the
                                    // block it states.
                                    eprintln!("libskamandros: cb {cb} writes {extent}/{pages}");
                                    return Err(ttStatus::TT_ERROR_CB_BLOCK);
                                }
                                break (id, next);
                            }
                        }
                    };
                    runs.entry(cb).or_default().push(Run {
                        first,
                        publish,
                        level,
                        first_stack,
                    });
                    at = next;
                }
            }
        }
        for (cb, list) in &*runs {
            for run in list {
                let path = run
                    .level
                    .iter()
                    .map(|loop_op| scope_key(self, *loop_op))
                    .collect::<Result<Vec<Option<i32>>, ttStatus>>()?;
                publish_paths.entry(*cb).or_default().push(path);
            }
        }
        Ok(())
    }

    /// The two shapes a one-page circular-buffer operation cannot express, refused before
    /// anything is placed. A load whose page a `Src` reader still needs cannot
    /// have another read of the same page in between.
    ///
    /// A single-page cb read at a body's top, rewritten at its bottom and read
    /// again after it is the loop-carried spill, and it is VALID when every
    /// wait is satisfied by a strictly-earlier push: trip k's read sees trip
    /// k-1's push (or the prologue's for trip 0), and the reserve sees the
    /// freed page. tt-metal's CB is a counter FIFO (one page, two monotonic
    /// pointers), not two ring slots, so one page is enough; `cb_prev_max` /
    /// `cb_cur_max` are two CBs because prev AND cur are SIMULTANEOUSLY live
    /// in the flash-decode rescale (`sdpa_flash_decode.cpp:534-544`,
    /// `:566-574`) — not because a carried value needs two pages. Two
    /// sub-shapes stay refused, both same-trip deadlocks a balance of totals
    /// cannot see: a first read with no publish strictly before the body
    /// (trip 0 waits for a push only the trip's own write makes), and two
    /// reads of one page before the body's single publish (the second read
    /// waits for a push the trip makes only once).
    fn check_hazards(
        &self,
        write_info: &BTreeMap<OpId, (OpId, Vec<OpId>, Option<u32>, bool)>,
        consumers: &[Consumer],
        position: &BTreeMap<OpId, usize>,
        last_src: &BTreeMap<OpId, (OpId, Vec<OpId>)>,
        block: &BTreeMap<OpId, u32>,
    ) -> Result<(), ttStatus> {
        // A single-page cb that a body reads at the top and rewrites at the
        // bottom, and that is read again after that loop, is the loop-carried
        // spill: valid when a publish strictly before the body covers trip 0
        // and one publish per trip covers the rest. Refuse the two shapes
        // where a wait has no strictly-earlier push: no publish before the
        // body (trip 0 self-waits on the trip's own write), and two reads of
        // one page before the body's publish (the second read self-waits the
        // same way).
        {
            let mut writes_at: BTreeMap<OpId, Vec<(OpId, usize, Vec<OpId>, Option<u32>)>> =
                BTreeMap::new();
            for (at, (cb, stack, page, _)) in write_info {
                writes_at.entry(*cb).or_default().push((
                    *at,
                    position.get(at).copied().unwrap_or(0),
                    stack.clone(),
                    *page,
                ));
            }
            for (cb, writes) in &writes_at {
                let pages = match *self.at(*cb) {
                    Op::Cb { len, .. } => len,
                    _ => continue,
                };
                if pages != 1 {
                    continue;
                }
                for (write, write_at, body, _) in writes {
                    // The body's reads of this cb before its first write in
                    // the body, per page named.
                    let first_write = writes
                        .iter()
                        .filter(|(_, _, stack, _)| *stack == **body)
                        .map(|(_, pos, _, _)| *pos)
                        .min()
                        .unwrap_or(*write_at);
                    let mut before: BTreeMap<Option<u32>, Vec<OpId>> = BTreeMap::new();
                    for read in consumers {
                        if read.cb != *cb || read.stack != *body {
                            continue;
                        }
                        let read_at = position.get(&read.at).copied().unwrap_or(0);
                        if read_at >= first_write {
                            continue;
                        }
                        before.entry(read.page).or_default().push(read.at);
                    }
                    if before.is_empty() {
                        continue;
                    }
                    // A read whose stack is a strict prefix of the body's.
                    let epilogue = consumers.iter().any(|later| {
                        later.cb == *cb
                            && later.stack.len() < body.len()
                            && body[..later.stack.len()] == later.stack[..]
                    });
                    if !epilogue {
                        continue;
                    }
                    for (page, reads) in &before {
                        if reads.len() > 1 {
                            eprintln!(
                                "libskamandros: cb {cb} ({:?}) page {page:?} is read {} times at {:?} before the body's publish at {write}: one page publishes once a trip, so the second read waits for a push the trip makes only once",
                                self.names.get(cb),
                                reads.len(),
                                reads,
                            );
                            return Err(ttStatus::TT_ERROR_CB_BLOCK);
                        }
                        let first_read = reads[0];
                        let read_at = position.get(&first_read).copied().unwrap_or(0);
                        let prologue = writes
                            .iter()
                            .any(|(_, pos, _, p)| *p == *page && *pos < read_at);
                        if !prologue {
                            eprintln!(
                                "libskamandros: cb {cb} ({:?}) is read at {first_read} before its body's publish at {write} with no publish of page {page:?} before the body: trip 0 waits for a push only the trip's own write makes",
                                self.names.get(cb),
                            );
                            return Err(ttStatus::TT_ERROR_CB_BLOCK);
                        }
                    }
                }
            }
        }

        // A load whose page is still needed by a `Src` reader cannot have another
        // read of *the same page* in between: that read would take the page the
        // first one is still using. A read of a different page is the whole point
        // of a block -- tt-metal's compute waits for the block and walks its tiles
        // (`matmul_tiles(in0_cb, in1_cb, in0_index, in1_index, ...)`,
        // `bmm_large_block_zm.cpp`) -- so only a read that names the same page (or
        // names none) is refused.
        let page_of: BTreeMap<OpId, Option<u32>> = consumers
            .iter()
            .map(|consumer| (consumer.at, consumer.page))
            .collect();
        for (load, (reader, _)) in last_src {
            let cb = consumer_cb(consumers, *load)?;
            // A cb that states its block is walked by the program: the pages are
            // the indices the program names inside that block, and whether two of
            // them are the same page is the program's business, not something the
            // compiler can read off a loop value. tt-metal's compute does exactly
            // this -- `matmul_tiles(in0_index, in1_index, ...)` with the indices
            // from the subblock loops (`bmm_large_block_zm.cpp`) -- and the block
            // circular-buffer operation is one per block whatever the indices are.
            if block.contains_key(&cb) {
                continue;
            }
            let (Some(&from), Some(&to)) = (position.get(load), position.get(reader)) else {
                eprintln!("libskamandros: sync_cbs: a load or its `Src` reader has no position");
                return Err(ttStatus::TT_INTERNAL_BUG);
            };
            let load_page = page_of.get(load).copied().flatten();
            for consumer in consumers {
                if consumer.cb != cb {
                    continue;
                }
                let Some(&at) = position.get(&consumer.at) else {
                    eprintln!("libskamandros: sync_cbs: a consumer has no position");
                    return Err(ttStatus::TT_INTERNAL_BUG);
                };
                if at > from && at < to {
                    let same_page = match (load_page, consumer.page) {
                        (Some(a), Some(b)) => a == b,
                        // A read that names no page takes the read pointer's, which
                        // is the page the first read still holds.
                        _ => true,
                    };
                    if same_page {
                        eprintln!(
                            "libskamandros: cb {} ({:?}) {:?} read at {} before {load} release; load page {load_page:?}, read page {:?}",
                            consumer.cb,
                            self.names.get(&consumer.cb),
                            self.at(consumer.cb),
                            consumer.at,
                            consumer.page,
                        );
                        return Err(ttStatus::TT_TODO_CB_READ_BEFORE_RELEASE);
                    }
                }
            }
        }
        Ok(())
    }

    /// Insert (dumb): every write gets a `reserve` before it and a `push`
    /// after it for exactly the pages its access moves; every read gets a
    /// `wait` before it and a `pop` after it for exactly the pages it moves.
    /// Nothing is refused here for counting reasons; the coalesce below
    /// shares one circular-buffer operation per body and the balance at the end refuses real
    /// shortfalls.
    fn insert_accesses(&mut self, p: &mut Placement) -> Result<(), ttStatus> {
        // The zero-or-one-trip bodies (the program's branches): a read inside one
        // is released inside it (see the clamp below).
        let (branch_loops, branch_ends) = branch_loops(self);
        // Producer circular-buffer operations. A block cb's circular-buffer operation is its runs': the reserve
        // sits at the block's level, before the first op that leads into the walk,
        // and the push at the publish. A cb without a stated block keeps one
        // reserve and push per write, and an `expand` that follows a copy publishes
        // the copy's page rather than a new one.
        for (cb, list) in &p.runs {
            let n = p.block[cb];
            for run in list {
                if run.first == run.publish
                    && matches!(
                        *self.at(run.publish),
                        Op::Expand { .. } | Op::ExpandPull { .. }
                    )
                {
                    // A publish with nothing before it reserves nothing.
                    continue;
                }
                // The walk's outermost loop when the pages are filled below the
                // block's scope; the first write itself when they are not.
                let anchor = match run.first_stack.get(run.level.len()) {
                    Some(loop_op) => *loop_op,
                    None => run.first,
                };
                // A fill inside a zero-or-one-trip body (a branch) is filled
                // only when the branch runs, so its reserve and push go *in*
                // the body, not around it: measured on the card, a reserve
                // placed before the loop's own header ran on every trip and the
                // second one blocked on a full ring (tt-metal's intermed0 is
                // filled once, by block 0's pack).
                let reserve_before = !branch_loops.contains(&anchor);
                // A fill inside a branch publishes before the branch's own
                // `endloop`; inserting *at* that marker lands outside the body,
                // so the push anchors on the body's last op instead.
                let push_anchor = if branch_ends.contains(&run.publish) {
                    match p.position.get(&run.publish).copied() {
                        Some(at) if at > 0 => p
                            .position
                            .iter()
                            .find(|(_, pos)| **pos == at - 1)
                            .map(|(id, _)| *id)
                            .unwrap_or(run.publish),
                        _ => run.publish,
                    }
                } else {
                    run.publish
                };
                p.edits
                    .push((anchor, Op::Reserve { cb: *cb, n }, reserve_before));
                p.edits.push((push_anchor, Op::Push { cb: *cb, n }, false));
            }
        }
        // tt-metal's `intermed0` accumulate: the packer adds into the page set
        // on every block and the last block reloads it.  The set is published at
        // the end of the accumulating body and the previous block's copy is
        // drained at its head -- `mm_partials_dfb.push_back` per block and the
        // `wait_front`/`pop_front` drain of
        // `bmm_large_block_zm_fused_bias_activation_metal2.cpp:586-597`, moved
        // from the block's tail to the next block's head, which needs no extra
        // guard (the `+=` body already runs only for `0 < block < n-1`).  The
        // reload's wait is then ordered after the last pack; a single publish at
        // block 0 is not.
        for (store, cb, stack) in std::mem::take(&mut p.accumulates) {
            let Some(&n) = p.block.get(&cb) else {
                continue;
            };
            if n == 0 {
                continue;
            }
            let Some(branch) = stack
                .iter()
                .rev()
                .find(|l| branch_loops.contains(*l))
                .copied()
            else {
                continue;
            };
            let Some(&end) = p.end_of.get(&branch) else {
                continue;
            };
            let (Some(&start_pos), Some(&end_pos)) =
                (p.position.get(&branch), p.position.get(&end))
            else {
                continue;
            };
            if let Some(head) = p
                .position
                .iter()
                .find(|(_, pos)| **pos == start_pos + 1)
                .map(|(id, _)| *id)
            {
                // The previous block's page first (its pack has retired, so the
                // page is complete), then room for this one.
                p.edits.push((head, Op::Wait { cb, n }, true));
                p.edits.push((head, Op::Pop { cb, n }, true));
                p.edits.push((head, Op::Reserve { cb, n }, true));
            }
            if let Some(tail) = p
                .position
                .iter()
                .find(|(_, pos)| **pos == end_pos - 1)
                .map(|(id, _)| *id)
            {
                p.edits.push((tail, Op::Push { cb, n }, false));
            }
            let _ = store;
        }
        // The read side waits for every block once and releases it after the last
        // op that uses it in the body the producer published it in. A `load` is a
        // read: it indexes a page of the visible block and moves it into
        // registers, so the pages are released together, not per read.
        //
        // A body is the scope that publishes the block: the loop whose body fills
        // and publishes it, or the straight-line region between structural ops
        // when the block is produced outside every loop. Reads in one body share a
        // wait at the first read and a pop after the last use, so the loops below
        // the publishing scope re-read the same visible pages.
        //
        // One circular-buffer operation pair per (cb, body): tt-metal's kernel reads one operand cb
        // in a peeled prologue, in the k loop and in a peeled epilogue, and each is
        // its own wait/release with the same block. Each group is `(first wait
        // position, wait anchor, last pop position, pop anchor, pages)`.
        // Partial reads directly in a body, pending the span check at emission: a
        // body whose runs all publish before its reads shares one circular-buffer operation, while
        // interleaved produce/consume keeps a circular-buffer operation per access. Each entry is
        // `(wait position, wait anchor, pop position, pop anchor, moved pages)`.
        // Consumer circular-buffer operations. A page produced at the same depth is waited for and
        // released per read; a page produced *outside* the reading loops is hoisted
        // to the producer's scope and shared by the whole loop.
        for consumer in &p.consumers {
            // A ring cb carries its own circular-buffer operations, placed by `fold_ring_wraps`.
            if p.rings.contains_key(&consumer.cb) {
                continue;
            }
            let Some(_depths) = p.producer_depths.get(&consumer.cb) else {
                eprintln!(
                    "libskamandros: cb {} ({:?}) is read at {} and never written",
                    consumer.cb,
                    self.names.get(&consumer.cb),
                    consumer.at
                );
                return Err(ttStatus::TT_TODO_CB_READ_OUTSIDE_LOOP);
            };
            let depth = consumer.stack.len();
            // The circular-buffer operation's level is the scope that publishes the block: the
            // `expand` sits at the block's scope while the pages are filled in the
            // loops below it, so the wait and pop belong to that scope whether or
            // not the read's nest happens to have the writer's depth. A read that
            // sits below the publishing scope is hoisted to it; a read directly in
            // it hands off per read.
            let read_keys = consumer
                .stack
                .iter()
                .map(|loop_op| scope_key(self, *loop_op))
                .collect::<Result<Vec<Option<i32>>, ttStatus>>()?;
            let paths = if p.block.contains_key(&consumer.cb) {
                p.publish_paths.get(&consumer.cb)
            } else {
                p.producer_paths.get(&consumer.cb)
            };
            let Some(paths) = paths else {
                eprintln!(
                    "libskamandros: cb {} ({:?}) is read at {} and never written",
                    consumer.cb,
                    self.names.get(&consumer.cb),
                    consumer.at
                );
                return Err(ttStatus::TT_TODO_CB_READ_OUTSIDE_LOOP);
            };
            // tt-metal's circular buffer has one consumer. `cb_wait_front` and
            // `cb_pop_front` (`tt_metal/hw/inc/api/dataflow/dataflow_api.h`)
            // read and advance one `pages_acked` word per cb, and the wait is
            // cumulative over the consumer's calls. The unpack's `load` and the
            // writer's `copy` are two consumer roles on that one word: whichever
            // pops first spends credit the other's wait counted on, so the
            // writer can take the page the loop's trip 0 needs (the static form
            // wedges the deadlock model; a launch-scalar bound makes the model
            // skip the pipeline, which is why this check is structural and does
            // not depend on a trip count). A cb is consumed by one role; the
            // writer's page must be published to its own cb.
            let read_by_compute = p.consumers.iter().any(|c| c.cb == consumer.cb && !c.writer);
            let read_by_writer = p.consumers.iter().any(|c| c.cb == consumer.cb && c.writer);
            if read_by_compute && read_by_writer {
                eprintln!(
                    "libskamandros: cb {} ({:?}) is read by the compute role and by the writer (at {}): a circular buffer has one consumer (`cb_wait_front`/`cb_pop_front` advance one `pages_acked` word, dataflow_api.h), so two reader roles share one read pointer. Publish the writer's page to its own cb in the producing role (store it there, copy it from that cb)",
                    consumer.cb,
                    self.names.get(&consumer.cb),
                    consumer.at
                );
                return Err(ttStatus::TT_ERROR_CB_BLOCK);
            }
            let producer_depth = (0..=read_keys.len()).rev().find(|depth| {
                paths
                    .iter()
                    .any(|path| path.len() == *depth && path[..] == read_keys[..*depth])
            });
            // The block's produced scope is the one that publishes it: a fill's
            // producing loops all end before the read, an `expand`'s fan-out sits
            // at the read's own scope, and the publishing run is the same shape
            // either way (`runs` above). `producer_depth` is the longest scope
            // prefix the two sides share; a read with none has no block to wait on.
            let Some(producer_depth) = producer_depth else {
                eprintln!(
                    "libskamandros: cb {} ({:?}) is read at {} but no producing loop ends before it; a fill needs the writing loop to finish first (cb_api.h:116-120: one thread pushes a cb)",
                    consumer.cb,
                    self.names.get(&consumer.cb),
                    consumer.at
                );
                return Err(ttStatus::TT_TODO_CB_READ_OUTSIDE_LOOP);
            };
            p.consumed
                .entry(consumer.cb)
                .or_default()
                .insert(read_keys[..producer_depth].to_vec());
            // The pages this read moves: a `copy 32,32` one page, a `load 128,64`
            // the eight pages of its `m,n` access. Insert and coalesce both count
            // this number, so the two sides agree without a stated extent.
            let moved = access_pages(self, consumer.at)?;
            if let Some(&n) = p.block.get(&consumer.cb) {
                // A whole-block read joins its body's group, and so does a partial
                // read from loops below the publishing scope: both re-read the
                // same resident pages every trip, so they share the one wait/pop
                // the coalesce below sizes from the producer runs. A partial read
                // directly in the body (the answer copies out of `%bo`: one page
                // of an 8-page block) keeps its per-access circular-buffer operation below, so
                // interleaved produce/consume in one body stays ordered.
                // `above_body` is whether the read sits below the publishing
                // scope (its stack is deeper than the shared prefix): such a
                // partial read re-reads resident pages and shares the group.
                let above_body = consumer.stack.len() > producer_depth;
                // A **carried** cb: the body itself rewrites the pages it reads
                //.
                // Its circular-buffer operation belongs inside the trip: the release goes right
                // after the last read, and the body's own write reserves the
                // pages the release frees. Hoisting the release to the loop's end
                // puts it *after* the trip's push, so `available` is 0 when the
                // next trip waits and the epilogue read (the publish) finds the
                // pages already freed: the recorded deadlock
                // (`TT_ERROR_CB_UNBALANCED`, cb 43 `%bsup`, 16 pages).
                let carried = above_body
                    && p.write_info.values().any(|(cb, stack, _, _)| {
                        *cb == consumer.cb
                            && stack.len() >= consumer.stack.len()
                            && stack[..consumer.stack.len()] == consumer.stack[..]
                    });
                // The block's one wait goes before the first read of the body and
                // its one pop after the last use. A read below the body is anchored
                // at the outermost loop below it, so the wait/pop sit at the body's
                // edge and the loops re-read the pages.
                let wait_anchor = if above_body && !carried {
                    consumer.stack[producer_depth]
                } else {
                    consumer.at
                };
                // The last use of the page: the block's last `Src` reader, or the
                // read itself when the load took the page into `Dst`. A read that
                // repeats in a loop is released after that loop, unless the loop
                // rewrites the pages (then it is released inside the trip).
                let pop_anchor = if above_body && !carried {
                    let Some(&end) = p.end_of.get(&consumer.stack[producer_depth]) else {
                        eprintln!("libskamandros: sync_cbs: a read's loop has no end");
                        return Err(ttStatus::TT_INTERNAL_BUG);
                    };
                    end
                } else if consumer.writer || !p.last_src.contains_key(&consumer.at) {
                    consumer.at
                } else {
                    let (reader, stack) = &p.last_src[&consumer.at];
                    match stack.get(depth) {
                        Some(outer) => {
                            let Some(&end) = p.end_of.get(outer) else {
                                eprintln!("libskamandros: sync_cbs: loop {outer} has no end");
                                return Err(ttStatus::TT_INTERNAL_BUG);
                            };
                            end
                        }
                        None => *reader,
                    }
                };
                let wait_at = p
                    .position
                    .get(&wait_anchor)
                    .copied()
                    .ok_or(ttStatus::TT_INTERNAL_BUG)?;
                let mut pop_anchor = pop_anchor;
                let mut pop_at = p
                    .position
                    .get(&pop_anchor)
                    .copied()
                    .ok_or(ttStatus::TT_INTERNAL_BUG)?;
                // A read inside a zero-or-one-trip body (the program's branch) is
                // released inside that body: the page's later reader in a sibling
                // branch does not run on the same trip, so a pop anchored outside
                // would pop a page the trip never waited for. Clamp the release to
                // the branch's end.
                for &start in &consumer.stack {
                    if !branch_loops.contains(&start) {
                        continue;
                    }
                    let Some(&end) = p.end_of.get(&start) else {
                        continue;
                    };
                    let (Some(&s), Some(&e)) =
                        (p.position.get(&start), p.position.get(&end))
                    else {
                        continue;
                    };
                    if s <= wait_at && wait_at <= e && pop_at > e {
                        // Anchor *inside* the body: the pop is applied with
                        // `insert_after`, so the body's `endloop` would put it
                        // outside the branch. The branch's last op is inside.
                        let inside = self
                            .ops()
                            .filter(|(id, _)| p.position.get(id).copied() == Some(e - 1))
                            .map(|(id, _)| id)
                            .next();
                        let Some(inside) = inside else {
                            continue;
                        };
                        pop_anchor = inside;
                        pop_at = e - 1;
                    }
                }
                // The body a read belongs to. A read nested below the publishing
                // scope is a body of its own at the first loop below that scope:
                // the peeled prologue, every k body, and the epilogue each have
                // their own wait/pop even when they share the same enclosing loop.
                // A read directly in the body belongs to the producer's own loop,
                // and a top-level read to its straight-line region. A carried read
                // is its own trip: the body that rewrites the pages releases them.
                let body_loop = if carried {
                    consumer.stack.last().copied()
                } else if above_body {
                    Some(consumer.stack[producer_depth])
                } else if producer_depth > 0 {
                    consumer.stack.get(producer_depth - 1).copied()
                } else {
                    None
                };
                // A partial read directly in the body pends the span check at
                // emission (below): a self-contained body shares one circular-buffer operation,
                // interleaved produce/consume keeps a circular-buffer operation per access.
                if moved != n && !above_body {
                    let entry = (wait_at, wait_anchor, pop_at, pop_anchor, moved);
                    match (producer_depth, body_loop) {
                        (0, None) => {
                            let region = p
                                .region_of
                                .get(&consumer.at)
                                .copied()
                                .ok_or(ttStatus::TT_INTERNAL_BUG)?;
                            p.pending_regions
                                .entry((consumer.cb, region))
                                .or_default()
                                .push(entry);
                        }
                        (_, Some(body)) => {
                            p.pending_loops
                                .entry((consumer.cb, body))
                                .or_default()
                                .push(entry);
                        }
                        (_, None) => unreachable!(),
                    }
                    continue;
                }
                // Group bookkeeping only: the group's extent is the block both
                // sides named, so every member agrees by construction. The
                // coalesce below sizes the circular-buffer operation from the producer runs.
                let group =
                    match (producer_depth, body_loop) {
                        (0, None) => {
                            let region = p
                                .region_of
                                .get(&consumer.at)
                                .copied()
                                .ok_or(ttStatus::TT_INTERNAL_BUG)?;
                            p.block_regions.entry((consumer.cb, region)).or_insert((
                                wait_at,
                                wait_anchor,
                                pop_at,
                                pop_anchor,
                                n,
                            ))
                        }
                        (_, Some(body)) => p
                            .block_loop_bodies
                            .entry((consumer.cb, body))
                            .or_insert((wait_at, wait_anchor, pop_at, pop_anchor, n)),
                        (_, None) => unreachable!(),
                    };
                if wait_at < group.0 {
                    group.0 = wait_at;
                    group.1 = wait_anchor;
                }
                if pop_at > group.2 {
                    group.2 = pop_at;
                    group.3 = pop_anchor;
                }
                continue;
            }
            if producer_depth < read_keys.len() {
                if p.writes.get(&consumer.cb) == Some(&1) {
                    // The read is below the scope that publishes the page: its
                    // circular-buffer operation is hoisted to that scope and shared by the whole loop.
                    // The circular-buffer operation is the pages the read moves, not one: a partial
                    // block read hoists its own pages the same way a whole one does.
                    // A single write publishes once, so one shared circular-buffer operation covers
                    // every trip.
                    match p
                        .hoisted
                        .insert((consumer.cb, consumer.stack[producer_depth]), moved)
                    {
                        Some(previous) if previous != moved => {
                            eprintln!(
                                "libskamandros: cb {} hoist {previous}->{moved}",
                                consumer.cb
                            );
                            return Err(ttStatus::TT_ERROR_CB_BLOCK);
                        }
                        _ => {}
                    }
                    continue;
                }
            }
            // A read below its publishing scope whose cb has more than one
            // write falls through to the per-read circular-buffer operation below: each trip
            // waits for and releases exactly the pages it moves (a spill-shape
            // loop over named slots: every slot's write keeps its own
            // reserve+push, so every trip's wait is satisfiable, and the trip
            // order is the program's own — the balance and deadlock prove the
            // totals and the order). Reversed invariant 3: this
            // class must compile, not refuse `TT_TODO_CB_MULTI_WRITE_OUTSIDE_LOOP`.
            // A cb without a stated block keeps a circular-buffer operation per read, and so does a
            // partial read of a block cb. The circular-buffer operation is the pages the read
            // moves: a `copy 32,32` one page, a `load 128,64` the eight pages of
            // its `m,n` access, so the read and the write that published it count
            // the same pages.
            p.edits.push((
                consumer.at,
                Op::Wait {
                    cb: consumer.cb,
                    n: moved,
                },
                true,
            ));
            // The page is released after its last reader. When that reader sits
            // inside a loop the load is outside of, the read repeats, so the
            // release belongs after the loop.
            let pop_at = if consumer.writer || !p.last_src.contains_key(&consumer.at) {
                consumer.at
            } else {
                let (reader, stack) = &p.last_src[&consumer.at];
                match stack.get(depth) {
                    Some(outer) => {
                        let Some(&end) = p.end_of.get(outer) else {
                            eprintln!("libskamandros: sync_cbs: loop {outer} has no end");
                            return Err(ttStatus::TT_INTERNAL_BUG);
                        };
                        end
                    }
                    None => *reader,
                }
            };
            p.edits.push((
                pop_at,
                Op::Pop {
                    cb: consumer.cb,
                    n: moved,
                },
                false,
            ));
        }
        // A reader's prologue fill of a one-page cb. tt-metal writes the pad
        // pattern straight into `get_write_ptr(cb_in0)` and seeds the first word
        // before reading the stick over it, then publishes the page with one
        // `cb_push_back` (`pad_reader_dims_rm_interleaved.cpp:82`, `:100`,
        // `:115-116`); one thread pushes a cb, never two (`cb_api.h:116-120`), and
        // the reserve and push are separated exactly so a producer can write a
        // page in several pieces before publishing it (`cb_api.h:110-114`).
        //
        // The fill is the reader's `copy` from a zero page before the loop that
        // copies a row into the same page. The same core writes it before the
        // loop, so the loop's first `push` publishes both; the fill itself reserves
        // and pushes nothing. Giving it its own push is a second producer on a
        // one-page ring that nothing pops (the deadlock model's deadlock).
        for (at, (cb, stack, page, _)) in &p.write_info {
            if stack.is_empty() || *page != Some(0) {
                continue;
            }
            if !matches!(*self.at(*at), Op::Copy { dst, .. } if dst == *cb) {
                continue;
            }
            let path = stack
                .iter()
                .map(|loop_op| scope_key(self, *loop_op))
                .collect::<Result<Vec<Option<i32>>, ttStatus>>()?;
            if p.consumed
                .get(cb)
                .is_some_and(|paths| paths.contains(&path))
            {
                let here = p.position.get(at).copied().unwrap_or(usize::MAX);
                p.taken_over
                    .entry(*cb)
                    .and_modify(|(owner, owner_stack)| {
                        if here < *owner {
                            *owner = here;
                            *owner_stack = stack.clone();
                        }
                    })
                    .or_insert((here, stack.clone()));
            }
        }
        let writes_in_order: Vec<(OpId, Op)> =
            self.ops().map(|(at, op)| (at, op.clone())).collect();
        let empty: Vec<Option<i32>> = Vec::new();
        for (_, (at, op)) in writes_in_order.iter().enumerate() {
            let Some(cb) = write_cb(op, &p.cbs) else {
                continue;
            };
            if p.block.contains_key(&cb) {
                continue;
            }
            // A ring cb carries its own circular-buffer operations, placed by `fold_ring_wraps`.
            if p.rings.contains_key(&cb) {
                continue;
            }
            let (stack, page) = match p.write_info.get(at) {
                Some((_, stack, page, _)) => (stack, *page),
                None => continue,
            };
            let prologue_fill = matches!(*op, Op::Copy { dst, .. } if dst == cb)
                && stack.is_empty()
                && page == Some(0)
                && matches!(*self.at(cb), Op::Cb { len: 1, .. })
                && !p
                    .consumed
                    .get(&cb)
                    .is_some_and(|paths| paths.contains(&empty))
                && p.taken_over.contains_key(&cb);
            if prologue_fill {
                // The fill is the producing prologue only while it precedes the
                // scope that pushes and pops the page. The same copy after that
                // scope is a second producer: the page it writes was handed back,
                // and the loop's own push/pop already rotated it, so its data is
                // one page out of step. tt-metal has one producing thread per cb
                // (`cb_api.h:110-120`).
                let (owner, owner_stack) = &p.taken_over[&cb];
                let here = p.position.get(at).copied().unwrap_or(usize::MAX);
                if here > *owner {
                    let owner_loop = owner_stack.last().copied().unwrap_or(cb);
                    let bound = match *self.at(owner_loop) {
                        Op::Loop { bound, .. } => self.const_i32(bound),
                        _ => None,
                    };
                    eprintln!(
                        "libskamandros: {}: cb {cb} ({:?}) page 0 is written at {at} in the depth-0 program scope, after the loop scope {owner_loop} (bound {bound:?}) that pushes and pops that page; a depth-0 sub-write belongs before the scope that owns the page (cb_api.h:110-120)",
                        ttStatus::TT_ERROR_CB_BLOCK,
                        self.names.get(&cb),
                    );
                    return Err(ttStatus::TT_ERROR_CB_BLOCK);
                }
                continue;
            }
            // A fan-out publishes nothing itself: the pages it multicasts were
            // pushed by the writes that filled them, whether those writes sit in
            // the same segment or not (a packer's store published by a reader's
            // expand). Skipping the write's own push because an expand follows —
            // the old `copy`+`expand` exemption — miscounts as soon as the mover
            // segments the pair apart, so every write reserves and pushes exactly
            // what its access moves, and an expand reserves and pushes nothing.
            // The write publishes the pages its access moves, exactly as the read
            // that consumes it counts them.
            if matches!(*op, Op::Expand { .. } | Op::ExpandPull { .. }) {
                continue;
            }
            let n = access_pages(self, *at)?;
            p.edits.push((*at, Op::Reserve { cb: cb, n }, true));
            p.edits.push((*at, Op::Push { cb: cb, n }, false));
        }
        Ok(())
    }

    /// Coalesce: one wait/pop per body, sized from the producer runs that
    /// feed it. A run precedes the body when its publish sits before the
    /// body's first wait; a run inside the span means the body interleaves
    /// produce and consume. The total is preceding runs times the block, at
    /// least one block. Re-reads of one resident block count once (one run),
    /// sequential distinct blocks add up (one run each).
    ///
    /// A partial read pending on the body joins the shared circular-buffer operation when the
    /// body is self-contained (no run publishes inside its span, so every page
    /// it names was published before its first read); otherwise it keeps a
    /// circular-buffer operation per access for exactly its own pages. A body that reads more
    /// than any run published stays loud: the balance below refuses the
    /// shortfall, and `deadlock` refuses a wait for pages that are never
    /// resident.
    fn coalesce_bodies(&mut self, p: &mut Placement) -> Result<(), ttStatus> {
        // Each arm is `(first wait position, wait anchor, last pop position, pop
        // anchor, block pages)`; a pending entry carries its own span and moved
        // pages instead of the block.
        //
        // Merge each pending read into its body's span: the circular-buffer operation a body
        // shares starts at the earliest wait and ends at the latest pop in it.
        // Pending reads without a whole-block group keep spans of their own
        // (whatever is left in the pending maps below).
        for ((cb, body), group) in p.block_loop_bodies.iter_mut() {
            if let Some(list) = p.pending_loops.remove(&(*cb, *body)) {
                for (w, wanchor, p, panchor, _) in &list {
                    if *w < group.0 {
                        group.0 = *w;
                        group.1 = *wanchor;
                    }
                    if *p > group.2 {
                        group.2 = *p;
                        group.3 = *panchor;
                    }
                }
                p.merged_loops.insert((*cb, *body), list);
            }
        }
        for ((cb, region), group) in p.block_regions.iter_mut() {
            if let Some(list) = p.pending_regions.remove(&(*cb, *region)) {
                for (w, wanchor, p, panchor, _) in &list {
                    if *w < group.0 {
                        group.0 = *w;
                        group.1 = *wanchor;
                    }
                    if *p > group.2 {
                        group.2 = *p;
                        group.3 = *panchor;
                    }
                }
                p.merged_regions.insert((*cb, *region), list);
            }
        }
        // Precompute per cb, all sorted by position: the first waits of every
        // body (whole groups and pending-only spans), split by kind. A body
        // whose first wait sits in a run-time loop consumes per trip; a
        // straight-line body consumes once. Kind comes from the wait anchor's
        // own enclosure, not the group's key: a peeled loop section is keyed
        // by a constant trip-1 loop while its circular-buffer operation sits in the run-time
        // k loop. Pops free whole-body pops (assumed one block each; the real
        // total is decided below) and hoisted pops (stated as written);
        // pending per-access pops are decided below, and leaving them out can
        // only over-assign, which `deadlock` refuses loudly.
        let mut firsts: BTreeMap<OpId, Vec<usize>> = BTreeMap::new();
        let mut loop_firsts: BTreeMap<OpId, Vec<(usize, u32)>> = BTreeMap::new();
        let mut straight_firsts: BTreeMap<OpId, Vec<usize>> = BTreeMap::new();
        // Trip-count keys, one instance for the whole coalesce so a run's loop
        // and a body's loop share an id exactly when their bounds agree
        // structurally (see `Bounds`).
        let mut trip_keys = Bounds::default();
        // The innermost run-time loop enclosing each op, by bound key: one
        // walk, since anchors and publishes are all existing ops.
        let mut enclosing: BTreeMap<OpId, Option<u32>> = BTreeMap::new();
        {
            let mut stack: Vec<Option<u32>> = Vec::new();
            for (id, op) in self.ops() {
                match *op {
                    Op::Loop { bound, .. } => {
                        // The loop op itself runs outside the loop it opens.
                        enclosing.insert(id, stack.iter().rev().find_map(|k| *k));
                        let key = if matches!(self.const_i32(bound), Some(n) if n > 0) {
                            None
                        } else {
                            Some(trip_keys.key(self, bound)?)
                        };
                        stack.push(key);
                    }
                    Op::EndLoop => {
                        // Insertions after the end land outside the loop too.
                        stack.pop();
                        enclosing.insert(id, stack.iter().rev().find_map(|k| *k));
                    }
                    _ => {
                        enclosing.insert(id, stack.iter().rev().find_map(|k| *k));
                    }
                }
            }
        }
        // Body kind by wait anchor: per-trip when a run-time loop encloses it.
        let body_kind = |wa: OpId| -> Option<u32> { enclosing.get(&wa).copied().flatten() };
        for ((cb, _), group) in p.block_loop_bodies.iter() {
            firsts.entry(*cb).or_default().push(group.0);
            match body_kind(group.1) {
                Some(key) => loop_firsts.entry(*cb).or_default().push((group.0, key)),
                None => straight_firsts.entry(*cb).or_default().push(group.0),
            }
        }
        for ((cb, _), group) in p.block_regions.iter() {
            firsts.entry(*cb).or_default().push(group.0);
            match body_kind(group.1) {
                Some(key) => loop_firsts.entry(*cb).or_default().push((group.0, key)),
                None => straight_firsts.entry(*cb).or_default().push(group.0),
            }
        }
        // Pending-only spans (keys with no whole-block group): their first waits
        // join the body list; their pops are per-access.
        for ((cb, body), list) in p.pending_loops.iter() {
            if p.block_loop_bodies.contains_key(&(*cb, *body)) {
                continue;
            }
            if let Some((first, wanchor, _, _, _)) = list.iter().min_by_key(|(w, _, _, _, _)| *w) {
                let (first, wanchor) = (*first, *wanchor);
                firsts.entry(*cb).or_default().push(first);
                match body_kind(wanchor) {
                    Some(key) => loop_firsts.entry(*cb).or_default().push((first, key)),
                    None => straight_firsts.entry(*cb).or_default().push(first),
                }
            }
        }
        for ((cb, region), list) in p.pending_regions.iter() {
            if p.block_regions.contains_key(&(*cb, *region)) {
                continue;
            }
            if let Some((first, wanchor, _, _, _)) = list.iter().min_by_key(|(w, _, _, _, _)| *w) {
                let (first, wanchor) = (*first, *wanchor);
                firsts.entry(*cb).or_default().push(first);
                match body_kind(wanchor) {
                    Some(key) => loop_firsts.entry(*cb).or_default().push((first, key)),
                    None => straight_firsts.entry(*cb).or_default().push(first),
                }
            }
        }
        for positions in firsts.values_mut() {
            positions.sort_unstable();
            positions.dedup();
        }
        for positions in straight_firsts.values_mut() {
            positions.sort_unstable();
            positions.dedup();
        }
        for positions in loop_firsts.values_mut() {
            positions.sort_unstable();
        }
        // Runs feeding the span at `first`, and whether a run publishes inside
        // it (an interleaved body). An expand-only run publishes nothing itself —
        // the producer side emits no push for it either — so it never feeds.
        //
        // Exclusive assignment, by kind: a run enclosed in a run-time loop feeds
        // the loop body with the same trip count (one block per trip on both
        // sides, so the trip multiplication in `check_cbs_balanced` cancels);
        // a straight-line run feeds straight-line bodies in FIFO order (the
        // k-th straight run feeds the k-th straight body at or after its
        // publish, or the last one). Positional "first body after publish"
        // double-assigns: a loop run also precedes the straight bodies after
        // its loop, so the first of them would pop the loop's trip block on
        // top of its own, and a later straight run (a peeled epilogue) would
        // land there too instead of in the final body.
        //
        // Either fallback is the old positional rule: a run with no body of
        // its own kind after its publish feeds the first body after it.
        // Page counts are static (trips multiply pushes and pops equally in
        // `check_cbs_balanced`).
        let span_runs = |cb: OpId, first: usize, last: usize| -> Result<(usize, bool), ttStatus> {
            // (reserve position, publish position, run kind, straight rank),
            // reserve order. The straight rank is the run's index by publish
            // among the cb's straight runs.
            enum RunKind {
                Loop(u32),
                Straight,
            }
            let mut reserves: Vec<(usize, usize, RunKind, usize)> = Vec::new();
            if let Some(rs) = p.runs.get(&cb) {
                for r in rs {
                    if r.first == r.publish
                        && matches!(
                            *self.at(r.publish),
                            Op::Expand { .. } | Op::ExpandPull { .. }
                        )
                    {
                        continue;
                    }
                    let anchor = r.first_stack.get(r.level.len()).copied().unwrap_or(r.first);
                    let rpos = p.position.get(&anchor).copied().unwrap_or(usize::MAX);
                    let ppos = p.position.get(&r.publish).copied().unwrap_or(usize::MAX);
                    // The run's kind by its publish: per-trip when a run-time
                    // loop encloses it, with that loop's trip key.
                    let kind = match enclosing.get(&r.publish).copied().flatten() {
                        Some(key) => RunKind::Loop(key),
                        None => RunKind::Straight,
                    };
                    reserves.push((rpos, ppos, kind, 0));
                }
            }
            reserves.sort_unstable_by_key(|(rpos, ppos, _, _)| (*rpos, *ppos));
            // Publish order among straight runs: reserves sort above is by
            // reserve, so rank by publish position explicitly.
            let mut straight_order: Vec<usize> = reserves
                .iter()
                .enumerate()
                .filter(|(_, (_, _, kind, _))| matches!(kind, RunKind::Straight))
                .map(|(i, _)| i)
                .collect();
            straight_order.sort_unstable_by_key(|&i| reserves[i].1);
            for (rank, i) in straight_order.iter().enumerate() {
                reserves[*i].3 = rank;
            }
            let empty_bodies: Vec<usize> = Vec::new();
            let bodies = firsts.get(&cb).unwrap_or(&empty_bodies);
            let empty_loop: Vec<(usize, u32)> = Vec::new();
            let loop_bodies = loop_firsts.get(&cb).unwrap_or(&empty_loop);
            let empty_straight: Vec<usize> = Vec::new();
            let straight_bodies = straight_firsts.get(&cb).unwrap_or(&empty_straight);
            let mut preceding = 0usize;
            let mut inside = false;
            for (_, ppos, kind, rank) in &reserves {
                // The body this run feeds, by kind with a positional fallback.
                // A loop run feeds the latest-started body with its trip count
                // at or before its publish — its own loop body, whose wait
                // precedes its push in program order — else the first body
                // with its trip count after it. A straight run feeds the
                // k-th straight body after its publish in FIFO order.
                let target: Option<usize> = match kind {
                    RunKind::Loop(key) => loop_bodies
                        .iter()
                        .filter(|(f, k)| *f <= *ppos && k == key)
                        .max_by_key(|(f, _)| *f)
                        .or_else(|| {
                            loop_bodies
                                .iter()
                                .filter(|(f, k)| *f > *ppos && k == key)
                                .min_by_key(|(f, _)| *f)
                        })
                        .or_else(|| loop_bodies.iter().find(|(f, _)| *f > *ppos))
                        .map(|(f, _)| *f)
                        .or_else(|| bodies.iter().find(|f| **f > *ppos).copied()),
                    RunKind::Straight => {
                        let candidates: Vec<usize> = straight_bodies
                            .iter()
                            .filter(|f| **f > *ppos)
                            .copied()
                            .collect();
                        candidates
                            .get((*rank).min(candidates.len().saturating_sub(1)))
                            .copied()
                            .or_else(|| bodies.iter().find(|f| **f > *ppos).copied())
                    }
                };
                if target == Some(first) {
                    preceding += 1;
                }
                if *ppos >= first && *ppos <= last {
                    inside = true;
                }
            }
            Ok((preceding, inside))
        };
        // A span's pending reads keep a circular-buffer operation per access when their pages
        // arrive concurrently with the span: a run publishes inside it, or runs
        // from a segment with no read of this span publish more than one block
        // into it. A single cross-segment block is a fill (one reservation the
        // wait covers); a stream of them is not. Same-segment sequential blocks
        // keep the shared circular-buffer operation the feeding count sizes.
        let forced = |cb: OpId, partials: &[(usize, OpId, usize, OpId, u32)]| -> bool {
            if partials.is_empty() {
                return false;
            }
            let mut entry_secs = std::collections::BTreeSet::new();
            for (_, w, _, _, _) in partials {
                if let Some(s) = p.op_section.get(w) {
                    entry_secs.insert(*s);
                }
            }
            let mut n_runs = 0usize;
            let mut cross = false;
            if let Some(rs) = p.runs.get(&cb) {
                for r in rs {
                    n_runs += 1;
                    if let Some(s) = p.op_section.get(&r.publish) {
                        if !entry_secs.contains(s) {
                            cross = true;
                        }
                    }
                }
            }
            n_runs > 1 && cross
        };
        // One shared circular-buffer operation for the body, plus a circular-buffer operation per access for each
        // partial read the span check kept out of it.
        let emit_group = |edits: &mut Vec<(OpId, Op, bool)>,
                              cb: OpId,
                              n: u32,
                              preceding: usize,
                              wa: OpId,
                              pa: OpId|
         -> Result<(), ttStatus> {
            let total = n
                .checked_mul(preceding.max(1) as u32)
                .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
            edits.push((wa, Op::Wait { cb, n: total }, true));
            edits.push((pa, Op::Pop { cb, n: total }, false));
            Ok(())
        };
        let emit_one =
            |edits: &mut Vec<(OpId, Op, bool)>, cb: OpId, wanchor: OpId, panchor: OpId, m: u32| {
                edits.push((wanchor, Op::Wait { cb, n: m }, true));
                edits.push((panchor, Op::Pop { cb, n: m }, false));
            };
        for ((cb, body), (first, wa, last, pa, n)) in std::mem::take(&mut p.block_loop_bodies) {
            // Spans were extended with the merged pending reads above.
            let partials = p.merged_loops.remove(&(cb, body)).unwrap_or_default();
            let (preceding, inside) = span_runs(cb, first, last)?;
            emit_group(&mut p.edits, cb, n, preceding, wa, pa)?;
            if inside || forced(cb, &partials) {
                for (_, wanchor, _, panchor, m) in partials {
                    emit_one(&mut p.edits, cb, wanchor, panchor, m);
                }
            }
        }
        // Pending partials with no whole-block group of their own: same span
        // check, where the shared circular-buffer operation is sized from the block the cb states.
        for ((cb, _), partials) in std::mem::take(&mut p.pending_loops) {
            let Some(n) = p.block.get(&cb).copied() else {
                for (_, wanchor, _, panchor, m) in partials {
                    emit_one(&mut p.edits, cb, wanchor, panchor, m);
                }
                continue;
            };
            let (mut first, mut wa, mut last, mut pa) = match partials.first() {
                Some((w, wanchor, p, panchor, _)) => (*w, *wanchor, *p, *panchor),
                None => continue,
            };
            for (w, wanchor, p, panchor, _) in &partials[1..] {
                if *w < first {
                    first = *w;
                    wa = *wanchor;
                }
                if *p > last {
                    last = *p;
                    pa = *panchor;
                }
            }
            let (preceding, inside) = span_runs(cb, first, last)?;
            if inside || forced(cb, &partials) {
                for (_, wanchor, _, panchor, m) in partials {
                    emit_one(&mut p.edits, cb, wanchor, panchor, m);
                }
            } else {
                emit_group(&mut p.edits, cb, n, preceding, wa, pa)?;
            }
        }
        for ((cb, region), (first, wa, last, pa, n)) in std::mem::take(&mut p.block_regions) {
            // Spans were extended with the merged pending reads above.
            let partials = p.merged_regions.remove(&(cb, region)).unwrap_or_default();
            let (preceding, inside) = span_runs(cb, first, last)?;
            emit_group(&mut p.edits, cb, n, preceding, wa, pa)?;
            if inside || forced(cb, &partials) {
                for (_, wanchor, _, panchor, m) in partials {
                    emit_one(&mut p.edits, cb, wanchor, panchor, m);
                }
            }
        }
        // Pending partials in a region with no whole-block group of their own.
        for ((cb, _), partials) in std::mem::take(&mut p.pending_regions) {
            let Some(n) = p.block.get(&cb).copied() else {
                for (_, wanchor, _, panchor, m) in partials {
                    emit_one(&mut p.edits, cb, wanchor, panchor, m);
                }
                continue;
            };
            let (mut first, mut wa, mut last, mut pa) = match partials.first() {
                Some((w, wanchor, p, panchor, _)) => (*w, *wanchor, *p, *panchor),
                None => continue,
            };
            for (w, wanchor, p, panchor, _) in &partials[1..] {
                if *w < first {
                    first = *w;
                    wa = *wanchor;
                }
                if *p > last {
                    last = *p;
                    pa = *panchor;
                }
            }
            let (preceding, inside) = span_runs(cb, first, last)?;
            if inside || forced(cb, &partials) {
                for (_, wanchor, _, panchor, m) in partials {
                    emit_one(&mut p.edits, cb, wanchor, panchor, m);
                }
            } else {
                emit_group(&mut p.edits, cb, n, preceding, wa, pa)?;
            }
        }
        for ((cb, outer), n) in std::mem::take(&mut p.hoisted) {
            let Some(&end) = p.end_of.get(&outer) else {
                eprintln!("libskamandros: sync_cbs: loop {outer} has no end");
                return Err(ttStatus::TT_INTERNAL_BUG);
            };
            p.edits.push((outer, Op::Wait { cb: cb, n }, true));
            p.edits.push((end, Op::Pop { cb: cb, n }, false));
        }
        Ok(())
    }

    /// Apply the edits: every insertion lands before or after its anchor, so
    /// the ids the scan recorded stay valid. Then the proofs: adjacent
    /// publishes merge, block reads are whole, and the trip-count balance
    /// holds — all unchanged, still the final word.
    fn apply_edits(&mut self, p: Placement) -> Result<(), ttStatus> {
        // `(at, op, before)` insertions, applied after the scan so the ids stay
        // valid. A write is one page, so `n` is one throughout.
        for (at, op, before) in p.edits {
            if before {
                self.insert_before(at, op);
            } else {
                self.insert_after(at, op);
            }
        }
        dedup_pushes(self)?;
        check_block_reads(self)?;
        check_page_bounds(self)?;
        check_cbs_balanced(self)?;
        Ok(())
    }

    /// Insert the cb operations into `self`, which must be a program `add_movers`
    /// assembled and no circular-buffer operations yet. Order: scan, derive blocks, build runs,
    /// refuse hazards, insert per access, coalesce bodies, apply. The balance
    /// and deadlock stay the final proofs.
    pub fn sync_cbs(&mut self) -> Result<(), ttStatus> {
        let mut p = self.scan_cbs()?;
        self.derive_blocks(&p.write_info, &p.consumers, &mut p.block)?;
        self.fold_ring_wraps(&mut p)?;
        self.build_runs(
            &p.consumers,
            &p.producer_paths,
            &p.write_info,
            &p.end_of,
            &p.position,
            &mut p.block,
            &mut p.runs,
            &mut p.publish_paths,
        )?;
        self.check_hazards(
            &p.write_info,
            &p.consumers,
            &p.position,
            &p.last_src,
            &p.block,
        )?;
        self.insert_accesses(&mut p)?;
        self.coalesce_bodies(&mut p)?;
        self.apply_edits(p)?;
        if std::env::var_os("SKAM_LOG_SYNC").is_some() {
            // The circular-buffer operations as they stand after coalescing: one line per cb
            // access and per wait/reserve/push/pop, in program order.
            for (id, op) in self.ops() {
                match *op {
                    Op::Wait { cb, .. }
                    | Op::Reserve { cb, .. }
                    | Op::Push { cb, .. }
                    | Op::Pop { cb, .. } => {
                        eprintln!("sync_cbs: {id} {op:?} ({:?})", self.names.get(&cb));
                    }
                    Op::Loop { bound, .. } => {
                        eprintln!("sync_cbs: {id} LOOP bound {:?}", self.const_i32(bound))
                    }
                    Op::EndLoop => eprintln!("sync_cbs: {id} ENDLOOP"),
                    Op::Load { buffer, .. } | Op::Store { buffer, .. } => {
                        eprintln!("sync_cbs: {id} {op:?} ({:?})", self.names.get(&buffer));
                    }
                    Op::Copy {
                        dst,
                        src,
                        dst_offset,
                        ..
                    } => {
                        eprintln!(
                            "sync_cbs: {id} {op:?} ({:?} -> {:?})",
                            self.names.get(&src),
                            self.names.get(&dst)
                        );
                        let _ = dst_offset;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

/// Merge adjacent publishes of one cb into one publish of their sum.
/// A cb's write pointer moves on the `push`, so a write between two publishes
/// keeps them apart: the second write lands on the next page *because* the push
/// before it happened. Two `push`es with no op between them therefore publish
/// the same page twice, and only that shape may collapse; the pass never moves
/// a publish past a write or a read.
fn dedup_pushes(k: &mut Kernel) -> Result<(), ttStatus> {
    let mut sums: BTreeMap<OpId, u32> = BTreeMap::new();
    let mut removed: BTreeSet<OpId> = BTreeSet::new();
    // The run being accumulated: its first `push`, the cb, and the pages so
    // far.
    let mut run: Option<(OpId, OpId, u32)> = None;
    for (id, op) in k.ops() {
        match *op {
            Op::Push { cb, n } => {
                if let Some((head, seen, total)) = run {
                    if seen == cb {
                        let Some(sum) = total.checked_add(n) else {
                            return Err(crate::status::internal_bug(
                                "sync_cbs: a merged publish count does not fit a page count",
                            ));
                        };
                        removed.insert(id);
                        sums.insert(head, sum);
                        run = Some((head, cb, sum));
                        continue;
                    }
                }
                run = Some((id, cb, n));
            }
            _ => run = None,
        }
    }
    if removed.is_empty() {
        return Ok(());
    }
    // The slab's ids are the program's order, so the merge is a rebuild of the
    // list with the merged `push`es left out and the surviving one carrying the
    // sum. `renumber` rewrites every operands' reference through the map.
    let mut out = Kernel::default();
    let mut map: BTreeMap<OpId, OpId> = BTreeMap::new();
    for (old, op) in k.ops() {
        if removed.contains(&old) {
            continue;
        }
        let mut op = op.clone();
        if let Some(sum) = sums.get(&old) {
            if let Op::Push { n, .. } = &mut op {
                *n = *sum;
            }
        }
        crate::ir::renumber(&mut op, &map)?;
        let id = out.push(op);
        if let Some(name) = k.names.get(&old) {
            out.names.insert(id, name.clone());
        }
        map.insert(old, id);
    }
    *k = out;
    Ok(())
}

/// Prove that no read of a cb happens while its pages are unhanded.
///
/// A whole-block read is covered by its body's one wait: every page of the
/// block must be visible. A partial read keeps its own per-access circular-buffer operation,
/// so it is covered by exactly the pages it moves. Either way a read after
/// its pop is refused here, linearly in program order.
fn check_block_reads(k: &Kernel) -> Result<(), ttStatus> {
    // The circular-buffer operation width of each cb is on its `Wait`/`Pop`, the ops the
    // compiler itself inserted: a circular-buffer operation of more than one page is a block,
    // and a whole-block read needs all of it visible.
    let mut blocks: BTreeMap<OpId, u32> = BTreeMap::new();
    for (_, op) in k.ops() {
        if let Op::Wait { cb, n } | Op::Pop { cb, n } = *op {
            if n > 1 {
                let entry = blocks.entry(cb).or_insert(0);
                *entry = (*entry).max(n);
            }
        }
    }
    let needed = |k: &Kernel, at: OpId, cb: OpId| -> Result<u32, ttStatus> {
        let pages = blocks[&cb];
        let moved = access_pages(k, at)?;
        Ok(if moved == pages { pages } else { moved })
    };
    let mut visible: BTreeMap<OpId, i64> = BTreeMap::new();
    for (id, op) in k.ops() {
        match *op {
            Op::Wait { cb, n } => {
                *visible.entry(cb).or_default() += i64::from(n);
            }
            Op::Pop { cb, n } => {
                *visible.entry(cb).or_default() -= i64::from(n);
            }
            Op::Load { buffer, .. } if blocks.contains_key(&buffer) => {
                let seen = visible.get(&buffer).copied().unwrap_or(0);
                let pages = needed(k, id, buffer)?;
                if seen < i64::from(pages) {
                    eprintln!(
                        "libskamandros: cb {buffer} read at {id} with {seen} of {pages} pages visible: a page read after its pop"
                    );
                    return Err(ttStatus::TT_ERROR_CB_UNBALANCED);
                }
            }
            Op::Copy { src, .. } if blocks.contains_key(&src) => {
                let seen = visible.get(&src).copied().unwrap_or(0);
                let pages = needed(k, id, src)?;
                if seen < i64::from(pages) {
                    eprintln!(
                        "libskamandros: cb {src} copied at {id} with {seen} of {pages} pages visible: a page read after its pop"
                    );
                    return Err(ttStatus::TT_ERROR_CB_UNBALANCED);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// A scalar page index's possible values. `hi` is `None` when the program does
/// not bound the value from above, which is not a refusal by itself: what the
/// access needs is a bound, and a value nothing bounds has none.
#[derive(Clone, Copy)]
struct Range {
    /// The least value; never used to refuse (an imprecise lower bound would
    /// refuse a correct program), only to keep the arithmetic honest.
    lo: i64,
    /// The greatest value, or `None` for unbounded.
    hi: Option<i64>,
}

impl Range {
    /// The one value a folded constant takes.
    const fn exact(n: i64) -> Self {
        Range { lo: n, hi: Some(n) }
    }

    /// A value the program does not bound from above.
    const fn open() -> Self {
        Range {
            lo: i64::MIN,
            hi: None,
        }
    }
}

fn range_add(a: Range, b: Range) -> Range {
    Range {
        lo: a.lo.saturating_add(b.lo),
        hi: a.hi.and_then(|x| b.hi.and_then(|y| x.checked_add(y))),
    }
}

fn range_sub(a: Range, b: Range) -> Range {
    Range {
        lo: a.lo.saturating_sub(b.hi.unwrap_or(i64::MAX)),
        hi: a.hi.and_then(|x| x.checked_sub(b.lo)),
    }
}

fn range_mul(a: Range, b: Range) -> Range {
    let (Some(x), Some(y)) = (a.hi, b.hi) else {
        return Range::open();
    };
    let corners = [
        a.lo.checked_mul(b.lo),
        a.lo.checked_mul(y),
        x.checked_mul(b.lo),
        x.checked_mul(y),
    ];
    let mut lo = i64::MAX;
    let mut hi = i64::MIN;
    for corner in corners {
        let Some(v) = corner else {
            return Range::open();
        };
        lo = lo.min(v);
        hi = hi.max(v);
    }
    Range { lo, hi: Some(hi) }
}

/// The divisor, when it is one positive constant: the only divisor a bound can
/// be computed through (`a / %v` and `a % %v` have no bound without it).
fn exact_positive(b: Range) -> Option<i64> {
    match b.hi {
        Some(c) if c > 0 && b.lo == c => Some(c),
        _ => None,
    }
}

fn range_div(a: Range, b: Range) -> Option<Range> {
    let c = exact_positive(b)?;
    Some(Range {
        lo: a.lo.div_euclid(c),
        hi: a.hi.map(|x| x.div_euclid(c)),
    })
}

fn range_mod(a: Range, b: Range) -> Option<Range> {
    // A modulus is the one operation that bounds an unbounded value: `%kk % 2`
    // is `0..1` whatever `%kk` is, which is how a page index that walks a
    // survivable ring stays provable.
    let c = exact_positive(b)?;
    Some(Range {
        lo: if a.lo >= 0 { 0 } else { -(c - 1) },
        hi: Some(c - 1),
    })
}

/// The range a scalar page index can take under the loops around it.
///
/// The index of a cb access is `index * shape`, and `index` is any value of the
/// index dtype: a literal, an induction variable, a launch scalar, or
/// arithmetic over them. `None` is an expression with no bound this analysis
/// knows (`and`/`or`/shifts/pow, or an induction variable used outside its
/// loop) -- the caller refuses rather than guesses.
fn range_of(k: &Kernel, loops: &[(OpId, OpId)], value: OpId) -> Option<Range> {
    match *k.at(value) {
        Op::Const {
            dtype: crate::ir::DType::I32,
            bits,
        } => Some(Range::exact(i64::from(bits as i32))),
        // The induction variable is the `loop` op itself; its range is its
        // bound's, from zero. The bound never evaluates, so it is looked up on
        // the stack rather than through the graph.
        Op::Loop { .. } => {
            let bound = loops.iter().find(|(var, _)| *var == value)?.1;
            let bound = range_of(k, loops, bound)?;
            Some(Range {
                lo: 0,
                hi: bound.hi.map(|n| n.saturating_sub(1).max(0)),
            })
        }
        // A coordinate and a launch scalar are the host's to choose.
        Op::GridCoord { .. } | Op::Variable { .. } => Some(Range { lo: 0, hi: None }),
        Op::Cast { src, .. } | Op::Bitcast { src, .. } => range_of(k, loops, src),
        Op::Binary { op, a, b } => {
            let a = range_of(k, loops, a)?;
            let b = range_of(k, loops, b)?;
            match op {
                BOp::Add => Some(range_add(a, b)),
                BOp::Sub => Some(range_sub(a, b)),
                BOp::Mul => Some(range_mul(a, b)),
                BOp::Div => range_div(a, b),
                BOp::Mod => range_mod(a, b),
                BOp::Max => Some(Range {
                    lo: a.lo.max(b.lo),
                    hi: match (a.hi, b.hi) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => None,
                    },
                }),
                BOp::Min => Some(Range {
                    lo: a.lo.min(b.lo),
                    hi: match (a.hi, b.hi) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        _ => None,
                    },
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Prove that every cb page an access names is a page of that cb.
///
/// The index is the page, and the buffer's base is its own base, so an index at
/// or past `len` addresses L1 that is not the buffer at all. Nothing else
/// catches it: the fifo paces the hand-off but does not move the base, and the
/// pack the past-the-end index addresses can land on another cb's pages, the cb
/// interface table or the L1 semaphores -- a corrupted handshake, which is a
/// wedge on silicon and not a wrong value. It did: the band's tail stored to
/// `%bc` by the `%interm` generation page, reaches 28 of 16 pages, and wedged
/// the board at odd k-block counts (NOTES.md, §band SOLVED).
///
/// The bound comes from the same loop walk as [`check_cbs_balanced`]: an
/// induction variable is `0..bound-1`, `%x % c` is `0..c-1`, and the arithmetic
/// is interval arithmetic over those. A value that is not bounded from above
/// (`a / %v`, a bare launch scalar, `and`) is refused by name, because a page
/// index the compiler cannot place has no address it can vouch for.
fn check_page_bounds(k: &Kernel) -> Result<(), ttStatus> {
    let refuse_past = |id: OpId, cb: OpId, page: i64, span: i64, len: u32| -> ttStatus {
        eprintln!(
            "libskamandros: cb {cb} ({:?}) access at {id} reaches page {page} for {span} page(s) of a {len}-page cb; a page index at or past the end has no address",
            k.names.get(&cb)
        );
        ttStatus::TT_ERROR_CB_BLOCK
    };
    // `(cb, index, pages moved, the access's unit)`, one entry per cb side of
    // the op.
    let mut accesses: Vec<(OpId, OpId, i64, [crate::ir::Dim; 2])> = Vec::new();
    let mut loops: Vec<(OpId, OpId)> = Vec::new();
    for (id, op) in k.ops() {
        match *op {
            Op::Loop { bound, .. } => {
                loops.push((id, bound));
                continue;
            }
            Op::EndLoop => {
                loops.pop();
                continue;
            }
            _ => {}
        }
        accesses.clear();
        match *op {
            Op::Load {
                buffer,
                offset,
                shape,
                ..
            }
            | Op::Store {
                buffer,
                offset,
                shape,
                ..
            } => {
                if matches!(*k.at(buffer), Op::Cb { .. }) {
                    accesses.push((buffer, offset, i64::from(access_pages(k, id)?), shape));
                }
            }
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                shape,
                ..
            } => {
                // A parameter's offset names its own pages in DRAM, so only the
                // cb side of a copy is a page of a cb.
                let span = i64::from(access_pages(k, id)?);
                if matches!(*k.at(dst), Op::Cb { .. }) {
                    accesses.push((dst, dst_offset, span, shape));
                }
                if matches!(*k.at(src), Op::Cb { .. }) {
                    accesses.push((src, src_offset, span, shape));
                }
            }
            Op::Expand {
                src, offset, pages, ..
            }
            | Op::ExpandPull {
                src, offset, pages, ..
            } => {
                if !matches!(*k.at(src), Op::Cb { .. }) {
                    continue;
                }
                // `pages` as an upper bound: an `expand` whose count is not
                // provable keeps the cb check to its index below.
                let span = range_of(k, &loops, pages).and_then(|r| r.hi).unwrap_or(0);
                accesses.push((src, offset, span, [32, 32]));
            }
            _ => {}
        }
        for (cb, index, span, shape) in &accesses {
            let (cb, index, span, shape) = (*cb, *index, *span, *shape);
            let Op::Cb { len, page, .. } = *k.at(cb) else {
                continue;
            };
            // An index the program does not bound is the launch's to honour:
            // tt-metal's own check is the run-time `cb_access_within_bounds`
            // (`circular_buffer_interface.h:132`) for exactly that reason, and
            // `%o0 = grid.x / 128 + 0` is in range for the grid its launch
            // names. What is refused here is a bound the program *proves* and
            // that reaches past the cb -- the band's `%bc` store at page 28 of
            // 16 was one.
            let Some(hi) = range_of(k, &loops, index).and_then(|r| r.hi) else {
                continue;
            };
            // A unit narrower than a page names a row, element or column
            // *inside* the page (`load 1,32 %cb[4]` is the fifth row,
            // `load 1,1 %b [4]` the fifth element), so its index divides into
            // pages; a unit that covers a page or more names the page itself
            // (`load 32,32 %cb[4]` is the fifth tile, `load 64,64 %cb[4]` the
            // fifth block of pages).
            let unit_elems = i64::from(crate::ir::access_shape(shape)?.elements());
            let page_elems = i64::from(page[0]).saturating_mul(i64::from(page[1]));
            let page = if unit_elems < page_elems {
                hi.saturating_mul(unit_elems) / page_elems.max(1)
            } else {
                hi
            };
            if page.saturating_add(span) > i64::from(len) {
                return Err(refuse_past(id, cb, page, span, len));
            }
        }
    }
    Ok(())
}

/// Prove that no cb can deadlock.
///
/// A producer blocks in `reserve` while its cb is full; a consumer blocks in
/// `wait` while the cb is empty. Neither can block forever unless one side
/// finishes while the other still needs a page, so what has to hold, per cb,
/// is that the pages its producers push and its consumers pop are the same
/// number once every enclosing loop has tripped: each circular-buffer operation contributes its
/// pages times the PRODUCT of its enclosing trip counts, not one count per
/// nesting depth. An unrolled multi-page producer's 44 pushes at depth 0
/// cancel a loop consumer's pops when 44 = 4 x 11 for that edge, and the
/// pass sizes and blocks the cb from that accounting instead of requiring the
/// producer inside the consumer's loop nest. Then at every point the
/// pages in flight stay inside the cb, the side that runs out of work is the
/// side the other has already released, and a blocked role always has a
/// counterpart that can still move. The allowance at the end is the cb's own
/// depth — a producer one page ahead of its consumer is a pipeline, not a leak
/// — which is the same allowance `verify`'s FIFO makes.
///
/// A ring cb needs **no** exemption here, and giving it one is what made the
/// first ring body refuse `cb 18 imbalance -3 pages monomial [10] depth 4`
/// (card 2026-12-09). A ring with `d` entries of `r` pages publishes `d-1`
/// prologue entries and then, over `n` trips, `n` entries while consuming
/// `n`; the epilogue drains the `d-1` entries still resident. Pushes are
/// `(d-1) + n`, pops are `n + (d-1)`: they cancel for every `n`, and the
/// prologue's residency is counted by the constant term, which the `left >=
/// 0 && left <= depth` rule already permits (`(d-1)*r < d*r`). Skipping the
/// prologue's pushes leaves the epilogue's pops unmatched and refuses a
/// balanced ring.
///
/// A page count is a sum of weighted monomials: every circular-buffer operation contributes its
/// pages times the product of the trip counts it can prove (the folded
/// constant bounds), keyed by the multiset of the bounds it cannot prove (the
/// run-time bounds). Bounds are compared structurally ([`Bounds`]) because the
/// movers rebuild a bound for every segment they copy a loop into, so the same
/// loop's bound has a different `OpId` on each core.
///
/// This is the guarantee, not a diagnostic. It is a compile-time refusal: a
/// program that gets past it cannot have a role waiting for a page that is
/// never published.
fn check_cbs_balanced(k: &Kernel) -> Result<(), ttStatus> {
    let mut bounds = Bounds::default();
    let mut labels: Vec<(u32, Option<i32>)> = Vec::new();
    // For every open loop, whether it is a zero-or-one-trip body (the program's
    // branch) and, if it is, the label depth at its entry. A circular-buffer
    // operation inside a branch runs at most once per entry of the branch, so
    // only the loops that enclose the branch multiply it: tt-metal's
    // `if (last_out) mm_out.push_back(...)` runs once per out block, not once
    // per k block.
    let mut skipped: Vec<bool> = Vec::new();
    let mut branch_at: Vec<Option<usize>> = Vec::new();
    // The loop each label counts, so a branch's guard can name the label it
    // makes at-most-once.
    let mut label_loops: Vec<OpId> = Vec::new();
    let mut traffic: BTreeMap<OpId, BTreeMap<Vec<u32>, i64>> = BTreeMap::new();
    let mut depth: BTreeMap<OpId, i64> = BTreeMap::new();
    for (id, op) in k.ops() {
        match *op {
            Op::Cb { len, .. } => {
                depth.insert(id, i64::from(len));
            }
            Op::Loop { bound, .. } => {
                // A zero-or-one-trip body is the program's branch, not a trip
                // count: it must not multiply a circular-buffer operation, or a
                // push in one branch and a pop in its sibling get different
                // monomials and the balance reports a phantom imbalance.
                let branch = is_branch(k, bound);
                branch_at.push(if branch {
                    // The label of the loop the guard is decided on: an op in
                    // this body counts once per entry of that loop.
                    guard_loop(k, bound).and_then(|lo| label_loops.iter().position(|l| *l == lo))
                } else {
                    None
                });
                if !branch {
                    labels.push((bounds.key(k, bound)?, k.const_i32(bound)));
                    label_loops.push(id);
                }
                skipped.push(branch);
            }
            Op::EndLoop => {
                branch_at.pop();
                if !skipped.pop().unwrap_or(false) {
                    if labels.pop().is_none() {
                        return Err(crate::status::internal_bug(
                            "sync_cbs: an end-of-loop has no open loop",
                        ));
                    }
                    label_loops.pop();
                }
            }
            Op::Push { cb, n } => {
                let (monomial, factor) = weighted_in_branch(&labels, &branch_at);
                let pages = i64::from(n)
                    .checked_mul(factor)
                    .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                *traffic.entry(cb).or_default().entry(monomial).or_default() += pages;
            }
            Op::Pop { cb, n } => {
                let (monomial, factor) = weighted_in_branch(&labels, &branch_at);
                let pages = i64::from(n)
                    .checked_mul(factor)
                    .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                *traffic.entry(cb).or_default().entry(monomial).or_default() -= pages;
            }
            _ => {}
        }
    }
    for (cb, monomials) in traffic {
        let depth = depth.get(&cb).copied().unwrap_or(0);
        for (monomial, left) in monomials {
            let holds = if monomial.is_empty() {
                // Pages no loop multiplies can only be a constant, and only a
                // pipeline's leftover is allowed: never more than the cb
                // holds, and never a consumer ahead of its producer.
                left >= 0 && left <= depth
            } else {
                // A term in any trip count means the imbalance grows without
                // bound, so some launch trips it.
                left == 0
            };
            if !holds {
                eprintln!(
                    "libskamandros: cb {cb} imbalance {left} pages monomial {monomial:?} depth {depth}"
                );
                // Deep diagnostic for the next rule: with SKAM_CB_DUMP=1 the
                // refusal lists every circular-buffer operation of the cb with the monomial it
                // counts in, so a miscount names its op instead of just a sum.
                if std::env::var_os("SKAM_CB_DUMP").is_some() {
                    let mut labels2: Vec<(u32, Option<i32>)> = Vec::new();
                    for (id, op) in k.ops() {
                        match *op {
                            Op::Loop { bound, .. } => labels2
                                .push((bounds.key(k, bound).unwrap_or(9999), k.const_i32(bound))),
                            Op::EndLoop => {
                                labels2.pop();
                            }
                            Op::Wait { cb: c, .. }
                            | Op::Reserve { cb: c, .. }
                            | Op::Push { cb: c, .. }
                            | Op::Pop { cb: c, .. }
                                if c == cb =>
                            {
                                let (m, f) = weighted(&labels2);
                                eprintln!("sync_cbs:   {op:?} {id} monomial={m:?} x{f}");
                            }
                            Op::Load { buffer, .. } | Op::Store { buffer, .. } if buffer == cb => {
                                eprintln!("sync_cbs:   access {op:?} {id}");
                            }
                            Op::Copy { dst, src, .. } if dst == cb || src == cb => {
                                eprintln!("sync_cbs:   access {op:?} {id}");
                            }
                            Op::Expand { src, .. } | Op::ExpandPull { src, .. } if src == cb => {
                                eprintln!("sync_cbs:   access {op:?} {id}");
                            }
                            Op::Cb { .. } if id == cb => {
                                eprintln!("sync_cbs:   decl {id} ({:?}) {op:?}", k.names.get(&id));
                            }
                            _ => {}
                        }
                    }
                }
                return Err(ttStatus::TT_ERROR_CB_UNBALANCED);
            }
        }
    }
    Ok(())
}

/// A product of trip counts as the multiset of the bounds it multiplies: the
/// product is commutative, so the order the loops are nested in does not
/// matter, only which bounds and how many times each appears.
fn monomial(labels: &[u32]) -> Vec<u32> {
    let mut monomial = labels.to_vec();
    monomial.sort_unstable();
    monomial
}

/// A circular-buffer operation's accounting: its pages times the product of the trip counts it
/// can prove (the folded constant bounds), keyed by the multiset of the ones
/// it cannot (the run-time bounds). A loop consumer's pops cancel an
/// unrolled producer's pushes when the numbers agree (44 = 4 x 11), even
/// though their scopes differ. A bound that folds to a non-positive count
/// proves nothing (a `-1` bound is the ~4.29e9-trip hang): it stays symbolic.
/// A circular-buffer operation inside a zero-or-one-trip body runs at most once
/// per entry of the loop that encloses that body, so that loop's trip count is
/// one for it: tt-metal's `if (last_out) mm_out.push_back(...)` runs once per
/// out block, not once per k block.
fn weighted_in_branch(
    labels: &[(u32, Option<i32>)],
    branch_at: &[Option<usize>],
) -> (Vec<u32>, i64) {
    let enclosing: Vec<usize> = branch_at.iter().filter_map(|at| *at).collect();
    let mut symbolic = Vec::new();
    let mut factor: i64 = 1;
    for (i, (key, bound)) in labels.iter().enumerate() {
        if enclosing.contains(&i) {
            continue;
        }
        match *bound {
            Some(n) if n > 0 => factor *= i64::from(n),
            _ => symbolic.push(*key),
        }
    }
    (monomial(&symbolic), factor)
}

fn weighted(labels: &[(u32, Option<i32>)]) -> (Vec<u32>, i64) {
    let mut symbolic = Vec::new();
    let mut factor: i64 = 1;
    for (key, bound) in labels {
        match *bound {
            Some(n) if n > 0 => factor *= i64::from(n),
            _ => symbolic.push(*key),
        }
    }
    (monomial(&symbolic), factor)
}

/// The scenario a bound is, independent of the `OpId` a segment gives it.
#[derive(Default)]
struct Bounds {
    /// Each value's key, once it has one.
    of: BTreeMap<OpId, u32>,
    /// The keys themselves: a value's op and its operands' keys.
    sigs: BTreeMap<Sig, u32>,
    next: u32,
}

/// What a value's key is computed from.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Sig {
    /// A folded `i32`, so two spellings of one constant agree.
    Int(i32),
    /// A leaf the movers share across the segments they build, so its own id
    /// is its identity.
    Leaf(OpId),
    /// A loop's induction: its nesting depth and the key of its bound. The
    /// movers copy a loop into each segment it appears in, so the same
    /// induction has a different `OpId` per role; the loop it counts is its
    /// identity, not the id the copy gave it.
    Induction(u32, u32),
    Coord(u8),
    Unary(u8, u32),
    Binary(u8, u32, u32),
    Cast(u8, bool, u32),
    Select(u32, u32, u32),
}

impl Bounds {
    /// The key of `value`, interning it on first sight.
    fn key(&mut self, k: &Kernel, value: OpId) -> Result<u32, ttStatus> {
        if let Some(key) = self.of.get(&value) {
            return Ok(*key);
        }
        let sig = if let Some(n) = k.const_i32(value) {
            Sig::Int(n)
        } else {
            match *k.at(value) {
                // A loop's induction value is the loop op itself; a copy in
                // another segment is a different op. Its identity is the loop
                // it counts: its depth and its bound, both structural.
                Op::Loop { bound, .. } => {
                    let mut depth = 0i32;
                    for (id, op) in k.ops() {
                        if id == value {
                            break;
                        }
                        match *op {
                            Op::Loop { .. } => depth += 1,
                            Op::EndLoop => depth -= 1,
                            _ => {}
                        }
                    }
                    let depth = u32::try_from(depth).map_err(|_| {
                        crate::status::internal_bug(
                            "sync_cbs: a loop's induction sits at a negative depth",
                        )
                    })?;
                    Sig::Induction(depth, self.key(k, bound)?)
                }
                Op::GridCoord { axis } => Sig::Coord(axis),
                Op::Unary { op, a } => Sig::Unary(op as u8, self.key(k, a)?),
                Op::Binary { op, a, b } => Sig::Binary(op as u8, self.key(k, a)?, self.key(k, b)?),
                Op::Cast { dtype, src } => Sig::Cast(dtype as u8, false, self.key(k, src)?),
                Op::Bitcast { dtype, src } => Sig::Cast(dtype as u8, true, self.key(k, src)?),
                Op::Select {
                    cond,
                    if_true,
                    if_false,
                } => Sig::Select(
                    self.key(k, cond)?,
                    self.key(k, if_true)?,
                    self.key(k, if_false)?,
                ),
                // A parameter or a variable is the prologue's: every segment
                // names the same op.
                _ => Sig::Leaf(value),
            }
        };
        let key = match self.sigs.get(&sig) {
            Some(key) => *key,
            None => {
                let key = self.next;
                self.next += 1;
                self.sigs.insert(sig, key);
                key
            }
        };
        self.of.insert(value, key);
        Ok(key)
    }
}

/// The cb a `load` reads.
fn consumer_cb(consumers: &[Consumer], load: OpId) -> Result<OpId, ttStatus> {
    consumers
        .iter()
        .find(|consumer| consumer.at == load)
        .map(|consumer| consumer.cb)
        .ok_or_else(|| {
            eprintln!("libskamandros: sync_cbs: load {load} is not a consumer");
            ttStatus::TT_INTERNAL_BUG
        })
}

/// Whether two loop ops name the same scope level: the same bound value
/// (the same `OpId`, which the mover shares across segments — bounds live in
/// the prologue, never duplicated) or two bounds folding to the same
/// constant. Loop `OpId` identity is segment-local (`add_movers` rebuilds
/// every loop per segment), so it must not be compared; the bound is what
/// trips the same number of times. Two distinct run-time bounds stay
/// distinct: with no folded value there is nothing proving equal trips.
fn same_scope(k: &Kernel, a: OpId, b: OpId) -> Result<bool, ttStatus> {
    if a == b {
        return Ok(true);
    }
    let (Op::Loop { bound: ba, .. }, Op::Loop { bound: bb, .. }) = (k.at(a), k.at(b)) else {
        eprintln!("libskamandros: sync_cbs: {a} or {b} is not a loop");
        return Err(ttStatus::TT_INTERNAL_BUG);
    };
    if ba == bb {
        return Ok(true);
    }
    // Two run-time bounds are the same scope: the mover rebuilds every loop per
    // segment, so a producer loop and its consumer never share an id, but a
    // run-time bound folds to `None` on both sides and the rest of this pass
    // already keys scopes that way (`read_keys`/`producer_paths`, `scope_key`).
    Ok(match (k.const_i32(*ba), k.const_i32(*bb)) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    })
}

/// A loop's scope key: its bound's folded value, or `None` when the bound is
/// run-time. Two spellings that fold alike are the same scope; the clones the
/// mover makes of a run-time bound are the same `None`.
/// Whether a loop bound is a comparison cast to i32: the program's branch, a
/// zero-or-one-trip body.
fn is_branch(k: &Kernel, bound: OpId) -> bool {
    if let Op::Cast { src, .. } = *k.at(bound) {
        return matches!(
            *k.at(src),
            Op::Binary {
                op: BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq,
                ..
            }
        );
    }
    false
}

/// The loop a zero-or-one-trip body's guard is decided on, when the guard is a
/// comparison of one loop's index with something else: the body then runs at
/// most once per entry of *that* loop, however deeply it is nested inside it
/// (tt-metal's `if (last_out = block == num_blocks - 1)` inside the subblock
/// nest runs once per out block, not once per subblock trip).
fn guard_loop(k: &Kernel, bound: OpId) -> Option<OpId> {
    let Op::Cast { src, .. } = *k.at(bound) else {
        return None;
    };
    let Op::Binary { a, b, .. } = *k.at(src) else {
        return None;
    };
    [a, b].into_iter().find(|id| matches!(*k.at(*id), Op::Loop { .. }))
}

/// The branch loops of a kernel and the `endloop`s that close them, so a scope
/// walk can treat a branch's body as part of the enclosing scope.
fn branch_loops(k: &Kernel) -> (BTreeSet<OpId>, BTreeSet<OpId>) {
    let mut starts = BTreeSet::new();
    let mut ends = BTreeSet::new();
    let mut open: Vec<bool> = Vec::new();
    for (id, op) in k.ops() {
        match *op {
            Op::Loop { bound, .. } => {
                let branch = is_branch(k, bound);
                if branch {
                    starts.insert(id);
                }
                open.push(branch);
            }
            Op::EndLoop => {
                if matches!(open.pop(), Some(true)) {
                    ends.insert(id);
                }
            }
            _ => {}
        }
    }
    (starts, ends)
}

fn scope_key(k: &Kernel, loop_op: OpId) -> Result<Option<i32>, ttStatus> {
    let Op::Loop { bound, .. } = *k.at(loop_op) else {
        eprintln!("libskamandros: sync_cbs: {loop_op} is not a loop");
        return Err(ttStatus::TT_INTERNAL_BUG);
    };
    if let Some(n) = k.const_i32(bound) {
        return Ok(Some(n));
    }
    // A zero-or-one-trip body is the program's branch: a comparison cast to
    // i32 is a `bool` (0 or 1), so its trip count is at most one and a fill
    // inside it is a fill (`bmm_large_block_zm_fused_bias_activation_metal2.cpp`
    // branches on `enable_reload`/`last_out` inside the k loop; the peeled
    // form was this compiler's stand-in for that branch).
    if let Op::Cast { src, .. } = *k.at(bound) {
        if matches!(
            *k.at(src),
            Op::Binary {
                op: BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq,
                ..
            }
        ) {
            return Ok(Some(1));
        }
    }
    Ok(None)
}

/// The pages one access moves: a `copy` moves the page it names, a block
/// `load`/`store` moves its `m * n` tile pages, and an `expand` publishes the
/// pages it names (its page index is already the last of them).
/// The cb page a `copy`/`load`/`store` names, from its cb-side offset.
///
/// The offset means different things per unit, and the lowering reads it that
/// way (`lower.rs::copy_to`'s `cb_row`): a **tile** or **block** unit's offset
/// is a page, while a **row** or **column** unit's offset is the row/column
/// *inside* a page, so its page is `offset / 32` (the lowering places index `n`
/// at `row n % 32` of page `n / 32`). Reading a row offset as a page made the
/// block extent of a block-form body 225 pages against an 8-page cb (`cb 21
/// block 225 > 8`, card 2026-12-09); reading a column offset as a page made the
/// NormScaleRows kernel's four factor-column reads name pages 0..3 as pages
/// 0..96 (`cb 17: write block 4 != read 97`). The analysis and the lowering
/// must agree or the circular-buffer operations are placed for a different page
/// than the copy fills.
fn cb_page(k: &Kernel, cb: OpId, shape: [crate::ir::Dim; 2], offset: OpId) -> Option<u32> {
    let n = u32::try_from(k.const_i32(offset)?).ok()?;
    let unit = crate::ir::access_shape(shape).ok()?;
    let (dtype, page) = match *k.at(cb) {
        Op::Cb { dtype, page, .. } => (dtype, page),
        _ => return None,
    };
    let page_unit = crate::ir::unit_of(page, dtype).ok()?.0;
    Some(match unit {
        crate::ir::RegShape::Row
        | crate::ir::RegShape::RowRun { .. }
        | crate::ir::RegShape::Column
            if page_unit == crate::ir::RegShape::Tile =>
        {
            n / 32
        }
        _ => n,
    })
}

fn access_pages(k: &Kernel, at: OpId) -> Result<u32, ttStatus> {
    Ok(match *k.at(at) {
        Op::Copy { shape, .. } | Op::Load { shape, .. } | Op::Store { shape, .. } => {
            let (m, n) = crate::ir::access_shape(shape)?.tiles();
            m * n
        }
        _ => 1,
    })
}

/// The cb an op writes, if it writes one.
fn write_cb(op: &Op, cbs: &BTreeSet<OpId>) -> Option<OpId> {
    match *op {
        Op::Store { buffer, .. } if cbs.contains(&buffer) => Some(buffer),
        Op::FillCb { cb, .. } if cbs.contains(&cb) => Some(cb),
        Op::Copy { dst, .. } if cbs.contains(&dst) => Some(dst),
        Op::Expand { src, .. } | Op::ExpandPull { src, .. } if cbs.contains(&src) => Some(src),
        _ => None,
    }
}

/// A scalar operand that is a lane immediate, not a page: a `const`, or a
/// `cast`/`bitcast` chain ending at one (the lowering folds the cast into the
/// immediate).
fn is_scalar_immediate(k: &Kernel, value: OpId) -> bool {
    if k.shape(value) != crate::ir::RegShape::Scalar {
        return false;
    }
    let mut at = value;
    loop {
        match *k.at(at) {
            Op::Cast { src, .. } | Op::Bitcast { src, .. } => at = src,
            Op::Const { .. } => return true,
            _ => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse a program, give it its movers and place its circular-buffer operations. The check
    /// under test is the last step of [`sync_cbs`], so a refusal here is the
    /// balance, not the placement.
    fn balance(text: &str) -> Result<(), ttStatus> {
        let k = Kernel::parse(text).expect("the program parses");
        let mut k = crate::mover::add_movers(&k).expect("the movers are added");
        k.sync_cbs()
    }

    /// One loop, both cbs written and read inside it: the shape every
    /// pipeline has, and the one the whole suite is built on.
    const BALANCED: &str = "\
grid 1,1
%n = param i32 0
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%step = const i32 1
%i = loop %n
%o = mul %i %step
copy 32,32 %bi [0] = %in [%o]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [%o] = %bo [0]
endloop
";

    #[test]
    fn a_balanced_pipeline_is_accepted() {
        assert_eq!(balance(BALANCED), Ok(()));
    }

    /// The conv de-interleave's transpose body, verbatim in shape: one page is
    /// filled by the reader (`copy`), read by the unpacker (`load`), **written
    /// back by the pack** (`store`) and read out by the reader (`copy`). Two
    /// producer roles on one page is not describable by the one-reserve/one-push
    /// circular-buffer operation and is the recorded deadlock; it wedged the card
    /// (tile (1,2), generation 2580, ack static at the previous generation,
    /// status/panic words undefined). The repair is the pack's own page, and
    /// the refusal is what makes the next body of this shape a compile error
    /// rather than a launch that never starts.
    #[test]
    fn a_page_written_by_two_producer_roles_is_refused() {
        let text = "\
grid 1,1
%in = param f32 1024
%out = param_mut f32 1024
%bi = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bi [0] = %y
copy 32,32 %out [0] = %bi [0]
";
        assert_eq!(balance(text), Err(ttStatus::TT_ERROR_CB_BLOCK));
        // The same body with the pack on its own page is accepted: the repair
        // the refusal names.
        let repaired = text
            .replace("store 32,32 %bi [0] = %y", "store 32,32 %bo [0] = %y")
            .replace(
                "copy 32,32 %out [0] = %bi [0]",
                "copy 32,32 %out [0] = %bo [0]",
            )
            .replace(
                "%bi = buffer f32 32,32",
                "%bi = buffer f32 32,32\n%bo = buffer f32 32,32",
            );
        assert_eq!(balance(&repaired), Ok(()));
    }

    /// The producer's loop and the consumer's are different loops with
    /// different launch arguments. Nothing proves they trip the same number of
    /// times, so for some arguments one role waits for a page that never comes.
    #[test]
    fn a_cb_moved_by_two_different_bounds_is_refused() {
        let text = "\
grid 1,1
%n = param i32 0
%m = param i32 0
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%i = loop %n
copy 32,32 %bi [0] = %in [0]
endloop
%j = loop %m
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
endloop
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_UNBALANCED),
            "a producer loop and a consumer loop with different bounds"
        );
    }

    /// The bound is an expression, so the movers rebuild it once per segment:
    /// the two cores hold two distinct `OpId`s for the same trip count. The
    /// bound's identity is structural, or this legal pipeline is refused.
    #[test]
    fn a_bound_rebuilt_per_segment_is_still_one_bound() {
        let text = "\
grid 1,1
%a = param i32 0
%b = param i32 0
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%per = mul %a %b
%step = const i32 1
%i = loop %per
%o = mul %i %step
copy 32,32 %bi [0] = %in [%o]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [%o] = %bo [0]
endloop
";
        let k = Kernel::parse(text).expect("the program parses");
        let mut k = crate::mover::add_movers(&k).expect("the movers are added");
        let bounds: Vec<OpId> = k
            .ops()
            .filter_map(|(_, op)| match *op {
                Op::Loop { bound, .. } => Some(bound),
                _ => None,
            })
            .collect();
        assert!(
            bounds.len() >= 2,
            "the loop is copied into more than one segment"
        );
        assert_ne!(
            bounds[0], bounds[1],
            "the movers rebuilt the bound, so identity would refuse it"
        );
        assert_eq!(k.sync_cbs(), Ok(()));
    }

    /// A bound computed inside the enclosing loop names that loop's induction.
    /// The movers rebuild the bound for every segment, so each copy's induction
    /// is a different `OpId`; the induction's identity is the loop it counts
    /// (its depth and its bound), not the id the copy gave it. Without that the
    /// reader and writer carry `[per, ishead]` and the compute segment `[per]`,
    /// and the check refuses a legal body.
    #[test]
    fn a_conditional_bound_inside_the_enclosing_loop_is_one_bound() {
        let text = "\
grid 1,1
%px = param f32 1024
%po = param f32 1024
%bx = buffer f32 32,32
%bo = buffer f32 32,32
%zero = const f32 0
%nh = const i32 32
%one = const i32 1
%izero = const i32 0
%per = const i32 1
%j = loop %per
%isheadb = cmplt %j %nh
%c = sel %isheadb %one %izero
%l = loop %c
copy 32,32 %bx [0] = %px [0]
load 32,32 %x = %bx [0]
%y = add %x %zero
store 32,32 %bo [0] = %y
copy 32,32 %po [0] = %bo [0]
endloop
endloop
";
        assert_eq!(balance(text), Ok(()));
    }

    /// The same product of trip counts, with the loops nested in the opposite
    /// order: a product is commutative, and only the multiset of bounds counts.
    #[test]
    fn nested_bounds_match_in_either_order() {
        let text = "\
grid 1,1
%n = param i32 0
%m = param i32 0
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%i = loop %n
%j = loop %m
copy 32,32 %bi [0] = %in [0]
endloop
endloop
%k = loop %m
%l = loop %n
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
endloop
endloop
";
        assert_eq!(balance(text), Ok(()));
    }

    /// A cb may end holding pages — a producer one page ahead of its consumer
    /// is a pipeline — as long as they fit in the cb.
    #[test]
    fn a_leftover_that_fits_the_cb_is_accepted() {
        let text = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = neg %x
copy 32,32 %bi [0] = %in [0]
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";
        assert_eq!(balance(text), Ok(()));
    }

    /// One page more than the cb holds is a producer that blocks in
    /// `reserve` with no consumer left to free a page.
    #[test]
    fn a_leftover_deeper_than_the_cb_is_refused() {
        let text = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = neg %x
copy 32,32 %bi [0] = %in [0]
copy 32,32 %bi [0] = %in [0]
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_UNBALANCED),
            "two pages left in a one-page cb"
        );
    }

    /// cumulative-wait probe: tt-metal's CB contract
    /// (`tt_metal/hw/inc/api/dataflow/dataflow_api.h`, `cb_wait_front` doc)
    /// requires repeated waits without an intervening pop to carry cumulative
    /// totals (8, 16, 24, 32, then one pop of 32 — never 8, 8, 8, 8).
    /// Placement emits one Wait per read site, so a second Wait on a CB whose
    /// first is still unpopped is correct only with a cumulative `n`. This
    /// walks the placed circular-buffer operations in program order and asserts that shape
    /// never occurs: every Wait's pages are popped before the next Wait on
    /// the same CB. The counting half (the totals rule on push/pop) is pinned
    /// by `deadlock::tests::cumulative_waits_without_a_pop_finish`.
    #[test]
    fn waits_without_a_pop_are_cumulative() {
        fn placed(text: &str) -> Kernel {
            let k = Kernel::parse(text).expect("the program parses");
            let mut k = crate::mover::add_movers(&k).expect("the movers are added");
            k.sync_cbs().expect("the circular-buffer operations place");
            k
        }
        fn check(k: &Kernel, name: &str) {
            let mut unpopped: BTreeMap<OpId, u32> = BTreeMap::new();
            for (id, op) in k.ops() {
                match *op {
                    Op::Wait { cb, n } => {
                        let p = unpopped.entry(cb).or_default();
                        assert!(
                            *p == 0,
                            "{name}: Wait {id} on {cb} for {n} with {p} pages still unpopped: \
                         repeated waits without a pop must be cumulative"
                        );
                        *p += n;
                    }
                    Op::Pop { cb, n } => {
                        let p = unpopped.entry(cb).or_default();
                        assert!(
                            *p >= n,
                            "{name}: Pop {id} on {cb} for {n} with only {p} pages waited"
                        );
                        *p -= n;
                    }
                    _ => {}
                }
            }
        }
        check(&placed(BALANCED), "balanced loop");
        check(
            &placed(
                "\
grid 1,1
%n = param i32 0
%m = param i32 0
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%i = loop %n
%j = loop %m
copy 32,32 %bi [0] = %in [0]
endloop
endloop
%k = loop %m
%l = loop %n
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
endloop
endloop
",
            ),
            "nested bounds",
        );
        check(
            &placed(
                "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%n = const i32 4
store 32,32 %acc = %zero
store 32,32 %sp [0] = %acc
%i = loop %n
load 32,32 %v = %sp [0]
%w = neg %v
store 32,32 %sp [0] = %w
endloop
load 32,32 %r = %sp [0]
%s = neg %r
store 32,32 %bo [0] = %s
copy 32,32 %out [0] = %bo [0]
",
            ),
            "loop-carried spill",
        );
        check(
            &placed(
                "\
grid 1,1
%in = param bf16 8192
%out = param bf16 8192
%bp = buffer bf16 32,256
%bo = buffer bf16 32,256
%acc = acc f32 128,64
%zero = const f32 0
store 128,64 %acc = %zero
store 128,64 %bp [0] = %acc
store 128,64 %bp [0] = %acc
store 128,64 %bp [0] = %acc
store 128,64 %bp [0] = %acc
load 128,64 %acc = %bp [0]
load 128,64 %acc = %bp [0]
load 128,64 %acc = %bp [0]
load 128,64 %acc = %bp [0]
store 128,64 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
copy 32,32 %out [1] = %bo [1]
copy 32,32 %out [2] = %bo [2]
copy 32,32 %out [3] = %bo [3]
copy 32,32 %out [4] = %bo [4]
copy 32,32 %out [5] = %bo [5]
copy 32,32 %out [6] = %bo [6]
copy 32,32 %out [7] = %bo [7]
",
            ),
            "8-page block",
        );
    }

    /// One cb page has one producer scope. A depth-0 copy that sync_cbs would treat
    /// as a prologue sub-write is only that when it precedes the loop that pushes
    /// and pops the page; the same copy *after* the loop is a second producer, and
    /// its page is one circular-buffer operation out of step with the loop's pushes and pops.
    #[test]
    fn a_tail_write_after_the_loops_page_is_refused() {
        let text = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%bo = buffer f32 32,32
%n = const i32 4
%i = loop %n
copy 32,32 %bo [0] = %in [%i]
load 32,32 %x = %bo [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [%i] = %bo [0]
endloop
copy 32,32 %bo [0] = %in [0]
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_BLOCK),
            "the depth-0 tail is a second producer on the loop's page"
        );
    }

    /// The index is the page, so an index at or past the cb's page count has no
    /// address. This is tt-metal's `cb_access_within_bounds`
    /// (`circular_buffer_interface.h:132`: `fifo_rd_ptr + (start + n) *
    /// fifo_page_size <= fifo_limit`) as a compile-time refusal -- tt-metal
    /// asserts it at run time only because its index is a run-time value. The
    /// band's tail stored to `%bc` by the `%interm` generation page and reached
    /// page 28 of 16; that wedge is what the check exists to prevent.
    #[test]
    fn a_page_index_past_the_cb_is_refused() {
        let text = "\
grid 1,1
%n = const i32 4
%in = param f32 8192
%out = param f32 8192
%bi = buffer f32 32,64
%i = loop %n
copy 32,32 %bi [%i] = %in [%i]
copy 32,32 %out [%i] = %bi [%i]
endloop
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_BLOCK),
            "four pages walked into a two-page cb"
        );
    }

    /// The same walk one page shorter is the last page, not past it: the bound
    /// is the cb's own end, inclusive of its last page.
    #[test]
    fn a_page_index_at_the_last_page_is_accepted() {
        let text = "\
grid 1,1
%n = const i32 2
%in = param f32 8192
%out = param f32 8192
%bi = buffer f32 32,64
%i = loop %n
copy 32,32 %bi [%i] = %in [%i]
copy 32,32 %out [%i] = %bi [%i]
endloop
";
        assert_eq!(balance(text), Ok(()));
    }

    /// A `1,1` unit is one element, so its index counts *elements of a page*,
    /// not pages: element 3 of a 32-element row page is page 0 of a one-page
    /// cb. Reading the index as a page count named page 3 of one page.
    #[test]
    fn an_element_index_is_not_a_page_index() {
        let text = "\
grid 1,1
%in = param f32 2048
%n = const i32 4
%bi = buffer f32 1,32
copy 1,32 %bi [0] = %in [0]
load 1,1 %x = %bi [0]
%i = loop %n
store 1,1 %bi [%i] = %x
load 1,1 %y = %bi [%i]
endloop
";
        assert_eq!(balance(text), Ok(()));
    }

    /// The live-row fill: a depth-0 `4,32`/`1,32` sub-write before the loop rewrites
    /// the same page. No depth-0 consumer takes the fill's rows and the deeper,
    /// consumed copy takes the page over, so the fill never reserves or pushes and
    /// is legal.
    #[test]
    fn a_prologue_sub_write_before_the_loops_page_is_accepted() {
        let text = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%bo = buffer f32 32,32
%n = const i32 4
copy 4,32 %bo [0] = %in [0]
%i = loop %n
copy 4,32 %bo [0] = %in [%i]
copy 4,32 %out [%i] = %bo [0]
endloop
";
        assert_eq!(balance(text), Ok(()));
    }

    /// A fill: the writer's whole loop ends before the reader's loop starts, so
    /// its pages are resident and the reader waits for them once.
    #[test]
    fn a_fill_read_after_its_writer_loop_is_accepted() {
        let text = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%bi = buffer f32 32,128
%bo = buffer f32 32,32
%n = const i32 4
%three = const i32 3
%k = loop %n
copy 32,32 %bi [%k] = %in [%k]
endloop
%m = loop %three
load 32,32 %x = %bi [%m]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [%m] = %bo [0]
endloop
";
        assert_eq!(balance(text), Ok(()));
    }

    /// The conv de-interleave's transpose body as the example emits it
    /// (`qwen35-tt::conv_transpose_program`, scaled to four pages): a page
    /// filled by the mover, read by the unpacker, **written back by the pack**
    /// in the same loop trip and read out by the mover. This is the body that
    /// wedged the card; it is a program-text fixture here so the
    /// refusal is proved without a device.
    #[test]
    fn the_conv_transpose_body_is_refused() {
        let text = "\
grid 1,1
%ps = param f32 4096
%po = param_mut f32 4096
%bin = buffer f32 32,32
%np = const i32 4
%p = loop %np
  copy 32,32 %bin [0] = %ps [%p]
  load 32,32 %x = %bin [0]
  %y = transpose %x
  store 32,32 %bin [0] = %y
  copy 32,32 %po [%p] = %bin [0]
endloop
";
        assert_eq!(balance(text), Err(ttStatus::TT_ERROR_CB_BLOCK));
    }

    /// The same cb read by a loop that starts before the writer's loop: the pages
    /// are not there yet, so it is not a fill and gets the real verdict. Both loops
    /// are in the compute section (a packer store writes, the unpacker reads), so
    /// their source order is the program order the fill rule reads.
    #[test]
    fn a_read_that_can_start_before_the_writer_loop_is_refused() {
        let text = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%bi = buffer f32 32,128
%bo = buffer f32 32,32
%n = const i32 4
%q = const i32 3
%m = loop %n
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [%m] = %bo [0]
endloop
%k = loop %q
load 32,32 %z = %bo [0]
%w = neg %z
store 32,32 %bi [%k] = %w
endloop
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_TODO_CB_READ_OUTSIDE_LOOP),
            "the reading loop can run before the filling loop"
        );
    }

    /// A fill writes once; more pages than the cb holds cannot be resident.
    #[test]
    fn a_fill_deeper_than_its_cb_is_refused() {
        let text = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%bi = buffer f32 32,128
%bo = buffer f32 32,32
%n = const i32 5
%k = loop %n
copy 32,32 %bi [%k] = %in [%k]
endloop
%m = loop 4
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [%m] = %bo [0]
endloop
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_UNBALANCED),
            "five pages do not fit a four-page cb"
        );
    }

    /// A block access moves its `m*n` pages of a 32x32 page: a `store 128,64` is
    /// eight pages, and the `load 128,64` that takes it back is eight too. Four
    /// stores and four loads through one ring are 32 pages on both sides; the
    /// prefill body's chunk partials (`cb 19 imbalance 24 pages` on the library
    /// before this rule) are exactly this shape.
    #[test]
    fn a_block_store_and_load_move_the_same_pages() {
        let text = "\
grid 1,1
%in = param bf16 8192
%out = param bf16 8192
%bp = buffer bf16 32,256
%bo = buffer bf16 32,256
%acc = acc f32 128,64
%zero = const f32 0
store 128,64 %acc = %zero
store 128,64 %bp [0] = %acc
store 128,64 %bp [0] = %acc
store 128,64 %bp [0] = %acc
store 128,64 %bp [0] = %acc
load 128,64 %acc = %bp [0]
load 128,64 %acc = %bp [0]
load 128,64 %acc = %bp [0]
load 128,64 %acc = %bp [0]
store 128,64 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
copy 32,32 %out [1] = %bo [1]
copy 32,32 %out [2] = %bo [2]
copy 32,32 %out [3] = %bo [3]
copy 32,32 %out [4] = %bo [4]
copy 32,32 %out [5] = %bo [5]
copy 32,32 %out [6] = %bo [6]
copy 32,32 %out [7] = %bo [7]
";
        assert_eq!(
            balance(text),
            Ok(()),
            "an 8-page block access on both sides"
        );
    }

    /// A block wider than the cb's depth never reaches the circular-buffer operations: the
    /// access check refuses it at parse time (`TT_ERROR_ACCESS_SHAPE`), so
    /// the reserve can never wrap under the block. This pins that refusal
    /// for the 8-pages-over-1-page shape.
    #[test]
    fn a_block_wider_than_its_cb_is_refused_at_parse() {
        let text = "\
grid 1,1
%in = param bf16 8192
%out = param bf16 8192
%bp = buffer bf16 32,32
%bo = buffer bf16 32,256
%acc = acc f32 128,64
%zero = const f32 0
store 128,64 %acc = %zero
store 128,64 %bp [0] = %acc
load 128,64 %acc = %bp [0]
store 128,64 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
copy 32,32 %out [1] = %bo [1]
copy 32,32 %out [2] = %bo [2]
copy 32,32 %out [3] = %bo [3]
copy 32,32 %out [4] = %bo [4]
copy 32,32 %out [5] = %bo [5]
copy 32,32 %out [6] = %bo [6]
copy 32,32 %out [7] = %bo [7]
";
        assert_eq!(
            Kernel::parse(text),
            Err(ttStatus::TT_ERROR_ACCESS_SHAPE),
            "an 8-page block over a 1-page cb"
        );
    }

    /// The loop-carried spill through one page: a body reads the page at its
    /// top, rewrites it at its bottom and the epilogue reads it again, with a
    /// publish strictly before the body. tt-metal's CB is a counter FIFO, so
    /// trip k's wait sees trip k-1's push and the shape compiles.
    #[test]
    fn a_single_page_loop_carried_spill_with_a_prologue_is_accepted() {
        let text = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%n = const i32 4
store 32,32 %acc = %zero
store 32,32 %sp [0] = %acc
%i = loop %n
load 32,32 %v = %sp [0]
%w = neg %v
store 32,32 %sp [0] = %w
endloop
load 32,32 %r = %sp [0]
%s = neg %r
store 32,32 %bo [0] = %s
copy 32,32 %out [0] = %bo [0]
";
        assert_eq!(balance(text), Ok(()), "a prologue-covered carried spill");
    }

    /// No publish before the body: trip 0's read waits for a push only the
    /// trip's own write makes. The fill rule now owns the outside-the-loop read
    /// (the write loop ends before it, so the block is the writes' trip count)
    /// and refuses it on capacity: four trips into a one-page cb
    /// (`TT_ERROR_CB_UNBALANCED`, "a fill is written once and must fit").
    #[test]
    fn a_loop_carried_spill_without_a_prologue_is_refused() {
        let text = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%n = const i32 4
store 32,32 %acc = %zero
%i = loop %n
load 32,32 %v = %sp [0]
%w = neg %v
store 32,32 %sp [0] = %w
endloop
load 32,32 %r = %sp [0]
%s = neg %r
store 32,32 %bo [0] = %s
copy 32,32 %out [0] = %bo [0]
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_UNBALANCED),
            "trip 0 self-waits with no prologue publish"
        );
    }

    /// The prologue publishes through a dynamic index, so nothing proves it
    /// publishes the page the body carries: trip 0's read of page 0 has no
    /// strictly-earlier push it can name. `check_hazards` refuses it here.
    #[test]
    fn a_spill_whose_prologue_misses_its_page_is_refused() {
        let text = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%pi = param i32 0
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%n = const i32 4
store 32,32 %acc = %zero
store 32,32 %sp [%pi] = %acc
%i = loop %n
load 32,32 %v = %sp [0]
%w = neg %v
store 32,32 %sp [0] = %w
endloop
load 32,32 %r = %sp [0]
%s = neg %r
store 32,32 %bo [0] = %s
copy 32,32 %out [0] = %bo [0]
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_BLOCK),
            "no page-0 publish before the body that carries page 0"
        );
    }

    /// Two reads of one page before the body's publish: the second read waits
    /// for a push the trip makes only once — the one-page analogue of the
    /// simultaneous liveness tt-metal's `cb_prev_max`/`cb_cur_max` pair
    /// carries on two CBs.
    #[test]
    fn a_second_read_before_the_publish_is_refused() {
        let text = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%n = const i32 4
store 32,32 %acc = %zero
store 32,32 %sp [0] = %acc
%i = loop %n
load 32,32 %v = %sp [0]
load 32,32 %u = %sp [0]
%w = add %v %u
store 32,32 %sp [0] = %w
endloop
load 32,32 %r = %sp [0]
%s = neg %r
store 32,32 %bo [0] = %s
copy 32,32 %out [0] = %bo [0]
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_BLOCK),
            "two readers of one page with one publish a trip"
        );
    }

    /// A derived block the cb cannot hold is refused where it is derived, not
    /// stamped for the parser to refuse: `verify` must never see a program
    /// its own parse rejects.
    #[test]
    fn a_derived_block_wider_than_its_cb_is_refused() {
        let text = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%sp = buffer f32 32,64
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%n = const i32 4
store 32,32 %acc = %zero
store 32,32 %sp [0] = %acc
store 32,32 %sp [1] = %acc
store 32,32 %sp [2] = %acc
store 32,32 %sp [3] = %acc
%i = loop %n
load 32,32 %v = %sp [0]
%w = neg %v
store 32,32 %sp [0] = %w
endloop
load 32,32 %r = %sp [0]
%s = neg %r
store 32,32 %bo [0] = %s
copy 32,32 %out [0] = %bo [0]
";
        assert_eq!(
            balance(text),
            Err(ttStatus::TT_ERROR_CB_BLOCK),
            "four named slots fuse to a 4-page block over a 2-page cb"
        );
    }

    /// The balance counts pages times the product of the provable trip counts: an
    /// unrolled producer's 44 pushes at depth 0 cancel a loop consumer's pops
    /// when 44 = 4 x 11, even though the scopes differ (`cb 53 imbalance -11
    /// pages monomial [0] depth 88` on the 4-stage fused body before this rule).
    /// What the loops prove is the number, not the nesting: order is irrelevant
    /// and a run-time bound stays symbolic.
    #[test]
    fn trip_counts_balance_by_product_not_scope() {
        assert_eq!(weighted(&[(0, Some(4)), (1, Some(11))]), (vec![], 44));
        assert_eq!(weighted(&[(1, Some(11)), (0, Some(4))]), (vec![], 44));
        assert_eq!(weighted(&[]), (vec![], 1));
        assert_eq!(weighted(&[(0, None)]), (vec![0], 1));
        assert_eq!(weighted(&[(0, Some(4)), (1, None)]), (vec![1], 4));
    }

    /// A ring of `d` entries of one page, filled with `d - 1` pages and then
    /// rotated one entry per trip: producer `(k + d - 1) mod d`, consumer
    /// `k mod d`. The steady-state indices wrap, so they name no extent; the
    /// ring rule folds them modulo the ring length instead of counting them
    /// as new pages (`cb 18 writes 0/8` on the rolling reader before it).
    /// Helper: the lead is a parameter so the overlap cases spell their own.
    fn ring_program(lead: &str) -> String {
        format!(
            "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bn = buffer f32 32,96
%bo = buffer f32 32,32
%n = param i32 0
%cd = const i32 3
%cdm1 = const i32 2
%zero = const i32 0
%one = const i32 1
copy 32,32 %bn [0] = %in [0]
copy 32,32 %bn [1] = %in [0]
%k = loop %n
%pe = add %k {lead}
%pslot = mod %pe %cd
copy 32,32 %bn [%pslot] = %in [0]
%rslot = mod %k %cd
load 32,32 %w = %bn [%rslot]
%y = neg %w
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
endloop
"
        )
    }

    #[test]
    fn a_ring_wrap_of_d_minus_one_ahead_is_accepted() {
        assert_eq!(
            balance(&ring_program("%cdm1")),
            Ok(()),
            "producer (k + d - 1) mod d against consumer k mod d is one entry revisited"
        );
    }

    /// The producer on the consumer's own slot overwrites the live entry: two
    /// live entries overlap, and the rule refuses instead of green-lighting it.
    #[test]
    fn a_ring_wrap_on_the_live_entry_is_refused() {
        let text = ring_program("%zero");
        assert_eq!(
            balance(&text),
            Err(ttStatus::TT_ERROR_CB_BLOCK),
            "producer k mod d against consumer k mod d overwrites the live entry"
        );
    }

    /// One ahead is still an overlap: the free slot is `d - 1` ahead, and only
    /// that distance keeps the producer off the consumer's entry.
    #[test]
    fn a_ring_wrap_one_ahead_is_refused() {
        let text = ring_program("%one");
        assert_eq!(
            balance(&text),
            Err(ttStatus::TT_ERROR_CB_BLOCK),
            "producer (k + 1) mod d against consumer k mod d overlaps within a trip"
        );
    }

    /// A spill-shape loop over named slots balances and compiles: four depth-0
    /// writes to distinct pages, then a loop reading them back one page per
    /// trip. Each trip waits for and releases exactly the page it moves; every
    /// slot's write keeps its own reserve+push, so every trip's wait is
    /// satisfiable, and the trip order is the program's own. Reversed
    /// invariant 3: this class must compile, not refuse
    /// `TT_TODO_CB_MULTI_WRITE_OUTSIDE_LOOP`.
    const SPILL_LOOP: &str = "\
grid 1,1
%n = param i32 0
%in = param f32 4096
%out = param f32 4096
%bi = buffer f32 32,128
%bo = buffer f32 32,32
%c0 = const i32 0
%c1 = const i32 1
%c2 = const i32 2
%c3 = const i32 3
%c4 = const i32 4
%unit = const f32 1
copy 32,32 %bi [%c0] = %in [0]
copy 32,32 %bi [%c1] = %in [1]
copy 32,32 %bi [%c2] = %in [2]
copy 32,32 %bi [%c3] = %in [3]
%i = loop %c4
load 32,32 %x = %bi [%i]
%y = add %x %unit
store 32,32 %bo [0] = %y
copy 32,32 %out [%i] = %bo [0]
endloop
";

    #[test]
    fn a_spill_loop_over_named_slots_balances() {
        assert_eq!(balance(SPILL_LOOP), Ok(()));
    }

    #[test]
    fn a_spill_loop_over_named_slots_paces() {
        let k = Kernel::parse(SPILL_LOOP).expect("the spill body parses");
        crate::compile::compile(&k, crate::mir::Target::Blackhole)
            .expect("the spill loop compiles");
    }
}
