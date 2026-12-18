// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The movers: the virtual-IR pass that stages parameter accesses and draws the
//! three segments.
//!
//! A `load`/`store_to` against a parameter is staged through a fresh one-page
//! L1 cb, with the copy that fills or drains it (`Op::CopyTo`), exactly as
//! zyx's `tt_add_movers` turns an access against a `Global` into a `Copy` into a
//! circular buffer plus the register access.
//!
//! The same pass splits the one list into three segments — the reader's ops,
//! the compute ops, the writer's — with `Op::EndReader`/`Op::EndCompute`. The
//! cb operations (`Op::Wait`/`Reserve`/`Push`/`Pop`) are not this pass's:
//! [`crate::sync_cbs`] places them, on the assembled program, before lowering.
//!
//! The segments are *copies* of the program's loops, not a reordering: a copy
//! that lives inside two loops appears in the reader segment inside two loops
//! of its own, with their own induction values and the index expression rebuilt
//! over them. That is what lets the reader run its traffic at its own pace
//! while the compute segment keeps the same indices.

use std::collections::{BTreeMap, BTreeSet};

use crate::dtype::RegShape;
use crate::dtype::{Dim, INDEX, Span};
use crate::kernel::{Kernel, OpId, OpKind};
use crate::module::ParamKind;
use crate::op::Op;
use crate::status::ttStatus;
use tt_isa::arch::blackhole::noc::niu::TxnId;

/// Transaction ID every addressed request uses. A mover issues in order and
/// drains after each copy, so one ID is enough.
pub const TXN: TxnId = match TxnId::new(1) {
    Some(txn) => txn,
    None => panic!("transaction id 1 exists"),
};

/// The download list's ID (`firmware/src/corpus.rs::service_downloads`) must
/// be disjoint from the copies' and the collectives': the next generation's
/// `noc::reset` clears every ID's outstanding counter, and a shared or late
/// ID is the counter-underflow wedge class (`tt_isa::…::dm::TXN_DOWNLOAD`).
const _: () = assert!(tt_isa::arch::blackhole::dm::TXN_DOWNLOAD != TXN.index() as u8);

// The head's words and the record tag are the wire layout (`crate::wire`),
// shared with the firmware that reads the block.
pub use crate::wire::{ARG_HEAD, ARG_IFACE, ARG_RECORD_HI, ARG_RECORD_LO, ARG_TILE, MAX_BANKS};

/// The multicast sites' base: the four-word block each `expand` owns in every
/// tile. The site index is a compile-time constant, so the lowering adds its
/// offset to this base instead of the base being baked into the program.
pub const ARG_MCAST_SITES: i32 = 13 * 4;
/// The coordinate table's base: one packed NoC coordinate per logical
/// `(x, y)`, so a rectangle or a neighbour can be named in the coordinates the
/// NoC actually routes on.
pub const ARG_COORDS: i32 = 14 * 4;
/// The launch grid's extents, for the wrap a `roll` over a whole axis takes.
pub const ARG_GRID_X: i32 = 15 * 4;
pub const ARG_GRID_Y: i32 = 16 * 4;

/// The launch head's channel count, one word after the eight grid/interface
/// words.
pub const ARG_BANKS: i32 = 8 * 4;
/// Words an interleaved parameter's block occupies: its 32-bit base and its
/// page size. The base is the same in every channel, so the channel table the
/// block used to carry is now one table in the head ([`ARG_BANK_HI`]) and the
/// channel count one word ([`ARG_BANKS`]).
pub const INTERLEAVED_WORDS: usize = 2;

/// Words one parameter's argument block occupies.
///
/// A scalar takes a value and a reserved word. An interleaved tensor takes its
/// 32-bit base and page: every bank starts the tensor at the same base, so the
/// mover resolves a page's channel on the core from those two words, the
/// head's channel count and the head's endpoint table (tt-metal's
/// `InterleavedAddrGen` / `get_noc_addr_from_bank_id`). The width is a
/// function of the parameter's kind, so the layout is still a function of the
/// parameter's index alone on both the compiler's side and the runtime's.
pub const fn arg_words(kind: ParamKind) -> usize {
    match kind {
        ParamKind::Scalar => 2,
        // `param_mut` is the same tensor with a declared write, so it takes
        // the same width.
        ParamKind::Tensor { .. } | ParamKind::TensorMut { .. } => INTERLEAVED_WORDS,
    }
}

/// The byte offset of each parameter's block in the launch arguments, in
/// program order.
pub fn arg_blocks(params: &[ParamKind]) -> Vec<i32> {
    let mut words = ARG_HEAD;
    let mut blocks = Vec::with_capacity(params.len());
    for kind in params {
        blocks.push((words * 4) as i32);
        words += arg_words(*kind);
    }
    blocks
}

/// The byte offset, inside a parameter's block, of its page size. The base is
/// at offset 0; the channel count and the endpoints live in the head.
pub const fn interleaved_page() -> i32 {
    4
}

/// One operand of a copy, with the loops it lives under.
#[derive(Clone)]
struct Copy {
    /// The original op this move replaces, unlinked from the list; null when
    /// this pass synthesized the move (a staged access's cb fill or drain).
    orig: OpId,
    /// The enclosing loops, outermost first: the old loop op and its induction.
    path: Vec<(OpId, OpId)>,
    /// The copy itself, with the offsets still naming the old program.
    op: Op,
    /// Into a cb (the reader segment) or out of one (the writer segment).
    reader: bool,
}

/// The page a staging cb holds for a row a parameter access names.
///
/// A tile is its own page. A row that lands in `DstId` gets a page of its own —
/// the value contiguous, sixteen elements to a face row. A row an `Src` reader
/// consumes, or one lane of an assembly, is staged into a tile page: the FPU's
/// broadcast reads row 0 of each face and an assembly fills one tile row per
/// lane, so both read the tile's own layout and neither needs an unpack. A
/// column is not staged from a parameter at all: its thirty-two elements are one
/// lane column of a tile, not a run the NoC can gather.
fn page_of(shape: [crate::dtype::Dim; 2], src_only: bool) -> Result<[crate::dtype::Dim; 2], ttStatus> {
    match crate::dtype::access_shape(shape)? {
        crate::dtype::RegShape::Tile => Ok([32, 32]),
        crate::dtype::RegShape::Row => Ok(if src_only { [32, 32] } else { shape }),
        // A run is a copy unit: a `load`/`store` of one has no page or lane
        // layout, so it is refused rather than staged as a row.
        crate::dtype::RegShape::RowRun { .. } | crate::dtype::RegShape::Column | crate::dtype::RegShape::Scalar | crate::dtype::RegShape::Block { .. } => {
            fail!(ttStatus::TT_TODO_ACCESS_SHAPE, "a parameter access of shape {shape:?}, which is not a tile or a row")
        }
    }
}

/// Does `value` only feed readers that take it straight into `Src` (the FPU's
/// broadcast, `matmul`, `sum`, `max`)? Such a value never enters `DstId`, so its
/// page keeps the tile's own layout.
fn src_only(k: &Kernel, value: OpId) -> bool {
    let mut read = false;
    // A type-level `tf32` cast is a rename, not a reader: the consumer that
    // names the cast is the value's real reader.
    let mut roots: std::collections::BTreeSet<OpId> = std::collections::BTreeSet::from([value]);
    for (id, op) in k.ops() {
        for v in op.parameters() {
            if !roots.contains(&v) {
                continue;
            }
            if let Op::Cast { src, dtype } = *op
                && v == src
                && crate::dtype::tf32_cast_is_alias(k.dtype(src), dtype)
            {
                roots.insert(id);
                continue;
            }
            // A copy's own ends are not reads of its index, and an index is a
            // lane base, not a datapath operand.
            if matches!(*op, Op::Copy { dst, src, .. } if v != dst && v != src) {
                continue;
            }
            if let Some((tile, narrow)) = crate::dtype::broadcast_pair(k, op)
                && (v == tile || v == narrow)
            {
                read = true;
                continue;
            }
            match *op {
                Op::Matmul { a, b, .. } if v == a || v == b => read = true,
                Op::Sum { x, s, .. } if v == x || v == s => read = true,
                Op::Max { x, .. } if v == x => read = true,
                _ => return false,
            }
        }
    }
    read
}

/// The pass's scratch state: what the walk records and the segments read. It
/// holds no program snapshot — the ops stay in the list, and these are the ids,
/// loop paths and move records the re-emit needs. A carrier keeps the helpers'
/// signatures to one line each; threading the same lookups through every helper
/// wraps three of them across nine lines apiece.
#[derive(Default)]
struct Ctx {
    /// The prologue's values in merged order: parameters, variables, cbs, shapes
    /// and literals in stream order, with each access's staging cb and zero
    /// interleaved where it was staged.
    order: Vec<OpId>,
    /// The same values, for [`clone_value`]'s shared lookup.
    prologue: BTreeSet<OpId>,
    /// The cbs this pass placed — a `CbId` op or a staging cb — the operands
    /// [`bodies`] accepts.
    placed: BTreeSet<OpId>,
    /// One staging cb per parameter and page layout: a parameter read both as a
    /// tile and as a row keeps one cb per layout.
    staged_of: BTreeMap<(OpId, [Dim; 2]), OpId>,
    /// The moves to re-emit, in program order, each with the loop path it lived
    /// under and the original op it replaces.
    copies: Vec<Copy>,
    /// Old induction to the new loop op, inside the segment being built.
    map: BTreeMap<OpId, OpId>,
    /// Where the segment being built goes: before the compute block's first op
    /// (the reader segment), or appended at the list's tail (the writer).
    at: Option<OpId>,
}

/// Stage every parameter access, split the list into the three segments, and
/// insert the cb operations.
///
/// The walk is in place on the existing op list: the prologue's values stay and
/// move before the compute block, a staged access is rewritten through `at_mut`
/// after the walk, and every move is unlinked and re-emitted into a segment as a
/// clone of the loop nest it lived under. `unlink` keeps the slab entry, so no id
/// is reused, and every inserted op takes a fresh id — the program's references
/// stay valid throughout.
impl Kernel {
    pub fn add_movers(&mut self) -> Result<(), ttStatus> {
        let mut c = Ctx::default();
        // The loop nesting being walked, outermost first.
        let mut loops: Vec<(OpId, OpId)> = Vec::new();
        // Staged accesses to rewrite after the walk: a rewrite during the walk
        // would change what [`src_only`] and [`Kernel::shape`] see for a later
        // access, and the pass must read the program as it was written.
        let mut rewrites: Vec<(OpId, OpId, OpId)> = Vec::new();
        let (mut first_compute, mut last_compute) = (None, None);
        let mut mark = |at: OpId| {
            if first_compute.is_none() {
                first_compute = Some(at);
            }
            last_compute = Some(at);
        };
        // The walk's extent is the original tail: the staging ops this pass
        // pushes append after it, and the walk stops there so it never re-walks
        // a value it just created.
        let end = self.tail;
        let mut at = self.head;
        while !at.is_null() {
            let next = self.ops[at].next;
            match *self.at(at) {
                Op::CbId { .. } => {
                    c.order.push(at);
                    c.prologue.insert(at);
                    c.placed.insert(at);
                }
                Op::Param { .. } | Op::Variable { .. } => {
                    c.order.push(at);
                    c.prologue.insert(at);
                }
                // A shape and the literals it names are the prologue's too: a
                // parameter's shape operand must be defined before it.
                Op::Const { .. } | Op::Shape(_) => {
                    c.order.push(at);
                    c.prologue.insert(at);
                }
                Op::VirtLoop { .. } => {
                    loops.push((at, at));
                    mark(at);
                }
                Op::VirtEndLoop => {
                    loops.pop();
                    mark(at);
                }
                Op::Copy { dst, src, dst_offset, src_offset, shape, ref span } => {
                    let reader = self.is_param(src);
                    let writer = self.is_param(dst);
                    if reader == writer {
                        fail!(ttStatus::TT_ERROR_COPY_ENDS, "copy from {src:?} to {dst:?} has reader = {reader} and writer = {writer}");
                    }
                    c.copies.push(Copy { orig: at, path: loops.clone(), op: Op::copy(dst, src, dst_offset, src_offset, shape, span.clone()), reader });
                }
                // A collective is a reader-segment move: it publishes a page
                // the segment filled, or hands one on. It is copied into the
                // segment with the loops it lives under, exactly as a copy is.
                // A pull moves its page by the receivers' reads, but its
                // place in the segment is the same.
                Op::Expand { src, offset, pages, ref span, ref from } => {
                    c.copies.push(Copy { orig: at, path: loops.clone(), op: Op::expand(src, offset, pages, span.clone(), from.clone()), reader: true });
                }
                Op::ExpandPull { src, offset, pages, ref span, ref from } => {
                    c.copies.push(Copy { orig: at, path: loops.clone(), op: Op::expand_pull(src, offset, pages, span.clone(), from.clone()), reader: true });
                }
                Op::Roll { src, ref span, by } => {
                    c.copies.push(Copy { orig: at, path: loops.clone(), op: Op::Roll { src, span: span.clone(), by }, reader: true });
                }
                Op::Load { buffer, offset, shape, .. } if self.is_param(buffer) => {
                    // A lane's own index is an assembly, which fills the tile's
                    // rows; a single unit an `Src` reader consumes keeps the
                    // tile's layout; anything else lands in `DstId`.
                    let src_layout = self.shape(offset) != RegShape::Scalar || src_only(self, at);
                    let page = page_of(shape, src_layout)?;
                    let (cb, zero) = stage_access(self, &mut c, buffer, page)?;
                    // The copy moves the access's unit, which the cb page
                    // holds in its own layout (`narrow_pair` places it).
                    c.copies.push(Copy { orig: OpId::NULL, path: loops.clone(), op: Op::copy(cb, buffer, zero, offset, shape, Span::whole()), reader: true });
                    rewrites.push((at, cb, zero));
                    mark(at);
                }
                Op::Store { buffer, offset, shape, .. } if self.is_param(buffer) => {
                    // The cb is written by the packer before the copy runs, so
                    // it holds the value contiguous whatever its consumer.
                    let page = page_of(shape, false)?;
                    let (cb, zero) = stage_access(self, &mut c, buffer, page)?;
                    // As on the load side: the copy moves the access's own unit.
                    c.copies.push(Copy { orig: OpId::NULL, path: loops.clone(), op: Op::copy(buffer, cb, offset, zero, shape, Span::whole()), reader: false });
                    rewrites.push((at, cb, zero));
                    mark(at);
                }
                _ => mark(at),
            }
            if at == end {
                break;
            }
            at = next;
        }
        // The segments re-emit the moves as clones, so the originals leave the
        // list; their slab entries stay, so no id is reused.
        for copy in &c.copies {
            if !copy.orig.is_null() {
                self.unlink(copy.orig);
            }
        }
        // Rewrite the staged accesses now that the walk has finished reading.
        for (id, cb, zero) in rewrites {
            let new = match self.at(id) {
                Op::Load { shape, .. } => Op::load(cb, zero, *shape, None),
                Op::Store { src, shape, .. } => Op::store(*src, cb, zero, *shape, false),
                other => unreachable!("mover: a staged rewrite names {other:?}, not an access"),
            };
            *self.at_mut(id) = new;
        }
        // Assemble the three segments around the compute block.
        match first_compute {
            None => {
                // No compute op: the prologue is the whole list already in merged
                // order (nothing was staged), and the segments append after it.
                c.at = None;
                segment(self, &mut c, true)?;
                self.push(OpKind::Virtual, Op::EndReader);
                self.push(OpKind::Virtual, Op::EndCompute);
                segment(self, &mut c, false)?;
            }
            Some(anchor) => {
                // The prologue moves before the first compute op, in merged order.
                for &id in &c.order {
                    self.move_op_before(id, anchor);
                }
                c.at = Some(anchor);
                segment(self, &mut c, true)?;
                self.insert_op_before(anchor, OpKind::Virtual, Op::EndReader);
                let last = last_compute.expect("a compute op exists");
                self.insert_op_after(last, OpKind::Virtual, Op::EndCompute);
                // The writer's segment appends after `EndCompute`.
                c.at = None;
                segment(self, &mut c, false)?;
            }
        }
        Ok(())
    }
}

/// Define a parameter access's staging cb — one page of the parameter's element
/// in the layout the access names — and its zero offset, both prologue values.
fn stage_access(k: &mut Kernel, c: &mut Ctx, param: OpId, page: [Dim; 2]) -> Result<(OpId, OpId), ttStatus> {
    let cb = match c.staged_of.get(&(param, page)).copied() {
        Some(cb) => cb,
        None => {
            let shape = k.shape(param);
            if shape != RegShape::Tile {
                fail!(ttStatus::TT_TODO_SCALAR_PARAMETER, "parameter {param:?} is a {shape:?}, not a tile");
            }
            let dtype = k.dtype(param);
            let cb = k.push_id(OpKind::Virtual, Op::cb(dtype, page, 1));
            c.order.push(cb);
            c.prologue.insert(cb);
            c.placed.insert(cb);
            c.staged_of.insert((param, page), cb);
            cb
        }
    };
    let zero = k.push_id(OpKind::Virtual, Op::const_op(INDEX, 0));
    c.order.push(zero);
    c.prologue.insert(zero);
    Ok((cb, zero))
}

/// Emit `op` into the segment being built: before the compute block's first op
/// (the reader segment), or appended at the list's tail (the writer segment).
fn emit(k: &mut Kernel, c: &Ctx, op: Op) -> OpId {
    match c.at {
        Some(at) => k.insert_op_before(at, OpKind::Virtual, op),
        None => k.push_id(OpKind::Virtual, op),
    }
}

/// Rebuild `old`'s value inside the segment being built: a prologue value is
/// shared, an induction comes from the loop copy, and anything else the segment
/// needs is rebuilt from its definition.
fn clone_value(k: &mut Kernel, c: &Ctx, old: OpId) -> Result<OpId, ttStatus> {
    if c.prologue.contains(&old) {
        return Ok(old);
    }
    if let Some(new) = c.map.get(&old).copied() {
        return Ok(new);
    }
    match k.at(old).clone() {
        Op::Const { dtype, bits } => Ok(emit(k, c, Op::Const { dtype, bits })),
        Op::GridCoord { axis } => Ok(emit(k, c, Op::GridCoord { axis })),
        Op::Unary { op, a } => {
            let a = clone_value(k, c, a)?;
            Ok(emit(k, c, Op::Unary { op, a }))
        }
        Op::Binary { op, a, b } => {
            let a = clone_value(k, c, a)?;
            let b = clone_value(k, c, b)?;
            Ok(emit(k, c, Op::Binary { op, a, b }))
        }
        Op::Cast { dtype, src } => {
            let src = clone_value(k, c, src)?;
            Ok(emit(k, c, Op::Cast { dtype, src }))
        }
        Op::Bitcast { dtype, src } => {
            let src = clone_value(k, c, src)?;
            Ok(emit(k, c, Op::Bitcast { dtype, src }))
        }
        Op::Select { cond, if_true, if_false } => {
            let cond = clone_value(k, c, cond)?;
            let if_true = clone_value(k, c, if_true)?;
            let if_false = clone_value(k, c, if_false)?;
            Ok(emit(k, c, Op::select(cond, if_true, if_false)))
        }
        // A vector index's bases live in the page the program copied, so
        // the load that names it has to be in the moved program too: the
        // lowering reads the page's address out of it per lane. The load
        // itself stays a definition — nothing unpacks it — because a value
        // only a copy's index reads never enters a `DstId` slot.
        Op::Load { buffer, offset, shape, .. } => {
            let buffer = clone_value(k, c, buffer)?;
            let offset = clone_value(k, c, offset)?;
            Ok(emit(k, c, Op::load(buffer, offset, shape, None)))
        }
        other => fail!(ttStatus::TT_ERROR_VALUE_UNDEFINED, "the mover cannot clone {other:?}"),
    }
}

/// Rebuild a span inside the segment being built.
fn clone_span(k: &mut Kernel, c: &Ctx, span: &Span) -> Result<Span, ttStatus> {
    Ok(Span::new(clone_extent(k, c, span.x())?, clone_extent(k, c, span.y())?))
}

fn clone_extent(k: &mut Kernel, c: &Ctx, extent: crate::dtype::Extent) -> Result<crate::dtype::Extent, ttStatus> {
    Ok(match extent {
        crate::dtype::Extent::Whole => crate::dtype::Extent::Whole,
        crate::dtype::Extent::At(a) => crate::dtype::Extent::At(clone_value(k, c, a)?),
        crate::dtype::Extent::Range(a, b) => crate::dtype::Extent::Range(clone_value(k, c, a)?, clone_value(k, c, b)?),
    })
}

/// One mover segment: its moves, in program order, each inside a copy of
/// the loops it lived under.
///
/// The loops are shared between moves that live under the same old loop,
/// not reopened per move: the reader's A block and B block are two nests in
/// one iteration of the k loop, which is how tt-metal's reader reads them
/// (`reader_bmm_tile_layout_in0.cpp`: `cb_reserve_back`, the in0 reads, the
/// in1 reads, the multicasts, `cb_push_back`, all in one `block` iteration).
/// Reopening the k loop per nest would read every A block before any B
/// block and publish them all after, which is neither that order nor a
/// circular-buffer operation the cbs can hold.
///
/// A peeled prologue and a peeled epilogue share the empty path but the k
/// loop sits between them, so the nesting is still closed around it: the
/// loops a move needs are opened from the common prefix with the last move,
/// and the prefix is what keeps the k loop open across a block's reads.
fn segment(k: &mut Kernel, c: &mut Ctx, reader: bool) -> Result<(), ttStatus> {
    // The old `(loop, induction)` pair of every loop the segment is
    // currently inside, outermost first.
    let mut open: Vec<(OpId, OpId)> = Vec::new();
    let moves: Vec<Copy> = c.copies.iter().filter(|copy| copy.reader == reader).cloned().collect();
    for copy in &moves {
        let common = open.iter().zip(&copy.path).take_while(|(here, there)| here.0 == there.0).count();
        while open.len() > common {
            let Some((_, old_ind)) = open.pop() else {
                return Err(crate::status::internal_bug("mover: the loop stack underflowed while closing it"));
            };
            emit(k, c, Op::VirtEndLoop);
            c.map.remove(&old_ind);
        }
        for (old_loop, old_ind) in copy.path[common..].iter().copied() {
            let Op::VirtLoop { bound, .. } = *k.at(old_loop) else {
                fail!(ttStatus::TT_ERROR_ENDLOOP_WITHOUT_LOOP, "the loop path names {old_loop:?}, which is {:?}, not a Loop", k.at(old_loop))
            };
            let bound = clone_value(k, c, bound)?;
            let new = emit(k, c, Op::virt_loop(bound, false));
            c.map.insert(old_ind, new);
            open.push((old_loop, old_ind));
        }
        bodies(k, c, copy)?;
    }
    while let Some((_, old_ind)) = open.pop() {
        emit(k, c, Op::VirtEndLoop);
        c.map.remove(&old_ind);
    }
    Ok(())
}

/// Emit one group's moves.
fn bodies(k: &mut Kernel, c: &Ctx, copy: &Copy) -> Result<(), ttStatus> {
    match copy.op.clone() {
        Op::Expand { src, offset, pages, span, from } | Op::ExpandPull { src, offset, pages, span, from } => {
            // The collective's cb must be one this pass placed.
            if !c.placed.contains(&src) {
                return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
            }
            let src = clone_value(k, c, src)?;
            let offset = clone_value(k, c, offset)?;
            let pages = clone_value(k, c, pages)?;
            let span = clone_span(k, c, &span)?;
            let from = clone_span(k, c, &from)?;
            match &copy.op {
                Op::Expand { .. } => emit(k, c, Op::expand(src, offset, pages, span, from)),
                _ => emit(k, c, Op::expand_pull(src, offset, pages, span, from)),
            };
            return Ok(());
        }
        Op::Roll { src, span, by } => {
            if !c.placed.contains(&src) {
                return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
            }
            let src = clone_value(k, c, src)?;
            let span = clone_span(k, c, &span)?;
            let dx = clone_value(k, c, by[0])?;
            let dy = clone_value(k, c, by[1])?;
            emit(k, c, Op::roll(src, span, [dx, dy]));
            return Ok(());
        }
        _ => {}
    }
    let Op::Copy { dst, src, dst_offset, src_offset, shape, ref span } = copy.op else {
        return Err(crate::status::internal_bug("mover: a copy group holds a non-copy op"));
    };
    // The copy's cb must be one this pass placed.
    let cb = if copy.reader { dst } else { src };
    if !c.placed.contains(&cb) {
        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
    }
    let dst = clone_value(k, c, dst)?;
    let src = clone_value(k, c, src)?;
    let dst_offset = clone_value(k, c, dst_offset)?;
    let src_offset = clone_value(k, c, src_offset)?;
    let span = clone_span(k, c, span)?;
    // The producer reserves a free page and publishes it; the consumer
    // waits for a published page and releases it (tt-metal's
    // `writer_unary_1.cpp` is `cb_wait_front`/`cb_pop_front`). Those
    // circular-buffer operations are `sync_cbs`'s: this pass only places the copy.
    emit(k, c, Op::copy(dst, src, dst_offset, src_offset, shape, span));
    Ok(())
}
