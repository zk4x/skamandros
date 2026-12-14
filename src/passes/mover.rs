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

use std::collections::BTreeMap;

use crate::dtype::RegShape;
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
/// The launch head's channel endpoint table: one word per channel, so a
/// tensor's bank needs only its endpoint looked up, not carried. It is the
/// head's first word, so the mover's table pointer is `A0 + 4 * bank`, the
/// same three instructions the old per-tensor pair table took.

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
    /// The enclosing loops, outermost first: the old loop op and its induction.
    path: Vec<(OpId, OpId)>,
    /// The copy itself, with the offsets still naming the old program.
    op: Op,
    /// Into a cb (the reader segment) or out of one (the writer segment).
    reader: bool,
}

/// The page a staging cb holds for a row a parameter access names.
///
/// A tile is its own page. A row that lands in `Dst` gets a page of its own —
/// the value contiguous, sixteen elements to a face row. A row an `Src` reader
/// consumes, or one lane of an assembly, is staged into a tile page: the FPU's
/// broadcast reads row 0 of each face and an assembly fills one tile row per
/// lane, so both read the tile's own layout and neither needs an unpack. A
/// column is not staged from a parameter at all: its thirty-two elements are one
/// lane column of a tile, not a run the NoC can gather.
fn page_of(
    shape: [crate::dtype::Dim; 2],
    src_only: bool,
) -> Result<[crate::dtype::Dim; 2], ttStatus> {
    match crate::dtype::access_shape(shape)? {
        crate::dtype::RegShape::Tile => Ok([32, 32]),
        crate::dtype::RegShape::Row => Ok(if src_only { [32, 32] } else { shape }),
        // A run is a copy unit: a `load`/`store` of one has no page or lane
        // layout, so it is refused rather than staged as a row.
        crate::dtype::RegShape::RowRun { .. }
        | crate::dtype::RegShape::Column
        | crate::dtype::RegShape::Scalar
        | crate::dtype::RegShape::Block { .. } => {
            fail!(
                ttStatus::TT_TODO_ACCESS_SHAPE,
                "a parameter access of shape {shape:?}, which is not a tile or a row"
            )
        }
    }
}

/// Does `value` only feed readers that take it straight into `Src` (the FPU's
/// broadcast, `matmul`, `sum`, `max`)? Such a value never enters `Dst`, so its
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

/// Stage every parameter access, split the list into the three segments, and
/// insert the cb operations.
impl Kernel {
    pub fn add_movers(&mut self) -> Result<(), ttStatus> {
        let out = add_movers_of(self)?;
        *self = out;
        Ok(())
    }
}
fn add_movers_of(k: &Kernel) -> Result<Kernel, ttStatus> {
    let mut m = Mover {
        old: k,
        prologue: Vec::new(),
        staged: 0,
        created: 0,
        compute: Vec::new(),
        copies: Vec::new(),
        prologue_of: BTreeMap::new(),
        cb_of: BTreeMap::new(),
        staged_of: BTreeMap::new(),
        map: BTreeMap::new(),
        loops: Vec::new(),
        names: Vec::new(),
    };
    m.walk()?;
    m.assemble()
}

struct Mover<'a> {
    old: &'a Kernel,
    /// The parameters, variables, cbs, shapes and literals, before any
    /// segment, each with the old id it was defined at.
    prologue: Vec<(OpId, Op)>,
    staged: usize,
    /// How many values this pass created, for [`Mover::fresh`].
    created: u32,
    /// The compute segment's ops, with their loop structure, and the old id
    /// each was defined at.
    compute: Vec<(OpId, Op)>,
    copies: Vec<Copy>,
    /// Old prologue value to its new id.
    prologue_of: BTreeMap<OpId, OpId>,
    /// Old cb value to its new id.
    cb_of: BTreeMap<OpId, OpId>,
    /// Old parameter, with the page layout its access names, to the cb it was
    /// staged through. A parameter read both as a tile and as a row keeps one
    /// cb per layout.
    staged_of: BTreeMap<(OpId, [crate::dtype::Dim; 2]), OpId>,
    /// Old induction to the new loop op being built, inside one segment.
    map: BTreeMap<OpId, OpId>,
    /// The loop nesting being walked, outermost first.
    loops: Vec<(OpId, OpId)>,
    /// The names of the values this pass created.
    names: Vec<(OpId, String)>,
}

impl Mover<'_> {
    /// One pass over the program: the prologue is emitted, the compute ops are
    /// collected, and the copies are recorded with their loop path.
    fn walk(&mut self) -> Result<(), ttStatus> {
        for (id, op) in self.old.ops() {
            match *op {
                Op::Param { .. } | Op::Variable { .. } | Op::Cb { .. } => {
                    self.prologue.push((id, op.clone()));
                }
                // A shape and the literals it names are the prologue's too: a
                // parameter's shape operand must be defined before it.
                Op::Const { .. } | Op::Shape(_) => {
                    self.prologue.push((id, op.clone()));
                }
                Op::VirtLoop { .. } => {
                    self.compute.push((id, op.clone()));
                    self.loops.push((id, id));
                }
                Op::VirtEndLoop => {
                    self.compute.push((id, op.clone()));
                    self.loops.pop();
                }
                Op::Copy {
                    dst,
                    src,
                    dst_offset,
                    src_offset,
                    shape,
                    span,
                } => {
                    let reader = self.old.is_param(src);
                    let writer = self.old.is_param(dst);
                    if reader == writer {
                        let _ = (dst, src);
                        fail!(
                            ttStatus::TT_ERROR_COPY_ENDS,
                            "copy from {src:?} to {dst:?} has reader = {reader} and writer = {writer}"
                        )
                    }
                    self.copies.push(Copy {
                        path: self.loops.clone(),
                        op: Op::Copy {
                            dst,
                            src,
                            dst_offset,
                            src_offset,
                            shape,
                            span,
                        },
                        reader,
                    });
                }
                // A collective is a reader-segment move: it publishes a page
                // the segment filled, or hands one on. It is copied into the
                // segment with the loops it lives under, exactly as a copy is.
                // A pull moves its page by the receivers' reads, but its
                // place in the segment is the same.
                Op::Expand {
                    src,
                    offset,
                    pages,
                    span,
                    from,
                } => {
                    self.copies.push(Copy {
                        path: self.loops.clone(),
                        op: Op::Expand {
                            src,
                            offset,
                            pages,
                            span,
                            from,
                        },
                        reader: true,
                    });
                }
                Op::ExpandPull {
                    src,
                    offset,
                    pages,
                    span,
                    from,
                } => {
                    self.copies.push(Copy {
                        path: self.loops.clone(),
                        op: Op::ExpandPull {
                            src,
                            offset,
                            pages,
                            span,
                            from,
                        },
                        reader: true,
                    });
                }
                Op::Roll { src, span, by } => {
                    self.copies.push(Copy {
                        path: self.loops.clone(),
                        op: Op::Roll { src, span, by },
                        reader: true,
                    });
                }
                Op::Load {
                    buffer,
                    offset,
                    shape,
                    ..
                } if self.old.is_param(buffer) => {
                    // A lane's own index is an assembly, which fills the tile's
                    // rows; a single unit an `Src` reader consumes keeps the
                    // tile's layout; anything else lands in `Dst`.
                    let src_layout =
                        self.old.shape(offset) != RegShape::Scalar || src_only(self.old, id);
                    let page = page_of(shape, src_layout)?;
                    let cb = self.stage(buffer, page)?;
                    let zero = self.zero()?;
                    // The copy moves the access's unit, which the cb page
                    // holds in its own layout (`narrow_pair` places it).
                    self.copies.push(Copy {
                        path: self.loops.clone(),
                        op: Op::Copy {
                            dst: cb,
                            src: buffer,
                            dst_offset: zero,
                            src_offset: offset,
                            shape,
                            span: crate::dtype::Span::WHOLE,
                        },
                        reader: true,
                    });
                    self.compute.push((
                        id,
                        Op::Load {
                            buffer: cb,
                            offset: zero,
                            shape,
                            into: None,
                        },
                    ));
                }
                Op::Store {
                    src,
                    buffer,
                    offset,
                    shape,
                    ..
                } if self.old.is_param(buffer) => {
                    // The cb is written by the packer before the copy runs, so
                    // it holds the value contiguous whatever its consumer.
                    let page = page_of(shape, false)?;
                    let cb = self.stage(buffer, page)?;
                    let zero = self.zero()?;
                    // As on the load side: the copy moves the access's own unit.
                    self.copies.push(Copy {
                        path: self.loops.clone(),
                        op: Op::Copy {
                            dst: buffer,
                            src: cb,
                            dst_offset: offset,
                            src_offset: zero,
                            shape,
                            span: crate::dtype::Span::WHOLE,
                        },
                        reader: false,
                    });
                    self.compute.push((
                        id,
                        Op::Store {
                            src,
                            buffer: cb,
                            offset: zero,
                            shape,
                            add: false,
                        },
                    ));
                }
                _ => self.compute.push((id, op.clone())),
            }
        }
        Ok(())
    }

    /// Define the staging cb of a parameter access, one page of the
    /// parameter's element in the layout the access names.
    fn stage(&mut self, param: OpId, page: [crate::dtype::Dim; 2]) -> Result<OpId, ttStatus> {
        if let Some(cb) = self.staged_of.get(&(param, page)).copied() {
            return Ok(cb);
        }
        if self.old.shape(param) != crate::dtype::RegShape::Tile {
            let _ = param;
            fail!(
                ttStatus::TT_TODO_SCALAR_PARAMETER,
                "parameter {param:?} is a {:?}, not a tile",
                self.old.shape(param)
            )
        }
        let name = format!("stage{}", self.staged);
        self.staged += 1;
        let cb = self.fresh()?;
        self.prologue.push((
            cb,
            Op::Cb {
                dtype: self.old.dtype(param),
                page,
                len: 1,
            },
        ));
        self.names.push((cb, name));
        self.staged_of.insert((param, page), cb);
        Ok(cb)
    }

    /// An id no old op has, for a value this pass creates.
    ///
    /// Ids are handed out downwards from `u32::MAX - 1`, away from the old
    /// program's, so a pass-created value never collides with a parsed one.
    fn fresh(&mut self) -> Result<OpId, ttStatus> {
        let Some(left) = u32::MAX
            .checked_sub(1)
            .and_then(|top| top.checked_sub(self.created))
        else {
            return Err(crate::status::internal_bug(
                "mover: the pass created more values than an OpId can hold",
            ));
        };
        self.created += 1;
        Ok(OpId(left))
    }

    /// A zero offset.
    fn zero(&mut self) -> Result<OpId, ttStatus> {
        let id = self.fresh()?;
        self.prologue.push((
            id,
            Op::Const {
                dtype: crate::dtype::INDEX,
                bits: 0,
            },
        ));
        Ok(id)
    }

    /// Assemble the three segments around the prologue.
    fn assemble(&mut self) -> Result<Kernel, ttStatus> {
        let mut out = Kernel::default();
        let mut map: BTreeMap<OpId, OpId> = BTreeMap::new();
        let prologue = std::mem::take(&mut self.prologue);
        for (old, mut op) in prologue {
            crate::dtype::renumber(&mut op, &map)?;
            out.copy_shape_from(self.old, &mut op, &map)?;
            let id = out.push_id(OpKind::Virtual, op);
            map.insert(old, id);
            if matches!(self.old.op(old), Some(Op::Cb { .. })) || self.is_staged(old) {
                self.cb_of.insert(old, id);
            }
            if let Some((_, name)) = self.names.iter().find(|(at, _)| *at == old) {
                out.names.insert(id, name.clone());
            }
        }
        // The segments name the prologue's values, so they are given the map.
        self.prologue_of = map.clone();
        self.segment(&mut out, true)?;
        out.push(OpKind::Virtual, Op::EndReader);
        // The compute segment's operands are the old ids; the prologue and the
        // ops already copied into this kernel have new ones, so the map is
        // carried through the stream.
        let compute = std::mem::take(&mut self.compute);
        for (old, op) in compute {
            let mut op = op;
            crate::dtype::renumber(&mut op, &map)?;
            out.copy_shape_from(self.old, &mut op, &map)?;
            let id = out.push_id(OpKind::Virtual, op);
            if !old.is_null() {
                map.insert(old, id);
            }
        }
        out.push(OpKind::Virtual, Op::EndCompute);
        // The writer's copies name the prologue and their own clones only: a
        // value the compute segment defines lives inside its loops.
        self.segment(&mut out, false)?;
        Ok(out)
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
    fn segment(&mut self, into: &mut Kernel, reader: bool) -> Result<(), ttStatus> {
        let moves: Vec<Copy> = self
            .copies
            .iter()
            .filter(|copy| copy.reader == reader)
            .cloned()
            .collect();
        // The old `(loop, induction)` pair of every loop the segment is
        // currently inside, outermost first.
        let mut open: Vec<(OpId, OpId)> = Vec::new();
        for copy in &moves {
            let common = open
                .iter()
                .zip(&copy.path)
                .take_while(|(here, there)| here.0 == there.0)
                .count();
            while open.len() > common {
                let Some((_, old_ind)) = open.pop() else {
                    return Err(crate::status::internal_bug(
                        "mover: the loop stack underflowed while closing it",
                    ));
                };
                into.push(OpKind::Virtual, Op::VirtEndLoop);
                self.map.remove(&old_ind);
            }
            for (old_loop, old_ind) in copy.path[common..].iter().copied() {
                let Op::VirtLoop { bound, .. } = *self.old.at(old_loop) else {
                    fail!(
                        ttStatus::TT_ERROR_ENDLOOP_WITHOUT_LOOP,
                        "the loop path names {old_loop:?}, which is {:?}, not a Loop",
                        self.old.at(old_loop)
                    )
                };
                let bound = self.clone_value(into, bound)?;
                let new = into.push_id(
                    OpKind::Virtual,
                    Op::VirtLoop {
                        bound,
                        unroll: false,
                    },
                );
                self.map.insert(old_ind, new);
                open.push((old_loop, old_ind));
            }
            self.bodies(into, std::slice::from_ref(copy))?;
        }
        while let Some((_, old_ind)) = open.pop() {
            into.push(OpKind::Virtual, Op::VirtEndLoop);
            self.map.remove(&old_ind);
        }
        Ok(())
    }

    /// Emit one group's moves.
    fn bodies(&mut self, into: &mut Kernel, group: &[Copy]) -> Result<(), ttStatus> {
        for copy in group {
            match copy.op.clone() {
                Op::Expand {
                    src,
                    offset,
                    pages,
                    span,
                    from,
                }
                | Op::ExpandPull {
                    src,
                    offset,
                    pages,
                    span,
                    from,
                } => {
                    self.new_cb(src)?;
                    let src = self.clone_value(into, src)?;
                    let offset = self.clone_value(into, offset)?;
                    let pages = self.clone_value(into, pages)?;
                    let span = self.clone_span(into, span)?;
                    let from = self.clone_span(into, from)?;
                    match &copy.op {
                        Op::Expand { .. } => into.push(
                            OpKind::Virtual,
                            Op::Expand {
                                src,
                                offset,
                                pages,
                                span,
                                from,
                            },
                        ),
                        _ => into.push(
                            OpKind::Virtual,
                            Op::ExpandPull {
                                src,
                                offset,
                                pages,
                                span,
                                from,
                            },
                        ),
                    };
                    continue;
                }
                Op::Roll { src, span, by } => {
                    self.new_cb(src)?;
                    let src = self.clone_value(into, src)?;
                    let span = self.clone_span(into, span)?;
                    let dx = self.clone_value(into, by[0])?;
                    let dy = self.clone_value(into, by[1])?;
                    into.push(
                        OpKind::Virtual,
                        Op::Roll {
                            src,
                            span,
                            by: [dx, dy],
                        },
                    );
                    continue;
                }
                _ => {}
            }
            let Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                shape,
                span,
            } = copy.op
            else {
                return Err(crate::status::internal_bug(
                    "mover: a copy group holds a non-copy op",
                ));
            };
            // The copy's cb must be one this pass placed.
            self.new_cb(if copy.reader { dst } else { src })?;
            let dst = self.clone_value(into, dst)?;
            let src = self.clone_value(into, src)?;
            let dst_offset = self.clone_value(into, dst_offset)?;
            let src_offset = self.clone_value(into, src_offset)?;
            let span = self.clone_span(into, span)?;
            // The producer reserves a free page and publishes it; the consumer
            // waits for a published page and releases it (tt-metal's
            // `writer_unary_1.cpp` is `cb_wait_front`/`cb_pop_front`). Those
            // circular-buffer operations are `sync_cbs`'s: this pass only places the copy.
            into.push(
                OpKind::Virtual,
                Op::Copy {
                    dst,
                    src,
                    dst_offset,
                    src_offset,
                    shape,
                    span,
                },
            );
        }
        Ok(())
    }

    /// Rebuild a span inside the segment being built.
    fn clone_span(
        &mut self,
        into: &mut Kernel,
        span: crate::dtype::Span,
    ) -> Result<crate::dtype::Span, ttStatus> {
        Ok(crate::dtype::Span {
            x: self.clone_extent(into, span.x)?,
            y: self.clone_extent(into, span.y)?,
        })
    }

    fn clone_extent(
        &mut self,
        into: &mut Kernel,
        extent: crate::dtype::Extent,
    ) -> Result<crate::dtype::Extent, ttStatus> {
        Ok(match extent {
            crate::dtype::Extent::Whole => crate::dtype::Extent::Whole,
            crate::dtype::Extent::At(a) => crate::dtype::Extent::At(self.clone_value(into, a)?),
            crate::dtype::Extent::Range(a, b) => {
                crate::dtype::Extent::Range(self.clone_value(into, a)?, self.clone_value(into, b)?)
            }
        })
    }

    /// Whether `id` is a value this pass created (rather than one of the old
    /// program's).
    fn is_staged(&self, id: OpId) -> bool {
        self.staged_of.values().any(|cb| *cb == id)
    }

    /// The new id of a cb.
    fn new_cb(&self, old: OpId) -> Result<OpId, ttStatus> {
        self.cb_of
            .get(&old)
            .copied()
            .ok_or(ttStatus::TT_ERROR_NOT_A_BUFFER)
    }

    /// Rebuild `old`'s value inside the segment being built: a prologue value
    /// is shared, an induction comes from the loop copy, and anything else the
    /// segment needs is rebuilt from its definition.
    fn clone_value(&mut self, into: &mut Kernel, old: OpId) -> Result<OpId, ttStatus> {
        if let Some(new) = self
            .prologue_of
            .get(&old)
            .or_else(|| self.cb_of.get(&old))
            .or_else(|| self.map.get(&old))
            .copied()
        {
            return Ok(new);
        }
        match self.old.at(old).clone() {
            Op::Const { dtype, bits } => {
                Ok(into.push_id(OpKind::Virtual, Op::Const { dtype, bits }))
            }
            Op::GridCoord { axis } => Ok(into.push_id(OpKind::Virtual, Op::GridCoord { axis })),
            Op::Unary { op, a } => {
                let a = self.clone_value(into, a)?;
                Ok(into.push_id(OpKind::Virtual, Op::Unary { op, a }))
            }
            Op::Binary { op, a, b } => {
                let a = self.clone_value(into, a)?;
                let b = self.clone_value(into, b)?;
                Ok(into.push_id(OpKind::Virtual, Op::Binary { op, a, b }))
            }
            Op::Cast { dtype, src } => {
                let src = self.clone_value(into, src)?;
                Ok(into.push_id(OpKind::Virtual, Op::Cast { dtype, src }))
            }
            Op::Bitcast { dtype, src } => {
                let src = self.clone_value(into, src)?;
                Ok(into.push_id(OpKind::Virtual, Op::Bitcast { dtype, src }))
            }
            Op::Select {
                cond,
                if_true,
                if_false,
            } => {
                let cond = self.clone_value(into, cond)?;
                let if_true = self.clone_value(into, if_true)?;
                let if_false = self.clone_value(into, if_false)?;
                Ok(into.push_id(
                    OpKind::Virtual,
                    Op::Select {
                        cond,
                        if_true,
                        if_false,
                    },
                ))
            }
            // A vector index's bases live in the page the program copied, so
            // the load that names it has to be in the moved program too: the
            // lowering reads the page's address out of it per lane. The load
            // itself stays a definition — nothing unpacks it — because a value
            // only a copy's index reads never enters a `Dst` slot.
            Op::Load {
                buffer,
                offset,
                shape,
                ..
            } => {
                let buffer = self.clone_value(into, buffer)?;
                let offset = self.clone_value(into, offset)?;
                Ok(into.push_id(
                    OpKind::Virtual,
                    Op::Load {
                        buffer,
                        offset,
                        shape,
                        into: None,
                    },
                ))
            }
            other => {
                let _ = other;
                fail!(
                    ttStatus::TT_ERROR_VALUE_UNDEFINED,
                    "the mover cannot clone {other:?}"
                )
            }
        }
    }
}
