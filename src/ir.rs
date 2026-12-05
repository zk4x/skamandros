// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The semantic kernel IR: one unified SSA program, machine programs out.
//!
//! What the caller writes is what the kernel *means*. There are no reader,
//! compute and writer segments in what it writes: a DRAM parameter, an L1
//! buffer, a register value and the operations on them are all named in one
//! list, and the compiler classifies each instruction by the operands it
//! touches. There is no `unpack`/`pack` and no buffer layout: how L1 becomes a
//! register and how a register becomes L1 is the compiler's business.
//!
//! There is one id space: an op's [`OpId`] *is* the value it defines, so a
//! shape term, an index, a loop bound and an operand are all `OpId`s. A shape
//! whose extent is not a value is either a [`Dim`] on the op that owns it (a
//! fixed 2-D shape: an accumulator, a cb page, a copy's unit) or an
//! `Op::Shape` of term ops.
//!
//! dtypes and shapes are not a side table: a leaf op carries its own, and every
//! other op's is [`Kernel::dtype`]/[`Kernel::shape`], recomputed on demand.
//!
//! The text form is the only program form.

use core::fmt;
use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::slab::{Slab, SlabId};
use crate::status::ttStatus;

/// One operation of the kernel's list.
///
/// The list is a slab with a doubly linked order (zyx's `OpLinked`): ids never
/// move, removing is O(1), and a pass inserts by id instead of by position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpLinked {
    pub prev: OpId,
    pub next: OpId,
    pub op: Op,
}

/// Identifier of an op, and of the value it defines: there is one id space
/// (zyx's model), so a value *is* its defining op.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpId(pub(crate) u32);

impl OpId {
    /// The sentinel for "no op": no previous/next link, no index.
    pub const NULL: Self = Self(u32::MAX);
    /// Whether this is [`OpId::NULL`].
    pub const fn is_null(self) -> bool {
        self.0 == u32::MAX
    }
}

impl fmt::Display for OpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl From<usize> for OpId {
    fn from(value: usize) -> Self {
        OpId(value as u32)
    }
}

impl From<OpId> for usize {
    fn from(value: OpId) -> Self {
        value.0 as usize
    }
}

impl SlabId for OpId {
    const ZERO: Self = Self(0);

    fn inc(&mut self) {
        self.0 += 1;
    }
}

/// The fixed dtype of every index, shape and bracket term.
pub const INDEX: DType = DType::I32;

/// Element type.
///
/// `Bool` is what a comparison and a logical op produce, and what `sel` takes.
/// A parameter or a buffer may name it in the format, but neither is lowered
/// yet (the verifier says so loudly).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    Bf16,
    /// A block-floating-point 8-bit `Src` operand: a 32x32 page holds one
    /// shared 8-bit exponent per sixteen datums followed by 1024 mantissa
    /// bytes (`Bfp8_b`, tt-metal's `DataFormat::Bfp8_b`). The unpacker converts
    /// it to `BF16` (16-bit `Dst`) or `TF32` (32-bit `Dst`) as it writes the
    /// `Src` register, so like `tf32` it is never a lane value, and only a
    /// whole tile has the exponent block its layout needs.
    Bf8,
    /// A 4-bit `Src` operand: the recorded `Bf4` contract
    /// (`examples/qwen3.8-27b-tenstorrent/tests/bf4_repack_analysis.md` §6.6) —
    /// a 512-byte page of sign-magnitude nibbles, no exponent section
    /// (descriptor bit 5, `NoBFPExpSection`), the unpacker's forced shared
    /// exponent 129, and the Q4_0 f32 scale page as the only per-block scale.
    /// Like `Bf8` it is an L1 page layout the Matrix Unit's unpacker expands:
    /// there is no `Dst` form and no SFPU conversion into or out of it.
    Bf4,
    /// A 32-bit `Src` operand: the page holds `f32` bits and the unpacker
    /// truncates them to ten mantissa bits as it writes the `Src` register
    /// (`Tf32`, tt-metal's `DataFormat::Tf32`). It has no `Dst` mode and no L1
    /// format of its own, so it is never a lane value.
    Tf32,
    I32,
    Bool,
}

impl DType {
    /// Bytes of one datum.
    pub const fn bytes(self) -> u32 {
        match self {
            DType::F32 | DType::Tf32 | DType::I32 => 4,
            DType::Bf16 | DType::Bool => 2,
            // One mantissa byte. The shared exponent block is per page, not per
            // datum: a 32x32 tile is 1024 bytes of mantissas plus 64 bytes of
            // exponents (`Bfp8_b`, `tt_metal/impl/data_format/tile.cpp`'s
            // `tile_hw + aligned_exp_size`).
            // One mantissa byte (bf8) or half of one (bf4): neither is a
            // datum width. `tile_bytes` is the page authority.
            DType::Bf8 | DType::Bf4 => 1,
        }
    }

    /// Bytes of one 32x32 tile page.
    ///
    /// A `Bfp8_b` page is not `1024 * bytes()`: its exponents are a separate
    /// block at the front of the page, one shared exponent per sixteen datums.
    /// With four 16x16 faces that is `4 * 16 = 64` exponent bytes, so the page
    /// is 1088 (`tt_metal/api/tt-metalium/tt_backend_api_types.hpp`'s
    /// `tile_size`: `(256 * 4) + (16 * 4)`).
    pub const fn tile_bytes(self) -> u32 {
        match self {
            DType::Bf8 => 1024 + 64,
            // 512 datum bytes and **no** exponent section: the forced shared
            // exponent (129) replaces it (`bf4_repack_analysis.md` §6.6, the
            // 576-byte `tile_hw/2 + 64` file page is the rich form the card
            // does not use here).
            DType::Bf4 => 512,
            _ => 1024 * self.bytes(),
        }
    }

    /// A packed `Src`-only page: the exponent (bf8) or forced exponent (bf4)
    /// lives in the page layout, not in a lane, so only the unpacker reads it.
    pub const fn is_packed(self) -> bool {
        matches!(self, DType::Bf8 | DType::Bf4)
    }

    pub const fn is_float(self) -> bool {
        matches!(
            self,
            DType::F32 | DType::Tf32 | DType::Bf16 | DType::Bf8 | DType::Bf4
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::Bf16 => "bf16",
            DType::Bf8 => "bf8",
            DType::Bf4 => "bf4",
            DType::Tf32 => "tf32",
            DType::I32 => "i32",
            DType::Bool => "bool",
        }
    }
}

/// Is a `cast` between these two dtypes a pure rename? `tf32` is a `Src`
/// format, not a storage one: a `tf32` value lives in `Dst` as the `f32` whose
/// bits it was read from, and the truncation happens at the unpack. So
/// `cast x to tf32` and `cast tf32 to f32` emit no instruction, and every
/// consumer reads the source's register.
pub(crate) fn tf32_cast_is_alias(from: DType, to: DType) -> bool {
    matches!(
        (from, to),
        (DType::F32, DType::Tf32) | (DType::Tf32, DType::F32) | (DType::Tf32, DType::Tf32)
    )
}

/// The value a type-level cast (or a bitcast) names: the alias is transparent
/// to every consumer, so a pass that asks "who reads this value" follows it.
pub(crate) fn alias_source(k: &Kernel, value: OpId) -> OpId {
    let mut at = value;
    loop {
        match *k.at(at) {
            Op::Bitcast { src, .. } => at = src,
            Op::Cast { src, dtype } if tf32_cast_is_alias(k.info(src).dtype, dtype) => at = src,
            _ => return at,
        }
    }
}

/// A concrete extent: a shape's dimension, a cb's page count, a copy's unit.
///
/// A *symbolic* extent is never a `Dim`: it is an [`OpId`] naming the value that
/// computes it, exactly as zyx models a shape term. `Dim` is only the resolved
/// number, which is what fixed shapes (an accumulator, a cb page, a copy's
/// unit) hold.
pub type Dim = u32;

/// One axis of a core span: the whole axis (`..`), one coordinate (`6`), or an
/// ascending half-open range (`5..8`).
///
/// A coordinate is a value, so it may be a literal or `%y`: "my row" is
/// `At(%y)`, which is how a program written once addresses the group it is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extent {
    /// `..`: every coordinate on the axis.
    Whole,
    /// One coordinate.
    At(OpId),
    /// `a..b`, `a < b`, both exclusive of nothing but `b`.
    Range(OpId, OpId),
}

impl Extent {
    /// Does this extent name exactly one coordinate?
    pub const fn is_one(self) -> bool {
        matches!(self, Extent::At(_))
    }
}

/// A rectangle of cores, `[x, y]`: the participants of a collective.
///
/// A cross-core op names one of these instead of a remote address, because the
/// program's L1 layout is identical on every core: a buffer name *is* the same
/// address everywhere, and the only thing a collective has to add is which
/// cores take part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub x: Extent,
    pub y: Extent,
}

impl Span {
    /// Every core on both axes: `[.., ..]`.
    pub const WHOLE: Span = Span {
        x: Extent::Whole,
        y: Extent::Whole,
    };

    /// Is this the whole grid, so naming it adds nothing?
    pub const fn is_whole(self) -> bool {
        matches!((self.x, self.y), (Extent::Whole, Extent::Whole))
    }
}

/// The coordinate values a span names, in field order: `x`'s operands then
/// `y`'s, with `At` contributing one and `Range` two.
fn span_operands(span: Span) -> [Option<OpId>; 4] {
    let x = match span.x {
        Extent::Whole => [None, None],
        Extent::At(a) => [Some(a), None],
        Extent::Range(a, b) => [Some(a), Some(b)],
    };
    let y = match span.y {
        Extent::Whole => [None, None],
        Extent::At(a) => [Some(a), None],
        Extent::Range(a, b) => [Some(a), Some(b)],
    };
    [x[0], x[1], y[0], y[1]]
}

/// The shape of a register value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegShape {
    /// One datum.
    Scalar,
    /// 32 datums in a column.
    Column,
    /// 32 datums in a row.
    Row,
    /// A 32x32 tile.
    Tile,
    /// `m` consecutive rows of a tile page, `m` in `2..32`: `m * 32` datums
    /// that a parameter's face layout gathers as two contiguous face runs
    /// (one per face half of the rows). A single row is [`RegShape::Row`], a
    /// whole page is [`RegShape::Tile`].
    RowRun { m: Dim },
    /// A block of `m` x `n` tiles: tt-metal's `out_subblock_h x
    /// out_subblock_w`, tt-lang's `ttl.block`. The shape is the block's tile
    /// counts, not datums.
    Block { m: Dim, n: Dim },
}

impl RegShape {
    /// Datums in one value of this shape.
    pub const fn datums(self) -> u32 {
        match self {
            RegShape::Scalar => 1,
            RegShape::Column | RegShape::Row => 32,
            RegShape::Tile => 32 * 32,
            RegShape::RowRun { m } => 32 * m,
            RegShape::Block { m, n } => 32 * 32 * m * n,
        }
    }

    /// The block's tile counts: one by one for a tile, so the callers that
    /// repeat a per-tile sequence need no special case.
    pub const fn tiles(self) -> (Dim, Dim) {
        match self {
            RegShape::Tile | RegShape::RowRun { .. } => (1, 1),
            RegShape::Block { m, n } => (m, n),
            _ => (1, 1),
        }
    }
}

/// Which axis a reduce folds, and where its result lands: tt-metal's
/// `ReduceDim`, and zyx's `TileDim` under the same names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceDim {
    /// One value per row, in the result tile's column 0.
    Row,
    /// One value per column, in the result tile's row 0.
    Col,
    /// One value, in the result tile's face 0 `[0,0]`.
    Scalar,
}

impl ReduceDim {
    /// The fold an accumulator's shape asks for. An `acc` is one `Dst` tile
    /// region whatever its shape; the shape says which part is the result, so
    /// it is also the fold: a `1,32` row is one value per column, a `32,1`
    /// column one per row, a `1,1` datum the whole tile. `32,32` names no
    /// fold — it is the matmul accumulator, and a reduce over it is refused.
    pub fn of(shape: RegShape) -> Option<ReduceDim> {
        Some(match shape {
            RegShape::Row => ReduceDim::Col,
            RegShape::Column => ReduceDim::Row,
            RegShape::Scalar => ReduceDim::Scalar,
            RegShape::Tile | RegShape::RowRun { .. } | RegShape::Block { .. } => return None,
        })
    }
}

/// What a value names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueKind {
    /// A DRAM parameter. Mutable, not SSA.
    Param,
    /// An L1 buffer. Mutable, not SSA.
    Buffer,
    /// A literal.
    Const,
    /// A loop's induction value.
    Induction,
    /// A register value.
    Register,
    /// A named accumulator: mutable, one `Dst` tile region.
    Acc,
    /// A shape: its members are extents.
    Shape,
}

/// Everything the compiler knows about one value, recomputed on demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueInfo {
    pub kind: ValueKind,
    pub dtype: DType,
    pub shape: RegShape,
}

/// The binary operations the unified program has, the same set as zyx's `BOp`.
///
/// Comparisons produce a `bool`; `Or`/`And` are logical (bool operands and
/// result); `BitOr`/`BitAnd`/`BitXor`/`BitShiftLeft`/`BitShiftRight`/`Mod` are
/// integer (`i32`); the rest operate on two values of the same dtype.
///
/// A shift moves the two's-complement bit pattern, filling with zeros:
/// `BitShiftRight` is a *logical* shift even on a negative value, unlike
/// Rust's `i32 >>`, which sign-extends. The tile path (`SFPSHFT`), the scalar
/// path (`srl`/`sll`) and the constant fold all agree on that, and the amount
/// is the hardware's low five bits rather than Rust's panic on `>= 32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
    Cmplt,
    Cmpgt,
    Cmpge,
    Max,
    Min,
    Or,
    And,
    BitXor,
    BitOr,
    BitAnd,
    BitShiftLeft,
    BitShiftRight,
    NotEq,
    Eq,
}

impl BOp {
    fn from_name(name: &str) -> Option<BOp> {
        Some(match name {
            "add" => BOp::Add,
            "sub" => BOp::Sub,
            "mul" => BOp::Mul,
            "div" => BOp::Div,
            "pow" => BOp::Pow,
            "mod" => BOp::Mod,
            "cmplt" => BOp::Cmplt,
            "cmpgt" => BOp::Cmpgt,
            "cmpge" => BOp::Cmpge,
            // `maximum`/`minimum` are the elementwise lane ops; tt-metal's
            // `binary_max_tile`/`binary_min_tile`.
            "maximum" | "max" => BOp::Max,
            "minimum" | "min" => BOp::Min,
            "or" => BOp::Or,
            "and" => BOp::And,
            "bitxor" => BOp::BitXor,
            "bitor" => BOp::BitOr,
            "bitand" => BOp::BitAnd,
            "bitshiftleft" => BOp::BitShiftLeft,
            "bitshiftright" => BOp::BitShiftRight,
            "noteq" => BOp::NotEq,
            "eq" => BOp::Eq,
            _ => return None,
        })
    }

    /// A comparison: the result is a `bool`.
    pub const fn returns_bool(self) -> bool {
        matches!(
            self,
            BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::NotEq | BOp::Eq
        )
    }

    /// The logical ops take and return a `bool`.
    pub const fn is_logical(self) -> bool {
        matches!(self, BOp::Or | BOp::And)
    }
}

/// A unary register op, the same set as zyx's `UOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UOp {
    Neg,
    Not,
    BitNot,
    Exp2,
    Log2,
    Reciprocal,
    Sqrt,
    Rsqrt,
    Sin,
    Cos,
    Floor,
    Trunc,
    Abs,
}

impl UOp {
    fn from_name(name: &str) -> Option<UOp> {
        Some(match name {
            "neg" => UOp::Neg,
            "not" => UOp::Not,
            "bitnot" => UOp::BitNot,
            "exp2" => UOp::Exp2,
            "log2" => UOp::Log2,
            "reciprocal" => UOp::Reciprocal,
            "sqrt" => UOp::Sqrt,
            "rsqrt" => UOp::Rsqrt,
            "sin" => UOp::Sin,
            "cos" => UOp::Cos,
            "floor" => UOp::Floor,
            "trunc" => UOp::Trunc,
            "abs" => UOp::Abs,
            _ => return None,
        })
    }
}

/// One instruction of the unified program.
///
/// A producing op's result is its own [`OpId`], so no variant carries a
/// `value` field. `EndLoop`, `EndReader`, `EndCompute`, `CopyTo`, `StoreTo`,
/// `Matmul`, `Sum`, `Max`, `Grid`, `Wait`, `Reserve`, `Push` and `Pop` produce
/// nothing (an accumulator is written in place).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// A literal. `bits` holds the two's-complement `i32` or the `f32` bits.
    /// Its shape is the empty one: a literal is a scalar.
    Const { dtype: DType, bits: u32 },
    /// A shape: its members are the term values, in dimension order. A term is
    /// any value of the index dtype, so a shape may be symbolic; an extent that
    /// is fixed (a tile, a cb page) is a `[Dim; 2]` on the op that owns it.
    Shape(Box<[OpId]>),
    /// A tensor parameter in DRAM, with its logical shape.
    /// A tensor parameter: `shape` is its element count, which the caller's
    /// DRAM buffer holds. Where the pages live is the launch's business: a
    /// page is named by its index, and the launch hands the mover the DRAM
    /// bank table that index resolves through (tt-metal's tensor accessor).
    /// `mutable` is the text form's `param_mut` declaration; the body's writes
    /// are what [`crate::compile::written_params`] derives, not this flag.
    Param {
        dtype: DType,
        shape: OpId,
        mutable: bool,
    },
    /// A scalar parameter: one word in DRAM, the value a launch argument
    /// carries (the shape `0` in the text form). Its shape is the empty one.
    Variable { dtype: DType },
    /// A CB cb in L1: a page shape and the number of pages. Its CB id is its
    /// own `OpId`; the machine side names the cb by [`crate::mir::Cb`].
    Cb {
        dtype: DType,
        /// One page's shape: a tile, a row or a column.
        page: [Dim; 2],
        /// Pages in the cb.
        len: Dim,
        /// Pages handed off together: the cb's block. Not program text --
        /// `sync_cbs` derives it from the pages the accesses name (a `copy`
        /// moves one page, a block `load`/`store` moves its `m * n`), and the
        /// lowering reads it to place a loop's page index inside the block.
        block: Option<u32>,
    },
    /// A named accumulator: one `Dst` region that `matmul`, `sum`/`max` and
    /// `store_to` write, read back by `store_to` into a buffer. It is mutable —
    /// the whole point of it is that a K loop adds into the same rows, and a
    /// reduce's fold accumulates — and it starts unspecified: a program that
    /// needs zeros stores them (`store_to %acc from %zero`). Its shape is which
    /// part of the region the program means, and for a reduce it is the fold:
    /// `1,32`, `32,1` or `1,1`, while `32,32` is `matmul`'s.
    Acc { dtype: DType, shape: [Dim; 2] },
    /// The launch grid, as two terms: Tensix cores are a 2-D grid.
    Grid { x: OpId, y: OpId },
    /// `%i = loop %bound`.
    Loop {
        bound: OpId,
        /// `loop ... unroll`: the body is written out at compile time, once per
        /// trip, with the induction variable folded to a constant. A program
        /// says the shape; the walks with constant page indices are the
        /// compiler's to spell.
        unroll: bool,
    },
    /// `endloop`.
    EndLoop,
    /// The end of the reader's segment: the ops before it run on the inbound
    /// mover, and those after the last marker on the writer.
    EndReader,
    /// The end of the compute segments (unpack, math, pack).
    EndCompute,
    /// `%x = grid.x` / `%y = grid.y`: this core's logical coordinate on axis 0
    /// (x) or 1 (y), written by the host before the launch.
    GridCoord { axis: u8 },
    /// DRAM into L1, or L1 into DRAM: exactly one side is a parameter, the other
    /// a buffer. Each side has its own datum offset, because a circular buffer
    /// names its page by the cb pointer while the parameter names the access's
    /// own index (zyx's `Op::Copy` carries `src_idx`/`dst_idx`). `shape` is the
    /// unit one base moves: `32,32` a tile, `1,32` a row, `32,1` a column, `1,1`
    /// one datum. A copy's unit has to be a whole NoC request, so it is a tile
    /// or a row and nothing narrower. A vector index on the parameter side names
    /// one base per datum, and the lanes fill the buffer's page: a `1,32` copy
    /// with 32 bases is 32 rows, one `32,32` page.
    Copy {
        dst: OpId,
        src: OpId,
        dst_offset: OpId,
        src_offset: OpId,
        shape: [Dim; 2],
        /// Which cores issue the request: `in [.., ..]` is every core, the
        /// default when the clause is absent. A narrower span is how a program
        /// says that only the group's leaders read the parameter, so the rest of
        /// the group gets the page from an `expand` instead of from DRAM. The
        /// lowering never infers this: a copy the program wrote for every core
        /// reads on every core.
        span: Span,
    },
    /// `expand %a [span] from [pick]`: every core in `span` ends with the page
    /// the `pick` cores hold, the pick cores being the group's leaders.
    ///
    /// The rule is `torch.expand`'s: per axis `pick` is either one coordinate
    /// (`[5, 6]`) or `..`, meaning "the coordinate this receiver already has".
    /// So `pick` is `..` on every axis where it is *not* narrower than `span`,
    /// and a coordinate where it is. The group is partitioned among the pick
    /// cells along the axes where `pick` is narrower, and each pick cell
    /// multicasts to its part of `span`: one NoC request per pick cell, and the
    /// routers replicate it.
    ///
    /// The source is the same buffer on the pick cores — the program's L1
    /// layout is identical everywhere, and a multicast's one address field is
    /// the sender's own page. `pick` must lie in `span` (the leader is a member
    /// of its group), and it must be narrower than `span` on at least one axis
    /// (else the op is an identity).
    ///
    /// `pages` is how many pages of the buffer's reservation are sent, from
    /// its write pointer up: `expand %ba [4] [.., ..] from [0, ..]` fans out the
    /// four pages the block reserved, the way tt-metal's reader multicasts a
    /// whole block in one `send` (`in0_block_size_bytes`,
    /// `reader_bmm_tile_layout_in0_sender_padding_metal2.cpp:407`). Every core's
    /// cb advances in step, so the block starts at the same address on the
    /// sender and on all its receivers.
    ///
    /// Both sides are the same buffer, so no destination is named; a fan-out
    /// that has to land in a different buffer aliases it first.
    Expand {
        src: OpId,
        pages: OpId,
        span: Span,
        from: Span,
    },
    /// `expand_pull`: the receiver-pull analog of `expand`. Same shape —
    /// the same buffer, page count, span and leader pick — but the page
    /// moves by the receivers reading it out of the leaders' L1 instead of
    /// the leaders multicasting it into the receivers'. The leaders still
    /// multicast the 4-byte arrival flag, and the credit protocol is
    /// unchanged: only the page-sized multicast becomes receiver-side
    /// unicast reads. Spelling only in this slice: the lowering refuses it
    /// loudly until the pull emitter lands, so no existing body changes
    /// text.
    ExpandPull {
        src: OpId,
        pages: OpId,
        span: Span,
        from: Span,
    },
    /// `roll %a [span] by [dx, dy]`: the page each core in `span` holds moves
    /// to `core + (dx, dy)`. One unicast per cell.
    ///
    /// `Whole` on an axis is a cb — the page leaving the far end arrives at
    /// the near one — and a bounded span drops what leaves it, which is how a
    /// chain is written. The shift is the sender's: "my page lands at
    /// `mine + v`, not "I take from `mine - v`.
    ///
    /// The destination is the same buffer name at the same page, so it is not
    /// named. The source page is the buffer's read pointer and the destination
    /// page its write pointer: they coincide for a one-page cb and differ by
    /// the cb depth when a pipeline forwards a page it received while
    /// receiving the next one.
    Roll {
        src: OpId,
        span: Span,
        by: [OpId; 2],
    },
    /// L1 buffer into a register value. `shape` is the unit the index's base
    /// names; the result has that shape. The offset counts units of that shape
    /// — a page for a tile, a row for `1,32`, a column for `32,1`, a datum for
    /// `1,1` — so a narrow access names one unit of a tiled page without a
    /// second index.
    /// `load` into a fresh register, or into an accumulator when `into` is
    /// set: `load 32,32 %acc = %interm [p]` is tt-metal's `copy_tile` — the
    /// page is unpacked into the accumulator's `Dst` rows, so the Matrix
    /// Unit's next `matmul` accumulates onto the running total a previous
    /// k-block left in L1 (`bmm_large_block_zm.cpp:56-68`). The page is a
    /// value's worth of `Dst`, exactly as a fresh load's is.
    Load {
        buffer: OpId,
        offset: OpId,
        shape: [Dim; 2],
        /// The accumulator the page seeds, when it is not a fresh value.
        into: Option<OpId>,
    },
    /// A register value into an L1 buffer. The offset counts units of `shape`,
    /// as in [`Op::Load`].
    Store {
        src: OpId,
        buffer: OpId,
        offset: OpId,
        shape: [Dim; 2],
    },
    /// Fill every datum of `cb`'s next page with `value`, a scalar constant of
    /// the page's dtype: `fill %ones = %one`.
    ///
    /// The compiler owns a few pages whose contents it makes rather than reads:
    /// a `max` needs a `SrcB` row of exactly 1.0 and names no scaler, so one
    /// page of ones is packed once at the start of the kernel and re-read by
    /// every reduce. This is that page's write, in the IR, so that its
    /// `reserve`/`push` and the consumers' `wait` are placed by
    /// [`crate::sync_cbs`] like every other page's.
    FillCb {
        cb: OpId,
        /// A scalar `Op::Const` in the page's dtype; the page's shape is the
        /// `cb`'s.
        value: OpId,
    },
    /// The only conversion.
    Cast { dtype: DType, src: OpId },
    /// The same bits under another name, between dtypes of equal width.
    Bitcast { dtype: DType, src: OpId },
    /// A 32x32 tile's transpose: `%y = transpose %x`. Datum `(r, c)` of the
    /// result is datum `(c, r)` of the source, in the same page layout, and the
    /// dtype is unchanged.
    Transpose { src: OpId },
    /// One unary register op.
    Unary { op: UOp, a: OpId },
    /// One binary register op, with implicit broadcast.
    Binary { op: BOp, a: OpId, b: OpId },
    /// An elementwise `max`/`min` written back into an accumulator:
    /// `%acc = maximum %acc %x` (tt-metal's `binary_max_tile(reg, prev, reg)`,
    /// `compute_common.hpp:255-303`). It has no result value: the accumulator's
    /// own `Dst` segment is written, so its liveness extends across a loop.
    AccBinary { op: BOp, acc: OpId, x: OpId },
    /// Branchless select: `cond ? if_true : if_false`. `cond` is a `bool`; the
    /// two values have the same dtype and the result has their shape.
    Select {
        cond: OpId,
        if_true: OpId,
        if_false: OpId,
    },
    /// `a x b` accumulating into a named accumulator. The operands are
    /// `SrcA`/`SrcB` tiles, multiplied and summed over the K faces into `acc`,
    /// which the op adds to rather than replaces: a K loop is one `matmul` under
    /// one `loop`, and two products in a row are two `matmul`s on one `acc`.
    /// The accumulator's dtype is the `acc`'s, so this op names no dtype.
    ///
    /// `b_transpose` is the hardware's in1 transpose (tt-metal's
    /// `matmul_init`/`_llk_unpack_AB_matmul_init_` `transpose`, which sets
    /// `THCON_SEC0_REG2_Haloize_mode` and transposes each 16x16 face of the
    /// `SrcA` operand as it is unpacked): the page named by `b` is the K x N
    /// page the plain form reads, but the product is `a x b^T`.
    ///
    /// **It is the compiler's, not the language's**: the parser always builds
    /// the plain form, and `fuse_matmul_transpose` is what sets this on a
    /// `transpose` that only a `matmul` reads. The printer names the fused op
    /// so a dump shows it (`matmulT`), but a program that writes that word is
    /// not parseable — the way a dump is not always a program. There is no
    /// matching field for `a`: the unpacker has no SrcB transpose (tt-metal's
    /// `transpose` reaches in1 only), so a transposed first operand stays
    /// materialised.
    Matmul {
        acc: OpId,
        a: OpId,
        b: OpId,
        b_transpose: bool,
    },
    /// `sum %acc %x %s`: fold `x` with an add, into `acc`, scaled by the factors
    /// in `s` (tt-metal's `PoolType::SUM`).
    ///
    /// The accumulator's shape picks the axis and the result's home: `1,32`
    /// folds the rows of each column into row 0 (tt-metal's `ReduceDim::Col`),
    /// `32,1` folds the columns of each row into column 0 (`ReduceDim::Row`,
    /// zyx's `TileDim` under the same names), and `1,1` folds the whole tile
    /// into face 0's `[0,0]`. `x` and `s` are `load` pages, because the folding
    /// happens on the Src path: `Row` is the Matrix Unit's `x @ s` (tt-metal's
    /// split — `SUM` with `ReduceDim::ROW` is a matmul against the scaler's
    /// column of ones), and `Col`/`Scalar` are `GAPOOL`, whose scaler is its
    /// `SrcB` operand. The scaler's layout follows the hardware: column 0 for
    /// `Row`, row 0 otherwise.
    Sum { acc: OpId, x: OpId, s: OpId },
    /// `max %acc %x %s`: fold `x` with a maximum into `acc` (tt-metal's
    /// `PoolType::MAX`, `GMPOOL`). The accumulator's shape picks the axis, as
    /// it does for `sum`.
    ///
    /// `GMPOOL` applies only the exponent of a non-unity scaler
    /// (`exp2(floor(log2(|s|)))`), so tt-metal reduces `MAX` with 1.0 and scales
    /// the packed result afterwards. The scaler is still a `SrcB` operand, and
    /// it is named here like `sum`'s: the parser mints the compiler's page of
    /// ones for the two-operand spelling, so every `max` in a program is a page
    /// whose `fill`, `wait` and `push` the IR carries and [`crate::sync_cbs`]
    /// places.
    Max { acc: OpId, x: OpId, s: OpId },
    /// `wait %cb`: the unpacker waits for a published page of the cb.
    Wait { cb: OpId, n: Dim },
    /// `reserve %cb`: the packer takes a free page of the cb.
    Reserve { cb: OpId, n: Dim },
    /// `push %cb`: the page just filled is published.
    Push { cb: OpId, n: Dim },
    /// `pop %cb`: the page just consumed is released.
    Pop { cb: OpId, n: Dim },
    /// The four below are the compiler's, not the language's: `lock_dst` places
    /// them on the `Dst` sections it finds, the printer names them in a dump,
    /// and the parser has no word for any of them. A program that wrote one
    /// would be describing another program's `Dst` hand-offs.
    ///
    /// The math thread takes `Dst` back from the packer.
    MathLock,
    /// The math thread hands its `Dst` section to the packer.
    MathUnlock,
    /// The packer waits for the math thread's `Dst` section.
    PackLock,
    /// The packer hands `Dst` back to the math thread.
    PackUnlock,
}

impl Op {
    /// The `idx`-th operand, in the order [`Op::parameters`] walks them.
    pub fn param_at(&self, idx: usize) -> Option<OpId> {
        match *self {
            Op::Const { .. }
            | Op::Variable { .. }
            | Op::Cb { .. }
            | Op::Acc { .. }
            | Op::EndLoop
            | Op::EndReader
            | Op::EndCompute
            | Op::MathLock
            | Op::MathUnlock
            | Op::PackLock
            | Op::PackUnlock
            | Op::GridCoord { .. } => None,
            Op::Shape(ref ops) => ops.get(idx).copied(),
            Op::Param { shape, .. } => [shape].get(idx).copied(),
            Op::Grid { x, y } => [x, y].get(idx).copied(),
            Op::Loop { bound, .. } => [bound].get(idx).copied(),
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                span,
                ..
            } => {
                let p = span_operands(span);
                [
                    Some(dst),
                    Some(src),
                    Some(dst_offset),
                    Some(src_offset),
                    p[0],
                    p[1],
                    p[2],
                    p[3],
                ]
                .get(idx)
                .copied()
                .flatten()
            }
            // The coordinates a span names are values like any other, so they
            // are walked in field order after the buffer.
            Op::Expand {
                src,
                pages,
                span,
                from,
            }
            | Op::ExpandPull {
                src,
                pages,
                span,
                from,
            } => {
                let s = span_operands(span);
                let f = span_operands(from);
                [
                    Some(src),
                    Some(pages),
                    s[0],
                    s[1],
                    s[2],
                    s[3],
                    f[0],
                    f[1],
                    f[2],
                    f[3],
                ]
                .get(idx)
                .copied()
                .flatten()
            }
            Op::Roll { src, span, by } => {
                let s = span_operands(span);
                [Some(src), Some(by[0]), Some(by[1]), s[0], s[1], s[2], s[3]]
                    .get(idx)
                    .copied()
                    .flatten()
            }
            Op::Load {
                buffer,
                offset,
                into,
                ..
            } => [buffer, offset].get(idx).copied().or_else(|| {
                // The seeded accumulator is an operand too: the load writes it,
                // so a pass that asks what a value's users are must see this
                // one.
                if idx == 2 { into } else { None }
            }),
            Op::Store {
                src,
                buffer,
                offset,
                ..
            } => [src, buffer, offset].get(idx).copied(),
            Op::FillCb { cb, value } => [cb, value].get(idx).copied(),
            Op::Cast { src, .. } | Op::Bitcast { src, .. } | Op::Unary { a: src, .. } => {
                [src].get(idx).copied()
            }
            Op::Transpose { src } => [src].get(idx).copied(),
            Op::Binary { a, b, .. } => [a, b].get(idx).copied(),
            Op::AccBinary { acc, x, .. } => [acc, x].get(idx).copied(),
            Op::Select {
                cond,
                if_true,
                if_false,
            } => [cond, if_true, if_false].get(idx).copied(),
            Op::Matmul { acc, a, b, .. } => [acc, a, b].get(idx).copied(),
            Op::Sum { acc, x, s } => [acc, x, s].get(idx).copied(),
            Op::Max { acc, x, s } => [acc, x, s].get(idx).copied(),
            Op::Wait { cb, .. }
            | Op::Reserve { cb, .. }
            | Op::Push { cb, .. }
            | Op::Pop { cb, .. } => [cb].get(idx).copied(),
        }
    }

    /// The operands this op reads, in program order.
    pub fn parameters(&self) -> Params<'_> {
        Params { op: self, idx: 0 }
    }

    /// The mutable counterpart of [`Op::parameters`], for a pass that rewrites
    /// operands (the allocator's reuse step).
    pub fn parameters_mut(&mut self) -> ParamsMut<'_> {
        match self {
            Op::Const { .. }
            | Op::Variable { .. }
            | Op::Cb { .. }
            | Op::Acc { .. }
            | Op::EndLoop
            | Op::EndReader
            | Op::EndCompute
            | Op::MathLock
            | Op::MathUnlock
            | Op::PackLock
            | Op::PackUnlock
            | Op::GridCoord { .. } => ParamsMut::Empty,
            Op::Shape(ops) => ParamsMut::Slice(ops.iter_mut()),
            Op::Param { shape, .. } => ParamsMut::One(Some(shape)),
            Op::Grid { x, y } => ParamsMut::Two(Some(x), Some(y)),
            Op::Loop { bound, .. } => ParamsMut::One(Some(bound)),
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                ..
            } => ParamsMut::Four([dst, src, dst_offset, src_offset].into_iter()),
            // A collective's span coordinates are names, not operands: the reuse
            // pass renames buffers, and nothing here may be rebound.
            Op::Expand { .. } | Op::ExpandPull { .. } | Op::Roll { .. } => ParamsMut::Empty,
            Op::Load {
                buffer,
                offset,
                into,
                ..
            } => ParamsMut::Three(Some(buffer), Some(offset), into.as_mut()),
            Op::Store {
                src,
                buffer,
                offset,
                ..
            } => ParamsMut::Three(Some(src), Some(buffer), Some(offset)),
            Op::FillCb { cb, value } => ParamsMut::Two(Some(cb), Some(value)),
            Op::Cast { src, .. } | Op::Bitcast { src, .. } | Op::Unary { a: src, .. } => {
                ParamsMut::One(Some(src))
            }
            Op::Transpose { src } => ParamsMut::One(Some(src)),
            Op::Binary { a, b, .. } => ParamsMut::Two(Some(a), Some(b)),
            Op::AccBinary { acc, x, .. } => ParamsMut::Two(Some(acc), Some(x)),
            Op::Select {
                cond,
                if_true,
                if_false,
            } => ParamsMut::Three(Some(cond), Some(if_true), Some(if_false)),
            Op::Matmul { acc, a, b, .. } => ParamsMut::Three(Some(acc), Some(a), Some(b)),
            Op::Sum { acc, x, s } => ParamsMut::Three(Some(acc), Some(x), Some(s)),
            Op::Max { acc, x, s } => ParamsMut::Three(Some(acc), Some(x), Some(s)),
            Op::Wait { cb, .. }
            | Op::Reserve { cb, .. }
            | Op::Push { cb, .. }
            | Op::Pop { cb, .. } => ParamsMut::One(Some(cb)),
        }
    }
}

/// [`Op::parameters`]: an index walk over the operand list.
pub struct Params<'a> {
    op: &'a Op,
    idx: usize,
}

impl Iterator for Params<'_> {
    type Item = OpId;

    fn next(&mut self) -> Option<OpId> {
        let param = self.op.param_at(self.idx)?;
        self.idx += 1;
        Some(param)
    }
}

/// [`Op::parameters_mut`]: the mutable operand lists. Each arm splits the
/// `&mut Op` once into disjoint fields, so no operand is borrowable twice.
pub enum ParamsMut<'a> {
    Empty,
    One(Option<&'a mut OpId>),
    Two(Option<&'a mut OpId>, Option<&'a mut OpId>),
    Three(
        Option<&'a mut OpId>,
        Option<&'a mut OpId>,
        Option<&'a mut OpId>,
    ),
    Four(std::array::IntoIter<&'a mut OpId, 4>),
    Slice(std::slice::IterMut<'a, OpId>),
}

impl<'a> Iterator for ParamsMut<'a> {
    type Item = &'a mut OpId;

    fn next(&mut self) -> Option<&'a mut OpId> {
        match self {
            ParamsMut::Empty => None,
            ParamsMut::One(a) => a.take(),
            ParamsMut::Two(a, b) => a.take().or_else(|| b.take()),
            ParamsMut::Three(a, b, c) => a.take().or_else(|| b.take()).or_else(|| c.take()),
            ParamsMut::Four(it) => it.next(),
            ParamsMut::Slice(it) => it.next(),
        }
    }
}

/// A parsed kernel. [`Kernel::verify`] is the only thing that checks it; a
/// program that fails it must never reach the compiler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    /// The op slab: ids never move, so a pass can hold one across an edit.
    pub ops: Slab<OpId, OpLinked>,
    /// Head of the list, in program order.
    pub head: OpId,
    /// Tail of the list.
    pub tail: OpId,
    /// The name of every value that has one, by the id of its defining op.
    pub names: BTreeMap<OpId, String>,
}

impl Default for Kernel {
    fn default() -> Self {
        Self {
            ops: Slab::new(),
            head: OpId::NULL,
            tail: OpId::NULL,
            names: BTreeMap::new(),
        }
    }
}

impl Kernel {
    /// The op `id`, and the only way to read one: a stale id is a panic, not a
    /// neighbouring op.
    pub fn at(&self, id: OpId) -> &Op {
        &self.ops[id].op
    }

    /// The op `id`, if it is live.
    pub fn op(&self, id: OpId) -> Option<&Op> {
        self.ops.get(id).map(|linked| &linked.op)
    }

    /// One op's program order, as the slab's `(id, op)` pairs. The order is the
    /// linked list, not the slab's storage order.
    pub fn ops(&self) -> impl Iterator<Item = (OpId, &Op)> + '_ {
        let mut id = self.head;
        std::iter::from_fn(move || {
            if id.is_null() {
                return None;
            }
            let here = id;
            id = self.ops[here].next;
            Some((here, &self.ops[here].op))
        })
    }

    /// The op after `id` in program order.
    #[allow(dead_code)]
    pub fn next_op(&self, id: OpId) -> OpId {
        self.ops[id].next
    }

    /// The op before `id` in program order.
    #[allow(dead_code)]
    pub fn prev_op(&self, id: OpId) -> OpId {
        self.ops[id].prev
    }

    /// How many ops the program has.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        usize::from(self.ops.len())
    }

    /// Whether the program has no ops.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append `op` to the list and return its id.
    pub fn push(&mut self, op: Op) -> OpId {
        let id = self.ops.push(OpLinked {
            prev: self.tail,
            next: OpId::NULL,
            op,
        });
        if self.tail.is_null() {
            self.head = id;
        } else {
            self.ops[self.tail].next = id;
        }
        self.tail = id;
        id
    }

    /// Insert `op` before `at`. Part of the editing API the slab exists for.
    #[allow(dead_code)]
    pub fn insert_before(&mut self, at: OpId, op: Op) -> OpId {
        let prev = self.ops[at].prev;
        let id = self.ops.push(OpLinked { prev, next: at, op });
        self.ops[at].prev = id;
        if prev.is_null() {
            self.head = id;
        } else {
            self.ops[prev].next = id;
        }
        id
    }

    /// Insert `op` after `at`. Part of the editing API the slab exists for.
    #[allow(dead_code)]
    pub fn insert_after(&mut self, at: OpId, op: Op) -> OpId {
        let next = self.ops[at].next;
        let id = self.ops.push(OpLinked { prev: at, next, op });
        self.ops[at].next = id;
        if next.is_null() {
            self.tail = id;
        } else {
            self.ops[next].prev = id;
        }
        id
    }
}

/// The two operands of an FPU broadcast, in `(tile, narrow)` order: an `add`,
/// `sub` or `mul` of a tile with a row, a column or a datum goes through the
/// FPU's `BroadcastType`, and both sides come from `Src` pages.
pub(crate) fn broadcast_pair(k: &Kernel, op: &Op) -> Option<(OpId, OpId)> {
    let Op::Binary { op, a, b } = *op else {
        return None;
    };
    if !matches!(op, BOp::Add | BOp::Sub | BOp::Mul) {
        return None;
    }
    let (x, y) = (k.info(a), k.info(b));
    if !matches!(x.dtype, DType::F32 | DType::Bf16 | DType::Tf32)
        || !matches!(y.dtype, DType::F32 | DType::Bf16 | DType::Tf32)
    {
        return None;
    }
    let (tile, narrow) = match (x.shape, y.shape) {
        (RegShape::Tile, RegShape::Row | RegShape::Column | RegShape::Scalar) => (a, b),
        (RegShape::Row | RegShape::Column | RegShape::Scalar, RegShape::Tile) => (b, a),
        _ => return None,
    };
    // A scalar constant (or a scalar launch argument) is the binary lane op's
    // immediate, not a `SrcB` page: `lower` keeps the tile in `Dst` and writes
    // the datum into the lane. It is not an FPU broadcast and has no `Src`
    // format to check.
    if is_scalar_immediate(k, narrow) {
        return None;
    }
    Some((tile, narrow))
}

/// Is `value` a scalar an op takes as a lane immediate: a constant, or a scalar
/// launch argument? Both are read by the RISC-V movers, never through `Src`.
fn is_scalar_immediate(k: &Kernel, value: OpId) -> bool {
    k.info(value).shape == RegShape::Scalar
        && matches!(
            *k.at(k.cast_source(value)),
            Op::Const { .. } | Op::Variable { .. }
        )
}

/// Rewrite every operand of `op` through `map`, the id translation a pass
/// builds as it copies a program (zyx's `renumber`).
pub fn renumber(op: &mut Op, map: &BTreeMap<OpId, OpId>) -> Result<(), ttStatus> {
    for param in op.parameters_mut() {
        let to = map
            .get(param)
            .copied()
            .ok_or(ttStatus::TT_ERROR_VALUE_UNDEFINED)?;
        *param = to;
    }
    // A collective's span coordinates are operands too, but they are not in
    // `parameters_mut` (which walks the fixed fields); a pass copying a
    // program has to rebind them or the copy names the old program's values.
    match op {
        Op::Copy { span, .. } => renumber_span(span, map)?,
        Op::Expand { span, from, .. } | Op::ExpandPull { span, from, .. } => {
            renumber_span(span, map)?;
            renumber_span(from, map)?;
        }
        Op::Roll { span, .. } => renumber_span(span, map)?,
        _ => {}
    }
    Ok(())
}

/// Rewrite a span's coordinate operands through `map`.
fn renumber_span(span: &mut Span, map: &BTreeMap<OpId, OpId>) -> Result<(), ttStatus> {
    let one = |id: &mut OpId| -> Result<(), ttStatus> {
        *id = map
            .get(id)
            .copied()
            .ok_or(ttStatus::TT_ERROR_VALUE_UNDEFINED)?;
        Ok(())
    };
    for extent in [&mut span.x, &mut span.y] {
        match extent {
            Extent::Whole => {}
            Extent::At(a) => one(a)?,
            Extent::Range(a, b) => {
                one(a)?;
                one(b)?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------

/// The register shape of one buffer unit, how many units the buffer holds, and
/// its byte size.
///
/// A `1,N` buffer is a row vector and a `N,1` buffer a column; otherwise both
/// dimensions are multiples of 32 and each 32x32 block is a tile. The extra
/// units are the pages of a deeper buffer (double or triple buffering).
pub fn unit_of(shape: [Dim; 2], dtype: DType) -> Result<(RegShape, u32, u32), ttStatus> {
    let [a, b] = shape;
    if a == 0 || b == 0 {
        eprintln!("libskamandros: a buffer unit shape {a},{b} has a zero dimension");
        return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
    }
    let reg = if a == 1 && b == 1 {
        RegShape::Scalar
    } else if a == 1 {
        RegShape::Row
    } else if b == 1 {
        RegShape::Column
    } else if a == 32 && b == 32 {
        RegShape::Tile
    } else if a % 32 == 0 && b % 32 == 0 {
        RegShape::Block {
            m: a / 32,
            n: b / 32,
        }
    } else {
        eprintln!("libskamandros: buffer unit shape {a},{b} is no tile shape");
        return Err(ttStatus::TT_ERROR_BUFFER_SHAPE);
    };
    let datums = reg.datums();
    let units = (a * b) / datums;
    // A `Bfp8_b` tile is not four mantissa bytes per datum: its page carries a
    // separate shared-exponent block. Only a page's worth of whole tiles has
    // that layout, so a row, column or scalar of `bf8` is refused here.
    let bytes = match (dtype, reg) {
        (d, RegShape::Tile | RegShape::Block { .. }) if d.is_packed() => units * dtype.tile_bytes(),
        (d, _) if d.is_packed() => {
            eprintln!(
                "libskamandros: buffer unit shape {a},{b} of {} is not a tile page",
                dtype.name()
            );
            return Err(ttStatus::TT_ERROR_BUFFER_SHAPE);
        }
        _ => a * b * dtype.bytes(),
    };
    Ok((reg, units, bytes))
}

/// Bytes of one page of `dtype` with the page shape `page`.
///
/// A `bf8` page is a whole 32x32 tile: `unit_of` has already refused every
/// other shape, so the page's own exponent block is the only layout.
pub fn page_bytes(dtype: DType, page: [Dim; 2]) -> u32 {
    if dtype.is_packed() {
        debug_assert_eq!(
            page,
            [32, 32],
            "a packed page is one 32x32 tile; the verifier refuses any other shape"
        );
        dtype.tile_bytes()
    } else {
        page[0] * page[1] * dtype.bytes()
    }
}

/// A cb's page shape and page count from the buffer's declared shape
/// (`%bi = buffer f32 32,64`: a `32,32` page, two of them).
fn cb_pages(shape: [Dim; 2], dtype: DType) -> Result<([Dim; 2], Dim), ttStatus> {
    let (unit, units, _) = unit_of(shape, dtype)?;
    let page = match unit {
        RegShape::Scalar => [1, 1],
        RegShape::Row => [1, 32],
        RegShape::Column => [32, 1],
        RegShape::Tile => [32, 32],
        // A row run is an access unit, not a page: `unit_of` never hands one
        // back for a buffer, whose pages stay rows, columns, tiles or blocks.
        RegShape::RowRun { m } => [m, 32],
        // A buffer is a list of tile pages, however its block is shaped: a
        // shape of `m x n` tiles is `m * n` pages.
        RegShape::Block { m, n } => {
            return Ok((
                [32, 32],
                m.checked_mul(n).ok_or(ttStatus::TT_ERROR_ZERO_DIMENSION)?,
            ));
        }
    };
    if units == 0 {
        eprintln!("libskamandros: buffer {shape:?} {dtype:?} holds zero pages");
        return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
    }
    Ok((page, units))
}

/// The register shape a copy's or an access's `[Dim; 2]` unit names.
pub(crate) fn access_shape(shape: [Dim; 2]) -> Result<RegShape, ttStatus> {
    let [a, b] = shape;
    Ok(match (a, b) {
        (0, _) | (_, 0) => {
            eprintln!("libskamandros: an access shape {a},{b} has a zero dimension");
            return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
        }
        (1, 1) => RegShape::Scalar,
        (1, _) if b == 32 => RegShape::Row,
        (_, 1) if a == 32 => RegShape::Column,
        _ if a == 32 && b == 32 => RegShape::Tile,
        // `m` consecutive rows of a page, `2..32`. One row is `Row` and a
        // whole page is `Tile`; the run is the unit a copy moves, not a page.
        _ if b == 32 && a < 32 => RegShape::RowRun { m: a },
        _ if a % 32 == 0 && b % 32 == 0 => RegShape::Block {
            m: a / 32,
            n: b / 32,
        },
        _ => {
            eprintln!("libskamandros: access shape {a},{b} is no tile shape");
            return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
        }
    })
}

impl Kernel {
    /// The `i32` a value folds to, when it is a constant or constant-only
    /// arithmetic. A value that depends on a loop index is not constant.
    ///
    /// The folds are exact two's-complement `i32`; a division by zero or a
    /// shift outside `0..32` is `None`, never a guess.
    pub fn const_i32(&self, value: OpId) -> Option<i32> {
        match *self.op(value)? {
            Op::Const {
                dtype: DType::I32,
                bits,
            } => Some(bits as i32),
            Op::Binary { op, a, b } => {
                let a = self.const_i32(a)?;
                let b = self.const_i32(b)?;
                match op {
                    BOp::Add => Some(a.wrapping_add(b)),
                    BOp::Sub => Some(a.wrapping_sub(b)),
                    BOp::Mul => Some(a.wrapping_mul(b)),
                    BOp::Div => a.checked_div(b),
                    BOp::Mod => a.checked_rem(b),
                    BOp::Pow => a.checked_pow(u32::try_from(b).ok()?),
                    BOp::Max => Some(a.max(b)),
                    BOp::Min => Some(a.min(b)),
                    BOp::BitAnd => Some(a & b),
                    BOp::BitOr => Some(a | b),
                    BOp::BitXor => Some(a ^ b),
                    BOp::BitShiftLeft => a.checked_shl(u32::try_from(b).ok()?),
                    // A shift is over the two's-complement bit pattern: the
                    // right shift fills with zeros, a *logical* shift.
                    BOp::BitShiftRight => (a as u32)
                        .checked_shr(u32::try_from(b).ok()?)
                        .map(|v| v as i32),
                    BOp::Cmplt
                    | BOp::Cmpgt
                    | BOp::Cmpge
                    | BOp::Eq
                    | BOp::NotEq
                    | BOp::Or
                    | BOp::And => None,
                }
            }
            _ => None,
        }
    }

    /// What `value` is, recomputed from its defining op.
    ///
    /// The walk is bottom-up over the ops in program order, so a chain of `n`
    /// operations costs `n`, not the number of paths through its DAG: a value
    /// that is read many times (`silu`'s `x`, `gelu`'s `x`) would otherwise be
    /// re-derived once per use and the cost would be exponential in the chain's
    /// depth.
    pub fn info(&self, value: OpId) -> ValueInfo {
        use Op::*;
        let mut memo: Vec<Option<ValueInfo>> = vec![None; usize::from(self.ops.max_id()) + 1];
        for (id, op) in self.ops() {
            let of = |v: OpId| -> ValueInfo {
                memo[usize::from(v)].expect("a value's operand is defined before it")
            };
            let (kind, dtype, shape) = match *op {
                Const { dtype, .. } => (ValueKind::Const, dtype, RegShape::Scalar),
                Shape(_) => (ValueKind::Shape, INDEX, RegShape::Scalar),
                Param { dtype, .. } => (ValueKind::Param, dtype, RegShape::Tile),
                Variable { dtype } => (ValueKind::Param, dtype, RegShape::Scalar),
                Cb { dtype, .. } => (ValueKind::Buffer, dtype, RegShape::Tile),
                Acc { dtype, shape } => (ValueKind::Acc, dtype, acc_reg_shape(shape)),
                GridCoord { .. } | Loop { .. } => (ValueKind::Induction, INDEX, RegShape::Scalar),
                MathLock | MathUnlock | PackLock | PackUnlock => {
                    (ValueKind::Const, INDEX, RegShape::Scalar)
                }
                FillCb { cb, .. } => (ValueKind::Const, of(cb).dtype, RegShape::Scalar),
                Load { buffer, shape, .. } => (
                    ValueKind::Register,
                    of(buffer).dtype,
                    access_shape(shape).unwrap_or(RegShape::Tile),
                ),
                Cast { dtype, .. } | Bitcast { dtype, .. } => {
                    (ValueKind::Register, dtype, of(self.cast_source(id)).shape)
                }
                Unary { a, .. } => (ValueKind::Register, of(a).dtype, of(a).shape),
                Transpose { src } => (ValueKind::Register, of(src).dtype, of(src).shape),
                AccBinary { acc, .. } => (ValueKind::Acc, of(acc).dtype, of(acc).shape),
                Binary { op, a, b } => {
                    let ia = of(a);
                    let ib = of(b);
                    // An elementwise `max`/`min` with an accumulator operand
                    // writes back into that accumulator: tt-metal's
                    // `binary_max_tile` overwrites `reduce_dst_idx` in place
                    // (`compute_common.hpp:255-303`), and the running max is
                    // that same Dst tile across key chunks.
                    if matches!(op, BOp::Max | BOp::Min)
                        && (ia.kind == ValueKind::Acc || ib.kind == ValueKind::Acc)
                    {
                        let acc = if ia.kind == ValueKind::Acc { a } else { b };
                        (ValueKind::Acc, of(acc).dtype, of(acc).shape)
                    } else {
                        let dtype = if op.returns_bool() {
                            DType::Bool
                        } else {
                            ia.dtype
                        };
                        let sa = ia.shape;
                        let sb = ib.shape;
                        let shape = if sa == sb {
                            sa
                        } else if sb == RegShape::Scalar {
                            sa
                        } else if sa == RegShape::Scalar {
                            sb
                        } else {
                            RegShape::Tile
                        };
                        (ValueKind::Register, dtype, shape)
                    }
                }
                Select {
                    if_true, if_false, ..
                } => {
                    let shape = of(if_true).shape;
                    let _ = if_false;
                    (ValueKind::Register, of(if_true).dtype, shape)
                }
                Matmul { acc, .. } | Sum { acc, .. } | Max { acc, .. } => {
                    (ValueKind::Acc, of(acc).dtype, of(acc).shape)
                }
                Store { buffer, .. } => (ValueKind::Buffer, of(buffer).dtype, RegShape::Tile),
                Grid { .. } => (ValueKind::Shape, INDEX, RegShape::Scalar),
                Copy { .. }
                | Expand { .. }
                | ExpandPull { .. }
                | Roll { .. }
                | EndLoop
                | EndReader
                | EndCompute
                | Wait { .. }
                | Reserve { .. }
                | Push { .. }
                | Pop { .. } => {
                    let _ = id;
                    (ValueKind::Register, INDEX, RegShape::Scalar)
                }
            };
            memo[usize::from(id)] = Some(ValueInfo { kind, dtype, shape });
            if id == value {
                break;
            }
        }
        memo[usize::from(value)].expect("the value being asked about is defined")
    }

    /// The dtype of `value`.
    pub fn dtype(&self, value: OpId) -> DType {
        self.info(value).dtype
    }

    /// The shape of `value`, in dimensions. A register value has one or two; a
    /// scalar and a shape value have none.
    ///
    /// A `Shape` op's own value is its members, so [`Kernel::shape`] of one is
    /// that list, resolved to numbers: a symbolic term folds through
    /// [`Kernel::const_i32`]. A term that does not fold is this compiler's own
    /// bug, not a user program: [`Kernel::verify`] admits only constant terms
    /// where a consumer needs numbers, so the failure is reported and returned.
    #[allow(dead_code)]
    pub fn shape(&self, value: OpId) -> Result<Cow<'_, [Dim]>, ttStatus> {
        Ok(match *self.at(value) {
            Op::Shape(ref ops) => {
                let mut dims: Vec<Dim> = Vec::with_capacity(ops.len());
                for op in ops {
                    let Some(term) = self.const_i32(*op) else {
                        return Err(crate::status::internal_bug(
                            "a shape term is not a constant",
                        ));
                    };
                    let Ok(dim) = u32::try_from(term) else {
                        return Err(crate::status::internal_bug(
                            "a shape term does not fit a Dim",
                        ));
                    };
                    dims.push(dim);
                }
                Cow::Owned(dims)
            }
            Op::Param { shape, .. } => self.shape(shape)?,
            Op::Cb { page, .. } => Cow::Owned(page.to_vec()),
            Op::Acc { shape, .. } => Cow::Owned(shape.to_vec()),
            Op::Load { shape, .. } => Cow::Owned(shape.to_vec()),
            _ => Cow::Borrowed(&[]),
        })
    }

    /// The value a cast's operand names, following a chain of casts.
    fn cast_source(&self, value: OpId) -> OpId {
        match *self.at(value) {
            Op::Cast { src, .. } | Op::Bitcast { src, .. } => self.cast_source(src),
            _ => value,
        }
    }

    /// Everything a text program can get wrong: its references, scopes,
    /// dtypes, shapes and its grid. [`Kernel::parse`] is the caller that
    /// reports these as the caller's errors; [`Kernel::verify`] runs the same
    /// checks after the passes, where a failure is this compiler's own bug.
    pub(crate) fn check(&self) -> Result<(), ttStatus> {
        let slots = usize::from(self.ops.max_id());
        let mut values: Vec<Option<ValueInfo>> = vec![None; slots];
        let mut visible: Vec<bool> = vec![false; slots];
        // The loop depth a value was defined at. Ids are not positions — a pass
        // that inserts at the head mints ids above every loop's — so leaving a
        // loop cannot be expressed as "clear everything from this op's id up".
        let mut depth: Vec<u8> = vec![0; slots];
        let mut loops: Vec<usize> = Vec::new();
        let mut grid: Option<usize> = None;

        for (id, op) in self.ops() {
            let at: usize = id.into();
            for v in op.parameters() {
                let slot = usize::from(v);
                if values.get(slot).and_then(|v| *v).is_none() {
                    eprintln!("libskamandros: value {v} used at op {at} is undefined");
                    return Err(ttStatus::TT_ERROR_VALUE_UNDEFINED);
                }
                if !visible.get(slot).copied().unwrap_or(false)
                    || depth.get(slot).copied().unwrap_or(0)
                        > u8::try_from(loops.len()).unwrap_or(0)
                {
                    eprintln!("libskamandros: value {v} at op {at} is out of scope");
                    return Err(ttStatus::TT_ERROR_VALUE_OUT_OF_SCOPE);
                }
            }
            match *op {
                Op::Const { dtype, .. } => {
                    // A `bf16` constant is one datum of the format, the way
                    // zyx's `Constant::BF16` is: the 16 bits of the value (a
                    // decimal literal is truncated into them, `bf16::from_f32`'s
                    // `(x.to_bits() >> 16) as u16`), widened to the f32 image
                    // wherever a lane reads it. A `bool` has no datum to write.
                    if dtype == DType::Bool {
                        eprintln!("libskamandros: const {id} is bool");
                        return Err(ttStatus::TT_ERROR_CONST_BOOL);
                    }
                }
                Op::Shape(ref ops) => {
                    if ops.is_empty() {
                        eprintln!("libskamandros: shape {id} has no terms");
                        return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
                    }
                    for term in ops.iter() {
                        self.expect_index_scalar(*term, at)?;
                    }
                }
                Op::Param { dtype, shape, .. } => {
                    if dtype == DType::Bool {
                        eprintln!("libskamandros: param {id} is bool");
                        return Err(ttStatus::TT_TODO_BOOL_PARAMETER);
                    }
                    self.expect_index_scalar(shape, at)?;
                    self.expect_terms(shape, at)?;
                }
                Op::Variable { dtype } => {
                    if dtype == DType::Bool {
                        eprintln!("libskamandros: variable {id} is bool");
                        return Err(ttStatus::TT_TODO_BOOL_PARAMETER);
                    }
                }
                Op::Cb {
                    dtype,
                    page,
                    len,
                    block,
                } => {
                    if dtype == DType::Bool {
                        eprintln!("libskamandros: buffer {id} is bool");
                        return Err(ttStatus::TT_TODO_BOOL_BUFFER);
                    }
                    if len == 0 {
                        eprintln!("libskamandros: buffer {id} has a page count of zero");
                        return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
                    }
                    unit_of(page, dtype)?;
                    match block {
                        Some(0) => {
                            eprintln!("libskamandros: buffer {id} block is zero pages");
                            return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
                        }
                        // A block larger than the cb could never be handed
                        // off.
                        Some(n) if n > len => {
                            eprintln!("libskamandros: buffer {id} block {n} > {len} pages");
                            return Err(ttStatus::TT_ERROR_CB_BLOCK);
                        }
                        _ => {}
                    }
                }
                Op::Acc { dtype, shape } => {
                    acc_reg_shape_checked(shape, at, dtype)?;
                }
                Op::Grid { x, y } => {
                    if grid.is_some() {
                        eprintln!("libskamandros: grid at op {at} is a second grid");
                        return Err(ttStatus::TT_ERROR_GRID);
                    }
                    self.expect_index_scalar(x, at)?;
                    self.expect_index_scalar(y, at)?;
                    grid = Some(at);
                }
                Op::GridCoord { axis } => {
                    if axis > 1 {
                        eprintln!("libskamandros: grid coord {id} axis {axis} > 1");
                        return Err(ttStatus::TT_ERROR_GRID_AXIS);
                    }
                }
                Op::Loop { bound, .. } => {
                    self.expect_index_scalar(bound, at)?;
                    loops.push(at);
                    visible[at] = true;
                    depth[at] = u8::try_from(loops.len()).unwrap_or(u8::MAX);
                }
                Op::EndLoop => {
                    let Some(_start) = loops.pop() else {
                        eprintln!("libskamandros: endloop {at} has no open loop");
                        return Err(ttStatus::TT_ERROR_ENDLOOP_WITHOUT_LOOP);
                    };
                }
                Op::Copy {
                    dst,
                    src,
                    dst_offset,
                    src_offset,
                    shape,
                    // A copy's span is a plain core rectangle: every extent form
                    // is meaningful, and one that pins no axis is every core.
                    span: _,
                } => {
                    let d = self.info(dst);
                    let s = self.info(src);
                    let (buffer, param, buffer_offset, param_offset) = match (d.kind, s.kind) {
                        (ValueKind::Buffer, ValueKind::Param) => (dst, src, dst_offset, src_offset),
                        (ValueKind::Param, ValueKind::Buffer) => (src, dst, src_offset, dst_offset),
                        _ => {
                            eprintln!("libskamandros: copy {id} ends {:?}/{:?}", d.kind, s.kind);
                            return Err(ttStatus::TT_ERROR_COPY_ENDS);
                        }
                    };
                    if self.info(param).shape == RegShape::Scalar {
                        eprintln!("libskamandros: copy {id} param {param} is scalar");
                        return Err(ttStatus::TT_ERROR_COPY_SCALAR_PARAM);
                    }
                    if self.dtype(buffer) != self.dtype(param) {
                        eprintln!("libskamandros: copy {id} {buffer} {param} dtypes differ");
                        return Err(ttStatus::TT_ERROR_COPY_CAST);
                    }
                    let unit = access_shape(shape)?;
                    if !matches!(
                        unit,
                        RegShape::Row | RegShape::RowRun { .. } | RegShape::Tile
                    ) {
                        eprintln!("libskamandros: copy {id} unit {unit:?}");
                        return Err(ttStatus::TT_ERROR_COPY_UNIT);
                    }
                    // A bf8 page is a whole tile with its own exponent block:
                    // a row of it is not a slice of the page, so only a tile
                    // moves.
                    if self.dtype(buffer).is_packed() && unit != RegShape::Tile {
                        eprintln!(
                            "libskamandros: copy {id} {} unit {unit:?} is not a tile",
                            self.dtype(buffer).name()
                        );
                        return Err(ttStatus::TT_ERROR_COPY_UNIT);
                    }
                    let lanes = self.expect_offset(param_offset, at)?;
                    let page = self.expect_offset(buffer_offset, at)?;
                    if page != 1 {
                        eprintln!("libskamandros: copy {id} buffer offset names {page} lanes");
                        return Err(ttStatus::TT_TODO_MULTI_LANE);
                    }
                    let (page, len) = match *self.at(buffer) {
                        Op::Cb { page, len, .. } => (page, len),
                        _ => {
                            eprintln!("libskamandros: copy {id} buffer {buffer} is not a cb");
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                    };
                    let (unit_shape, _, _) = unit_of(page, self.dtype(buffer))?;
                    let moved = lanes
                        .checked_mul(shape[0] * shape[1])
                        .ok_or(ttStatus::TT_ERROR_COPY_LANES)?;
                    let held = unit_shape.datums();
                    // A narrow unit moves through a page that holds it: its own
                    // page (one unit) or a tile page (one tile row per lane, as
                    // an assembly fills the tile, or the value's one row).
                    let fits = if unit == unit_shape {
                        moved == held
                    } else {
                        matches!(unit, RegShape::Row | RegShape::RowRun { .. })
                            && unit_shape == RegShape::Tile
                            && moved <= held
                    };
                    if !fits {
                        eprintln!(
                            "libskamandros: copy {id} {moved}/{held} {unit:?}/{unit_shape:?}"
                        );
                        return Err(ttStatus::TT_ERROR_COPY_LANES);
                    }
                    let _ = len;
                    let _ = unit;
                }
                Op::Load {
                    buffer,
                    offset,
                    shape,
                    into,
                } => {
                    let b = self.info(buffer);
                    // A bf8 page is read by the Matrix Unit's unpacker only:
                    // it has no `Dst` form, so a load that seeds an
                    // accumulator or lands in `Dst` is refused.
                    if b.dtype.is_packed() {
                        let unit = access_shape(shape)?;
                        if into.is_some()
                            || !matches!(unit, RegShape::Tile | RegShape::Block { .. })
                        {
                            eprintln!(
                                "libskamandros: load {id} of {} {buffer} unit {unit:?} is not a whole-tile Src load",
                                b.dtype.name()
                            );
                            return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                        }
                    }
                    // The unit is checked for both ends: against the cb the
                    // mover stages, a narrow unit names a part of the page, and
                    // against a parameter it is the page itself.
                    access_shape(shape)?;
                    if self.expect_offset(offset, at)? != 1 {
                        eprintln!("libskamandros: load {id} offset {offset} spans multiple lanes");
                        return Err(ttStatus::TT_TODO_MULTI_LANE);
                    }
                    let datums = shape[0] * shape[1];
                    if b.kind == ValueKind::Param {
                        // A parameter is a tiled plane; the unit may be narrower
                        // than its page, and the staging cb holds one unit per
                        // page, so the access's offset is the unit's own index.
                        if b.shape != RegShape::Tile {
                            eprintln!("libskamandros: load {id} {buffer} {:?}", b.shape);
                            return Err(ttStatus::TT_ERROR_LOAD_PARAM_NOT_TILE);
                        }
                    } else {
                        if b.kind != ValueKind::Buffer {
                            eprintln!("libskamandros: load {id} {buffer} {:?}", b.kind);
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                        let (page, len) = match *self.at(buffer) {
                            Op::Cb { page, len, .. } => (page, len),
                            _ => {
                                eprintln!("libskamandros: load {id} reads {buffer}, not a cb");
                                return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                            }
                        };
                        // A tile is one page and a block is `m * n` of them: a
                        // block load moves the pages after the one it names.
                        let (unit_shape, _, _) = unit_of(page, b.dtype)?;
                        let pages = match access_shape(shape)? {
                            RegShape::Block { m, n } => m * n,
                            _ => 1,
                        };
                        if unit_shape != RegShape::Tile && pages > 1 {
                            eprintln!(
                                "libskamandros: load {id} {pages} pages, cb {buffer} not tile"
                            );
                            return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
                        }
                        if pages > len {
                            eprintln!(
                                "libskamandros: load {id} {pages} pages, cb {buffer} holds {len}"
                            );
                            let _ = datums;
                            return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
                        }
                    }
                }
                Op::Store {
                    src,
                    buffer,
                    offset,
                    shape,
                } => {
                    let v = self.info(src);
                    let b = self.info(buffer);
                    // A `tf32` value is a `Src` operand: it exists only as the
                    // unpacker's view of an `f32` page. The packer has no such
                    // format, so a store of one is never a datapath value.
                    if v.dtype == DType::Tf32 {
                        eprintln!("libskamandros: store {id} writes tf32 value {src}");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    // The packer writes `f32`/`bf16`/`i32`; a bf8 page's
                    // exponent block is the host's to build, so a store of one
                    // (or into one) is never a datapath write.
                    if v.dtype.is_packed() || b.dtype.is_packed() {
                        eprintln!(
                            "libskamandros: store {id} writes {} {src} -> {buffer}",
                            v.dtype.name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    let unit = access_shape(shape)?;
                    if self.expect_offset(offset, at)? != 1 {
                        eprintln!("libskamandros: store {id} offset {offset} spans multiple lanes");
                        return Err(ttStatus::TT_TODO_MULTI_LANE);
                    }
                    let datums = shape[0] * shape[1];
                    if b.kind == ValueKind::Acc {
                        // A narrow accumulator still occupies a whole `Dst` tile
                        // region, and a block names its tiles: a block `m x n`
                        // is filled by `store m,n`, everything else by `32,32`.
                        let wanted = match b.shape {
                            RegShape::Block { .. } => b.shape,
                            _ => RegShape::Tile,
                        };
                        if unit != wanted {
                            eprintln!("libskamandros: store {id} acc {buffer} {unit:?}");
                            return Err(ttStatus::TT_ERROR_ACC_SHAPE);
                        }
                        if self.const_i32(offset) != Some(0) {
                            eprintln!("libskamandros: store {id} acc {buffer} offset {offset}");
                            return Err(ttStatus::TT_ERROR_ACC_OFFSET);
                        }
                        if v.kind != ValueKind::Const || v.dtype != b.dtype {
                            eprintln!("libskamandros: store {id} acc {buffer} fill {src}");
                            return Err(ttStatus::TT_TODO_ACC_STORE);
                        }
                        continue;
                    }
                    if v.kind != ValueKind::Register && v.kind != ValueKind::Acc {
                        eprintln!("libskamandros: store {id} {src} {:?}", v.kind);
                        return Err(ttStatus::TT_ERROR_STORE_VALUE_NOT_REGISTER);
                    }
                    if b.kind == ValueKind::Param {
                        // As with a load: the unit names a part of a page, and
                        // `mover` turns the one unit index into the page it
                        // lives in and the row or column inside it.
                        if b.shape != RegShape::Tile {
                            eprintln!("libskamandros: store {id} {buffer} {:?}", b.shape);
                            return Err(ttStatus::TT_ERROR_STORE_PARAM_NOT_TILE);
                        }
                        if v.dtype != b.dtype {
                            eprintln!("libskamandros: store {id} {src} {buffer} dtypes differ");
                            return Err(ttStatus::TT_ERROR_STORE_PARAM_CAST);
                        }
                        if v.shape != unit && v.kind != ValueKind::Acc {
                            eprintln!("libskamandros: store {id} {src} {:?}", v.shape);
                            return Err(ttStatus::TT_ERROR_STORE_PARAM_VALUE_NOT_TILE);
                        }
                        continue;
                    }
                    if b.kind != ValueKind::Buffer {
                        eprintln!("libskamandros: store {id} {buffer} {:?}", b.kind);
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                    // The packer converts a 32-bit `Dst` to a `bf16` page
                    // (`encode::pack_config`: "in 32-bit mode it reads a
                    // 32-bit one and converts, which is how a bf16 buffer is
                    // written out of an f32 Dst"), so an f32 accumulator's
                    // store narrows to the model's bf16 activation page.
                    if v.dtype != b.dtype && !(v.dtype == DType::F32 && b.dtype == DType::Bf16) {
                        eprintln!("libskamandros: store {id} {src} {buffer} dtypes differ");
                        return Err(ttStatus::TT_ERROR_STORE_BUFFER_CAST);
                    }
                    let (page, len) = match *self.at(buffer) {
                        Op::Cb { page, len, .. } => (page, len),
                        _ => {
                            eprintln!("libskamandros: store {id} writes {buffer}, not a cb");
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                    };
                    let (unit_shape, _, _) = unit_of(page, b.dtype)?;
                    let pages = match unit {
                        RegShape::Block { m, n } => m * n,
                        _ => 1,
                    };
                    if unit_shape != RegShape::Tile && pages > 1 {
                        eprintln!("libskamandros: store {id} {pages} pages, cb {buffer} not tile");
                        return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
                    }
                    if pages > len {
                        eprintln!(
                            "libskamandros: store {id} {pages} pages, cb {buffer} holds {len}"
                        );
                        let _ = datums;
                        return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
                    }
                    // A narrow accumulator is a whole tile's region, so it
                    // packs as one tile whatever its fold; a block names its
                    // `m x n` pages.
                    let narrow_acc = v.kind == ValueKind::Acc
                        && matches!(v.shape, RegShape::Row | RegShape::Column | RegShape::Scalar)
                        && unit == RegShape::Tile;
                    if v.shape != unit && !narrow_acc {
                        eprintln!("libskamandros: store {id} {src} -> {buffer} {unit:?}");
                        return Err(ttStatus::TT_ERROR_STORE_BUFFER_SHAPE);
                    }
                }
                Op::FillCb { cb, value } => {
                    // The page is the compiler's: a declared buffer is only
                    // ever written by the program's own `store`/`copy`.
                    let b = self.info(cb);
                    if b.kind != ValueKind::Buffer {
                        eprintln!("libskamandros: fill {id} {cb} {:?}", b.kind);
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                    let v = self.info(value);
                    if v.kind != ValueKind::Const || v.shape != RegShape::Scalar {
                        eprintln!("libskamandros: fill {cb} value {value} is no const");
                        return Err(ttStatus::TT_ERROR_FILL_VALUE);
                    }
                    if v.dtype != b.dtype {
                        eprintln!("libskamandros: fill {cb} {value} {:?}", v.dtype);
                        return Err(ttStatus::TT_ERROR_FILL_CAST);
                    }
                }
                Op::Cast { src, dtype } => {
                    let s = self.info(src);
                    // An accumulator is a `Dst` region, so its rows cast like
                    // any register value: the SFPU reads the accumulator's
                    // register and writes the cast's own (a reduce's result is
                    // handed to the datapath this way).
                    if !matches!(
                        s.kind,
                        ValueKind::Register | ValueKind::Const | ValueKind::Acc
                    ) {
                        eprintln!("libskamandros: cast {id} {src} {:?}", s.kind);
                        return Err(ttStatus::TT_ERROR_CAST_SOURCE);
                    }
                    if s.dtype.bytes() == 0 || dtype.bytes() == 0 {
                        eprintln!("libskamandros: cast {id} {dtype:?} from {src} zero width");
                        return Err(ttStatus::TT_ERROR_CAST_SOURCE);
                    }
                    // `tf32` is a `Src` view of `f32` bits, so only the
                    // `f32` pair is a rename. Every other cast involving it
                    // would need an instruction that reads a `Src`-only value
                    // in `Dst`, which no lane has.
                    if (s.dtype == DType::Tf32 || dtype == DType::Tf32)
                        && !tf32_cast_is_alias(s.dtype, dtype)
                    {
                        eprintln!("libskamandros: cast {id} {:?} -> {dtype:?}", s.dtype);
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    // bf8 is an L1 page layout the unpacker expands; there is
                    // no SFPU conversion into or out of it.
                    if s.dtype.is_packed() || dtype.is_packed() {
                        eprintln!("libskamandros: cast {id} {:?} -> {dtype:?}", s.dtype);
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Bitcast { src, dtype } => {
                    if self.info(src).dtype.is_packed() || dtype.is_packed() {
                        eprintln!("libskamandros: bitcast {id} of a packed page");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.dtype(src).bytes() != dtype.bytes() {
                        eprintln!("libskamandros: bitcast {id} {src} width differs");
                        return Err(ttStatus::TT_ERROR_BITCAST_WIDTH);
                    }
                }
                Op::Transpose { src } => {
                    let s = self.info(src);
                    if !is_value(&s) || s.shape != RegShape::Tile {
                        eprintln!("libskamandros: transpose {id} {src} {:?}", s.shape);
                        return Err(ttStatus::TT_ERROR_TRANSPOSE_OPERAND);
                    }
                    if s.dtype == DType::Tf32 {
                        eprintln!("libskamandros: transpose {id} operand {src} is tf32");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if s.dtype.is_packed() {
                        eprintln!(
                            "libskamandros: transpose {id} operand {src} is {}",
                            s.dtype.name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Unary { a, .. } => {
                    if !is_value(&self.info(a)) {
                        eprintln!("libskamandros: unary {id} operand {a} is no value");
                        return Err(ttStatus::TT_ERROR_UNARY_OPERAND);
                    }
                    if self.info(a).dtype == DType::Tf32 {
                        eprintln!("libskamandros: unary at op {id} operand {a} is tf32");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.info(a).dtype.is_packed() {
                        eprintln!(
                            "libskamandros: unary at op {id} operand {a} is {}",
                            self.info(a).dtype.name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::AccBinary { op, acc, x } => {
                    let ia = self.info(acc);
                    let ix = self.info(x);
                    if ia.kind != ValueKind::Acc {
                        eprintln!(
                            "libskamandros: in-place {op:?} {id} destination {acc} is {:?}, not an accumulator",
                            ia.kind
                        );
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if !is_value(&ix) {
                        eprintln!("libskamandros: in-place {op:?} {id} operand {x} is no value");
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if ia.dtype != ix.dtype || ia.shape != ix.shape {
                        eprintln!(
                            "libskamandros: in-place {op:?} {id} {acc}:{:?}/{:?} against {x}:{:?}/{:?}",
                            ia.dtype, ia.shape, ix.dtype, ix.shape
                        );
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if !matches!(ia.dtype, DType::F32 | DType::Bf16) {
                        eprintln!(
                            "libskamandros: in-place {op:?} {id} takes f32/bf16 lanes, got {:?}",
                            ia.dtype
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Binary { op, a, b } => {
                    let (ia, ib) = (self.info(a), self.info(b));
                    if !is_value(&ia) || !is_value(&ib) {
                        eprintln!("libskamandros: binary {op:?} {id} {a}/{b} no value");
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if matches!(op, BOp::Max | BOp::Min)
                        && (!matches!(ia.dtype, DType::F32 | DType::Bf16)
                            || !matches!(ib.dtype, DType::F32 | DType::Bf16))
                    {
                        eprintln!(
                            "libskamandros: elementwise {op:?} {id} takes f32/bf16 lanes, got {:?}/{:?}",
                            ia.dtype, ib.dtype
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if op.is_logical() && (ia.dtype != DType::Bool || ib.dtype != DType::Bool) {
                        eprintln!(
                            "libskamandros: logical {op:?} dtypes {:?}/{:?}",
                            ia.dtype, ib.dtype
                        );
                        return Err(ttStatus::TT_ERROR_BINARY_LOGICAL_NOT_BOOL);
                    }
                    // An FPU broadcast reads both operands through `Src`, whose
                    // only float formats are `Tf32` and `Float16_b`. The two
                    // sides must name the same one; an `f32` page has no `Src`
                    // form at all.
                    let as_binary = Op::Binary { op, a, b };
                    let broadcast = broadcast_pair(self, &as_binary).is_some();
                    if broadcast {
                        if !matches!(ia.dtype, DType::Tf32 | DType::Bf16) || ia.dtype != ib.dtype {
                            eprintln!(
                                "libskamandros: broadcast dtypes {:?}/{:?}",
                                ia.dtype, ib.dtype
                            );
                            return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                        }
                    }
                    if ia.dtype != ib.dtype {
                        eprintln!(
                            "libskamandros: binary {op:?} dtypes {:?}/{:?}",
                            ia.dtype, ib.dtype
                        );
                        return Err(ttStatus::TT_ERROR_NO_IMPLICIT_CAST);
                    }
                    // The lane path has no `tf32` datum: `Dst` is `f32` or a
                    // 16-bit format, and the truncation belongs to `Src`.
                    if !broadcast && ia.dtype == DType::Tf32 {
                        eprintln!("libskamandros: binary {op:?} at {id} reads tf32 {a}/{b}");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if ia.dtype.is_packed() {
                        eprintln!(
                            "libskamandros: binary {op:?} at {id} reads {} {a}/{b}",
                            ia.dtype.name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Select {
                    cond,
                    if_true,
                    if_false,
                } => {
                    if self.dtype(cond) != DType::Bool {
                        eprintln!("libskamandros: sel {id} cond {cond} is not bool");
                        return Err(ttStatus::TT_ERROR_CONDITION_NOT_BOOL);
                    }
                    if self.dtype(if_true) != self.dtype(if_false) {
                        eprintln!(
                            "libskamandros: sel {id} arms {if_true}/{if_false} dtypes differ"
                        );
                        return Err(ttStatus::TT_ERROR_SELECT_CAST);
                    }
                    if self.info(if_true).shape != self.info(if_false).shape {
                        eprintln!(
                            "libskamandros: sel {id} arms {if_true}/{if_false} shapes differ"
                        );
                        return Err(ttStatus::TT_ERROR_SELECT_BROADCAST);
                    }
                    if self.dtype(if_true) == DType::Tf32 {
                        eprintln!("libskamandros: sel at op {id} arms are tf32");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.dtype(if_true).is_packed() {
                        eprintln!(
                            "libskamandros: sel at op {id} arms are {}",
                            self.dtype(if_true).name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Matmul { acc, a, b, .. } => {
                    let (acc_shape, a_shape, b_shape) =
                        (self.info(acc).shape, self.info(a).shape, self.info(b).shape);
                    if self.info(acc).kind != ValueKind::Acc
                        || !matches!(acc_shape, RegShape::Tile | RegShape::Block { .. })
                    {
                        eprintln!("libskamandros: matmul {id} acc {acc} {acc_shape:?}");
                        return Err(ttStatus::TT_ERROR_MATMUL_ACC);
                    }
                    if !matches!(a_shape, RegShape::Tile | RegShape::Block { .. })
                        || !matches!(b_shape, RegShape::Tile | RegShape::Block { .. })
                    {
                        eprintln!(
                            "libskamandros: matmul {id} shapes {a_shape:?} {b_shape:?} not tiles"
                        );
                        return Err(ttStatus::TT_ERROR_MATMUL_OPERAND);
                    }
                    // The shapes are the product's: `acc` is `m x n`, `a` is
                    // `m x k`, `b` is `k x n`. A tile is the `1 x 1` case, so a
                    // block matmul and a tile matmul are one op.
                    let (m, n) = acc_shape.tiles();
                    let (am, ak) = a_shape.tiles();
                    let (bk, bn) = b_shape.tiles();
                    if am != m || bn != n || ak != bk {
                        eprintln!("libskamandros: matmul {id} {m}x{n} != {am}x{ak} or {bk}x{bn}");
                        return Err(ttStatus::TT_ERROR_MATMUL_OPERAND);
                    }
                    // Each operand is a `Src` register format: `Tf32` for a
                    // 32-bit page, `Bf16`, or `Bf8`, which the unpacker
                    // expands to `BF16` or `TF32` on the way in. The two sides
                    // may differ (a bf8 weight against a bf16 activation), so
                    // the unpacker config is per operand. The accumulator is
                    // `f32` or `bf16`; a `Tf32` operand needs the 32-bit bank
                    // because the unpacker only produces TF32 there.
                    let da = self.info(a).dtype;
                    let db = self.info(b).dtype;
                    let dacc = self.info(acc).dtype;
                    if !matches!(da, DType::Tf32 | DType::Bf16 | DType::Bf8 | DType::Bf4)
                        || !matches!(db, DType::Tf32 | DType::Bf16 | DType::Bf8 | DType::Bf4)
                        || !matches!(dacc, DType::F32 | DType::Bf16)
                        || ((da == DType::Tf32 || db == DType::Tf32) && dacc == DType::Bf16)
                    {
                        eprintln!("libskamandros: matmul {id} dtypes {da:?}/{db:?}/{dacc:?}");
                        return Err(ttStatus::TT_ERROR_MATMUL_DTYPE);
                    }
                }
                Op::Sum { acc, x, s } => {
                    self.expect_reduce(acc, x, at)?;
                    let _ = s;
                }
                Op::Max { acc, x, s } => {
                    self.expect_reduce(acc, x, at)?;
                    let _ = s;
                }
                Op::Expand {
                    src,
                    pages,
                    span,
                    from,
                }
                | Op::ExpandPull {
                    src,
                    pages,
                    span,
                    from,
                } => {
                    // The count is a plain scalar, like a `copy`'s cb side: a
                    // count of pages, not a buffer.
                    let _ = pages;
                    if !matches!(*self.at(src), Op::Cb { .. }) {
                        eprintln!("libskamandros: expand {id} source {src}, not a cb");
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                    // `from` names the group's leaders: per axis one coordinate
                    // or `..`, the coordinate this receiver already has. A range
                    // has no meaning there — the pick is one cell or the
                    // receiver's own.
                    if !matches!(from.x, Extent::Whole | Extent::At(_))
                        || !matches!(from.y, Extent::Whole | Extent::At(_))
                    {
                        eprintln!("libskamandros: expand {id} pick {:?}/{:?}", from.x, from.y);
                        return Err(ttStatus::TT_ERROR_EXPAND_PICK);
                    }
                    // At least one axis must carry the fan-out: a pick that is
                    // `..` on an axis the span covers is the receiver's own
                    // page, so that axis moves nothing. A pick that is `At` on
                    // an axis the span already pins to one cell moves nothing
                    // either.
                    let fans = |pick: Extent, extent: Extent| {
                        matches!(pick, Extent::At(_)) && !extent.is_one()
                    };
                    if !fans(from.x, span.x) && !fans(from.y, span.y) {
                        eprintln!(
                            "libskamandros: expand {id} {:?}/{:?} fans nothing",
                            from.x, from.y
                        );
                        return Err(ttStatus::TT_ERROR_EXPAND_PICK);
                    }
                    // A pinned axis names one cell, so the pick and the span
                    // must agree on it wherever both are literal.
                    for (pick, extent) in [(from.x, span.x), (from.y, span.y)] {
                        if let (Extent::At(a), Extent::At(b)) = (pick, extent) {
                            if let (Some(a), Some(b)) = (self.const_i32(a), self.const_i32(b)) {
                                if a != b {
                                    eprintln!("libskamandros: expand {id} pick {a} != span {b}");
                                    return Err(ttStatus::TT_ERROR_EXPAND_PICK);
                                }
                            }
                        }
                    }
                }
                Op::Roll { src, span, by } => {
                    if !matches!(*self.at(src), Op::Cb { .. }) {
                        eprintln!("libskamandros: roll {id} source {src}, not a cb");
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                    let _ = span;
                    if let (Some(dx), Some(dy)) = (self.const_i32(by[0]), self.const_i32(by[1])) {
                        if dx == 0 && dy == 0 {
                            eprintln!("libskamandros: roll {id} shifts by [0, 0]");
                            return Err(ttStatus::TT_ERROR_ROLL_SHIFT);
                        }
                    }
                }
                Op::Wait { cb, .. }
                | Op::Reserve { cb, .. }
                | Op::Push { cb, .. }
                | Op::Pop { cb, .. } => {
                    if !matches!(*self.at(cb), Op::Cb { .. }) {
                        eprintln!("libskamandros: hand-off {op:?} at op {id} names {cb}, not a cb");
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                }
                Op::EndReader
                | Op::EndCompute
                | Op::MathLock
                | Op::MathUnlock
                | Op::PackLock
                | Op::PackUnlock => {}
            }
            if let Some(slot) = values.get_mut(at) {
                if !matches!(
                    *op,
                    Op::Copy { .. }
                        | Op::Expand { .. }
                        | Op::ExpandPull { .. }
                        | Op::Roll { .. }
                        | Op::Store { .. }
                        | Op::FillCb { .. }
                        | Op::EndLoop
                        | Op::EndReader
                        | Op::EndCompute
                        | Op::MathLock
                        | Op::MathUnlock
                        | Op::PackLock
                        | Op::PackUnlock
                        | Op::Grid { .. }
                        | Op::Matmul { .. }
                        | Op::Sum { .. }
                        | Op::Max { .. }
                        | Op::Wait { .. }
                        | Op::Reserve { .. }
                        | Op::Push { .. }
                        | Op::Pop { .. }
                ) {
                    *slot = Some(self.info(id));
                    visible[at] = true;
                    depth[at] = u8::try_from(loops.len()).unwrap_or(u8::MAX);
                }
            }
        }

        if grid.is_none() {
            eprintln!("libskamandros: the program has no grid op");
            return Err(ttStatus::TT_ERROR_GRID);
        }
        if !loops.is_empty() {
            eprintln!(
                "libskamandros: the program ends inside {} open loop(s)",
                loops.len()
            );
            return Err(ttStatus::TT_ERROR_ENDLOOP_WITHOUT_LOOP);
        }
        Ok(())
    }

    /// An index: a value of the index dtype, whose shape is how many lanes it
    /// names (a row or a column is 32 bases, a tile 1024).
    fn expect_offset(&self, value: OpId, at: usize) -> Result<u32, ttStatus> {
        let info = self.info(value);
        if info.dtype != INDEX {
            eprintln!(
                "libskamandros: offset {value} at {at} dtype {:?}",
                info.dtype
            );
            return Err(ttStatus::TT_ERROR_OFFSET_NOT_INDEX);
        }
        Ok(match info.shape {
            RegShape::Scalar => 1,
            RegShape::Row | RegShape::Column => 32,
            RegShape::Tile => 1024,
            // An index is one page or one lane, never a run or a whole block.
            RegShape::RowRun { .. } | RegShape::Block { .. } => {
                eprintln!(
                    "libskamandros: offset {value} run or block shape {:?}",
                    info.shape
                );
                return Err(ttStatus::TT_ERROR_OFFSET_NOT_INDEX);
            }
        })
    }

    /// A shape term must be a scalar of the index dtype.
    fn expect_index_scalar(&self, value: OpId, at: usize) -> Result<(), ttStatus> {
        let _ = at;
        let info = self.info(value);
        if info.dtype != INDEX || info.shape != RegShape::Scalar {
            eprintln!(
                "libskamandros: term {value} at {at}: {:?} {:?}",
                info.dtype, info.shape
            );
            return Err(ttStatus::TT_ERROR_DIMENSION_NOT_INDEX);
        }
        Ok(())
    }

    /// A reduce's accumulator and operand: the accumulator folds one tile
    /// region, its shape picking the axis (see [`ReduceDim::of`]), and the
    /// operand is a tile of the accumulator's dtype.
    fn expect_reduce(&self, acc: OpId, x: OpId, at: usize) -> Result<(), ttStatus> {
        let a = self.info(acc);
        if a.kind != ValueKind::Acc {
            eprintln!("libskamandros: reduce {at} acc {acc} kind {:?}", a.kind);
            return Err(ttStatus::TT_ERROR_REDUCE_ACC);
        }
        if ReduceDim::of(a.shape).is_none() {
            eprintln!("libskamandros: reduce {at} acc {acc} shape {:?}", a.shape);
            return Err(ttStatus::TT_ERROR_REDUCE_ACC_SHAPE);
        }
        let x = self.info(x);
        if x.shape != RegShape::Tile {
            eprintln!("libskamandros: reduce {at} operand shape {:?}", x.shape);
            return Err(ttStatus::TT_ERROR_REDUCE_OPERAND);
        }
        // The operand is a `Src` page: `Tf32` for a 32-bit page or `Bf16`. The
        // accumulator folds into `f32` or the operand's own dtype, never a
        // narrower one.
        if !matches!(x.dtype, DType::Tf32 | DType::Bf16)
            || (x.dtype != a.dtype && a.dtype != DType::F32)
        {
            eprintln!(
                "libskamandros: reduce {at} dtypes {:?}/{:?}",
                x.dtype, a.dtype
            );
            return Err(ttStatus::TT_ERROR_REDUCE_DTYPE);
        }
        Ok(())
    }

    /// Every member of the shape op `value` must be a non-zero index scalar.
    fn expect_terms(&self, value: OpId, at: usize) -> Result<(), ttStatus> {
        let Op::Shape(ref ops) = *self.at(value) else {
            eprintln!("libskamandros: term list {value} at {at} is no shape");
            return Err(ttStatus::TT_ERROR_DIMENSION_NOT_INDEX);
        };
        for term in ops.iter() {
            self.expect_index_scalar(*term, at)?;
            if self.const_i32(*term) == Some(0) {
                eprintln!("libskamandros: term {term} of {value} at {at} is zero");
                return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
            }
        }
        Ok(())
    }
}

/// The values the datapath may take as an operand: a literal, a loop index, a
/// grid coordinate or a register value. Parameters, buffers, accumulators and
/// shapes are named by their own ops and never flow through the datapath.
fn is_value(info: &ValueInfo) -> bool {
    match info.kind {
        ValueKind::Const | ValueKind::Induction | ValueKind::Register => true,
        // A scalar parameter carries its value, so the movers can compute with
        // it, and an accumulator is a `Dst` region the datapath reads like any
        // value (a reduce's result is broadcast back over the tile).
        ValueKind::Param => info.shape == RegShape::Scalar,
        ValueKind::Acc => true,
        ValueKind::Buffer | ValueKind::Shape => false,
    }
}

/// How many 32x32 tiles an accumulator's shape covers: `acc f32 64,64` is a
/// 2x2 block of tiles. A row, a column and a scalar are one tile's worth of
/// accumulator in the other layouts.
pub(crate) fn acc_tiles(shape: [Dim; 2]) -> u32 {
    match shape {
        [1, _] | [_, 1] => 1,
        [m, n] => (m / 32) * (n / 32),
    }
}

/// An accumulator's shape and dtype, checked.
///
/// A `Dst` region is a tile, and a block of tiles is a block of `Dst` regions:
/// `acc f32 64,64` is a 2x2 block, which is what tt-metal names
/// `out_subblock_h x out_subblock_w` and tt-lang a `ttl.block`. The block must
/// fit the file the accumulator lives in -- eight `Dst` slots in 32-bit mode,
/// sixteen in 16-bit -- so a larger band is the program's spill across
/// `interm`, not one accumulator.
fn acc_reg_shape_checked(shape: [Dim; 2], at: usize, dtype: DType) -> Result<RegShape, ttStatus> {
    let reg = match shape {
        [1, 32] | [32, 1] | [1, 1] | [32, 32] => acc_reg_shape(shape),
        [m, n] if m % 32 == 0 && n % 32 == 0 && m > 0 && n > 0 => acc_reg_shape(shape),
        _ => {
            eprintln!("libskamandros: acc {at} shape {},{}", shape[0], shape[1]);
            return Err(ttStatus::TT_ERROR_ACC_SHAPE);
        }
    };
    if !matches!(dtype, DType::F32 | DType::Bf16) {
        eprintln!("libskamandros: acc at op {at} has dtype {dtype:?}, not f32 or bf16");
        return Err(ttStatus::TT_ERROR_ACC_DTYPE);
    }
    let slots = if dtype == DType::F32 { 8 } else { 16 };
    if acc_tiles(shape) > slots {
        eprintln!(
            "libskamandros: acc {at} {} tiles > {slots}",
            acc_tiles(shape)
        );
        return Err(ttStatus::TT_ERROR_DST_SLOTS_EXHAUSTED);
    }
    Ok(reg)
}

/// The register shape an accumulator's fixed shape names.
fn acc_reg_shape(shape: [Dim; 2]) -> RegShape {
    match shape {
        [1, 32] => RegShape::Row,
        [32, 1] => RegShape::Column,
        [1, 1] => RegShape::Scalar,
        [32, 32] => RegShape::Tile,
        [m, n] => RegShape::Block {
            m: m / 32,
            n: n / 32,
        },
    }
}

// ---------------------------------------------------------------------------
// Forms
// ---------------------------------------------------------------------------

impl Kernel {
    /// Parse the text form.
    ///
    /// The grammar is the one the tests write:
    ///
    /// ```text
    /// grid 1,1
    /// %in = param f32 2048
    /// %s  = param i32 0
    /// %bi = buffer f32 32,64
    /// %a  = acc f32 32,32
    /// %c  = const f32 1.0
    /// %i  = loop 2
    /// %o  = mul %i %s
    /// %x  = load 32,32 %bi [%o]
    /// %y  = neg %x
    /// copy 32,32 %bi [%o] = %in [%o]
    /// store 32,32 %bo [%o] = %y
    /// inventory: matmul, sum, max, sel, cast, bitcast, wait, reserve, push,
    /// pop, endreader, endcompute, endloop
    /// ```
    ///
    /// Every inline literal — a bracket index, a shape term, a loop bound — is
    /// interned as an `Op::Const` of the index dtype, and a multi-term
    /// parameter shape becomes an `Op::Shape` of those terms, so the program's
    /// own ops are the only place an extent lives.
    pub fn parse(text: &str) -> Result<Kernel, ttStatus> {
        let mut p = Parser::default();
        p.run(text)
    }
}

impl Parser {
    fn value(&self, t: &mut Tokens<'_>) -> Result<OpId, ttStatus> {
        t.value(&self.symbols)
    }

    /// Parse every line, in order.
    fn run(&mut self, text: &str) -> Result<Kernel, ttStatus> {
        for line in text.lines() {
            // `#` starts a comment wherever it appears and runs to the end of
            // the line, so a statement can be annotated after it. Cutting it
            // off here, before the line is tokenised, keeps the rule out of
            // every op's parser and makes a `#` inside a word a comment too,
            // never a token.
            let line = line.split_once('#').map_or(line, |(before, _)| before);
            let line = line.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with("//") {
                continue;
            }
            let mut t = Tokens::new(line);
            if let Some(word) = t.peek_word() {
                match word {
                    "grid" => {
                        t.word();
                        let x = self.term(&mut t)?;
                        t.comma()?;
                        let y = self.term(&mut t)?;
                        t.end()?;
                        self.push(Op::Grid { x, y });
                        continue;
                    }
                    "copy" => {
                        t.word();
                        let shape = t.shape2()?;
                        let dst = self.value(&mut t)?;
                        let dst_offset = t.bracket(self)?;
                        // `cores [span]` qualifies the local side of the copy:
                        // the cb page exists only on those cores, and only
                        // they issue the request. Without it, every core does.
                        let mut span = self.cores(&mut t)?;
                        t.eq()?;
                        let src = self.value(&mut t)?;
                        let src_offset = if t.peek_char() == Some('[') {
                            t.bracket(self)?
                        } else {
                            dst_offset
                        };
                        // The local side may be either end: an outbound copy's
                        // cb is its source.
                        if let Some(named) = self.cores(&mut t)? {
                            if span.is_some() {
                                eprintln!("libskamandros: copy {line:?}: two cores spans");
                                return Err(ttStatus::TT_ERROR_PARSE);
                            }
                            span = Some(named);
                        }
                        let span = span.unwrap_or(Span::WHOLE);
                        t.end()?;
                        self.push(Op::Copy {
                            dst,
                            src,
                            dst_offset,
                            src_offset,
                            shape,
                            span,
                        });
                        continue;
                    }
                    "expand" => {
                        t.word();
                        let src = self.value(&mut t)?;
                        // The count, as on a `copy`'s cb side: one bracket
                        // of its own, before the span.
                        let pages = t.bracket(self)?;
                        let span = t.span(self)?;
                        if t.word() != Some("from") {
                            eprintln!("libskamandros: expand {src} lacks `from`");
                            return Err(ttStatus::TT_ERROR_PARSE);
                        }
                        let from = t.span(self)?;
                        t.end()?;
                        self.push(Op::Expand {
                            src,
                            pages,
                            span,
                            from,
                        });
                        continue;
                    }
                    "expand_pull" => {
                        t.word();
                        let src = self.value(&mut t)?;
                        // Same brackets as `expand`: a pull is the same
                        // fan-out with the page moved by the receivers.
                        let pages = t.bracket(self)?;
                        let span = t.span(self)?;
                        if t.word() != Some("from") {
                            eprintln!("libskamandros: expand_pull {src} lacks `from`");
                            return Err(ttStatus::TT_ERROR_PARSE);
                        }
                        let from = t.span(self)?;
                        t.end()?;
                        self.push(Op::ExpandPull {
                            src,
                            pages,
                            span,
                            from,
                        });
                        continue;
                    }
                    "roll" => {
                        t.word();
                        let src = self.value(&mut t)?;
                        let span = t.span(self)?;
                        if t.word() != Some("by") {
                            eprintln!("libskamandros: roll {src} lacks `by`");
                            return Err(ttStatus::TT_ERROR_PARSE);
                        }
                        t.char('[')?;
                        let dx = self.signed_term(&mut t)?;
                        t.comma()?;
                        let dy = self.signed_term(&mut t)?;
                        t.char(']')?;
                        t.end()?;
                        self.push(Op::Roll {
                            src,
                            span,
                            by: [dx, dy],
                        });
                        continue;
                    }
                    "store" => {
                        t.word();
                        let shape = t.shape2()?;
                        let buffer = self.value(&mut t)?;
                        let offset = if t.peek_char() == Some('[') {
                            t.bracket(self)?
                        } else {
                            self.intern_i32(0)
                        };
                        t.eq()?;
                        let src = self.value(&mut t)?;
                        t.end()?;
                        self.push(Op::Store {
                            src,
                            buffer,
                            offset,
                            shape,
                        });
                        continue;
                    }
                    "load" => {
                        t.word();
                        let shape = t.shape2()?;
                        let name = t.name()?;
                        t.eq()?;
                        let buffer = self.value(&mut t)?;
                        let offset = t.bracket(self)?;
                        t.end()?;
                        // A name that is already an accumulator seeds it: the
                        // page lands in the accumulator's own `Dst` rows, which
                        // is how a k-block resumes the total the one before it
                        // packed to L1.
                        let into = match self.symbols.get(&name).copied() {
                            Some(existing)
                                if matches!(self.ops[usize::from(existing)], Op::Acc { .. }) =>
                            {
                                Some(existing)
                            }
                            Some(_) => {
                                eprintln!("libskamandros: load redefines {name:?}");
                                return Err(ttStatus::TT_ERROR_NAME_DUPLICATE);
                            }
                            None => None,
                        };
                        if into.is_none() {
                            let id = self.ops.len();
                            self.define(name, id)?;
                        }
                        self.push(Op::Load {
                            buffer,
                            offset,
                            shape,
                            into,
                        });
                        continue;
                    }
                    "matmul" => {
                        t.word();
                        let acc = self.value(&mut t)?;
                        let a = self.value(&mut t)?;
                        let b = self.value(&mut t)?;
                        t.end()?;
                        // `b_transpose` is the compiler's. The language has no
                        // word for it (`fuse_matmul_transpose` sets it on a
                        // `transpose` read only by a `matmul`), so a parsed
                        // program always has the plain form.
                        self.push(Op::Matmul {
                            acc,
                            a,
                            b,
                            b_transpose: false,
                        });
                        continue;
                    }
                    "sum" => {
                        t.word();
                        let acc = self.value(&mut t)?;
                        let x = self.value(&mut t)?;
                        let s = self.value(&mut t)?;
                        t.end()?;
                        self.push(Op::Sum { acc, x, s });
                        continue;
                    }
                    "max" => {
                        t.word();
                        let acc = self.value(&mut t)?;
                        let x = self.value(&mut t)?;
                        t.skip_space();
                        // A third operand is the program's scaler page; the
                        // two-operand spelling gets the compiler's page of ones.
                        let s = if t.peek_char() == Some('%') {
                            self.value(&mut t)?
                        } else {
                            let dtype = self.value_dtype(x);
                            self.ones_page(dtype)?
                        };
                        t.end()?;
                        self.push(Op::Max { acc, x, s });
                        continue;
                    }
                    // `wait`/`reserve`/`push`/`pop` and the section ends are the
                    // movers' and the sync pass's, not the language's: they are
                    // placed on the CBs the compiler mints, so a program that
                    // wrote them would be describing another program's traffic.
                    // They stay in `Op` (the printer names them in a dump) and
                    // out of the parser.
                    "endloop" => {
                        t.word();
                        t.end()?;
                        self.push(Op::EndLoop);
                        continue;
                    }
                    _ => {}
                }
            }
            // Everything else is a definition: `%name = ...`.
            self.definition(&mut t)?;
        }
        let k = self.take()?;
        k.check()?;
        // The cb hand-offs are the compiler's, not the program's: `sync_cbs`
        // places them after it has split the program into its roles, and a text
        // program that names one has stepped into the machine representation.
        // Refuse it as the caller error it is, at the boundary the caller
        // crossed, rather than letting the pass report an internal bug later.
        if k.ops().any(|(_, op)| {
            matches!(
                *op,
                Op::Wait { .. } | Op::Reserve { .. } | Op::Push { .. } | Op::Pop { .. }
            )
        }) {
            eprintln!("libskamandros: text names a compiler hand-off");
            return Err(ttStatus::TT_ERROR_PROGRAM);
        }
        Ok(k)
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut p = Printer {
            k: self,
            f: f as &mut dyn fmt::Write,
            loop_depth: 0,
        };
        for (id, op) in self.ops() {
            p.op(id, op)?;
        }
        Ok(())
    }
}

/// The state of a parse: the ops in order and the names defined so far.
#[derive(Default)]
struct Parser {
    ops: Vec<Op>,
    names: BTreeMap<OpId, String>,
    symbols: BTreeMap<String, OpId>,
}

impl Parser {
    fn push(&mut self, op: Op) -> OpId {
        let id = OpId(self.ops.len() as u32);
        self.ops.push(op);
        id
    }

    /// The dtype of a value already parsed. [`Kernel::info`] is the same walk
    /// on the finished program; the parser needs it in the middle for the
    /// `max` page it mints, whose dtype is the operand's.
    fn value_dtype(&self, value: OpId) -> DType {
        use Op::*;
        match self.ops[usize::from(value)] {
            Const { dtype, .. }
            | Param { dtype, .. }
            | Variable { dtype }
            | Cb { dtype, .. }
            | Acc { dtype, .. } => dtype,
            Load { buffer, .. } => self.value_dtype(buffer),
            Cast { dtype, .. } | Bitcast { dtype, .. } => dtype,
            Unary { a, .. } => self.value_dtype(a),
            Transpose { src } => self.value_dtype(src),
            AccBinary { acc, .. } => self.value_dtype(acc),
            Binary { op, a, .. } => {
                if op.returns_bool() {
                    DType::Bool
                } else {
                    self.value_dtype(a)
                }
            }
            Select { if_true, .. } => self.value_dtype(if_true),
            Matmul { acc, .. } | Sum { acc, .. } | Max { acc, .. } => self.value_dtype(acc),
            Store { buffer, .. } => self.value_dtype(buffer),
            FillCb { cb, .. } => self.value_dtype(cb),
            Shape(_)
            | Grid { .. }
            | GridCoord { .. }
            | Loop { .. }
            | MathLock
            | MathUnlock
            | PackLock
            | PackUnlock
            | EndLoop
            | EndReader
            | EndCompute
            | Copy { .. }
            | Expand { .. }
            | ExpandPull { .. }
            | Roll { .. }
            | Wait { .. }
            | Reserve { .. }
            | Push { .. }
            | Pop { .. } => INDEX,
        }
    }

    /// The compiler's page of ones for a `max`'s `SrcB`, minted into the
    /// program: a one-page cb of the operand's dtype, a `const` of 1.0, the
    /// `fill` that writes the page, and the `load` a program's `max` reads it
    /// through. Minting it here keeps the page's write and read in the IR, so
    /// [`crate::sync_cbs`] places its `reserve`/`push`/`wait`.
    ///
    /// The page's dtype is the operand's, not the accumulator's: the scaler is
    /// a `Src` operand, and `Src` has only `tf32` and `bf16`.
    fn ones_page(&mut self, dtype: DType) -> Result<OpId, ttStatus> {
        let bits = match dtype {
            DType::F32 | DType::Tf32 => 1.0f32.to_bits(),
            DType::Bf16 => 0x3f80,
            _ => {
                eprintln!("libskamandros: max scaler dtype {dtype:?} is not Src");
                return Err(ttStatus::TT_ERROR_REDUCE_DTYPE);
            }
        };
        let at = self.ops.len();
        self.define(format!("zeros{at}"), at)?;
        let zero = self.push(Op::Const {
            dtype: INDEX,
            bits: 0,
        });
        let at = self.ops.len();
        self.define(format!("ones_cb{at}"), at)?;
        let cb = self.push(Op::Cb {
            dtype,
            page: [32, 32],
            len: 1,
            block: None,
        });
        let at = self.ops.len();
        self.define(format!("ones{at}"), at)?;
        let one = self.push(Op::Const { dtype, bits });
        self.push(Op::FillCb { cb, value: one });
        let at = self.ops.len();
        self.define(format!("ones_at{at}"), at)?;
        Ok(self.push(Op::Load {
            buffer: cb,
            offset: zero,
            shape: [32, 32],
            into: None,
        }))
    }

    fn define(&mut self, name: String, id: usize) -> Result<(), ttStatus> {
        if let Some(&old) = self.symbols.get(&name) {
            // A running accumulator is mutable: `%acc = max %acc %block`
            // overwrites the accumulator in place (tt-metal's running max),
            // so the name is rebound to the new binary value, whose `Dst` is
            // the accumulator's.
            if !matches!(self.ops.get(usize::from(old)), Some(Op::Acc { .. })) {
                eprintln!("libskamandros: {name:?} defined twice");
                return Err(ttStatus::TT_ERROR_NAME_DUPLICATE);
            }
        }
        let id = OpId(id as u32);
        self.names.insert(id, name.clone());
        self.symbols.insert(name, id);
        Ok(())
    }

    /// A literal index, as a const op of the index dtype.
    fn intern_i32(&mut self, value: i32) -> OpId {
        self.push(Op::Const {
            dtype: INDEX,
            bits: value as u32,
        })
    }

    fn term(&mut self, t: &mut Tokens<'_>) -> Result<OpId, ttStatus> {
        if t.peek_char() == Some('%') {
            return t.value(&self.symbols);
        }
        let n = t.number()?;
        Ok(self.intern_i32(n as i32))
    }

    /// A term with an optional leading `-`: a roll's shift is signed.
    fn signed_term(&mut self, t: &mut Tokens<'_>) -> Result<OpId, ttStatus> {
        if t.peek_char() == Some('-') {
            t.at += 1;
            let n = t.number()?;
            let Ok(v) = i32::try_from(n) else {
                eprintln!("libskamandros: signed term {n} > i32");
                return Err(ttStatus::TT_ERROR_PARSE);
            };
            return Ok(self.intern_i32(-v));
        }
        self.term(t)
    }

    /// An optional `cores [span]` on a copy's local side.
    fn cores(&mut self, t: &mut Tokens<'_>) -> Result<Option<Span>, ttStatus> {
        if t.peek_word() != Some("cores") {
            return Ok(None);
        }
        t.word();
        Ok(Some(t.span(self)?))
    }

    fn definition(&mut self, t: &mut Tokens<'_>) -> Result<(), ttStatus> {
        let name = t.name()?;
        t.eq()?;
        let keyword = t.word().ok_or(ttStatus::TT_ERROR_PARSE)?.to_owned();
        let key = keyword.as_str();
        match key {
            "const" => {
                let dtype = t.dtype()?;
                let bits = t.literal(dtype)?;
                t.end()?;
                let id = self.ops.len();
                self.define(name, id)?;
                self.push(Op::Const { dtype, bits });
            }
            "param" | "param_mut" => {
                let mutable = key == "param_mut";
                let dtype = t.dtype()?;
                let scalar = t.peek_char() == Some('0') && t.rest().trim() == "0";
                if scalar {
                    if mutable {
                        let status = ttStatus::TT_ERROR_PARSE;
                        eprintln!(
                            "libskamandros: {status}: a param_mut names a DRAM tensor, and its shape is not `0`"
                        );
                        return Err(status);
                    }
                    t.number()?;
                }
                let shape = if scalar {
                    OpId::NULL
                } else {
                    let mut terms = vec![self.term(t)?];
                    while t.peek_char() == Some(',') {
                        t.comma()?;
                        terms.push(self.term(t)?);
                    }
                    self.push(Op::Shape(terms.into_boxed_slice()))
                };
                t.end()?;
                let id = self.ops.len();
                self.define(name, id)?;
                if scalar {
                    self.push(Op::Variable { dtype });
                } else {
                    self.push(Op::Param {
                        dtype,
                        shape,
                        mutable,
                    });
                }
            }
            "buffer" => {
                let dtype = t.dtype()?;
                let a = t.number()?;
                t.comma()?;
                let b = t.number()?;
                t.end()?;
                let (page, len) = cb_pages([a, b], dtype)?;
                let id = self.ops.len();
                self.define(name, id)?;
                self.push(Op::Cb {
                    dtype,
                    page,
                    len,
                    // Derived from the accesses by `sync_cbs`; never written by
                    // the program.
                    block: None,
                });
            }
            "acc" => {
                let dtype = t.dtype()?;
                let a = t.number()?;
                t.comma()?;
                let b = t.number()?;
                t.end()?;
                let id = self.ops.len();
                self.define(name, id)?;
                self.push(Op::Acc {
                    dtype,
                    shape: [a, b],
                });
            }
            "loop" => {
                let bound = self.term(t)?;
                let unroll = t.peek_word() == Some("unroll");
                if unroll {
                    t.word();
                }
                t.end()?;
                let id = self.ops.len();
                self.define(name, id)?;
                self.push(Op::Loop { bound, unroll });
            }
            "grid" => {
                t.dot()?;
                let axis = match t.word() {
                    Some("x") => 0,
                    Some("y") => 1,
                    other => {
                        eprintln!("libskamandros: grid axis {other:?} is no x/y");
                        return Err(ttStatus::TT_ERROR_GRID_AXIS);
                    }
                };
                t.end()?;
                let id = self.ops.len();
                self.define(name, id)?;
                self.push(Op::GridCoord { axis });
            }
            "cast" | "bitcast" => {
                let src = self.value(t)?;
                if t.word() != Some("to") {
                    eprintln!("libskamandros: {key} {src} lacks `to`");
                    return Err(ttStatus::TT_ERROR_PARSE);
                }
                let dtype = t.dtype()?;
                t.end()?;
                let id = self.ops.len();
                self.define(name, id)?;
                self.push(if key == "cast" {
                    Op::Cast { dtype, src }
                } else {
                    Op::Bitcast { dtype, src }
                });
            }
            "sel" => {
                let cond = t.value(&self.symbols)?;
                let if_true = t.value(&self.symbols)?;
                let if_false = t.value(&self.symbols)?;
                t.end()?;
                let id = self.ops.len();
                self.define(name, id)?;
                self.push(Op::Select {
                    cond,
                    if_true,
                    if_false,
                });
            }
            "transpose" => {
                let src = t.value(&self.symbols)?;
                t.end()?;
                let id = self.ops.len();
                self.define(name, id)?;
                self.push(Op::Transpose { src });
            }
            other => {
                let id = self.ops.len();
                if let Some(op) = UOp::from_name(other) {
                    let a = t.value(&self.symbols)?;
                    t.end()?;
                    self.define(name, id)?;
                    self.push(Op::Unary { op, a });
                } else if let Some(op) = BOp::from_name(other) {
                    // The destination's declaration picks the form: a name
                    // bound to an accumulator is the in-place op with no
                    // result (tt-metal's `binary_max_tile(reg, prev, reg)`),
                    // exactly like the reduce's `max %acc %x %s`.
                    let dest_acc =
                        self.symbols.get(&name).copied().filter(|v| {
                            matches!(self.ops.get(usize::from(*v)), Some(Op::Acc { .. }))
                        });
                    let a = t.value(&self.symbols)?;
                    let b = t.value(&self.symbols)?;
                    t.end()?;
                    if let Some(acc) = dest_acc
                        && matches!(op, BOp::Max | BOp::Min)
                    {
                        if a != acc {
                            eprintln!(
                                "libskamandros: {name:?} = {other} {a} {b}: the destination accumulator must be the first operand"
                            );
                            return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                        }
                        self.push(Op::AccBinary { op, acc, x: b });
                    } else {
                        self.define(name, id)?;
                        self.push(Op::Binary { op, a, b });
                    }
                } else {
                    eprintln!("libskamandros: {other:?} in {name:?} is no op");
                    return Err(ttStatus::TT_ERROR_PARSE);
                }
            }
        }
        Ok(())
    }

    fn take(&mut self) -> Result<Kernel, ttStatus> {
        let mut k = Kernel::default();
        for op in std::mem::take(&mut self.ops) {
            k.push(op);
        }
        k.names = std::mem::take(&mut self.names);
        Ok(k)
    }
}

/// The text form's printer.
struct Printer<'a, 'b> {
    k: &'a Kernel,
    f: &'b mut dyn fmt::Write,
    #[allow(dead_code)]
    loop_depth: usize,
}

impl Printer<'_, '_> {
    fn name(&self, value: OpId) -> String {
        match self.k.names.get(&value) {
            Some(name) => format!("%{name}"),
            None => match *self.k.at(value) {
                // An unnamed constant is written as its own literal, in its own
                // dtype. It used to print `const_i32(..).unwrap_or_default()`,
                // which is `None` for every f32 constant: `%scale` (0.0883),
                // `%eps` (1e-6) and `%zero` (0.0) all printed `0`, so the
                // post-pass IR could not distinguish a wrong f32 constant from
                // a right one (the class C6's `%ones = add %accf %zero` hid
                // in). The declaration already uses this `literal`, so the use
                // and the declaration now agree.
                Op::Const { dtype, bits } => match literal(dtype, bits) {
                    Ok(text) => text,
                    Err(_) => format!("%{value}"),
                },
                _ => format!("%{value}"),
            },
        }
    }

    /// One span, as the text form writes it: `[5..8, ..]`.
    fn span(&self, span: Span) -> String {
        fn axis(p: &Printer<'_, '_>, e: Extent) -> String {
            match e {
                Extent::Whole => "..".to_owned(),
                Extent::At(a) => p.name(a),
                Extent::Range(a, b) => format!("{}..{}", p.name(a), p.name(b)),
            }
        }
        format!("[{}, {}]", axis(self, span.x), axis(self, span.y))
    }

    fn op(&mut self, id: OpId, op: &Op) -> fmt::Result {
        let k = self.k;
        let named = k.names.contains_key(&id);
        match *op {
            Op::Shape(_) => Ok(()),
            Op::Const { dtype, bits } => writeln!(
                self.f,
                "%{} = const {} {}",
                k.names.get(&id).map(String::as_str).unwrap_or("?"),
                dtype.name(),
                match literal(dtype, bits) {
                    Ok(text) => text,
                    Err(_) => return Err(fmt::Error),
                }
            ),
            Op::Param {
                dtype,
                shape,
                mutable,
            } => {
                write!(
                    self.f,
                    "{} = {} {} ",
                    self.name(id),
                    if mutable { "param_mut" } else { "param" },
                    dtype.name()
                )?;
                let terms: Vec<OpId> = match *k.at(shape) {
                    Op::Shape(ref ops) => ops.to_vec(),
                    _ => Vec::new(),
                };
                let text: Vec<String> = terms.iter().map(|t| self.name(*t)).collect();
                writeln!(self.f, "{}", text.join(","))
            }
            Op::Variable { dtype } => {
                writeln!(self.f, "{} = param {} 0", self.name(id), dtype.name())
            }
            Op::Cb {
                dtype, page, len, ..
            } => {
                // The hand-off block is derived, not written: it is not part of
                // the program.
                writeln!(
                    self.f,
                    "{} = buffer {} {},{}",
                    self.name(id),
                    dtype.name(),
                    page[0],
                    page[1] * len
                )
            }
            Op::Acc { dtype, shape } => writeln!(
                self.f,
                "{} = acc {} {},{}",
                self.name(id),
                dtype.name(),
                shape[0],
                shape[1]
            ),
            Op::Grid { x, y } => writeln!(self.f, "grid {},{}", self.name(x), self.name(y)),
            Op::Loop { bound, unroll } => {
                self.loop_depth += 1;
                writeln!(
                    self.f,
                    "{} = loop {}{}",
                    self.name(id),
                    self.name(bound),
                    if unroll { " unroll" } else { "" }
                )
            }
            Op::EndLoop => {
                self.loop_depth = self.loop_depth.saturating_sub(1);
                writeln!(self.f, "endloop")
            }
            Op::EndReader => writeln!(self.f, "endreader"),
            Op::EndCompute => writeln!(self.f, "endcompute"),
            Op::MathLock => writeln!(self.f, "mathlock"),
            Op::MathUnlock => writeln!(self.f, "mathunlock"),
            Op::PackLock => writeln!(self.f, "packlock"),
            Op::PackUnlock => writeln!(self.f, "packunlock"),
            Op::GridCoord { axis } => writeln!(
                self.f,
                "{} = grid.{}",
                self.name(id),
                if axis == 0 { "x" } else { "y" }
            ),
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                shape,
                span,
            } => writeln!(
                self.f,
                "copy {},{} {} [{}]{} = {} [{}]",
                shape[0],
                shape[1],
                self.name(dst),
                self.name(dst_offset),
                // `[.., ..]` is every core, so it is left implicit; any other
                // span is printed because it changes which cores read.
                if span.is_whole() {
                    String::new()
                } else {
                    format!(" cores {}", self.span(span))
                },
                self.name(src),
                self.name(src_offset),
            ),
            Op::Expand {
                src,
                pages,
                span,
                from,
            } => writeln!(
                self.f,
                "expand {} [{}] {} from {}",
                self.name(src),
                self.name(pages),
                self.span(span),
                self.span(from)
            ),
            Op::ExpandPull {
                src,
                pages,
                span,
                from,
            } => writeln!(
                self.f,
                "expand_pull {} [{}] {} from {}",
                self.name(src),
                self.name(pages),
                self.span(span),
                self.span(from)
            ),
            Op::Roll { src, span, by } => writeln!(
                self.f,
                "roll {} {} by [{}, {}]",
                self.name(src),
                self.span(span),
                self.name(by[0]),
                self.name(by[1])
            ),
            Op::Load {
                buffer,
                offset,
                shape,
                into,
            } => writeln!(
                self.f,
                "load {},{} {} = {} [{}]",
                shape[0],
                shape[1],
                // A seed names the accumulator it writes; a fresh load names
                // its own value.
                self.name(into.unwrap_or(id)),
                self.name(buffer),
                self.name(offset)
            ),
            Op::Store {
                src,
                buffer,
                offset,
                shape,
            } => writeln!(
                self.f,
                "store {},{} {} [{}] = {}",
                shape[0],
                shape[1],
                self.name(buffer),
                self.name(offset),
                self.name(src)
            ),
            Op::FillCb { cb, value } => {
                writeln!(self.f, "fill {} = {}", self.name(cb), self.name(value))
            }
            Op::Cast { dtype, src } => writeln!(
                self.f,
                "{} = cast {} {}",
                self.name(id),
                dtype.name(),
                self.name(src)
            ),
            Op::Bitcast { dtype, src } => writeln!(
                self.f,
                "{} = bitcast {} {}",
                self.name(id),
                dtype.name(),
                self.name(src)
            ),
            Op::Unary { op, a } => writeln!(
                self.f,
                "{} = {} {}",
                self.name(id),
                unary_name(op),
                self.name(a)
            ),
            Op::Transpose { src } => {
                writeln!(self.f, "{} = transpose {}", self.name(id), self.name(src))
            }
            Op::Binary { op, a, b } => writeln!(
                self.f,
                "{} = {} {} {}",
                self.name(id),
                binary_name(op),
                self.name(a),
                self.name(b)
            ),
            Op::AccBinary { op, acc, x } => writeln!(
                self.f,
                "{} = {} {} {}",
                self.name(acc),
                binary_name(op),
                self.name(acc),
                self.name(x)
            ),
            Op::Select {
                cond,
                if_true,
                if_false,
            } => writeln!(
                self.f,
                "{} = sel {} {} {}",
                self.name(id),
                self.name(cond),
                self.name(if_true),
                self.name(if_false)
            ),
            Op::Matmul {
                acc,
                a,
                b,
                b_transpose,
                ..
            } => writeln!(
                self.f,
                "{} {} {} {}",
                // The printer names the fused operand; the language does not.
                // `matmulT` is the compiler's (`fuse_matmul_transpose`), and a
                // program that writes it is not parseable.
                if b_transpose { "matmulT" } else { "matmul" },
                self.name(acc),
                self.name(a),
                self.name(b)
            ),
            Op::Sum { acc, x, s } => writeln!(
                self.f,
                "sum {} {} {}",
                self.name(acc),
                self.name(x),
                self.name(s)
            ),
            Op::Max { acc, x, s } => writeln!(
                self.f,
                "max {} {} {}",
                self.name(acc),
                self.name(x),
                self.name(s)
            ),
            Op::Wait { cb, n } => writeln!(self.f, "wait {}{}", self.name(cb), pages(n)),
            Op::Reserve { cb, n } => writeln!(self.f, "reserve {}{}", self.name(cb), pages(n)),
            Op::Push { cb, n } => writeln!(self.f, "push {}{}", self.name(cb), pages(n)),
            Op::Pop { cb, n } => writeln!(self.f, "pop {}{}", self.name(cb), pages(n)),
        }?;
        let _ = named;
        Ok(())
    }
}

/// A hand-off's page count as text: omitted when it is one page, the common
/// case.
fn pages(n: Dim) -> String {
    if n == 1 {
        String::new()
    } else {
        format!(" {n}")
    }
}

fn literal(dtype: DType, bits: u32) -> Result<String, ttStatus> {
    match dtype {
        DType::I32 => Ok((bits as i32).to_string()),
        DType::F32 | DType::Tf32 => {
            let v = f32::from_bits(bits);
            if v.fract() == 0.0 {
                Ok(format!("{v:.1}"))
            } else {
                Ok(format!("{v}"))
            }
        }
        DType::Bf16 => {
            // The 16-bit datum is the f32 it widens to; printing that image
            // truncates back to the same sixteen bits.
            let v = f32::from_bits((bits & 0xffff) << 16);
            if v.fract() == 0.0 {
                Ok(format!("{v:.1}"))
            } else {
                Ok(format!("{v}"))
            }
        }
        DType::Bf8 | DType::Bf4 => Err(crate::status::internal_bug(
            "a packed-page constant reached the printer",
        )),
        DType::Bool => Err(crate::status::internal_bug(
            "a bool constant reached the printer",
        )),
    }
}

fn unary_name(op: UOp) -> &'static str {
    match op {
        UOp::Neg => "neg",
        UOp::Not => "not",
        UOp::BitNot => "bitnot",
        UOp::Exp2 => "exp2",
        UOp::Log2 => "log2",
        UOp::Reciprocal => "reciprocal",
        UOp::Sqrt => "sqrt",
        UOp::Rsqrt => "rsqrt",
        UOp::Sin => "sin",
        UOp::Cos => "cos",
        UOp::Floor => "floor",
        UOp::Trunc => "trunc",
        UOp::Abs => "abs",
    }
}

fn binary_name(op: BOp) -> &'static str {
    match op {
        BOp::Add => "add",
        BOp::Sub => "sub",
        BOp::Mul => "mul",
        BOp::Div => "div",
        BOp::Pow => "pow",
        BOp::Mod => "mod",
        BOp::Cmplt => "cmplt",
        BOp::Cmpgt => "cmpgt",
        BOp::Cmpge => "cmpge",
        BOp::Max => "maximum",
        BOp::Min => "minimum",
        BOp::Or => "or",
        BOp::And => "and",
        BOp::BitXor => "bitxor",
        BOp::BitOr => "bitor",
        BOp::BitAnd => "bitand",
        BOp::BitShiftLeft => "bitshiftleft",
        BOp::BitShiftRight => "bitshiftright",
        BOp::NotEq => "noteq",
        BOp::Eq => "eq",
    }
}

/// One line's tokens, read left to right. The grammar is whitespace-separated
/// words, `%names`, numbers and the punctuation `, = . [ ]`.
struct Tokens<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Tokens<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, at: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.text[self.at..]
    }

    fn skip_space(&mut self) {
        while let Some(c) = self.rest().chars().next() {
            if c.is_whitespace() {
                self.at += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn peek_char(&mut self) -> Option<char> {
        self.skip_space();
        self.rest().chars().next()
    }

    fn peek_word(&mut self) -> Option<&'a str> {
        self.skip_space();
        let rest = self.rest();
        let end = rest
            .find(|c: char| {
                c.is_whitespace() || c == ',' || c == '[' || c == ']' || c == '=' || c == '.'
            })
            .unwrap_or(rest.len());
        if end == 0 { None } else { Some(&rest[..end]) }
    }

    /// One whitespace-delimited token, punctuation included: a literal like
    /// `0.5` has a `.` in it.
    fn token(&mut self) -> Option<&'a str> {
        self.skip_space();
        let rest = self.rest();
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        if end == 0 {
            return None;
        }
        let token = &rest[..end];
        self.at += end;
        Some(token)
    }

    fn word(&mut self) -> Option<&'a str> {
        let word = self.peek_word()?;
        self.at += word.len();
        Some(word)
    }

    fn name(&mut self) -> Result<String, ttStatus> {
        self.skip_space();
        if self.peek_char() != Some('%') {
            eprintln!("libskamandros: no `%` at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        let word = self.word().ok_or(ttStatus::TT_ERROR_PARSE)?;
        Ok(word.to_owned())
    }

    fn value(&mut self, symbols: &BTreeMap<String, OpId>) -> Result<OpId, ttStatus> {
        let name = self.name()?;
        // A refusal has to name its cause: the text is several KiB and a bare
        // status leaves the caller with nothing to fix. This is the only
        // `TT_ERROR_VALUE_UNDEFINED` site in the parser, and it is a *program*
        // error (a name used before it is defined), never a device one.
        let Some(&id) = symbols.get(&name) else {
            eprintln!(
                "libskamandros: value {name:?} is used before it is defined ({} bytes into the program text)",
                self.at
            );
            return Err(ttStatus::TT_ERROR_VALUE_UNDEFINED);
        };
        Ok(id)
    }

    fn number(&mut self) -> Result<u32, ttStatus> {
        self.skip_space();
        let rest = self.rest();
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        if end == 0 {
            eprintln!("libskamandros: no number at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        let n: u32 = rest[..end].parse().map_err(|_| ttStatus::TT_ERROR_PARSE)?;
        self.at += end;
        Ok(n)
    }

    fn comma(&mut self) -> Result<(), ttStatus> {
        self.skip_space();
        if self.peek_char() != Some(',') {
            eprintln!("libskamandros: no comma at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        Ok(())
    }

    fn dot(&mut self) -> Result<(), ttStatus> {
        self.skip_space();
        if self.peek_char() != Some('.') {
            eprintln!("libskamandros: a `.` is missing at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        Ok(())
    }

    fn eq(&mut self) -> Result<(), ttStatus> {
        self.skip_space();
        if self.peek_char() != Some('=') {
            eprintln!("libskamandros: an `=` is missing at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        Ok(())
    }

    fn bracket(&mut self, p: &mut Parser) -> Result<OpId, ttStatus> {
        self.skip_space();
        if self.peek_char() != Some('[') {
            eprintln!("libskamandros: a `[` is missing at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        let value = p.term(self)?;
        self.skip_space();
        if self.peek_char() != Some(']') {
            eprintln!("libskamandros: a `]` is missing at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        Ok(value)
    }

    fn char(&mut self, c: char) -> Result<(), ttStatus> {
        if self.peek_char() != Some(c) {
            eprintln!("libskamandros: no {c:?} at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += c.len_utf8();
        Ok(())
    }

    /// One axis of a core span: `..`, a coordinate, or `a..b`.
    fn extent(&mut self, p: &mut Parser) -> Result<Extent, ttStatus> {
        if self.peek_char() == Some('.') {
            self.dot()?;
            self.dot()?;
            return Ok(Extent::Whole);
        }
        let first = p.term(self)?;
        if self.peek_char() == Some('.') {
            self.dot()?;
            self.dot()?;
            let second = p.term(self)?;
            return Ok(Extent::Range(first, second));
        }
        Ok(Extent::At(first))
    }

    /// `[x, y]`: the cores a collective names.
    fn span(&mut self, p: &mut Parser) -> Result<Span, ttStatus> {
        self.char('[')?;
        let x = self.extent(p)?;
        self.comma()?;
        let y = self.extent(p)?;
        self.char(']')?;
        Ok(Span { x, y })
    }

    fn shape2(&mut self) -> Result<[Dim; 2], ttStatus> {
        let a = self.number()?;
        self.comma()?;
        let b = self.number()?;
        Ok([a, b])
    }

    fn dtype(&mut self) -> Result<DType, ttStatus> {
        match self.word() {
            Some("f32") => Ok(DType::F32),
            Some("bf16") => Ok(DType::Bf16),
            Some("bf8") => Ok(DType::Bf8),
            Some("bf4") => Ok(DType::Bf4),
            // Deprecated spelling: the same variant, not a second dtype.
            Some("bfp8") => Ok(DType::Bf8),
            Some("bfp4") => Ok(DType::Bf4),
            Some("tf32") => Ok(DType::Tf32),
            Some("i32") => Ok(DType::I32),
            Some("bool") => Ok(DType::Bool),
            other => {
                eprintln!(
                    "libskamandros: {other:?} is not a dtype (f32, bf16, bf8, tf32, i32, bool; bfp8 is the deprecated bf8 spelling)"
                );
                Err(ttStatus::TT_ERROR_PARSE)
            }
        }
    }

    fn literal(&mut self, dtype: DType) -> Result<u32, ttStatus> {
        let word = self.token().ok_or(ttStatus::TT_ERROR_PARSE)?;
        match dtype {
            DType::I32 => word
                .parse::<i32>()
                .map(|v| v as u32)
                .map_err(|_| ttStatus::TT_ERROR_PARSE),
            DType::F32 => word
                .parse::<f32>()
                .map(|v| v.to_bits())
                .map_err(|_| ttStatus::TT_ERROR_PARSE),
            // A `tf32` page is `f32` bits in L1; only the `Src` register view
            // is truncated.
            DType::Tf32 => word
                .parse::<f32>()
                .map(|v| v.to_bits())
                .map_err(|_| ttStatus::TT_ERROR_PARSE),
            // zyx's `bf16::from_f32`: the high half of the literal's f32 bits,
            // kept as the bf16 datum itself (the op's own two bytes).
            DType::Bf16 => word
                .parse::<f32>()
                .map(|v| (v.to_bits() >> 16) & 0xffff)
                .map_err(|_| ttStatus::TT_ERROR_PARSE),
            DType::Bf8 | DType::Bf4 => {
                eprintln!(
                    "libskamandros: a {} constant has no scalar form; its scale is shared by a page",
                    dtype.name()
                );
                Err(ttStatus::TT_ERROR_DATAPATH_DTYPE)
            }
            DType::Bool => {
                eprintln!("libskamandros: literal {word:?} is bool");
                Err(ttStatus::TT_ERROR_CONST_BOOL)
            }
        }
    }

    fn end(&mut self) -> Result<(), ttStatus> {
        self.skip_space();
        if self.rest().is_empty() {
            Ok(())
        } else {
            eprintln!("libskamandros: trailing input {:?}", self.rest());
            Err(ttStatus::TT_ERROR_TRAILING_INPUT)
        }
    }
}

#[cfg(test)]
mod expand_pull_tests {
    use super::*;

    /// The pull spelling parses and prints exactly like the push one, with
    /// its own keyword.
    const PROGRAM: &str = "\
%a = buffer bf16 32,32
%five = const i32 5
%seven = const i32 7
%six = const i32 6
%one = const i32 1
%gx = const i32 8
%gy = const i32 8
expand_pull %a [%one] [%five..%seven, ..] from [%six, ..]
grid %gx,%gy
";

    #[test]
    fn expand_pull_round_trips() {
        let k = Kernel::parse(PROGRAM).expect("the pull spelling parses");
        assert_eq!(k.to_string(), PROGRAM, "the text form round-trips");
        let mut pulls = 0;
        for (_, op) in k.ops() {
            if matches!(*op, Op::ExpandPull { .. }) {
                pulls += 1;
            }
        }
        assert_eq!(pulls, 1, "one pull op in the program");
    }

    /// The pick rules are the fan-out's rules: a pull names the same
    /// leaders a push would.
    #[test]
    fn expand_pull_refuses_a_pick_that_fans_nothing() {
        let program = |body: &str| format!("%a = buffer bf16 32,32\n{body}\ngrid 8,8\n");
        assert_eq!(
            Kernel::parse(&program("expand_pull %a [1] [5..7, ..] from [.., ..]")).err(),
            Some(ttStatus::TT_ERROR_EXPAND_PICK),
            "a pick that is `..` everywhere fans nothing"
        );
    }

    /// A two-tile fan-out with the pull spelling compiles through the
    /// whole pipeline: the pairing, hand-offs and lowering treat the
    /// pull as the same page flow with different transport. The page is
    /// consumed by a load (the unpacker's DONE accounting pairs arrivals
    /// with loads); a bare copy-out fan-out is the sibling's pairing
    /// question, not this emitter's, so this body does not ask it.
    #[test]
    fn expand_pull_compiles() {
        const PULL: &str = "\
%nx = const i32 2
%ny = const i32 1
%in = param f32 2048
%out = param f32 2048
%b = buffer f32 32,32
%bo = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
copy 32,32 %b [0] = %in [%t]
expand_pull %b [1] [.., ..] from [0, ..]
load 32,32 %x0 = %b [0]
%neg = neg %x0
store 32,32 %bo [0] = %neg
copy 32,32 %out [%t] = %bo [0]
grid %nx,%ny
";
        let k = Kernel::parse(PULL).expect("the pull body parses");
        crate::compile::compile(&k).expect("the pull body compiles");
    }

    /// The pairing scan sees pull expands: the ksplit fixture with every
    /// push rewritten as a pull still lowers (same page flow, different
    /// transport), and with its first pull deleted it refuses exactly
    /// like the push flavor (the `expanded_cbs` pre-scan covers
    /// `ExpandPull`; without that arm the broken pull body would skip
    /// the check silently).
    #[test]
    fn pull_pairing_covers_pull_expands() {
        let full = include_str!("../programs/ksplit_c2.ir");
        assert!(full.contains("expand %carrier"), "the fixture fans out");
        let pulled = full.replace("expand %carrier", "expand_pull %carrier");
        let k = Kernel::parse(&pulled).expect("the pull fixture parses");
        crate::compile::compile(&k).expect("the intact pull fixture lowers");
        let mut dropped = false;
        let broken: String = pulled
            .lines()
            .filter(|l| {
                if !dropped && l.trim_start().starts_with("expand_pull %carrier") {
                    dropped = true;
                    false
                } else {
                    true
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(dropped, "the fixture must contain a pull to delete");
        let k = Kernel::parse(&broken).expect("the broken pull parses");
        assert!(
            crate::compile::compile(&k).is_err(),
            "seven pulls cannot feed eight loads: the last load has no arrival"
        );
    }
}
