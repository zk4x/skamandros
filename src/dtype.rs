// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The value vocabulary: an element type, a register shape, a reduction
//! direction, and the extents a program names. These are the names every layer
//! of the compiler uses about a value, so they live in one module and not in
//! any of the structures.

use std::collections::BTreeMap;

use crate::kernel::{Kernel, OpId};
use crate::op::Op;
use crate::status::ttStatus;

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
    /// shared 8-bit exponent per sixteen elements followed by 1024 mantissa
    /// bytes (`Bfp8_b`, tt-metal's `DataFormat::Bfp8_b`). The unpacker converts
    /// it to `BF16` (16-bit `Dst`) or `TF32` (32-bit `Dst`) as it writes the
    /// `Src` register, so like `tf32` it is never a lane value, and only a
    /// whole tile has the exponent block its layout needs.
    Bf8,
    /// A 4-bit `Src` operand: the recorded `Bf4` contract
    /// —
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
    /// Bytes of one element.
    pub const fn bytes(self) -> u32 {
        match self {
            DType::F32 | DType::Tf32 | DType::I32 => 4,
            DType::Bf16 | DType::Bool => 2,
            // One mantissa byte. The shared exponent block is per page, not per
            // element: a 32x32 tile is 1024 bytes of mantissas plus 64 bytes of
            // exponents (`Bfp8_b`, `tt_metal/impl/data_format/tile.cpp`'s
            // `tile_hw + aligned_exp_size`).
            // One mantissa byte (bf8) or half of one (bf4): neither is a
            // element width. `tile_bytes` is the page authority.
            DType::Bf8 | DType::Bf4 => 1,
        }
    }

    /// Bytes of one 32x32 tile page.
    ///
    /// A `Bfp8_b` page is not `1024 * bytes()`: its exponents are a separate
    /// block at the front of the page, one shared exponent per sixteen elements.
    /// With four 16x16 faces that is `4 * 16 = 64` exponent bytes, so the page
    /// is 1088 (`tt_metal/api/tt-metalium/tt_backend_api_types.hpp`'s
    /// `tile_size`: `(256 * 4) + (16 * 4)`).
    pub const fn tile_bytes(self) -> u32 {
        match self {
            DType::Bf8 => 1024 + 64,
            // 512 element bytes and **no** exponent section: the forced shared
            // exponent (129) replaces it (`bf4_repack_analysis.md`.6, the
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
            Op::Cast { src, dtype } if tf32_cast_is_alias(k.dtype(src), dtype) => at = src,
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
pub(crate) fn span_operands(span: Span) -> [Option<OpId>; 4] {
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
    /// One element.
    Scalar,
    /// 32 elements in a column.
    Column,
    /// 32 elements in a row.
    Row,
    /// A 32x32 tile.
    Tile,
    /// `m` consecutive rows of a tile page, `m` in `2..32`: `m * 32` elements
    /// that a parameter's face layout gathers as two contiguous face runs
    /// (one per face half of the rows). A single row is [`RegShape::Row`], a
    /// whole page is [`RegShape::Tile`].
    RowRun { m: Dim },
    /// A block of `m` x `n` tiles: tt-metal's `out_subblock_h x
    /// out_subblock_w`, tt-lang's `ttl.block`. The shape is the block's tile
    /// counts, not elements.
    Block { m: Dim, n: Dim },
}

impl RegShape {
    /// Elements in one value of this shape.
    pub const fn elements(self) -> u32 {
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
    /// column one per row, a `1,1` element the whole tile. `32,32` names no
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

/// The binary operations the unified program has, the same set as zyx's `BOp`.
///
/// Comparisons produce a `bool`; `Or`/`And` are logical (bool operands and
/// result); `BitOr`/`BitAnd`/`BitXor`/`BitShiftLeft`/`BitShiftRight`/`Mod` are
/// integer (`i32`); the rest operate on two values of the same dtype.
///
/// A shift moves the two's-complement bit pattern, filling with zeros:
/// `BitShiftRight` is a *logical* shift even on a negative value, unlike
pub(crate) fn is_scalar_immediate(k: &Kernel, value: OpId) -> bool {
    k.shape(value) == RegShape::Scalar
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
    let elements = reg.elements();
    let units = (a * b) / elements;
    // A `Bfp8_b` tile is not four mantissa bytes per element: its page carries a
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
pub(crate) fn cb_pages(shape: [Dim; 2], dtype: DType) -> Result<([Dim; 2], Dim), ttStatus> {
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

pub(crate) fn is_value(k: &Kernel, value: OpId) -> bool {
    match *k.at(value) {
        // A scalar parameter carries its value, so the movers can compute with
        // it, and an accumulator is a `Dst` region the datapath reads like any
        // value (a reduce's result is broadcast back over the tile).
        Op::Param { .. } | Op::Variable { .. } => k.shape(value) == RegShape::Scalar,
        Op::Cb { .. } | Op::Store { .. } | Op::Shape(_) | Op::Grid { .. } => false,
        // Every other op yields a register value (or an accumulator).
        _ => true,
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
pub(crate) fn acc_reg_shape_checked(
    shape: [Dim; 2],
    at: usize,
    dtype: DType,
) -> Result<RegShape, ttStatus> {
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
pub(crate) fn acc_reg_shape(shape: [Dim; 2]) -> RegShape {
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

// ---- the elementwise and unary op sets a value-level op names ----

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
    pub(crate) fn from_name(name: &str) -> Option<BOp> {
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
    pub(crate) fn from_name(name: &str) -> Option<UOp> {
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

pub(crate) fn broadcast_pair(k: &Kernel, op: &Op) -> Option<(OpId, OpId)> {
    let Op::Binary { op, a, b } = *op else {
        return None;
    };
    if !matches!(op, BOp::Add | BOp::Sub | BOp::Mul) {
        return None;
    }
    let (x, y) = (k.dtype(a), k.dtype(b));
    if !matches!(x, DType::F32 | DType::Bf16 | DType::Tf32)
        || !matches!(y, DType::F32 | DType::Bf16 | DType::Tf32)
    {
        return None;
    }
    let (tile, narrow) = match (k.shape(a), k.shape(b)) {
        (RegShape::Tile, RegShape::Row | RegShape::Column | RegShape::Scalar) => (a, b),
        (RegShape::Row | RegShape::Column | RegShape::Scalar, RegShape::Tile) => (b, a),
        _ => return None,
    };
    // A scalar constant (or a scalar launch argument) is the binary lane op's
    // immediate, not a `SrcB` page: `lower` keeps the tile in `Dst` and writes
    // the element into the lane. It is not an FPU broadcast and has no `Src`
    // format to check.
    if is_scalar_immediate(k, narrow) {
        return None;
    }
    Some((tile, narrow))
}
