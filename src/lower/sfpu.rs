// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Elementwise / SFPU lowering: fills, casts, unary, binary, select and in-place reduce.

use super::fpu::*;
use super::*;

pub(super) fn run(k: &mut Kernel, data_base: u32) -> Result<(), ttStatus> {
    let target = k.target;
    let a = analyze(k, data_base, target)?;
    let plan = &a.plan;
    let param = &a.param;
    let alloc = &a.alloc;
    let wide = a.wide;
    let acc_mask = a.acc_mask.clone();
    let storage = |dtype: crate::dtype::DType| {
        if dtype == crate::dtype::DType::Tf32 {
            crate::dtype::DType::F32
        } else if !wide {
            crate::dtype::DType::Bf16
        } else if dtype == crate::dtype::DType::Bf16 {
            crate::dtype::DType::F32
        } else {
            dtype
        }
    };
    let entries = virtual_ops(k);
    let mut m = a.emit_kernel();

    let mut loops: Vec<OpId> = Vec::new();
    for (at, op) in entries.iter() {
        let at = *at;
        let value = at;
        match *op {
            Op::VirtLoop { .. } => {
                loops.push(value);
            }
            Op::VirtEndLoop => {
                loops.pop();
            }
            _ => {}
        }
        let start = m.len();
        'arm: {
            match *op {
                Op::FillCb { cb, value } => {
                    let (dtype, page) = match cb_page_of(k, cb) {
                        Some(pair) => pair,
                        None => {
                            eprintln!("libskamandros: {}: fill cb {cb} is {:?}, not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(cb));
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                    };
                    let bits = match *k.at(value) {
                        Op::Const { bits, dtype: from, .. } if from == dtype => bits,
                        _ => {
                            eprintln!(
                                "libskamandros: {}: fill of cb {cb} from {value}: {:?} is not a const of the page dtype {dtype:?}",
                                ttStatus::TT_ERROR_FILL_VALUE,
                                k.at(value)
                            );
                            return Err(ttStatus::TT_ERROR_FILL_VALUE);
                        }
                    };
                    // The page is one tile: the fill writes every `DstId` row and the
                    // packer drains the whole region into it.
                    let fill = cb_id(plan.cb.get(&cb).copied().ok_or_else(|| {
                        let _ = cb;
                        ttStatus::TT_ERROR_BUFFER_NOT_PLACED
                    })?);
                    let reg = dst_reg(alloc, at)?;
                    // The fill's `reserve`/`push` are placed by `sync_cbs` around
                    // this op, and the `DstId` semaphores by `reg_sync`.
                    m.push(Core::Math, Op::lane_const(LRegId(0), lane_image(dtype, bits)));
                    for row in (0..DST_ROWS).step_by(2) {
                        m.push(Core::Math, Op::sfpstore(LRegId(0), reg, row, storage(dtype)));
                    }
                    m.push(Core::Pack, Op::set_pack_config(dtype, PackMask::None, false));
                    m.push(Core::Pack, Op::SetPackOffset { reg, at: 0 });
                    push_pack_base(&mut m, fill, 0, None)?;
                    m.push(Core::Pack, Op::pack_rows(DST_ROWS, true));
                    let _ = page;
                }
                Op::Cast { src, dtype } if k.shape(value) != RegShape::Scalar => {
                    // `tf32` is a `Src` view of `f32` bits: neither direction
                    // changes the `DstId` element, so there is nothing to emit.
                    if crate::dtype::tf32_cast_is_alias(k.dtype(src), dtype) {
                        break 'arm;
                    }
                    let from = k.dtype(src);
                    let shape = k.shape(src);
                    let rows = sfp_rows(shape, at)?;
                    let s = dst_reg(alloc, owner(k, src))?;
                    let out = dst_reg(alloc, owner(k, value))?;
                    let (la, ld) = alloc.lreg[&owner(k, value)];
                    // The conversion happens in the lane. 16-bit mode stores every
                    // value as a bf16 element, so a `bool` lane *is* `-1.0`/`0.0` there
                    // and an `f32` one is already bf16 precision; 32-bit mode holds
                    // bf16 as the f32 it widens to. Either way the recipe is the
                    // 32-bit lane's, so `cast_lanes` never sees `Bf16`.
                    let lane = |dtype: crate::dtype::DType| {
                        if dtype == crate::dtype::DType::Bf16 {
                            crate::dtype::DType::F32
                        } else {
                            dtype
                        }
                    };
                    for row in rows {
                        m.push(Core::Math, Op::sfpload(la, s, row, storage(from)));
                        for op in cast_lanes(lane(from), lane(dtype), la, ld, LRegId(2))? {
                            m.push(Core::Math, op);
                        }
                        m.push(Core::Math, Op::sfpstore(ld, out, row, storage(dtype)));
                    }
                }
                // A bitcast is resolved, not lowered: every reader reads the source.
                Op::Bitcast { .. } => {}
                Op::Unary { op, a } if k.shape(value) != RegShape::Scalar => {
                    let shape = k.shape(a);
                    let rows = sfp_rows(shape, at)?;
                    let src = dst_reg(alloc, owner(k, a))?;
                    let out = dst_reg(alloc, owner(k, value))?;
                    let (la, ld) = alloc.lreg[&owner(k, value)];
                    let dtype = storage(k.dtype(a));
                    // `exp2` is the one transcendental no IR op spells: its
                    // exponent assembly is `SFPEXEXP`/`SFPSETEXP`, so it is a body
                    // here rather than a line in `src/unfold.rs`.
                    if op == UOp::Exp2 {
                        let mut body = Vec::new();
                        exp2_body(&mut body, src, out, &rows, la, dtype);
                        for op in body {
                            m.push(Core::Math, op);
                        }
                        break 'arm;
                    }
                    if op == UOp::Rsqrt {
                        let mut body = Vec::new();
                        rsqrt_body(&mut body, src, out, &rows, la, dtype)?;
                        for op in body {
                            m.push(Core::Math, op);
                        }
                        break 'arm;
                    }
                    if op == UOp::Log2 {
                        let mut body = Vec::new();
                        log2_body(&mut body, src, out, &rows, la, dtype);
                        for op in body {
                            m.push(Core::Math, op);
                        }
                        break 'arm;
                    }
                    if op == UOp::Sin || op == UOp::Cos {
                        let mut body = Vec::new();
                        sin_cos_body(&mut body, src, out, &rows, la, op == UOp::Cos, dtype)?;
                        for op in body {
                            m.push(Core::Math, op);
                        }
                        break 'arm;
                    }
                    if op == UOp::Reciprocal {
                        // One Newton step per element width: a bf16 value carries
                        // seven mantissa bits, so the quadratic estimate needs one.
                        let steps = usize::from(k.dtype(a) != crate::dtype::DType::Bf16) + 1;
                        let mut body = Vec::new();
                        reciprocal_body(&mut body, src, out, &rows, la, steps, dtype);
                        for op in body {
                            m.push(Core::Math, op);
                        }
                        break 'arm;
                    }
                    let sfp = unary(op, at)?;
                    for row in rows {
                        m.push(Core::Math, Op::sfpload(la, src, row, dtype));
                        m.push(Core::Math, Op::unary_sfp(sfp, la, ld));
                        m.push(Core::Math, Op::sfpstore(ld, out, row, dtype));
                    }
                }
                Op::AccBinary { op, acc, x } => {
                    // tt-metal's `binary_max_tile(reg, prev, reg)` in place: the
                    // accumulator's own `DstId` rows are read, maxed and written
                    // (`compute_common.hpp:255-303`,
                    // `binary_max_min.h:126` → `calculate_binary_max_min`).
                    if k.shape(acc) != k.shape(x) {
                        eprintln!("libskamandros: in-place {op:?} of {acc}:{:?} and {x}:{:?} needs the same shape", k.shape(acc), k.shape(x));
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if !matches!(k.dtype(acc), DType::F32 | DType::Bf16) || !matches!(k.dtype(x), DType::F32 | DType::Bf16) {
                        eprintln!("libskamandros: in-place {op:?} takes f32/bf16 lanes, got {:?}/{:?}", k.dtype(acc), k.dtype(x));
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    let rows = sfp_rows(k.shape(acc), at)?;
                    let out = dst_reg(alloc, owner(k, acc))?;
                    let src = dst_reg(alloc, owner(k, x))?;
                    let (la, ld) = alloc.lreg[&owner(k, acc)];
                    let lb = LRegId(2);
                    let dtype = storage(k.dtype(acc));
                    for row in rows {
                        m.push(Core::Math, Op::sfpload(la, out, row, dtype));
                        m.push(Core::Math, Op::sfpload(lb, src, row, dtype));
                        let mut body = Vec::new();
                        if op == BOp::Max {
                            sfp_max(&mut body, la, lb, ld);
                        } else {
                            sfp_min(&mut body, la, lb, ld);
                        }
                        for op in body {
                            m.push(Core::Math, op);
                        }
                        m.push(Core::Math, Op::sfpstore(ld, out, row, dtype));
                    }
                }
                Op::Binary { op, a, b } if k.shape(value) != RegShape::Scalar => {
                    // A scalar constant operand is a lane immediate, not a tile:
                    // every coefficient and mask `src/unfold.rs` writes is a
                    // literal, and a lane load is two instructions where a filled
                    // tile would be a `DstId` slot and a sweep. Any other scalar
                    // (an index expression) still has no lane and is refused.
                    let ca = scalar_const(k, a);
                    let cb = scalar_const(k, b);
                    // A scalar launch argument has no immediate: it is a page the
                    // reader filled, staged in `DstId`, so it takes the lane path
                    // like any other scalar operand -- every row reads the same
                    // `DstId` element, which is the broadcast. A staged computed scalar
                    // is staged per trip instead of once, but reads the same way.
                    let ra = plan.scalar_page.contains_key(&a) || plan.staged_scalar.contains_key(&a);
                    let rb = plan.scalar_page.contains_key(&b) || plan.staged_scalar.contains_key(&b);
                    if k.shape(a) != k.shape(b)
                        && !(k.shape(a) == RegShape::Scalar && (ca.is_some() || ra))
                        && !(k.shape(b) == RegShape::Scalar && (cb.is_some() || rb))
                    {
                        // A broadcast is an FPU op, and the FPU's `Src` path takes
                        // `f32` and `bf16` only. Anything else (`i32`, `bool`) needs
                        // the SFPU route, which is not lowered: say so rather than
                        // report the FPU form as merely pending.
                        if !matches!(k.dtype(a), DType::F32 | DType::Tf32 | DType::Bf16) || !matches!(k.dtype(b), DType::F32 | DType::Tf32 | DType::Bf16) {
                            let _ = (k.dtype(a), k.dtype(b));
                            eprintln!(
                                "libskamandros: {}: binary {op:?} of {a}:{:?} and {b}:{:?} needs an FPU broadcast, which takes f32/bf16 only",
                                ttStatus::TT_TODO_BROADCAST_SFPU,
                                k.dtype(a),
                                k.dtype(b)
                            );
                            return Err(ttStatus::TT_TODO_BROADCAST_SFPU);
                        }
                        // The FPU's `ELWADD`/`ELWSUB`/`ELWMUL` broadcast `SrcB`:
                        // one operand is the tile, the other its row, column or
                        // scalar. Both come from pages, so each is a `load`'s page
                        // or the compiler's staged one.
                        if !matches!(op, BOp::Add | BOp::Sub | BOp::Mul) {
                            let _ = (op, k.shape(a), k.shape(b));
                            eprintln!(
                                "libskamandros: {}: binary {op:?} between {:?} and {:?} operands: only add/sub/mul have a SrcB broadcast",
                                ttStatus::TT_TODO_BROADCAST,
                                k.shape(a),
                                k.shape(b)
                            );
                            return Err(ttStatus::TT_TODO_BROADCAST);
                        }
                        let (tile, narrow) = match (k.shape(a), k.shape(b)) {
                            (RegShape::Tile, _) => (a, b),
                            (_, RegShape::Tile) => (b, a),
                            _ => {
                                let _ = (k.shape(a), k.shape(b));
                                eprintln!(
                                    "libskamandros: {}: binary {op:?} between {:?} and {:?} operands: neither is a tile to broadcast from",
                                    ttStatus::TT_TODO_BROADCAST,
                                    k.shape(a),
                                    k.shape(b)
                                );
                                return Err(ttStatus::TT_TODO_BROADCAST);
                            }
                        };
                        // The instruction is `SrcA op SrcB` and the tile is the
                        // one that can be `SrcA`, so a difference with the narrow
                        // value on the left has no lowering.
                        if op == BOp::Sub && tile != a {
                            let _ = (a, b);
                            eprintln!(
                                "libskamandros: {}: sub {a} - {b}: the narrow operand is on the left, but the instruction is SrcA - SrcB with the tile in SrcA",
                                ttStatus::TT_TODO_BROADCAST
                            );
                            return Err(ttStatus::TT_TODO_BROADCAST);
                        }
                        let bcast = match k.shape(narrow) {
                            RegShape::Row => Bcast::Row,
                            RegShape::Column => Bcast::Col,
                            RegShape::Scalar => Bcast::Scalar,
                            // `broadcast_pair` admits only one row/column/scalar
                            // against a tile; a run is a copy unit with no Src page.
                            RegShape::RowRun { .. } => {
                                let _ = at;
                                eprintln!("libskamandros: {}: a broadcast with a row-run operand has no Src page", ttStatus::TT_TODO_ACCESS_SHAPE);
                                return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                            }
                            RegShape::Tile | RegShape::Block { .. } => {
                                return Err(crate::status::internal_bug("lower: a broadcast with two tile operands"));
                            }
                        };
                        let target = m.target;
                        fpu_broadcast(&mut m, k, plan, alloc, &acc_mask, param, &loops, value, op, tile, narrow, bcast, at, target)?;
                        // A page whose last reader this broadcast was is released
                        // here; `continue` skips the common block below.
                        break 'arm;
                    }
                    let shape = if k.shape(a) == RegShape::Scalar { k.shape(b) } else { k.shape(a) };
                    let dtype = match k.dtype(a) {
                        // bf16 runs the same lane ops as f32: in 16-bit mode the
                        // SFPU widens on load and the store truncates, so each op
                        // lands at bf16 precision; in 32-bit mode the value is the
                        // f32 it widens to and the packer rounds at the buffer.
                        crate::dtype::DType::F32 | crate::dtype::DType::Bf16 => storage(k.dtype(a)),
                        // The bit and shift ops are raw 32-bit words, and the
                        // comparisons order sign-magnitude, which an `i32` lane is
                        // only where its element is non-negative (the integer-
                        // comparison gap (`TODO.md` records). The unfold's
                        // `!= 0` tests a masked 0/1, so that is exact.
                        crate::dtype::DType::I32
                            if matches!(
                                op,
                                BOp::Add
                                | BOp::Sub
                                | BOp::BitAnd
                                | BOp::BitOr
                                | BOp::BitXor
                                | BOp::BitShiftLeft
                                | BOp::BitShiftRight
                                | BOp::Mod
                                // `SFPMUL` is a float multiply; an `i32` product
                                // is `mul_int32`'s 24-bit decomposition
                                // (`ckernel_sfpu_mul_int32.h`), spelled below.
                                | BOp::Mul
                                | BOp::Cmplt
                                | BOp::Cmpgt
                                | BOp::Cmpge
                                | BOp::Eq
                                | BOp::NotEq
                            ) =>
                        {
                            crate::dtype::DType::I32
                        }
                        // A bool lane is `-1`/`0`, so the bitwise and/or *is* the
                        // logical one (this is what zyx's `tt_sfp_integer` does for
                        // `BOp::And`/`Or` too).
                        crate::dtype::DType::Bool if matches!(op, BOp::And | BOp::Or) => crate::dtype::DType::Bool,
                        other => {
                            let _ = (op, other);
                            eprintln!("libskamandros: {}: binary {op:?} on {other:?} has no lane dtype", ttStatus::TT_TODO_BINARY_DTYPE);
                            return Err(ttStatus::TT_TODO_BINARY_DTYPE);
                        }
                    };
                    let rows = sfp_rows(shape, at)?;
                    let out = dst_reg(alloc, owner(k, value))?;
                    let (la, ld) = alloc.lreg[&owner(k, value)];
                    let lb = LRegId(2);
                    // A comparison writes `-1`/`0` lanes, so its result is stored in
                    // the integer format; everything else keeps the operands'.
                    let out_dtype = if matches!(op, BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq) {
                        storage(crate::dtype::DType::Bool)
                    } else {
                        dtype
                    };
                    // `mod` on `i32` is an exact integer remainder, not a float
                    // shortcut: it is tt-metal's `fmod_int32`, whose body `mod_body`
                    // spells out instruction by instruction. It keeps its operands
                    // in lanes 0 and 1 and leaves the result in lane 3, so the
                    // constant hoisting below does not apply: both operands are
                    // loaded per row. A staged scalar's only valid row is row 0
                    // (see `stage_computed_scalar`), so its per-row load reads row
                    // 0 while a `DstId`-homed operand reads its own row.
                    let staged_a = plan.staged_scalar.contains_key(&a);
                    let staged_b = plan.staged_scalar.contains_key(&b);
                    if op == BOp::Mod {
                        for &row in &rows {
                            match ca {
                                Some(bits) => m.push(Core::Math, Op::lane_const(LRegId(0), bits)),
                                None => m.push(Core::Math, Op::sfpload(LRegId(0), dst_reg(alloc, owner(k, a))?, if staged_a { 0 } else { row }, dtype)),
                            }
                            match cb {
                                Some(bits) => m.push(Core::Math, Op::lane_const(LRegId(1), bits)),
                                None => m.push(Core::Math, Op::sfpload(LRegId(1), dst_reg(alloc, owner(k, b))?, if staged_b { 0 } else { row }, dtype)),
                            }
                            let mut body = Vec::new();
                            mod_body(&mut body, m.target);
                            for op in body {
                                m.push(Core::Math, op);
                            }
                            m.push(Core::Math, Op::sfpstore(LRegId(3), out, row, out_dtype));
                        }
                        break 'arm;
                    }
                    // `i32` multiply: tt-metal's `mul_int32`
                    // (`ckernel_sfpu_mul_int32.h`, the `DISABLE_SFPLOADMACRO`
                    // arm), whose comment gives the decomposition: the low and
                    // high 23-bit products plus the two cross terms with the
                    // operands' `>> 23`, assembled at bit 23.
                    if op == BOp::Mul && k.dtype(a) == crate::dtype::DType::I32 {
                        for &row in &rows {
                            match ca {
                                Some(bits) => m.push(Core::Math, Op::lane_const(LRegId(0), bits)),
                                None => m.push(Core::Math, Op::sfpload(LRegId(0), dst_reg(alloc, owner(k, a))?, if staged_a { 0 } else { row }, dtype)),
                            }
                            match cb {
                                Some(bits) => m.push(Core::Math, Op::lane_const(LRegId(2), bits)),
                                None => m.push(Core::Math, Op::sfpload(LRegId(2), dst_reg(alloc, owner(k, b))?, if staged_b { 0 } else { row }, dtype)),
                            }
                            let mut body = Vec::new();
                            mul_int_body(&mut body);
                            for op in body {
                                m.push(Core::Math, op);
                            }
                            m.push(Core::Math, Op::sfpstore(LRegId(4), out, row, out_dtype));
                        }
                        break 'arm;
                    }
                    // The constant lanes live for the whole sweep, so they are set
                    // once, before the first row. The one exception is a right
                    // shift's amount: its encoding negates the amount in its own
                    // lane (there is no other way to ask `SFPSHFT` for the other
                    // direction), so a constant amount is re-loaded per row. A
                    // staged scalar's only valid row is row 0: a non-shift use
                    // hoists its load with the constants (the lane bodies keep
                    // their operand lanes, as the constant hoist already assumes),
                    // while a shift amount is re-loaded per row from row 0 like a
                    // constant, because the encoding would otherwise negate the
                    // hoisted lane on the first row.
                    let reload_amount = matches!(op, BOp::BitShiftRight);
                    if let Some(bits) = ca {
                        m.push(Core::Math, Op::LaneConst { lreg: la, bits });
                    }
                    if staged_a {
                        m.push(Core::Math, Op::sfpload(la, dst_reg(alloc, owner(k, a))?, 0, dtype));
                    }
                    if let Some(bits) = cb
                        && !reload_amount
                    {
                        m.push(Core::Math, Op::LaneConst { lreg: lb, bits });
                    }
                    if staged_b && !reload_amount {
                        m.push(Core::Math, Op::sfpload(lb, dst_reg(alloc, owner(k, b))?, 0, dtype));
                    }
                    for row in rows {
                        if ca.is_none() && !staged_a {
                            m.push(Core::Math, Op::sfpload(la, dst_reg(alloc, owner(k, a))?, row, dtype));
                        }
                        if cb.is_none() && (!staged_b || reload_amount) {
                            m.push(Core::Math, Op::sfpload(lb, dst_reg(alloc, owner(k, b))?, if staged_b { 0 } else { row }, dtype));
                        } else if reload_amount {
                            m.push(
                                Core::Math,
                                Op::lane_const(
                                    lb,
                                    match cb {
                                        Some(bits) => bits,
                                        None => {
                                            return Err(crate::status::internal_bug("lower: a re-loaded shift amount is not a constant"));
                                        }
                                    },
                                ),
                            );
                        }
                        match op {
                            BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge => {
                                let mut cmp = Vec::new();
                                match op {
                                    BOp::Cmplt => sfp_lt(&mut cmp, la, lb, ld),
                                    BOp::Cmpgt => sfp_gt(&mut cmp, la, lb, ld),
                                    _ => sfp_ge(&mut cmp, la, lb, ld),
                                }
                                for op in cmp {
                                    m.push(Core::Math, op);
                                }
                            }
                            // `a == b` is `!(a > b || a < b)`, two of the ordered
                            // tests this compiler already has, combined as
                            // sign-magnitude `-1`/`0` lanes. This is zyx's
                            // `tt_sfp_compare` shape without its NaN and `-0`
                            // specials, which the ordered tests do not carry either.
                            BOp::Eq | BOp::NotEq => {
                                let mut cmp = Vec::new();
                                sfp_gt(&mut cmp, la, lb, LRegId(3));
                                sfp_lt(&mut cmp, la, lb, LRegId(4));
                                for op in cmp {
                                    m.push(Core::Math, op);
                                }
                                m.push(Core::Math, Op::binary_sfp(BinarySfpOp::BitOr, LRegId(3), LRegId(4), ld));
                                if matches!(op, BOp::Eq) {
                                    m.push(Core::Math, Op::unary_sfp(UnarySfpOp::BitNot, ld, ld));
                                }
                            }
                            BOp::Max | BOp::Min => {
                                let mut m_ops = Vec::new();
                                if matches!(op, BOp::Max) {
                                    sfp_max(&mut m_ops, la, lb, ld);
                                } else {
                                    sfp_min(&mut m_ops, la, lb, ld);
                                }
                                for op in m_ops {
                                    m.push(Core::Math, op);
                                }
                            }
                            _ => m.push(
                                Core::Math,
                                Op::BinarySfp {
                                    // An `i32` lane is a raw 32-bit word, so its add and
                                    // subtract are the integer instruction rather than
                                    // `SFPMAD`'s float ones.
                                    op: if k.dtype(a) == crate::dtype::DType::I32 {
                                        match op {
                                            BOp::Add => BinarySfpOp::IAdd,
                                            BOp::Sub => BinarySfpOp::ISub,
                                            other => binary(other, at)?,
                                        }
                                    } else {
                                        binary(op, at)?
                                    },
                                    a: la,
                                    b: lb,
                                    d: ld,
                                },
                            ),
                        }
                        m.push(Core::Math, Op::sfpstore(ld, out, row, out_dtype));
                    }
                }
                // `%y = transpose %x`: tt-metal's `transpose_dest_32b<true>`. The
                // tile is first moved into the destination `DstId` slot (the transpose
                // works in place), then the math thread runs tt-metal's hi/lo
                // half sequence: each 16-bit half is moved from `DstId` into `SrcB`,
                // transposed there by `TRNSPSRCB`, and written back into its
                // transposed face. The SrcA format/FP32 switches are the ones
                // tt-metal uses to keep the two halves apart (Blackhole issue #449).
                Op::Select { cond, if_true, if_false } if k.shape(value) != RegShape::Scalar => {
                    let shape = k.shape(if_true);
                    let rows = sfp_rows(shape, at)?;
                    let sc = dst_reg(alloc, owner(k, cond))?;
                    let st = dst_reg(alloc, owner(k, if_true))?;
                    let sf = dst_reg(alloc, owner(k, if_false))?;
                    let out = dst_reg(alloc, owner(k, value))?;
                    let ld = alloc.lreg[&owner(k, value)].1;
                    let lc = LRegId(3);
                    let lt = LRegId(0);
                    let lf = LRegId(2);
                    if k.dtype(cond) != crate::dtype::DType::Bool {
                        let _ = at;
                        eprintln!(
                            "libskamandros: {}: select {value} has condition {cond} of {:?}, not bool",
                            ttStatus::TT_ERROR_CONDITION_NOT_BOOL,
                            k.dtype(cond)
                        );
                        return Err(ttStatus::TT_ERROR_CONDITION_NOT_BOOL);
                    }
                    for row in rows {
                        m.push(Core::Math, Op::sfpload(lc, sc, row, storage(crate::dtype::DType::Bool)));
                        m.push(Core::Math, Op::sfpload(lt, st, row, storage(k.dtype(if_true))));
                        m.push(Core::Math, Op::sfpload(lf, sf, row, storage(k.dtype(if_false))));
                        let mut pick = Vec::new();
                        sfp_select(&mut pick, lc, lt, lf, ld);
                        for op in pick {
                            m.push(Core::Math, op);
                        }
                        m.push(Core::Math, Op::sfpstore(ld, out, row, storage(k.dtype(value))));
                    }
                }
                // `sum row` is the Matrix Unit's `x @ scaler`: tt-metal's
                // `ReduceDim::ROW` with `PoolType::SUM` is a matmul against the
                // scaler's column of ones, not a pool instruction, so it shares
                // this sequence.
                _ => {}
            }
            break 'arm;
        }
        for (core, op) in m.drain_from(start) {
            k.attach_after_virtual(at, core, op);
        }
    }
    Ok(())
}

/// The cb's page count as a number the error messages can print.
pub(super) fn at_len(len: Dim) -> Dim {
    len
}

/// `SFPGT`'s `SET_VD`: write `-1`/`0` into the `VD` lane instead of the flags.
const SFPSET_VD: u32 = 8;
/// `SFPGT`'s `SET_CC`: set the lane flags.
const SFPSET_CC: u32 = 1;
/// `SFPENCC` takes the mask from `VW`: `first` 3 enables it (bit 0), 2 resets
/// every lane's flag (bit 1), and `mod1` 10 is the form the SFPU bodies use.
const SFPENCC_ON: Op = Op::sfp_encc(3, 0, 10);
const SFPENCC_OFF: Op = Op::sfp_encc(2, 0, 10);

/// `d = a < b` as `-1`/`0` lanes. `SFPGT` compares its `VD` lane against `VC`
/// and writes the result into `VD`, so the right-hand value moves into the
/// destination first.
///
/// On Quasar the value-writing form has no encoding the simulator implements
/// (`tensix_sfpgt: instr_mod1=8`), so the encoder expands it into the flag
/// sequence (`encode::quasar_math_op`); the lowering stays the same for both
/// chips.
pub(super) fn sfp_lt(role: &mut Vec<Op>, a: LRegId, b: LRegId, d: LRegId) {
    role.push(Op::SfpMov { a: b, d });
    role.push(Op::sfp_gt(SFPSET_VD, true, a, d));
}

/// `d = a > b`, in the same shape.
pub(super) fn sfp_gt(role: &mut Vec<Op>, a: LRegId, b: LRegId, d: LRegId) {
    role.push(Op::SfpMov { a, d });
    role.push(Op::sfp_gt(SFPSET_VD, true, b, d));
}

/// `d = a >= b`: the inverse of `<`, which `SFPLE` has as one instruction.
pub(super) fn sfp_ge(role: &mut Vec<Op>, a: LRegId, b: LRegId, d: LRegId) {
    role.push(Op::SfpMov { a: b, d });
    role.push(Op::sfp_le(SFPSET_VD, true, a, d));
}

/// `d = a < b` as an *integer* compare (two's-complement lanes). The float
/// form above orders Blackhole's sign-magnitude lanes correctly, but on
/// Quasar a negative i32 lane is a NaN float bit pattern, so the float
/// compare never fires — `mod_body`'s clamp on Quasar needs this form.
pub(super) fn sfp_lt_int(role: &mut Vec<Op>, a: LRegId, b: LRegId, d: LRegId) {
    role.push(Op::SfpMov { a: b, d });
    role.push(Op::sfp_gt(SFPSET_VD, false, a, d));
}

/// `d = a >= b` as an integer compare, the `sfp_ge` counterpart.
pub(super) fn sfp_ge_int(role: &mut Vec<Op>, a: LRegId, b: LRegId, d: LRegId) {
    role.push(Op::SfpMov { a: b, d });
    role.push(Op::sfp_le(SFPSET_VD, false, a, d));
}

/// `d = cond != 0 ? t: f`, lanewise. `d = f` first, then the lane flags from
/// the condition (a lane bool is `-1`/`0`, and `SFPGT` against the zero lane
/// turns `-1` into a set flag), then `d = t` only where the flag is set.
pub(super) fn sfp_select(role: &mut Vec<Op>, cond: LRegId, t: LRegId, f: LRegId, d: LRegId) {
    role.push(Op::SfpMov { a: f, d });
    role.push(SFPENCC_ON);
    role.push(Op::SfpGt {
        mod1: SFPSET_CC,
        // A bool lane is `-1`/`0`, and this test is on its bits.
        fp32: false,
        vc: cond,
        vd: LRegId(tt_isa::arch::blackhole::sfpu::LREG_ZERO as u16),
    });
    role.push(Op::SfpMov { a: t, d });
    role.push(SFPENCC_OFF);
}

/// `d = a > b ? a: b`. With the flags set to `a > b`, the destination takes
/// `b` everywhere and `a` where the flag holds.
pub(super) fn sfp_max(role: &mut Vec<Op>, a: LRegId, b: LRegId, d: LRegId) {
    role.push(Op::SfpMov { a: b, d });
    role.push(SFPENCC_ON);
    role.push(Op::sfp_gt(SFPSET_CC, true, b, a));
    role.push(Op::SfpMov { a, d });
    role.push(SFPENCC_OFF);
}

/// `d = a < b ? a: b`, the mirror: the destination takes `b` everywhere and
/// `a` where `b > a`, i.e. where `a` is the smaller.
pub(super) fn sfp_min(role: &mut Vec<Op>, a: LRegId, b: LRegId, d: LRegId) {
    role.push(Op::SfpMov { a: b, d });
    role.push(SFPENCC_ON);
    role.push(Op::sfp_gt(SFPSET_CC, true, a, b));
    role.push(Op::SfpMov { a, d });
    role.push(SFPENCC_OFF);
}

/// The RISC-V form of an index arithmetic op; a comparison or `pow` is not
/// one.
pub(super) fn int_op(op: BOp) -> Option<IOp> {
    Some(match op {
        BOp::Add => IOp::Add,
        BOp::Sub => IOp::Sub,
        BOp::Mul => IOp::Mul,
        BOp::Div => IOp::Div,
        BOp::Mod => IOp::Rem,
        BOp::BitAnd => IOp::And,
        BOp::BitOr => IOp::Or,
        BOp::BitXor => IOp::Xor,
        BOp::BitShiftLeft => IOp::Sll,
        BOp::BitShiftRight => IOp::Srl,
        BOp::Max => IOp::Max,
        BOp::Min => IOp::Min,
        _ => return None,
    })
}

/// The bits a scalar constant operand carries, if `v` is one: `lower` puts
/// them in a lane instead of reading a `DstId` tile, which is what lets the
/// unfold write its coefficients and masks as ordinary `const` values.
/// The lane image of a constant's bits: a `bf16` constant is its sixteen-bit
/// element (zyx's `Constant::BF16([u8; 2])`), and a lane holds the f32 it widens
/// to, the high half of that word.
pub(super) fn lane_image(dtype: crate::dtype::DType, bits: u32) -> u32 {
    match dtype {
        crate::dtype::DType::Bf16 => (bits & 0xffff) << 16,
        _ => bits,
    }
}

/// `bits` is `from`'s lane image; the same value as `to`'s, when a lane
/// immediate can carry the conversion.
pub(super) fn convert_image(from: crate::dtype::DType, to: crate::dtype::DType, bits: u32) -> Option<u32> {
    match (from, to) {
        (a, b) if a == b => Some(bits),
        // A bf16 element is already the f32 image (it widened to reach the lane).
        (crate::dtype::DType::Bf16, crate::dtype::DType::F32) => Some(bits),
        // zyx's `bf16::from_f32`: `(x.to_bits >> 16) as u16`, widened back.
        (crate::dtype::DType::F32, crate::dtype::DType::Bf16) => Some((bits >> 16) << 16),
        _ => None,
    }
}

pub(super) fn scalar_const(k: &Kernel, v: crate::kernel::OpId) -> Option<u32> {
    match *k.op(v)? {
        Op::Const { dtype, bits } => Some(lane_image(dtype, bits)),
        // A `cast` of a constant is the conversion it names, so both spellings
        // reach the same immediate: `const bf16 0.3`, and `const f32 0.3`
        // followed by `cast ... to bf16`.
        Op::Cast { src, dtype } => {
            let from = k.dtype(src);
            scalar_const(k, src).and_then(|bits| convert_image(from, dtype, bits))
        }
        _ => None,
    }
}

/// One Horner chain: `acc = init`, then per coefficient `acc = acc * x + c`,
/// with the product in `prod` and each coefficient loaded into `coeff`.
pub(super) fn lane_horner(role: &mut Vec<Op>, acc: LRegId, x: LRegId, prod: LRegId, coeff: LRegId, init: u32, coeffs: impl IntoIterator<Item = u32>) {
    role.push(Op::lane_const(acc, init));
    for c in coeffs {
        role.push(Op::binary_sfp(BinarySfpOp::Mul, acc, x, prod));
        role.push(Op::lane_const(coeff, c));
        role.push(Op::binary_sfp(BinarySfpOp::Add, prod, coeff, acc));
    }
}

/// `d = a op const(bits)`, the constant loaded into `tmp` first.
pub(super) fn const_bin(role: &mut Vec<Op>, op: BinarySfpOp, a: LRegId, bits: u32, tmp: LRegId, d: LRegId) {
    role.push(Op::lane_const(tmp, bits));
    role.push(Op::binary_sfp(op, a, tmp, d));
}

/// `SFPENCC` mask-on, then `SFPSETCC test` on `lane` (the exp2 body's guard pairs).
pub(super) fn encc_setcc(role: &mut Vec<Op>, test: u32, lane: LRegId) {
    role.push(Op::sfp_encc(3, 0, 10));
    role.push(Op::sfp_setcc(test, lane));
}

/// The `(dtype, page)` a buffer id names, when it names a circular buffer.
pub(super) fn cb_page_of(k: &Kernel, buffer: OpId) -> Option<(DType, [crate::dtype::Dim; 2])> {
    match *k.at(buffer) {
        Op::CbId { dtype, page, .. } => Some((dtype, page)),
        _ => None,
    }
}

/// `2^x` for one tile of `DstId` rows, in lane registers.
///
/// tt-metal's `ckernel_sfpu_exp2.h` with zyx's polynomial: `x = n + f` by the
/// `1.5 * 2^23` rounding trick, `2^f` by the `exp(f ln 2)` Horner chain, and
/// the exponent assembled by `SFPEXEXP`/`SFPSETEXP` — `n` is added to the
/// exponent field, which is the step no IR op spells.
///
/// Lanes: `la` holds the input, 2 the rounding constant, 3 a temporary, 4 the
/// fractional part and then the polynomial, 5 the product (and the result), 6
/// `-bits(1.5 * 2^23)` for the integer subtraction that produces `n`, 7 the
/// coefficient of the moment. Constants are re-loaded per row, which is what
/// the allocator pass will fold.
pub(super) fn exp2_body(role: &mut Vec<Op>, src: DstId, out: DstId, rows: &[u32], la: LRegId, dtype: crate::dtype::DType) {
    const C231: u32 = 0x4B40_0000; // 1.5 * 2^23, exact
    const NEG_C231: u32 = 0xB4C0_0000; // the same bits, two's complement negated
    // `SFPENCC`'s mask-on mode and the three `SFPSETCC` tests the body uses.
    const MASK_ON: u32 = 10;
    const SETCC_LT0: u32 = 0;
    const SETCC_NE0: u32 = 2;
    const SETCC_GTE0: u32 = 4;
    const NEG_ONE: u32 = 0xbf80_0000;
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    // `n = bits(x + c231) - bits(c231)`: the integer subtraction tt-metal's
    // `_sfpu_round_to_nearest_int32_` does, and the exponent it adds.
    role.push(Op::lane_const(LRegId(2), C231));
    role.push(Op::lane_const(LRegId(6), NEG_C231));
    for &row in rows {
        role.push(Op::sfpload(la, src, row, dtype));
        // tmp = x + c231, nf = tmp - c231, f = x - nf.
        role.push(Op::binary_sfp(BinarySfpOp::Add, la, LRegId(2), LRegId(3)));
        role.push(Op::binary_sfp(BinarySfpOp::Sub, LRegId(3), LRegId(2), LRegId(4)));
        role.push(Op::binary_sfp(BinarySfpOp::Sub, la, LRegId(4), LRegId(5)));
        // n = bits(tmp) - bits(c231), as a two's complement integer.
        role.push(Op::binary_sfp(BinarySfpOp::IAdd, LRegId(3), LRegId(6), la));
        // The underflow predicate, carried in lane 6 (free once `n` is formed)
        // until the result is ready: `nf + 126 < 0`, i.e. the result's true
        // exponent is below the smallest normal. The exponent lane itself is an
        // integer, so the test is made on the integer part as a float.
        role.push(Op::lane_const(LRegId(6), 0));
        const_bin(role, BinarySfpOp::Add, LRegId(4), 126.0f32.to_bits(), LRegId(7), LRegId(7));
        encc_setcc(role, SETCC_LT0, LRegId(7));
        role.push(Op::lane_const(LRegId(6), NEG_ONE));
        role.push(Op::sfp_encc(2, 0, MASK_ON));
        // The overflow predicate shares that lane: `nf - 128 >= 0` marks the
        // lanes whose true exponent is at or above 255, where the result is
        // `+inf`. The two masks are disjoint, so the lane carries `-1` for
        // underflow, `+1` for overflow and `0` otherwise. tt-metal's
        // `_sfpu_exp2_fp32_accurate_` leaves those lanes at its `r * inf`
        // seed; without the guard `Setexp` wraps the 8-bit exponent field, so
        // `2^246` comes back `2^-10` and `silu(-170)` returns `-170`, not `-0`.
        const_bin(role, BinarySfpOp::Add, LRegId(4), (-128.0f32).to_bits(), LRegId(7), LRegId(7));
        encc_setcc(role, SETCC_GTE0, LRegId(7));
        role.push(Op::lane_const(LRegId(6), 1.0f32.to_bits()));
        role.push(Op::sfp_encc(2, 0, MASK_ON));
        // s = f ln 2, then the Horner chain into lane 4.
        const_bin(role, BinarySfpOp::Mul, LRegId(5), std::f32::consts::LN_2.to_bits(), LRegId(7), LRegId(3));
        lane_horner(
            role,
            LRegId(4),
            LRegId(3),
            LRegId(5),
            LRegId(7),
            (1.0f32 / 5040.0).to_bits(),
            [1.0f32 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0].into_iter().map(|c| c.to_bits()),
        );
        // The result's exponent is the polynomial's plus n.
        role.push(Op::sfp_exexp(1, LRegId(4), LRegId(3)));
        role.push(Op::binary_sfp(BinarySfpOp::IAdd, LRegId(3), la, LRegId(5)));
        role.push(Op::binary_sfp(BinarySfpOp::Setexp, LRegId(4), LRegId(5), LRegId(5)));
        // Underflow: `2^k` with `k` below the smallest normal is zero. tt-metal's
        // exp tests its clamped exponent the same way ("if k == 0, exp(x) = 0
        // (fixes -inf case)"); without it `Setexp` wraps the exponent, and a
        // masked score of `-1000` comes back around `1e34` instead of zero.
        encc_setcc(role, SETCC_NE0, LRegId(6));
        role.push(Op::lane_const(LRegId(5), 0));
        role.push(Op::sfp_encc(2, 0, MASK_ON));
        // Clear the `-1` so the remaining nonzero marker is the overflow's
        // `+1`, then give those lanes `+inf`, the value tt-metal's `r * inf`
        // seed leaves where its `nearby(e < 255)` guard skips the `Setexp`.
        encc_setcc(role, SETCC_LT0, LRegId(6));
        role.push(Op::lane_const(LRegId(6), 0));
        encc_setcc(role, SETCC_NE0, LRegId(6));
        role.push(Op::lane_const(LRegId(5), 0x7f80_0000));
        role.push(Op::sfp_encc(2, 0, MASK_ON));
        role.push(Op::sfpstore(LRegId(5), out, row, dtype));
    }
}

/// `1/sqrt(x)` in the lane: tt-metal's `_calculate_sqrt_body_` with its
/// `RECIPROCAL` flag set, which is the accurate `rsqrt`
/// (`ckernel_sfpu_rsqrt.h` dispatches to
/// `_calculate_sqrt_internal_<…, RECIPROCAL = true, …>` unless the caller asks
/// for the `legacy_compat` form). The program constants `_init_sqrt_` leaves in
/// `vConstIntPrgm0`/`vConstFloatPrgm1`/`vConstFloatPrgm2` are lanes here: this
/// compiler has no program-constant register, and the values are all the
/// sequence reads.
///
/// The seed is the exponent-halving bit form `magic - bits(x)/2`; then one
/// corrected Newton trio `y = y (P1 + c (P2 + c))`, `c = -y·xy`; then the
/// reciprocal step `y = (1 - xy²)·y/2 + y`, with tt-metal's `addexp(y, -1)`
/// spelled as `y · 0.5` (exact for every normal `y`). The guard keeps that root
/// where `bits(x)` is neither zero nor `+inf` and writes
/// `reinterpret(inf_bits - bits(x))` elsewhere — `+inf` for `x = 0`, `0` for
/// `x = +inf` — and a negative `x` (but not `-0`) becomes NaN.
///
/// `la` is the input lane and lane 1 is the result; the other six are scratch,
/// so the sequence fits the same per-row loop as every other SFPU body.
pub(super) fn rsqrt_body(role: &mut Vec<Op>, src: DstId, out: DstId, rows: &[u32], la: LRegId, dtype: crate::dtype::DType) -> Result<(), ttStatus> {
    // `_init_sqrt_`'s accurate-mode constants.
    const MAGIC: u32 = 0x5f11_10a0;
    const P1: f32 = 2.2825186;
    const P2: f32 = 2.253_305;
    const INF_BITS: u32 = 0x7f80_0000;
    const NAN_BITS: u32 = 0x7fc0_0000;
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    for &row in rows {
        role.push(Op::sfpload(la, src, row, dtype));
        // `x` lives in lane 2 for the rest of the row: the cast is a plain move
        // here, and lane 2 is the body's first scratch lane.
        role.push(Op::sfp_mov(la, LRegId(2)));
        // `i = bits(x) >> 1`, logically: the amount lane holds the integer 1 and
        // `SFPSHFT` negates it in its own lane.
        role.push(Op::lane_const(LRegId(7), 1));
        role.push(Op::binary_sfp(BinarySfpOp::Shr, LRegId(2), LRegId(7), LRegId(3)));
        // `y = reinterpret(MAGIC - i)`.
        role.push(Op::lane_const(LRegId(0), MAGIC));
        role.push(Op::binary_sfp(BinarySfpOp::ISub, LRegId(0), LRegId(3), LRegId(3)));
        // `xy = x y`, `c = (-y) xy`.
        role.push(Op::binary_sfp(BinarySfpOp::Mul, LRegId(2), LRegId(3), LRegId(4)));
        role.push(Op::unary_sfp(UnarySfpOp::Neg, LRegId(3), LRegId(5)));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, LRegId(5), LRegId(4), LRegId(4)));
        // `y = y (P1 + c (P2 + c))`.
        const_bin(role, BinarySfpOp::Add, LRegId(4), P2.to_bits(), LRegId(6), LRegId(6));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, LRegId(6), LRegId(4), LRegId(6)));
        const_bin(role, BinarySfpOp::Add, LRegId(6), P1.to_bits(), LRegId(7), LRegId(6));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, LRegId(3), LRegId(6), LRegId(3)));
        // `xy = x y`, `one_minus_xyy = 1 + (-y) xy`.
        role.push(Op::binary_sfp(BinarySfpOp::Mul, LRegId(2), LRegId(3), LRegId(4)));
        role.push(Op::unary_sfp(UnarySfpOp::Neg, LRegId(3), LRegId(5)));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, LRegId(5), LRegId(4), LRegId(5)));
        const_bin(role, BinarySfpOp::Add, LRegId(5), 1.0f32.to_bits(), LRegId(6), LRegId(5));
        // `y = one_minus_xyy (y/2) + y`.
        const_bin(role, BinarySfpOp::Mul, LRegId(3), 0.5f32.to_bits(), LRegId(6), LRegId(6));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, LRegId(5), LRegId(6), LRegId(5)));
        role.push(Op::binary_sfp(BinarySfpOp::Add, LRegId(5), LRegId(3), LRegId(3)));
        // The guard: `bits(x) != 0 && bits(x) != +inf`. The integer difference
        // `inf_bits - bits(x)` is the other branch's value, reinterpreted. The
        // two "not zero" tests go through `i32 -> f32` and two ordered compares
        // each, because a nonzero integer is a nonzero float at every magnitude
        // (the conversion saturates at `±2^31`, which is still nonzero) and the
        // SFPU's own integer predicate, `SFPSETCC`'s `NE0`, has no IR op
        // expressing it.
        role.push(Op::lane_const(LRegId(4), INF_BITS));
        role.push(Op::binary_sfp(BinarySfpOp::ISub, LRegId(4), LRegId(2), LRegId(5)));
        role.extend(cast_lanes(DType::I32, DType::F32, LRegId(5), LRegId(6), LRegId(0))?);
        role.push(Op::lane_const(LRegId(7), 0.0f32.to_bits()));
        sfp_gt(role, LRegId(6), LRegId(7), LRegId(6));
        sfp_lt(role, LRegId(6), LRegId(7), LRegId(7));
        role.push(Op::binary_sfp(BinarySfpOp::BitOr, LRegId(6), LRegId(7), LRegId(6)));
        role.extend(cast_lanes(DType::I32, DType::F32, LRegId(2), LRegId(7), LRegId(0))?);
        role.push(Op::lane_const(LRegId(4), 0.0f32.to_bits()));
        sfp_gt(role, LRegId(7), LRegId(4), LRegId(7));
        sfp_lt(role, LRegId(7), LRegId(4), LRegId(4));
        role.push(Op::binary_sfp(BinarySfpOp::BitOr, LRegId(7), LRegId(4), LRegId(7)));
        role.push(Op::binary_sfp(BinarySfpOp::BitAnd, LRegId(6), LRegId(7), LRegId(6)));
        sfp_select(role, LRegId(6), LRegId(3), LRegId(5), LRegId(1));
        // A negative input (but not `-0`) is NaN: tt-metal's `!FAST_APPROX`
        // tail.
        role.push(Op::lane_const(LRegId(6), 0.0f32.to_bits()));
        sfp_lt(role, LRegId(2), LRegId(6), LRegId(7));
        role.push(Op::lane_const(LRegId(6), NAN_BITS));
        sfp_select(role, LRegId(7), LRegId(6), LRegId(1), LRegId(3));
        role.push(Op::sfpstore(LRegId(3), out, row, dtype));
    }
    Ok(())
}

/// `1/y` in the lane: `src/unfold.rs`'s `reciprocal` step for step. Its
/// `bitcast` to `i32` is the lane word itself here, so the body is one
/// sequence for every dtype — a bf16 element is widened by `SFPLOAD` and the
/// result narrowed by `SFPSTORE`'s format.
///
/// `la` is the input and lane 1 the result; the other six lanes are scratch.
pub(super) fn reciprocal_body(role: &mut Vec<Op>, src: DstId, out: DstId, rows: &[u32], la: LRegId, steps: usize, dtype: crate::dtype::DType) {
    const MANT: u32 = 0x007f_ffff;
    const NEG_ONE: u32 = 0xbf80_0000;
    const EMASK: u32 = 0xff80_0000;
    const K0: f32 = 0.323_232_5;
    const K1: f32 = 1.454_546;
    const K2: f32 = 2.121_212_5;
    const ABS: u32 = 0x7fff_ffff;
    const SIGN: u32 = 0x8000_0000;
    let (neg, tmp, est, scale, t) = (LRegId(2), LRegId(3), LRegId(4), LRegId(5), LRegId(6));
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    for &row in rows {
        role.push(Op::sfpload(la, src, row, dtype));
        // `setman(-1.0, y)`: the sign and exponent of `-1.0` with the input's
        // mantissa, which is negative and scaled to `[1, 2)`.
        const_bin(role, BinarySfpOp::BitAnd, la, MANT, tmp, neg);
        const_bin(role, BinarySfpOp::BitOr, neg, NEG_ONE, tmp, neg);
        // `scale = ~bits(y)` with the mantissa cleared, halved.
        role.push(Op::unary_sfp(UnarySfpOp::BitNot, la, scale));
        const_bin(role, BinarySfpOp::BitAnd, scale, EMASK, tmp, scale);
        const_bin(role, BinarySfpOp::Mul, scale, 0.5f32.to_bits(), tmp, scale);
        // The quadratic estimate, `k2 + (k1 + k0 neg) neg`.
        lane_horner(role, est, neg, t, tmp, K0.to_bits(), [K1.to_bits(), K2.to_bits()]);
        // `t = 1 + neg est; est += est t`, one step per element width.
        for _ in 0..steps.max(1) {
            role.push(Op::binary_sfp(BinarySfpOp::Mul, neg, est, t));
            const_bin(role, BinarySfpOp::Add, t, 1.0f32.to_bits(), tmp, t);
            role.push(Op::binary_sfp(BinarySfpOp::Mul, est, t, t));
            role.push(Op::binary_sfp(BinarySfpOp::Add, est, t, est));
        }
        role.push(Op::binary_sfp(BinarySfpOp::Mul, est, scale, est));
        // `copysgn(est, y)`.
        const_bin(role, BinarySfpOp::BitAnd, est, ABS, tmp, est);
        const_bin(role, BinarySfpOp::BitAnd, la, SIGN, tmp, t);
        role.push(Op::binary_sfp(BinarySfpOp::BitOr, est, t, est));
        role.push(Op::sfpstore(est, out, row, dtype));
    }
}

/// `log2 x` in the lane: `src/unfold.rs`'s body (Juffa's reduction, the LLK's
/// degree-9 `log1p` chain, one `log2 e` multiply). The exponent/mantissa split
/// is the lane word's own fields, so no `bitcast` to `i32` has to name a width.
pub(super) fn log2_body(role: &mut Vec<Op>, src: DstId, out: DstId, rows: &[u32], la: LRegId, dtype: crate::dtype::DType) {
    const C75: u32 = 0x3f40_0000;
    const EMASK: u32 = 0xff80_0000;
    const TWO_M23: u32 = 0x3400_0000;
    const COEFFS: [u32; 8] = [
        0x3ddc_2000,
        0xbe06_2000,
        0x3e13_a000,
        0xbe2a_8000,
        0x3e4c_c000,
        0xbe80_000d,
        0x3eaa_aab9,
        0xbf00_0000,
    ];
    let (e, m, s, r, p, cc) = (LRegId(2), LRegId(3), LRegId(4), LRegId(5), LRegId(6), LRegId(7));
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    for &row in rows {
        role.push(Op::sfpload(la, src, row, dtype));
        // `e = (bits(x) - bits(0.75)) & 0xff80_0000` is `k << 23`, and
        // `m = bits(x) - e` is the mantissa as a float in `[0.75, 1.5)`.
        const_bin(role, BinarySfpOp::ISub, la, C75, cc, e);
        const_bin(role, BinarySfpOp::BitAnd, e, EMASK, cc, e);
        role.push(Op::binary_sfp(BinarySfpOp::ISub, la, e, m));
        const_bin(role, BinarySfpOp::Sub, m, 1.0f32.to_bits(), cc, m);
        role.push(Op::binary_sfp(BinarySfpOp::Mul, m, m, s));
        lane_horner(role, r, m, p, cc, 0xbd49_6000, COEFFS);
        role.push(Op::binary_sfp(BinarySfpOp::Mul, r, s, r));
        role.push(Op::binary_sfp(BinarySfpOp::Add, r, m, r));
        // `e * 2^-23` is exactly `k`.
        role.extend(cast_lanes(crate::dtype::DType::I32, crate::dtype::DType::F32, e, cc, p).unwrap_or_default());
        role.push(Op::lane_const(p, TWO_M23));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, cc, p, cc));
        role.push(Op::lane_const(p, std::f32::consts::LOG2_E.to_bits()));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, r, p, r));
        role.push(Op::binary_sfp(BinarySfpOp::Add, cc, r, cc));
        role.push(Op::sfpstore(cc, out, row, dtype));
    }
}

/// `sin x`/`cos x` in the lane: `src/unfold.rs`'s reduction and Taylor cores,
/// with the quadrant taken from the integer `n`. The `i32` casts it spells are
/// `SFPCAST`s on the lane word, so the body is one sequence for every dtype.
///
/// `la` is the input and lane 1 the result; the other six lanes are scratch.
pub(super) fn sin_cos_body(
    role: &mut Vec<Op>,
    src: DstId,
    out: DstId,
    rows: &[u32],
    la: LRegId,
    cos: bool,
    dtype: crate::dtype::DType,
) -> Result<(), ttStatus> {
    const MAGIC: f32 = 12_582_912.0;
    const SIN: [f32; 5] = [-1.0 / 6.0, 1.0 / 120.0, -1.0 / 5040.0, 1.0 / 362_880.0, -1.0 / 39_916_800.0];
    const COS: [f32; 5] = [-0.5, 1.0 / 24.0, -1.0 / 720.0, 1.0 / 40_320.0, -1.0 / 3_628_800.0];
    let pio2_hi = f32::from_bits((std::f64::consts::FRAC_PI_2 as f32).to_bits() & !0xfff);
    let pio2_lo = (std::f64::consts::FRAC_PI_2 - f64::from(pio2_hi)) as f32;
    let zero = LRegId(tt_isa::arch::blackhole::sfpu::LREG_ZERO as u16);
    let (n, nf, s, r, rest, tmp) = (LRegId(2), LRegId(3), LRegId(4), LRegId(5), LRegId(6), LRegId(7));
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    for &row in rows {
        role.push(Op::sfpload(la, src, row, dtype));
        // `t = x 2/pi + magic`, `nf = t - magic`: `nf` is the rounded count.
        const_bin(role, BinarySfpOp::Mul, la, std::f32::consts::FRAC_2_PI.to_bits(), tmp, nf);
        const_bin(role, BinarySfpOp::Add, nf, MAGIC.to_bits(), tmp, nf);
        role.push(Op::binary_sfp(BinarySfpOp::Sub, nf, tmp, nf));
        // `n = (i32)nf`, kept for the quadrant.
        role.extend(cast_lanes(crate::dtype::DType::F32, crate::dtype::DType::I32, nf, n, rest)?);
        // `r = x - nf hi - nf lo`, the two-limb `pi/2` so `|r| <= pi/4`.
        const_bin(role, BinarySfpOp::Mul, nf, pio2_hi.to_bits(), tmp, rest);
        role.push(Op::binary_sfp(BinarySfpOp::Sub, la, rest, r));
        const_bin(role, BinarySfpOp::Mul, nf, pio2_lo.to_bits(), tmp, rest);
        role.push(Op::binary_sfp(BinarySfpOp::Sub, r, rest, r));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, r, r, s));
        // `sin_core` (`rest`), then `sin_r = r sin_core` back into `rest`.
        lane_horner(role, rest, s, tmp, nf, SIN[4].to_bits(), SIN[..4].iter().rev().map(|c| c.to_bits()).chain(std::iter::once(1.0f32.to_bits())));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, r, rest, rest));
        // `cos_core` (`tmp`, with `la` as its scratch): `n` is still live here.
        lane_horner(role, tmp, s, la, nf, COS[4].to_bits(), COS[..4].iter().rev().map(|c| c.to_bits()).chain(std::iter::once(1.0f32.to_bits())));
        // The quadrant: `q = n & 3` in `r`, `low = q & 1` in `n`, `odd` in `nf`.
        role.push(Op::LaneConst { lreg: nf, bits: 3 });
        role.push(Op::binary_sfp(BinarySfpOp::BitAnd, n, nf, r));
        role.push(Op::LaneConst { lreg: nf, bits: 1 });
        role.push(Op::binary_sfp(BinarySfpOp::BitAnd, r, nf, n));
        sfp_gt(role, n, zero, nf);
        // `neg = ((q + cos) >> 1) & 1 != 0`, each `1` fresh: `SFPSHFT` consumes
        // its amount lane, and `SFPIADD` moves one operand into its
        // destination, so `q` is copied into `n` first rather than added in
        // place.
        if cos {
            role.push(Op::LaneConst { lreg: la, bits: 1 });
            role.push(Op::binary_sfp(BinarySfpOp::IAdd, r, la, n));
        } else {
            role.push(Op::SfpMov { a: r, d: n });
        }
        role.push(Op::LaneConst { lreg: la, bits: 1 });
        role.push(Op::binary_sfp(BinarySfpOp::Shr, n, la, n));
        role.push(Op::LaneConst { lreg: la, bits: 1 });
        role.push(Op::binary_sfp(BinarySfpOp::BitAnd, n, la, n));
        sfp_gt(role, n, zero, n);
        // `base = odd ? odd_core: even_core`, then `out = neg ? -base: base`.
        let (odd_core, even_core) = if cos { (rest, tmp) } else { (tmp, rest) };
        sfp_select(role, nf, odd_core, even_core, r);
        role.push(Op::lane_const(la, (-1.0f32).to_bits()));
        role.push(Op::binary_sfp(BinarySfpOp::Mul, r, la, s));
        sfp_select(role, n, s, r, r);
        role.push(Op::sfpstore(r, out, row, dtype));
    }
    Ok(())
}

/// `i32` `mod` on one row: tt-metal's `fmod_int32`, in lanes 0..8.
///
/// The body is `compute_unsigned_remainder_int32` of
/// `ckernel_sfpu_binary_remainder.h` with the sign fix of
/// `i32 * i32` in lanes 0 and 2, result in lane 4, lanes 1 and 3..7 scratch.
///
/// tt-metal's `mul_int32` (`ckernel_sfpu_mul_int32.h`, the
/// `DISABLE_SFPLOADMACRO` arm). Its sequence is:
///
/// ```text
/// a1 = a >> 23; b1 = b >> 23
/// lo = mul24_lo(a, b); hi = mul24_hi(a, b)
/// cross0 = mul24_lo(a1, b); cross1 = mul24_lo(a, b1)
/// hi += cross0; hi += cross1; hi <<= 23; lo += hi
/// ```
///
/// The shift amount is a lane here because this IR's `SFPSHFT` carries it in
/// `VC`; tt-metal uses the same instruction's immediate-argument form.
pub(super) fn mul_int_body(role: &mut Vec<Op>) {
    const SHFT_ARITHMETIC: u32 = 2;
    const IADD_CC_NONE: u32 = 4;
    let a = LRegId(0);
    let amount = LRegId(1);
    let b = LRegId(2);
    let cross1 = LRegId(3);
    let lo = LRegId(4);
    let hi = LRegId(5);
    let b_shifted = LRegId(6);
    let cross0 = LRegId(7);
    role.push(Op::lane_const(amount, (-23i32) as u32));
    role.push(Op::sfp_shft(SHFT_ARITHMETIC, amount, a, cross1));
    role.push(Op::sfp_shft(SHFT_ARITHMETIC, amount, b, b_shifted));
    role.push(Op::sfp_mul24(false, a, b, lo));
    role.push(Op::sfp_mul24(true, a, b, hi));
    role.push(Op::sfp_mul24(false, cross1, b, cross0));
    role.push(Op::sfp_mul24(false, a, b_shifted, cross1));
    // `SFPIADD` adds into its destination (tt-metal's `SFPIADD(0, L6, L5,
    // CC_NONE)`); the lane form is used rather than `BinarySfp`'s `IAdd`
    // because that one moves `b` into `d` first, which would destroy `a` when
    // `d` names it.
    role.push(Op::sfp_iadd(0, cross0, hi, IADD_CC_NONE));
    role.push(Op::sfp_iadd(0, cross1, hi, IADD_CC_NONE));
    role.push(Op::lane_const(b_shifted, 23));
    role.push(Op::sfp_shft(SHFT_ARITHMETIC, b_shifted, hi, hi));
    role.push(Op::sfp_iadd(0, hi, lo, IADD_CC_NONE));
}

/// `ckernel_sfpu_binary_fmod.h`. Both operands are taken to magnitudes in two's
/// complement and widened to FP32; the divisor is reciprocated with one Newton
/// step, the quotient's mantissa is multiplied back out as a 23-bit integer, and
/// the error the reciprocal leaves is measured in FP32 and removed with a second
/// `SFPMUL24` pair. The last adjustment clamps the remainder into `[0, b)` and
/// the negation at the end gives `fmod`'s sign of the dividend.
///
/// Nothing here is a float shortcut: every step is an integer or a bounded
/// integer conversion, so the result is the exact remainder for all `i32`.
///
/// The dividend is read from lane 0 and the divisor from lane 1; the result is
/// left in lane 3. Lanes 2..7 are scratch, and the hardware's own `1.0` is read
/// where a constant is needed (`LREG_ONE`); zero, 2^31, 2^33 and the shift
/// amounts are `SFPLOADI`s, since a `Compare` reads two work lanes.
pub(super) fn mod_body(role: &mut Vec<Op>, target: crate::kernel::Target) {
    // The body's compares are on integer lanes. Blackhole's float-form
    // compare orders its sign-magnitude lanes correctly; Quasar's float
    // compare reads a negative i32 lane as NaN and never fires (measured:
    // `mod` clamp skipped, `-17 % 3` gave -1 on qsr, 2026-12-15), so the
    // Quasar spelling uses the integer compare form throughout. Selected
    // by exhaustive match on the target, never a bool intermediate.
    type SfpCompare = fn(&mut Vec<Op>, LRegId, LRegId, LRegId);
    let (lt, ge): (SfpCompare, SfpCompare) = match target {
        crate::kernel::Target::Blackhole => (sfp_lt, sfp_ge),
        crate::kernel::Target::Quasar => (sfp_lt_int, sfp_ge_int),
    };
    // Mode words from the vendored `sfpi_constants.h` (Blackhole).
    const IADD_ARG_IMM: u32 = 1;
    const IADD_CC_NONE: u32 = 4;
    const SHFT_ARITHMETIC: u32 = 2;
    const CAST_SM32_TO_FP32_RNE: u32 = 0;
    /// `MantissaMode::FractionOnly` (`SFPEXMAN_MOD1_PAD9`).
    const EXMAN_FRACTION_ONLY: u32 = 1;
    const STOCHRND_FP32_TO_UINT16: u32 = 6;
    let one = LRegId(tt_isa::arch::blackhole::sfpu::LREG_ONE as u16);
    // The lanes the body names. `a` stays untouched to the end: the sign of
    // the dividend is the sign of the result.
    let a = LRegId(0);
    let b = LRegId(1);
    let p = LRegId(2);
    let x = LRegId(3);
    let y = LRegId(4);
    let s = LRegId(5);
    let t = LRegId(6);
    let u = LRegId(7);

    // |a| and |b| in two's complement. `INT_MIN` keeps its `0x8000_0000`,
    // which the sign-magnitude cast below reads as `-0.0`.
    role.push(Op::SfpAbs { mod1: 0, a, d: p });
    role.push(Op::sfp_abs(0, b, b));
    // The magnitudes as FP32. The cast reads the bits as a sign-magnitude
    // integer, so a magnitude of 2^31 becomes `-0.0`; the compare is
    // sign-magnitude too (`-0.0 < +0.0`), so that lane is replaced by 2^31.
    role.push(Op::sfp_cast(CAST_SM32_TO_FP32_RNE, p, x));
    role.push(Op::sfp_cast(CAST_SM32_TO_FP32_RNE, b, y));
    role.push(Op::lane_const(s, 2147483648.0f32.to_bits()));
    role.push(Op::LaneConst { lreg: u, bits: 0 });
    lt(role, x, u, t);
    sfp_select(role, t, s, x, x);
    lt(role, y, u, t);
    sfp_select(role, t, s, y, y);
    // `inv = approx_recip(b)`, then one Newton step `inv *= (2 - b * inv)`,
    // which is `e = 1 - b * inv` and `inv = e * inv + inv`. The negated product
    // is a complement-sign move into a lane of its own: `SFPMAD` has no mode
    // that negates the product.
    role.push(Op::sfp_arecip(0, y, s));
    role.push(Op::unary_sfp(UnarySfpOp::Neg, s, t));
    role.push(Op::sfp_mad(0, t, y, one, t));
    role.push(Op::sfp_mad(0, t, s, s, s));
    // `q = a * inv + 2^33`: the alignment factor puts the quotient in the
    // mantissa's top bits, which `SFPEXMAN` then extracts as an integer.
    role.push(Op::lane_const(t, 8589934592.0f32.to_bits()));
    role.push(Op::sfp_mad(0, x, s, t, u));
    role.push(Op::sfp_exman(EXMAN_FRACTION_ONLY, u, u));
    // `qb = (q << 10) * b` in the low 23 bits of the product, then the
    // approximate remainder `r = a - qb`.
    role.push(Op::sfp_mul24(false, u, b, t));
    role.push(Op::LaneConst { lreg: x, bits: 10 });
    role.push(Op::sfp_shft(SHFT_ARITHMETIC, x, t, t));
    role.push(Op::binary_sfp(BinarySfpOp::ISub, p, t, t));
    // The correction the reciprocal's error left: `|r| / b` rounded to a
    // 16-bit integer, multiplied back out as a 32-bit product assembled from
    // two 23-bit halves and `b >> 23`.
    role.push(Op::sfp_abs(0, t, x));
    role.push(Op::sfp_cast(CAST_SM32_TO_FP32_RNE, x, x));
    role.push(Op::binary_sfp(BinarySfpOp::Mul, x, s, x));
    role.push(Op::sfp_stoch_rnd(STOCHRND_FP32_TO_UINT16, x, y));
    role.push(Op::sfp_mul24(false, y, b, p));
    role.push(Op::sfp_mul24(true, y, b, x));
    role.push(Op::lane_const(s, (-23i32) as u32));
    role.push(Op::sfp_shft(SHFT_ARITHMETIC, s, b, u));
    role.push(Op::sfp_mul24(false, y, u, u));
    role.push(Op::binary_sfp(BinarySfpOp::IAdd, x, u, u));
    role.push(Op::LaneConst { lreg: s, bits: 23 });
    role.push(Op::sfp_shft(SHFT_ARITHMETIC, s, u, u));
    role.push(Op::binary_sfp(BinarySfpOp::IAdd, p, u, u));
    // `signed_tmp = (tmp ^ r_sign) - r_sign`, with the arithmetic shift's
    // `0`/`-1` mask, then `r -= signed_tmp`.
    role.push(Op::lane_const(s, (-31i32) as u32));
    role.push(Op::sfp_shft(SHFT_ARITHMETIC, s, t, x));
    role.push(Op::binary_sfp(BinarySfpOp::BitXor, u, x, u));
    role.push(Op::binary_sfp(BinarySfpOp::ISub, u, x, x));
    role.push(Op::binary_sfp(BinarySfpOp::ISub, t, x, x));
    // Clamp into `[0, b)`: `if (r < 0 && (r - 1) < 0) r += b; else if (r >= b)
    // r -= b;`. The second test sees the `r` the first branch may have
    // updated, exactly as `v_elseif` does.
    role.push(Op::LaneConst { lreg: u, bits: 0 });
    lt(role, x, u, y);
    role.push(Op::sfp_iadd(0xfff, x, s, IADD_ARG_IMM | IADD_CC_NONE));
    lt(role, s, u, u);
    role.push(Op::binary_sfp(BinarySfpOp::BitAnd, y, u, y));
    role.push(Op::binary_sfp(BinarySfpOp::IAdd, x, b, s));
    sfp_select(role, y, s, x, x);
    ge(role, x, b, y);
    role.push(Op::binary_sfp(BinarySfpOp::ISub, x, b, s));
    sfp_select(role, y, s, x, x);
    // `fmod`'s sign: the result has the dividend's sign (`checked_rem`'s,
    // RISC-V's `rem`).
    role.push(Op::LaneConst { lreg: s, bits: 0 });
    lt(role, a, s, y);
    role.push(Op::LaneConst { lreg: t, bits: 0 });
    role.push(Op::binary_sfp(BinarySfpOp::ISub, t, x, s));
    sfp_select(role, y, s, x, x);
}

/// Follow a bitcast to the value that owns the `DstId` slot: a bitcast has no
/// home of its own. The definition is the value itself, so this is a walk of
/// the chain, not a table.
pub(super) fn unary(op: UOp, at: OpId) -> Result<UnarySfpOp, ttStatus> {
    match op {
        UOp::Neg => Ok(UnarySfpOp::Neg),
        UOp::Abs => Ok(UnarySfpOp::Abs),
        UOp::BitNot => Ok(UnarySfpOp::BitNot),
        other => {
            let _ = (at, other);
            eprintln!("libskamandros: {}: unary {other:?} at {at} has no SFPU instruction", ttStatus::TT_TODO_UNARY_SFPU);
            Err(ttStatus::TT_TODO_UNARY_SFPU)
        }
    }
}

pub(super) fn binary(op: BOp, at: OpId) -> Result<BinarySfpOp, ttStatus> {
    match op {
        BOp::Add => Ok(BinarySfpOp::Add),
        BOp::Sub => Ok(BinarySfpOp::Sub),
        BOp::Mul => Ok(BinarySfpOp::Mul),
        BOp::And | BOp::BitAnd => Ok(BinarySfpOp::BitAnd),
        BOp::Or | BOp::BitOr => Ok(BinarySfpOp::BitOr),
        BOp::BitXor => Ok(BinarySfpOp::BitXor),
        BOp::BitShiftLeft => Ok(BinarySfpOp::Shl),
        BOp::BitShiftRight => Ok(BinarySfpOp::Shr),
        other => {
            let _ = (at, other);
            eprintln!("libskamandros: {}: binary {other:?} at {at} has no SFPU instruction", ttStatus::TT_TODO_BINARY_SFPU);
            Err(ttStatus::TT_TODO_BINARY_SFPU)
        }
    }
}

/// The lane sequence that converts `a` into `d`. A conversion is not one
/// instruction, so the machine IR carries the instructions it is made of; `t`
/// is the one scratch lane the sequence needs. Every lane the sequence names
/// is an operand of some op, which is what lets the allocation passes see and
/// reuse them.
pub(super) fn cast_lanes(from: DType, to: DType, a: LRegId, d: LRegId, t: LRegId) -> Result<Vec<Op>, ttStatus> {
    // Mode words from the vendored `sfpi_constants.h` (Blackhole).
    const CAST_INT32_TO_SM32: u32 = 3;
    const CAST_INT32_TO_FP32_RNE: u32 = 0;
    const EXEXP_CC_SGN_COMP: u32 = 2 | 8;
    const IADD_ARG_IMM: u32 = 1;
    const IADD_2SCOMP_LREG_DST: u32 = 2;
    const IADD_CC_NONE: u32 = 4;
    const SETCC_NE0: u32 = 2;
    const ENCC_ALL: u32 = 0;
    const MASK_ON: u32 = 10;
    let zero = LRegId(tt_isa::arch::blackhole::sfpu::LREG_ZERO as u16);
    let mut out: Vec<Op> = Vec::new();
    match (from, to) {
        (DType::F32, DType::F32) | (DType::I32, DType::I32) | (DType::Bool, DType::Bool) => {
            out.push(Op::SfpMov { a, d });
        }
        (DType::I32, DType::F32) => {
            // Two's complement to sign-magnitude, then sign-magnitude to FP32
            // (round to nearest even) -- the pair tt-metal's
            // `_calculate_typecast_int32_to_fp32_` splits into abs/cast/setsgn.
            out.push(Op::sfp_cast(CAST_INT32_TO_SM32, a, t));
            out.push(Op::sfp_cast(CAST_INT32_TO_FP32_RNE, t, d));
        }
        (DType::F32, DType::I32) => {
            // The exponent's lane flags decide which lanes saturate, so the
            // condition mask is on for the whole sequence.
            out.push(Op::sfp_encc(3, 0, MASK_ON));
            out.push(Op::LaneConst { lreg: d, bits: 0 });
            out.push(Op::sfp_exexp(EXEXP_CC_SGN_COMP, a, t));
            // Saturated lanes keep `INT_MIN` (`0x8000_0000`).
            out.push(Op::lane_const(d, 0x8000_0000));
            out.push(Op::sfp_iadd((-31i32 & 0xfff) as u32, t, t, IADD_ARG_IMM));
            out.push(Op::sfp_iadd(8, t, t, IADD_ARG_IMM | IADD_CC_NONE));
            out.push(Op::SfpExman { mod1: 0, a, d });
            out.push(Op::sfp_shft(0, t, d, d));
            out.push(Op::sfp_encc(0, 0, ENCC_ALL));
            out.push(Op::SfpSetcc { mod1: 0, a });
            out.push(Op::sfp_iadd(0, zero, d, IADD_2SCOMP_LREG_DST | IADD_CC_NONE));
            out.push(Op::sfp_encc(2, 0, MASK_ON));
        }
        (DType::Bool, DType::I32) | (DType::Bool, DType::F32) => {
            // A comparison's true has the sign bit set and its false is zero,
            // so a logical shift by 31 is the C value: one or zero. A negative
            // amount in the lane is a right shift.
            out.push(Op::lane_const(t, (-31i32) as u32));
            out.push(Op::sfp_shft(0, t, a, d));
            if to == DType::F32 {
                out.push(Op::sfp_cast(CAST_INT32_TO_FP32_RNE, d, d));
            }
        }
        (_, DType::Bool) => {
            // `x != 0`, with `-1.0f` as the true a comparison writes.
            out.push(Op::sfp_encc(3, 0, MASK_ON));
            let cond = if from == DType::F32 {
                // `|x|` first: `-0.0` is zero and a NaN is not.
                out.push(Op::unary_sfp(UnarySfpOp::Abs, a, t));
                t
            } else {
                a
            };
            out.push(Op::SfpMov { a: zero, d });
            out.push(Op::sfp_setcc(SETCC_NE0, cond));
            out.push(Op::lane_const(d, 0xbf80_0000));
            out.push(Op::sfp_encc(2, 0, MASK_ON));
        }
        (DType::Tf32, _) | (_, DType::Tf32) => {
            let _ = (a, d, t);
            eprintln!(
                "libskamandros: {}: cast {from:?} -> {to:?} touches tf32, which the datapath has no lane conversion for",
                ttStatus::TT_ERROR_DATAPATH_DTYPE
            );
            return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
        }
        (DType::Bf8, _) | (_, DType::Bf8) | (DType::Bf4, _) | (_, DType::Bf4) => {
            let _ = (a, d, t);
            eprintln!(
                "libskamandros: {}: cast {from:?} -> {to:?}: a packed page is expanded by the unpacker, not a lane element",
                ttStatus::TT_ERROR_DATAPATH_DTYPE
            );
            return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
        }
        (DType::Bf16, _) | (_, DType::Bf16) => {
            let _ = (a, d, t);
            eprintln!("libskamandros: {}: cast {from:?} -> {to:?}: no bf16 lane conversion is written", ttStatus::TT_TODO_CAST);
            return Err(ttStatus::TT_TODO_CAST);
        }
    }
    Ok(out)
}
