// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Scalar index expressions and computed-scalar staging.

use super::fpu::*;
use super::sfpu::*;
/// A scalar launch argument into the datapath.
///
/// tt-metal's reader turns an argument into a scalar page
/// (`models/experimental/chronos_forecast/ops/rotary_embedding/kernels/
/// reader_rotary_embedding.cpp`: `cb_scalar.reserve_back(1); ... = scalar_value;
/// cb_scalar.push_back(1)`) and its compute reads such a page as the scalar
/// operand of a tile op (`mul_tiles_bcast_scalar`,
/// `.../compute_rotary_embedding.cpp`). The movers are the only roles that can
/// read an argument word, so the reader loads it and stores it into every element
/// of a page it publishes; the unpacker then stages that page in the scalar's
/// `DstId`, so every row of the lane path reads the same value -- the broadcast.
///
/// The page is published once and never popped: the argument cannot change
/// during a launch, and a use inside a loop would otherwise need one page per
/// trip.
use super::*;

pub(super) fn lower_scalar_page(
    m: &mut Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    alloc: &Alloc,
    value: OpId,
    mover: Option<Core>,
) -> Result<(), ttStatus> {
    let Some(cb) = plan.scalar_page.get(&value).copied() else {
        return Ok(());
    };
    if mover != Some(Core::Reader) {
        return Err(crate::status::internal_bug("lower: a scalar page outside the reader segment"));
    }
    let info = m.cbs[cb];
    // The argument is one 32-bit word. A 16-bit element would need the word
    // split into the page's two halves, which is not written.
    if info.dtype.bytes() != 4 {
        let _ = info.dtype;
        eprintln!(
            "libskamandros: {}: scalar parameter {value} in cb {cb:?} is {:?}; only a 32-bit word is written",
            ttStatus::TT_TODO_SCALAR_PARAMETER,
            info.dtype
        );
        return Err(ttStatus::TT_TODO_SCALAR_PARAMETER);
    }
    let index = *param.get(&value).ok_or(ttStatus::TT_TODO_SCALAR_PARAMETER)?;
    let arg = *plan.arg_block.get(index as usize).ok_or(ttStatus::TT_TODO_SCALAR_PARAMETER)?;
    m.push(Core::Reader, Op::CbReserve { cb, n: 1 });
    let mut pool = Pool::new(&MOVER_POOL);
    let word = pool.take()?;
    let ptr = pool.take()?;
    let step = pool.take()?;
    m.push(Core::Reader, Op::LoadArg { reg: word, arg });
    m.push(Core::Reader, Op::li(ptr, info.base));
    m.push(Core::Reader, Op::li(step, 4));
    m.push(Core::Reader, Op::loop_op(info.page_bytes / 4));
    m.push(Core::Reader, Op::sw(word, ptr, 0));
    m.push(Core::Reader, Op::i_arith(IOp::Add, ptr, ptr, step));
    m.push(Core::Reader, Op::EndLoop);
    m.push(Core::Reader, Op::CbPush { cb, n: 1 });
    // One wait, at the start of the compute program: the page never changes,
    // so every later use reads it without another circular-buffer operation.
    let reg = dst_reg(alloc, value)?;
    m.push(Core::Unpack, Op::CbWait { cb, n: 1 });
    unpack_tile(m, cb, info.dtype, TILE_ELEMENTS, 0, None, reg)?;
    Ok(())
}

/// Publish a computed scalar for the lane path: evaluate its cone into a
/// register, replicate the word across the page's first four rows, and stage
/// those rows into the value's `DstId` home -- all on the unpack role, at the publish
/// loop's head, so once per trip of the body holding every lane use.
///
/// The reader cannot publish it: it mirrors only the loops its copies live
/// under, while this value is defined by the compute nest. The unpacker runs
/// every compute loop, so evaluating here needs no loop correspondence. The
/// four circular-buffer operations are balanced 1:1 per trip on the one role, and no loop
/// marker is emitted, so `reg_sync`'s cross-role loop pairing is untouched.
/// The write and every read share one body, so their semaphore counts match by
/// construction (`staged_publish_at`).
///
/// Only the first rows are published: a non-shift lane load of a staged scalar
/// hoists out of the row sweep to row 0, while a shift amount (like a `Mod`
/// or `mul_int32` operand) is re-loaded per row from row 0 — `SFPSHFT`
/// negates the amount in its own lane, so a hoisted load would not survive
/// the first row. One `SFPLOAD` fills its 32 lanes from four `DstId` rows, so
/// the replication covers rows 0-3 (64 words), not just the read row: the
/// lanes reading rows 2-3 would otherwise pick up whatever the page held
/// past the published words. The replication is stores with word offsets,
/// not a loop, so `reg_sync`'s cross-role loop pairing is untouched.
pub(super) fn stage_computed_scalar(
    m: &mut Kernel,
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[crate::kernel::OpId],
    alloc: &Alloc,
    value: crate::kernel::OpId,
    cb: CbId,
) -> Result<(), ttStatus> {
    m.push(Core::Unpack, Op::CbReserve { cb, n: 1 });
    // The value register is taken first out of `STAGE_POOL`, so it is `A2`:
    // the CB encodings scratch `T0`/`T1`/`T2`/`T6`, and the value must survive
    // every op below. The temporaries live only inside the evaluation.
    let mut pool = Pool::mover(&STAGE_POOL);
    let dest = pool.take()?;
    let mut ops = Vec::new();
    scalar_with(k, &mut ops, param, loops, value, dest, &mut pool, &COMPUTE_INDEX, plan, &m.cbs)?;
    for op in ops {
        m.push(Core::Unpack, op);
    }
    let info = m.cbs[cb];
    let ptr = pool.take()?;
    m.push(Core::Unpack, Op::li(ptr, info.base));
    for row in 0..64u32 {
        m.push(Core::Unpack, Op::sw(dest, ptr, row as i32 * 4));
    }
    m.push(Core::Unpack, Op::CbPush { cb, n: 1 });
    m.push(Core::Unpack, Op::CbWait { cb, n: 1 });
    let home = dst_reg(alloc, owner(k, value))?;
    unpack_tile(m, cb, info.dtype, TILE_ELEMENTS, 0, None, home)?;
    m.push(Core::Unpack, Op::CbPop { cb, n: 1 });
    Ok(())
}

/// The literal trip count of a bound, if it has one.
pub(super) fn bound_const(k: &Kernel, bound: OpId) -> Option<u32> {
    match k.const_i32(bound) {
        Some(n) if n >= 0 => Some(n as u32),
        _ => None,
    }
}

/// Emit `dim` into `dest` as role RISC-V integer ops: a literal, or an index
/// expression over literals, scalar parameters, grid coordinates, enclosing
/// loop indices and ordinary arithmetic.
pub(super) fn scalar_with(
    k: &Kernel,
    role: &mut Vec<Op>,
    param: &BTreeMap<OpId, u32>,
    loops: &[crate::kernel::OpId],
    dim: OpId,
    dest: u8,
    scratch: &mut Pool,
    counters: &[u8],
    plan: &Plan,
    cbs: &crate::slab::Slab<CbId, crate::kernel::Cb>,
) -> Result<(), ttStatus> {
    eval(k, role, param, loops, dim, dest, scratch, counters, plan, cbs)
}

/// Emit the value `value` into `dest`; `scratch` supplies the temporaries a
/// right-hand operand needs.
pub(super) fn eval(
    k: &Kernel,
    role: &mut Vec<Op>,
    param: &BTreeMap<OpId, u32>,
    loops: &[crate::kernel::OpId],
    value: crate::kernel::OpId,
    dest: u8,
    scratch: &mut Pool,
    counters: &[u8],
    plan: &Plan,
    cbs: &crate::slab::Slab<CbId, crate::kernel::Cb>,
) -> Result<(), ttStatus> {
    // An enclosing loop's induction value is in that loop's counter register.
    if let Some(depth) = loops.iter().rposition(|v| *v == value) {
        let a = *counters.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
        role.push(Op::i_arith(IOp::Add, dest, a, reg::ZERO));
        return Ok(());
    }
    let op = k.op(value).ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
    match *op {
        Op::Const { dtype: crate::dtype::DType::I32, bits, .. } => {
            role.push(Op::li(dest, bits));
            Ok(())
        }
        Op::Variable { .. } => {
            let index = *param.get(&value).ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
            let arg = *plan.arg_block.get(index as usize).ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
            role.push(Op::LoadArg { reg: dest, arg });
            Ok(())
        }
        Op::GridCoord { axis, .. } => {
            role.push(Op::LoadCoord { reg: dest, axis });
            Ok(())
        }
        // A comparison is index arithmetic too: it produces a `bool` scalar,
        // which is `1`/`0` in a GPR (a datapath lane is `-1`/`0`), so the
        // cast to an index is a rename and the branch is a plain `beq`.
        Op::Binary { op, a, b, .. } if op.returns_bool() => {
            eval(k, role, param, loops, a, dest, scratch, counters, plan, cbs)?;
            let right = scratch.take()?;
            eval(k, role, param, loops, b, right, scratch, counters, plan, cbs)?;
            match op {
                BOp::Cmplt => role.push(Op::i_arith(IOp::Slt, dest, dest, right)),
                BOp::Cmpgt => role.push(Op::i_arith(IOp::Slt, dest, right, dest)),
                // `a >= b` is `!(a < b)`.
                BOp::Cmpge => {
                    role.push(Op::i_arith(IOp::Slt, dest, dest, right));
                    role.push(Op::i_arith(IOp::Eq, dest, dest, reg::ZERO));
                }
                BOp::Eq => role.push(Op::i_arith(IOp::Eq, dest, dest, right)),
                BOp::NotEq => role.push(Op::i_arith(IOp::Ne, dest, dest, right)),
                other => {
                    let _ = other;
                    eprintln!("libskamandros: {}: index expression {value}: comparison {other:?} has no RISC-V form", ttStatus::TT_TODO_LOOP_ADDRESS);
                    return Err(ttStatus::TT_TODO_LOOP_ADDRESS);
                }
            }
            scratch.give(right);
            Ok(())
        }
        Op::Binary { op, a, b, .. } => {
            let op = int_op(op).ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
            eval(k, role, param, loops, a, dest, scratch, counters, plan, cbs)?;
            let right = scratch.take()?;
            eval(k, role, param, loops, b, right, scratch, counters, plan, cbs)?;
            role.push(Op::i_arith(op, dest, dest, right));
            scratch.give(right);
            Ok(())
        }
        Op::Cast { src, dtype } => {
            eval(k, role, param, loops, src, dest, scratch, counters, plan, cbs)?;
            match (k.dtype(src), dtype) {
                // A bool scalar is already `1`/`0`.
                (DType::Bool, DType::Bool) | (DType::Bool, DType::I32) => {}
                // `(bool)x` is `x != 0`, exactly the datapath's cast.
                (DType::I32, DType::Bool) => role.push(Op::i_arith(IOp::Ne, dest, dest, reg::ZERO)),
                (DType::I32, DType::I32) => {}
                (from, to) => {
                    let _ = (from, to);
                    eprintln!("libskamandros: {}: index cast {src} from {from:?} to {to:?} has no RISC-V form", ttStatus::TT_TODO_LOOP_ADDRESS);
                    return Err(ttStatus::TT_TODO_LOOP_ADDRESS);
                }
            }
            Ok(())
        }
        Op::Select { cond, if_true, if_false } => {
            let c = scratch.take()?;
            eval(k, role, param, loops, cond, c, scratch, counters, plan, cbs)?;
            let f = scratch.take()?;
            eval(k, role, param, loops, if_false, f, scratch, counters, plan, cbs)?;
            eval(k, role, param, loops, if_true, dest, scratch, counters, plan, cbs)?;
            role.push(Op::cmov(c, dest, f, dest));
            scratch.give(f);
            scratch.give(c);
            Ok(())
        }
        // A value the program put in a page: the movers read it out of L1, one
        // word. The page's address is known because the cbs are placed before
        // the walk; a cb deeper than one page moves at run time, so its page
        // is refused rather than read from the wrong one.
        Op::Load { buffer, offset, .. } => {
            let (dtype, len) = match *k.at(buffer) {
                Op::CbId { dtype, len, .. } => (dtype, len),
                _ => {
                    let _ = buffer;
                    eprintln!("libskamandros: {}: index load of buffer {buffer}: {:?} is not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(buffer));
                    return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                }
            };
            if len != 1 {
                let _ = (at_len(len), buffer);
                eprintln!(
                    "libskamandros: {}: index load of buffer {buffer} names a cb of {len} pages; the movers read one-page cbs",
                    ttStatus::TT_TODO_LOOP_ADDRESS
                );
                return Err(ttStatus::TT_TODO_LOOP_ADDRESS);
            }
            let cb = *plan.cb.get(&buffer).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
            let cb = cbs.get(cb).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
            let el = dtype.bytes();
            match k.const_i32(offset) {
                Some(n) if n >= 0 => {
                    let bytes = u32::try_from(n).ok().and_then(|n| n.checked_mul(el)).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                    role.push(Op::li(dest, cb.base.checked_add(bytes).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?));
                }
                _ => {
                    let off = scratch.take()?;
                    role.push(Op::li(dest, cb.base));
                    eval(k, role, param, loops, offset, off, scratch, counters, plan, cbs)?;
                    if el != 1 {
                        let scale = scratch.take()?;
                        role.push(Op::li(scale, el));
                        role.push(Op::i_arith(IOp::Mul, off, off, scale));
                        scratch.give(scale);
                    }
                    role.push(Op::i_arith(IOp::Add, dest, dest, off));
                    scratch.give(off);
                }
            }
            role.push(Op::lw(dest, dest, 0));
            Ok(())
        }
        _ => {
            eprintln!("libskamandros: {}: index expression {value} is {:?}, which has no RISC-V value", ttStatus::TT_TODO_LOOP_ADDRESS, op);
            Err(ttStatus::TT_TODO_LOOP_ADDRESS)
        }
    }
}

pub(super) fn run(k: &mut Kernel, data_base: u32) -> Result<(), ttStatus> {
    let target = k.target;
    let a = analyze(k, data_base, target)?;
    let plan = &a.plan;
    let param = &a.param;
    let alloc = &a.alloc;
    let entries = virtual_ops(k);
    let mut m = a.emit_kernel();

    let mut loops: Vec<OpId> = Vec::new();
    let mut mover: Option<Core> = Some(Core::Reader);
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
            Op::EndReader => {
                mover = None;
                continue;
            }
            Op::EndCompute => {
                mover = Some(Core::Writer);
                continue;
            }
            _ => {}
        }
        let start = m.len();
        'arm: {
            match *op {
                Op::Variable { .. } => {
                    lower_scalar_page(&mut m, plan, param, alloc, value, mover)?;
                }
                Op::Cast { .. } | Op::Bitcast { .. } | Op::Unary { .. } | Op::Binary { .. } | Op::Select { .. } if k.shape(value) == RegShape::Scalar => {
                    if let Some(cb) = plan.staged_scalar.get(&value).copied() {
                        // A scalar published per trip of a loop is emitted at that
                        // loop's head, not here; see the `Loop` arm below.
                        if plan.staged_publish_at.get(&value).copied().flatten().is_none() {
                            stage_computed_scalar(&mut m, k, plan, param, &loops, alloc, value, cb)?;
                        }
                    }
                }

                _ => {}
            }
            break 'arm;
        }
        for (core, op) in m.drain_from(start) {
            k.attach_after_virtual(at, core, op);
        }
        // Computed scalar published at the head of the loop that encloses all
        // its lane uses.
        if matches!(*op, Op::VirtLoop { .. }) && mover.is_none() {
            let mut publish: Vec<(OpId, CbId)> = Vec::new();
            for (v, at) in &plan.staged_publish_at {
                if *at == Some(value) {
                    if let Some(cb) = plan.staged_scalar.get(v).copied() {
                        publish.push((*v, cb));
                    }
                }
            }
            if !publish.is_empty() {
                let pstart = m.len();
                for (v, cb) in publish {
                    stage_computed_scalar(&mut m, k, plan, param, &loops, alloc, v, cb)?;
                }
                for (core, op) in m.drain_from(pstart) {
                    k.attach_after_virtual(at, core, op);
                }
            }
        }
    }
    Ok(())
}
