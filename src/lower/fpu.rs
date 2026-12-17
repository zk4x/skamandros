// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! FPU/Src-page staging: operand pages, broadcasts, and unpack/pack row bodies.

use super::scalar::*;
/// The CB an `Src`-read operand takes, and whether it had to be staged: a
/// `load` already has a page, while a computed value is packed into the
/// compiler's page for it (see [`stage`]). `err` is the operand rule the
/// calling op reports when the value has neither.
use super::*;

pub(super) fn fpu_page(
    m: &mut Kernel,
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    value: crate::kernel::OpId,
    at: OpId,
    err: ttStatus,
    scratch: &mut Pool,
) -> Result<(CbId, bool, u32, Option<u8>), ttStatus> {
    let id = owner(k, value);
    if k.op(id).is_none() {
        let _ = (at, value);
        return Err(err);
    }
    if let Some(Op::Load { buffer, .. }) = k.op(id) {
        let cb = cb_id(plan.cb.get(buffer).copied().ok_or_else(|| {
            let _ = buffer;
            ttStatus::TT_ERROR_BUFFER_NOT_PLACED
        })?);
        let (buffer, page, access) = match *k.at(id) {
            Op::Load { buffer, offset, shape, .. } => (buffer, offset, shape),
            _ => {
                return Err(crate::status::internal_bug("lower: a page offset was asked of a value that is not a load"));
            }
        };
        let (offset, extra) = page_offset(m, k, plan, param, loops, Core::Unpack, buffer, page, access, scratch)?;
        return Ok((cb, false, offset, extra));
    }
    // A scalar launch argument is the mover's page: the unpacker has already
    // staged it in `DstId`, and an FPU broadcast reads the page's first element.
    // It is not packed from a `DstId` value, so it is not `staged`.
    if let Some(cb) = plan.scalar_page.get(&id).copied() {
        return Ok((cb, false, 0, None));
    }
    // Not a `load`: the value lives in `DstId` and the `Src` path reads L1, so
    // the compiler packs it into a page it owns. The verifier admits only
    // f32/bf16 operands, which is also what a staging `Pack` takes.
    let _ = at;
    let cb = cb_id(plan.staged.get(&id).copied().ok_or_else(|| {
        let _ = (id, value);
        err
    })?);
    Ok((cb, true, 0, None))
}

// (The GPR `ADDDMAREG` page walk that used to advance the packer's base
// between tiles is gone: every tile rewrites its destination absolutely,
// tt-metal's `program_packer_destination` per tile. The walk raced the
// packer's destination latch on silicon.)
pub(super) fn page_offset(
    m: &mut Kernel,
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    core: Core,
    buffer: OpId,
    offset: OpId,
    access: [crate::dtype::Dim; 2],
    scratch: &mut Pool,
) -> Result<(u32, Option<u8>), ttStatus> {
    let (dtype, page) = match *k.at(buffer) {
        Op::CbId { dtype, page, .. } => (dtype, page),
        _ => {
            eprintln!("libskamandros: {}: page offset of buffer {buffer}: {:?} is not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(buffer));
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    let (page_unit, page_elems, page_bytes) = crate::dtype::unit_of(page, dtype)?;
    // A **row** unit's index is a row of the buffer, and a tile page holds
    // thirty-two of them: the page is `index / 32` and the byte inside it is
    // the tiled order's placement (`narrow_pair`'s `row_within`, the same
    // arithmetic on the copy side). Reading the index as a whole page scaled
    // every row past 7 out of the block (`load 1,32 %cb[32]` named page 32).
    let unit = crate::dtype::access_shape(access)?;
    let narrow = matches!(unit, crate::dtype::RegShape::Row | crate::dtype::RegShape::RowRun { .. });
    let rows_per_page: u32 = if page_unit == crate::dtype::RegShape::Tile { 32 } else { 1 };
    let el = dtype.bytes();
    let face = 256u32.checked_mul(el).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    let row_bytes = 16u32.checked_mul(el).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    let row_byte = |n: u32| -> Result<u32, ttStatus> {
        if rows_per_page == 1 {
            return n.checked_mul(page_bytes).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW);
        }
        let row = n % rows_per_page;
        let within =
            (row / 16).checked_mul(2 * face).and_then(|b| b.checked_add((row % 16).checked_mul(row_bytes)?)).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
        (n / rows_per_page).checked_mul(page_bytes).and_then(|b| b.checked_add(within)).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)
    };
    let _ = page_elems;
    if page_bytes % 16 != 0 {
        eprintln!(
            "libskamandros: {}: buffer {buffer} page {page:?} of {dtype:?} is {page_bytes} bytes, not a multiple of 16",
            ttStatus::TT_ERROR_BUFFER_OFFSET_OVERFLOW
        );
        return Err(ttStatus::TT_ERROR_BUFFER_OFFSET_OVERFLOW);
    }
    // The page's base is the buffer's own base (`emit_cb_base` reads
    // `LIMIT - SIZE`), and the index is an page of the buffer, in
    // units of the access's own shape (`load 32,32 %x = %cb[4]` is the fifth
    // 32x32 tile; `load 1,32 %x = %cb[4]` is its fifth row). There is one
    // address form: `base + index * unit_bytes`. The fifo pointer paces the
    // circular-buffer operations; it does not address.
    //
    // A unit narrower than a page names one element (`1,1`) or one column
    // (`32,1`) *inside* the page, so its byte offset is `index * element_bytes`
    // and the page is `index * unit_elements / page_elements`; the byte inside
    // a tile page is the tiled order's (`llk_unpack_A.h` reads the page's own
    // placement, and `cb_page` in `sync_cbs` counts pages the same way).
    let scalar = unit == crate::dtype::RegShape::Scalar;
    let column = unit == crate::dtype::RegShape::Column;
    let unit_byte = |n: u32| -> Result<u32, ttStatus> {
        let bytes = if scalar && page_unit == crate::dtype::RegShape::Tile {
            // Element `n` is row `n/32`, column `n%32`, of the tiled page.
            row_byte(n / 32)?.checked_add((n % 32).checked_mul(el).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?)
        } else if scalar {
            // A row or column page is a linear run of elements.
            n.checked_mul(el)
        } else if column && page_unit == crate::dtype::RegShape::Tile {
            // Column `n` starts in face `(n%32)/16`, element column `n%16`.
            (n / 32)
                .checked_mul(page_bytes)
                .and_then(|b| b.checked_add(((n % 32) / 16).checked_mul(face)?))
                .and_then(|b| b.checked_add((n % 16).checked_mul(el)?))
        } else {
            // A column page holds one column a page, so the index is the page.
            n.checked_mul(page_bytes)
        };
        bytes.ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)
    };
    match k.const_i32(offset) {
        Some(n) if n >= 0 => {
            // A constant page index is a byte offset: `push_unpack_base` /
            // `push_pack_base` scale it to the interface's units.
            let n = u32::try_from(n).ok().ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
            let bytes = if narrow { row_byte(n)? } else { unit_byte(n)? };
            // The unpacker and packer name L1 in 16-byte units, so a byte
            // offset they cannot express is not a page at all: element 1 of a
            // 4-byte page row is 4 bytes, and the hardware would read element 0.
            if (scalar || column) && bytes % 16 != 0 {
                eprintln!(
                    "libskamandros: {}: a {} access names {n} of a {dtype:?} page, byte {bytes}, which is not a multiple of the 16-byte unit the unpacker addresses; the element is not placeable",
                    ttStatus::TT_ERROR_BUFFER_OFFSET_OVERFLOW,
                    if scalar { "scalar" } else { "column" },
                );
                return Err(ttStatus::TT_ERROR_BUFFER_OFFSET_OVERFLOW);
            }
            Ok((bytes, None))
        }
        _ => {
            // A run-time index: `index * page_units`, added to the same base.
            // The index register stays taken: two operands of one op need two
            // distinct pages, and the caller's pool is what keeps them apart.
            let index = scratch.take()?;
            let mut ops = Vec::new();
            scalar_with(k, &mut ops, param, loops, offset, index, scratch, &COMPUTE_INDEX, plan, &m.cbs)?;
            // The encoder adds a run-time page index *after* turning the base
            // into the interface's 16-byte units, so the register holds the
            // index scaled by the page's units.
            let scale = scratch.take()?;
            if narrow && rows_per_page > 1 {
                // The row's byte inside its page, then its page's bytes:
                // `row_within` over the low five bits, as on the copy side.
                let row = scratch.take()?;
                ops.push(Op::li(scale, rows_per_page));
                ops.push(Op::i_arith(IOp::Rem, row, index, scale));
                let page_index = scratch.take()?;
                ops.push(Op::i_arith(IOp::Div, page_index, index, scale));
                ops.push(Op::li(scale, page_bytes));
                ops.push(Op::i_arith(IOp::Mul, page_index, page_index, scale));
                // `row_within`: ((row % 32) / 16) * (2 * face) + (row % 16) * row_bytes.
                let sixteen = scratch.take()?;
                ops.push(Op::li(sixteen, 16));
                let pair = scratch.take()?;
                ops.push(Op::i_arith(IOp::Div, pair, row, sixteen));
                ops.push(Op::li(sixteen, 2 * face));
                ops.push(Op::i_arith(IOp::Mul, pair, pair, sixteen));
                ops.push(Op::li(sixteen, 16));
                let low = scratch.take()?;
                ops.push(Op::i_arith(IOp::Rem, low, row, sixteen));
                ops.push(Op::li(sixteen, row_bytes));
                ops.push(Op::i_arith(IOp::Mul, low, low, sixteen));
                ops.push(Op::i_arith(IOp::Add, low, low, pair));
                ops.push(Op::i_arith(IOp::Add, index, low, page_index));
                scratch.give(low);
                scratch.give(pair);
                scratch.give(sixteen);
                scratch.give(row);
                scratch.give(page_index);
                ops.push(Op::li(scale, 16));
                ops.push(Op::i_arith(IOp::Div, index, index, scale));
            } else if scalar && page_unit != crate::dtype::RegShape::Tile {
                // A scalar index names elements, so the byte offset is
                // `index * element_bytes`; the register counts 16-byte units,
                // so it is expressible only when that offset is a multiple of
                // sixteen. `Kernel::alignment` proves it from the index's
                // stride (`%ln = %v * 4` of 4-byte elements is 16 a step) and
                // refuses a bare induction variable.
                let stride = k.alignment(offset).saturating_mul(el);
                if stride % 16 != 0 {
                    eprintln!(
                        "libskamandros: {}: a scalar access names an element of a {dtype:?} page whose byte offset is a multiple of only {stride}, not the 16 bytes the unpacker addresses; the element is not placeable",
                        ttStatus::TT_ERROR_BUFFER_OFFSET_OVERFLOW,
                    );
                    return Err(ttStatus::TT_ERROR_BUFFER_OFFSET_OVERFLOW);
                }
                ops.push(Op::li(scale, el));
                ops.push(Op::i_arith(IOp::Mul, index, index, scale));
                ops.push(Op::li(scale, 16));
                ops.push(Op::i_arith(IOp::Div, index, index, scale));
            } else if scalar || column && page_unit == crate::dtype::RegShape::Tile {
                // An element or column inside a tile page sits at the tiled
                // order's byte; nothing names one at a run-time index yet.
                eprintln!(
                    "libskamandros: {}: a run-time {} index into a tile page has no byte placement yet",
                    ttStatus::TT_TODO_ACCESS_SHAPE,
                    if scalar { "scalar" } else { "column" },
                );
                return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
            } else {
                ops.push(Op::li(scale, page_bytes / 16));
                ops.push(Op::i_arith(IOp::Mul, index, index, scale));
            }
            for op in ops {
                m.push(core, op);
            }
            scratch.give(scale);
            Ok((0, Some(index)))
        }
    }
}

/// `SrcA op SrcB -> DstId` with `SrcB` broadcast: tt-metal's
/// `eltwise_binary_configure_addrmod` and its `ELWADD`/`ELWSUB`/`ELWMUL` MOP.
/// The tile is `SrcA` and the narrow value `SrcB`; `ADDR_MOD_0` steps `SrcA` and
/// `DstId` eight rows per instruction and, except for a row or scalar broadcast,
/// steps `SrcB` too, and the end op hands both banks back.
///
/// Both operands are unpacked from L1 pages: a `load`'s page, or the compiler's
/// staged page for a computed value (or for an `acc`, which an FPU op never
/// reads from `DstId`).
pub(super) fn fpu_broadcast(
    m: &mut Kernel,
    k: &Kernel,
    plan: &Plan,
    alloc: &Alloc,
    acc_mask: &BTreeMap<OpId, PackMask>,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    value: crate::kernel::OpId,
    op: BOp,
    tile: crate::kernel::OpId,
    narrow: crate::kernel::OpId,
    bcast: Bcast,
    at: OpId,
    target: Target,
) -> Result<(), ttStatus> {
    let mut scratch = Pool::new(&SCRATCH);
    let (cb_a, stage_a, page_a, extra_a) = fpu_page(m, k, plan, param, loops, tile, at, ttStatus::TT_TODO_BROADCAST, &mut scratch)?;
    let (cb_b, stage_b, page_b, extra_b) = fpu_page(m, k, plan, param, loops, narrow, at, ttStatus::TT_TODO_BROADCAST, &mut scratch)?;
    if stage_a {
        stage(m, k, alloc, acc_mask, tile, cb_a)?;
    }
    if stage_b {
        stage(m, k, alloc, acc_mask, narrow, cb_b)?;
    }
    let dt_a = k.dtype(tile);
    let dt_b = k.dtype(narrow);
    let out = dst_reg(alloc, owner(k, value))?;
    // The `Src` banks are filled from the pages the unpacker owns.
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, Op::CbWait { cb, n: 1 });
        }
    }
    // One face is two instructions of eight rows. `ELWMUL` is the Matrix
    // Unit's *sliced* multiply: one pass takes the top four mantissa bits of
    // each operand and each further phase adds the next slice into the same
    // `DstId` rows, so a single pass is a five-bit product. tt-metal's
    // `MathFidelity` counts those passes and its softmax configures `HiFi4`;
    // `ELWADD`/`ELWSUB` are one pass at any fidelity, which is why only the
    // multiply repeats.
    //
    // Quasar then applies `math_fidelity_schedule` (`cmath_common.h:45-78`),
    // which drops the passes the register formats cannot use: a `Tf32` `Src`
    // carries every low mantissa bit, a `Float16_b` one carries none, so a bf16
    // operand takes away the phase that would read it (qsr checks exactly
    // this: `check_fidelity_phase: fidelity_phase=1 src_a_fmt=5 ... one phase
    // covers SrcA`). Blackhole's `Src` has no per-format phase count — every
    // pass slices the same registers — so it keeps the requested `HiFi4`.
    // tt-metal's `has_low_mantissa` (`tt_llk_quasar/common/inc/cmath_common.h:53-54`):
    // Float16, Tf32 and Float32 carry low mantissa bits, Float16_b/bf16 carries
    // none. The wide Src formats this lowering produces are `F32` and `Tf32` (an
    // operand `cast ... to tf32` is a Tf32 register, not F32), so both count.
    let wide = |dt: crate::dtype::DType| matches!(dt, crate::dtype::DType::F32 | crate::dtype::DType::Tf32);
    let phases: u32 = match target {
        Target::Blackhole => {
            if !matches!(op, BOp::Mul) {
                1
            } else {
                4
            }
        }
        Target::Quasar => {
            if !matches!(op, BOp::Mul) {
                1
            } else if wide(dt_a) && wide(dt_b) {
                4
            } else if wide(dt_a) || wide(dt_b) {
                2
            } else {
                1
            }
        }
    };
    // `math_fidelity_schedule`'s `phase_increment` (`cmath_common.h:72-74`): the
    // fidelity counter steps by 1 when SrcA is wide, by 2 when a narrow SrcA
    // skips the phase-1 read its mantissa does not carry, and is unused at one
    // phase. Only the Quasar arm reads it; Blackhole keeps its requested HiFi4.
    let phase_increment: u32 = if phases == 1 {
        0
    } else if wide(dt_a) {
        1
    } else {
        2
    };
    // The counters start at 0 and `ADDR_MOD_0` steps `SrcA` and `DstId` eight
    // rows per instruction, and `SrcB` too unless the broadcast holds it still.
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
    // The two chips' unpackers hand the broadcast over differently: Quasar has
    // no `Src` destination-face counter and hands each bank back on the ELW
    // itself, while Blackhole's `SETADCZW` names both faces and its `SETRWC`
    // clears the banks between them. The Quasar arm is tt-metal's
    // `llk_unpack_binary_broadcast_operands.h` / `llk_math_eltwise_binary_broadcast.h`
    // pair, op for op.
    match target {
        Target::Quasar => {
            // `_llk_math_eltwise_binary_broadcast_addrmod_`
            // (`llk_math_eltwise_binary_broadcast.h:129-166`), slot for slot:
            //
            // - 0: eight `SrcA` rows, `SrcB` eight rows only for a column broadcast,
            //   and the fidelity phase cleared once the multiply's passes are done.
            // - 1: the counters go back to 0 and the phase is cleared — the last
            //   instruction of the fold.
            // - 2: a column broadcast's face start: `SrcA` moves, `SrcB`'s counter
            //   clears so the next face reads its own row 0.
            // - 3: no counter moves, only the next fidelity phase.
            //
            // `DstId` never moves here: the eight-row band is the instruction's own
            // operand, so the counter stays where the fold started.
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_AB_SEC0_SrcAIncr, 8),
                    (
                        thread::ADDR_MOD_AB_SEC0_SrcBIncr,
                        match bcast {
                            Bcast::Col => 8u16,
                            Bcast::Row | Bcast::Scalar => 0,
                            Bcast::None => {
                                return Err(crate::status::internal_bug("lower: the FPU broadcast has no broadcast mode"));
                            }
                        },
                    ),
                    (thread::ADDR_MOD_AB_SEC0_SrcBClear, 0),
                    (thread::ADDR_MOD_AB_SEC0_SrcAClear, 0),
                ])?,
            );
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_DST_SEC0_DestIncr, 0),
                    (thread::ADDR_MOD_DST_SEC0_DestCR, 0),
                    (thread::ADDR_MOD_DST_SEC0_FidelityClear, u16::from(phases > 1)),
                ])?,
            );
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_AB_SEC1_SrcAIncr, 0),
                    (thread::ADDR_MOD_AB_SEC1_SrcBIncr, 0),
                    (thread::ADDR_MOD_AB_SEC1_SrcBClear, 1),
                    (thread::ADDR_MOD_AB_SEC1_SrcAClear, 1),
                ])?,
            );
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_DST_SEC1_DestIncr, 0),
                    (thread::ADDR_MOD_DST_SEC1_DestCR, 0),
                    (thread::ADDR_MOD_DST_SEC1_FidelityClear, 1),
                ])?,
            );
            if bcast == Bcast::Col {
                m.push(
                    Core::Math,
                    thread_word(&[
                        (thread::ADDR_MOD_AB_SEC2_SrcAIncr, 8),
                        (thread::ADDR_MOD_AB_SEC2_SrcBIncr, 0),
                        (thread::ADDR_MOD_AB_SEC2_SrcBClear, 1),
                        (thread::ADDR_MOD_AB_SEC2_SrcAClear, 0),
                    ])?,
                );
                m.push(
                    Core::Math,
                    thread_word(&[
                        (thread::ADDR_MOD_DST_SEC2_DestIncr, 0),
                        (thread::ADDR_MOD_DST_SEC2_DestCR, 0),
                        (thread::ADDR_MOD_DST_SEC2_FidelityClear, 1),
                    ])?,
                );
            }
            if phases > 1 {
                m.push(
                    Core::Math,
                    thread_word(&[
                        (thread::ADDR_MOD_AB_SEC3_SrcAIncr, 0),
                        (thread::ADDR_MOD_AB_SEC3_SrcBIncr, 0),
                        (thread::ADDR_MOD_AB_SEC3_SrcBClear, 0),
                        (thread::ADDR_MOD_AB_SEC3_SrcAClear, 0),
                    ])?,
                );
                m.push(
                    Core::Math,
                    thread_word(&[
                        (thread::ADDR_MOD_DST_SEC3_DestIncr, 0),
                        (thread::ADDR_MOD_DST_SEC3_DestCR, 0),
                        (thread::ADDR_MOD_DST_SEC3_FidelityIncr, phase_increment as u16),
                    ])?,
                );
            }
            // The section is written, never accumulated into; `reg_sync` places the wait
            // for a packer that still reads it.
            // `ELWMUL`'s word carries bit 21 set, so the hardware accumulates into the
            // destination (tt-isa's measured encoding; `ELWADD`/`ELWSUB` overwrite).
            // That is also how the four fidelity phases add up, so the result section is
            // zeroed first and the phases accumulate onto nothing.
            if matches!(op, BOp::Mul) {
                m.push(Core::Math, Op::lane_const(LRegId(0), 0.0f32.to_bits()));
                for row in (0..DST_ROWS).step_by(2) {
                    m.push(
                        Core::Math,
                        Op::sfpstore(
                            LRegId(0),
                            out,
                            row,
                            if m.dst_is_16_bit {
                                crate::dtype::DType::Bf16
                            } else {
                                crate::dtype::DType::F32
                            },
                        ),
                    );
                }
            }
            // `SrcA`: one face per turn, inside the same face loop as `SrcB`, which
            // is tt-metal blackhole's row-broadcast MOP: its inner-loop body is
            // `unpack_srcb` then `srca_op`, and `srca_op` advances `SrcA`'s face
            // (`llk_unpack_AB.h:103-110`, `unpack_srca` carries the z increment 1).
            // Unpacking the whole tile once leaves the math waiting for the faces
            // after the first: the unpacker's data-valid is per face.
            for face in 0..4u32 {
                m.push(Core::Unpack, Op::setadczw(true, false, Some(face), Some(0), None, None));
                m.push(Core::Unpack, Op::unpack_config(0, true, dt_a, false, false, 0));
                push_unpack_base(m, cb_a, 0, page_a, extra_a)?;
                m.push(
                    Core::Unpack,
                    Op::Unpacr {
                        unit: 0,
                        count: FACE_ELEMENTS,
                        // `flip_src` is `SrcB`'s face order: tt-metal's AB MOP passes
                        // it clear and lets the z field choose the face
                        // (`llk_unpack_AB.h:82-83`).
                        flip: false,
                        addr_mode: 0,
                    },
                );
            }
            // Which page face of the narrow value `SrcA`'s face reads, and how many
            // faces the unpacker posts. A row's faces 0 and 1 hold the row's two halves
            // and serve the tile's faces two at a time; a column's faces 0 and 2 hold
            // its two halves and each serves a pair of face rows; a scalar is one element,
            // posted once (`srcb_face_index`, `llk_unpack_binary_broadcast_operands.h:45-58`).
            let b_face = |face: u32| match bcast {
                Bcast::Row => face & 1,
                Bcast::Col => face & !1,
                Bcast::Scalar | Bcast::None => 0,
            };
            let srcb_posts = if bcast == Bcast::Scalar { 1 } else { 4 };
            // One face is two instructions of eight rows. `ELWMUL` is the Matrix
            // Unit's *sliced* multiply: one pass takes the top four mantissa bits of
            // each operand and each further phase adds the next slice into the same
            // `DstId` rows, so a single pass is a five-bit product. tt-metal's
            // `MathFidelity` counts those passes and its softmax configures
            // `HiFi4`; `ELWADD`/`ELWSUB` are one pass at any fidelity, which is why
            // only the multiply repeats. The last pass clears the phase.
            //
            // Quasar then applies `math_fidelity_schedule` (`cmath_common.h:45-78`),
            // which drops the passes the register formats cannot use: a `Tf32` `Src`
            // carries every low mantissa bit, a `Float16_b` one carries none, so a
            // bf16 operand takes away the phase that would read it (qsr checks
            // exactly this: `check_fidelity_phase: fidelity_phase=1 src_a_fmt=5 ...
            // one phase covers SrcA`). Blackhole's `Src` has no per-format phase
            // count — every pass slices the same registers — so it keeps the
            // requested `HiFi4`.
            for face in 0..4u32 {
                // `SrcB`: this face's broadcast face, into the bank's face 0 — the one
                // face the math re-reads (`llk_unpack_binary_broadcast_operands.h:130-142`:
                // `UNPACR1_FACE(0 /*DstId Face Idx*/, srcb_face_index(face), ...)`).
                if face < srcb_posts {
                    m.push(
                        Core::Unpack,
                        Op::Setadczw {
                            w0: None,
                            w1: None,
                            u0: false,
                            u1: true,
                            // Unit 1's face is `z1`: the encoder records it in the
                            // unpacker's face state. Writing it into `z0` (unit 0's
                            // slot, disabled here) left `SrcB` reading face 0 for
                            // every face, and the math waited for the face it never
                            // came (`Setadczw`'s `u0`/`u1` are write enables).
                            z0: None,
                            z1: Some(b_face(face)),
                        },
                    );
                    m.push(Core::Unpack, Op::unpack_config(1, true, dt_b, false, false, 0));
                    push_unpack_base(m, cb_b, 1, page_b, extra_b)?;
                    // tt-metal's `_llk_unpack_binary_broadcast_operands_`
                    // (`llk_unpack_binary_broadcast_operands.h:120`): one
                    // `TT_UNPACR1_FACE(0 /*Dst_Face_Idx*/, srcb_face_index(face),
                    // 0, 0, buf_desc_id, 1 /*Set_Dvalid*/)` per face. The
                    // destination is always the bank's face 0 — the one face the
                    // math re-reads — the source is this turn's broadcast face (a
                    // row's page keeps its two halves in faces 0 and 1, a
                    // column's in 0 and 2, `srcb_face_index`), and `Set_Dvalid`
                    // publishes the bank on every post: the ELW's per-face
                    // `CLR_SRCB_VLD` is what spends it.
                    m.push(Core::Unpack, Op::UnpacrFace { unit: 1, dst_face: 0, src_face: b_face(face) as u8, dvalid: true });
                }
                for half in 0..2u32 {
                    for phase in 0..phases {
                        let last_phase = phase + 1 == phases;
                        let last_half = half == 1;
                        // The address modifiers are tt-metal's
                        // (`_llk_math_eltwise_binary_broadcast_addrmod_`): the phase
                        // steps only the fidelity counter (3); the last instruction of a
                        // face steps `SrcA` and clears `SrcB`'s counter — a column's
                        // counter moves within the face, a row's does not (0, or 2 for a
                        // column); and the last face hands both banks back and resets
                        // their counters (1).
                        let addr_mod = if last_phase && last_half {
                            if face == 3 {
                                1
                            } else if bcast == Bcast::Col {
                                2
                            } else {
                                0
                            }
                        } else if last_phase {
                            0
                        } else {
                            3
                        };
                        // tt-metal's quasar `llk_math_eltwise_binary_broadcast.h:91-97`:
                        // every face's last inner-loop ELW clears `SrcB`'s dvalid
                        // (`CLR_SRCB_VLD` = 2, `set_last_inner_loop_instr`), and the
                        // last face's last ELW clears both banks
                        // (`CLR_SRCAB_VLD` = 3, `set_last_outer_loop_instr`,
                        // `eltwise_binary_op_clr_srcAB_valid`). `Bcast::None` keeps the
                        // full clear on every face.
                        let clear = if last_phase && last_half {
                            match bcast {
                                Bcast::None => 3,
                                _ if face == 3 => 3,
                                _ => 2,
                            }
                        } else {
                            0
                        };
                        m.push(
                            Core::Math,
                            Op::Elw {
                                op: match op {
                                    BOp::Add => ElwOp::Add,
                                    BOp::Sub => ElwOp::Sub,
                                    BOp::Mul => ElwOp::Mul,
                                    other => {
                                        return Err(crate::status::internal_bug(format_args!("lower: an SFPU broadcast of {other:?}")));
                                    }
                                },
                                bcast,
                                addr_mod,
                                clear,
                                // A multiply's passes after the first add into the
                                // rows the first one wrote.
                                accum: matches!(op, BOp::Mul) && phase > 0,
                                reg: out,
                                at: 16 * face + 8 * half,
                                src_banks: 3,
                            },
                        );
                    }
                }
            }
        }
        Target::Blackhole => {
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_AB_SEC0_SrcAIncr, 8),
                    (
                        thread::ADDR_MOD_AB_SEC0_SrcBIncr,
                        match bcast {
                            Bcast::Col => 8u16,
                            Bcast::Row | Bcast::Scalar => 0,
                            Bcast::None => {
                                return Err(crate::status::internal_bug("lower: the FPU broadcast has no broadcast mode"));
                            }
                        },
                    ),
                    (thread::ADDR_MOD_AB_SEC0_SrcBClear, 0),
                    (thread::ADDR_MOD_AB_SEC0_SrcAClear, 0),
                ])?,
            );
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_DST_SEC0_DestIncr, 0),
                    (thread::ADDR_MOD_DST_SEC0_DestCR, 0),
                    // `ADDR_MOD_0` carries no fidelity move: the phase persists across
                    // the eight-row pair and is stepped by the pair's second instruction
                    // (`llk_math_eltwise_binary.h:44-48`).
                    (thread::ADDR_MOD_DST_SEC0_FidelityClear, 0),
                ])?,
            );
            // `ADDR_MOD_2` (`llk_math_eltwise_binary.h:54-57`): the phase hands the
            // banks back — both source counters clear so the phase re-reads the face
            // from its base — the `DstId` counter reloads from the address register, and
            // the fidelity counter steps. Without the clears, a second pass over the
            // same bank waits on a data-valid the unpacker has already spent.
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_AB_SEC1_SrcAIncr, 0),
                    (thread::ADDR_MOD_AB_SEC1_SrcBIncr, 0),
                    (thread::ADDR_MOD_AB_SEC1_SrcBClear, 1),
                    (thread::ADDR_MOD_AB_SEC1_SrcAClear, 1),
                ])?,
            );
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_DST_SEC1_DestIncr, 0),
                    (thread::ADDR_MOD_DST_SEC1_DestCR, 1),
                    (thread::ADDR_MOD_DST_SEC1_FidelityIncr, 1),
                ])?,
            );
            // `ADDR_MOD_3` (`llk_math_eltwise_binary.h:59-63`): the last phase of a
            // face. The banks go back for the next face's unpack, `DstId` takes the next
            // face's eight rows, and the fidelity counter clears so the next face
            // starts at its first slice.
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_AB_SEC2_SrcAIncr, 0),
                    (thread::ADDR_MOD_AB_SEC2_SrcBIncr, 0),
                    (thread::ADDR_MOD_AB_SEC2_SrcBClear, 1),
                    (thread::ADDR_MOD_AB_SEC2_SrcAClear, 1),
                ])?,
            );
            m.push(
                Core::Math,
                thread_word(&[
                    (thread::ADDR_MOD_DST_SEC2_DestIncr, 8),
                    (thread::ADDR_MOD_DST_SEC2_DestCToCR, 1),
                    (thread::ADDR_MOD_DST_SEC2_FidelityClear, 1),
                ])?,
            );
            // The section is written, never accumulated into; `reg_sync` places the wait
            // for a packer that still reads it.
            // `ELWMUL`'s word carries bit 21 set, so the hardware accumulates into the
            // destination (tt-isa's measured encoding; `ELWADD`/`ELWSUB` overwrite).
            // That is also how the four fidelity phases add up, so the result section is
            // zeroed first and the phases accumulate onto nothing.
            if matches!(op, BOp::Mul) {
                m.push(Core::Math, Op::lane_const(LRegId(0), 0.0f32.to_bits()));
                for row in (0..DST_ROWS).step_by(2) {
                    m.push(
                        Core::Math,
                        Op::sfpstore(
                            LRegId(0),
                            out,
                            row,
                            if m.dst_is_16_bit {
                                crate::dtype::DType::Bf16
                            } else {
                                crate::dtype::DType::F32
                            },
                        ),
                    );
                }
            }
            for face in 0..4u32 {
                m.push(Core::Unpack, Op::setadczw(true, false, Some(face), None, None, None));
                m.push(Core::Unpack, Op::unpack_config(0, true, dt_a, false, false, 0));
                push_unpack_base(m, cb_a, 0, page_a, extra_a)?;
                m.push(Core::Unpack, Op::unpacr(0, FACE_ELEMENTS, true, 0));
                // `SrcB`: the page face the FPU reads for `SrcA`'s face. A narrow
                // value's page keeps only its own part, so both halves of the tile read
                // the same face: a row's faces 0 and 1 (row 0) serve the tile's four
                // faces two at a time, and a column's faces 0 and 2 (column 0) serve
                // each pair of face rows.
                let b_face = match bcast {
                    Bcast::Row => face & 1,
                    Bcast::Col => face & !1,
                    Bcast::Scalar => 0,
                    Bcast::None => {
                        return Err(crate::status::internal_bug("lower: the FPU broadcast has no broadcast mode"));
                    }
                };
                m.push(Core::Unpack, Op::setadczw(false, true, Some(b_face), None, None, None));
                m.push(Core::Unpack, Op::unpack_config(1, true, dt_b, false, false, 0));
                push_unpack_base(m, cb_b, 1, page_b, extra_b)?;
                m.push(Core::Unpack, Op::unpacr(1, FACE_ELEMENTS, true, 0));
                // tt-metal's blackhole MOP is a phase loop whose body is the face's
                // eight-row pair (`eltwise_binary_configure_mop_standard`,
                // `llk_math_eltwise_binary.h:168-192`): the pair's first instruction
                // steps `SrcA`/`DstId` eight rows with `ADDR_MOD_0`, and its second is the
                // phase's end — `ADDR_MOD_2` hands the banks back and steps the fidelity
                // counter, and the face's last phase uses `ADDR_MOD_3`, which also
                // clears it. The clears are what let the same face be read again for the
                // next slice: without them the bank's data-valid is spent.
                for phase in 0..phases {
                    let last_phase = phase + 1 == phases;
                    for half in 0..2u32 {
                        let last_half = half == 1;
                        let addr_mod = if !last_half {
                            0
                        } else if last_phase {
                            2
                        } else {
                            1
                        };
                        // tt-metal's blackhole `llk_math_eltwise_binary.h:142` chooses
                        // one clear for the whole instruction: `CLR_AB` for a plain or
                        // row-broadcast binary op, `CLR_A` for a column or scalar
                        // broadcast, applied at the end of every face's MOP.
                        let clear = if last_phase && last_half {
                            match bcast {
                                Bcast::Row | Bcast::None => 3,
                                Bcast::Col | Bcast::Scalar => 1,
                            }
                        } else {
                            0
                        };
                        m.push(
                            Core::Math,
                            Op::Elw {
                                op: match op {
                                    BOp::Add => ElwOp::Add,
                                    BOp::Sub => ElwOp::Sub,
                                    BOp::Mul => ElwOp::Mul,
                                    other => {
                                        return Err(crate::status::internal_bug(format_args!("lower: an SFPU broadcast of {other:?}")));
                                    }
                                },
                                bcast,
                                addr_mod,
                                clear,
                                // A multiply's passes after the first add into the
                                // rows the first one wrote.
                                accum: matches!(op, BOp::Mul) && phase > 0,
                                reg: out,
                                at: 16 * face + 8 * half,
                                src_banks: 3,
                            },
                        );
                    }
                }
                // `SETRWC(CLR_AB, .., SET_AB)`: the banks go back before the next
                // face's unpack, which is the only way the unpacker may refill them
                // (tt-metal's reduce clears after every face for the same reason). The
                // unpacker refills each face from the bank's start, so the counters stay
                // at 0 and the `SFPU` afterwards addresses `DstId` relative to 0.
                m.push(Core::Math, Op::setrwc(0, 0, 0, true, true, false));
            }
        }
    }
    // The counters are back to 0 for the `SFPU`, which addresses `DstId` relative
    // to them.
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, Op::CbPop { cb, n: 1 });
        }
    }
    Ok(())
}

/// Pack a computed value's `DstId` rows into the compiler's page for it, so the
/// FPU can read it from `Src`. This is the store path's circular-buffer operation without a
/// caller buffer: the math core publishes the section, the packer drains it
/// into the page and publishes the page, and the unpacker waits for that page.
pub(super) fn stage(
    m: &mut Kernel,
    k: &Kernel,
    alloc: &Alloc,
    acc_mask: &BTreeMap<OpId, PackMask>,
    value: crate::kernel::OpId,
    cb: CbId,
) -> Result<(), ttStatus> {
    let id = owner(k, value);
    let dtype = k.dtype(id);
    m.push(Core::Pack, Op::CbReserve { cb, n: 1 });
    m.push(Core::Pack, Op::set_pack_config(dtype, acc_mask[&id], false));
    m.push(Core::Pack, Op::set_pack_offset(dst_reg(alloc, id)?, 0));
    push_pack_base(m, cb, 0, None)?;
    m.push(Core::Pack, Op::pack_rows(DST_ROWS, true));
    m.push(Core::Pack, Op::CbPush { cb, n: 1 });
    Ok(())
}

/// The `DstId` rows an SFPU body walks. An instruction covers 32 lanes, two
/// 16-element rows, so a tile is its 64 rows two at a time. A row lives in the
/// first row pair only — 32 elements in rows 0 and 1. A column has no lane layout
/// yet: its 32 elements sit in one lane column, which the lane bodies do not walk.
pub(super) fn sfp_rows(shape: RegShape, at: OpId) -> Result<Vec<u32>, ttStatus> {
    Ok(match shape {
        RegShape::Tile => (0..DST_ROWS).step_by(2).collect(),
        // One `SFPLOAD` covers four `DstId` rows × eight columns (even or
        // odd), so a row body's 32 elements need both halves: the even
        // columns at `row` and the odd columns at `row + 2`. A tile walks
        // all sixteen row pairs this way; a row walks its one pair.
        RegShape::Row => vec![0, 2],
        RegShape::Column => {
            let _ = at;
            eprintln!(
                "libskamandros: {}: lane body at {at} over {shape:?}: a column has no row walk (its 32 elements are one lane column)",
                ttStatus::TT_TODO_ACCESS_SHAPE
            );
            return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
        }
        RegShape::Scalar => {
            let _ = at;
            eprintln!("libskamandros: {}: lane body at {at} over {shape:?}: a scalar has no DstId row", ttStatus::TT_ERROR_SCALAR_NO_ROWS);
            return Err(ttStatus::TT_ERROR_SCALAR_NO_ROWS);
        }
        // A lane body walks one tile; a block is a repeat of tile bodies, which
        // its own caller emits, and a run has no lane walk yet.
        RegShape::RowRun { .. } | RegShape::Block { .. } => {
            let _ = at;
            eprintln!(
                "libskamandros: {}: lane body at {at} over {shape:?}: a block is one tile body per caller, a run one row pair per row",
                ttStatus::TT_TODO_ACCESS_SHAPE
            );
            return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
        }
    })
}

pub(super) fn rows_of(shape: RegShape, at: OpId) -> Result<u32, ttStatus> {
    match shape {
        RegShape::Scalar => {
            let _ = at;
            eprintln!("libskamandros: {}: rows at {at} over {shape:?}: a scalar occupies no DstId row", ttStatus::TT_ERROR_SCALAR_NO_ROWS);
            Err(ttStatus::TT_ERROR_SCALAR_NO_ROWS)
        }
        RegShape::Row | RegShape::Column => Ok(2),
        RegShape::Tile => Ok(DST_ROWS),
        // A run would walk `m` row pairs, but no datapath reads one yet.
        RegShape::RowRun { .. } => {
            let _ = at;
            eprintln!("libskamandros: {}: rows at {at} over {shape:?}: a run has no DstId row walk", ttStatus::TT_TODO_ACCESS_SHAPE);
            Err(ttStatus::TT_TODO_ACCESS_SHAPE)
        }
        // A block's pages are tiles: one page per call.
        RegShape::Block { .. } => Ok(DST_ROWS),
    }
}

/// The `DstId` register a value lives in. A bitcast has no home of its own, so
/// the caller passes the owning definition ([`owner`]).
pub(super) fn dst_reg(alloc: &Alloc, value: OpId) -> Result<DstId, ttStatus> {
    match alloc.place_of(value) {
        Some(reg) => Ok(reg),
        None => Err(crate::status::internal_bug(format_args!("lower: value {value} has no `DstId`"))),
    }
}

/// The machine IR's id of a cb. The cb ids were minted by `prepare`, which
/// also bounds their count by the interface table's.
pub(super) fn cb_id(cb: CbId) -> CbId {
    cb
}

/// The L1 address of the page a lane index reads its bases out of, and the width
/// of one element there: the page the `load` names, on a one-page cb. A deeper
/// cb's pointer moves at run time, so its page is refused rather than read
/// from one that only happens to be there.
pub(super) fn index_page(k: &Kernel, plan: &Plan, cbs: &crate::slab::Slab<CbId, crate::kernel::Cb>, value: OpId) -> Result<(u32, u32), ttStatus> {
    let (buffer, offset) = match *k.at(value) {
        Op::Load { buffer, offset, .. } => (buffer, offset),
        _ => {
            eprintln!("libskamandros: {}: lane base page of {value}: {:?} is not a load", ttStatus::TT_TODO_MULTI_LANE, k.at(value));
            return Err(ttStatus::TT_TODO_MULTI_LANE);
        }
    };
    let (dtype, len) = match *k.at(buffer) {
        Op::CbId { dtype, len, .. } => (dtype, len),
        _ => {
            eprintln!("libskamandros: {}: lane base page {value} loads from {buffer}, which is {:?}, not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(buffer));
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    if len != 1 {
        let _ = (value, len);
        eprintln!("libskamandros: {}: lane base page {value} names a cb of {len} pages; a mover reads a one-page cb", ttStatus::TT_TODO_LOOP_ADDRESS);
        return Err(ttStatus::TT_TODO_LOOP_ADDRESS);
    }
    let cb = *plan.cb.get(&buffer).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let cb = cbs.get(cb).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let el = dtype.bytes();
    let units = k.const_i32(offset).and_then(|n| u32::try_from(n).ok()).ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
    let bytes = units.checked_mul(el).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    let base = cb.base.checked_add(bytes).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    Ok((base, el))
}

/// The bytes of one page of a cb, for a block's per-tile page step.
pub(super) fn cb_page_bytes(m: &Kernel, cb: CbId) -> Result<u32, ttStatus> {
    m.cbs.get(cb).map(|info| info.page_bytes).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)
}

/// A tile's place inside a block: the block's base page plus `tiles` pages,
/// or, for a page index the program computes at run time, the same step added
/// into the index register the unpacker already holds. `tmp` is the compute
/// role's own scratch (the three threads have separate register files).
pub(super) fn tile_page(base: u32, extra: Option<u8>, tile: u32, page_bytes: u32) -> (u32, Option<u8>) {
    // A block's pages are consecutive from the first: the tile's page is a
    // constant byte offset past it, which `SETUNPACKBASE`/`SETPACKBASE` add to
    // the cb's page pointer. The run-time page index, when there is one,
    // stays the register `page_offset` computed -- one register for the whole
    // block, never a per-tile accumulation in a register the encoder owns.
    (base + tile * page_bytes, extra)
}

/// One tile page into a `DstId` region: the unpacker's destination, its `Z`
/// plane, its element run and the page, then the request. The seed and the
/// block reload share it; tt-metal's `unpack_tile<...>` is the same sequence.
pub(super) fn unpack_tile(m: &mut Kernel, cb: CbId, dtype: DType, elements: u32, page_offset: u32, page_extra: Option<u8>, reg: DstId) -> Result<(), ttStatus> {
    m.push(Core::Unpack, Op::Setdst { reg });
    m.push(Core::Unpack, Op::setadczw(true, false, Some(0), None, None, None));
    m.push(Core::Unpack, Op::setadcx(0, 0, elements));
    m.push(Core::Unpack, Op::unpack_config(0, false, dtype, false, false, 0));
    push_unpack_base(m, cb, 0, page_offset, page_extra)?;
    m.push(Core::Unpack, Op::unpacr(0, elements, false, 0));
    Ok(())
}

/// A bf16 tile into a 32-bit `DstId`: the page enters `SrcA` as bf16 and
/// `MOVA2D` widens it. tt-lang's `copy_tile` casts the same way
/// (`llk_math_eltwise_unary_sfpu_typecast` has no SFPU kernel for that pair).
pub(super) fn widen_tile(m: &mut Kernel, cb: CbId, dtype: DType, elements: u32, page_offset: u32, page_extra: Option<u8>, reg: DstId) -> Result<(), ttStatus> {
    // The whole page at once: one `Z` plane per face, the
    // descriptor's four faces, 64 `SrcA` rows.
    m.push(Core::Unpack, Op::setadczw(true, false, Some(0), None, None, None));
    m.push(Core::Unpack, Op::unpack_config(0, true, dtype, false, false, 0));
    push_unpack_base(m, cb, 0, page_offset, page_extra)?;
    m.push(
        Core::Unpack,
        Op::Unpacr {
            unit: 0,
            count: elements,
            // `UNPACR`'s bit 6: `Set_Data_Valid` on
            // Blackhole (ttsim's schema and tt-metal's LLK
            // argument), the bank handover the math's
            // `MOVA2D` waits for. Without it the Matrix
            // Unit stalls forever on an invalid bank.
            flip: true,
            addr_mode: 0,
        },
    );
    // The `Src` row counter starts at zero, as the unpack's
    // own destination does.
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
    // `MOVA2D` runs under address modifier 0, which names no
    // stepping: every band reads `Src` rows `8 * band` and lands
    // them in `DstId` rows `8 * band`. A stale modifier left behind
    // by an earlier op (an FPU broadcast's per-face stepping, a
    // matmul's K walk) would advance the `Src`/`DstId` counters on
    // every move instead, so the bands land shifted — on ttsim the
    // fourth band reads past the bank (`src_a_row=64`) and the
    // launch is refused, on silicon the later bands read zeros and
    // the widened tile comes back with only its first face. The
    // section is re-established here, once, rather than trusted.
    m.push(
        Core::Math,
        thread_word(&[
            (thread::ADDR_MOD_AB_SEC0_SrcAIncr, 0u16),
            (thread::ADDR_MOD_AB_SEC0_SrcAClear, 0),
            (thread::ADDR_MOD_AB_SEC0_SrcACR, 0),
            (thread::ADDR_MOD_AB_SEC0_SrcBIncr, 0),
            (thread::ADDR_MOD_AB_SEC0_SrcBClear, 0),
            (thread::ADDR_MOD_AB_SEC0_SrcBCR, 0),
        ])?,
    );
    m.push(
        Core::Math,
        thread_word(&[
            (thread::ADDR_MOD_DST_SEC0_DestIncr, 0u16),
            (thread::ADDR_MOD_DST_SEC0_DestClear, 0),
            (thread::ADDR_MOD_DST_SEC0_DestCR, 0),
            (thread::ADDR_MOD_DST_SEC0_DestCToCR, 0),
        ])?,
    );
    // `MOVA2D` moves eight rows per instruction, and a
    // 32-bit `DstId` holds a tile's 1024 elements in 64 rows.
    for band in 0..(DST_ROWS / 8) {
        m.push(Core::Math, Op::mova2d(false, 8 * band, 0, true, reg, 8 * band));
    }
    // `SETRWC(CLR_A)`: the `SrcA` bank goes back to the
    // unpacker now that the Matrix Unit has read it.
    m.push(Core::Math, Op::setrwc(0, 0, 0, true, false, false));
    Ok(())
}

/// The `ADDR_MOD` of each of the tile's sixteen `MVMUL`s, in tt-metal's order
/// (`matmul_configure_mop` for a full 32x32 tile, `llk_math_matmul.h:415-458`).
pub(super) const MATMUL_ORDER: [u32; 16] = [0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 5];

/// The Matrix Unit's address modifiers and fidelity state for a matmul tile,
/// written once per product (`matmul_configure_addrmod`,
/// `llk_math_matmul.h:52-372`).
///
/// `SrcA` holds the operand read across (in1, the page the unpacker
/// `haloize`s), `SrcB` the one read down (in0). `ADDR_MOD_0..5` walk their
/// counters by face: `0` steps the reused `SrcA` face and the next eight
/// destination rows, `1` the second half of `SrcA`'s face, `2` back to
/// `SrcA`'s face start and on to `SrcB`'s next face, `4` both sources on the
/// next face pair, `5` both back to their base and the fidelity phase on.
/// The destination's per-instruction row carries its position here, so the
/// destination fields are left at zero.
pub(super) fn matmul_config(m: &mut Kernel, b_transpose: bool, lofi: bool) -> Result<(), ttStatus> {
    // tt-metal's transposed `SrcA` reads the face pair the other way round.
    let (am1_srca, am4_srca) = if b_transpose { (32u16, 16u16) } else { (16, 32) };
    // `matmul_configure_addrmod` (`llk_math_matmul.h:52-372`), mod for mod and
    // in tt-metal's own order: `ADDR_MOD_0`, `5`, `1`, `2`, `4`, the A/B word
    // and the DST word of each. The destination fields are the recorded
    // payload's only positioning: its `MVMUL`s carry `dst_row = 0` and the
    // unit's counter walks the tile, eight rows an instruction, reloading
    // from the checkpoint at `ADDR_MOD_4` and clearing at `ADDR_MOD_5`
    // (`llk_math_matmul.h:83-135`).
    // The destination fields belong to the counter-driven form only; the
    // recorded words carry their `DstId` row (`at = 8*(i&7)`), exactly as
    // a per-instruction form would emit them, so the destination fields stay at
    // zero: the row is in the instruction, not in the unit's counter.
    for (ab, dst) in [
        // `ADDR_MOD_0`: `srcb += 8`, `dest += 8`.
        (
            vec![(thread::ADDR_MOD_AB_SEC0_SrcBIncr, 8)],
            // tt-metal's `ADDR_MOD_0` also steps `dest` by 8; the recorded
            // `MVMUL`s carry their own row, so the step stays zero and the
            // word is still written, or a stale word from an earlier program
            // would move the counter under the rows.
            vec![(thread::ADDR_MOD_DST_SEC0_DestIncr, 8)],
        ),
        // `ADDR_MOD_5`: both sources and the destination back to their
        // checkpoint, the fidelity phase advanced when there is one.
        (
            vec![
                (thread::ADDR_MOD_AB_SEC5_SrcAClear, 1),
                (thread::ADDR_MOD_AB_SEC5_SrcACR, 1),
                (thread::ADDR_MOD_AB_SEC5_SrcBClear, 1),
                (thread::ADDR_MOD_AB_SEC5_SrcBCR, 1),
            ],
            vec![
                (thread::ADDR_MOD_DST_SEC5_DestClear, 1),
                (thread::ADDR_MOD_DST_SEC5_DestCR, 1),
                (thread::ADDR_MOD_DST_SEC5_FidelityIncr, u16::from(!lofi)),
            ],
        ),
        // `ADDR_MOD_1`: `srca` on its next face pair, `srcb` reloaded from the
        // checkpoint, `dest += 8`.
        (vec![(thread::ADDR_MOD_AB_SEC1_SrcAIncr, am1_srca), (thread::ADDR_MOD_AB_SEC1_SrcBCR, 1)], vec![(thread::ADDR_MOD_DST_SEC1_DestIncr, 8)]),
        // `ADDR_MOD_2`: `srca` back to the checkpoint, `srcb` on its next
        // face, `dest += 8`.
        (
            vec![
                (thread::ADDR_MOD_AB_SEC2_SrcACR, 1),
                (thread::ADDR_MOD_AB_SEC2_SrcBIncr, 32),
                (thread::ADDR_MOD_AB_SEC2_SrcBCR, 1),
            ],
            vec![(thread::ADDR_MOD_DST_SEC2_DestIncr, 8)],
        ),
        // `ADDR_MOD_4`: `SrcA` on its next face pair, `SrcB` back to 16 after
        // the wrap (`cr = 32` before, `+48` is 16), the destination reloaded
        // from its checkpoint.
        (
            vec![
                (thread::ADDR_MOD_AB_SEC4_SrcAIncr, am4_srca),
                (thread::ADDR_MOD_AB_SEC4_SrcACR, 1),
                (thread::ADDR_MOD_AB_SEC4_SrcBIncr, 48),
                (thread::ADDR_MOD_AB_SEC4_SrcBCR, 1),
            ],
            vec![(thread::ADDR_MOD_DST_SEC4_DestIncr, 0), (thread::ADDR_MOD_DST_SEC4_DestCR, 1)],
        ),
        (vec![(thread::FIDELITY_BASE_Phase, 0)], vec![]),
    ] {
        m.push(Core::Math, thread_word(&ab)?);
        if !dst.is_empty() {
            m.push(Core::Math, thread_word(&dst)?);
        }
    }

    Ok(())
}

/// tt-metal's `matmul_configure_mop` (`llk_math_matmul.h:372-530`) for a full
/// 32x32 tile: record the sixteen `MVMUL`s into the math replay buffer, wrap
/// them in a one-outer-loop template, and program it.
/// Unpack GPR indices from `p_gpr_unpack` (`ckernel_gpr_map.h:12-45`): the
/// temporary the replay's base step adds through, and the one-tile address
/// step the streamed operand is bumped by.
///
/// `p_gpr_unpack::TMP0` is 12, which is `a2`, exactly as tt-metal's recorded
/// body carries it (`ttrdcfg 12,76` / `ttadddmareg 12,12,36` / `ttwrcfg 12,76`
/// in the decoded trisc0). The body is only *recorded* here; the MOP executes
/// it in hardware with no RISC-V instruction between the `RDCFG` and the
/// `ADDDMAREG`, so `a2` is the value the step reads.
pub(super) const UNPACK_GPR_TMP0: u8 = crate::riscv::reg::A2;
pub(super) const UNPACK_GPR_TILE_SIZE_A: u8 = 36;
pub(super) const UNPACK_GPR_FACE_DIM_8X16: u8 = 41;
pub(super) const UNPACK_GPR_FACE_DIM_4X16: u8 = 42;
pub(super) const UNPACK_GPR_FACE_DIM_2X16: u8 = 43;
pub(super) const UNPACK_GPR_FACE_DIM_1X16: u8 = 44;

/// The unpacker's own MOP, tt-metal's `_llk_unpack_AB_matmul_mop_config_`
/// (`llk_unpack_AB_matmul.h:52-200`) at the `reuse_a` arm, which is the one
/// every full subblock takes (`reuse_a = ct_dim >= rt_dim`, `:379`): a
/// 12-instruction replay at index 0 holding two six-instruction halves, each
/// one whole-tile `UNPACR` of the streamed operand followed by a `RDCFG` of its
/// base, an `ADDDMAREG` by `TILE_SIZE_A`, and a `WRCFG` back — so the MOP walks
/// the operand's tiles by itself — and template 0, whose `A0` slot runs the
/// first half and whose `skipA` slot runs the second (`:197-206`).
///
/// The counters, both banks and the column step are `_llk_unpack_AB_matmul_init_`'s
/// (`:260-281`): `SETADCZW(0b011, 0, 0, 0, 0, 0b1111)`, the whole-tile x run on
/// both unpackers, and `TILE_SIZE_A` = one tile in 16-byte units.
pub(super) fn matmul_configure_unpack_mop(m: &mut Kernel, tile_units: u32) -> Result<(), ttStatus> {
    use tt_isa::arch::blackhole::backend::{block, cond};
    use tt_isa::cfg::blackhole::thcon;
    // `load_replay_buf(0, 12, ...)` under `lltt::record<NoExec>` (`exec = 0,
    // load = 1`; `runtime/sfpi/include/lltt.h:20-40`), `replay_buf_run_len` =
    // 12 / 2 = 6 (`llk_unpack_AB_matmul.h:57-58`). Both halves are always six
    // words: `_llk_unpack_AB_matmul_mop_config_` records the address bump even
    // when one tile runs, and the hardware captures exactly the next 12 Tensix
    // words after the load (`llk_unpack_AB_matmul.h:77-134`).
    m.push(Core::Unpack, Op::replay(0, 12, false, true));
    for cfg in [thcon::THCON_SEC0_REG3_Base_address.addr32(), thcon::THCON_SEC0_REG3_Base_cntx1_address.addr32()] {
        m.push(Core::Unpack, Op::unpacr_word(0, true, 0));
        m.push(Core::Unpack, Op::rd_cfg(UNPACK_GPR_TMP0, cfg));
        m.push(Core::Unpack, Op::add_dma_reg(UNPACK_GPR_TMP0, UNPACK_GPR_TMP0, UNPACK_GPR_TILE_SIZE_A));
        m.push(Core::Unpack, Op::stallwait(block::CONFIG, cond::SCALAR_OUTSTANDING));
        m.push(Core::Unpack, Op::wrcfg(UNPACK_GPR_TMP0, cfg));
        // A `WRCFG` takes two cycles; tt-metal closes each half with `TTI_NOP`
        // (`llk_unpack_AB_matmul.h:114,135`).
        m.push(Core::Unpack, Op::Nop);
    }

    // The counters and banks are the first tile's (`matmul_tile_mop` writes
    // them once per block); this function only loads the replay's tile-size
    // GPR, one tile here (`kt_dim` = 1).
    m.push(Core::Unpack, Op::li(reg::T0, tile_units));
    m.push(Core::Unpack, Op::set_dma_reg(reg::T0, UNPACK_GPR_TILE_SIZE_A, false));
    // Both halves: `ADDDMAREG` adds the whole 32-bit GPR pair, and the hi
    // half is whatever a previous kernel left there on silicon (the
    // simulator zeroes GPRs, which hid this — measured: block-MOP replay
    // landed on garbage pages for odd tiles on card, exact in sim).
    m.push(Core::Unpack, Op::set_dma_reg(reg::ZERO, UNPACK_GPR_TILE_SIZE_A, true));
    // `_llk_unpack_hw_configure_`'s `FACE_DIM` registers
    // (`cunpack_common.h:921-926`): the face sizes the unpacker's walk reads,
    // both halves of each. A 16x16 face gives 128/64/32/16 elements per
    // half-word pair.
    for (gpr, half) in [
        (UNPACK_GPR_FACE_DIM_8X16, 128u32),
        (UNPACK_GPR_FACE_DIM_4X16, 64),
        (UNPACK_GPR_FACE_DIM_2X16, 32),
        (UNPACK_GPR_FACE_DIM_1X16, 16),
    ] {
        for high in [false, true] {
            m.push(Core::Unpack, Op::li(reg::T0, half));
            m.push(Core::Unpack, Op::set_dma_reg(reg::T0, gpr, high));
        }
    }

    // `ckernel_unpack_template(false, false, replay_insn(0, 6), 0, 0, 0,
    // replay_insn(6, 6), 0, 0)` (`llk_unpack_AB_matmul.h:196-206`), programmed
    // by `program()`; word 0 is the one slot it leaves alone because the `MOP`
    // carries the count (`ckernel_template.h:389-403`).
    let run = 6;
    let words = crate::passes::encode::unpack_template_words(
        crate::passes::encode::replay_word(0, run, false, false)?,
        crate::passes::encode::replay_word(run, run, false, false)?,
    );
    // `program()` opens with `mop_sync()` before it writes the nine words
    // (`ckernel_template.h:393`): this template is reprogrammed inside the
    // program (once per matmul op), and the write must not overtake an
    // expansion still in flight.
    m.push(Core::Unpack, Op::MopSync);
    m.push(Core::Unpack, Op::li(reg::T4, MOP_CFG_BASE));
    for (i, word) in words.iter().enumerate().skip(1) {
        m.push(Core::Unpack, Op::li(reg::T5, *word));
        m.push(Core::Unpack, Op::sw(reg::T5, reg::T4, 4 * i as i32));
    }
    m.push(Core::Unpack, Op::Fence);
    Ok(())
}

pub(super) fn matmul_configure_mop(m: &mut Kernel, b_transpose: bool, lofi: bool, phases: u32) -> Result<(), ttStatus> {
    // `load_replay_buf(ckernel::math::replay_buf_offset, replay_buf_len, ...)`
    // (`llk_math_matmul.h:395-408`): `replay_buf_len` is 16 for the full tile,
    // and the recorded `MVMUL`s carry `dst_row = 0` (the counter positions
    // them). `lltt::record<NoExec>` is `exec = 0, load = 1`
    // (`runtime/sfpi/include/lltt.h:26-33`).
    m.push(Core::Math, Op::replay(MATH_REPLAY_OFFSET, MATMUL_ORDER.len() as u16, false, true));
    for (i, addr_mod) in MATMUL_ORDER.iter().enumerate() {
        let last = i + 1 == MATMUL_ORDER.len();
        // The sixteenth product is `ADDR_MOD_5` with `CLR_NONE` under high
        // fidelity; a packed product clears the reused bank on it instead
        // (`llk_math_matmul.h:475-491`).
        m.push(Core::Math, Op::mvmul(DstId(0), 0, *addr_mod, lofi && last, false, b_transpose, 3));
    }

    // `ckernel_template tmp(1 /* outer */, inner_loops, lltt::replay_insn(offset, len))`
    // (`llk_math_matmul.h:530`, `:510`): the inner count is the fidelity's
    // phase count under high fidelity, one otherwise, and the loop slot is the
    // replay word — start and length only, both low bits clear
    // (`lltt::replay_insn`, `runtime/sfpi/include/lltt.h:36-40`).
    let replay = crate::passes::encode::replay_word(u32::from(MATH_REPLAY_OFFSET), MATMUL_ORDER.len() as u32, false, false)?;
    // High fidelity's end op hands `SrcA` back once the phases are done
    // (`tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, ..., SET_ABD_F))`,
    // `llk_math_matmul.h:518-527`; `ct_dim >= rt_dim` selects `SrcA`).
    let end0 = if lofi {
        crate::passes::encode::NOP_WORD
    } else {
        crate::passes::encode::setrwc_word(0, 0, 0, true, false)?
    };
    // `inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1`
    // (`llk_math_matmul.h:510`), and each pass is one fidelity phase — the
    // replay's terminal `ADDR_MOD_5` increments the phase — so the passes are
    // the phases and they sum to the product. tt-metal picks the fidelity by
    // the operands (`matmul_device_operation.cpp:3412-3421`): `LoFi` (one
    // pass) for a packed product, `HiFi4` (four) for a 32-bit one on
    // Blackhole, `HiFi2` (two) otherwise.
    let inner = phases;

    // The nine words go to `TENSIX_MOP_CFG_BASE` (`0xFFB80000`, `tensix.h:76`;
    // no instruction reaches that window). `ckernel_template::program()` opens
    // with `mop_sync()` (`ckernel_template.h:393`) because it may reprogram a
    // live expander, and this template is reprogrammed once per matmul op --
    // inside the program's out-block and k loops -- so the wait is required,
    // not optional: without it the mapping lands while the previous tile's
    // expansion is still in flight.
    let words = crate::passes::encode::mop_template_words(inner, end0, replay);
    m.push(Core::Math, Op::MopSync);
    m.push(Core::Math, Op::li(reg::T4, MOP_CFG_BASE));
    for (i, word) in words.iter().enumerate() {
        m.push(Core::Math, Op::li(reg::T5, *word));
        m.push(Core::Math, Op::sw(reg::T5, reg::T4, 4 * i as i32));
    }
    // The stores must be visible to the expander before the `MOP` that reads
    // them reaches it (`tt-firmware`'s `load_mop_config`: the nine stores and
    // then its `publish()`, a bare `fence`).
    m.push(Core::Math, Op::Fence);

    // `math::reset_counters(p_setrwc::SET_ABD_F)` (`llk_math_matmul.h:866`):
    // the counters and the fidelity phase start at zero, once per program.
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
    Ok(())
}

/// The compute core's replay buffer is shared by the FPU and SFPU halves;
/// tt-metal's math code records into the upper half
/// (`ckernel::math::replay_buf_offset`, `cmath_common.h:29`).
pub(super) const MATH_REPLAY_OFFSET: u16 = 16;

/// `DEST_TARGET_REG_CFG_MATH_Offset`'s config word
/// (`cfg_defines.h:31`, the address tt-metal's `set_dst_write_addr` writes).
pub(super) const DEST_TARGET_REG_CFG_MATH_OFFSET: u16 = 1;

/// tt-metal's fidelity phase count for a product of these two dtypes
/// (`matmul_device_operation.cpp:3412-3421`): `LoFi` is one phase for a packed
/// product, `HiFi4` four when the inputs are 32-bit (Blackhole; Wormhole uses
/// `HiFi3` because of tt-metal issue #38306), and `HiFi2` two otherwise.
pub(super) fn matmul_fidelity_phases(dt_a: DType, dt_b: DType) -> u32 {
    if dt_a.is_packed() && dt_b.is_packed() {
        1
    } else if dt_a.bytes() == 4 || dt_b.bytes() == 4 {
        4
    } else {
        2
    }
}

/// The MOP expander's template registers (`TENSIX_MOP_CFG_BASE`,
/// `tt-1xx/blackhole/tensix.h:76`), written by plain RISC stores because no
/// instruction reaches them.
pub(super) const MOP_CFG_BASE: u32 = 0xFFB8_0000;

/// tt-metal's `transpose_dest_32b<false>`: transpose `reg`'s four 16x16 faces
/// within themselves, in place. The face arrangement is the unpacker's job
/// (`transpose_of_faces`), which is why `transpose_tile` calls this arm for a
/// 32-bit `DstId`.
///
/// The sequence is `llk_math_transpose_dest.h:35-142`: the low 16-bit half of
/// every face is moved to `SrcA` (`ckernel_template::run`, the first eight
/// instructions of the replay buffer), the high half is moved through `SrcB`
/// and written back with `MOVB2D` (`:51-83`), and the low halves are merged
/// into the `DstId` element last (`:72-82`). The low half is moved under
/// `Float16_b` and the high half under `Tf32` (`:48`, `:54`); the `DstId` low-half
/// operand is `DEST_32B_LOW` only for the low pass, and `MOVD2B`'s
/// `use_dst32b_lo` is clear for the high pass. The earlier transcription set
/// `use_dst32b_lo` on the high pass too, which is the `UseDst32b && UseDst32bLo`
/// write combination TEN-4245 forbids on `MOVA2D`/`MOVB2D` — not this sequence,
/// which tt-metal runs and tests on Blackhole
/// (`tt_llk/tests/python_tests/test_transpose_dest.py:36,55-56`).
pub(super) fn transpose_dst(m: &mut Kernel, reg: DstId) -> Result<(), ttStatus> {
    if m.target == Target::Quasar {
        return transpose_dst_quasar(m, reg);
    }
    // `ADDR_MOD_1`: nothing moves. Both `Config` words go out whole, because
    // `Config` outlives the program that wrote it.
    m.push(Core::Math, Op::thread_word(thread::ADDR_MOD_AB_SEC0_SrcAIncr.addr32() + 1, 0));
    m.push(Core::Math, Op::thread_word(thread::ADDR_MOD_DST_SEC0_DestIncr.addr32() + 1, 0));
    // `DISABLE_IMPLIED_SRCA_FMT`: the manual `SrcA` format switches below only
    // take effect with the inferred format off.
    m.push(Core::Math, Op::thread_word(thread::DISABLE_IMPLIED_SRCA_FMT_Base.addr32(), 1));
    // PRESERVE source denormals: the halves are raw 16-bit images, not numbers.
    m.push(Core::Math, Op::alu_acc_ctrl(true, true));
    // The counters this thread inherits are whatever the previous op left;
    // every row below is absolute.
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
    // `STALLWAIT(STALL_MATH, WAIT_SFPU | MATH | SRCA_VLD | SRCB_VLD)`
    // (`llk_math_transpose_dest.h:179`), immediately after `reset_counters`.
    // `MOVB2A` does not wait for `SrcA[MatrixUnit.SrcABank]` and `MOVD2B` does
    // not wait for `SrcB[MatrixUnit.SrcBBank]`, so the dummy publications from
    // `unpack_set_srcb_dummy_valid` must be fenced here.
    m.push(Core::Math, Op::WaitSrcValid);
    let hold = 1u32;
    // The low 16 bits of every face go to `SrcA`, transposed. tt-metal's
    // `ckernel_template::run` walks the four faces; the `srca` operand steps
    // by sixteen per face.
    m.push(Core::Math, Op::SrcAFormat { format: 5 });
    for face in 0..4u32 {
        for (i, src) in [16u32, 20, 24, 28].into_iter().enumerate() {
            m.push(Core::Math, Op::movd2b(true, src, hold, false, true, false, reg, face * 16 + 4 * i as u32));
        }
        m.push(Core::Math, Op::Trnspsrcb);
        for (i, src) in [16u32, 20, 24, 28].into_iter().enumerate() {
            m.push(Core::Math, Op::Movb2a { src_a_row: face * 16 + 4 * i as u32, addr_mod: hold, move4_rows: true, src_b_row: src });
        }
    }
    // tt-metal's `!transpose_of_faces` arm (`llk_math_transpose_dest.h:51-83`):
    // the unpacker has already swapped the faces, so each face is only
    // transposed within itself. The high halves are read under the `SrcA` Tf32
    // format set at `:54` and `MOVD2B`'s `DEST_NORM` (i.e. `use_dst32b_lo`
    // clear), transposed, and written back with `MOVB2D(DEST_NORM)`.
    m.push(Core::Math, Op::SrcAFormat { format: 4 });
    for face in 0..4u32 {
        for (i, src) in [16u32, 20, 24, 28].into_iter().enumerate() {
            m.push(Core::Math, Op::movd2b(false, src, hold, false, true, false, reg, face * 16 + 4 * i as u32));
        }
        m.push(Core::Math, Op::Trnspsrcb);
        for (i, src) in [16u32, 20, 24].into_iter().enumerate() {
            m.push(Core::Math, Op::movb2d(false, src, hold, false, true, reg, face * 16 + 4 * i as u32));
        }
        m.push(Core::Math, Op::movb2d(false, 28, hold, false, true, reg, face * 16 + 12));
    }
    // All the high halves are back; write the low halves from `SrcA`.
    m.push(Core::Math, Op::alu_acc_ctrl(false, true));
    m.push(Core::Math, Op::SrcAFormat { format: 0 });
    for band in 0..8u32 {
        m.push(Core::Math, Op::mova2d(true, 8 * band, hold, true, reg, 8 * band));
    }
    // Restore the state the rest of the program expects.
    m.push(Core::Math, Op::thread_word(thread::DISABLE_IMPLIED_SRCA_FMT_Base.addr32(), 0));
    m.push(Core::Math, Op::alu_acc_ctrl(true, false));
    // `SETRWC(CLR_AB, SET_ABD)`: hand both source banks back.
    m.push(Core::Math, Op::setrwc(0, 0, 0, true, true, false));
    Ok(())
}

/// tt-metal's Quasar 32-bit transpose in place:
/// `_llk_math_transpose_dest_init_<true, true>` and
/// `_llk_math_transpose_dest_` on the eight-row arch
/// (`tt_llk_quasar/llk_lib/llk_math_transpose_dest.h:17-39, 146-178,
/// 209-263`). The unpacker wrote the four faces straight into `DstId`; the
/// math thread transposes the whole tile and swaps faces F1/F2, using
/// `MOVD2B`'s transpose bit (`TRANSPOSE_ON`) and `MOVB2D` to write back.
///
/// The template's three replay blocks run here expanded: block A (F0, and
/// again as F3), block B (the F1/F2 read-read-write-write swap), then block A
/// again, and the `CLEARDVALID(CLR_SRCB_VLD)` + `_reset_counters_` close. The
/// destination row is `section_base + dest_counter + operand`; the address
/// modifiers step that counter by a face (`ADDR_MOD_0` +16, `ADDR_MOD_2`
/// -16, `ADDR_MOD_1` 0).
pub(super) fn transpose_dst_quasar(m: &mut Kernel, reg: DstId) -> Result<(), ttStatus> {
    for entry in [
        vec![(thread::ADDR_MOD_AB_SEC0_SrcAIncr, 0), (thread::ADDR_MOD_AB_SEC0_SrcBIncr, 0)],
        vec![(thread::ADDR_MOD_DST_SEC0_DestIncr, 16)],
        vec![(thread::ADDR_MOD_AB_SEC1_SrcAIncr, 0), (thread::ADDR_MOD_AB_SEC1_SrcBIncr, 0)],
        vec![(thread::ADDR_MOD_DST_SEC1_DestIncr, 0)],
        vec![(thread::ADDR_MOD_AB_SEC2_SrcAIncr, 0), (thread::ADDR_MOD_AB_SEC2_SrcBIncr, 0)],
        vec![(thread::ADDR_MOD_DST_SEC2_DestIncr, 0x3f0)],
    ] {
        m.push(Core::Math, thread_word(&entry)?);
    }
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
    m.push(Core::Math, Op::SetDstTarget { reg });
    m.push(Core::Math, Op::WaitSrcValid);
    let face_read = |m: &mut Kernel, srcb_base: u32, low_final: u32| {
        for row in [0u32, 8] {
            m.push(Core::Math, Op::movd2b(false, srcb_base + row, 1, true, false, true, reg, row));
        }
        for row in [0u32, 8] {
            let addr_mod = if row == 8 { low_final } else { 1 };
            m.push(Core::Math, Op::movd2b(true, srcb_base + 16 + row, addr_mod, true, false, true, reg, row));
        }
    };
    let face_write = |m: &mut Kernel, srcb_base: u32, final_mod: u32| {
        for row in [0u32, 8] {
            m.push(Core::Math, Op::movb2d(false, srcb_base + row, 1, true, false, reg, row));
        }
        for row in [0u32, 8] {
            let addr_mod = if row == 8 { final_mod } else { 1 };
            m.push(Core::Math, Op::movb2d(true, srcb_base + 16 + row, addr_mod, true, false, reg, row));
        }
    };
    // Block A: F0's transpose, replayed for F3 at the end.
    face_read(m, 0, 1);
    face_write(m, 0, 0);
    // Block B: F1/F2 swap (read F1, read F2, write F2 back to F1, write F1
    // back to F2).
    face_read(m, 0, 0);
    face_read(m, 32, 2);
    face_write(m, 32, 0);
    face_write(m, 0, 0);
    // Block A again, for F3.
    face_read(m, 0, 1);
    face_write(m, 0, 0);
    // `CLEARDVALID(CLR_SRCB_VLD)` then `_reset_counters_<SET_ABD_F>`: the
    // SETRWC's `clear_ab_vld = CLR_B` releases SrcB's valid and returns every
    // counter to 0.
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, true, false));
    Ok(())
}

pub(super) fn matmul_tile_mop(
    m: &mut Kernel,
    cb_a: CbId,
    stage_a: bool,
    page_a: u32,
    extra_a: Option<u8>,
    cb_b: CbId,
    stage_b: bool,
    page_b: u32,
    extra_b: Option<u8>,
    acc_reg: DstId,
    dt_a: DType,
    dt_b: DType,
    b_transpose: bool,
    finish: bool,
    first: bool,
) -> Result<(), ttStatus> {
    // The page each unpacker is already pointed at (unit 1 = A, unit 0 = B).
    let mut base_cache: [Option<(CbId, u32, Option<u8>)>; 2] = [None, None];
    // The unpack config each unit is carrying.
    let mut cfg_cache: [Option<Op>; 2] = [None, None];
    // Both operands packed (`Bfp8_b`/`Bfp4_b`) is tt-metal's BFLOAT8_B row:
    // LoFi, one fidelity phase, not four (`GEMM_FLOPS.md:281`). A mixed
    // product (a `bf16` activation by an `bf8` weight) is not that row: the
    // single phase would truncate the wider operand's mantissa, so it keeps
    // HiFi4.
    let _lofi = dt_a.is_packed() && dt_b.is_packed();
    // The Matrix Unit's row counters are this thread's RWC state, and the
    // source counters start a tile at 0 (tt-metal's `reset_counters`,
    // `llk_math_matmul.h:898`). The destination is carried by each
    // instruction's row, so the counter stays at 0.
    // tt-metal's `set_dst_write_addr` (`cmath_common.h:340-364`): the tile's
    // `DstId` row is a config offset, `tile_index << 6`, written to
    // `DEST_TARGET_REG_CFG_MATH_Offset` (word 1), and `SETRWC(…, SET_D)` then
    // takes it into the counter. A six-bit counter cannot name the row itself.
    // `set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>`
    // (`cmath_common.h:267-284`, `llk_math_matmul.h:996`): the tile's register
    // is a config offset, `tile_index << 6`, added to the counter. The counters
    // themselves are where the init left them.
    m.push(Core::Math, Op::SetDstTarget { reg: acc_reg });
    // A staged operand's page is published by the packer (T2) before the
    // unpacker reads it, and released after the last face.
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, Op::CbWait { cb, n: 1 });
        }
    }
    // tt-metal's execute side for the tile, `reuse_a` arm
    // (`llk_unpack_AB_matmul.h:399-414`): one `UNPACR` of the streamed operand
    // into `SrcB` (unpacker 1), then `TT_MOP(0, ct_dim - 1, unp_cfg_context ?
    // 0xff : 0)` (`:453`), whose `A0` slot unpacks the other operand's tile
    // from the replay. One output tile is `ct_dim = rt_dim = 1`, so the count
    // field is 0 and the context `0` mask runs the first replay half.
    if first {
        m.push(Core::Unpack, Op::setadczw(true, true, Some(0), Some(0), Some(0), Some(0)));
        for unit in [0u8, 1u8] {
            m.push(Core::Unpack, Op::setadcx_word(unit, 0, TILE_ELEMENTS));
        }
        for (unit, dtype, haloize) in [(1u8, dt_a, false), (0u8, dt_b, b_transpose)] {
            // `configure_unpack_AB` (`cunpack_common.h:799-812`), as the block
            // path above: the ch1 destination counter on unpacker 0 only and
            // the face stride in bytes, not zero.
            unpack_config_cached(m, &mut cfg_cache, Op::unpack_config(unit, true, dtype, haloize, unit == 0, dtype.bytes() * FACE_ELEMENTS));
        }
    }
    // Drain this thread's expander before rewriting the base words the
    // previous tile's replay unpacks still read. We run one config context,
    // so the sequencer's base stores for tile N+1 race the expander's replay
    // reads for tile N on silicon (sim's in-order expander hides it; measured
    // as odd tiles computing from a wrong page on the card). tt-metal avoids
    // the drain by alternating contexts instead (`switch_config_context`).
    m.push(Core::Unpack, Op::sem_poll_below(SEM_UNPACK_SYNC, 2));
    unpack_bases_together(m, &mut base_cache, (cb_a, page_a, extra_a), (cb_b, page_b, extra_b))?;
    // `_llk_unpack_AB_matmul_init_`'s counters and banks are written once per
    // block (`first`), ahead of the tile walk: every unpack here is a `Src`
    // unpack, so nothing between tiles reprograms the ADC run or the bank, and
    // tt-metal writes them in the init, not in each tile (`llk_unpack_AB_matmul.h:260-281`).
    m.push(Core::Unpack, Op::unpacr_word(1, true, 0));
    m.push(Core::Unpack, Op::mop(0, 0, 0));
    m.push(Core::Unpack, Op::sem_get(SEM_UNPACK_SYNC));
    // No unpacker drain here: the config-context alternation
    // (`unpack_context` pass, tt-metal's `switch_config_context`) already
    // keeps this tile's replay reads apart from the next tile's base
    // stores, and the credit post in `unpack_bases_together` bounds the
    // contexts in flight. A per-tile `WaitUnpacker` drain (2026-12-15
    // experiment, before ctxalt was understood) serialized the pipeline
    // for no correctness gain — measured on bf8 reuse.
    // The tile's products in tt-metal's order (`matmul_configure_mop`,
    // `llk_math_matmul.h:415-458`): the four destination faces of a `SrcB`
    // face, accumulated over the two K faces. A packed product replays the
    // sequence once; HiFi walks one fidelity phase per pass (`inner_loops =
    // high_fidelity ? fidelity : 1`, `llk_math_matmul.h:482`).
    // The tile's product is the recorded sequence, run by the expander: the
    // `SETRWC` above positioned the destination, and the template walks rows
    // and faces from the counters (`ckernel_template::run`).
    // `ckernel_template::run()` (`ckernel_template.h:338-341`): one
    // double-loop template run.
    m.push(Core::Math, Op::mop(1, 0, 0));
    // The end of the tile: the reused bank goes back to the unpacker and
    // all counters return to their base
    // (`TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F)`,
    // `llk_math_matmul.h:1022-1032`; `ct_dim >= rt_dim` reuses `SrcA`, so
    // `SrcB` is the bank released here and the template's end op released
    // `SrcA`).
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, true, false));
    // `DEST_TARGET` outlives the run, and every op whose rows are baked
    // expects the section start — that is what each such op's init does in
    // tt-metal (`set_dest_section_base<DstStart::StartZero>`,
    // `cmath_common.h:313-323`). Left at the tile's register, the next
    // lane store or fill would land one tile further on.
    m.push(Core::Math, Op::thread_word(DEST_TARGET_REG_CFG_MATH_OFFSET, 0));
    // The MOP's counter-driven `ADDR_MOD_0` steps `dest` by 8 per `MVMUL`;
    // SFPU ops name their rows absolutely and use `ADDR_MOD_0` as well, so
    // leaving that step behind shifts every following SFPU load/store.
    // Restore the walk itself (`DestIncr` = 8, its `matmul_config` value):
    // clearing it here froze the counter for every following tile of a
    // multi-tile statement routed through this path (measured: products
    // pile onto row 0, 2x accumulation on sim).
    m.push(
        Core::Math,
        thread_word(&[
            (thread::ADDR_MOD_DST_SEC0_DestIncr, 8u16),
            (thread::ADDR_MOD_DST_SEC0_DestCR, 0),
            (thread::ADDR_MOD_DST_SEC0_DestClear, 0),
        ])?,
    );
    if finish {
        matmul_finish(m, cb_a, stage_a, cb_b, stage_b);
    }
    Ok(())
}

/// `ELTWISE_MATH_ROWS` on Quasar: the eight `DstId` rows one `MVMUL` writes
/// (`cmath_common.h:89`, `MATH_ROWS`).
pub(super) const QUASAR_FPU_ROWS: u16 = 8;
/// `MAX_FACE_C_DIM`: the sixteen rows one column-face step covers
/// (`llk_math_matmul.h:115,125`).
pub(super) const QUASAR_FACE_C: u16 = 16;
/// `src_b_row_stride` for a full 32x32 operand: `face_rows * num_k_faces`
/// (`_llk_math_matmul_execution_geometry_`, `llk_math_matmul.h:111`).
pub(super) const QUASAR_SRC_B_ROW_STRIDE: u16 = 32;
/// The address modifier each of the fifteen replayed `MVMUL`s selects, in
/// tt-metal's recorded order (`_llk_math_matmul_load_replay_`,
/// `llk_math_matmul.h:446-466`): eight `MVMUL`s per K face — one per (FPU row
/// group, `SrcB` face, `SrcA` face) — with the transition after every face
/// pair. The sixteenth `MVMUL` of the phase is the completion the MOP (here:
/// the expansion) issues outside the replay.
pub(super) const QUASAR_MATMUL_REPLAY: [u32; 15] = [0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0];
/// `ADDR_MOD_4`: ends a fidelity phase — both sources restart, `Dst` rewinds
/// through its carriage return, and the fidelity counter steps
/// (`llk_math_matmul.h:292-298`).
pub(super) const QUASAR_MATMUL_AM_PHASE: u32 = 4;
/// `ADDR_MOD_5`: ends the tile — as `ADDR_MOD_4`, but `Dst` steps to the next
/// tile and the fidelity counter is cleared (`llk_math_matmul.h:301-307`).
pub(super) const QUASAR_MATMUL_AM_TILE: u32 = 5;

/// The fidelity phases one Quasar tile issues, and the counter step between
/// them: `math_fidelity_schedule` (`cmath_common.h:46-77`) for a `HiFi4`
/// request. Phase 1 needs low `SrcA` mantissa bits, phase 2 low `SrcB` ones
/// and phase 3 both, so a register format without them drops the phases it
/// cannot use. `Tf32`/`Float32` carry them; a `bf16` operand unpacks as
/// `Float16_b`, which does not, and a packed operand expands to `TF32` on a
/// 32-bit bank or `BF16` on a 16-bit one (`dtype.rs`'s `Bf8` contract). A
/// narrow `SrcA` has no phase 1, so its second phase is phase 2 and the
/// counter steps by two.
pub(super) fn quasar_matmul_fidelity(dt_a: DType, dt_b: DType, dst_wide: bool) -> (u32, u32) {
    let wide = |dt: DType| match dt {
        DType::Tf32 | DType::F32 => true,
        DType::Bf8 | DType::Bf4 => dst_wide,
        _ => false,
    };
    let (wide_a, wide_b) = (wide(dt_a), wide(dt_b));
    let mut phases = 1;
    if wide_a {
        phases += 1;
    }
    if wide_b {
        phases += 1;
    }
    if wide_a && wide_b {
        phases += 1;
    }
    let increment = if phases == 1 {
        0
    } else if wide_a {
        1
    } else {
        2
    };
    (phases, increment)
}

/// The Matrix Unit's address modifiers for a Quasar matmul tile, written once
/// per product: `_llk_math_matmul_addrmod_` (`tt_llk_quasar/llk_lib/
/// llk_math_matmul.h:187-308`) at the geometry `_llk_math_matmul_execution_geometry_`
/// derives for ct_dim = rt_dim = 1 over full 32x32 operands
/// (`llk_math_matmul.h:84-172`).
///
/// The walk is not Blackhole's. Quasar's FPU writes eight `DstId` rows per
/// `MVMUL` (`ELTWISE_MATH_ROWS`) and does not step `DstId` on its own, so the
/// tile's four output faces and two K faces are laid out by the six modifiers
/// and the fixed fifteen-`MVMUL` image: `0` the next FPU row group, `1` the
/// next column face, `2` the next face row, `3` the next K face (and `DstId`
/// back to the tile start), `4` the end of a fidelity phase, `5` the end of
/// the tile. A transposed `SrcA` is the unpacker's whole job
/// (`llk_math_matmul.h:390-392`: "Math LLKs do not need any transpose
/// handling for Quasar"), so `b_transpose` does not appear here.
pub(super) fn quasar_matmul_config(m: &mut Kernel, dt_a: DType, dt_b: DType) -> Result<(), ttStatus> {
    let (_phases, increment) = quasar_matmul_fidelity(dt_a, dt_b, !m.dst_is_16_bit);
    // `dst_tile_row_increment` = `(ct_dim >= rt_dim) * dst_rows_per_tile` = 64
    // (`llk_math_matmul.h:142`): one output tile is four 16-row faces.
    for entry in [
        // `ADDR_MOD_0`: the next FPU row group of the same face pair.
        vec![(thread::ADDR_MOD_AB_SEC0_SrcBIncr, QUASAR_FPU_ROWS)],
        vec![(thread::ADDR_MOD_DST_SEC0_DestIncr, QUASAR_FPU_ROWS), (thread::ADDR_MOD_DST_SEC0_DestCR, 0)],
        // `ADDR_MOD_1`: the next column face of `SrcA`; `SrcB`'s carriage
        // return discards the row-group step `ADDR_MOD_0` took.
        vec![(thread::ADDR_MOD_AB_SEC1_SrcAIncr, QUASAR_FACE_C), (thread::ADDR_MOD_AB_SEC1_SrcBCR, 1)],
        vec![(thread::ADDR_MOD_DST_SEC1_DestIncr, QUASAR_FPU_ROWS)],
        // `ADDR_MOD_2`: the next row of the output face grid — rewind the
        // `SrcA` column face and rebase `SrcB` one row of faces down.
        vec![
            (thread::ADDR_MOD_AB_SEC2_SrcACR, 1),
            (thread::ADDR_MOD_AB_SEC2_SrcBIncr, QUASAR_SRC_B_ROW_STRIDE),
            (thread::ADDR_MOD_AB_SEC2_SrcBCR, 1),
        ],
        vec![(thread::ADDR_MOD_DST_SEC2_DestIncr, QUASAR_FPU_ROWS)],
        // `ADDR_MOD_3`: both sources step one K face and `Dst` rewinds to the
        // start of the tile. `SrcB`'s step is negative (the six-bit two's
        // complement of `face_rows - src_b_row_stride`, `llk_math_matmul.h:136`).
        vec![
            (thread::ADDR_MOD_AB_SEC3_SrcAIncr, QUASAR_SRC_B_ROW_STRIDE),
            (thread::ADDR_MOD_AB_SEC3_SrcACR, 1),
            (thread::ADDR_MOD_AB_SEC3_SrcBIncr, 0x3f & QUASAR_FACE_C.wrapping_sub(QUASAR_SRC_B_ROW_STRIDE)),
            (thread::ADDR_MOD_AB_SEC3_SrcBCR, 1),
        ],
        vec![(thread::ADDR_MOD_DST_SEC3_DestIncr, 0), (thread::ADDR_MOD_DST_SEC3_DestCR, 1)],
        // `ADDR_MOD_4`: ends a fidelity phase.
        vec![(thread::ADDR_MOD_AB_SEC4_SrcAClear, 1), (thread::ADDR_MOD_AB_SEC4_SrcBClear, 1)],
        vec![
            (thread::ADDR_MOD_DST_SEC4_DestIncr, 0),
            (thread::ADDR_MOD_DST_SEC4_DestCR, 1),
            (thread::ADDR_MOD_DST_SEC4_FidelityIncr, increment as u16),
        ],
        // `ADDR_MOD_5`: ends the tile.
        vec![(thread::ADDR_MOD_AB_SEC5_SrcAClear, 1), (thread::ADDR_MOD_AB_SEC5_SrcBClear, 1)],
        vec![
            (thread::ADDR_MOD_DST_SEC5_DestIncr, DST_ROWS as u16),
            (thread::ADDR_MOD_DST_SEC5_DestCR, 1),
            (thread::ADDR_MOD_DST_SEC5_FidelityClear, 1),
        ],
        vec![(thread::FIDELITY_BASE_Phase, 0)],
    ] {
        m.push(Core::Math, thread_word(&entry)?);
    }
    Ok(())
}

/// One tile of a `matmul` on Quasar: the recorded sixteen-`MVMUL` image
/// expanded instruction by instruction. Quasar has no MOP template programming
/// on this path, so the tile is tt-metal's template written out: the replay's
/// fifteen `MVMUL`s per fidelity phase with the phase-completion `MVMUL` as
/// its end instruction, the last phase's end swapped for the tile completion
/// (`_llk_math_matmul_mop_config_`, `tt_llk_quasar/llk_lib/llk_math_matmul.h:489-509`),
/// and both operands unpacked whole before it runs
/// (`_llk_unpack_matmul_mop_config_`'s ct_dim = rt_dim = 1 `reuse_a` arm,
/// `tt_llk_quasar/llk_lib/llk_unpack_matmul.h:73-85`: `UNPACR1_TILE_INC` of
/// Input 0 into `SrcB`, then `UNPACR0_TILE_INC` of Input 1 into `SrcA`, each
/// with `SetDatValid`).
pub(super) fn matmul_tile_quasar(
    m: &mut Kernel,
    cb_a: CbId,
    stage_a: bool,
    page_a: u32,
    extra_a: Option<u8>,
    cb_b: CbId,
    stage_b: bool,
    page_b: u32,
    extra_b: Option<u8>,
    acc_reg: DstId,
    dt_a: DType,
    dt_b: DType,
    b_transpose: bool,
    finish: bool,
    first: bool,
) -> Result<(), ttStatus> {
    // The address modifiers are the product's own (`quasar_matmul_config`
    // writes them before the tile walk) and every unpack rewrites its
    // descriptor and page, so a first tile carries no init distinct from the
    // rest: `first` names nothing on this path.
    let _ = first;
    // The tile's `DstId` section: `_set_dst_write_addr_by_rows_`
    // (`llk_math_matmul.h:672`). The encoder writes the section word only when
    // it changes, so this is free on a repeated tile.
    m.push(Core::Math, Op::SetDstTarget { reg: acc_reg });
    // A staged operand's page is published by the packer (T2) before the
    // unpacker reads it, and released after the last face.
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, Op::CbWait { cb, n: 1 });
        }
    }
    // `_llk_unpack_matmul_` (`llk_unpack_matmul.h:299-328`) for one tile: the
    // page is the tile index the base op carries (`get_tile_l1_byte_address`,
    // `cb_api.h:143-151`), and the two whole-tile unpacks publish both banks.
    // The transpose of a `matmulT` `SrcA` lives in the unpacker's format word
    // (`_llk_unpack_matmul_init_`, `llk_unpack_matmul.h:269`), never in the
    // math image. A full-tile transposed `SrcA` is the face-permuting unpack
    // `_llk_unpack_matmul_load_tile_replay_` records
    // (`llk_unpack_matmul.h:139-153`): `UNPACR0_FACE` walks the source faces
    // `0,2,1,3` into destination faces `0,1,2,3`, publishing the bank only on
    // the last face; the unpacker's `TRANSPOSE` bit does the within-face
    // transpose. Quasar has no whole-tile transposing `UNPACR`.
    for (unit, cb, dtype, page, extra) in [(1u8, cb_a, dt_a, page_a, extra_a), (0u8, cb_b, dt_b, page_b, extra_b)] {
        let transpose = b_transpose && unit == 0;
        m.push(Core::Unpack, Op::unpack_config(unit, true, dtype, transpose, false, 0));
        push_unpack_base(m, cb, unit, page, extra)?;
        if transpose {
            for (i, (src_face, dst_face)) in [(0u8, 0u8), (2, 1), (1, 2), (3, 3)].into_iter().enumerate() {
                m.push(Core::Unpack, Op::UnpacrFace { unit, dst_face, src_face, dvalid: i == 3 });
            }
        } else {
            m.push(Core::Unpack, Op::unpacr(unit, TILE_ELEMENTS, true, 0));
        }
    }
    // `_reset_counters_<SET_ABD_F>` (`_llk_math_matmul_init_`'s last line,
    // `llk_math_matmul.h:658`): the image starts from the counters' base.
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
    // The template expanded: one outer loop, so every fidelity phase is the
    // replay plus its end instruction, and the last phase's end is the tile
    // completion — `CLR_A` because `reuse_a` holds at ct_dim = rt_dim = 1
    // (`llk_math_matmul.h:503-507`).
    let (phases, _increment) = quasar_matmul_fidelity(dt_a, dt_b, !m.dst_is_16_bit);
    for phase in 0..phases {
        for addr_mod in QUASAR_MATMUL_REPLAY {
            m.push(Core::Math, Op::mvmul(acc_reg, 0, addr_mod, false, false, b_transpose, 3));
        }
        // The tile's last `MVMUL` clears the `SrcA` valid (`p_setrwc::CLR_A`),
        // letting the next unpack overwrite it; the phase completion clears
        // neither (`llk_math_matmul.h:503-504`).
        let tile_done = phase + 1 == phases;
        m.push(Core::Math, Op::mvmul(acc_reg, 0, if tile_done { QUASAR_MATMUL_AM_TILE } else { QUASAR_MATMUL_AM_PHASE }, tile_done, false, b_transpose, 3));
    }
    // `_llk_math_matmul_tile_` ends with `TTI_SETRWC(p_setrwc::CLR_B, 0, 0,
    // p_setrwc::SET_ABD_F)` (`llk_math_matmul.h:674`): the tile's last `MVMUL`
    // cleared `SrcA`'s valid, and this clears `SrcB`'s and returns every
    // counter, so the next k step's unpack owns both banks and the next image
    // starts from the base. Without the clear a following product takes the
    // bank's still-asserted valid as fresh data and reads whatever the
    // previous tile left there.
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, true, false));
    if finish {
        matmul_finish(m, cb_a, stage_a, cb_b, stage_b);
    }
    Ok(())
}

/// tt-metal's `matmul_block` body for the MOP path: one unpack per reuse row
/// per k step, the replay's own base step walking the `ct_dim` streamed tiles,
/// then one math `MOP` per output tile.
///
/// `_llk_unpack_AB_matmul_(ct_dim, rt_dim, kt_dim)` loops `t_dim = rt_dim`
/// times (`reuse_a`), each iteration one `_llk_unpack_configure_addresses_`,
/// one `TTI_UNPACR` of the reused operand and one
/// `TT_MOP(0, ct_dim - 1, unp_cfg_context ? 0xff : 0)`
/// (`llk_unpack_AB_matmul.h:389-453`); the replay's group
/// (`_llk_unpack_AB_matmul_mop_config_`, `:298-330`) unpacks the streamed
/// operand and advances its base by one tile, so the MOP's count walks the
/// column tiles from the single base written here. `_llk_math_matmul_(idst,
/// ct_dim, rt_dim)` then writes one `MOP` per output tile, `set_dst_write_addr`
/// first (`llk_math_matmul.h:940-1032`).
pub(super) fn matmul_block_mop(
    m: &mut Kernel,
    cb_a: CbId,
    page_a: u32,
    extra_a: Option<u8>,
    cb_b: CbId,
    page_b: u32,
    extra_b: Option<u8>,
    acc_regs: &[DstId],
    dt_a: DType,
    dt_b: DType,
    b_transpose: bool,
    m_tiles: u32,
    n_tiles: u32,
    a_k: u32,
    page_bytes_a: u32,
    page_bytes_b: u32,
) -> Result<(), ttStatus> {
    // The address counters and the unpack format are the block's *init*, not
    // its per-call work: `_llk_unpack_AB_matmul_init_` writes `SETADCZW` and
    // both `SETADCXX`s once (`llk_unpack_AB_matmul.h:266-294`) and the format
    // comes from `_llk_unpack_hw_configure_` at kernel start, while
    // `_llk_unpack_AB_matmul_` itself touches neither (`uninit` is a no-op:
    // "x-start/x-end is transient and reprogrammed by the next operation's
    // init", `llk_unpack_AB_matmul.h:317-322`). Emitting them inside the step
    // loop both repeats the work per product and lands config writes between a
    // streaming `MOP` and the next step's base pair.
    let mut cfg_cache: [Option<Op>; 2] = [None, None];
    for (unit, dtype, haloize) in [(1u8, dt_a, false), (0u8, dt_b, b_transpose)] {
        // `configure_unpack_AB` (`cunpack_common.h:799-812`): the ch1
        // destination counter is enabled for unpacker 0 only, and the face
        // stride is `FACE_C_DIM * FACE_R_DIM * datum_size_in_bytes` -- 1024
        // for tf32, 512 for bf16, 256 for bf8. A zero stride lands every face
        // on the same register destination, which is the strided whole-tile
        // delivery the MOP path produced (`64d14aa06` had this unit alone and
        // was reverted for not moving the bf8 card junk; the tf32 sim seam --
        // the other half of that arbitration -- is what it must fix).
        unpack_config_cached(m, &mut cfg_cache, Op::unpack_config(unit, true, dtype, haloize, unit == 0, dtype.bytes() * FACE_ELEMENTS));
    }
    // One RISC-V loop over the k steps in tt-metal's own order: `for k` outer,
    // the row tiles inside (`bmm_large_block_zm_fused_bias_activation.cpp`
    // `matmul_block`). The induction registers are `a3`/`a4` (rows), `a5` (B)
    // and `t3` (the step); `a2` is never one, it is the replay's
    // `RDCFG 12`/`ADDDMAREG 12,12,36` temporary. A block with more than two
    // rows needs one register per row and falls back to the laid-out form.
    let rows = usize::try_from(m_tiles).map_err(|_| ttStatus::TT_INTERNAL_BUG)?;
    const INDUCTION: [u8; 4] = [reg::A3, reg::A4, reg::A5, reg::T3];
    if rows + 2 <= INDUCTION.len() {
        let row_regs: Vec<u8> = INDUCTION[..rows].to_vec();
        let reg_b = INDUCTION[rows];
        let reg_step = INDUCTION[rows + 1];
        for (i, reg) in row_regs.iter().enumerate() {
            let i = u32::try_from(i).map_err(|_| ttStatus::TT_INTERNAL_BUG)?;
            m.push(Core::Unpack, Op::li(*reg, (page_a + i * a_k * page_bytes_a) / 16));
            if let Some(base) = extra_a {
                m.push(Core::Unpack, Op::i_arith(IOp::Add, *reg, *reg, base));
            }
        }
        m.push(Core::Unpack, Op::li(reg_b, page_b / 16));
        if let Some(base) = extra_b {
            m.push(Core::Unpack, Op::i_arith(IOp::Add, reg_b, reg_b, base));
        }
        // The address counters and the x run are the block's *init*, once,
        // before the first `UNPACR`: `_llk_unpack_AB_matmul_init_` writes
        // `SETADCZW` and then both `SETADCXX`s before it configures the MOP
        // (`llk_unpack_AB_matmul.h:263-293`). An `UNPACR` ahead of the
        // `SETADCXX` reads its x run from whatever the counters held, which on
        // a fresh unpacker is `ch0_x = ch1_x = 0`: a single datum, delivered as
        // a valid bank, so the Matrix Unit consumes a one-element operand for
        // the first half of the block.
        m.push(Core::Unpack, Op::setadczw(true, true, Some(0), Some(0), Some(0), Some(0)));
        for unit in [0u8, 1u8] {
            m.push(Core::Unpack, Op::setadcx_word(unit, 0, TILE_ELEMENTS));
        }
        // `_llk_math_matmul_init_` ends by resetting every counter
        // (`math::reset_counters(p_setrwc::SET_ABD_F)`, `llk_math_matmul.h:898`),
        // so the block's first `MVMUL` writes the Dest rows its `DstId` operand
        // names, not the rows a preceding op left the counters on. Without it
        // the Dest write and the packer's read disagree from the second launch
        // on: the zero fill's `SFPSTORE`s advance the Dest counter by their
        // address-mode increment, which a previous launch's `ADDR_MOD` writes
        // have already set.
        m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            m.push(role, Op::Loop { count: a_k });
        }
        for (row, reg_a) in row_regs.iter().enumerate() {
            let row = u32::try_from(row).map_err(|_| ttStatus::TT_INTERNAL_BUG)?;
            let mut base_cache: [Option<(CbId, u32, Option<u8>)>; 2] = [None, None];
            m.push(Core::Unpack, Op::sem_poll_below(SEM_UNPACK_SYNC, 2));
            unpack_bases_together(m, &mut base_cache, (cb_a, 0, Some(*reg_a)), (cb_b, 0, Some(reg_b)))?;
            m.push(Core::Unpack, Op::unpacr_word(1, true, 0));
            m.push(Core::Unpack, Op::mop(0, (n_tiles - 1) as u8, 0));
            m.push(Core::Unpack, Op::sem_get(SEM_UNPACK_SYNC));
            for j in 0..n_tiles {
                m.push(Core::Math, Op::set_dst_target(acc_regs[usize::from((row * n_tiles + j) as u16)]));
                m.push(Core::Math, Op::mop(1, 0, 0));
            }
            m.push(Core::Math, Op::setrwc(0, 0, 0, false, true, false));
        }
        m.push(Core::Unpack, Op::li(reg_step, page_bytes_a / 16));
        for reg in &row_regs {
            m.push(Core::Unpack, Op::i_arith(IOp::Add, *reg, *reg, reg_step));
        }
        m.push(Core::Unpack, Op::li(reg_step, (n_tiles * page_bytes_b) / 16));
        m.push(Core::Unpack, Op::i_arith(IOp::Add, reg_b, reg_b, reg_step));
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            m.push(role, Op::EndLoop);
        }
    } else {
        // More rows than unpack scratch registers: the laid-out form.
        for k in 0..a_k {
            // `t_dim = rt_dim` (`reuse_a`): the reused operand is unpacked once per
            // row tile, the streamed one is walked by the MOP. The replay advances
            // the streamed operand's base by a tile per iteration
            // (`_llk_unpack_AB_matmul_mop_config_`, `llk_unpack_AB_matmul.h:298-330`),
            // so both bases are written again at every step, as
            // `_llk_unpack_configure_addresses_` does per call.
            for i in 0..m_tiles {
                let pa = page_a + (i * a_k + k) * page_bytes_a;
                // The streamed operand's k step is a whole row of `n_tiles`
                // tiles; the replay walks the tiles within the row.
                let pb = page_b + k * n_tiles * page_bytes_b;
                // Pacing around the context: `wait_for_next_context(2)` before the
                // base pair, a bare post after it and a get after the `MOP`
                // (`llk_unpack_AB_matmul.h:389-460`). The hardware has two config
                // contexts; without the credit a third pair overwrites one whose
                // `UNPACR`s are still in flight.
                m.push(Core::Unpack, Op::sem_poll_below(SEM_UNPACK_SYNC, 2));
                // A fresh base cache per step: with the page offset in a register
                // the pair is the same tuple on every step, and a shared cache
                // would skip the write after the first.
                let mut base_cache: [Option<(CbId, u32, Option<u8>)>; 2] = [None, None];
                m.push(Core::Unpack, Op::li(reg::A3, pa / 16));
                if let Some(base) = extra_a {
                    m.push(Core::Unpack, Op::i_arith(IOp::Add, reg::A3, reg::A3, base));
                }
                m.push(Core::Unpack, Op::li(reg::A4, pb / 16));
                if let Some(base) = extra_b {
                    m.push(Core::Unpack, Op::i_arith(IOp::Add, reg::A4, reg::A4, base));
                }
                unpack_bases_together(m, &mut base_cache, (cb_a, 0, Some(reg::A3)), (cb_b, 0, Some(reg::A4)))?;
                m.push(Core::Unpack, Op::unpacr_word(1, true, 0));
                if k == 0 && i == 0 {
                    m.push(Core::Unpack, Op::setadczw(true, true, Some(0), Some(0), Some(0), Some(0)));
                    for unit in [0u8, 1u8] {
                        m.push(Core::Unpack, Op::setadcx_word(unit, 0, TILE_ELEMENTS));
                    }
                }
                m.push(Core::Unpack, Op::mop(0, (n_tiles - 1) as u8, 0));
                m.push(Core::Unpack, Op::sem_get(SEM_UNPACK_SYNC));
                // The row's products. `_llk_math_matmul_` writes one `MOP` per
                // output tile and hands the reused bank back after the row's last
                // one (`TTI_SETRWC(p_setrwc::CLR_B, ..., SET_ABD_F)`,
                // `llk_math_matmul.h:1004-1032`); the hand-back is what frees the
                // `Src` bank for the next row's unpack.
                for j in 0..n_tiles {
                    m.push(Core::Math, Op::set_dst_target(acc_regs[usize::from((i * n_tiles + j) as u16)]));
                    m.push(Core::Math, Op::mop(1, 0, 0));
                }
                m.push(Core::Math, Op::setrwc(0, 0, 0, false, true, false));
            }
        }
    }
    // `DEST_TARGET` is section state: the ops whose rows are baked expect the
    // section start (`set_dest_section_base<DstStart::StartZero>`,
    // `cmath_common.h:313-323`).
    m.push(Core::Math, Op::thread_word(DEST_TARGET_REG_CFG_MATH_OFFSET, 0));
    // The block MOP also steps `dest` by 8 on `ADDR_MOD_0`; the SFPU rows that
    // follow are absolute and must not inherit that increment.
    m.push(
        Core::Math,
        thread_word(&[
            (thread::ADDR_MOD_DST_SEC0_DestIncr, 0u16),
            (thread::ADDR_MOD_DST_SEC0_DestCR, 0),
            (thread::ADDR_MOD_DST_SEC0_DestClear, 0),
        ])?,
    );
    Ok(())
}

/// One tile of a `matmul`: the recorded sixteen-`MVMUL` template, run by the
/// math `MOP` (`matmul_tile_mop`) on Blackhole, or the same template expanded
/// instruction by instruction on Quasar (`matmul_tile_quasar`), which has no
/// MOP template programming on this path.
pub(super) fn matmul_tile(
    m: &mut Kernel,
    cb_a: CbId,
    stage_a: bool,
    page_a: u32,
    extra_a: Option<u8>,
    cb_b: CbId,
    stage_b: bool,
    page_b: u32,
    extra_b: Option<u8>,
    acc_reg: DstId,
    dt_a: DType,
    dt_b: DType,
    b_transpose: bool,
    finish: bool,
    first: bool,
) -> Result<(), ttStatus> {
    match m.target {
        Target::Blackhole => {
            matmul_tile_mop(m, cb_a, stage_a, page_a, extra_a, cb_b, stage_b, page_b, extra_b, acc_reg, dt_a, dt_b, b_transpose, finish, first)
        }
        Target::Quasar => {
            matmul_tile_quasar(m, cb_a, stage_a, page_a, extra_a, cb_b, stage_b, page_b, extra_b, acc_reg, dt_a, dt_b, b_transpose, finish, first)
        }
    }
}

/// The end of a product's last tile: the Matrix Unit advanced the thread's
/// `DstId` counter as it walked the accumulator, and an `SFPLOAD`/`SFPSTORE`
/// address is relative to it, so the counter goes back to 0. Its writes are
/// still in flight, so the accumulator is not readable (the pack follows on
/// T2) until the unit drains.
pub(super) fn matmul_finish(m: &mut Kernel, cb_a: CbId, stage_a: bool, cb_b: CbId, stage_b: bool) {
    m.push(Core::Math, Op::WaitMatrix);
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, Op::CbPop { cb, n: 1 });
        }
    }
    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
}

pub(super) fn run(k: &mut Kernel, data_base: u32) -> Result<(), ttStatus> {
    let target = k.target;
    let a = analyze(k, data_base, target)?;
    let plan = &a.plan;
    let param = &a.param;
    let alloc = &a.alloc;
    let wide = a.wide;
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
    let mut acc_mask = a.acc_mask.clone();
    let mut matmul_prelude: Vec<(Core, Op)> = Vec::new();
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
        let reduce_dim = match *op {
            Op::Sum { acc, .. } | Op::Max { acc, .. } => {
                let Some(dim) = crate::dtype::ReduceDim::of(k.shape(acc)) else {
                    return Err(crate::status::internal_bug("lower: a reduce accumulator has no fold"));
                };
                Some(dim)
            }
            _ => None,
        };
        let start = m.len();
        'arm: {
            match *op {
                Op::Transpose { src } => {
                    let shape = k.shape(src);
                    if shape != RegShape::Tile {
                        let _ = (at, shape);
                        eprintln!("libskamandros: {}: transpose {src} has shape {shape:?}, but only a tile transposes", ttStatus::TT_ERROR_TRANSPOSE_OPERAND);
                        return Err(ttStatus::TT_ERROR_TRANSPOSE_OPERAND);
                    }
                    let dtype = k.dtype(src);
                    let out = dst_reg(alloc, owner(k, value))?;
                    // The page the tile comes from: a `load`'s own, or the
                    // compiler's staged copy of a computed value.
                    let mut scratch = Pool::new(&SCRATCH);
                    let (cb, staged, page, page_extra) = fpu_page(&mut m, k, plan, param, &loops, src, at, ttStatus::TT_ERROR_TRANSPOSE_OPERAND, &mut scratch)?;
                    if staged {
                        stage(&mut m, k, alloc, &acc_mask, src, cb)?;
                        m.push(Core::Unpack, Op::CbWait { cb, n: 1 });
                    }
                    // tt-metal's `transpose_tile` has two paths. A 32-bit `DstId`
                    // unpacks the page face-transposed into `DstId` and runs
                    // `transpose_dest_32b<false>` on the math thread; a 16-bit
                    // source (`bf16` here, which skamandros's unpacker cannot
                    // convert to a 32-bit `DstId`) does the whole transpose on the
                    // unpacker with `transpose_of_faces` and
                    // `within_face_16x16_transpose`, then datacopies the result.
                    if dtype == crate::dtype::DType::F32 {
                        // tt-metal's 32-bit arm, `transpose_tile`
                        // (`hw/inc/api/compute/transpose.h:129-134`):
                        // `llk_unpack_A<..., UnpackToDestEn>(transpose_of_faces=true,
                        // within_face_16x16_transpose=false)`
                        // (`llk_unpack_A.h:118,132-140`) unpacks the four faces
                        // into `DstId` in the transposed face order, the dummy
                        // `SrcB`/`SrcA` publications unblock the math, and
                        // `llk_math_transpose_dest<false, true>` runs
                        // `transpose_dest_32b<false>` in place.
                        //
                        // The face walk is the bf16 arm's: the source face is in
                        // the unpack *base* (`SETADCZW`'s `Z0Val` loses its low bit
                        // on this card), the destination face is `Z1Val`, and the
                        // `ch1` face step is the unpacker's own
                        // `UNP0_ADDR_CTRL_ZW_REG_1_Zstride` (`llk_unpack_common.h`
                        // programs it to a face, which is why `UnpackConfig` here
                        // carries it to the `DstId` bank).
                        match m.target {
                            Target::Quasar => {
                                // Quasar's 32-bit arm (`hw/inc/api/compute/transpose.h:76-87`):
                                // the unpacker writes the four faces straight into `DstId`
                                // (`transpose_of_faces=false`, `within_face_16x16_transpose=false`;
                                // `UNPACR_DEST` has no transpose), and the math thread's
                                // `_llk_math_transpose_dest_init_<true, true>` transposes the whole
                                // tile, faces included.
                                m.push(Core::Unpack, Op::Setdst { reg: out });
                                m.push(Core::Unpack, Op::unpack_config(0, false, dtype, false, false, 0));
                                push_unpack_base(&mut m, cb, 0, page, page_extra)?;
                                m.push(Core::Unpack, Op::unpacr(0, TILE_ELEMENTS, false, 0));
                            }
                            Target::Blackhole => {
                                let face_bytes = dtype.bytes() * 256;
                                m.push(Core::Unpack, Op::Setdst { reg: out });
                                for (src_face, dst_face) in [(0u32, 0u32), (2, 1), (1, 2), (3, 3)] {
                                    m.push(Core::Unpack, Op::setadczw(true, false, Some(0), Some(dst_face), None, None));
                                    m.push(Core::Unpack, Op::setadcx(0, 0, 256));
                                    m.push(Core::Unpack, Op::unpack_config(0, false, dtype, false, true, face_bytes));
                                    push_unpack_base(&mut m, cb, 0, page + src_face * face_bytes, page_extra)?;
                                    m.push(Core::Unpack, Op::unpacr(0, 256, false, 0));
                                }
                            }
                        }
                        // `_llk_unpack_set_srcb_dummy_valid_`
                        // (`llk_unpack_common.h:339`): both banks are published
                        // valid (zerosrc), because `transpose_dst` reads `SrcB`
                        // and `SrcA` and no unpack filled either.
                        // `_llk_unpack_set_srcb_dummy_valid_`
                        // (`llk_unpack_common.h:339`): both banks are published
                        // valid (zerosrc) on Blackhole, because `transpose_dst`
                        // reads `SrcB` and `SrcA` and no unpack filled either.
                        // Quasar's `_llk_unpack_set_srcb_dummy_valid_` publishes
                        // only `SrcB` (UNP_B), the bank `MOVD2B` writes; the
                        // math there never reads `SrcA`.
                        m.push(Core::Unpack, Op::UnpacrNopSetDvalid { unit: 1 });
                        if m.target == Target::Blackhole {
                            m.push(Core::Unpack, Op::UnpacrNopSetDvalid { unit: 0 });
                        }
                        transpose_dst(&mut m, out)?;
                    } else if dtype == crate::dtype::DType::Bf16 {
                        // A bf16 page cannot enter a 32-bit `DstId` through the
                        // unpacker; the load arm's `SrcA` widening is the way in.
                        // `transpose_of_faces` + `within_face_16x16_transpose`:
                        // source faces 0,2,1,3 land in SrcA faces 0..3.
                        //
                        // The source face is in the unpack *base*, not in channel
                        // 0's `Z`: on this card `SETADCZW`'s `Z0Val` loses its low
                        // bit (a probe of the four faces read 0,2,0,2 for `Z0` =
                        // 0,2,1,3), while `Z1Val` lands and the page offset does.
                        // So each face is unpacked from its own base, and channel
                        // 0's `Z` is pinned to 0 so an auto-increment cannot add a
                        // face on top of it.
                        let face_bytes = dtype.bytes() * 256;
                        for (i, (src_face, dst_face)) in [(0u32, 0u32), (2, 1), (1, 2), (3, 3)].into_iter().enumerate() {
                            m.push(Core::Unpack, Op::setadczw(true, false, Some(0), Some(dst_face), None, None));
                            m.push(Core::Unpack, Op::unpack_config(0, true, dtype, true, true, face_bytes));
                            push_unpack_base(&mut m, cb, 0, page + src_face * face_bytes, page_extra)?;
                            m.push(Core::Unpack, Op::unpacr(0, 256, i == 3, 0));
                        }
                        m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
                        // The band loop is tt-metal's datacopy MOP:
                        // `eltwise_unary_configure_addrmod` programs `ADDR_MOD_2`
                        // with `srca incr 8` / `dest incr 8` for `A2D`, and the MOP
                        // runs `MOVA2D(..., 0, ADDR_MOD_2, MOV_8_ROWS, 0)`, feeding
                        // the band index through the counters. It has to be slot 2:
                        // slot 0 is left as it is because `SFPSTORE` (and the other
                        // `SFPU` ops) carry `AddrMod=0`, so an increment parked there
                        // walks a *later* op's `DstId` address -- the accumulator fill
                        // after this transpose lands on the wrong rows, and the
                        // `matmul` that accumulates into them reads what the fill
                        // never wrote.
                        m.push(
                            Core::Math,
                            thread_word(&[
                                (thread::ADDR_MOD_AB_SEC2_SrcAIncr, 8),
                                (thread::ADDR_MOD_AB_SEC2_SrcBIncr, 0),
                                (thread::ADDR_MOD_AB_SEC2_SrcAClear, 0),
                                (thread::ADDR_MOD_AB_SEC2_SrcBClear, 0),
                            ])?,
                        );
                        m.push(
                            Core::Math,
                            thread_word(&[
                                (thread::ADDR_MOD_DST_SEC2_DestIncr, 8),
                                (thread::ADDR_MOD_DST_SEC2_DestCR, 0),
                                (thread::ADDR_MOD_DST_SEC2_FidelityClear, 0),
                            ])?,
                        );
                        for _ in 0..(DST_ROWS / 8) {
                            m.push(Core::Math, Op::mova2d(false, 0, 2, true, out, 0));
                        }
                        m.push(Core::Math, Op::setrwc(0, 0, 0, true, false, false));
                    } else {
                        // A tile of another dtype has no transpose lowering yet;
                        // it stays loud rather than taking a path that reads the
                        // bits as one of the two formats above.
                        let _ = (at, dtype);
                        eprintln!(
                            "libskamandros: {}: transpose {src} of {dtype:?} has no path; only f32 (TransposeDest) and bf16 (TransposeSrcB) are written",
                            ttStatus::TT_TODO_TRANSPOSE
                        );
                        return Err(ttStatus::TT_TODO_TRANSPOSE);
                    }
                    if staged {
                        m.push(Core::Unpack, Op::CbPop { cb, n: 1 });
                    }
                }
                Op::Matmul { .. } | Op::Sum { .. } if matches!(*op, Op::Matmul { .. }) || reduce_dim == Some(crate::dtype::ReduceDim::Row) => {
                    let (acc, a, b, b_transpose) = match *op {
                        Op::Matmul { acc, a, b, b_transpose } => (acc, a, b, b_transpose),
                        Op::Sum { acc, x, s } => (acc, x, s, false),
                        _ => {
                            return Err(crate::status::internal_bug("lower: the matmul/sum-row arm matched another op"));
                        }
                    };
                    if !k.is_acc(acc) {
                        let _ = at;
                        eprintln!("libskamandros: {}: matmul accumulator {acc} is {:?}, not an acc", ttStatus::TT_ERROR_MATMUL_ACC, k.kind_name(acc));
                        return Err(ttStatus::TT_ERROR_MATMUL_ACC);
                    }
                    let dt_a = k.dtype(a);
                    let dt_b = k.dtype(b);
                    let dtype = k.dtype(acc);
                    // Each operand is a `Src` register format; the two may differ
                    // (a bf8 weight times a bf16 activation). The accumulator may
                    // be wider than either, never narrower; `tf32` needs the
                    // 32-bit bank because only there does the unpacker produce it.
                    if !dt_a.is_float()
                        || !dt_b.is_float()
                        || ((dt_a == crate::dtype::DType::Tf32 || dt_b == crate::dtype::DType::Tf32) && dtype == crate::dtype::DType::Bf16)
                    {
                        let _ = (at, dt_a, dt_b, dtype);
                        eprintln!(
                            "libskamandros: {}: matmul {a}:{dt_a:?} x {b}:{dt_b:?} into {acc}:{dtype:?}: operands must be floats and a tf32 operand needs a 32-bit accumulator",
                            ttStatus::TT_ERROR_MATMUL_DTYPE
                        );
                        return Err(ttStatus::TT_ERROR_MATMUL_DTYPE);
                    }
                    // The accumulator is the `DstId` width; a `bf16` accumulator in a
                    // module whose bank is 32-bit would accumulate in FP32 instead.
                    if dtype == crate::dtype::DType::Bf16 && wide {
                        let _ = at;
                        eprintln!(
                            "libskamandros: {}: matmul accumulator {acc} is bf16 in a module whose DstId bank is 32-bit",
                            ttStatus::TT_ERROR_MATMUL_ACCUM_WIDE
                        );
                        return Err(ttStatus::TT_ERROR_MATMUL_ACCUM_WIDE);
                    }
                    // Both operands' run-time page indices are live together, so
                    // they come from one pool and land in distinct registers.
                    let mut scratch = Pool::new(&SCRATCH);
                    let (cb_a, stage_a, page_a, extra_a) = fpu_page(&mut m, k, plan, param, &loops, a, at, ttStatus::TT_ERROR_MATMUL_OPERAND, &mut scratch)?;
                    let (cb_b, stage_b, page_b, extra_b) = fpu_page(&mut m, k, plan, param, &loops, b, at, ttStatus::TT_ERROR_MATMUL_OPERAND, &mut scratch)?;
                    // A computed operand has no page: the compiler packs it into its
                    // own and the Matrix Unit reads that.
                    if stage_a {
                        stage(&mut m, k, alloc, &acc_mask, a, cb_a)?;
                    }
                    if stage_b {
                        stage(&mut m, k, alloc, &acc_mask, b, cb_b)?;
                    }
                    // The accumulator's block: a tile is the `1 x 1` case, so
                    // this per-tile sequence is emitted once per tile of the block.
                    // The operands are blocks too -- `a` is `m x k`, `b` is `k x n`
                    // -- and their shapes are the pairing. tt-metal's compute kernel
                    // runs the same nest over its subblock (`bmm_large_block_zm.cpp`
                    // `for i in out_subblock_h: for j in out_subblock_w: for kt in
                    // in0_block_w: matmul_tiles(...)`).
                    let acc_regs = dst_regs(alloc, acc)?;
                    let (m_tiles, n_tiles) = k.shape(acc).tiles();
                    let (a_m, a_k) = k.shape(a).tiles();
                    let (b_k, b_n) = k.shape(b).tiles();
                    if a_m != m_tiles || b_n != n_tiles || a_k != b_k {
                        let _ = (a_m, a_k, b_k, b_n);
                        eprintln!(
                            "libskamandros: {}: matmul {a} {a_m}x{a_k} by {b} {b_k}x{b_n} does not tile the accumulator {acc} {m_tiles}x{n_tiles}",
                            ttStatus::TT_ERROR_MATMUL_OPERAND
                        );
                        return Err(ttStatus::TT_ERROR_MATMUL_OPERAND);
                    }
                    // `matmulT` is one 32x32 page the unpacker reads transposed.
                    // A block's tile grid would have to be transposed too (its
                    // K-face and N-face tiles swapped), which neither the unpacker
                    // nor this walk does; the pass that forms `matmulT` fuses a
                    // tile `transpose`, so a hand-written block form is refused
                    // rather than lowered as a per-tile transpose.
                    if b_transpose && (b_k > 1 || b_n > 1) {
                        let _ = (b_k, b_n);
                        eprintln!("libskamandros: {}: matmulT {b} is a {b_k}x{b_n} block; only a single-tile transpose is written", ttStatus::TT_TODO_MATMUL);
                        return Err(ttStatus::TT_TODO_MATMUL);
                    }
                    // A computed block operand would have to be staged once per
                    // tile; the staging path packs one page.
                    if (stage_a && (a_m > 1 || a_k > 1)) || (stage_b && (b_k > 1 || b_n > 1)) {
                        let _ = (stage_a, stage_b);
                        eprintln!(
                            "libskamandros: {}: matmul with a computed block operand: a {a_m}x{a_k} staged {stage_a}, b {b_k}x{b_n} staged {stage_b}, and staging packs one page",
                            ttStatus::TT_TODO_ACCESS_SHAPE
                        );
                        return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                    }
                    // The Matrix Unit's address modifiers, fidelity state and
                    // `DstId` counters are one per program, not per tile: tt-metal
                    // writes them in `_llk_math_matmul_init_`
                    // (`llk_math_matmul.h:866`), so the tile body carries only
                    // its unpacks and its products.
                    // The per-face path writes its own address modifiers inside
                    // the tile; the MOP's are tt-metal's init-time table.
                    let programmed = m.iter().any(|(c, op)| c == Core::Unpack && matches!(op, Op::Replay { index: 0, .. }));
                    // The address modifiers are a per-block state, written here
                    // and not at the program's head: an eltwise or lane op between
                    // the head and this matmul programs the same `ADDR_MOD`
                    // counters, and the head-written table would be its values by
                    // the time the `MOP` expanded (measured: `src_a_row=8` from
                    // the broadcast's `SrcA` step). tt-metal writes the table in
                    // `_llk_math_matmul_init_`, once per block, immediately before
                    // it (`llk_math_matmul.h:866`). Quasar's table is the
                    // eight-row-FPU geometry, not this one, and is written by
                    // `quasar_matmul_config`.
                    match m.target {
                        Target::Blackhole => matmul_config(&mut m, b_transpose, dt_a.is_packed() && dt_b.is_packed())?,
                        Target::Quasar => quasar_matmul_config(&mut m, dt_a, dt_b)?,
                    }
                    // Quasar has no MOP template programming on this path: its tile
                    // bodies emit the recorded sequences directly (see
                    // `matmul_tile_mop`), so the Blackhole configurators — pure
                    // `Replay` recording against BH template words — never run.
                    match m.target {
                        Target::Blackhole => {
                            if !programmed {
                                // The two templates are programmed once, at the head of
                                // the program, and never inside a loop again: `MopCfg` is
                                // write-only state the expander samples during an
                                // expansion, and a write that lands inside a loop can
                                // arrive while the previous tile's `MOP` is expanding
                                // (`MOPExpander.md`, "Configuration"). tt-metal's own init
                                // is per block, before the k loop
                                // (`llk_unpack_AB_matmul.h:285`, `llk_math_matmul.h:866`).
                                let lofi = dt_a.is_packed() && dt_b.is_packed();
                                let phases = matmul_fidelity_phases(dt_a, dt_b);
                                let mut cfg = Kernel { target: m.target, ..Default::default() };
                                matmul_configure_mop(&mut cfg, b_transpose, lofi, phases)?;
                                let tile_units = cb_page_bytes(&m, cb_b)? / 16;
                                matmul_configure_unpack_mop(&mut cfg, tile_units)?;
                                matmul_prelude.extend(cfg.take_ops());
                            }
                        }
                        Target::Quasar => {}
                    }
                    let page_bytes_a = cb_page_bytes(&m, cb_a)?;
                    let page_bytes_b = cb_page_bytes(&m, cb_b)?;
                    // A block's pages are its tiles, row-major: `a`'s row is `a_k`
                    // tiles wide and `b`'s `b_n`. The K walk is one loop: the tile
                    // is the loop body and the page indices are two registers the
                    // body advances, so the image carries one tile per `(i, j)` and
                    // not one per `(i, j, k)`. tt-metal's own compute kernel walks
                    // this nest with its `kt` a C variable over `in0_block_w`.
                    let units_a = page_bytes_a / 16;
                    let units_b = (b_n * page_bytes_b) / 16;
                    // `a_k == 1` finishes each tile inside the branch below; the
                    // loop form finishes once after its K loop. Both release the
                    // staged operands' pages, so exactly one of the two may run:
                    // `matmul_finish` pops once per staged operand, and a tile that
                    // finished in the branch has already popped (`lower.rs`, the
                    // one-push-two-pops that left `%v` outside its circular-buffer operation in the
                    // Q4_0 GEMV).
                    // tt-metal's `matmul_block` walks the whole out block per k
                    // step: the unpack loops the reuse rows and the MOP's count
                    // walks the streamed tiles, so the block is one unpack per row
                    // per k step, not one per output tile. The replay's DstId rows
                    // are relative to the tile's base, so the accumulator's tiles
                    // have to be consecutive `DstId` slots (they are, for a block:
                    // the MOP tile body addresses `base + relative row`).
                    // tt-metal's block shape on Blackhole; Quasar has no
                    // counter-driven block MOP (no SETADCXX in its ISA — its
                    // unpacks are descriptor-driven), so Quasar block shapes
                    // take the tile path (`matmul_tile_quasar`).
                    let block_mop = match m.target {
                        crate::kernel::Target::Blackhole => true,
                        crate::kernel::Target::Quasar => false,
                    };
                    if block_mop {
                        matmul_block_mop(
                            &mut m,
                            cb_a,
                            page_a,
                            extra_a,
                            cb_b,
                            page_b,
                            extra_b,
                            &acc_regs,
                            dt_a,
                            dt_b,
                            b_transpose,
                            m_tiles,
                            n_tiles,
                            a_k,
                            page_bytes_a,
                            page_bytes_b,
                        )?;
                        matmul_finish(&mut m, cb_a, stage_a, cb_b, stage_b);
                        break 'arm;
                    }
                    let mut finish_after_loops = false;
                    for i in 0..m_tiles {
                        for j in 0..n_tiles {
                            let acc_reg = acc_regs[usize::from((i * n_tiles + j) as u16)];
                            if a_k == 1 {
                                let (pb, eb) = tile_page(page_b, extra_b, j, page_bytes_b);
                                matmul_tile(
                                    &mut m,
                                    cb_a,
                                    stage_a,
                                    page_a,
                                    extra_a,
                                    cb_b,
                                    stage_b,
                                    pb,
                                    eb,
                                    acc_reg,
                                    dt_a,
                                    dt_b,
                                    b_transpose,
                                    true,
                                    i == 0 && j == 0,
                                )?;
                                break 'arm;
                            }
                            let pa = i * a_k * page_bytes_a;
                            let pb = j * page_bytes_b;
                            finish_after_loops = true;
                            let (reg_a, reg_b, reg_step) = (scratch.take()?, scratch.take()?, scratch.take()?);
                            m.push(Core::Unpack, Op::li(reg_a, pa / 16));
                            m.push(Core::Unpack, Op::li(reg_b, pb / 16));
                            for (reg, base) in [(reg_a, extra_a), (reg_b, extra_b)] {
                                if let Some(base) = base {
                                    m.push(Core::Unpack, Op::i_arith(IOp::Add, reg, reg, base));
                                }
                            }
                            for role in [Core::Unpack, Core::Math, Core::Pack] {
                                m.push(role, Op::Loop { count: a_k });
                            }
                            matmul_tile(
                                &mut m,
                                cb_a,
                                stage_a,
                                0,
                                Some(reg_a),
                                cb_b,
                                stage_b,
                                0,
                                Some(reg_b),
                                acc_reg,
                                dt_a,
                                dt_b,
                                b_transpose,
                                false,
                                i == 0 && j == 0,
                            )?;
                            m.push(Core::Unpack, Op::li(reg_step, units_a));
                            m.push(Core::Unpack, Op::i_arith(IOp::Add, reg_a, reg_a, reg_step));
                            m.push(Core::Unpack, Op::li(reg_step, units_b));
                            m.push(Core::Unpack, Op::i_arith(IOp::Add, reg_b, reg_b, reg_step));
                            for role in [Core::Unpack, Core::Math, Core::Pack] {
                                m.push(role, Op::EndLoop);
                            }
                            scratch.give(reg_step);
                            scratch.give(reg_b);
                            scratch.give(reg_a);
                        }
                    }
                    if finish_after_loops {
                        matmul_finish(&mut m, cb_a, stage_a, cb_b, stage_b);
                    }
                }
                // `sum col`/`max col`: `GAPOOL`/`GMPOOL` fold each 16x16 face over
                // its rows into the destination row, one value per column, and the
                // pack's edge mask drops everything below row 0 — tt-metal's
                // `_llk_math_reduce_` for `REDUCE_COL`.
                Op::Sum { .. } | Op::Max { .. } => {
                    let (acc, x, scaler, max) = match *op {
                        Op::Sum { acc, x, s } => (acc, x, Some(s), false),
                        Op::Max { acc, x, s } => (acc, x, Some(s), true),
                        _ => {
                            return Err(crate::status::internal_bug("lower: the reduce arm matched another op"));
                        }
                    };
                    let Some(dim) = reduce_dim else {
                        return Err(crate::status::internal_bug("lower: a reduce has no fold"));
                    };
                    if dim == crate::dtype::ReduceDim::Scalar {
                        let _ = dim;
                        eprintln!("libskamandros: {}: reduce {acc} of {x} over {dim:?} has no pool instruction", ttStatus::TT_TODO_REDUCE);
                        return Err(ttStatus::TT_TODO_REDUCE);
                    }
                    // `max` needs a `SrcB` row of exactly 1.0 (`GMPOOL` scales by
                    // the exponent). It names no scaler, so the compiler's own
                    // page (`plan.ones`) is the operand.
                    let dt_x = k.dtype(x);
                    let dtype = k.dtype(acc);
                    if dtype == crate::dtype::DType::Bf16 && wide {
                        let _ = at;
                        eprintln!(
                            "libskamandros: {}: reduce accumulator {acc} is bf16 in a module whose DstId bank is 32-bit",
                            ttStatus::TT_ERROR_MATMUL_ACCUM_WIDE
                        );
                        return Err(ttStatus::TT_ERROR_MATMUL_ACCUM_WIDE);
                    }
                    let mut scratch = Pool::new(&SCRATCH);
                    let (cb_x, stage_x, page_x, extra_x) = fpu_page(&mut m, k, plan, param, &loops, x, at, ttStatus::TT_ERROR_REDUCE_OPERAND, &mut scratch)?;
                    let (cb_b, stage_b, page_b, extra_b, dt_b) = match scaler {
                        Some(scaler) => {
                            let dt_s = k.dtype(scaler);
                            if dt_s != dt_x {
                                let _ = (dt_s, dt_x);
                                eprintln!("libskamandros: {}: reduce {acc} of {x}:{dt_x:?} scales by {scaler}:{dt_s:?}", ttStatus::TT_ERROR_REDUCE_DTYPE);
                                return Err(ttStatus::TT_ERROR_REDUCE_DTYPE);
                            }
                            let (cb, staged, page, extra) =
                                fpu_page(&mut m, k, plan, param, &loops, scaler, at, ttStatus::TT_ERROR_REDUCE_OPERAND, &mut scratch)?;
                            (cb, staged, page, extra, dt_s)
                        }
                        None => {
                            // `max` names its page like `sum` does: the parser
                            // mints a 1.0 page and its `fill`, so there is no
                            // compiler-supplied one to fall back on.
                            let _ = dt_x;
                            eprintln!(
                                "libskamandros: {}: reduce {acc} of {x}:{dt_x:?} names no scaler, and the pool reads one in SrcB",
                                ttStatus::TT_TODO_REDUCE
                            );
                            return Err(ttStatus::TT_TODO_REDUCE);
                        }
                    };
                    // A computed operand has no page: the compiler stages it, and
                    // the unpacker waits for that page before the first face.
                    if stage_x {
                        stage(&mut m, k, alloc, &acc_mask, x, cb_x)?;
                        m.push(Core::Unpack, Op::CbWait { cb: cb_x, n: 1 });
                    }
                    if stage_b {
                        if let Some(scaler) = scaler {
                            stage(&mut m, k, alloc, &acc_mask, scaler, cb_b)?;
                        }
                        m.push(Core::Unpack, Op::CbWait { cb: cb_b, n: 1 });
                    }
                    if !k.is_acc(acc) {
                        let _ = at;
                        eprintln!("libskamandros: {}: reduce destination {acc} is {:?}, not an acc", ttStatus::TT_ERROR_REDUCE_ACC, k.kind_name(acc));
                        return Err(ttStatus::TT_ERROR_REDUCE_ACC);
                    }
                    let base = dst_reg(alloc, acc)?;
                    // The accumulator's rows are written; `reg_sync` places the
                    // wait for the packer to give the section back.
                    // `reduce_configure_addrmod`: entry 0 clears the phase, 1 and 2
                    // step `SrcB`/`DstId`, and 3 steps only the phase.
                    for entry in [
                        // `ADDR_MOD_0`: no increments, and the phase is cleared.
                        vec![
                            (thread::ADDR_MOD_AB_SEC0_SrcAIncr, 0u16),
                            (thread::ADDR_MOD_AB_SEC0_SrcBIncr, 0),
                            (thread::ADDR_MOD_AB_SEC0_SrcBClear, 0),
                        ],
                        vec![
                            (thread::ADDR_MOD_DST_SEC0_DestIncr, 0),
                            (thread::ADDR_MOD_DST_SEC0_DestCR, 0),
                            (thread::ADDR_MOD_DST_SEC0_FidelityClear, 1),
                        ],
                        // `ADDR_MOD_1`: one `SrcB` row and one `DstId` row.
                        vec![(thread::ADDR_MOD_AB_SEC1_SrcBIncr, 1)],
                        vec![(thread::ADDR_MOD_DST_SEC1_DestIncr, 1)],
                        // `ADDR_MOD_2`: eight of each.
                        vec![(thread::ADDR_MOD_AB_SEC2_SrcBIncr, 8)],
                        vec![(thread::ADDR_MOD_DST_SEC2_DestIncr, 8)],
                        // `ADDR_MOD_3`: no increments, the next phase.
                        vec![(thread::ADDR_MOD_AB_SEC3_SrcBIncr, 0)],
                        vec![(thread::ADDR_MOD_DST_SEC3_DestIncr, 0), (thread::ADDR_MOD_DST_SEC3_FidelityIncr, 1)],
                        vec![(thread::FIDELITY_BASE_Phase, 0)],
                    ] {
                        m.push(Core::Math, thread_word(&entry)?);
                    }
                    m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
                    if dim == crate::dtype::ReduceDim::Row {
                        // tt-metal's `_llk_math_reduce_` for `REDUCE_ROW`: each
                        // face pair folds into one row of the accumulator (the
                        // haloized unpack presents the face transposed, so the fold
                        // runs along the tile's original rows), and
                        // `reduce_row_perform_transpose` turns that row into the
                        // result's column 0. Only `max` reaches this arm: `sum row`
                        // is the Matrix Unit's matmul above.
                        m.push(Core::Unpack, Op::unpack_config(0, true, dt_x, true, false, 0));
                        m.push(Core::Unpack, Op::unpack_config(1, true, dt_b, false, false, 0));
                        for group in 0..2u32 {
                            let dst_off = 32 * group;
                            for half in 0..2u32 {
                                let face = 2 * group + half;
                                // One face into `SrcA` and one row of the scaler
                                // into `SrcB` (16 elements): tt-metal's AB-reduce
                                // unpack.
                                if target == Target::Blackhole {
                                    m.push(
                                        Core::Unpack,
                                        Op::Setadczw {
                                            w0: None,
                                            w1: None,
                                            u0: true,
                                            u1: false,
                                            z0: Some(face),
                                            // The face the fold reads is the bank's
                                            // face 0: the fold's counter is reset after
                                            // every face (see the scaler below).
                                            z1: Some(0),
                                        },
                                    );
                                }
                                push_unpack_base(&mut m, cb_x, 0, page_x, extra_x)?;
                                if target == Target::Quasar {
                                    // The Quasar pool reads SrcA rows 0..15
                                    // (`src_a_rwc` is zero), so every transposed
                                    // face unpacks to SrcA face 0, as tt-metal's
                                    // `_llk_unpack_reduce_mop_config_` does
                                    // (`UNPACR0_FACE_INC(0, 1, ...)`).
                                    m.push(Core::Unpack, Op::UnpacrFace { unit: 0, dst_face: 0, src_face: face as u8, dvalid: true });
                                } else {
                                    m.push(Core::Unpack, Op::unpacr(0, FACE_ELEMENTS, true, 0));
                                }
                                m.push(
                                    Core::Unpack,
                                    Op::Setadczw {
                                        w0: None,
                                        w1: None,
                                        u0: false,
                                        u1: true,
                                        z0: Some(face),
                                        // The scaler row lands at the destination
                                        // face the fold addresses: the reader hands
                                        // the `Src` bank back after every face, so
                                        // each face's row is written to face 0 (on
                                        // Quasar `UNPACR1_FACE`'s dst-face operand,
                                        // tt-metal's `UNPACR1_FACE_INC(0, 0, ...)`).
                                        z1: Some(0),
                                    },
                                );
                                push_unpack_base(&mut m, cb_b, 1, page_b, extra_b)?;
                                m.push(Core::Unpack, Op::unpacr(1, 16, true, 0));
                                // The first face of a pair hands both banks back
                                // (`CLR_AB`); the second leaves them, because
                                // `TRNSPSRCB` reads the `SrcB` bank the fold just
                                // consumed (tt-metal's `CLR_AB` then `CLR_NONE`).
                                m.push(Core::Math, Op::gmpool(half == 0, half == 0, 0, 0, base, dst_off, 3));
                            }
                            // `reduce_row_perform_transpose<true>`, op for op: the
                            // high 16 bits of the fold's row go to `SrcB` rows
                            // 16..31, are transposed there and come back to the
                            // `DstId`; then the low 16 bits make the same trip. The
                            // passes are separate because `DEST_NORM` and
                            // `DEST_32B_LOW` are the two halves of one 32-bit `DstId`
                            // element, and each pass rewrites the half it moved.
                            //
                            // `Fp32_enabled` is cleared around the moves on
                            // Blackhole (tt-metal issue #449) and restored after;
                            // denormals stay enabled in `Src` so the low halves
                            // survive the moves. The sequence never touches `SrcA`,
                            // so there is no format switch here either.
                            match target {
                                Target::Quasar => {
                                    // tt-metal's `_llk_math_reduce_row_max_mop_config_`
                                    // (`llk_math_reduce.h:183-190`): the fold's row goes
                                    // into `SrcB` rows 32..47 transposed — Quasar has no
                                    // `TRNSPSRCB`, the transpose is `MOVD2B`'s own bit —
                                    // and comes back into the `DstId` rows whose first
                                    // column the pack keeps. tt-metal's MOP follows the
                                    // transpose with an untransposed `MOVD2B` for its
                                    // multi-tile accumulation; this lowering accumulates
                                    // in `DstId` itself, so only the transpose is needed.
                                    // qsr v1.18.0 models the transpose bit: the row-max
                                    // gate is bit-exact on the simulator.
                                    m.push(Core::Math, Op::movd2b(false, 32, 0, false, false, true, base, dst_off));
                                    for chunk in 0..2u32 {
                                        m.push(Core::Math, Op::movb2d(false, 32 + 8 * chunk, 0, true, false, base, dst_off + 8 * chunk));
                                    }
                                }
                                Target::Blackhole => {
                                    if wide {
                                        m.push(Core::Math, Op::alu_acc_ctrl(true, true));
                                        // The high pass, measured correct on the card: the
                                        // fold's row goes to `SrcB` rows 16..31, is
                                        // transposed there, and comes back as `DstId` column
                                        // 0. This silicon's `MOVD2B`/`MOVB2D` with the
                                        // 32-bit low operand replaces the whole element
                                        // instead of merging into its low half, so the
                                        // low-half pass is not emitted at all: the values
                                        // arrive rounded to their high 16 bits.
                                        m.push(Core::Math, Op::movd2b(false, 16, 0, false, false, false, base, dst_off));
                                        m.push(Core::Math, Op::Trnspsrcb);
                                        m.push(Core::Math, Op::movd2b(false, 16, 0, false, false, false, base, dst_off));
                                        for chunk in 0..4u32 {
                                            m.push(Core::Math, Op::movb2d(false, 16 + 4 * chunk, 0, false, true, base, dst_off + 4 * chunk));
                                        }
                                        m.push(Core::Math, Op::alu_acc_ctrl(true, false));
                                    } else {
                                        // `reduce_row_perform_transpose<false>`, the arm
                                        // tt-lang takes on Blackhole (full-fp32 row reduce
                                        // is unavailable there, tt-metal #47311): a 16-bit
                                        // `DstId` element is one `SrcB` element, so the fold's
                                        // row is moved whole, transposed, and added back
                                        // over a zeroed `SrcA` — no half split and no
                                        // format switch.
                                        m.push(Core::Math, Op::movd2b(false, 16, 0, false, false, false, base, dst_off));
                                        m.push(Core::Math, Op::Trnspsrcb);
                                        // tt-metal moves the row again after the transpose
                                        // (its multi-tile accumulation). Row 16's column 0
                                        // is the same element before and after the move, and
                                        // the pack keeps column 0, so the fold's values
                                        // survive.
                                        m.push(Core::Math, Op::movd2b(false, 16, 0, false, false, false, base, dst_off));
                                        // The two `SETRWC(CR_B, +8)`s: the transposed block
                                        // is `SrcB` rows 16..31, which is where the adds
                                        // read from. A counter value is four bits, so the
                                        // increment instruction is what reaches 16.
                                        for _ in 0..2 {
                                            m.push(Core::Math, Op::incrwc(0, 8, 0));
                                        }
                                        m.push(Core::Math, Op::zerosrc(false, true, false, false, true));
                                        // Two eight-row adds over the zeroed `SrcA` copy the
                                        // transposed face; `ADDR_MOD_2` steps `SrcB` and
                                        // `DstId` by eight rows.
                                        for _ in 0..2 {
                                            m.push(Core::Math, Op::elw(ElwOp::Add, Bcast::None, 2, 0, 3, false, base, dst_off));
                                        }
                                    }
                                }
                            }
                            // `SETRWC(CLR_AB, 0, 0, 0, 0, SET_BD)`: hand both banks
                            // back before the next pair unpacks.
                            m.push(Core::Math, Op::setrwc(0, 0, 0, true, true, false));
                        }
                        m.push(Core::Math, Op::WaitMatrix);
                        // The pack's edge mask keeps column 0 of every row, and the
                        // fold's column lands at rows 0..15 and 32..47; the rows
                        // between (16..31 and 48..63) would pack stale elements, so
                        // they are written as the zeros the result defines.
                        m.push(Core::Math, Op::lane_const(LRegId(0), 0.0f32.to_bits()));
                        for row in (16..32).chain(48..DST_ROWS).step_by(2) {
                            m.push(Core::Math, Op::sfpstore(LRegId(0), base, row, storage(crate::dtype::DType::F32)));
                        }
                        m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
                        acc_mask.insert(acc, PackMask::Row);
                    } else {
                        // Four faces, `SrcA` (256 elements) and the scaler's row (16
                        // elements) each: tt-metal's AB-reduce unpack, then the fold.
                        // The scaler carries the factor in row 0 of each face
                        // (`prepare_reduce_scaler`'s row-0 fill).
                        for face in 0..4u32 {
                            // One face into `SrcA` and one row of the scaler into
                            // `SrcB` (16 elements): tt-metal's AB-reduce unpack.
                            if target == Target::Blackhole {
                                m.push(
                                    Core::Unpack,
                                    Op::Setadczw {
                                        w0: None,
                                        w1: None,
                                        u0: true,
                                        u1: false,
                                        z0: Some(face),
                                        // Face 0 of the bank: the fold resets its
                                        // counters after every face, so each face's
                                        // data is written where the fold reads it.
                                        z1: Some(0),
                                    },
                                );
                            }
                            m.push(Core::Unpack, Op::unpack_config(0, true, dt_x, false, false, 0));
                            push_unpack_base(&mut m, cb_x, 0, page_x, extra_x)?;
                            if target == Target::Quasar {
                                // tt-metal's `_llk_unpack_reduce_mop_config_`
                                // (`llk_unpack_reduce.h:47-55`): each data face goes
                                // to SrcA face 0 with `Dst_Face_Idx_Inc = 0`, and the
                                // math pool reads `src_a_rwc` (rows 0..15).
                                m.push(Core::Unpack, Op::UnpacrFace { unit: 0, dst_face: 0, src_face: face as u8, dvalid: true });
                            } else {
                                m.push(Core::Unpack, Op::unpacr(0, FACE_ELEMENTS, true, 0));
                            }
                            m.push(
                                Core::Unpack,
                                Op::Setadczw {
                                    w0: None,
                                    w1: None,
                                    u0: false,
                                    u1: true,
                                    z0: Some(face),
                                    // Face 0 of the bank: the fold resets its
                                    // counters after every face, so each face's
                                    // data is written where the fold reads it.
                                    z1: Some(0),
                                },
                            );
                            m.push(Core::Unpack, Op::unpack_config(1, true, dt_b, false, false, 0));
                            push_unpack_base(&mut m, cb_b, 1, page_b, extra_b)?;
                            m.push(Core::Unpack, Op::unpacr(1, 16, true, 0));
                            // Faces 0 and 2 fold into the first half of row 0, faces 1
                            // and 3 into the second (tt-metal's `SETRWC(CR_D, 8)`
                            // twice).
                            let dst_off = if face % 2 == 0 { 0u32 } else { 16 };
                            // The fold's fidelity phases: `math_fidelity_schedule`
                            // (`cmath_common.h:52-77`). `SrcA` carries the data, so
                            // a `Tf32` register (an `f32` operand) needs all four and
                            // a `Float16_b` one (a `bf16` operand, which has no low
                            // mantissa bits) needs exactly one — qsr refuses the
                            // extra ones (`check_fidelity_phase: fidelity_phase=1
                            // src_a_fmt=5 ... one phase covers SrcA`). The last phase
                            // clears the counter.
                            //
                            // `max` takes the same phases: tt-metal's
                            // `_llk_math_reduce_col_mop_config_` is templated on the
                            // pool type only, so `GMPOOL` issues the identical
                            // sequence (`ADDR_MOD_2` for every phase but the last,
                            // the clearing `ADDR_MOD_0` after it), and qsr checks the
                            // phase counter for a pool (`GMPOOL in fidelity phase
                            // 1`).
                            // A `max` is LoFi whatever the operands are
                            // (`_llk_math_reduce_init_`: "MAX always runs LoFi"),
                            // so its fold is one pool per face; a `sum` folds the
                            // `math_fidelity_schedule` phases above.
                            let phases: &[u32] = match target {
                                Target::Blackhole => {
                                    if max {
                                        &[0]
                                    } else {
                                        &[3, 3, 3, 0]
                                    }
                                }
                                Target::Quasar => {
                                    // `has_low_mantissa` (`cmath_common.h:53-54`): a
                                    // `Tf32`/`F32` `SrcA` carries low mantissa bits, so
                                    // a `sum` folds all four fidelity phases; a
                                    // `Float16_b`/bf16 `SrcA` carries none, so one phase
                                    // covers it. A `max` is LoFi whatever the operands.
                                    if max || !matches!(dt_x, crate::dtype::DType::F32 | crate::dtype::DType::Tf32) {
                                        &[0]
                                    } else {
                                        &[3, 3, 3, 0]
                                    }
                                }
                            };
                            for &addr_mod in phases {
                                m.push(
                                    Core::Math,
                                    if max {
                                        Op::gmpool(false, false, addr_mod, 0, base, dst_off, 3)
                                    } else {
                                        Op::gapool(false, false, addr_mod, base, dst_off, 3)
                                    },
                                );
                            }
                            // `SETRWC(CLR_AB, 0, 0, 0, 0, SET_AD)`: hand both banks back
                            // and leave the counters where the face started.
                            m.push(Core::Math, Op::setrwc(0, 0, 0, true, true, false));
                        }
                        m.push(Core::Math, Op::WaitMatrix);
                        // The pack's edge mask keeps the first row of *every* face,
                        // and the fold only writes faces 0 and 1; the packer cannot
                        // select faces, so faces 2 and 3 (the lower half of the tile)
                        // are written as the zeros the result defines.
                        m.push(Core::Math, Op::lane_const(LRegId(0), 0.0f32.to_bits()));
                        for row in (32..DST_ROWS).step_by(2) {
                            m.push(Core::Math, Op::sfpstore(LRegId(0), base, row, storage(crate::dtype::DType::F32)));
                        }
                        m.push(Core::Math, Op::setrwc(0, 0, 0, false, false, false));
                        acc_mask.insert(acc, PackMask::Col);
                    }
                    // A staged operand's page is the compiler's: release it once
                    // the fold has drained it.
                    for (cb, staged) in [(cb_x, stage_x), (cb_b, stage_b)] {
                        if staged {
                            m.push(Core::Unpack, Op::CbPop { cb, n: 1 });
                        }
                    }
                }
                // Diagnostic dump op (parser `movb2d`): already a machine op,
                // emitted as-is into the math stream.
                Op::Movb2d { .. } => {
                    m.push(Core::Math, op.clone());
                }
                // The arms above cover every `Op`; the matmul/sum-row one is
                // guarded, so the compiler cannot see it does, and a new variant
                _ => {}
            }
            break 'arm;
        }
        for (core, op) in m.drain_from(start) {
            k.attach_after_virtual(at, core, op);
        }
    }
    for (core, op) in matmul_prelude.into_iter().rev() {
        k.prepend_machine(core, op);
    }
    Ok(())
}

/// One whole `SETC16` `ThreadConfig` word composed from `fields`.
pub(super) fn thread_word(fields: &[(tt_isa::cfg::ThreadConfigField, u16)]) -> Result<Op, ttStatus> {
    let Some(first) = fields.first() else {
        return Err(crate::status::internal_bug("lower: a thread config has no fields"));
    };
    let mut entry = tt_isa::arch::blackhole::backend::ThreadConfigEntry::zeroed(first.0.addr32());
    for &(field, value) in fields {
        entry = match entry.set(field, value) {
            Ok(entry) => entry,
            Err(_) => {
                return Err(crate::status::internal_bug(format_args!("lower: thread config value {value} does not fit {field:?}")));
            }
        };
    }
    Ok(Op::thread_word(entry.addr32(), entry.value()))
}

/// The page a `load` names, the way tt-metal's `get_tile_l1_byte_address`
/// computes it: `(fifo_rd_ptr + fifo_page_size * tile_index) << 4`
/// (`cb_api.h:143-151`).
///
/// `tile_index` there is `matmul_tiles`' run-time argument, so it is not
/// required to be a constant here either. A constant folds into the base word
/// the encoder writes; anything else is evaluated in the role that *uses* the
/// address -- the unpacker for a `load`, the packer for a `store` -- and
/// returned as the register that holds `tile_index * (page_bytes / 16)`, added
/// to the base word when it is written.
///
/// The role matters: the three Tensix threads have separate register files, so
/// a register the unpacker wrote means nothing to the packer. Computing the
/// pack's index in the unpack role is how a `store ... [i]` once read a stale
/// zero (and looked correct only because the write pointer had advanced by the
/// same page).
/// Write a cb page into a `Config` word with the real Blackhole instruction
/// sequence: drain the unit, build the address in `T0`, stage it with
/// `SETDMAREG`, write it with `WRCFG`, and (for the unpacker) stall until the
/// config write lands before the `UNPACR` that reads it. Quasar names the same
/// page as a buffer-descriptor tile index through its own ops.
pub(super) fn emit_cb_base(
    m: &mut Kernel,
    core: Core,
    cb: CbId,
    cfg: u16,
    offset: u32,
    extra: Option<u8>,
    unpack_unit: Option<u8>,
    wait: bool,
) -> Result<(), ttStatus> {
    use tt_isa::arch::blackhole::backend::{block, cond};
    if offset % 16 != 0 {
        return Err(ttStatus::TT_ERROR_BUFFER_OFFSET_OVERFLOW);
    }
    let units = offset / 16;
    let cb_at = i32::from(cb.0) * crate::riscv::cb::STRIDE as i32;
    if wait {
        match unpack_unit {
            Some(unit) => m.push(core, Op::WaitUnpacker { unit }),
            None => m.push(core, Op::WaitPacker),
        }
    }
    // A run-time page index names a register the caller may also have named as
    // the address accumulator, so copy it to `T1` first. The address build
    // below uses only `T0` (accumulator) and `T2` (immediates).
    if let Some(extra) = extra {
        if extra != reg::T1 {
            m.push(core, Op::i_arith(IOp::Or, reg::T1, extra, reg::ZERO));
        }
    }
    // The page's base is the buffer's own base: the interface's `RD_PTR` word
    // holds `fifo_addr` for the whole kernel (nothing on Blackhole advances it
    // — only Quasar's descriptor path names it), and `LIMIT - SIZE` is that
    // same `fifo_addr` (`riscv::cb::interface` sets `limit = base + size`), so
    // one load is the page-zero base. That is also the shape tt-metal's
    // compiled stream has: `lw base, cb.fifo_rd_ptr` once, then the index
    // arithmetic, then the store — while our page index stays absolute from
    // the buffer's page 0 (`load 32,32 %x = %cb[4]` is the fifth 32x32 tile).
    m.push(core, Op::lw(reg::T0, reg::A6, cb_at + crate::riscv::cb::LIMIT));
    m.push(core, Op::lw(reg::T2, reg::A6, cb_at + crate::riscv::cb::SIZE));
    m.push(core, Op::i_arith(IOp::Sub, reg::T0, reg::T0, reg::T2));
    m.push(core, Op::li(reg::T2, 4));
    m.push(core, Op::i_arith(IOp::Srl, reg::T0, reg::T0, reg::T2));
    // The unpacker's base word is in 16-byte units of the tile *before* the
    // page (`-1`), and the compile-time part of the page offset is the same
    // unit, so the two are one constant.
    if units == 1 {
        // `-1 + 1` is nothing.
    } else if units == 0 {
        m.push(core, Op::li(reg::T2, 1));
        m.push(core, Op::i_arith(IOp::Sub, reg::T0, reg::T0, reg::T2));
    } else {
        m.push(core, Op::li(reg::T2, units - 1));
        m.push(core, Op::i_arith(IOp::Add, reg::T0, reg::T0, reg::T2));
    }
    if extra.is_some() {
        m.push(core, Op::i_arith(IOp::Add, reg::T0, reg::T0, reg::T1));
    }
    // The two-operand matmul paths write the base the way tt-metal's
    // `_llk_unpack_configure_addresses_` does — **one scalar store** into the
    // `Config` word (`llk_unpack_common.h:366-376`) — and the wait after it is
    // `TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)`: block B3,
    // condition C10, "the RISCV T core … has a memory read-request or
    // write-request against Tensix GPRs or Tensix configuration … not yet
    // processed", whose note is this case (`STALLWAIT.md`, C10). The pair
    // carries the RISC-side `wait_for_next_context(2)` and the `SEMGET` that
    // holds the credit until the unpacker drains (`stored` callers).
    //
    // The packer is a different instruction in tt-metal: `SETDMAREG` into its
    // GPR and `WRCFG`, fenced because "the SETDMAREG write … retires before
    // WRCFG reads it" (`cpack_common.h:729-738`), which is the staged form
    // below. No unpack base uses it, so a single-base unpack write keeps the
    // staged form only while its path has a drain instead of the protocol.
    if unpack_unit.is_some() && !wait {
        m.push(core, Op::li(reg::T2, (<tt_isa::arch::blackhole::Blackhole as tt_isa::arch::Arch>::TENSIX_CFG_BASE + 4 * u64::from(cfg)) as u32));
        m.push(core, Op::sw(reg::T0, reg::T2, 0));
        return Ok(());
    }
    m.push(core, Op::set_dma_reg(reg::T0, crate::passes::encode::BASE_GPR as u8, false));
    m.push(core, Op::set_dma_reg(reg::T0, crate::passes::encode::BASE_GPR as u8, true));
    m.push(core, Op::stallwait(block::CONFIG, cond::SCALAR_OUTSTANDING));
    m.push(core, Op::wrcfg(crate::passes::encode::BASE_GPR as u8, cfg));
    m.push(core, Op::Nop);
    if unpack_unit.is_some() {
        m.push(core, Op::stallwait(block::UNPACKER | block::CONFIG, cond::CONFIG_BUSY));
    }
    Ok(())
}

/// Emit `cfg` for its unit only when that unit's unpack config changes.
///
/// tt-metal configures the unpacker's format bank once
/// (`_llk_unpack_hw_configure_`, `cunpack_common.h:899-919`) and then walks a
/// tile with address modifiers; re-writing the bank per face is a dozen
/// `SETDMAREG`/`WRCFG`/stall instructions per group the hardware does not ask
/// for. The config is constant across a matmul unless the operand's dtype or
/// the `DstId` row changes.
pub(super) fn unpack_config_cached(m: &mut Kernel, cache: &mut [Option<Op>; 2], cfg: Op) {
    let Op::UnpackConfig { unit, .. } = &cfg else {
        return;
    };
    let unit = usize::from(*unit);
    if cache[unit].as_ref() != Some(&cfg) {
        m.push(Core::Unpack, cfg.clone());
        cache[unit] = Some(cfg);
    }
}

/// Point the unpacker at a cb page: the Blackhole instruction sequence, or
/// Quasar's buffer-descriptor form.
pub(crate) fn push_unpack_base(m: &mut Kernel, cb: CbId, unit: u8, offset: u32, extra: Option<u8>) -> Result<(), ttStatus> {
    use tt_isa::cfg::blackhole::thcon;
    match m.target {
        Target::Quasar => {
            m.push(Core::Unpack, Op::quasar_unpack_base(cb, unit, offset, extra));
            Ok(())
        }
        Target::Blackhole => {
            let cfg = match unit {
                0 => thcon::THCON_SEC0_REG3_Base_address.addr32(),
                1 => thcon::THCON_SEC1_REG3_Base_address.addr32(),
                _ => return Err(ttStatus::TT_ERROR_UNPACR),
            };
            emit_cb_base(m, Core::Unpack, cb, cfg, offset, extra, Some(unit), true)
        }
    }
}

/// As [`push_unpack_base`], with the drain already emitted by the caller (a
/// tile writes both operands' bases after one drain, as tt-metal's
/// `_llk_unpack_configure_addresses_` does).
pub(super) fn push_unpack_base_quiet(m: &mut Kernel, cb: CbId, unit: u8, offset: u32, extra: Option<u8>) -> Result<(), ttStatus> {
    use tt_isa::cfg::blackhole::thcon;
    let cfg = match unit {
        0 => thcon::THCON_SEC0_REG3_Base_address.addr32(),
        1 => thcon::THCON_SEC1_REG3_Base_address.addr32(),
        _ => return Err(ttStatus::TT_ERROR_UNPACR),
    };
    emit_cb_base(m, Core::Unpack, cb, cfg, offset, extra, Some(unit), false)
}

/// Write both operands' base addresses of a tile, in tt-metal's order
/// (`_llk_unpack_configure_addresses_(address_b, address_a, cfg)`,
/// `llk_unpack_AB_matmul.h:379`): one drain, then `SrcB`'s base, then
/// `SrcA`'s. The pair is written when *either* operand's page changes, so a
/// tile never leaves one unit pointing at a stale context word.
pub(super) fn unpack_bases_together(
    m: &mut Kernel,
    cache: &mut [Option<(CbId, u32, Option<u8>)>; 2],
    a: (CbId, u32, Option<u8>),
    b: (CbId, u32, Option<u8>),
) -> Result<(), ttStatus> {
    if cache[1] == Some(a) && cache[0] == Some(b) {
        return Ok(());
    }
    match m.target {
        Target::Quasar => {
            // Quasar names the page in a buffer descriptor; there is no base word
            // to pair.
            if cache[1] != Some(a) {
                push_unpack_base(m, a.0, 1, a.1, a.2)?;
                cache[1] = Some(a);
            }
            if cache[0] != Some(b) {
                push_unpack_base(m, b.0, 0, b.1, b.2)?;
                cache[0] = Some(b);
            }
            Ok(())
        }
        Target::Blackhole => {
            // No per-tile drain: the pair goes into the context the previous tile is
            // not unpacking from, which is tt-metal's `wait_for_next_context(2)` with
            // two contexts in flight (`llk_unpack_AB_matmul.h:389-427`).
            // tt-metal's `_llk_unpack_configure_addresses_(address_b, address_a, cfg)`
            // writes SEC0 (its B) first, then SEC1 (its A) (`llk_unpack_common.h:366-375`,
            // call site `llk_unpack_AB_matmul.h:379`); the silicon bf8 odd-page failure
            // survived every other element of the per-call sequence matching, so the
            // store order is aligned with the reference as the last stream delta.
            push_unpack_base_quiet(m, b.0, 0, b.1, b.2)?;
            push_unpack_base_quiet(m, a.0, 1, a.1, a.2)?;
            use tt_isa::arch::blackhole::backend::block;
            // tt-metal's call order: both stores, then `semaphore_post`, then **one**
            // `TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)` (B3, C10)
            // before the `UNPACR` (`_llk_unpack_AB_matmul_`,
            // `llk_unpack_AB_matmul.h:389-427`).
            // tt-metal's `semaphore_post(semaphore::UNPACK_SYNC)` is a scalar store to
            // the PC buffer's `SemaphoreAccess` word, not a `SEMPOST` Tensix
            // instruction (`ckernel.h:272-277`: `pc_buf_base[PC_BUF_SEMAPHORE_BASE +
            // index] = 0`, `PC_BUF_SEMAPHORE_BASE` = 8, `PC_BUF_BASE` = 0xffe80000);
            // the reference trisc0 stream carries no `SEMPOST` word for it.
            m.push(Core::Unpack, Op::li(reg::T1, 0xffe8_0000 + 4 * (8 + u32::from(SEM_UNPACK_SYNC))));
            m.push(Core::Unpack, Op::sw(reg::ZERO, reg::T1, 0));
            m.push(Core::Unpack, Op::stallwait(block::UNPACKER, 1 << 10));
            cache[1] = Some(a);
            cache[0] = Some(b);
            Ok(())
        }
    }
}

/// Point the packer at a cb page: the Blackhole instruction sequence, or
/// Quasar's buffer-descriptor form.
pub(crate) fn push_pack_base(m: &mut Kernel, cb: CbId, offset: u32, extra: Option<u8>) -> Result<(), ttStatus> {
    use tt_isa::cfg::blackhole::thcon;
    match m.target {
        Target::Quasar => {
            m.push(Core::Pack, Op::QuasarPackBase { cb, offset, extra });
            Ok(())
        }
        Target::Blackhole => emit_cb_base(m, Core::Pack, cb, thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32(), offset, extra, None, true),
    }
}
